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
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

/// Whether `RYUJINX_DIAG_STATS` is enabled for `rpe[fls]` caller breakdown.
#[inline]
pub(crate) fn diag_rpe_fls_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Caller category for `end_render_pass_reason(9)` (`fls`) render-pass breaks,
/// counted only when `RYUJINX_DIAG_STATS` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FlushRpCause {
    /// Swapchain presentation (`present_shader_inner` / `submit_present_pass`).
    Present = 0,
    /// Synchronous `one_time_submit` or `flush_and_wait`.
    OneTime = 1,
    /// Unmapped VRAM buffer readback (`BufferRegistry::read_unmapped_vram`).
    ReadUnmapped = 2,
    /// `flush_strict_sync_before_draw` / `flush_strict_sync` (non-urgent).
    StrictDraw = 3,
    /// `flush_strict_sync_before_compute` (non-urgent).
    StrictComp = 4,
    /// Urgent guest sync (`urgent_sync_sub_fast >= current_submission_id`).
    Urgent = 5,
    /// `flush_heavy_prologue` (prologue staging bytes over in-pass limit).
    HeavyPrologue = 6,
    /// `prepare_wait_sync`, `wait_sync`, or `wait_or_flush_submission`.
    WaitSync = 7,
    /// Immediate strict `create_sync(strict = true)`.
    CreateSync = 8,
    /// Mid-pass `note_draw_command` / `note_command_inner` (cmd/UAB cap, overdue strict, early kick).
    NoteCmd = 9,
    /// Idle timeout (`flush_deferred_readback_or_strict`), UAB headroom, or other flushes.
    Other = 10,
    /// Synchronous buffer readback wait (`wait_or_flush_submission_tagged(..., reason != 6)`).
    WaitBuf = 11,
    /// Hardware counter/query readback or wrap wait (`wait_or_flush_submission_tagged(..., reason == 6)`).
    WaitQuery = 12,
    /// Synchronous image download (`copy_image_regions_and_wait`).
    ImageDownload = 13,
    /// Untagged `flush()` / `end_render_pass_reason(9)` caller.
    Untagged = 14,
}

impl FlushRpCause {
    const NAMES: [&str; 15] = [
        "present",
        "one_time",
        "read_unmapped",
        "strict_draw",
        "strict_comp",
        "urgent",
        "heavy_prologue",
        "wait_sync",
        "create_sync",
        "note_cmd",
        "other",
        "wait_buf",
        "wait_query",
        "img_dl",
        "untagged",
    ];
}

static RPE_FLS_CAUSES: [AtomicU64; FlushRpCause::NAMES.len()] =
    [const { AtomicU64::new(0) }; FlushRpCause::NAMES.len()];

/// Emit `[diag-rpe-fls]` breakdown of `end_render_pass_reason(9)` (`fls`)
/// render-pass breaks when `RYUJINX_DIAG_STATS` is set.
pub(crate) fn dump_fls_diag_stats() {
    if !diag_rpe_fls_enabled() {
        return;
    }
    let counts = RPE_FLS_CAUSES
        .each_ref()
        .map(|c| c.swap(0, AtomicOrdering::Relaxed));
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return;
    }
    let parts: Vec<String> = FlushRpCause::NAMES
        .iter()
        .zip(counts)
        .filter(|&(_, count)| count > 0)
        .map(|(name, count)| format!("{name}={count}"))
        .collect();
    eprintln!("[diag-rpe-fls] total={total} {}", parts.join(" "));
}

/// Fast non-cryptographic hasher for pre-hashed descriptor-set cache keys
/// `(vk::DescriptorSetLayout, u64, u64)`, raw Vulkan `u64` handles, and small
/// plain-integer structs such as render-pass and framebuffer keys.
#[derive(Default)]
pub(crate) struct FastDescKeyHasher(u64);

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
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type DescSetKey = (vk::DescriptorSetLayout, u64, u64);
type DescSetMap = HashMap<DescSetKey, vk::DescriptorSet, BuildHasherDefault<FastDescKeyHasher>>;
type FastU64KeyMap = HashMap<u64, Vec<DescSetKey>, BuildHasherDefault<FastDescKeyHasher>>;
/// Evicted persistent descriptor sets `(last_possible_sub_id, set)` by layout.
type FreeSetMap = HashMap<
    vk::DescriptorSetLayout,
    VecDeque<(u64, vk::DescriptorSet)>,
    BuildHasherDefault<FastDescKeyHasher>,
>;

/// Reverse-index key count that triggers the first compaction pass dropping
/// keys whose descriptor set has already been evicted.
const DESC_REF_COMPACT_MIN: usize = 131_072;

/// Largest buffer update mirrored into staging while no render pass is open.
const MAX_CARRIED_MIRROR_BYTES: usize = 65_536;

/// Cap on the exponential back-off (`1 << n` command buffers, max 2 CBs) applied
/// after a carried non-BDA `Bindings` mirror had to be drained early for a
/// canonical-buffer consumer.
const MAX_MIRROR_BACKOFF_SHIFT: u32 = 1;

/// A readback-bearing strict sync landing on an open render pass is deferred
/// only while the GPU still has this many submissions to work through.
const STRICT_DEFER_MIN_IN_FLIGHT: usize = 2;

/// Commands that may follow a deferred strict sync before it is submitted even if
/// that splits the open render pass (integrated / tile-based GPUs).
const STRICT_DEFER_MAX_COMMANDS: u32 = 192;

/// Longest a strict sync stays deferred while commands keep being recorded
/// (integrated / tile-based GPUs).
const STRICT_DEFER_MAX_TIME: std::time::Duration = std::time::Duration::from_millis(4);

/// Tighter command budget for deferred non-readback strict syncs on discrete
/// GPUs so preceding work flushes promptly before readback passes begin.
const STRICT_DEFER_MAX_COMMANDS_DISCRETE: u32 = 128;

/// Tighter wall-time budget for deferred non-readback strict syncs on discrete
/// GPUs so preceding work flushes promptly before readback passes begin.
const STRICT_DEFER_MAX_TIME_DISCRETE: std::time::Duration = std::time::Duration::from_millis(2);

/// Longest a strict sync carrying readback snapshots stays deferred while the GPU
/// is busy (`in_flight >= 2`) and a small open render pass is active: too short
/// to be noticed by whoever waits for the data. Outside of a render pass, when
/// any guest thread waits, or when the GPU is lightly loaded, it is never deferred.
const READBACK_DEFER_MAX_TIME: std::time::Duration = std::time::Duration::from_micros(150);

/// Commands that may follow a deferred readback sync before it is submitted. Only
/// further readback copies get to use them: the next draw or dispatch submits first.
const READBACK_DEFER_MAX_COMMANDS: u32 = 16;

/// Command count at or above which an open render pass carrying readback
/// snapshots submits immediately on a strict sync instead of coalescing mid-pass.
const READBACK_SUBMIT_MIN_COMMANDS: u32 = 16;

/// Readback snapshots nobody has asked for yet (no strict sync follows them) are
/// left to the next submission on a busy GPU until this long after the last one.
pub(crate) const READBACK_IDLE_FLUSH_INTERVAL: std::time::Duration =
    std::time::Duration::from_micros(500);

/// Tighter readback idle flush interval while a guest CPU thread is actively
/// blocked on a sync (`device.waiting_sync_threads_fast() > 0`).
const READBACK_IDLE_FLUSH_INTERVAL_WAITING: std::time::Duration =
    std::time::Duration::from_micros(200);

/// Fewest commands an idle render thread submits on its own when the GPU has run
/// out of work. Anything smaller is cheaper to extend than to submit.
const IDLE_KICK_MIN_CMDS: u32 = 128;

/// Same limit while a guest thread is blocked on a sync, and so cannot add to them.
const GUEST_STALL_KICK_MIN_CMDS: u32 = 16;

/// [`GUEST_STALL_KICK_MIN_CMDS`] of discrete GPUs. They may be done with a few commands
/// sooner than it takes to submit them, but the guest waits for longer if nobody does.
const GUEST_STALL_KICK_MIN_CMDS_DISCRETE: u32 = 16;

/// Maximum descriptor sets allocated from the cross-frame persistent Set 2/3 pool
/// chain on `>= 8 GiB` VRAM GPUs before retiring its pools cleanly behind the
/// active submission.
const PERSISTENT_MAX_IMG_SETS: usize = 262_144;

/// Same for the Set 1 pool chain on `>= 8 GiB` VRAM GPUs. Storage buffer offsets
/// change far more often than images, so a 131K budget absorbs full-frame working
/// sets without pool churn.
const PERSISTENT_MAX_SSBO_SETS: usize = 131_072;

/// Mid-tier Set 2/3 persistent descriptor set limit for `~6 GiB` low-VRAM GPUs.
const PERSISTENT_MAX_IMG_SETS_MID_VRAM: usize = 65_536;

/// Mid-tier Set 1 persistent descriptor set limit for `~6 GiB` low-VRAM GPUs.
const PERSISTENT_MAX_SSBO_SETS_MID_VRAM: usize = 65_536;

/// Capped Set 2/3 persistent descriptor set limit for `<= 4.5 GiB` discrete GPUs
/// so VRAM-resident descriptor pools stay lean under tight VRAM pressure.
const PERSISTENT_MAX_IMG_SETS_LOW_VRAM: usize = 8_192;

/// Capped Set 1 persistent descriptor set limit for `<= 4.5 GiB` discrete GPUs.
const PERSISTENT_MAX_SSBO_SETS_LOW_VRAM: usize = 16_384;

/// Maximum live descriptor pools retained in a [`PersistentSetCache`] chain
/// on `>= 8 GiB` VRAM GPUs before the oldest chunk is retired.
const PERSISTENT_MAX_POOLS: usize = 64;

/// Mid-tier live pool-chain cap for `~6 GiB` low-VRAM GPUs.
const PERSISTENT_MAX_POOLS_MID_VRAM: usize = 16;

/// Tighter live pool-chain cap for `<= 4.5 GiB` discrete GPUs.
const PERSISTENT_MAX_POOLS_LOW_VRAM: usize = 8;

/// Descriptor sets per Set 1 (`SSBO`) persistent pool so 32 pools reach the full
/// [`PERSISTENT_MAX_SSBO_SETS`] (`131_072`) working set without early pool retirement.
const PERSISTENT_SSBO_POOL_MAX_SETS: u32 = 4096;

/// Tighter Set 1 (`SSBO`) persistent pool capacity on `<= 4.5 GiB` discrete GPUs
/// so 8 pools match [`PERSISTENT_MAX_SSBO_SETS_LOW_VRAM`] (`16_384`).
const PERSISTENT_SSBO_POOL_MAX_SETS_LOW_VRAM: u32 = 2048;

/// Descriptor sets per Set 2/3 (`Images`) persistent pool on non-low-VRAM GPUs
/// so 64 pools reach the full [`PERSISTENT_MAX_IMG_SETS`] (`262_144`) budget
/// without premature cold-set sweeping.
const PERSISTENT_IMG_POOL_MAX_SETS: u32 = 4096;

/// Storage buffers for each Set 1 that a persistent pool has room for on average. Shaders
/// of Switch 2 games use 16 to 32 of them (`4096 * 24 = 98_304` descriptors/pool).
const PERSISTENT_SSBOS_PER_SET: u32 = 24;

/// Storage images for each Set 3 that a persistent pool has room for on average, of up to
/// 16 that shaders of Switch 2 games use.
const PERSISTENT_STORAGE_IMAGES_PER_SET: u32 = 8;

/// Combined image-samplers for each Set 2 in a persistent image pool.
const PERSISTENT_COMBINED_IMG_SAMPLERS_PER_SET: u32 = 20;

/// Combined image-samplers for each Set 2 in a persistent image pool on `<= 4.5 GiB`
/// discrete GPUs.
const PERSISTENT_COMBINED_IMG_SAMPLERS_PER_SET_LOW_VRAM: u32 = 12;

/// Sampled images for each Set 2 in a persistent image pool.
const PERSISTENT_SAMPLED_IMAGES_PER_SET: u32 = 16;

/// Sampled images for each Set 2 in a persistent image pool on `<= 4.5 GiB` discrete GPUs.
const PERSISTENT_SAMPLED_IMAGES_PER_SET_LOW_VRAM: u32 = 8;

/// Separate samplers for each Set 2 in a persistent image pool.
const PERSISTENT_SAMPLERS_PER_SET: u32 = 8;

/// Separate samplers for each Set 2 in a persistent image pool on `<= 4.5 GiB` discrete GPUs.
const PERSISTENT_SAMPLERS_PER_SET_LOW_VRAM: u32 = 4;

/// Uniform texel buffers for each Set 2 in a persistent image pool.
const PERSISTENT_UNIFORM_TEXELS_PER_SET: u32 = 6;

/// Uniform texel buffers for each Set 2 in a persistent image pool on `<= 4.5 GiB`
/// discrete GPUs.
const PERSISTENT_UNIFORM_TEXELS_PER_SET_LOW_VRAM: u32 = 4;

/// Storage texel buffers for each Set 2/3 in a persistent image pool.
const PERSISTENT_STORAGE_TEXELS_PER_SET: u32 = 4;

/// Storage texel buffers for each Set 2/3 in a persistent image pool on `<= 4.5 GiB`
/// discrete GPUs.
const PERSISTENT_STORAGE_TEXELS_PER_SET_LOW_VRAM: u32 = 2;

/// Longest a non-strict readback snapshot waits in an open command buffer while
/// trailing commands accumulate outside a render pass before submitting.
const READBACK_TRAILING_DEFER_MAX_TIME: std::time::Duration = std::time::Duration::from_micros(250);

/// Trailing commands allowed after a non-strict readback sync before submitting
/// outside an open render pass.
const READBACK_TRAILING_DEFER_MAX_CMDS: u32 = 32;

/// Trailing commands after a readback snapshot at which a new draw or compute
/// pass outside an open render pass flushes the readback CB first.
const READBACK_TRAILING_FLUSH_CMDS: u32 = 16;

use crate::memory::Allocation;
use ash::vk::{self, Handle as _};
use ryujinx_graphics_gal::{BufferHandle, CounterType};

use crate::buffer::{MirrorSlice, buffer_pipeline_stages, insert_mirror_segment};
use crate::checkpoints::CheckpointKind;
use crate::device::{VulkanDevice, VulkanError};
use crate::pipeline::BINDLESS_RING_MIN_DESCRIPTORS;
use crate::queries::{ActiveRpQuery, COUNTER_TYPES, ChunkReset, counter_bit, counter_index};
use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
use crate::texture::{
    ImageLayoutCell, PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE, VulkanTexture, layout_stage_and_access,
};

/// Maximum number of concurrent command buffer slots in the pool (sized at 64
/// so deep GPU queues and readback-heavy frames never stall on ring exhaustion).
pub const MAX_COMMAND_BUFFERS: usize = 64;

/// Auto-flush threshold for commands recorded into one command buffer when no
/// render pass is open (avoids excessive WDDM submissions and mid-render-pass
/// state invalidations on heavy 3D frames).
pub const MAX_COMMANDS_PER_CB: u32 = 4096;

/// Hard upper bound on commands per command buffer even inside a single huge
/// render pass.
const MAX_COMMANDS_IN_RENDER_PASS: u32 = 4096;
/// Frames without a host conditional rendering predicate after which occlusion results are
/// no longer prepared for one.
pub(crate) const CONDITIONAL_RENDER_RECENT_FRAMES: u32 = 60;

/// Commands worth submitting early when a hardware GPU has run out of work,
/// rather than leaving it idle until the frame is presented.
const EARLY_KICK_MIN_CMDS: u32 = 256;

/// Tighter [`EARLY_KICK_MIN_CMDS`] for discrete GPUs while a guest CPU thread
/// recently stalled on a GPU sync/readback and fewer than half of
/// [`EARLY_KICK_MAX_QUEUED`] submissions are in flight.
const EARLY_KICK_STALL_MIN_CMDS: u32 = 64;

/// Tighter [`EARLY_KICK_MIN_INTERVAL`] for discrete GPUs while a guest CPU
/// thread recently stalled on a GPU sync/readback and fewer than half of
/// [`EARLY_KICK_MAX_QUEUED`] submissions are in flight.
const EARLY_KICK_STALL_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(500);

/// [`EARLY_KICK_STALL_MIN_CMDS`] fallback when at least half of
/// [`EARLY_KICK_MAX_QUEUED`] submissions are already in flight.
const EARLY_KICK_STALL_BUSY_MIN_CMDS: u32 = 128;

/// [`EARLY_KICK_STALL_MIN_INTERVAL`] fallback when at least half of
/// [`EARLY_KICK_MAX_QUEUED`] submissions are already in flight.
const EARLY_KICK_STALL_BUSY_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);

/// Shortest time between a submission and an early kick, so that a frame is not
/// chopped into many small command buffers.
const EARLY_KICK_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);

/// [`EARLY_KICK_MIN_CMDS`] of a discrete GPU that ran out of work already. Only applies
/// outside a render pass.
const EARLY_KICK_IDLE_MIN_CMDS: u32 = 192;

/// [`EARLY_KICK_MIN_INTERVAL`] of a discrete GPU that ran out of work already.
const EARLY_KICK_IDLE_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(1_000);

/// [`EARLY_KICK_MIN_CMDS`] of integrated GPUs, which take longer for them, and so do not
/// run dry as soon.
const EARLY_KICK_MIN_CMDS_INTEGRATED: u32 = 512;

/// [`EARLY_KICK_MIN_INTERVAL`] of integrated GPUs.
const EARLY_KICK_MIN_INTERVAL_INTEGRATED: std::time::Duration = std::time::Duration::from_millis(2);

/// Outside a render pass, an early kick keeps a discrete GPU this many
/// submissions ahead instead of waiting for it to run dry.
const EARLY_KICK_MAX_QUEUED: usize = 6;

/// Same cap for integrated GPUs outside a render pass.
const EARLY_KICK_MAX_QUEUED_INTEGRATED: usize = 3;

/// Longest the readback watcher blocks on the GPU before checking whether it was
/// asked to stop.
const READBACK_WATCH_TIMEOUT_NS: u64 = 50_000_000;

/// Whether `device_type` benefits from handing an idle GPU recorded work before
/// the frame ends (discrete and integrated hardware GPUs, excluding software /
/// virtualized implementations).
#[inline]
const fn is_early_kick_device_type(device_type: vk::PhysicalDeviceType) -> bool {
    matches!(
        device_type,
        vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
    )
}

/// Fewest commands of an early kick, and the shortest time since the last submission.
#[inline]
const fn early_kick_limits(integrated_gpu: bool) -> (u32, std::time::Duration) {
    if integrated_gpu {
        (
            EARLY_KICK_MIN_CMDS_INTEGRATED,
            EARLY_KICK_MIN_INTERVAL_INTEGRATED,
        )
    } else {
        (EARLY_KICK_MIN_CMDS, EARLY_KICK_MIN_INTERVAL)
    }
}

/// Work-weighted auto-flush budget for compute dispatches per command buffer:
/// heavy 4096+ workgroup / indirect dispatches cost 16 while small
/// mesh/skinning/culling passes cost 1–4 so complex Switch 2 compute chains
/// batch into fewer WDDM submissions while staying well under WDDM TDR limits.
const MAX_COMPUTE_WORK_WEIGHT_PER_CB: u32 = 4096;

/// Auto-flush threshold for memory weight of deferred-drop resources referenced
/// by the active command buffer (256 MiB, matches C# `PipelineFull.MinByteWeightForFlush`).
pub const MIN_BYTE_WEIGHT_FOR_FLUSH: u64 = 256 * 1024 * 1024;

/// Descriptor sets per chunked per-slot `VkDescriptorPool`.
const POOL_MAX_SETS: u32 = 1024;

/// Resources that must stay alive until the command buffer referencing them has
/// finished executing on the GPU (when its slot's fence signals).
pub enum DeferredResource {
    /// A host/device buffer + its memory.
    Buffer(vk::Buffer, Option<Allocation>),
    /// An externally imported host-memory buffer + raw `VkDeviceMemory`.
    ImportedBuffer(vk::Buffer, vk::DeviceMemory),
    /// An image + its memory.
    Image(vk::Image, Option<Allocation>),
    /// A sparse virtual image + all raw `VkDeviceMemory` slabs bound to it, and what the
    /// sparse timeline is at after the last bind.
    SparseImage(vk::Image, Vec<vk::DeviceMemory>, u64),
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
                device.destroy_cached_buffer_views_for_buffer(buf);
                // SAFETY: command buffer fence signaled; buffer not in use.
                unsafe { dev.destroy_buffer(buf, None) };
            }
            Self::ImportedBuffer(buf, mem) => {
                device.destroy_cached_buffer_views_for_buffer(buf);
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
            Self::SparseImage(img, slabs, last_bind) => {
                device.wait_for_sparse_bind(last_bind);
                // SAFETY: command buffer fence signaled; sparse image and slabs not in use.
                unsafe {
                    dev.destroy_image(img, None);
                    for mem in slabs {
                        device.free_sparse_memory(mem);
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
                // Command buffer fence signaled; pipeline not in use. The recorder may be
                // locked, so this does not wait for compiles.
                let driver_cache = device.driver_cache();
                driver_cache.queue_pipeline_destroy([pipe]);
                driver_cache.drain_pending_pipeline_destroys(false);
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

/// Metadata for a currently open render pass (`vkCmdBeginRenderPass` on legacy
/// devices or `vkCmdBeginRendering` when dynamic rendering is active).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ActiveRenderPass {
    /// The bound render pass handle (`null` when dynamic rendering is active).
    pub render_pass: vk::RenderPass,
    /// The render pass key (for pipeline compatibility checks).
    pub rp_key: RenderPassKey,
    /// The bound framebuffer handle (`null` when dynamic rendering is active).
    pub framebuffer: vk::Framebuffer,
    /// Render area extent.
    pub extent: vk::Extent2D,
}

/// Extended render-pass / dynamic-rendering target carrying both legacy
/// [`ActiveRenderPass`] handles and explicit attachment views, backing images,
/// and rendering layouts for `vkCmdBeginRendering`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct RenderPassTarget {
    /// Legacy `VkRenderPass` / `VkFramebuffer` handles (`null` under dynamic
    /// rendering) plus `rp_key` and `extent`.
    pub(crate) base: ActiveRenderPass,
    /// Number of array/3D layers rendered (`>= 1`).
    pub(crate) layers: u32,
    /// Color attachment image views (`0..base.rp_key.color_count`, `null` for sparse slots).
    pub(crate) color_views: [vk::ImageView; MAX_COLOR_ATTACHMENTS],
    /// Backing color attachment images (`0..base.rp_key.color_count`, `null` for unused slots).
    pub(crate) color_images: [vk::Image; MAX_COLOR_ATTACHMENTS],
    /// Rendering `VkImageLayout` for each color attachment slot.
    pub(crate) color_layouts: [vk::ImageLayout; MAX_COLOR_ATTACHMENTS],
    /// Depth/stencil attachment view (`null` if absent).
    pub(crate) ds_view: vk::ImageView,
    /// Backing depth/stencil image (`null` if absent).
    pub(crate) ds_image: vk::Image,
    /// Depth/stencil aspect mask (`empty()` if absent).
    pub(crate) ds_aspect: vk::ImageAspectFlags,
    /// Rendering `VkImageLayout` for the depth/stencil attachment.
    pub(crate) ds_layout: vk::ImageLayout,
}

impl RenderPassTarget {
    /// Wrap a legacy [`ActiveRenderPass`] (non-null `render_pass` / `framebuffer`)
    /// for external callers such as post-processing effect tests.
    #[must_use]
    pub(crate) const fn from_legacy(base: ActiveRenderPass) -> Self {
        Self {
            base,
            layers: 1,
            color_views: [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS],
            color_images: [vk::Image::null(); MAX_COLOR_ATTACHMENTS],
            color_layouts: [vk::ImageLayout::GENERAL; MAX_COLOR_ATTACHMENTS],
            ds_view: vk::ImageView::null(),
            ds_image: vk::Image::null(),
            ds_aspect: vk::ImageAspectFlags::empty(),
            ds_layout: vk::ImageLayout::GENERAL,
        }
    }

    /// Whether `self` and `other` target the exact same attachment views (or
    /// legacy `VkFramebuffer`), backing images, extent, layer count, and
    /// compatible render-pass formats.
    #[must_use]
    pub(crate) fn is_same_attachments(&self, other: &Self) -> bool {
        let a = &self.base.rp_key;
        let b = &other.base.rp_key;
        if self.base.extent != other.base.extent
            || self.layers != other.layers
            || a.color_count != b.color_count
            || a.depth_stencil_format != b.depth_stencil_format
            || a.samples != b.samples
        {
            return false;
        }
        let count = usize::from(a.color_count).min(MAX_COLOR_ATTACHMENTS);
        if a.color_formats[..count] != b.color_formats[..count] {
            return false;
        }
        if self.base.framebuffer != vk::Framebuffer::null()
            && other.base.framebuffer != vk::Framebuffer::null()
        {
            return self.base.framebuffer == other.base.framebuffer;
        }
        if self.base.framebuffer != other.base.framebuffer
            || self.ds_view != other.ds_view
            || self.ds_image != other.ds_image
        {
            return false;
        }
        self.color_views[..count] == other.color_views[..count]
            && self.color_images[..count] == other.color_images[..count]
    }

    /// Whether an already-open pass `self` has attachment layouts compatible
    /// with a subsequent draw targeting `target` (a slot already open in
    /// `GENERAL` satisfies either `GENERAL` or `*_ATTACHMENT_OPTIMAL`; a slot
    /// open in `*_ATTACHMENT_OPTIMAL` cannot satisfy a `GENERAL` feedback loop).
    #[must_use]
    pub(crate) fn is_layout_compatible(&self, target: &Self) -> bool {
        let mask_ok = (self.base.rp_key.general_subpass_mask
            & target.base.rp_key.general_subpass_mask)
            == target.base.rp_key.general_subpass_mask;
        if !mask_ok {
            return false;
        }
        let count = usize::from(self.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        for i in 0..count {
            if self.color_views[i] != vk::ImageView::null()
                && self.color_layouts[i] != target.color_layouts[i]
                && self.color_layouts[i] != vk::ImageLayout::GENERAL
            {
                return false;
            }
        }
        !(self.ds_view != vk::ImageView::null()
            && self.ds_layout != target.ds_layout
            && self.ds_layout != vk::ImageLayout::GENERAL)
    }

    /// Whether any color or depth/stencil slot references `image`.
    #[must_use]
    pub(crate) fn references_image(&self, image: vk::Image) -> bool {
        if image == vk::Image::null() {
            return false;
        }
        if self.ds_image == image {
            return true;
        }
        let count = usize::from(self.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        self.color_images[..count].contains(&image)
    }

    /// Whether any color or depth/stencil slot references `view`.
    #[must_use]
    pub(crate) fn references_view(&self, view: vk::ImageView) -> bool {
        if view == vk::ImageView::null() {
            return false;
        }
        if self.ds_view == view {
            return true;
        }
        let count = usize::from(self.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        self.color_views[..count].contains(&view)
    }

    /// The image and layout of every attachment in `slots`, and whether it is the
    /// depth/stencil one. Slots are numbered as in [`RenderPassKey::clear_mask`].
    fn attachments(
        &self,
        slots: u16,
    ) -> impl Iterator<Item = (vk::Image, vk::ImageLayout, bool)> + '_ {
        let count = usize::from(self.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        let has_ds = slots & (3u16 << 8) != 0 && self.ds_view != vk::ImageView::null();
        (0..count)
            .filter(move |&i| {
                slots & (1u16 << i) != 0 && self.color_views[i] != vk::ImageView::null()
            })
            .map(|i| (self.color_images[i], self.color_layouts[i], false))
            .chain(has_ds.then_some((self.ds_image, self.ds_layout, true)))
    }
}

/// Slots of [`RenderPassTarget::attachments`] that name all of them.
pub(crate) const ALL_ATTACHMENTS: u16 = u16::MAX;

/// Attachments of earlier dynamic-rendering passes that are remembered one by one.
const MAX_INTER_PASS_IMAGES: usize = 32;

/// Passes that are fully ordered after a pass was split because one of its later draws
/// turned out to write memory, and after a draw that reads memory nothing keeps track of.
const FULL_BARRIER_HOLD_OFF_PASSES: u16 = 256;

/// Passes for which render targets are made visible to all shader stages after one of them
/// was sampled before rasterization.
const PRE_RASTER_HOLD_OFF_PASSES: u16 = 1024;

/// How many dynamic-rendering passes were ordered against earlier ones, by how much of
/// them they waited for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterPassBarrierStats {
    /// Passes that depend on nothing that earlier ones wrote.
    pub omitted: u64,
    /// Passes that only waited for attachment writes.
    pub narrowed: u64,
    /// Passes that waited for everything.
    pub full: u64,
}

/// What the next dynamic-rendering pass has to wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterPassBarrier {
    /// No such pass is about to begin, so the barrier stays pending.
    Keep,
    /// Attachment writes in these stages, or nothing if empty.
    Attachments(vk::PipelineStageFlags),
    /// Everything.
    Full,
}

/// The widest barrier recorded since the last dynamic-rendering pass began.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum InterPassEmitted {
    Nothing,
    Narrowed,
    Full,
}

/// What dynamic-rendering passes did since the last barrier that ordered all of it.
struct InterPassState {
    /// Attachments they wrote in an attachment-only layout, and whether as depth/stencil.
    /// Anything but another attachment access needs a layout transition first.
    written: [(vk::Image, bool); MAX_INTER_PASS_IMAGES],
    /// Number of entries in `written`.
    written_len: usize,
    /// Whether they did anything that `written` does not describe.
    needs_full: bool,
    /// Whether the next pass needs the full barrier no matter what `written` says. It may
    /// write memory other than its attachments, which earlier passes may still be reading,
    /// or read through descriptor arrays or addresses, so that `written` may not name what
    /// it depends on.
    next_pass_untracked: bool,
    /// Whether render targets were made visible to fragment and compute shaders only.
    fragment_only: bool,
    /// Passes left of [`FULL_BARRIER_HOLD_OFF_PASSES`].
    full_hold_off: u16,
    /// Passes left of [`PRE_RASTER_HOLD_OFF_PASSES`].
    pre_raster_hold_off: u16,
    emitted: InterPassEmitted,
    stats: InterPassBarrierStats,
}

impl InterPassState {
    const fn new() -> Self {
        Self {
            written: [(vk::Image::null(), false); MAX_INTER_PASS_IMAGES],
            written_len: 0,
            needs_full: false,
            next_pass_untracked: false,
            fragment_only: false,
            full_hold_off: 0,
            pre_raster_hold_off: 0,
            emitted: InterPassEmitted::Nothing,
            stats: InterPassBarrierStats {
                omitted: 0,
                narrowed: 0,
                full: 0,
            },
        }
    }

    /// Forget everything that a full barrier ordered.
    const fn settle(&mut self) {
        self.written_len = 0;
        self.needs_full = false;
        self.fragment_only = false;
    }

    fn find(&self, image: vk::Image) -> Option<usize> {
        self.written[..self.written_len]
            .iter()
            .position(|&(written, _)| written == image)
    }

    /// Note that a pass wrote `image` as an attachment in `layout`.
    fn add(&mut self, image: vk::Image, layout: vk::ImageLayout, is_ds: bool) {
        if image == vk::Image::null() || layout != Self::attachment_layout(is_ds) {
            self.needs_full = true;
        } else if self.find(image).is_none() {
            if self.written_len == MAX_INTER_PASS_IMAGES {
                self.needs_full = true;
                return;
            }
            self.written[self.written_len] = (image, is_ds);
            self.written_len += 1;
        }
    }

    /// Note that a barrier ordered all writes of `image` before its next use.
    fn remove(&mut self, image: vk::Image) {
        if let Some(i) = self.find(image) {
            self.written_len -= 1;
            self.written[i] = self.written[self.written_len];
        }
    }

    /// The layout in which an image can be used as an attachment but not read by shaders.
    const fn attachment_layout(is_ds: bool) -> vk::ImageLayout {
        if is_ds {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        }
    }

    fn attachment_stages(is_ds: bool) -> vk::PipelineStageFlags {
        if is_ds {
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
        } else {
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        }
    }
}

/// The layout of an image, along with the stamp naming the last submission that uses the
/// image. Kept by everything that records commands for an image without owning it.
///
/// Two of these are equal if they belong to the same image.
#[derive(Clone)]
pub(crate) struct ImageUseCell {
    layout: ImageLayoutCell,
    /// `None` for images from descriptor arrays, which are not tracked one by one.
    last_used: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

impl ImageUseCell {
    /// The cell of the image behind `texture`.
    pub(crate) fn of(texture: &VulkanTexture) -> Self {
        Self {
            layout: texture.layout_cell().clone(),
            last_used: texture.last_used_submission_arc(),
        }
    }

    /// Record that submission `sub_id` uses the image, so that it outlives it.
    #[inline]
    pub(crate) fn note_used(&self, sub_id: u64) {
        if let Some(last_used) = &self.last_used {
            use std::sync::atomic::Ordering;
            // Mostly stamped before by another binding of the same image.
            if last_used.load(Ordering::Relaxed) < sub_id {
                last_used.fetch_max(sub_id, Ordering::Release);
            }
        }
    }
}

impl From<ImageLayoutCell> for ImageUseCell {
    fn from(layout: ImageLayoutCell) -> Self {
        Self {
            layout,
            last_used: None,
        }
    }
}

impl std::ops::Deref for ImageUseCell {
    type Target = ImageLayoutCell;

    fn deref(&self) -> &ImageLayoutCell {
        &self.layout
    }
}

impl PartialEq for ImageUseCell {
    fn eq(&self, other: &Self) -> bool {
        self.layout.is_same(&other.layout)
    }
}

impl Eq for ImageUseCell {}

/// The image an upload writes to.
pub(crate) struct UploadImage {
    pub(crate) image: vk::Image,
    /// `None` if the command buffers that use the image are not known, as for images in
    /// descriptor arrays.
    usage: Option<ImageUseCell>,
}

impl UploadImage {
    /// An image whose every use is stamped on `usage`.
    pub(crate) const fn tracked(image: vk::Image, usage: ImageUseCell) -> Self {
        Self {
            image,
            usage: Some(usage),
        }
    }
}

impl From<vk::Image> for UploadImage {
    fn from(image: vk::Image) -> Self {
        Self { image, usage: None }
    }
}

/// An image currently residing in a non-sampled optimal attachment layout (or
/// non-pinned `GENERAL`) that may need a layout transition before a bindless
/// texture array samples it.
#[derive(Clone)]
pub(crate) struct TrackedRtImage {
    pub(crate) image: vk::Image,
    pub(crate) layout: ImageUseCell,
    pub(crate) aspect: vk::ImageAspectFlags,
}

/// The oldest strict sync, or an early kick for an idle GPU, waiting for the open
/// render pass to end.
///
/// The waiters of a sync may be about to read results back, so its delay is
/// bounded: past that, the GPU could run out of older work and sit idle until
/// someone waits.
#[derive(Clone, Copy)]
struct StrictDeferral {
    since: std::time::Instant,
    /// How long after `since` the submission becomes overdue.
    max_time: std::time::Duration,
    /// How many commands may follow before the submission becomes overdue.
    max_cmds: u32,
    /// Commands in the command buffer when the sync was deferred.
    cmd_count: u32,
    /// Whether an overdue submission may split the open render pass: `true` for
    /// readback or outside-pass strict syncs, `false` for in-pass non-readback
    /// strict syncs, early kicks, and non-strict readback deferrals.
    allow_mid_pass_split: bool,
    /// True for a lightweight non-strict readback deferral armed by
    /// `create_sync(_, false)` while the active slot awaits a readback, so
    /// trailing work outside an open render pass submits promptly once overdue
    /// rather than waiting for GPU idle.
    is_readback_trailing: bool,
    /// True for deferred strict syncs (`create_sync(_, true)`), distinguishing
    /// non-splitting in-pass strict syncs from droppable idle early kicks.
    is_strict_sync: bool,
}

impl StrictDeferral {
    /// Whether to stop waiting for the render pass, `elapsed` after the deferral
    /// and with `cmd_count` commands in the command buffer.
    fn is_overdue(self, cmd_count: u32, elapsed: std::time::Duration) -> bool {
        cmd_count.saturating_sub(self.cmd_count) >= self.max_cmds || elapsed >= self.max_time
    }

    /// Bring the deadline forward for a readback sync that joins this deferral
    /// `elapsed` after it started. Never moves it back, so a burst of readbacks
    /// cannot keep its first one waiting.
    fn tighten_for_readback(&mut self, cmd_count: u32, elapsed: std::time::Duration) {
        let recorded = cmd_count.saturating_sub(self.cmd_count);
        self.max_time = self.max_time.min(elapsed + READBACK_DEFER_MAX_TIME);
        self.max_cmds = self.max_cmds.min(recorded + READBACK_DEFER_MAX_COMMANDS);
    }
}

/// Whether `target` uses Vulkan 1.3 dynamic rendering (null legacy `VkRenderPass`
/// and null `VkFramebuffer`).
#[inline]
fn is_dynamic_rendering_target(target: &RenderPassTarget) -> bool {
    target.base.render_pass == vk::RenderPass::null()
        && target.base.framebuffer == vk::Framebuffer::null()
}

/// Remapped clear mask and clear values produced when fusing a
/// [`PendingRenderPassClear`] into a draw [`RenderPassTarget`].
#[derive(Clone, Copy)]
struct FusedClearPlan {
    /// Clear bitmask remapped into the draw target's attachment indices
    /// (bits `0..8` for color slots, bit `8` for depth, bit `9` for stencil).
    clear_mask: u16,
    /// Clear values aligned to the draw target's attachment indices
    /// (`0..MAX_COLOR_ATTACHMENTS` for color slots, `MAX_COLOR_ATTACHMENTS` for DS).
    clear_values: [vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1],
}

/// Deferred full-target render-pass clear accumulated before the first draw on
/// matching (or dynamic-rendering superset) attachments so consecutive color
/// and depth/stencil clears coalesce into a single render-pass / dynamic-rendering
/// begin with `LOAD_OP_CLEAR` (enabling Intel Gen12+ `HiZ` and `CCS_E`
/// fast-clears and eliminating `LOAD_OP_LOAD` DRAM bandwidth).
#[derive(Clone)]
struct PendingRenderPassClear {
    target: RenderPassTarget,
    clear_values: [vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1],
    color_cells: [Option<ImageUseCell>; MAX_COLOR_ATTACHMENTS],
    color_full_image: [bool; MAX_COLOR_ATTACHMENTS],
    ds_cell: Option<ImageUseCell>,
    ds_full_image: bool,
}

impl PendingRenderPassClear {
    /// Whether the image behind `cell` is one of the attachments.
    fn touches(&self, cell: &ImageLayoutCell) -> bool {
        self.color_cells
            .iter()
            .chain([&self.ds_cell])
            .flatten()
            .any(|attachment| attachment.is_same(cell))
    }

    /// Create an empty dynamic-rendering [`Self`] matching `target`'s extent,
    /// layer count, and sample count, ready to accept cleared attachments via
    /// [`Self::try_merge_dr`].
    fn new_dr_empty(target: &RenderPassTarget) -> Self {
        Self {
            target: RenderPassTarget {
                base: ActiveRenderPass {
                    render_pass: vk::RenderPass::null(),
                    rp_key: RenderPassKey {
                        color_count: 0,
                        color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
                        depth_stencil_format: vk::Format::UNDEFINED,
                        samples: target.base.rp_key.samples,
                        clear_mask: 0,
                        general_subpass_mask: 0,
                    },
                    framebuffer: vk::Framebuffer::null(),
                    extent: target.base.extent,
                },
                layers: target.layers,
                color_views: [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS],
                color_images: [vk::Image::null(); MAX_COLOR_ATTACHMENTS],
                color_layouts: [vk::ImageLayout::GENERAL; MAX_COLOR_ATTACHMENTS],
                ds_view: vk::ImageView::null(),
                ds_image: vk::Image::null(),
                ds_aspect: vk::ImageAspectFlags::empty(),
                ds_layout: vk::ImageLayout::GENERAL,
            },
            clear_values: [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1],
            color_cells: std::array::from_fn(|_| None),
            color_full_image: [false; MAX_COLOR_ATTACHMENTS],
            ds_cell: None,
            ds_full_image: false,
        }
    }

    /// Record that submission `sub_id` uses all attachments of this clear.
    fn note_used(&self, sub_id: u64) {
        for cell in self.color_cells.iter().chain([&self.ds_cell]).flatten() {
            cell.note_used(sub_id);
        }
    }

    /// Attempt to merge a dynamic-rendering full-attachment clear into `self`
    /// (same extent, layer count, and sample count; disjoint or overwriting
    /// attachment views with no cross-view image aliasing).
    ///
    /// Transactional: returns `false` without mutating `self` if incompatible.
    #[allow(clippy::too_many_arguments)]
    fn try_merge_dr(
        &mut self,
        target: &RenderPassTarget,
        color_cells: &[Option<ImageUseCell>; MAX_COLOR_ATTACHMENTS],
        color_full_image: [bool; MAX_COLOR_ATTACHMENTS],
        ds_cell: Option<&ImageUseCell>,
        ds_full_image: bool,
        clear_bit_mask: u16,
        color_slot: Option<(usize, vk::ClearValue)>,
        ds_clear: Option<(bool, f32, bool, u32)>,
    ) -> bool {
        if !is_dynamic_rendering_target(&self.target) || !is_dynamic_rendering_target(target) {
            return false;
        }
        if self.target.base.extent != target.base.extent
            || self.target.layers != target.layers
            || self.target.base.rp_key.samples != target.base.rp_key.samples
        {
            return false;
        }

        let existing_mask = self.target.base.rp_key.clear_mask;
        let has_existing_ds = (existing_mask & 0x300) != 0;

        // Validate incoming color clear (if any) and resolve destination slot.
        let planned_color: Option<(usize, usize, vk::ClearValue)> = if let Some((src_slot, val)) =
            color_slot
        {
            if src_slot >= MAX_COLOR_ATTACHMENTS || (clear_bit_mask & (1u16 << src_slot)) == 0 {
                return false;
            }
            let src_view = target.color_views[src_slot];
            let src_img = target.color_images[src_slot];
            let src_fmt = target.base.rp_key.color_formats[src_slot];
            if src_view == vk::ImageView::null() || src_fmt == vk::Format::UNDEFINED {
                return false;
            }
            if has_existing_ds && src_img != vk::Image::null() && self.target.ds_image == src_img {
                return false;
            }
            let mut existing_slot = None;
            for i in 0..MAX_COLOR_ATTACHMENTS {
                if (existing_mask & (1u16 << i)) == 0 {
                    continue;
                }
                if self.target.color_views[i] == src_view {
                    if self.target.color_images[i] != src_img
                        || self.target.base.rp_key.color_formats[i] != src_fmt
                    {
                        return false;
                    }
                    existing_slot = Some(i);
                    break;
                }
                if src_img != vk::Image::null() && self.target.color_images[i] == src_img {
                    // Different image view aliasing the same backing image.
                    return false;
                }
            }
            let dst_slot = if let Some(slot) = existing_slot {
                slot
            } else if (existing_mask & (1u16 << src_slot)) == 0 {
                src_slot
            } else {
                let Some(free) =
                    (0..MAX_COLOR_ATTACHMENTS).find(|&i| (existing_mask & (1u16 << i)) == 0)
                else {
                    return false;
                };
                free
            };
            Some((src_slot, dst_slot, val))
        } else {
            None
        };

        // Validate incoming depth/stencil clear (if any).
        let incoming_ds_bits = clear_bit_mask & 0x300;
        let planned_ds = if let Some((set_d, d_val, set_s, s_val)) = ds_clear {
            if incoming_ds_bits == 0 {
                return false;
            }
            let src_ds_view = target.ds_view;
            let src_ds_img = target.ds_image;
            let src_ds_fmt = target.base.rp_key.depth_stencil_format;
            if src_ds_view == vk::ImageView::null() || src_ds_fmt == vk::Format::UNDEFINED {
                return false;
            }
            if src_ds_img != vk::Image::null() {
                for (i, &img) in self.target.color_images.iter().enumerate() {
                    if (existing_mask & (1u16 << i)) != 0 && img == src_ds_img {
                        return false;
                    }
                }
                if let Some((src_slot, _, _)) = planned_color {
                    if target.color_images[src_slot] == src_ds_img {
                        return false;
                    }
                }
            }
            if has_existing_ds
                && (self.target.ds_view != src_ds_view
                    || self.target.ds_image != src_ds_img
                    || self.target.base.rp_key.depth_stencil_format != src_ds_fmt
                    || self.target.ds_aspect != target.ds_aspect)
            {
                return false;
            }
            Some((set_d, d_val, set_s, s_val))
        } else {
            None
        };

        if planned_color.is_none() && planned_ds.is_none() {
            return false;
        }

        // Commit validated changes.
        if let Some((src_slot, dst_slot, val)) = planned_color {
            self.target.color_views[dst_slot] = target.color_views[src_slot];
            self.target.color_images[dst_slot] = target.color_images[src_slot];
            self.target.color_layouts[dst_slot] = target.color_layouts[src_slot];
            self.target.base.rp_key.color_formats[dst_slot] =
                target.base.rp_key.color_formats[src_slot];
            let next_count = u8::try_from(dst_slot + 1).unwrap_or(8);
            self.target.base.rp_key.color_count =
                self.target.base.rp_key.color_count.max(next_count);
            self.target.base.rp_key.clear_mask |= 1u16 << dst_slot;
            self.clear_values[dst_slot] = val;
            self.color_cells[dst_slot].clone_from(&color_cells[src_slot]);
            self.color_full_image[dst_slot] = color_full_image[src_slot];
        }
        if let Some((set_d, d_val, set_s, s_val)) = planned_ds {
            self.target.ds_view = target.ds_view;
            self.target.ds_image = target.ds_image;
            self.target.ds_aspect = target.ds_aspect;
            self.target.ds_layout = target.ds_layout;
            self.target.base.rp_key.depth_stencil_format = target.base.rp_key.depth_stencil_format;
            self.target.base.rp_key.clear_mask |= incoming_ds_bits;
            // SAFETY: `depth_stencil` is always valid to read/write in the DS slot.
            let mut ds = unsafe { self.clear_values[MAX_COLOR_ATTACHMENTS].depth_stencil };
            if set_d {
                ds.depth = d_val;
            }
            if set_s {
                ds.stencil = s_val;
            }
            self.clear_values[MAX_COLOR_ATTACHMENTS] = vk::ClearValue { depth_stencil: ds };
            self.ds_cell = ds_cell.cloned();
            self.ds_full_image = ds_full_image;
        }
        true
    }

    /// Whether a render pass with key `target` can perform this clear through its load
    /// ops.
    ///
    /// Not if the pass also samples a cleared attachment: ordering the clear before
    /// those reads would then take a barrier inside the pass, where Vulkan only allows
    /// framebuffer-local ones (`vkCmdPipelineBarrier` VUIDs 07890, 07891, and 09553).
    /// A separate clear is ordered by inter-pass synchronization instead.
    const fn fuses_with(&self, target: &RenderPassKey) -> bool {
        // Depth and stencil have separate clear bits but share one layout bit.
        let mut cleared = self.target.base.rp_key.clear_mask & 0xff;
        if self.target.base.rp_key.clear_mask & 0x300 != 0 {
            cleared |= 1 << 8;
        }
        cleared & target.general_subpass_mask == 0
    }

    /// Plan fusing `self` into `target`.
    ///
    /// - For legacy `VkRenderPass` targets, requires exact attachment equality
    ///   (`is_same_attachments`) and no feedback-loop sampling (`fuses_with`).
    /// - For Vulkan 1.3 dynamic-rendering targets, supports **subset clear
    ///   fusion**: succeeds whenever `target` has the same extent, layer count,
    ///   and sample count, binds EVERY pending cleared attachment view (with
    ///   matching image & format and without sampling any cleared attachment in
    ///   the pass), and returns the clear bitmask and clear values remapped to
    ///   `target`'s attachment slot indices.
    fn plan_fusion(&self, target: &RenderPassTarget) -> Option<FusedClearPlan> {
        let pc_mask = self.target.base.rp_key.clear_mask;
        if pc_mask == 0 {
            return None;
        }
        if !is_dynamic_rendering_target(&self.target) || !is_dynamic_rendering_target(target) {
            return (self.target.is_same_attachments(target)
                && self.fuses_with(&target.base.rp_key))
            .then_some(FusedClearPlan {
                clear_mask: pc_mask,
                clear_values: self.clear_values,
            });
        }

        if self.target.base.extent != target.base.extent
            || self.target.layers != target.layers
            || self.target.base.rp_key.samples != target.base.rp_key.samples
        {
            return None;
        }

        let pc_color_count =
            usize::from(self.target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        let dst_color_count =
            usize::from(target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        let mut remapped_mask = 0u16;
        let mut remapped_values = [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1];

        for src_i in 0..pc_color_count {
            if (pc_mask & (1u16 << src_i)) == 0 {
                continue;
            }
            let src_view = self.target.color_views[src_i];
            let src_img = self.target.color_images[src_i];
            let src_fmt = self.target.base.rp_key.color_formats[src_i];
            if src_view == vk::ImageView::null() || src_fmt == vk::Format::UNDEFINED {
                return None;
            }
            let dst_i = (0..dst_color_count).find(|&j| {
                target.color_views[j] == src_view
                    && target.color_images[j] == src_img
                    && target.base.rp_key.color_formats[j] == src_fmt
            })?;
            // Reject feedback-loop sampling of the cleared color attachment.
            if (target.base.rp_key.general_subpass_mask & (1u16 << dst_i)) != 0 {
                return None;
            }
            // Reject duplicate image bindings across slots or cross-aliasing with DS.
            if src_img != vk::Image::null()
                && (target.ds_image == src_img
                    || (0..dst_color_count)
                        .any(|j| j != dst_i && target.color_images[j] == src_img))
            {
                return None;
            }
            remapped_mask |= 1u16 << dst_i;
            remapped_values[dst_i] = self.clear_values[src_i];
        }

        let clear_d = (pc_mask & (1u16 << 8)) != 0;
        let clear_s = (pc_mask & (1u16 << 9)) != 0;
        if clear_d || clear_s {
            if self.target.ds_view == vk::ImageView::null()
                || target.ds_view != self.target.ds_view
                || target.ds_image != self.target.ds_image
                || target.base.rp_key.depth_stencil_format
                    != self.target.base.rp_key.depth_stencil_format
                || (clear_d && !target.ds_aspect.contains(vk::ImageAspectFlags::DEPTH))
                || (clear_s && !target.ds_aspect.contains(vk::ImageAspectFlags::STENCIL))
            {
                return None;
            }
            // Reject feedback-loop sampling of the cleared depth/stencil attachment.
            if (target.base.rp_key.general_subpass_mask & (1u16 << 8)) != 0 {
                return None;
            }
            if target.ds_image != vk::Image::null()
                && target.color_images[..dst_color_count].contains(&target.ds_image)
            {
                return None;
            }
            remapped_mask |= pc_mask & 0x300;
            remapped_values[MAX_COLOR_ATTACHMENTS] = self.clear_values[MAX_COLOR_ATTACHMENTS];
        }

        Some(FusedClearPlan {
            clear_mask: remapped_mask,
            clear_values: remapped_values,
        })
    }

    /// Pack active attachment clear values in `VkRenderPass` attachment order
    /// (non-`UNDEFINED` color slots `0..color_count`, followed by optional DS).
    fn pack_clear_values(&self) -> ([vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1], usize) {
        let mut out = [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1];
        let mut n = 0usize;
        for i in 0..usize::from(self.target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS) {
            if self.target.base.rp_key.color_formats[i] != vk::Format::UNDEFINED {
                out[n] = self.clear_values[i];
                n += 1;
            }
        }
        if self.target.base.rp_key.has_depth_stencil() {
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
    /// Whether rasterizer discard is enabled (`None` = unset).
    pub discard: Option<bool>,
    /// True when the previous draw skipped fragment dynamic states due to
    /// static (non-dynamic) `rasterizer_discard`.
    pub static_discard: bool,
    /// Raw `VkCullModeFlags`.
    pub cull_mode_raw: u32,
    /// Raw `VkFrontFace`.
    pub front_face_raw: i32,
    /// Raw `VkPrimitiveTopology`.
    pub topology_raw: i32,
    /// Clamped dynamic line width bits (`vkCmdSetLineWidth`).
    pub line_width_bits: u32,
    /// Raw `VkPolygonMode` (EDS3).
    pub polygon_mode_raw: i32,
    /// Dynamic depth clamp enable (EDS3).
    pub depth_clamp: bool,
    /// Dynamic `[-1, 1]` depth clip control (EDS3).
    pub negative_one_to_one: bool,
    /// Dynamic tessellation patch control points (`0` = unset, `>= 1` = set).
    pub patch_control_points: u32,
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
    /// Dynamic logic-op enable (EDS3).
    pub logic_op_enable: bool,
    /// Raw `VkLogicOp` (EDS2 `logicOp`).
    pub logic_op_raw: i32,
    /// Dynamic alpha-to-coverage enable (EDS3).
    pub alpha_to_coverage: bool,
    /// Dynamic alpha-to-one enable (EDS3).
    pub alpha_to_one: bool,
    /// Number of color attachments last configured by EDS3 color blend commands (`0` = unset).
    pub color_count: u8,
    /// Per-slot `vk::Bool32` color blend enables (`0..color_count`).
    pub color_blend_enables: [u32; MAX_COLOR_ATTACHMENTS],
    /// Per-slot sanitized color blend equations (`0..color_count`) encoded as
    /// `[src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op]`.
    pub color_blend_eqs: [[i32; 6]; MAX_COLOR_ATTACHMENTS],
    /// `(pipeline_instance_tag, blend_eq_gen)` for which `color_blend_eqs` was
    /// last emitted (skipping equation construction when only write mask or
    /// blend enable toggles).
    pub blend_eq_stamp: (u64, u64),
    /// Per-slot raw `VkColorComponentFlags` write masks (`0..color_count`).
    pub color_write_masks: [u32; MAX_COLOR_ATTACHMENTS],
}

impl Default for BoundDynamicGraphicsState {
    fn default() -> Self {
        Self {
            vp_count: 0,
            viewports: [[0; 6]; 16],
            scissors: [vk::Rect2D::default(); 16],
            depth_bias: [0; 3],
            depth_bias_enable: false,
            discard: None,
            static_discard: false,
            cull_mode_raw: 0,
            front_face_raw: 0,
            topology_raw: 0,
            line_width_bits: 0,
            polygon_mode_raw: 0,
            depth_clamp: false,
            negative_one_to_one: false,
            patch_control_points: 0,
            depth_test: false,
            depth_write: false,
            depth_compare_raw: 0,
            stencil_test: false,
            stencil_front_ops: [0; 4],
            stencil_back_ops: [0; 4],
            stencil_front_vals: [0; 3],
            stencil_back_vals: [0; 3],
            primitive_restart: false,
            blend_constant: [0; 4],
            logic_op_enable: false,
            logic_op_raw: 0,
            alpha_to_coverage: false,
            alpha_to_one: false,
            color_count: 0,
            color_blend_enables: [0; MAX_COLOR_ATTACHMENTS],
            color_blend_eqs: [[0; 6]; MAX_COLOR_ATTACHMENTS],
            blend_eq_stamp: (0, 0),
            color_write_masks: [0; MAX_COLOR_ATTACHMENTS],
        }
    }
}

/// Capacity of the persistently-mapped host-cached readback snapshot ring (32 MiB).
const READBACK_RING_CAPACITY: usize = 32 * 1024 * 1024;
/// Maximum single buffer readback snapshot size accepted by the ring (2 MiB, the
/// most that the GPU crate's buffers copy early per sync).
pub(crate) const READBACK_MAX_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;
/// Byte alignment for every slice allocated inside [`ReadbackRing`].
const READBACK_ALIGN: usize = 256;
/// Retired snapshots that a [`ReadbackRing`] keeps for reads of the same bytes.
pub(crate) const READBACK_MAX_RETIRED_SLICES: usize = 32;

/// Lock-free count of readback snapshots dropped because [`ReadbackRing`] had
/// no contiguous room (`reserve_ring_span` returned `None`).
static RB_RING_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lock-free count of queued readback snapshots across active recorders so
/// `wait_sync` / `pre_frame` skip locking [`ReadbackRing`] when zero snapshots
/// are pending.
static PENDING_READBACK_SNAPSHOTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Whether [`ReadbackRing::untagged`] may be set, so that nobody has to lock the ring to
/// find out that it is not.
static READBACK_SNAPSHOT_UNTAGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Callback invoked with copied snapshot bytes once a GPU readback retires.
pub type ReadbackRetireCallback = Box<dyn FnOnce(&[u8]) + Send>;

type RetiredReadbackJob = (std::sync::Arc<[u8]>, ReadbackRetireCallback);

/// The last snapshot, until the buffer registry says which buffer it is of. The recorder
/// only knows its `VkBuffer`, which another buffer may get later on.
struct UntaggedSnapshot {
    sub_id: u64,
    ring_offset: usize,
    src: vk::Buffer,
    src_offset: usize,
    size: usize,
    /// `VulkanDevice::bda_write_gen_fast` when the snapshot was recorded.
    raw_gen: u64,
}

/// Snapshot to keep once submission `sub_id` retires.
struct SnapshotTag {
    sub_id: u64,
    ring_offset: usize,
    handle: BufferHandle,
    src_offset: usize,
}

/// Bytes at `src_offset` of buffer `handle`, copied by submission `sub_id`.
struct RetiredSlice {
    sub_id: u64,
    handle: BufferHandle,
    src_offset: usize,
    bytes: std::sync::Arc<[u8]>,
}

/// Persistently-mapped host-cached (`GpuToCpu`) memory of a [`ReadbackRing`].
struct ReadbackStorage {
    buffer: vk::Buffer,
    allocation: crate::memory::Allocation,
    mapped_ptr: *mut u8,
    capacity: usize,
}

// SAFETY: `mapped_ptr` points into the persistently-mapped Vulkan allocation
// owned by `allocation`, accessed exclusively while holding the ring's mutex.
unsafe impl Send for ReadbackStorage {}

impl ReadbackStorage {
    fn new(device: &VulkanDevice, capacity: usize) -> Result<Self, VulkanError> {
        let (buffer, allocation) = device.create_host_buffer(
            capacity,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;
        let mapped_ptr = allocation
            .mapped_ptr()
            .expect("GpuToCpu readback ring mapped")
            .as_ptr()
            .cast::<u8>();
        Ok(Self {
            buffer,
            allocation,
            mapped_ptr,
            capacity,
        })
    }
}

/// Ring buffer carrying immutable GPU buffer readback snapshots across in-flight
/// submissions.
///
/// Shared by the `CommandRecorder`, which fills it, and the `vk-readback-watch`
/// thread, which empties it without waiting for the recorder. Its mutex is only ever
/// locked briefly, and may be locked while holding `CommandRecorder` but not the other
/// way around.
///
/// Retired snapshots are copied out of the ring at once (freeing ring space
/// immediately) and dispatched FIFO on a dedicated lazily-spawned worker thread so
/// `on_retire` callbacks NEVER run while holding this ring, `CommandRecorder` or a
/// caller's `Buffer::external_flush` locks.
#[derive(Default)]
pub(crate) struct ReadbackRing {
    /// Allocated for the first snapshot.
    storage: Option<ReadbackStorage>,
    /// FIFO queue of active `(offset, aligned_len)` reservations awaiting retirement.
    live_spans: VecDeque<(usize, usize)>,
    /// Snapshots on the GPU with the submissions that carry them, oldest first.
    pending_retires: VecDeque<(u64, PendingReadback)>,
    /// See [`Self::tag_snapshot`].
    untagged: Option<UntaggedSnapshot>,
    /// Snapshots not yet retired that belong into `retired_slices`, oldest first.
    tags: VecDeque<SnapshotTag>,
    /// Up to [`READBACK_MAX_RETIRED_SLICES`] retired snapshots, oldest first.
    retired_slices: VecDeque<RetiredSlice>,
    /// FIFO channel to the single `vk-readback-retire` callback thread so
    /// overlapping buffer write-backs always retire in strict submission order.
    retire_tx: Option<std::sync::mpsc::Sender<RetiredReadbackJob>>,
    /// Lazily-spawned FIFO callback worker joined cleanly in [`Self::destroy`].
    retire_worker: Option<std::thread::JoinHandle<()>>,
}

impl ReadbackRing {
    /// Start the single FIFO retirement callback worker (`vk-readback-retire`).
    fn start_workers(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel::<RetiredReadbackJob>();
        self.retire_worker = std::thread::Builder::new()
            .name("vk-readback-retire".to_owned())
            .spawn(move || {
                while let Ok((bytes, on_retire)) = rx.recv() {
                    on_retire(&bytes);
                }
            })
            .ok();
        self.retire_tx = self.retire_worker.as_ref().map(|_| tx);
    }

    /// Give the ring its memory and start the fast/bulk callback workers.
    fn attach(&mut self, storage: ReadbackStorage) {
        self.start_workers();
        self.storage = Some(storage);
    }

    /// Buffer the snapshots are copied into, once there is one.
    fn buffer(&self) -> Option<vk::Buffer> {
        self.storage.as_ref().map(|storage| storage.buffer)
    }

    /// Reserve a 256-byte-aligned contiguous slice for `size` bytes, returning
    /// its starting byte offset or `None` when the ring has no contiguous room.
    fn reserve(&mut self, size: usize) -> Option<usize> {
        let capacity = self.storage.as_ref()?.capacity;
        try_reserve_ring_span(&mut self.live_spans, capacity, size, &RB_RING_DROPPED)
    }

    /// Undo the most recent reservation (only on command-recording failure).
    fn cancel_last(&mut self) {
        let _ = self.live_spans.pop_back();
    }

    /// Release the oldest reservation once its snapshot bytes have been copied out.
    fn release_front(&mut self, expected_offset: usize) {
        if let Some((off, _)) = self.live_spans.pop_front() {
            debug_assert_eq!(off, expected_offset);
        }
    }

    /// Take over the snapshots of submission `sub_id`, which is on the GPU and newer than
    /// all before, and make `signal` follow it. Both happen under the ring's lock, so
    /// nobody sees one without the other.
    fn queue_retires(
        &mut self,
        signal: &ReadbackWatchSignal,
        sub_id: u64,
        readbacks: &mut Vec<PendingReadback>,
    ) {
        self.pending_retires
            .extend(readbacks.drain(..).map(|readback| (sub_id, readback)));
        signal.signal_target(sub_id);
    }

    /// Hand out the snapshots of all submissions up to `sub_id`, which the GPU is done
    /// with, and release their part of the ring without holding `ring`'s mutex across
    /// heap allocations, multi-MiB copies, or callback sends.
    fn retire_through_unlocked(
        ring: &parking_lot::Mutex<Self>,
        device: &VulkanDevice,
        signal: &ReadbackWatchSignal,
        sub_id: u64,
    ) {
        let _serial = signal.retire_serial.lock();
        loop {
            let next = {
                let mut guard = ring.lock();
                if guard
                    .pending_retires
                    .front()
                    .is_none_or(|&(sub, _)| sub > sub_id)
                {
                    None
                } else if let Some((copy_sub_id, readback)) = guard.pending_retires.pop_front() {
                    PENDING_READBACK_SNAPSHOTS.fetch_sub(1, std::sync::atomic::Ordering::Release);
                    if let Some(storage) = &guard.storage {
                        device.invalidate_allocation(
                            &storage.allocation,
                            readback.ring_offset as u64,
                            readback.size as u64,
                        );
                        // SAFETY: `_serial` serializes retirements and prevents `destroy`
                        // from freeing `storage` until this copy finishes; the GPU has
                        // completed `copy_sub_id`, non-coherent memory was invalidated
                        // above, and `[ring_offset..ring_offset+size]` stays pinned in
                        // `live_spans` until `release_front` below.
                        let src_ptr =
                            unsafe { storage.mapped_ptr.add(readback.ring_offset) }.cast_const();
                        Some((copy_sub_id, readback, src_ptr))
                    } else {
                        Some((copy_sub_id, readback, std::ptr::null()))
                    }
                } else {
                    None
                }
            };
            let Some((copy_sub_id, readback, src_ptr)) = next else {
                break;
            };
            if src_ptr.is_null() {
                continue;
            }
            // Copy snapshot bytes outside `ring`'s mutex so `gal-render` (`reserve` /
            // `tag_snapshot`) and guest reads (`find_retired_slice`) never stall behind
            // multi-MiB heap allocations or memcpy sweeps.
            // SAFETY: see above — `src_ptr` is valid for `readback.size` bytes and
            // exclusively owned until `release_front` runs under `ring.lock()`.
            let bytes = std::sync::Arc::<[u8]>::from(unsafe {
                std::slice::from_raw_parts(src_ptr, readback.size)
            });
            let tx = {
                let mut guard = ring.lock();
                guard.release_front(readback.ring_offset);
                guard.retain_retired(copy_sub_id, readback.ring_offset, &bytes);
                guard.retire_sender_for(bytes.len())
            };
            if let Some(tx) = tx {
                let _ = tx.send((bytes, readback.on_retire));
            }
        }
        signal.retire_through(sub_id);
    }

    /// Tell the ring that its last snapshot, which submission `sub_id` copies from
    /// `[src_offset, src_offset + size)` of `src`, is one of buffer `handle`, and that it
    /// should be kept for [`Self::find_retired_slice`]. Pass `None` to not keep it.
    ///
    /// Returns the `VulkanDevice::bda_write_gen_fast` of when it was recorded, or `None`
    /// if it will not be kept, or if the last snapshot is another one.
    pub(crate) fn tag_snapshot(
        &mut self,
        src: vk::Buffer,
        src_offset: usize,
        size: usize,
        sub_id: u64,
        handle: Option<BufferHandle>,
    ) -> Option<u64> {
        let snapshot = self.untagged.take_if(|last| {
            (last.src, last.src_offset, last.size, last.sub_id) == (src, src_offset, size, sub_id)
        });
        if self.untagged.is_none() {
            READBACK_SNAPSHOT_UNTAGGED.store(false, std::sync::atomic::Ordering::Release);
        }
        let (snapshot, handle) = snapshot.zip(handle)?;
        self.tags.push_back(SnapshotTag {
            sub_id,
            ring_offset: snapshot.ring_offset,
            handle,
            src_offset,
        });
        Some(snapshot.raw_gen)
    }

    /// Keep `bytes`, the snapshot that submission `sub_id` copied to `ring_offset`, if it
    /// was tagged.
    fn retain_retired(&mut self, sub_id: u64, ring_offset: usize, bytes: &std::sync::Arc<[u8]>) {
        // Retired before it got its tag.
        self.untagged
            .take_if(|last| (last.sub_id, last.ring_offset) == (sub_id, ring_offset));
        let is_tag = |tag: &SnapshotTag| (tag.sub_id, tag.ring_offset) == (sub_id, ring_offset);
        let Some(index) = self.tags.iter().position(is_tag) else {
            return;
        };
        // Those before it are of snapshots that were never submitted.
        let Some(tag) = self.tags.drain(..=index).next_back() else {
            return;
        };
        let end = tag.src_offset + bytes.len();
        self.retired_slices.retain(|old| {
            old.handle != tag.handle
                || old.src_offset < tag.src_offset
                || old.src_offset + old.bytes.len() > end
        });
        if self.retired_slices.len() >= READBACK_MAX_RETIRED_SLICES {
            self.retired_slices.pop_front();
        }
        self.retired_slices.push_back(RetiredSlice {
            sub_id,
            handle: tag.handle,
            src_offset: tag.src_offset,
            bytes: std::sync::Arc::clone(bytes),
        });
    }

    /// Newest retired snapshot that contains `[offset, offset + len)` of buffer `handle`,
    /// with the position of `offset` in it, unless a submission before `min_valid_sub`
    /// copied it.
    pub(crate) fn find_retired_slice(
        &self,
        handle: BufferHandle,
        offset: usize,
        len: usize,
        min_valid_sub: u64,
    ) -> Option<(std::sync::Arc<[u8]>, usize)> {
        self.retired_slices.iter().rev().find_map(|slice| {
            if slice.handle != handle || slice.sub_id < min_valid_sub {
                return None;
            }
            let start = offset.checked_sub(slice.src_offset)?;
            let end = start.checked_add(len)?;
            (end <= slice.bytes.len()).then(|| (std::sync::Arc::clone(&slice.bytes), start))
        })
    }

    /// Drop everything kept of buffer `handle`, which is about to be destroyed.
    pub(crate) fn forget_buffer(&mut self, handle: BufferHandle) {
        self.tags.retain(|tag| tag.handle != handle);
        self.retired_slices.retain(|slice| slice.handle != handle);
    }

    /// Drop everything kept of any buffer.
    pub(crate) fn forget_all_buffers(&mut self) {
        self.untagged = None;
        self.tags.clear();
        self.retired_slices.clear();
    }

    /// Clone the FIFO retirement channel sender so retired jobs are sent
    /// outside the ring lock while strictly preserving submission order.
    fn retire_sender_for(
        &self,
        _size: usize,
    ) -> Option<std::sync::mpsc::Sender<RetiredReadbackJob>> {
        self.retire_tx.clone()
    }

    /// Enqueue a retired snapshot's copied bytes + callback on the FIFO worker
    /// thread (never invokes `on_retire` on the calling thread).
    #[cfg(test)]
    fn dispatch_retired(&self, bytes: std::sync::Arc<[u8]>, on_retire: ReadbackRetireCallback) {
        if let Some(tx) = self.retire_sender_for(bytes.len()) {
            let _ = tx.send((bytes, on_retire));
        }
    }

    /// Close the retirement channel and join the callback worker so every
    /// dispatched callback finishes cleanly.
    fn join_workers(&mut self) {
        drop(self.retire_tx.take());
        if let Some(worker) = self.retire_worker.take() {
            let _ = worker.join();
        }
    }

    /// Wait for the callbacks that were dispatched and free the memory. The GPU must be
    /// done with it, and the ring's mutex must not be locked: callbacks may wait for a
    /// thread that polls the ring.
    fn destroy(mut self, device: &VulkanDevice) {
        self.join_workers();
        if let Some(storage) = self.storage.take() {
            device.destroy_buffer_alloc(storage.buffer, storage.allocation);
        }
    }
}

/// Returns whether any readback snapshots are currently pending GPU retirement.
#[inline]
#[must_use]
pub(crate) fn has_pending_readback_snapshots() -> bool {
    PENDING_READBACK_SNAPSHOTS.load(std::sync::atomic::Ordering::Acquire) > 0
}

/// Returns whether the last readback snapshot may still need
/// [`ReadbackRing::tag_snapshot`].
#[inline]
#[must_use]
pub(crate) fn has_untagged_readback_snapshot() -> bool {
    READBACK_SNAPSHOT_UNTAGGED.load(std::sync::atomic::Ordering::Acquire)
}

/// Hand the readback snapshots of GPU-retired submissions off to the dedicated
/// `vk-readback-retire` worker thread. Never blocks on the GPU, and with a timeline
/// semaphore never locks `CommandRecorder`, which may be busy recording for a while:
/// only the readback ring, and only once the oldest submission in `signal` is known to
/// be done. Never invokes `on_retire` synchronously.
///
/// # Errors
///
/// Returns [`VulkanError`] if the device is lost.
pub(crate) fn poll_retired_readbacks(
    device: &VulkanDevice,
    signal: &ReadbackWatchSignal,
) -> Result<(), VulkanError> {
    if !has_pending_readback_snapshots() {
        return Ok(());
    }
    let Some(oldest) = signal.oldest_pending() else {
        return Ok(());
    };
    let sem = device.timeline_semaphore();
    if sem == vk::Semaphore::null() {
        return device.recorder().reclaim(device, false);
    }
    // SAFETY: `sem` is a live timeline semaphore of `device`; reading it needs no
    // external synchronization.
    let cur = unsafe { device.device().get_semaphore_counter_value(sem) }?;
    if cur >= oldest {
        device.set_retired_submission_id_fast(cur);
        ReadbackRing::retire_through_unlocked(device.readback_ring(), device, signal, cur);
    }
    Ok(())
}

/// Tracks the submissions whose readback snapshots were not handed out yet, and
/// wakes the `vk-readback-watch` thread when there is one to follow.
pub(crate) struct ReadbackWatchSignal {
    state: parking_lot::Mutex<ReadbackWatchState>,
    wake: parking_lot::Condvar,
    /// Serializes [`ReadbackRing::retire_through_unlocked`] and teardown so
    /// snapshots can be copied out of the ring without holding the ring mutex.
    retire_serial: parking_lot::Mutex<()>,
}

struct ReadbackWatchState {
    /// Submissions on the GPU carrying snapshots, oldest first. Other submissions
    /// are never listed, so the watcher sleeps through them.
    pending: VecDeque<u64>,
    /// Whether the watcher must exit.
    stopped: bool,
}

impl ReadbackWatchSignal {
    const fn new() -> Self {
        Self {
            state: parking_lot::Mutex::new(ReadbackWatchState {
                pending: VecDeque::new(),
                stopped: false,
            }),
            wake: parking_lot::Condvar::new(),
            retire_serial: parking_lot::Mutex::new(()),
        }
    }

    /// Ask the watcher to follow submission `sub_id`, which carries snapshots and is
    /// newer than every submission signaled before.
    fn signal_target(&self, sub_id: u64) {
        let mut state = self.state.lock();
        debug_assert!(state.pending.back().is_none_or(|&last| last < sub_id));
        state.pending.push_back(sub_id);
        drop(state);
        self.wake.notify_one();
    }

    /// Forget the submissions up to `sub_id`, whose snapshots are being handed out.
    fn retire_through(&self, sub_id: u64) {
        let mut state = self.state.lock();
        while state.pending.front().is_some_and(|&sub| sub <= sub_id) {
            state.pending.pop_front();
        }
        drop(state);
    }

    /// Oldest submission whose snapshots were not handed out yet.
    fn oldest_pending(&self) -> Option<u64> {
        self.state.lock().pending.front().copied()
    }

    /// Make the watcher exit, now or as soon as it starts.
    pub(crate) fn stop(&self) {
        self.state.lock().stopped = true;
        self.wake.notify_all();
    }

    /// Sleep until a submission carries snapshots and return the oldest one, or
    /// `None` once stopped.
    #[allow(clippy::significant_drop_tightening)]
    fn wait_oldest_pending(&self) -> Option<u64> {
        let mut state = self.state.lock();
        loop {
            if state.stopped {
                return None;
            }
            if let Some(&oldest) = state.pending.front() {
                return Some(oldest);
            }
            self.wake.wait(&mut state);
        }
    }
}

/// Body of the `vk-readback-watch` thread: hands readback snapshots to their
/// callbacks as soon as the GPU finishes the submission carrying them, instead of
/// at the next frame or guest sync wait. Never locks `CommandRecorder`. Requires a
/// timeline semaphore.
///
/// Returns once `signal` is stopped, the device goes away, or it is lost.
pub(crate) fn watch_retired_readbacks(
    device: &std::sync::Weak<VulkanDevice>,
    signal: &ReadbackWatchSignal,
) {
    while let Some(target) = signal.wait_oldest_pending() {
        let Some(dev) = device.upgrade() else {
            return;
        };
        if dev.is_shutting_down() {
            return;
        }
        let sems = [dev.timeline_semaphore()];
        let vals = [target];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: the timeline semaphore of `dev` is live, no locks are held, and the
        // timeout bounds how long a stop request goes unnoticed.
        match unsafe {
            dev.device()
                .wait_semaphores(&info, READBACK_WATCH_TIMEOUT_NS)
        } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => continue,
            Err(err) => {
                dev.note_device_lost(err, "readback watcher");
                return;
            }
        }
        if poll_retired_readbacks(&dev, signal).is_err() {
            return;
        }
    }
}

/// Reserve a span in `live_spans`, incrementing `dropped` whenever
/// [`reserve_ring_span`] returns `None`.
fn try_reserve_ring_span(
    live_spans: &mut VecDeque<(usize, usize)>,
    capacity: usize,
    size: usize,
    dropped: &std::sync::atomic::AtomicU64,
) -> Option<usize> {
    let Some(offset) = reserve_ring_span(live_spans, capacity, size) else {
        dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    let aligned_len = align_readback_len(size);
    live_spans.push_back((offset, aligned_len));
    Some(offset)
}

/// Round `size` up to the next multiple of [`READBACK_ALIGN`].
#[inline]
const fn align_readback_len(size: usize) -> usize {
    (size + (READBACK_ALIGN - 1)) & !(READBACK_ALIGN - 1)
}

/// Pure ring-allocation helper for [`ReadbackRing::reserve`]: finds a
/// contiguous `READBACK_ALIGN`-aligned byte offset in `[0..capacity)` that
/// does not overlap any active FIFO span in `live_spans`.
fn reserve_ring_span(
    live_spans: &VecDeque<(usize, usize)>,
    capacity: usize,
    size: usize,
) -> Option<usize> {
    if size == 0 || size > READBACK_MAX_SNAPSHOT_BYTES {
        return None;
    }
    let aligned_len = align_readback_len(size);
    if aligned_len > capacity {
        return None;
    }
    let Some(&(tail, _)) = live_spans.front() else {
        return Some(0);
    };
    let &(last_off, last_len) = live_spans.back()?;
    let head = last_off.checked_add(last_len)?;
    if last_off >= tail {
        // Active spans occupy `[tail..head)` without wrapping.
        if head
            .checked_add(aligned_len)
            .is_some_and(|end| end <= capacity)
        {
            Some(head)
        } else if aligned_len <= tail {
            Some(0)
        } else {
            None
        }
    } else {
        // Already wrapped: older spans in `[tail..capacity)`, newer in `[0..head)`.
        if head.checked_add(aligned_len).is_some_and(|end| end <= tail) {
            Some(head)
        } else {
            None
        }
    }
}

/// Callback invoked once the submission carrying a readback snapshot retires.
struct PendingReadback {
    ring_offset: usize,
    size: usize,
    _sync_id: u64,
    on_retire: ReadbackRetireCallback,
}

/// Copy of a [`PendingReadback`] into the readback ring that is not recorded yet.
#[derive(Clone, Copy)]
struct ReadbackCopy {
    src: vk::Buffer,
    src_offset: u64,
    ring_offset: u64,
    size: u64,
}

/// Size of each persistently-mapped staging chunk (16 MiB).
const STAGING_CHUNK_SIZE: usize = 16 * 1024 * 1024;
/// Maximum single upload sub-allocated from the staging ring (8 MiB).
const STAGING_MAX_SUBALLOC: usize = STAGING_CHUNK_SIZE / 2;
/// Number of idle staging chunks that the free pool always retains (64 MiB).
const STAGING_RETAINED_CHUNKS: usize = 4;
/// Same number on >= 8 GiB UMA systems (96 MiB).
const STAGING_RETAINED_CHUNKS_UMA: usize = 6;
/// Number of idle staging chunks retained after bursts of uploads on GPUs with >= 8 GiB
/// of VRAM (128 MiB).
const STAGING_BURST_RETAINED_CHUNKS: usize = 8;
/// Frames after which one of the additional chunks that a burst took is released.
const STAGING_RETENTION_DECAY_FRAMES: u32 = 120;
/// Usable physical RAM threshold representing an >= 8 GiB host (accounts for
/// BIOS/iGPU stolen memory reducing reported `ullTotalPhys` slightly below 8 GiB).
const UMA_LARGE_RAM_THRESHOLD_BYTES: u64 = 7 * 1024 * 1024 * 1024;
/// Size of the VRAM heap of a GPU with >= 8 GiB, of which drivers hide a part as well.
const LARGE_VRAM_THRESHOLD_BYTES: u64 = 7 * 1024 * 1024 * 1024;

/// How many idle staging chunks to retain: as many as were recently needed at once, so that
/// streaming does not keep allocating and freeing them, within the limits of the device.
#[derive(Clone, Copy, Debug)]
struct StagingRetention {
    min: usize,
    max: usize,
    /// Most chunks in use at once, as of `peak_frame`.
    peak: usize,
    peak_frame: u32,
}

impl StagingRetention {
    const fn new(vram_bytes: u64, is_large_uma: bool) -> Self {
        let (min, max) = if is_large_uma {
            (STAGING_RETAINED_CHUNKS_UMA, STAGING_RETAINED_CHUNKS_UMA)
        } else if vram_bytes >= LARGE_VRAM_THRESHOLD_BYTES {
            (STAGING_RETAINED_CHUNKS, STAGING_BURST_RETAINED_CHUNKS)
        } else {
            (STAGING_RETAINED_CHUNKS, STAGING_RETAINED_CHUNKS)
        };
        Self {
            min,
            max,
            peak: min,
            peak_frame: 0,
        }
    }

    /// Number of idle chunks to retain in `frame`.
    fn limit(&self, frame: u32) -> usize {
        let decay = frame.saturating_sub(self.peak_frame) / STAGING_RETENTION_DECAY_FRAMES;
        self.peak.saturating_sub(decay as usize).max(self.min)
    }

    /// Note that `in_use` chunks are in use at once in `frame`.
    fn note_demand(&mut self, in_use: usize, frame: u32) {
        let in_use = in_use.min(self.max);
        if in_use >= self.limit(frame) {
            self.peak = in_use;
            self.peak_frame = frame;
        }
    }

    /// Forget earlier bursts.
    const fn reset(&mut self) {
        self.peak = self.min;
    }
}

/// Staging bytes queued for prologue uploads that trigger a submission, so scene
/// loads recycle staging chunks instead of piling up host memory.
const PROLOGUE_FLUSH_BYTES: usize = 64 * 1024 * 1024;
/// Same limit while a render pass is open and submitting would split it.
const PROLOGUE_FLUSH_BYTES_IN_PASS: usize = 256 * 1024 * 1024;

/// Tracked accesses above which back-to-back dispatches get a barrier anyway,
/// keeping the overlap check cheap.
const MAX_TRACKED_COMPUTE_ACCESSES: usize = 128;

/// Maximum staging mirror `VkBufferView` handles cached per 16 MiB [`StagingChunk`].
const MAX_STAGING_MIRROR_VIEWS_PER_CHUNK: usize = 2_048;

/// Key within one [`StagingChunk`] for cached staging mirror `VkBufferView` handles:
/// `(offset, aligned_len, format)`.
type StagingMirrorViewKey = (u64, u64, vk::Format);
type StagingMirrorViewMap =
    HashMap<StagingMirrorViewKey, vk::BufferView, BuildHasherDefault<FastDescKeyHasher>>;

/// A persistently-mapped staging buffer chunk recycled once its
/// highest referencing submission retires on the GPU.
struct StagingChunk {
    buffer: vk::Buffer,
    allocation: Option<crate::memory::Allocation>,
    mapped_ptr: *mut u8,
    capacity: usize,
    offset: usize,
    last_used_sub_id: u64,
    mirror_views: StagingMirrorViewMap,
}

// SAFETY: `mapped_ptr` points into the persistently-mapped Vulkan allocation
// owned by `allocation`, accessed exclusively while holding `CommandRecorder`.
unsafe impl Send for StagingChunk {}

impl StagingChunk {
    fn new(device: &VulkanDevice, capacity: usize) -> Result<Self, VulkanError> {
        let (buffer, allocation) = device.create_host_buffer(
            capacity,
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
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
            mirror_views: StagingMirrorViewMap::default(),
        })
    }

    /// Directly destroy all staging mirror `VkBufferView`s owned by this chunk
    /// without touching `live_handles`, `live_handles_gen`, or canonical caches.
    fn destroy_mirror_views(&mut self, device: &VulkanDevice) {
        if self.mirror_views.is_empty() {
            return;
        }
        let dev = device.device();
        for (_, view) in self.mirror_views.drain() {
            // SAFETY: caller guarantees every GPU submission that bound any
            // transient descriptor set referencing this chunk has retired
            // (or the device is idle at teardown).
            unsafe { dev.destroy_buffer_view(view, None) };
        }
    }

    fn destroy(mut self, device: &VulkanDevice) {
        self.destroy_mirror_views(device);
        device.destroy_cached_buffer_views_for_buffer(self.buffer);
        if let Some(alloc) = self.allocation.take() {
            device.destroy_buffer_alloc(self.buffer, alloc);
        } else {
            // SAFETY: caller ensures GPU work referencing this chunk has retired.
            unsafe { device.device().destroy_buffer(self.buffer, None) };
        }
    }
}

/// Alignment within the staging slice that the spans of a batched upload share.
const UPLOAD_SPAN_ALIGN: usize = 16;

/// How shaders may reach a buffer other than through its bindings, which decides when a
/// mirror of it has to be written back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MirrorExposure {
    /// Not at all.
    Bindings,
    /// Through raw device addresses.
    Raw,
    /// Through raw device addresses, but the mirror holds an inline uniform buffer update,
    /// which need not be seen that way until the guest invalidates its shader data cache.
    RawAfterInvalidate,
}

/// One buffer copy executed before the command buffer it was queued in.
#[derive(Clone, Copy)]
struct PrologueCopy {
    src: vk::Buffer,
    dst: vk::Buffer,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

/// One command of the image uploads executed before the command buffer they were queued in.
enum PrologueImageCommand {
    /// A layout transition.
    Barrier {
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        layouts: (vk::ImageLayout, vk::ImageLayout),
        access: (vk::AccessFlags, vk::AccessFlags),
        stages: (vk::PipelineStageFlags, vk::PipelineStageFlags),
    },
    /// A copy of the `regions` of [`PrologueImages`] from `src`, a staging buffer.
    Copy {
        src: vk::Buffer,
        dst: vk::Image,
        regions: Range<usize>,
    },
}

/// What is queued for an image with [`PrologueImages`].
struct PrologueImage {
    /// Phase of the next barrier. Copies go right before it.
    next_phase: u32,
    usage: ImageUseCell,
    /// Layout of the image if the submission gets lost.
    old_layout: vk::ImageLayout,
}

/// Image uploads executed before the command buffer they were queued in.
///
/// Each command belongs to a phase, and the barriers of a phase are recorded as one, no
/// matter how many images they are for. Barriers have even phases and copies odd ones.
#[derive(Default)]
struct PrologueImages {
    commands: Vec<(u32, PrologueImageCommand)>,
    regions: Vec<vk::BufferImageCopy>,
    /// The images with commands in the active command buffer's prologue.
    images: HashMap<vk::Image, PrologueImage, BuildHasherDefault<FastDescKeyHasher>>,
}

/// An image upload that [`CommandRecorder::try_hoist_image_upload`] accepted.
#[derive(Clone, Copy)]
pub(crate) struct HoistedImageUpload {
    image: vk::Image,
    /// What the first barrier has to wait for.
    pub(crate) follows: (vk::PipelineStageFlags, vk::AccessFlags),
    /// Staging bytes that the upload takes.
    bytes: usize,
    /// Number of commands and regions queued before the upload.
    queued: (usize, usize),
    /// `next_phase` of the image before the upload, if it had commands already.
    phase: Option<u32>,
}

/// Memory reachable by compute dispatches, used to tell whether consecutive
/// dispatches need a barrier between them.
#[derive(Default)]
pub(crate) struct ComputeAccesses {
    /// `(buffer handle, start, end, written)`.
    buffers: Vec<(u64, u64, u64, bool)>,
    /// `(image, written)`.
    images: Vec<(vk::Image, bool)>,
    /// Set when some memory is read without a binding naming it (e.g., read-only
    /// BDA or a bindless texture array): conflicts with any write, but not with
    /// another read-only dispatch.
    opaque_read: bool,
    /// Set when some memory may be written without a binding naming it (e.g.,
    /// writable BDA or a bindless storage-image array): conflicts with everything.
    opaque_write: bool,
}

impl ComputeAccesses {
    /// Forget all accesses.
    pub(crate) fn clear(&mut self) {
        self.buffers.clear();
        self.images.clear();
        self.opaque_read = false;
        self.opaque_write = false;
    }

    /// Record an access to bytes `[start, end)` of the buffer `handle`.
    pub(crate) fn add_buffer(&mut self, handle: u64, start: u64, end: u64, written: bool) {
        self.buffers.push((handle, start, end, written));
    }

    /// Record an access to any part of `image`.
    pub(crate) fn add_image(&mut self, image: vk::Image, written: bool) {
        if image != vk::Image::null() {
            self.images.push((image, written));
        }
    }

    /// Record a read of memory that cannot be named.
    pub(crate) const fn set_opaque_read(&mut self) {
        self.opaque_read = true;
    }

    /// Record a read/write access to memory that cannot be named.
    pub(crate) const fn set_opaque(&mut self) {
        self.opaque_read = true;
        self.opaque_write = true;
    }

    /// Whether this window contains any potentially writing access.
    fn has_any_write(&self) -> bool {
        self.opaque_write
            || self.buffers.iter().any(|&(_, _, _, w)| w)
            || self.images.iter().any(|&(_, w)| w)
    }

    /// Whether running `next` after these accesses without a barrier could
    /// reorder a write against another access to the same memory.
    fn conflicts_with(&self, next: &Self) -> bool {
        self.opaque_write
            || next.opaque_write
            || (self.opaque_read && next.has_any_write())
            || (next.opaque_read && self.has_any_write())
            || self.buffers.len() + self.images.len() > MAX_TRACKED_COMPUTE_ACCESSES
            || next.buffers.iter().any(|&(handle, start, end, written)| {
                self.buffers
                    .iter()
                    .any(|&(h, s, e, w)| h == handle && (w || written) && s < end && start < e)
            })
            || next.images.iter().any(|&(image, written)| {
                self.images
                    .iter()
                    .any(|&(i, w)| i == image && (w || written))
            })
    }

    fn extend(&mut self, next: &Self) {
        self.buffers.extend_from_slice(&next.buffers);
        self.images.extend_from_slice(&next.images);
        self.opaque_read |= next.opaque_read;
        self.opaque_write |= next.opaque_write;
    }
}

/// One reusable slot in [`CommandRecorder`].
struct ReservedSlot {
    cmd: vk::CommandBuffer,
    /// Holds the prologue uploads, submitted right before `cmd`.
    prologue: vk::CommandBuffer,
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
    /// Buffer readback snapshot callbacks waiting for this slot's fence to signal.
    retire_readbacks: Vec<PendingReadback>,
    has_timestamp: bool,
}

/// Maximum number of cross-frame cached Set 4+ (and `UPDATE_AFTER_BIND` Set 2/3)
/// descriptor sets kept live simultaneously before LRU eviction.
const PERSISTENT_EXTRA_MAX_SETS: usize = 2048;

/// Descriptor sets allocated from each pool of [`SharedExtraPools`].
const SHARED_EXTRA_POOL_SETS: u32 = 256;

/// Most pools in [`SharedExtraPools`]. All of them are retired once more are needed.
const SHARED_EXTRA_MAX_POOLS: usize = 64;

/// A cross-command-buffer / cross-frame persistent bindless descriptor set.
///
/// Large ones and those with `UPDATE_AFTER_BIND` own a dedicated 1-set
/// `VkDescriptorPool` so old snapshots can be retired independently without
/// fragmenting the device-global UAB heap. The others come from [`SharedExtraPools`].
#[derive(Clone, Copy)]
struct PersistentExtraSet {
    var_count: Option<u32>,
    /// Pool of just this set, or `None` if it shares one with others.
    pool: Option<vk::DescriptorPool>,
    set: vk::DescriptorSet,
    reserved_descs: u64,
    last_used_sub_id: u64,
}

type ExtraSetRefKey = (vk::DescriptorSetLayout, u64, u64);
type ExtraRefMap = HashMap<u64, Vec<ExtraSetRefKey>, BuildHasherDefault<FastDescKeyHasher>>;
type RetiredPersistentPool = (
    u64,
    vk::DescriptorPool,
    u64,
    Option<(PersistentSetKind, u8)>,
);
type ExtraSetMap =
    HashMap<ExtraSetRefKey, PersistentExtraSet, BuildHasherDefault<FastDescKeyHasher>>;

/// Descriptor types in the sets of a [`SharedExtraPool`], in ascending order, with the
/// most descriptors that a set may have of each.
type ExtraPoolClass = Vec<(vk::DescriptorType, u32)>;

/// Pool with room for [`SHARED_EXTRA_POOL_SETS`] sets of any layout of its class.
struct SharedExtraPool {
    pool: vk::DescriptorPool,
    class: ExtraPoolClass,
    allocated: u32,
}

/// Pools of the small sets among the [`PersistentExtraSet`]s, which take less time to
/// write than a pool of their own takes to create and destroy.
#[derive(Default)]
struct SharedExtraPools {
    pools: Vec<SharedExtraPool>,
    /// Sets that are no longer cached, to be rewritten for new contents.
    free_sets: FreeSetMap,
}

impl SharedExtraPools {
    /// Class of the pools for sets with `required_counts` descriptors, or `None` if
    /// there are too many for a shared pool.
    fn class_of(required_counts: &[(vk::DescriptorType, u32)]) -> Option<ExtraPoolClass> {
        let total = required_counts
            .iter()
            .fold(0u32, |total, &(_, count)| total.saturating_add(count));
        if required_counts.is_empty() || total >= BINDLESS_RING_MIN_DESCRIPTORS {
            return None;
        }
        let mut class: ExtraPoolClass = required_counts
            .iter()
            .map(|&(ty, count)| (ty, count.max(1).next_power_of_two()))
            .collect();
        class.sort_unstable();
        Some(class)
    }

    /// Make `set` available again once the submission `last_sub` retires.
    fn release(&mut self, layout: vk::DescriptorSetLayout, set: vk::DescriptorSet, last_sub: u64) {
        self.free_sets
            .entry(layout)
            .or_default()
            .push_back((last_sub, set));
    }

    /// Take a released set of `layout` that no submission after `retired` used.
    fn take_free_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        retired: u64,
    ) -> Option<vk::DescriptorSet> {
        let free = self.free_sets.get_mut(&layout)?;
        // Not in order: a set may have been used for longer than those released after it.
        let index = free.iter().position(|&(last_sub, _)| last_sub <= retired)?;
        free.swap_remove_front(index).map(|(_, set)| set)
    }

    /// Whether a set of `class` needs a pool more than there may be.
    fn is_full(&self, class: &ExtraPoolClass) -> bool {
        self.pools.len() >= SHARED_EXTRA_MAX_POOLS
            && !self.pools.iter().any(|shared| shared.has_room_for(class))
    }

    /// Allocate a set of `layout`, which is of `class`, creating a pool if needed.
    /// Returns `None` if there is not enough memory for that.
    fn allocate(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        class: ExtraPoolClass,
    ) -> Option<vk::DescriptorSet> {
        let dev = device.device();
        let layouts = [layout];
        let allocate_from = |pool: vk::DescriptorPool| {
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            // SAFETY: `pool` belongs to this device and `layout` is live.
            let sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) };
            sets.ok()?.pop()
        };
        if let Some(shared) = self.pools.iter_mut().find(|p| p.has_room_for(&class)) {
            if let Some(set) = allocate_from(shared.pool) {
                shared.allocated += 1;
                return Some(set);
            }
            // The driver ran out of room before the pool did.
            shared.allocated = SHARED_EXTRA_POOL_SETS;
        }
        let pool_sizes: Vec<_> = class
            .iter()
            .map(|&(ty, count)| vk::DescriptorPoolSize {
                ty,
                descriptor_count: count * SHARED_EXTRA_POOL_SETS,
            })
            .collect();
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(SHARED_EXTRA_POOL_SETS)
            .pool_sizes(&pool_sizes);
        // SAFETY: valid create info; the pool is retired or destroyed by the recorder.
        let pool = unsafe { dev.create_descriptor_pool(&info, None) }.ok()?;
        let Some(set) = allocate_from(pool) else {
            // SAFETY: nothing was allocated from `pool`.
            unsafe { dev.destroy_descriptor_pool(pool, None) };
            return None;
        };
        note_extra_pool_created();
        self.pools.push(SharedExtraPool {
            pool,
            class,
            allocated: 1,
        });
        Some(set)
    }

    /// Forget every set, leaving the pools for the caller to destroy.
    fn clear(&mut self) -> impl Iterator<Item = vk::DescriptorPool> + use<> {
        self.free_sets.clear();
        std::mem::take(&mut self.pools)
            .into_iter()
            .map(|shared| shared.pool)
    }
}

impl SharedExtraPool {
    fn has_room_for(&self, class: &ExtraPoolClass) -> bool {
        self.allocated < SHARED_EXTRA_POOL_SETS && self.class == *class
    }
}

/// Drop reverse-index keys whose descriptor set is no longer cached (and any
/// duplicates), returning the number of keys that remain in `map`.
fn compact_desc_refs(map: &mut FastU64KeyMap, is_live: impl Fn(&DescSetKey) -> bool) -> usize {
    let mut remaining = 0usize;
    map.retain(|_, keys| {
        keys.retain(&is_live);
        if keys.len() > 1 {
            keys.sort_unstable();
            keys.dedup();
        }
        remaining += keys.len();
        !keys.is_empty()
    });
    remaining
}

/// What the descriptor sets that are cached across frames are made of. Each kind has a
/// cache of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistentSetKind {
    /// Storage buffers (Set 1).
    Ssbos,
    /// Images, samplers and texel buffers (Set 2 and 3).
    Images,
}

impl PersistentSetKind {
    const LOW_VRAM_IMG_DEFAULTS: [(vk::DescriptorType, u32); 6] = [
        (
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            PERSISTENT_COMBINED_IMG_SAMPLERS_PER_SET_LOW_VRAM,
        ),
        (
            vk::DescriptorType::STORAGE_IMAGE,
            PERSISTENT_STORAGE_IMAGES_PER_SET,
        ),
        (
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            PERSISTENT_UNIFORM_TEXELS_PER_SET_LOW_VRAM,
        ),
        (
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            PERSISTENT_STORAGE_TEXELS_PER_SET_LOW_VRAM,
        ),
        (
            vk::DescriptorType::SAMPLER,
            PERSISTENT_SAMPLERS_PER_SET_LOW_VRAM,
        ),
        (
            vk::DescriptorType::SAMPLED_IMAGE,
            PERSISTENT_SAMPLED_IMAGES_PER_SET_LOW_VRAM,
        ),
    ];

    const HIGH_VRAM_IMG_DEFAULTS: [(vk::DescriptorType, u32); 6] = [
        (
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            PERSISTENT_COMBINED_IMG_SAMPLERS_PER_SET,
        ),
        (
            vk::DescriptorType::STORAGE_IMAGE,
            PERSISTENT_STORAGE_IMAGES_PER_SET,
        ),
        (
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            PERSISTENT_UNIFORM_TEXELS_PER_SET,
        ),
        (
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            PERSISTENT_STORAGE_TEXELS_PER_SET,
        ),
        (vk::DescriptorType::SAMPLER, PERSISTENT_SAMPLERS_PER_SET),
        (
            vk::DescriptorType::SAMPLED_IMAGE,
            PERSISTENT_SAMPLED_IMAGES_PER_SET,
        ),
    ];

    /// Demand-weighted `Images` pool sizing preserving the exact per-pool
    /// descriptor budget (`max_sets * sum(defaults)`) while blending a 50%
    /// default floor per descriptor type with a 50% demand-weighted share so no
    /// image/sampler/texel type drops below half its default allocation.
    fn weighted_image_pool_sizes(
        max_sets: u32,
        defaults: [(vk::DescriptorType, u32); 6],
        min_descriptors: u32,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> (u32, Vec<vk::DescriptorPoolSize>) {
        let total_per_set: u32 = defaults.iter().map(|&(_, c)| c).sum();
        let total_budget = max_sets.saturating_mul(total_per_set);
        let mut reqs = [0u32; 6];
        for &(ty, cnt) in required_counts {
            if let Some(idx) = defaults.iter().position(|&(t, _)| t == ty) {
                reqs[idx] = reqs[idx].saturating_add(cnt);
            }
        }
        let req_total: u64 = reqs.iter().map(|&c| u64::from(c)).sum();
        let mut counts = [0u32; 6];
        if req_total == 0 {
            let min_floor = min_descriptors.saturating_mul(2).max(1);
            for (dst, &(_, per_set)) in counts.iter_mut().zip(&defaults) {
                *dst = max_sets.saturating_mul(per_set).max(min_floor);
            }
        } else {
            // Blend 20% per-type default floor + 80% demand-weighted share,
            // preserving the exact descriptor budget per pool so heavy layouts
            // keep >= 500 sets per pool while alternating Set 2
            // (`COMBINED_IMAGE_SAMPLER`) and Set 3 (`STORAGE_IMAGE`) workloads
            // retain a substantial floor (~200+ mixed sets) in every pool.
            let mut floors = [0u32; 6];
            let mut floor_sum = 0u32;
            for (floor_dst, &(_, per_set)) in floors.iter_mut().zip(&defaults) {
                let floor = (max_sets.saturating_mul(per_set) / 5).max(1);
                *floor_dst = floor;
                floor_sum = floor_sum.saturating_add(floor);
            }
            let distributable = total_budget.saturating_sub(floor_sum);
            let mut assigned = 0u32;
            let mut max_req_idx = 0usize;
            for (idx, ((&req, &floor), dst)) in
                reqs.iter().zip(&floors).zip(counts.iter_mut()).enumerate()
            {
                if req > reqs[max_req_idx] {
                    max_req_idx = idx;
                }
                let share = (u64::from(distributable) * u64::from(req))
                    .checked_div(req_total)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(distributable);
                *dst = floor.saturating_add(share);
                assigned = assigned.saturating_add(share);
            }
            counts[max_req_idx] =
                counts[max_req_idx].saturating_add(distributable.saturating_sub(assigned));
            for (dst, &req) in counts.iter_mut().zip(&reqs) {
                if req > 0 {
                    *dst = (*dst).max(req.saturating_mul(2));
                }
            }
        }
        let mut sizes: Vec<vk::DescriptorPoolSize> = defaults
            .iter()
            .zip(counts)
            .map(|(&(ty, _), descriptor_count)| vk::DescriptorPoolSize {
                ty,
                descriptor_count,
            })
            .collect();
        for &(ty, cnt) in required_counts {
            if ty != vk::DescriptorType::STORAGE_BUFFER
                && ty != vk::DescriptorType::UNIFORM_BUFFER
                && !defaults.iter().any(|&(t, _)| t == ty)
            {
                let needed = cnt.max(1).saturating_mul(2);
                if let Some(existing) = sizes.iter_mut().find(|p| p.ty == ty) {
                    existing.descriptor_count = existing.descriptor_count.max(needed);
                } else {
                    sizes.push(vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: needed,
                    });
                }
            }
        }
        (max_sets, sizes)
    }

    /// Descriptor pool sizes for sets of this kind, which leave out the types that
    /// only the other kind uses.
    fn pool_sizes(
        self,
        min_descriptors: u32,
        required_counts: &[(vk::DescriptorType, u32)],
        is_very_low_vram_discrete: bool,
    ) -> (u32, Vec<vk::DescriptorPoolSize>) {
        if self == Self::Ssbos {
            let max_sets = if is_very_low_vram_discrete {
                PERSISTENT_SSBO_POOL_MAX_SETS_LOW_VRAM
            } else {
                PERSISTENT_SSBO_POOL_MAX_SETS
            };
            let required_ssbos = required_counts
                .iter()
                .filter(|&&(ty, _)| ty == vk::DescriptorType::STORAGE_BUFFER)
                .map(|&(_, c)| c)
                .max()
                .unwrap_or(0)
                .max(min_descriptors);
            let descriptor_count = max_sets
                .saturating_mul(PERSISTENT_SSBOS_PER_SET)
                .max(required_ssbos.saturating_mul(2).max(1));
            return (
                max_sets,
                vec![vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count,
                }],
            );
        }
        if is_very_low_vram_discrete {
            Self::weighted_image_pool_sizes(
                POOL_MAX_SETS,
                Self::LOW_VRAM_IMG_DEFAULTS,
                min_descriptors,
                required_counts,
            )
        } else {
            Self::weighted_image_pool_sizes(
                PERSISTENT_IMG_POOL_MAX_SETS,
                Self::HIGH_VRAM_IMG_DEFAULTS,
                min_descriptors,
                required_counts,
            )
        }
    }
}

/// Number of direct-mapped L1 front-cache slots for Set 1 (`SSBO`) persistent sets.
const PERSISTENT_L1_SLOTS_SSBO: usize = 8192;

/// Number of direct-mapped L1 front-cache slots for Set 2/3 (`Images`) persistent sets.
const PERSISTENT_L1_SLOTS_IMG: usize = 8192;

/// Maximum cold cached sets recycled per bounded sweep when approaching capacity.
const PERSISTENT_COLD_SWEEP_LIMIT: usize = 128;

/// Minimum frame age required before a retired persistent descriptor set may be
/// swept as cold, protecting active cross-frame sets across intra-frame submit bursts.
const PERSISTENT_COLD_SWEEP_MIN_FRAME_AGE: u32 = 4;

/// Maximum reset retired pools retained per [`PersistentSetCache`] for zero-create reuse.
const PERSISTENT_MAX_RECYCLED_POOLS: usize = PERSISTENT_MAX_POOLS / 2;

/// Mid-tier recycled pool cap on `~6 GiB` low-VRAM GPUs.
const PERSISTENT_MAX_RECYCLED_POOLS_MID_VRAM: usize = PERSISTENT_MAX_POOLS_MID_VRAM / 2;

/// Tighter recycled pool cap on very-low-VRAM (`<= 4.5 GiB`) discrete GPUs.
const PERSISTENT_MAX_RECYCLED_POOLS_LOW_VRAM: usize = PERSISTENT_MAX_POOLS_LOW_VRAM / 2;

/// One cached persistent descriptor set entry tracking its owning pool generation,
/// last-used submission id, and last-used frame counter for threshold-gated cold-set recycling.
#[derive(Clone, Copy)]
struct PersistentSetEntry {
    set: vk::DescriptorSet,
    pool_gen: u64,
    last_used_sub: u64,
    last_used_frame: u32,
}

/// Empty sentinel for [`PersistentSetCache::l1`].
const EMPTY_PERSISTENT_L1_ENTRY: (DescSetKey, vk::DescriptorSet) = (
    (vk::DescriptorSetLayout::null(), 0, 0),
    vk::DescriptorSet::null(),
);

/// Map a persistent descriptor-set key to its direct-mapped L1 front-cache slot.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn persistent_l1_slot(key: DescSetKey, mask: usize) -> usize {
    let h = key.1 ^ key.2 ^ key.0.as_raw().rotate_right(6);
    ((h ^ (h >> 16) ^ (h >> 32)) as usize) & mask
}

/// Map from descriptor-set cache key to [`PersistentSetEntry`] inside [`PersistentSetCache`].
type PersistentDescSetMap =
    HashMap<DescSetKey, PersistentSetEntry, BuildHasherDefault<FastDescKeyHasher>>;

/// Evicted sets waiting for reuse inside [`PersistentSetCache`], tagged with the
/// monotonic generation of the pool they belong to.
type PersistentFreeSetMap = HashMap<
    vk::DescriptorSetLayout,
    VecDeque<(u64, vk::DescriptorSet, u64)>,
    BuildHasherDefault<FastDescKeyHasher>,
>;

/// Descriptor-type bitmask bits tracked in [`PersistentPool::exhausted_type_mask`].
const DESC_BIT_COMBINED_IMAGE_SAMPLER: u8 = 1 << 0;
const DESC_BIT_STORAGE_IMAGE: u8 = 1 << 1;
const DESC_BIT_UNIFORM_TEXEL_BUFFER: u8 = 1 << 2;
const DESC_BIT_STORAGE_TEXEL_BUFFER: u8 = 1 << 3;
const DESC_BIT_SAMPLER: u8 = 1 << 4;
const DESC_BIT_SAMPLED_IMAGE: u8 = 1 << 5;
const DESC_BIT_STORAGE_BUFFER: u8 = 1 << 6;
const DESC_BIT_OTHER: u8 = 1 << 7;

/// All six standard image/sampler/texel descriptor types backed by `Images` pools.
const DESC_MASK_IMAGES: u8 = DESC_BIT_COMBINED_IMAGE_SAMPLER
    | DESC_BIT_STORAGE_IMAGE
    | DESC_BIT_UNIFORM_TEXEL_BUFFER
    | DESC_BIT_STORAGE_TEXEL_BUFFER
    | DESC_BIT_SAMPLER
    | DESC_BIT_SAMPLED_IMAGE;

#[inline]
const fn descriptor_type_bit(ty: vk::DescriptorType) -> u8 {
    match ty {
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER => DESC_BIT_COMBINED_IMAGE_SAMPLER,
        vk::DescriptorType::STORAGE_IMAGE => DESC_BIT_STORAGE_IMAGE,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER => DESC_BIT_UNIFORM_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER => DESC_BIT_STORAGE_TEXEL_BUFFER,
        vk::DescriptorType::SAMPLER => DESC_BIT_SAMPLER,
        vk::DescriptorType::SAMPLED_IMAGE => DESC_BIT_SAMPLED_IMAGE,
        vk::DescriptorType::STORAGE_BUFFER => DESC_BIT_STORAGE_BUFFER,
        _ => DESC_BIT_OTHER,
    }
}

/// Bitmask of descriptor types required by a persistent set allocation.
#[inline]
fn required_descriptor_type_mask(
    kind: PersistentSetKind,
    required_counts: &[(vk::DescriptorType, u32)],
) -> u8 {
    let mut mask = 0u8;
    for &(ty, cnt) in required_counts {
        if cnt > 0 {
            mask |= descriptor_type_bit(ty);
        }
    }
    if mask == 0 {
        match kind {
            PersistentSetKind::Ssbos => DESC_BIT_STORAGE_BUFFER,
            PersistentSetKind::Images => DESC_BIT_OTHER,
        }
    } else {
        mask
    }
}

/// Dominant descriptor-type sizing class for a persistent pool so reset pools
/// preferentially match workloads with the same descriptor weighting.
#[inline]
fn pool_weight_class(kind: PersistentSetKind, required_counts: &[(vk::DescriptorType, u32)]) -> u8 {
    if kind == PersistentSetKind::Ssbos {
        return DESC_BIT_STORAGE_BUFFER;
    }
    let mut totals = [0u32; 6];
    for &(ty, cnt) in required_counts {
        let idx = descriptor_type_bit(ty).trailing_zeros() as usize;
        if idx < totals.len() {
            totals[idx] = totals[idx].saturating_add(cnt);
        }
    }
    let mut best_idx = None;
    let mut best_cnt = 0u32;
    for (idx, &cnt) in totals.iter().enumerate() {
        if cnt > best_cnt {
            best_cnt = cnt;
            best_idx = Some(idx);
        }
    }
    best_idx.map_or(0, |idx| 1u8 << idx)
}

/// One descriptor pool inside [`PersistentSetCache`]'s generational pool chain.
#[derive(Clone, Copy)]
struct PersistentPool {
    pool: vk::DescriptorPool,
    pool_gen: u64,
    allocated: usize,
    /// Bitmask of descriptor types (`DESC_BIT_*`) that returned
    /// `ERROR_OUT_OF_POOL_MEMORY` on this pool; unaffected types keep using
    /// the pool's remaining capacity instead of abandoning it.
    exhausted_type_mask: u8,
    /// Sizing class (`pool_weight_class`) recorded when this pool was created
    /// so recycled pools prefer matching workloads.
    weight_class: u8,
}

impl PersistentPool {
    #[inline]
    const fn can_satisfy(&self, required_mask: u8) -> bool {
        (self.exhausted_type_mask & required_mask) == 0
    }

    #[inline]
    const fn mark_exhausted(&mut self, required_mask: u8) {
        self.exhausted_type_mask |= required_mask;
    }

    #[inline]
    const fn is_fully_exhausted(&self, kind: PersistentSetKind) -> bool {
        match kind {
            PersistentSetKind::Ssbos => (self.exhausted_type_mask & DESC_BIT_STORAGE_BUFFER) != 0,
            PersistentSetKind::Images => {
                (self.exhausted_type_mask & DESC_MASK_IMAGES) == DESC_MASK_IMAGES
            }
        }
    }
}

/// Cross-frame cache of immutable Set 1/2/3 descriptor sets of one kind. When a
/// referenced Vulkan handle is retired via `defer_drop`, ONLY the specific cached
/// entries referencing that handle are evicted so long-lived scene descriptor sets
/// remain warm across frames. Every kind has its own generational pool chain, so
/// hitting `max_sets` recycles cold retired sets first and only retires the oldest
/// chunk of pools as fallback while preserving warm recent sets (and recycling
/// reset pools via `vkResetDescriptorPool`).
struct PersistentSetCache {
    kind: PersistentSetKind,
    /// Sets to allocate before the oldest chunk of pools is retired.
    max_sets: usize,
    /// Lean direct-mapped 32B-entry L1 front cache (`8192` slots for `Ssbos`,
    /// `2048` for `Images`) fronting `sets` so steady-state hits perform zero
    /// `HashMap` probes or writes.
    l1: Box<[(DescSetKey, vk::DescriptorSet)]>,
    /// Per-slot deferred last-used submission ID parallel to `l1` (`0` = unstamped).
    /// Only touched once `l1_stamp_active` is enabled near capacity; deferred stamps
    /// are flushed into `sets` on L1 collision eviction and before `sweep_cold_sets`.
    l1_sub: Box<[u64]>,
    /// Per-slot deferred last-used frame counter parallel to `l1` (`0` = unstamped).
    l1_frame: Box<[u32]>,
    /// Power-of-two bitmask (`l1.len() - 1`) for indexing `l1` and `l1_sub`.
    l1_mask: usize,
    /// Enabled once the cache approaches its set or pool-chain cap so L1 hits
    /// record deferred submission stamps in `l1_sub` without probing `sets`.
    l1_stamp_active: bool,
    /// Whether any `l1_sub` slot was stamped since the last `flush_l1_sub()`,
    /// letting back-to-back cold sweeps skip redundant 8192-slot scans.
    l1_sub_dirty: bool,
    sets: PersistentDescSetMap,
    /// Alternate 2nd-slot ping-pong cache so alternating pipelines that trigger
    /// Intel `rebind_same` swap between `set_a <-> set_b` forever with zero
    /// allocations or `vkUpdateDescriptorSets`.
    sets_alt: PersistentDescSetMap,
    /// Reverse index: raw `VkImageView` -> cache keys referencing it.
    ref_img_views: FastU64KeyMap,
    /// Reverse index: raw `VkBufferView` -> cache keys referencing it.
    ref_buf_views: FastU64KeyMap,
    /// Reverse index: raw `VkSampler` -> cache keys referencing it.
    ref_samplers: FastU64KeyMap,
    /// Reverse index: raw `VkBuffer` -> cache keys referencing it.
    ref_buffers: FastU64KeyMap,
    /// Keys pushed into the four `ref_*` maps since the last compaction, and the
    /// count that triggers the next one.
    ref_count: usize,
    ref_limit: usize,
    /// Total descriptor sets allocated from the live `pools` chain (including
    /// entries individually evicted via `defer_drop`).
    allocated_count: usize,
    /// Evicted sets waiting to be rewritten for a new key with the same layout
    /// once their last referencing submission retires.
    free_sets: PersistentFreeSetMap,
    /// Standard (non-UAB) descriptor pools backing `sets`, ordered oldest to newest.
    pools: Vec<PersistentPool>,
    /// Retired pools reset via `vkResetDescriptorPool` ready for zero-create reuse,
    /// tagged with their sizing `weight_class`.
    recycled_pools: Vec<(vk::DescriptorPool, u8)>,
    /// Active pool index inside `pools`.
    active_pool: usize,
    /// Next monotonic pool generation assigned when growing `pools`.
    next_pool_gen: u64,
    /// 4-entry ring of `(layout, retired, cur_frame)` tuples for which a cold-set
    /// sweep found zero matching sets, preventing repeated full scans on alternating
    /// layouts at capacity.
    cold_sweep_missed_layouts: [(vk::DescriptorSetLayout, u64, u32); 4],
    /// Next write index into `cold_sweep_missed_layouts`.
    cold_sweep_missed_cursor: usize,
    /// `(retired, cur_frame)` pair for which a cross-layout cold-set sweep found
    /// zero cold sets across all layouts.
    cold_sweep_any_missed: (u64, u32),
}

impl PersistentSetCache {
    fn new(kind: PersistentSetKind) -> Self {
        let l1_slots = match kind {
            PersistentSetKind::Ssbos => PERSISTENT_L1_SLOTS_SSBO,
            PersistentSetKind::Images => PERSISTENT_L1_SLOTS_IMG,
        };
        let max_sets = match kind {
            PersistentSetKind::Ssbos => PERSISTENT_MAX_SSBO_SETS,
            PersistentSetKind::Images => PERSISTENT_MAX_IMG_SETS,
        };
        let l1 = vec![EMPTY_PERSISTENT_L1_ENTRY; l1_slots].into_boxed_slice();
        let l1_sub = vec![0u64; l1_slots].into_boxed_slice();
        let l1_frame = vec![0u32; l1_slots].into_boxed_slice();
        Self {
            kind,
            max_sets,
            l1,
            l1_sub,
            l1_frame,
            l1_mask: l1_slots - 1,
            l1_stamp_active: false,
            l1_sub_dirty: false,
            sets: PersistentDescSetMap::default(),
            sets_alt: PersistentDescSetMap::default(),
            ref_img_views: FastU64KeyMap::default(),
            ref_buf_views: FastU64KeyMap::default(),
            ref_samplers: FastU64KeyMap::default(),
            ref_buffers: FastU64KeyMap::default(),
            ref_count: 0,
            ref_limit: DESC_REF_COMPACT_MIN,
            allocated_count: 0,
            free_sets: PersistentFreeSetMap::default(),
            pools: Vec::new(),
            recycled_pools: Vec::new(),
            active_pool: 0,
            next_pool_gen: 1,
            cold_sweep_missed_layouts: [(vk::DescriptorSetLayout::null(), 0, 0); 4],
            cold_sweep_missed_cursor: 0,
            cold_sweep_any_missed: (0, 0),
        }
    }

    /// Effective live pool-chain cap for the active VRAM tier (`<= 4.5 GiB`
    /// very-low discrete, `<= 6 GiB` mid-tier low VRAM, or `>= 8 GiB` high VRAM).
    #[inline]
    const fn effective_max_pools(is_very_low_vram_discrete: bool, is_low_vram: bool) -> usize {
        if is_very_low_vram_discrete {
            PERSISTENT_MAX_POOLS_LOW_VRAM
        } else if is_low_vram {
            PERSISTENT_MAX_POOLS_MID_VRAM
        } else {
            PERSISTENT_MAX_POOLS
        }
    }

    /// Effective maximum set budget for this persistent pool chain, applying
    /// tighter caps on `<= 4.5 GiB` discrete and `<= 6 GiB` GPUs while
    /// respecting smaller explicit caps.
    #[inline]
    const fn effective_max_sets(
        &self,
        is_very_low_vram_discrete: bool,
        is_low_vram: bool,
    ) -> usize {
        let cap = match (self.kind, is_very_low_vram_discrete, is_low_vram) {
            (PersistentSetKind::Ssbos, true, _) => PERSISTENT_MAX_SSBO_SETS_LOW_VRAM,
            (PersistentSetKind::Images, true, _) => PERSISTENT_MAX_IMG_SETS_LOW_VRAM,
            (PersistentSetKind::Ssbos, false, true) => PERSISTENT_MAX_SSBO_SETS_MID_VRAM,
            (PersistentSetKind::Images, false, true) => PERSISTENT_MAX_IMG_SETS_MID_VRAM,
            (PersistentSetKind::Ssbos, false, false) => PERSISTENT_MAX_SSBO_SETS,
            (PersistentSetKind::Images, false, false) => PERSISTENT_MAX_IMG_SETS,
        };
        if self.max_sets < cap {
            self.max_sets
        } else {
            cap
        }
    }

    /// Whether another reset retired pool may be kept for reuse without exceeding
    /// the live pool-chain cap (zero extra VRAM budget).
    #[inline]
    fn can_stash_recycled_pool(&self, is_very_low_vram_discrete: bool, is_low_vram: bool) -> bool {
        let max_pools = Self::effective_max_pools(is_very_low_vram_discrete, is_low_vram);
        let max_recycled = if is_very_low_vram_discrete {
            PERSISTENT_MAX_RECYCLED_POOLS_LOW_VRAM
        } else if is_low_vram {
            PERSISTENT_MAX_RECYCLED_POOLS_MID_VRAM
        } else {
            PERSISTENT_MAX_RECYCLED_POOLS
        };
        self.recycled_pools.len() < max_recycled
            && self.pools.len() + self.recycled_pools.len() < max_pools
    }

    /// Activate deferred L1 timestamp tracking once the cache approaches its set
    /// budget (`>= 75%`) or live pool-chain cap (`pools.len() + 2 >= max_pools`).
    ///
    /// Stamps every live set in `sets` with `(cur_sub_id, cur_frame)` and zeroes
    /// `l1_sub`/`l1_frame` so no in-flight or recent-frame set used via pure L1
    /// hits can ever be recycled early.
    #[inline]
    fn maybe_activate_l1_stamping(
        &mut self,
        cap: usize,
        max_pools: usize,
        cur_sub_id: u64,
        cur_frame: u32,
    ) {
        if self.l1_stamp_active {
            return;
        }
        let live_sets = self.sets.len() + self.sets_alt.len();
        if self.pools.len().saturating_add(2) >= max_pools
            || live_sets >= cap.saturating_mul(3) / 4
            || self.allocated_count >= cap.saturating_mul(3) / 4
        {
            self.l1_stamp_active = true;
            for entry in self.sets.values_mut() {
                entry.last_used_sub = entry.last_used_sub.max(cur_sub_id);
                entry.last_used_frame = entry.last_used_frame.max(cur_frame);
            }
            self.l1_sub.fill(0);
            self.l1_frame.fill(0);
            self.l1_sub_dirty = false;
        }
    }

    /// Install `(key, set)` into `self.l1[slot]`, flushing any deferred
    /// submission/frame stamp of an evicted colliding key back into `sets`.
    #[inline]
    fn install_l1(
        &mut self,
        slot: usize,
        key: DescSetKey,
        set: vk::DescriptorSet,
        cur_sub_id: u64,
        cur_frame: u32,
    ) {
        if self.l1_stamp_active {
            let (old_key, old_set) = self.l1[slot];
            let old_sub = self.l1_sub[slot];
            let old_frame = self.l1_frame[slot];
            if old_set != vk::DescriptorSet::null()
                && old_key != key
                && (old_sub != 0 || old_frame != 0)
            {
                if let Some(val) = self.sets.get_mut(&old_key) {
                    val.last_used_sub = val.last_used_sub.max(old_sub);
                    val.last_used_frame = val.last_used_frame.max(old_frame);
                }
            }
            self.l1_sub[slot] = cur_sub_id;
            self.l1_frame[slot] = cur_frame;
            if cur_sub_id != 0 || cur_frame != 0 {
                self.l1_sub_dirty = true;
            }
        }
        self.l1[slot] = (key, set);
    }

    /// Fold all deferred non-zero `l1_sub`/`l1_frame` timestamps back into `sets`
    /// and zero them so `sweep_cold_sets` sees exact liveness for every L1-resident set.
    fn flush_l1_sub(&mut self) {
        if !self.l1_sub_dirty {
            return;
        }
        self.l1_sub_dirty = false;
        for idx in 0..self.l1_sub.len() {
            let s = self.l1_sub[idx];
            let f = self.l1_frame[idx];
            if s != 0 || f != 0 {
                self.l1_sub[idx] = 0;
                self.l1_frame[idx] = 0;
                if let Some(&(key, set)) = self.l1.get(idx) {
                    if set != vk::DescriptorSet::null() {
                        if let Some(val) = self.sets.get_mut(&key) {
                            val.last_used_sub = val.last_used_sub.max(s);
                            val.last_used_frame = val.last_used_frame.max(f);
                        }
                    }
                }
            }
        }
    }

    /// Look up a cached descriptor set in the lean L1 front cache before probing
    /// `sets`.
    ///
    /// Below the watermark (`!l1_stamp_active`), L1 hits touch neither `l1_sub`
    /// nor `sets`. Above the watermark, L1 hits only record deferred timestamps
    /// in `l1_sub[slot]` / `l1_frame[slot]` without probing `sets`.
    #[inline]
    fn get(
        &mut self,
        key: DescSetKey,
        cur_sub_id: u64,
        cur_frame: u32,
    ) -> Option<vk::DescriptorSet> {
        let slot = persistent_l1_slot(key, self.l1_mask);
        let entry = self.l1[slot];
        if entry.1 != vk::DescriptorSet::null() && entry.0 == key {
            if self.l1_stamp_active
                && (self.l1_sub[slot] < cur_sub_id || self.l1_frame[slot] < cur_frame)
            {
                if self.l1_sub[slot] < cur_sub_id {
                    self.l1_sub[slot] = cur_sub_id;
                }
                if self.l1_frame[slot] < cur_frame {
                    self.l1_frame[slot] = cur_frame;
                }
                self.l1_sub_dirty = true;
            }
            return Some(entry.1);
        }
        let val = self.sets.get_mut(&key)?;
        if val.last_used_sub < cur_sub_id {
            val.last_used_sub = cur_sub_id;
        }
        if val.last_used_frame < cur_frame {
            val.last_used_frame = cur_frame;
        }
        let set = val.set;
        if set != vk::DescriptorSet::null() {
            self.install_l1(slot, key, set, cur_sub_id, cur_frame);
        }
        Some(set)
    }

    /// Look up the alternate ping-pong descriptor set for `key`, refreshing its
    /// `last_used_sub` and `last_used_frame` timestamps.
    #[inline]
    fn get_alt(
        &mut self,
        key: DescSetKey,
        cur_sub_id: u64,
        cur_frame: u32,
    ) -> Option<vk::DescriptorSet> {
        let val = self.sets_alt.get_mut(&key)?;
        if val.last_used_sub != cur_sub_id {
            val.last_used_sub = cur_sub_id;
        }
        if val.last_used_frame < cur_frame {
            val.last_used_frame = cur_frame;
        }
        Some(val.set)
    }

    /// Insert a descriptor set into both the backing `HashMap` and L1 front cache.
    #[inline]
    fn insert(
        &mut self,
        key: DescSetKey,
        set: vk::DescriptorSet,
        pool_gen: u64,
        cur_sub_id: u64,
        cur_frame: u32,
    ) {
        self.sets.insert(
            key,
            PersistentSetEntry {
                set,
                pool_gen,
                last_used_sub: cur_sub_id,
                last_used_frame: cur_frame,
            },
        );
        let slot = persistent_l1_slot(key, self.l1_mask);
        if set != vk::DescriptorSet::null() {
            self.install_l1(slot, key, set, cur_sub_id, cur_frame);
        } else if self.l1[slot].0 == key {
            self.l1[slot] = EMPTY_PERSISTENT_L1_ENTRY;
            self.l1_sub[slot] = 0;
            self.l1_frame[slot] = 0;
        }
    }

    /// Insert an alternate ping-pong descriptor set.
    #[inline]
    fn insert_alt(
        &mut self,
        key: DescSetKey,
        set: vk::DescriptorSet,
        pool_gen: u64,
        cur_sub_id: u64,
        cur_frame: u32,
    ) {
        self.sets_alt.insert(
            key,
            PersistentSetEntry {
                set,
                pool_gen,
                last_used_sub: cur_sub_id,
                last_used_frame: cur_frame,
            },
        );
    }

    /// Whether this cache is at capacity based on live cached sets (`sets + sets_alt`)
    /// or live descriptor pools rather than monotonically growing `allocated_count`.
    #[inline]
    fn is_at_cap(&self, max_sets: usize, max_pools: usize) -> bool {
        let live_sets = self.sets.len() + self.sets_alt.len();
        live_sets >= max_sets || self.pools.len() >= max_pools
    }

    /// Recycle up to [`PERSISTENT_COLD_SWEEP_LIMIT`] cold sets matching
    /// `target_layout` (`last_used_sub <= retired.saturating_sub(2)` AND
    /// `cur_frame.saturating_sub(last_used_frame) >= 4`) into `free_sets`,
    /// preserving Intel `_alt` safety and unrelated layouts.
    /// Returns the number of cached entries recycled.
    fn sweep_cold_sets(
        &mut self,
        target_layout: vk::DescriptorSetLayout,
        retired: u64,
        cur_frame: u32,
    ) -> usize {
        self.sweep_cold_sets_inner(Some(target_layout), retired, cur_frame)
    }

    /// Recycle up to [`PERSISTENT_COLD_SWEEP_LIMIT`] cold sets across *any*
    /// layout into `free_sets` when live pools hit `max_pools` and sweeping
    /// `target_layout` alone found nothing. Returns the number of cached entries
    /// recycled.
    fn sweep_cold_sets_any_layout(&mut self, retired: u64, cur_frame: u32) -> usize {
        self.sweep_cold_sets_inner(None, retired, cur_frame)
    }

    fn sweep_cold_sets_inner(
        &mut self,
        target_layout: Option<vk::DescriptorSetLayout>,
        retired: u64,
        cur_frame: u32,
    ) -> usize {
        let cold_cutoff = retired.saturating_sub(2);
        if cold_cutoff == 0 || cur_frame < PERSISTENT_COLD_SWEEP_MIN_FRAME_AGE {
            return 0;
        }
        let already_missed = match target_layout {
            Some(layout) => self
                .cold_sweep_missed_layouts
                .contains(&(layout, retired, cur_frame)),
            None => self.cold_sweep_any_missed == (retired, cur_frame),
        };
        if already_missed {
            return 0;
        }
        self.l1_stamp_active = true;
        self.flush_l1_sub();
        let very_cold_cutoff = retired.saturating_sub(16);
        let has_alt = !self.sets_alt.is_empty();
        let mut very_cold: Vec<(u64, DescSetKey)> = Vec::new();
        let mut warm_cold: Vec<(u64, DescSetKey)> = Vec::new();
        for (&key, entry) in &self.sets {
            if target_layout.is_some_and(|layout| key.0 != layout)
                || entry.last_used_sub > cold_cutoff
                || cur_frame.saturating_sub(entry.last_used_frame)
                    < PERSISTENT_COLD_SWEEP_MIN_FRAME_AGE
            {
                continue;
            }
            let (eff_sub, eff_frame) = if has_alt {
                self.sets_alt.get(&key).map_or(
                    (entry.last_used_sub, entry.last_used_frame),
                    |alt| {
                        (
                            entry.last_used_sub.max(alt.last_used_sub),
                            entry.last_used_frame.max(alt.last_used_frame),
                        )
                    },
                )
            } else {
                (entry.last_used_sub, entry.last_used_frame)
            };
            if eff_sub > cold_cutoff
                || cur_frame.saturating_sub(eff_frame) < PERSISTENT_COLD_SWEEP_MIN_FRAME_AGE
            {
                continue;
            }
            if very_cold_cutoff > 0 && eff_sub <= very_cold_cutoff {
                very_cold.push((eff_sub, key));
                if very_cold.len() >= PERSISTENT_COLD_SWEEP_LIMIT {
                    break;
                }
            } else {
                warm_cold.push((eff_sub, key));
            }
        }
        if very_cold.is_empty() && warm_cold.is_empty() {
            match target_layout {
                Some(layout) => {
                    self.cold_sweep_missed_layouts[self.cold_sweep_missed_cursor] =
                        (layout, retired, cur_frame);
                    self.cold_sweep_missed_cursor =
                        (self.cold_sweep_missed_cursor + 1) % self.cold_sweep_missed_layouts.len();
                }
                None => {
                    self.cold_sweep_any_missed = (retired, cur_frame);
                }
            }
            return 0;
        }
        very_cold.sort_unstable_by_key(|&(sub, _)| sub);
        let rem = PERSISTENT_COLD_SWEEP_LIMIT.saturating_sub(very_cold.len());
        if rem == 0 {
            warm_cold.clear();
        } else if !warm_cold.is_empty() {
            if warm_cold.len() > rem {
                warm_cold.select_nth_unstable_by_key(rem, |&(sub, _)| sub);
                warm_cold.truncate(rem);
            }
            warm_cold.sort_unstable_by_key(|&(sub, _)| sub);
        }
        let mut swept = 0usize;
        for (_, key) in very_cold.into_iter().chain(warm_cold).rev() {
            let slot = persistent_l1_slot(key, self.l1_mask);
            if self.l1[slot].0 == key {
                self.l1[slot] = EMPTY_PERSISTENT_L1_ENTRY;
                self.l1_sub[slot] = 0;
                self.l1_frame[slot] = 0;
            }
            if let Some(entry) = self.sets.remove(&key) {
                self.free_sets.entry(key.0).or_default().push_front((
                    entry.last_used_sub,
                    entry.set,
                    entry.pool_gen,
                ));
                swept += 1;
            }
            if has_alt {
                if let Some(alt) = self.sets_alt.remove(&key) {
                    self.free_sets.entry(key.0).or_default().push_front((
                        alt.last_used_sub,
                        alt.set,
                        alt.pool_gen,
                    ));
                    swept += 1;
                }
            }
        }
        swept
    }

    /// Compact all four reverse-reference maps against live `sets` and `sets_alt`.
    fn compact_refs(&mut self) {
        let (sets, alts) = (&self.sets, &self.sets_alt);
        let is_live = |k: &DescSetKey| sets.contains_key(k) || alts.contains_key(k);
        let live = compact_desc_refs(&mut self.ref_img_views, is_live)
            + compact_desc_refs(&mut self.ref_buf_views, is_live)
            + compact_desc_refs(&mut self.ref_samplers, is_live)
            + compact_desc_refs(&mut self.ref_buffers, is_live);
        self.ref_count = live;
        self.ref_limit = (live * 2).max(DESC_REF_COMPACT_MIN);
    }

    /// Forget every set, leaving the `(pool, weight_class)` pairs for the
    /// caller to destroy or recycle.
    fn clear(&mut self) -> Vec<(vk::DescriptorPool, u8)> {
        self.l1.fill(EMPTY_PERSISTENT_L1_ENTRY);
        self.l1_sub.fill(0);
        self.l1_frame.fill(0);
        self.l1_stamp_active = false;
        self.l1_sub_dirty = false;
        self.sets.clear();
        self.sets_alt.clear();
        self.ref_img_views.clear();
        self.ref_buf_views.clear();
        self.ref_samplers.clear();
        self.ref_buffers.clear();
        self.ref_count = 0;
        self.allocated_count = 0;
        self.free_sets.clear();
        self.active_pool = 0;
        self.cold_sweep_missed_layouts = [(vk::DescriptorSetLayout::null(), 0, 0); 4];
        self.cold_sweep_missed_cursor = 0;
        self.cold_sweep_any_missed = (0, 0);
        std::mem::take(&mut self.pools)
            .into_iter()
            .map(|p| (p.pool, p.weight_class))
            .collect()
    }

    /// Retire only the oldest eighth of live pools (preserving 87.5% of warm recent sets),
    /// or all pools when only one pool exists. Returns the retired `(pool, weight_class)` pairs.
    fn retire_oldest_chunk(&mut self) -> Vec<(vk::DescriptorPool, u8)> {
        if self.pools.len() <= 1 {
            return self.clear();
        }
        let retire_count = (self.pools.len() / 8).max(1);
        let retired: Vec<PersistentPool> = self.pools.drain(..retire_count).collect();
        let cutoff_gen = retired.last().map_or(0, |p| p.pool_gen);
        let retired_allocated: usize = retired.iter().map(|p| p.allocated).sum();
        self.allocated_count = self.allocated_count.saturating_sub(retired_allocated);
        self.active_pool = self.active_pool.saturating_sub(retire_count);
        self.cold_sweep_missed_layouts = [(vk::DescriptorSetLayout::null(), 0, 0); 4];
        self.cold_sweep_missed_cursor = 0;
        self.cold_sweep_any_missed = (0, 0);
        self.flush_l1_sub();
        self.l1.fill(EMPTY_PERSISTENT_L1_ENTRY);
        self.l1_sub.fill(0);
        self.l1_frame.fill(0);
        self.l1_sub_dirty = false;
        self.sets.retain(|_, entry| entry.pool_gen > cutoff_gen);
        self.sets_alt.retain(|_, entry| entry.pool_gen > cutoff_gen);
        self.free_sets.retain(|_, queue| {
            queue.retain(|&(_, _, g)| g > cutoff_gen);
            !queue.is_empty()
        });
        self.compact_refs();
        retired
            .into_iter()
            .map(|p| (p.pool, p.weight_class))
            .collect()
    }

    #[inline]
    fn push_unique_ref(
        map: &mut FastU64KeyMap,
        seen: &mut [u64; 32],
        seen_len: &mut usize,
        raw: u64,
        key: DescSetKey,
    ) -> usize {
        if seen[..*seen_len].contains(&raw) {
            return 0;
        }
        if *seen_len < seen.len() {
            seen[*seen_len] = raw;
            *seen_len += 1;
        }
        let entry = map.entry(raw).or_default();
        if entry.last().copied() == Some(key) {
            0
        } else {
            entry.push(key);
            1
        }
    }

    /// See [`CommandRecorder::record_persistent_refs`].
    fn record_refs(
        &mut self,
        device: &VulkanDevice,
        key: DescSetKey,
        img_infos: &[vk::DescriptorImageInfo],
        texel_views: &[vk::BufferView],
        buf_infos: &[vk::DescriptorBufferInfo],
    ) {
        // Compact BEFORE pushing `key`'s refs, because callers insert `key` into
        // `sets` immediately after `record_refs` returns.
        if self.ref_count > self.ref_limit {
            self.compact_refs();
        }
        let dummy_sampler = device.dummy_sampler();
        let dummy_bv = device.dummy_buffer_view();
        let dummy_buf = device.dummy_buffer();
        let mut seen_imgs = [0u64; 32];
        let mut seen_imgs_len = 0usize;
        let mut seen_samplers = [0u64; 32];
        let mut seen_samplers_len = 0usize;
        let mut seen_bvs = [0u64; 32];
        let mut seen_bvs_len = 0usize;
        let mut seen_bufs = [0u64; 32];
        let mut seen_bufs_len = 0usize;
        let mut added = 0usize;
        for info in img_infos {
            if !device.is_dummy_image_view(info.image_view) {
                added += Self::push_unique_ref(
                    &mut self.ref_img_views,
                    &mut seen_imgs,
                    &mut seen_imgs_len,
                    info.image_view.as_raw(),
                    key,
                );
            }
            if info.sampler != vk::Sampler::null() && info.sampler != dummy_sampler {
                added += Self::push_unique_ref(
                    &mut self.ref_samplers,
                    &mut seen_samplers,
                    &mut seen_samplers_len,
                    info.sampler.as_raw(),
                    key,
                );
            }
        }
        for &bv in texel_views {
            if bv != vk::BufferView::null() && bv != dummy_bv {
                added += Self::push_unique_ref(
                    &mut self.ref_buf_views,
                    &mut seen_bvs,
                    &mut seen_bvs_len,
                    bv.as_raw(),
                    key,
                );
            }
        }
        for info in buf_infos {
            if info.buffer != vk::Buffer::null() && info.buffer != dummy_buf {
                added += Self::push_unique_ref(
                    &mut self.ref_buffers,
                    &mut seen_bufs,
                    &mut seen_bufs_len,
                    info.buffer.as_raw(),
                    key,
                );
            }
        }
        self.ref_count += added;
    }

    /// See [`CommandRecorder::record_persistent_refs_from_template`].
    fn record_refs_from_template(
        &mut self,
        device: &VulkanDevice,
        key: DescSetKey,
        specs: &[crate::pipeline_cache::BindingSpec],
        template_data: &[crate::pipeline_cache::Set2TemplateData],
    ) {
        if self.ref_count > self.ref_limit {
            self.compact_refs();
        }
        let dummy_sampler = device.dummy_sampler();
        let dummy_bv = device.dummy_buffer_view();
        let mut seen_imgs = [0u64; 32];
        let mut seen_imgs_len = 0usize;
        let mut seen_samplers = [0u64; 32];
        let mut seen_samplers_len = 0usize;
        let mut seen_bvs = [0u64; 32];
        let mut seen_bvs_len = 0usize;
        let mut added = 0usize;
        let mut cursor = 0usize;
        for spec in specs {
            let count = usize::try_from(spec.count.max(1)).unwrap_or(1);
            let Some(slice) = template_data.get(cursor..cursor + count) else {
                break;
            };
            cursor += count;
            match spec.descriptor_type() {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                | vk::DescriptorType::SAMPLED_IMAGE
                | vk::DescriptorType::STORAGE_IMAGE
                | vk::DescriptorType::SAMPLER => {
                    let has_img = spec.descriptor_type() != vk::DescriptorType::SAMPLER;
                    let has_sampler = matches!(
                        spec.descriptor_type(),
                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::SAMPLER
                    );
                    for entry in slice {
                        // SAFETY: caller populated `entry.image` for image/sampler descriptors.
                        let info = unsafe { entry.image };
                        if has_img && !device.is_dummy_image_view(info.image_view) {
                            added += Self::push_unique_ref(
                                &mut self.ref_img_views,
                                &mut seen_imgs,
                                &mut seen_imgs_len,
                                info.image_view.as_raw(),
                                key,
                            );
                        }
                        if has_sampler
                            && info.sampler != vk::Sampler::null()
                            && info.sampler != dummy_sampler
                        {
                            added += Self::push_unique_ref(
                                &mut self.ref_samplers,
                                &mut seen_samplers,
                                &mut seen_samplers_len,
                                info.sampler.as_raw(),
                                key,
                            );
                        }
                    }
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    for entry in slice {
                        // SAFETY: caller populated `entry.buffer_view` for texel buffers.
                        let bv = unsafe { entry.buffer_view };
                        if bv != vk::BufferView::null() && bv != dummy_bv {
                            added += Self::push_unique_ref(
                                &mut self.ref_buf_views,
                                &mut seen_bvs,
                                &mut seen_bvs_len,
                                bv.as_raw(),
                                key,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        self.ref_count += added;
    }

    /// Drop the sets that reference `resource`. They become rewritable once the
    /// submission `last_sub` retires.
    fn evict(&mut self, resource: &DeferredResource, last_sub: u64) {
        let keys = match resource {
            DeferredResource::ImageView(v) => self.ref_img_views.remove(&v.as_raw()),
            DeferredResource::BufferView(v) => self.ref_buf_views.remove(&v.as_raw()),
            DeferredResource::Sampler(s) => self.ref_samplers.remove(&s.as_raw()),
            DeferredResource::Buffer(b, _) | DeferredResource::ImportedBuffer(b, _) => {
                self.ref_buffers.remove(&b.as_raw())
            }
            _ => None,
        };
        for key in keys.into_iter().flatten() {
            let slot = persistent_l1_slot(key, self.l1_mask);
            if self.l1[slot].0 == key {
                self.l1[slot] = EMPTY_PERSISTENT_L1_ENTRY;
                self.l1_sub[slot] = 0;
            }
            let evicted = [self.sets.remove(&key), self.sets_alt.remove(&key)];
            for entry in evicted.into_iter().flatten() {
                self.free_sets.entry(key.0).or_default().push_back((
                    last_sub,
                    entry.set,
                    entry.pool_gen,
                ));
            }
        }
    }

    /// Take an evicted set of `layout` that no submission after `retired` used,
    /// returning `(set, pool_gen)`.
    fn take_free_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        retired: u64,
    ) -> Option<(vk::DescriptorSet, u64)> {
        let free = self.free_sets.get_mut(&layout)?;
        if free.front()?.0 > retired {
            return None;
        }
        let (_, set, pool_gen) = free.pop_front()?;
        Some((set, pool_gen))
    }

    /// Return the first live pool index at or after `active_pool` whose
    /// `exhausted_type_mask` does not intersect `required_mask`.
    #[inline]
    fn find_candidate_pool(&self, required_mask: u8) -> Option<usize> {
        self.pools
            .get(self.active_pool..)?
            .iter()
            .position(|p| p.can_satisfy(required_mask))
            .map(|offset| self.active_pool + offset)
    }

    /// Whether any live pool at or after `active_pool` can still satisfy
    /// `required_mask` without creating or recycling another pool.
    #[inline]
    fn has_candidate_pool(&self, required_mask: u8) -> bool {
        self.find_candidate_pool(required_mask).is_some()
    }

    /// Record that `pools[idx]` returned `ERROR_OUT_OF_POOL_MEMORY` for
    /// `required_mask` without abandoning unaffected descriptor types in that
    /// pool, advancing `active_pool` only past completely exhausted pools.
    #[inline]
    fn mark_pool_exhausted(&mut self, idx: usize, required_mask: u8) {
        if let Some(pool) = self.pools.get_mut(idx) {
            pool.mark_exhausted(required_mask);
        }
        while self
            .pools
            .get(self.active_pool)
            .is_some_and(|p| p.is_fully_exhausted(self.kind))
        {
            self.active_pool += 1;
        }
    }

    /// Pop a reset retired pool preferring `weight_class`, falling back to any
    /// recycled pool only when none match.
    fn take_matching_recycled_pool(
        &mut self,
        weight_class: u8,
    ) -> Option<(vk::DescriptorPool, u8)> {
        if let Some(idx) = self
            .recycled_pools
            .iter()
            .rposition(|&(_, wc)| wc == weight_class)
        {
            return Some(self.recycled_pools.swap_remove(idx));
        }
        self.recycled_pools.pop()
    }

    /// Register a newly attached pool (fresh or recycled) with 1 allocated set
    /// without abandoning earlier partially-used pools.
    #[inline]
    fn push_pool(&mut self, pool: vk::DescriptorPool, weight_class: u8) -> u64 {
        let pool_gen = self.next_pool_gen;
        self.next_pool_gen = self.next_pool_gen.wrapping_add(1).max(1);
        self.active_pool = self.active_pool.min(self.pools.len());
        self.pools.push(PersistentPool {
            pool,
            pool_gen,
            allocated: 1,
            exhausted_type_mask: 0,
            weight_class,
        });
        self.allocated_count += 1;
        pool_gen
    }

    /// Allocate a set from the pool chain, reusing live pools whose
    /// `exhausted_type_mask` does not intersect the requested descriptor types,
    /// then preferring a reset retired pool with matching `weight_class` before
    /// creating a new Vulkan descriptor pool. Returns `(set, pool_gen)`.
    fn allocate(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        min_descriptors: u32,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> Result<(vk::DescriptorSet, u64), VulkanError> {
        let dev = device.device();
        let layouts = [layout];
        let required_mask = required_descriptor_type_mask(self.kind, required_counts);
        let weight_class = pool_weight_class(self.kind, required_counts);

        for idx in self.active_pool..self.pools.len() {
            if !self.pools[idx].can_satisfy(required_mask) {
                continue;
            }
            let dp = self.pools[idx].pool;
            let pool_gen = self.pools[idx].pool_gen;
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            // SAFETY: `dp` belongs to this device and `layout` is live.
            match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => {
                    self.pools[idx].allocated += 1;
                    self.allocated_count += 1;
                    return Ok((sets[0], pool_gen));
                }
                Err(
                    vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION,
                ) => {
                    self.mark_pool_exhausted(idx, required_mask);
                }
                Err(e) => return Err(e.into()),
            }
        }

        let mut tried_recycled: Vec<(vk::DescriptorPool, u8)> = Vec::new();
        while let Some((dp, wc)) = self.take_matching_recycled_pool(weight_class) {
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            // SAFETY: `dp` was reset via `vkResetDescriptorPool` after retirement
            // and `layout` is live.
            match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => {
                    self.recycled_pools.extend(tried_recycled);
                    let pool_gen = self.push_pool(dp, wc);
                    return Ok((sets[0], pool_gen));
                }
                Err(
                    vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION,
                ) => {
                    tried_recycled.push((dp, wc));
                }
                Err(e) => {
                    self.recycled_pools.push((dp, wc));
                    self.recycled_pools.extend(tried_recycled);
                    return Err(e.into());
                }
            }
        }
        self.recycled_pools.extend(tried_recycled);

        let (max_sets, pool_sizes) = self.kind.pool_sizes(
            min_descriptors,
            required_counts,
            device.is_very_low_vram_discrete(),
        );
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        // SAFETY: valid create info; the pool is retired or destroyed by the recorder.
        let dp = unsafe { dev.create_descriptor_pool(&info, None) }?;
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(dp)
            .set_layouts(&layouts);
        // SAFETY: `dp` belongs to this device and `layout` is live.
        match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
            Ok(sets) => {
                let pool_gen = self.push_pool(dp, weight_class);
                Ok((sets[0], pool_gen))
            }
            Err(e) => {
                // SAFETY: `dp` has zero allocated sets.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
                Err(e.into())
            }
        }
    }
}

/// Descriptor sets allocated at once for a [`BindlessRing`]: enough for an array that
/// changes once per submission, with several submissions in flight.
const BINDLESS_RING_POOL_SETS: u32 = 8;

/// Descriptors per set from which on only [`BINDLESS_RING_LARGE_POOL_SETS`] are
/// allocated at once, as creating a pool takes time in proportion to its size.
const BINDLESS_LARGE_SET: u32 = 16_384;

/// [`BINDLESS_RING_POOL_SETS`] of rings with large sets.
const BINDLESS_RING_LARGE_POOL_SETS: u32 = 4;

/// Most descriptor sets in one [`BindlessRing`]. More than [`BINDLESS_RING_POOL_SETS`]
/// are only needed by arrays that keep changing between the draws of a submission, or
/// if frames take many submissions: with 16 of them, two frames in flight use all.
const BINDLESS_RING_MAX_SLOTS: usize = 32;

/// Most descriptor sets in one [`BindlessRing`] whose sets hold more than
/// [`BINDLESS_LARGE_SET`] descriptors, bounding descriptor VRAM for large
/// dummy-filled arrays.
const BINDLESS_RING_LARGE_MAX_SLOTS: usize = 8;

/// Maximum descriptor set slots allowed in a [`BindlessRing`] for sets of
/// `count` descriptors.
#[inline]
const fn bindless_ring_max_slots(count: u32) -> usize {
    if count > BINDLESS_LARGE_SET {
        BINDLESS_RING_LARGE_MAX_SLOTS
    } else {
        BINDLESS_RING_MAX_SLOTS
    }
}

/// Cleared per-set fast-skip stamp `(layout, gen_a, gen_b)`.
const EMPTY_BOUND_SET_STAMP: (vk::DescriptorSetLayout, u64, u64) =
    (vk::DescriptorSetLayout::null(), 0, 0);

/// Most [`BindlessRing`]s kept at a time.
const BINDLESS_RING_MAX_RINGS: usize = 128;

/// Submissions a [`BindlessRing`] has to be unused for before it makes room for others.
const BINDLESS_RING_IDLE_SUBMISSIONS: u64 = 1024;

/// Submissions to wait for after a descriptor pool could not be created before the
/// next one is tried.
const BINDLESS_RING_RETRY_SUBMISSIONS: u64 = 64;

/// Dummy descriptors written with one `VkWriteDescriptorSet` when a set is filled.
const BINDLESS_DUMMY_CHUNK: u32 = 4096;

/// Whether bindless sets of `device` only get descriptors for the elements that hold
/// something, and for the first one, rather than dummies for all others.
///
/// Not on Intel, where non-uniform indexing uses a subgroup waterfall loop over 2x2 helper
/// lanes that may touch any element.
pub(crate) const fn has_sparse_bindless_sets(_device: &VulkanDevice) -> bool {
    false
}

/// Names one [`BindlessRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BindlessRingKey {
    pub(crate) array_id: u64,
    pub(crate) layout: vk::DescriptorSetLayout,
    /// Descriptors in each set.
    pub(crate) count: u32,
    /// Second ring of the same array, for drivers that ignore it when the set that is
    /// already bound is bound again.
    pub(crate) alt: bool,
}

/// State of a [`BindlessSource`] at one point in time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BindlessVersion {
    /// Hash of the contents, including which images are also being rendered to.
    pub(crate) fingerprint: (u64, u64),
    /// Number of the last change of the array.
    pub(crate) mutation_seq: u64,
    /// Changes whenever an image may need another layout. Never `0`.
    pub(crate) pin_generation: u64,
}

/// Contents of one array element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindlessDescriptor {
    /// Raw image view or texel buffer view.
    pub(crate) view: u64,
    /// Raw sampler.
    pub(crate) sampler: u64,
    pub(crate) layout: vk::ImageLayout,
}

impl BindlessDescriptor {
    /// Stands for contents with a destroyed handle. Never equal to anything new, not
    /// even if the driver hands out the same handle again.
    const GONE: Self = Self {
        view: u64::MAX,
        sampler: u64::MAX,
        layout: vk::ImageLayout::UNDEFINED,
    };

    const fn handle(self, is_sampler: bool) -> u64 {
        if is_sampler { self.sampler } else { self.view }
    }

    fn image_info(self) -> vk::DescriptorImageInfo {
        vk::DescriptorImageInfo::default()
            .sampler(vk::Sampler::from_raw(self.sampler))
            .image_view(vk::ImageView::from_raw(self.view))
            .image_layout(self.layout)
    }

    fn texel_view(self) -> vk::BufferView {
        vk::BufferView::from_raw(self.view)
    }
}

/// Whether descriptors of type `ty` are buffer views rather than images or samplers.
const fn is_texel_buffer(ty: vk::DescriptorType) -> bool {
    matches!(
        ty,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER
    )
}

/// What a [`BindlessSource`] wants to have in one element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindlessElement {
    pub(crate) descriptor: BindlessDescriptor,
    /// Whether the image is also being rendered to, which `descriptor` accounts for.
    pub(crate) aliased: bool,
    /// Whether the array still names a view or sampler that was destroyed, and that
    /// `descriptor` therefore replaces.
    pub(crate) dead: bool,
}

/// A bindless array whose contents a [`BindlessRing`] keeps in descriptor sets.
pub(crate) trait BindlessSource {
    fn version(&self) -> BindlessVersion;
    fn binding(&self) -> u32;
    fn descriptor_type(&self) -> vk::DescriptorType;
    /// Whether the set layout leaves the number of descriptors to the allocation.
    fn has_variable_count(&self) -> bool;
    /// What to put in elements that hold nothing.
    fn dummy(&self) -> BindlessDescriptor;
    /// Elements that hold something.
    fn populated(&self) -> Vec<u32>;
    /// Elements whose image is also being rendered to.
    fn aliased(&self) -> Vec<u32>;
    /// Elements that changed after the change number `mutation_seq`, and maybe others.
    /// `None` if that is not known anymore.
    fn changed_since(&self, mutation_seq: u64) -> Option<Vec<u32>>;
    /// Elements whose image may need another layout than it did at the pin generation
    /// `since_pin_gen`, and maybe others. `None` if that is not known anymore.
    fn pin_changes_since(&self, since_pin_gen: u64) -> Option<Vec<u32>>;
    /// Replace the contents of `resolved` with those of `elements`, in the same order.
    fn resolve(&self, elements: &[u32], resolved: &mut Vec<BindlessElement>);
}

/// What [`BindlessSlot::outdated_elements`] had to look at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindlessScan {
    /// Just what changed since the set was last used.
    Changes,
    /// Everything, as the set was never used.
    New,
    /// Everything, as the changes of the array are not known.
    ChangesUnknown,
    /// Everything, as the images that need another layout are not known.
    PinsUnknown,
}

/// One descriptor set of a [`BindlessRing`].
#[derive(Clone)]
struct BindlessSlot {
    set: vk::DescriptorSet,
    last_used_sub_id: u64,
    /// Version of the array that the set was last brought up to.
    synced: BindlessVersion,
    /// Whether all elements that are not in `written` have a dummy descriptor. They have
    /// none at all otherwise, see [`has_sparse_bindless_sets`].
    is_filled: bool,
    /// Everything in the set apart from the dummy descriptors that it was filled with.
    written: HashMap<u32, BindlessDescriptor, BuildHasherDefault<FastDescKeyHasher>>,
    /// Elements whose view or sampler was destroyed since then.
    stale: Vec<u32>,
    /// Elements written as [`BindlessElement::aliased`].
    aliased: Vec<u32>,
    /// Elements written as [`BindlessElement::dead`].
    dead: Vec<u32>,
}

impl BindlessSlot {
    /// A set with nothing but dummy descriptors.
    fn new(set: vk::DescriptorSet) -> Self {
        Self {
            set,
            last_used_sub_id: 0,
            synced: BindlessVersion::default(),
            is_filled: true,
            written: HashMap::default(),
            stale: Vec::new(),
            aliased: Vec::new(),
            dead: Vec::new(),
        }
    }

    /// A set without any descriptors.
    fn new_empty(set: vk::DescriptorSet) -> Self {
        Self {
            is_filled: false,
            ..Self::new(set)
        }
    }

    /// Whether the set holds the views and samplers of `version`. Images may need
    /// another layout than the one they were written with.
    fn has_contents_of(&self, version: &BindlessVersion) -> bool {
        self.stale.is_empty()
            && self.synced.fingerprint == version.fingerprint
            // The array may name another view by now that has the same hash.
            && (self.dead.is_empty() || self.synced.mutation_seq == version.mutation_seq)
    }

    /// Whether the set can be used for `version` as it is.
    fn is_current(&self, version: &BindlessVersion) -> bool {
        self.synced.pin_generation == version.pin_generation && self.has_contents_of(version)
    }

    /// Whether the set can be used for `version` as it is because all images that need
    /// another layout since it was last used belong to other arrays.
    fn misses_only_foreign_pins(
        &self,
        version: &BindlessVersion,
        source: &impl BindlessSource,
    ) -> bool {
        self.synced.pin_generation != 0
            && self.has_contents_of(version)
            && source
                .pin_changes_since(self.synced.pin_generation)
                .is_some_and(|changed| changed.is_empty())
    }

    /// Fill `elements` with those of the first `count` whose contents may differ from
    /// `source`, in ascending order.
    fn outdated_elements(
        &self,
        count: u32,
        source: &impl BindlessSource,
        elements: &mut Vec<u32>,
    ) -> BindlessScan {
        let version = source.version();
        let is_new = self.synced.pin_generation == 0;
        let pinned = if is_new {
            None
        } else if self.synced.pin_generation == version.pin_generation {
            Some(Vec::new())
        } else {
            source.pin_changes_since(self.synced.pin_generation)
        };
        // `source` can also be older than the set, if the array was changed for another
        // draw in between.
        let since = self.synced.mutation_seq.min(version.mutation_seq);
        let changed = pinned
            .is_some()
            .then(|| source.changed_since(since))
            .flatten();
        elements.clear();
        let scan = match (pinned, changed) {
            (Some(pinned), Some(changed)) => {
                elements.extend(pinned);
                elements.extend(changed);
                BindlessScan::Changes
            }
            (pinned, _) => {
                elements.extend(source.populated());
                elements.extend(self.written.keys().copied());
                if is_new {
                    if !self.is_filled {
                        // Gets at least a dummy, as shaders use it for empty handles.
                        elements.push(0);
                    }
                    BindlessScan::New
                } else if pinned.is_none() {
                    BindlessScan::PinsUnknown
                } else {
                    BindlessScan::ChangesUnknown
                }
            }
        };
        elements.extend_from_slice(&self.stale);
        elements.extend_from_slice(&self.aliased);
        elements.extend_from_slice(&self.dead);
        elements.extend(source.aliased());
        elements.retain(|&element| element < count);
        elements.sort_unstable();
        elements.dedup();
        scan
    }

    /// Note that `elements`, all that [`Self::outdated_elements`] found, now have the
    /// contents `resolved`, and fill `writes` with the descriptors to write for that.
    fn apply(
        &mut self,
        elements: &[u32],
        resolved: &[BindlessElement],
        dummy: BindlessDescriptor,
        version: BindlessVersion,
        writes: &mut Vec<(u32, BindlessDescriptor)>,
    ) {
        self.synced = version;
        self.stale.clear();
        self.aliased.clear();
        self.dead.clear();
        writes.clear();
        for (&element, new) in elements.iter().zip(resolved) {
            if new.aliased {
                self.aliased.push(element);
            }
            if new.dead {
                self.dead.push(element);
            }
            let filled = self.is_filled.then_some(dummy);
            let old = self.written.get(&element).copied().or(filled);
            if old == Some(new.descriptor) {
                continue;
            }
            if self.is_filled && new.descriptor == dummy {
                self.written.remove(&element);
            } else {
                self.written.insert(element, new.descriptor);
            }
            writes.push((element, new.descriptor));
        }
    }
}

/// Descriptor sets with the last few versions of one bindless array. When the array
/// changes, a set that the GPU is done with only gets the elements that changed since
/// it was last used.
#[derive(Default)]
struct BindlessRing {
    slots: Vec<BindlessSlot>,
    /// Allocated sets that were not used yet, and so hold nothing at all.
    free_sets: Vec<vk::DescriptorSet>,
    /// Pools of all these sets, with the number of descriptors they reserve.
    pools: Vec<(vk::DescriptorPool, u64)>,
    last_used_sub_id: u64,
}

impl BindlessRing {
    /// Slot with the latest contents.
    fn newest_slot(&self) -> Option<&BindlessSlot> {
        self.slots
            .iter()
            .max_by_key(|slot| slot.synced.mutation_seq)
    }

    /// Index of the slot with the latest contents among those that no submission after
    /// `retired_sub` uses. Leaves out the set `avoid_set`.
    fn newest_retired_slot(
        &self,
        retired_sub: u64,
        avoid_set: Option<vk::DescriptorSet>,
    ) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.last_used_sub_id <= retired_sub)
            .filter(|(_, slot)| Some(slot.set) != avoid_set)
            .max_by_key(|(_, slot)| slot.synced.mutation_seq)
            .map(|(index, _)| index)
    }

    /// Index of a slot other than that of `avoid_set` that can be used for `version` of
    /// `source` without writing anything to it.
    fn ready_slot(
        &self,
        version: &BindlessVersion,
        source: &impl BindlessSource,
        avoid_set: Option<vk::DescriptorSet>,
    ) -> Option<usize> {
        let find = |is_ready: &dyn Fn(&BindlessSlot) -> bool| {
            self.slots
                .iter()
                .position(|slot| Some(slot.set) != avoid_set && is_ready(slot))
        };
        find(&|slot| slot.is_current(version))
            .or_else(|| find(&|slot| slot.misses_only_foreign_pins(version, source)))
    }
}

/// Ring elements that a raw view or sampler was written to.
type BindlessRefMap =
    HashMap<u64, Vec<(BindlessRingKey, u32)>, BuildHasherDefault<FastDescKeyHasher>>;

/// All [`BindlessRing`]s of a [`CommandRecorder`].
#[derive(Default)]
struct BindlessRings {
    rings: HashMap<BindlessRingKey, BindlessRing, BuildHasherDefault<FastDescKeyHasher>>,
    /// Where each handle in [`BindlessSlot::written`] is found. May also name elements
    /// that hold something else by now.
    image_views: BindlessRefMap,
    buffer_views: BindlessRefMap,
    samplers: BindlessRefMap,
    /// Elements in the three maps, and the number of them that triggers a cleanup.
    ref_count: usize,
    ref_limit: usize,
    /// `UPDATE_AFTER_BIND` descriptors reserved by the pools of all rings.
    uab_reserved: u64,
    /// First submission that may create a pool again after that failed.
    retry_sub_id: u64,
    /// Elements looked at by the last update of a set, what they should hold, and which
    /// of them were written. Only kept for their allocations.
    outdated_scratch: Vec<u32>,
    resolved_scratch: Vec<BindlessElement>,
    writes_scratch: Vec<(u32, BindlessDescriptor)>,
    /// [`BINDLESS_DUMMY_CHUNK`] dummy descriptors of the type and contents that a set was
    /// last filled with.
    dummies: Option<((vk::DescriptorType, BindlessDescriptor), BindlessInfos)>,
}

impl BindlessRings {
    /// [`BINDLESS_DUMMY_CHUNK`] times the dummy descriptor of `source`.
    fn dummy_infos(&mut self, source: &impl BindlessSource) -> &BindlessInfos {
        let key = (source.descriptor_type(), source.dummy());
        if self
            .dummies
            .as_ref()
            .is_some_and(|(cached, _)| *cached != key)
        {
            self.dummies = None;
        }
        let (_, infos) = self.dummies.get_or_insert_with(|| {
            let dummies = std::iter::repeat_n(key.1, BINDLESS_DUMMY_CHUNK as usize);
            (key, BindlessInfos::new(source, dummies))
        });
        infos
    }

    /// Remember where the handles in `writes` went.
    fn track(
        &mut self,
        key: BindlessRingKey,
        source: &impl BindlessSource,
        writes: &[(u32, BindlessDescriptor)],
    ) {
        if self.ref_count > self.ref_limit.max(DESC_REF_COMPACT_MIN) {
            self.compact_refs();
        }
        let dummy = source.dummy();
        let views = if is_texel_buffer(source.descriptor_type()) {
            &mut self.buffer_views
        } else {
            &mut self.image_views
        };
        for &(element, descriptor) in writes {
            for (map, raw, fallback) in [
                (&mut *views, descriptor.view, dummy.view),
                (&mut self.samplers, descriptor.sampler, dummy.sampler),
            ] {
                if raw == 0 || raw == fallback {
                    continue;
                }
                let refs = map.entry(raw).or_default();
                if refs.last() != Some(&(key, element)) {
                    refs.push((key, element));
                    self.ref_count += 1;
                }
            }
        }
    }

    /// Forget elements that no longer hold the handle they are listed under.
    fn compact_refs(&mut self) {
        let rings = &self.rings;
        let mut remaining = 0usize;
        for (map, is_sampler) in [
            (&mut self.image_views, false),
            (&mut self.buffer_views, false),
            (&mut self.samplers, true),
        ] {
            map.retain(|&raw, refs| {
                refs.sort_unstable();
                refs.dedup();
                refs.retain(|(key, element)| {
                    rings.get(key).is_some_and(|ring| {
                        ring.slots.iter().any(|slot| {
                            slot.written
                                .get(element)
                                .is_some_and(|written| written.handle(is_sampler) == raw)
                        })
                    })
                });
                remaining += refs.len();
                !refs.is_empty()
            });
        }
        self.ref_count = remaining;
        self.ref_limit = remaining.saturating_mul(2);
    }

    /// Have every element that holds the view or sampler `resource`, which is about to
    /// be destroyed, written again before its set is used the next time.
    fn invalidate(&mut self, resource: &DeferredResource) {
        let (raw, is_sampler, refs) = match resource {
            DeferredResource::ImageView(view) => (
                view.as_raw(),
                false,
                self.image_views.remove(&view.as_raw()),
            ),
            DeferredResource::BufferView(view) => (
                view.as_raw(),
                false,
                self.buffer_views.remove(&view.as_raw()),
            ),
            DeferredResource::Sampler(sampler) => (
                sampler.as_raw(),
                true,
                self.samplers.remove(&sampler.as_raw()),
            ),
            _ => return,
        };
        let refs = refs.unwrap_or_default();
        self.ref_count = self.ref_count.saturating_sub(refs.len());
        for (key, element) in refs {
            let Some(ring) = self.rings.get_mut(&key) else {
                continue;
            };
            for slot in &mut ring.slots {
                if let Some(written) = slot.written.get_mut(&element) {
                    if written.handle(is_sampler) == raw {
                        *written = BindlessDescriptor::GONE;
                        slot.stale.push(element);
                    }
                }
            }
        }
    }
}

/// How many sets with `count` descriptors to allocate at once: as many as a ring
/// usually needs, fewer if they are large, just one if they are large for a device
/// that allows `max_uab` descriptors, or none if there is no room next to the `reserved`
/// ones, of which `ring_reserved` belong to rings.
fn bindless_pool_sets(count: u32, max_uab: u64, reserved: u64, ring_reserved: u64) -> u32 {
    let heap = max_uab.max(65_536);
    let room = (heap.saturating_mul(7) / 8)
        .max(65_536)
        .saturating_sub(reserved);
    // Leaves half of the heap to everything else.
    let ring_room = (heap / 2)
        .clamp(65_536, 4_194_304)
        .saturating_sub(ring_reserved);
    let room = room.min(ring_room);
    let wanted = if count >= BINDLESS_LARGE_SET {
        BINDLESS_RING_LARGE_POOL_SETS
    } else {
        BINDLESS_RING_POOL_SETS
    };
    let all = u64::from(count) * u64::from(wanted);
    if all <= heap / 16 && all <= room {
        wanted
    } else {
        u32::from(u64::from(count) <= room)
    }
}

/// Create a pool and `sets` descriptor sets for the ring `key` from it.
fn create_bindless_sets(
    device: &VulkanDevice,
    key: &BindlessRingKey,
    source: &impl BindlessSource,
    sets: u32,
) -> Option<(vk::DescriptorPool, Vec<vk::DescriptorSet>)> {
    let dev = device.device();
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: source.descriptor_type(),
        descriptor_count: key.count.saturating_mul(sets),
    }];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(sets)
        .pool_sizes(&pool_sizes);
    // SAFETY: valid create info; the pool is destroyed below or together with its ring.
    let pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }.ok()?;
    let layouts = vec![key.layout; sets as usize];
    let counts = vec![key.count; sets as usize];
    let mut count_info =
        vk::DescriptorSetVariableDescriptorCountAllocateInfo::default().descriptor_counts(&counts);
    let mut alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    if source.has_variable_count() {
        alloc_info = alloc_info.push_next(&mut count_info);
    }
    // SAFETY: `pool` belongs to this device, and the layout of the ring is live.
    let Ok(allocated) = (unsafe { dev.allocate_descriptor_sets(&alloc_info) }) else {
        // SAFETY: nothing was allocated from `pool`.
        unsafe { dev.destroy_descriptor_pool(pool, None) };
        return None;
    };
    Some((pool, allocated))
}

/// Descriptors in the form that `vkUpdateDescriptorSets` takes them.
enum BindlessInfos {
    Images(Vec<vk::DescriptorImageInfo>),
    TexelViews(Vec<vk::BufferView>),
}

impl BindlessInfos {
    fn new(
        source: &impl BindlessSource,
        descriptors: impl Iterator<Item = BindlessDescriptor>,
    ) -> Self {
        if is_texel_buffer(source.descriptor_type()) {
            Self::TexelViews(descriptors.map(BindlessDescriptor::texel_view).collect())
        } else {
            Self::Images(descriptors.map(BindlessDescriptor::image_info).collect())
        }
    }

    /// A write of the descriptors `range` to the elements of `set` from `first` on.
    fn write(
        &self,
        range: Range<usize>,
        source: &impl BindlessSource,
        set: vk::DescriptorSet,
        first: u32,
    ) -> vk::WriteDescriptorSet<'_> {
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(source.binding())
            .dst_array_element(first)
            .descriptor_type(source.descriptor_type());
        match self {
            Self::Images(infos) => write.image_info(&infos[range]),
            Self::TexelViews(views) => write.texel_buffer_view(&views[range]),
        }
    }
}

/// Put the dummy descriptors `infos` of [`BindlessRings::dummy_infos`] in all `count`
/// elements of `set`, so that no element a shader may touch by accident is ever
/// uninitialized.
fn fill_bindless_set(
    device: &VulkanDevice,
    source: &impl BindlessSource,
    infos: &BindlessInfos,
    set: vk::DescriptorSet,
    count: u32,
) {
    let writes: Vec<_> = (0..count)
        .step_by(BINDLESS_DUMMY_CHUNK as usize)
        .map(|first| {
            let len = (count - first).min(BINDLESS_DUMMY_CHUNK) as usize;
            infos.write(0..len, source, set, first)
        })
        .collect();
    // SAFETY: `set` is new and has `count` descriptors; `infos` outlives the call.
    unsafe { device.device().update_descriptor_sets(&writes, &[]) };
}

/// Write `writes`, in ascending order of their elements, to `set`.
fn write_bindless_elements(
    device: &VulkanDevice,
    source: &impl BindlessSource,
    set: vk::DescriptorSet,
    writes: &[(u32, BindlessDescriptor)],
) {
    if writes.is_empty() {
        return;
    }
    let infos = BindlessInfos::new(source, writes.iter().map(|&(_, descriptor)| descriptor));
    let mut start = 0usize;
    let runs: Vec<_> = writes
        .chunk_by(|a, b| a.0 + 1 == b.0)
        .map(|run| {
            let range = start..start + run.len();
            start = range.end;
            infos.write(range, source, set, run[0].0)
        })
        .collect();
    // SAFETY: no submission that is still running uses `set`, the elements are within
    // it, and `infos` outlives the call.
    unsafe { device.device().update_descriptor_sets(&runs, &[]) };
}

/// Ranges of `0..count` that leave out the elements in `skipped`.
fn bindless_copy_ranges(count: u32, skipped: &[u32]) -> Vec<Range<u32>> {
    let mut skipped = skipped.to_vec();
    skipped.sort_unstable();
    skipped.dedup();
    let mut ranges = Vec::new();
    let mut start = 0u32;
    for element in skipped.into_iter().chain(std::iter::once(count)) {
        if element > start {
            ranges.push(start..element);
        }
        start = element + 1;
    }
    ranges
}

/// Ranges that cover just the distinct `elements`.
fn bindless_element_ranges(mut elements: Vec<u32>) -> Vec<Range<u32>> {
    elements.sort_unstable();
    elements
        .chunk_by(|a, b| a + 1 == *b)
        .map(|run| {
            let end = run[run.len() - 1] + 1;
            run[0]..end
        })
        .collect()
}

/// Copy the elements `ranges` of the set `from` to the new set `to`.
fn copy_bindless_set(
    device: &VulkanDevice,
    source: &impl BindlessSource,
    from: vk::DescriptorSet,
    to: vk::DescriptorSet,
    ranges: &[Range<u32>],
) {
    let copies: Vec<_> = ranges
        .iter()
        .map(|range| {
            vk::CopyDescriptorSet::default()
                .src_set(from)
                .src_binding(source.binding())
                .src_array_element(range.start)
                .dst_set(to)
                .dst_binding(source.binding())
                .dst_array_element(range.start)
                .descriptor_count(range.end - range.start)
        })
        .collect();
    // SAFETY: both sets have the same layout and size, `to` is not used yet, and `ranges`
    // leaves out the elements of `from` with destroyed handles.
    unsafe { device.device().update_descriptor_sets(&[], &copies) };
}

/// Strongest texture barrier requested by the guest that has not been recorded
/// yet (see [`CommandRecorder::request_texture_barrier`]).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum PendingTexBarrier {
    #[default]
    None,
    Tiled,
    Full,
}

#[cfg(test)]
thread_local! {
    /// Count of `vkCmdPipelineBarrier` calls recorded by `CommandRecorder` on the
    /// current thread (used by unit tests to verify barrier coalescing).
    static RECORDED_BARRIERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Count of render passes ended on the current thread.
    static ENDED_PASSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Query and end of pass commands recorded on the current thread, in order.
    static RP_COMMANDS: std::cell::RefCell<Vec<RpCommand>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Source and destination stages of the coalesced barriers recorded on the current
    /// thread, in order.
    static POST_BARRIER_STAGES: std::cell::RefCell<
        Vec<(vk::PipelineStageFlags, vk::PipelineStageFlags)>,
    > = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn note_post_barrier_stages(src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags) {
    POST_BARRIER_STAGES.with(|c| c.borrow_mut().push((src, dst)));
}

/// The stages of the coalesced barriers recorded on the current thread since the last call.
#[cfg(test)]
pub(crate) fn take_post_barrier_stages() -> Vec<(vk::PipelineStageFlags, vk::PipelineStageFlags)> {
    POST_BARRIER_STAGES.with(std::cell::RefCell::take)
}

/// Commands that unit tests check the order of.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RpCommand {
    BeginQuery(CounterType),
    EndQuery(CounterType),
    ResetQueries,
    EndPass,
    CopyQueryResults,
    ReduceQueryResults,
}

/// Steps of a submission that unit tests can make fail.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubmitStep {
    RecordPrologue,
    EndCommandBuffer,
    QueueSubmit,
}

#[cfg(test)]
thread_local! {
    /// The step that the next submission of the current thread fails at.
    pub(crate) static SUBMIT_FAILURE: std::cell::Cell<Option<SubmitStep>> =
        const { std::cell::Cell::new(None) };
}

/// Fail if [`SUBMIT_FAILURE`] says so, and reset it.
#[cfg(test)]
fn check_submit_failure(step: SubmitStep) -> Result<(), vk::Result> {
    if SUBMIT_FAILURE.get() != Some(step) {
        return Ok(());
    }
    SUBMIT_FAILURE.set(None);
    Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
}

#[cfg(test)]
pub(crate) fn note_rp_command(command: RpCommand) {
    RP_COMMANDS.with(|c| c.borrow_mut().push(command));
}

/// The commands recorded on the current thread since the last call.
#[cfg(test)]
pub(crate) fn take_rp_commands() -> Vec<RpCommand> {
    RP_COMMANDS.with(std::cell::RefCell::take)
}

#[cfg(test)]
#[inline]
pub(crate) fn note_recorded_barrier() {
    RECORDED_BARRIERS.with(|c| c.set(c.get().wrapping_add(1)));
}

#[cfg(test)]
pub(crate) fn take_recorded_barrier_count() -> u64 {
    RECORDED_BARRIERS.with(|c| c.replace(0))
}

static DESC_DIAG_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DESC_ALLOC_SET0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET1: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET2: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET3: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET4P: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_PERS_NEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_PERS_RECYCLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_PER_CB_MIRROR: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static DESC_PERS_RETIRE_SSBO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_PERS_RETIRE_IMG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_EXTRA_EVICT_HANDLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_EXTRA_POOLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `RYUJINX_DIAG_STATS` asks for descriptor statistics.
#[inline]
fn desc_diag_enabled() -> bool {
    *DESC_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// What the bindless rings did since the last `[diag-desc-ring]` line.
struct BindlessRingStats {
    /// Sets that were used again as they were.
    hits: std::sync::atomic::AtomicU64,
    /// Same, after other images were pinned or unpinned.
    pin_noop: std::sync::atomic::AtomicU64,
    /// Sets that got just what changed.
    delta: std::sync::atomic::AtomicU64,
    /// Sets of which every element was looked at.
    full: std::sync::atomic::AtomicU64,
    /// Those of `full` for which the pin log or the change log was too short.
    pin_full: std::sync::atomic::AtomicU64,
    log_ovf: std::sync::atomic::AtomicU64,
    /// Sets used for the first time.
    new_slots: std::sync::atomic::AtomicU64,
    /// Time spent filling and updating sets.
    update_ns: std::sync::atomic::AtomicU64,
    /// Time spent copying sets.
    copy_ns: std::sync::atomic::AtomicU64,
}

static BINDLESS_RING_STATS: BindlessRingStats = BindlessRingStats {
    hits: std::sync::atomic::AtomicU64::new(0),
    pin_noop: std::sync::atomic::AtomicU64::new(0),
    delta: std::sync::atomic::AtomicU64::new(0),
    full: std::sync::atomic::AtomicU64::new(0),
    pin_full: std::sync::atomic::AtomicU64::new(0),
    log_ovf: std::sync::atomic::AtomicU64::new(0),
    new_slots: std::sync::atomic::AtomicU64::new(0),
    update_ns: std::sync::atomic::AtomicU64::new(0),
    copy_ns: std::sync::atomic::AtomicU64::new(0),
};

impl BindlessRingStats {
    #[inline]
    fn count(counter: &std::sync::atomic::AtomicU64) {
        if desc_diag_enabled() {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Start of a period for [`Self::add_time`], if anyone wants to know.
    #[inline]
    fn start() -> Option<std::time::Instant> {
        desc_diag_enabled().then(std::time::Instant::now)
    }

    fn add_time(counter: &std::sync::atomic::AtomicU64, started: Option<std::time::Instant>) {
        if let Some(started) = started {
            let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            counter.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn count_scan(&self, scan: BindlessScan) {
        let reason = match scan {
            BindlessScan::Changes => {
                Self::count(&self.delta);
                return;
            }
            BindlessScan::New => &self.new_slots,
            BindlessScan::ChangesUnknown => &self.log_ovf,
            BindlessScan::PinsUnknown => &self.pin_full,
        };
        Self::count(&self.full);
        Self::count(reason);
    }

    /// Print and reset the counters.
    fn dump(&self) {
        let take = |counter: &std::sync::atomic::AtomicU64| {
            counter.swap(0, std::sync::atomic::Ordering::Relaxed)
        };
        let take_ms = |counter| std::time::Duration::from_nanos(take(counter)).as_secs_f64() * 1e3;
        let (hits, pin_noop) = (take(&self.hits), take(&self.pin_noop));
        let (delta, full) = (take(&self.delta), take(&self.full));
        let (pin_full, log_ovf) = (take(&self.pin_full), take(&self.log_ovf));
        let new_slots = take(&self.new_slots);
        let (update_ms, copy_ms) = (take_ms(&self.update_ns), take_ms(&self.copy_ns));
        if hits + pin_noop + delta + full > 0 {
            eprintln!(
                "[diag-desc-ring] hits={hits} delta={delta} full={full} pin_noop={pin_noop} pin_full={pin_full} log_ovf={log_ovf} new_slots={new_slots} update_ms={update_ms:.1} copy_ms={copy_ms:.1}"
            );
        }
    }
}

#[inline]
pub(crate) fn record_desc_alloc_set(set_idx: usize) {
    if !desc_diag_enabled() {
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

/// Record a non-persistent per-CB descriptor set allocation (e.g. Set 1/2/3
/// containing a transient staging mirror or non-push Set 0).
#[inline]
pub(crate) fn record_desc_alloc_per_cb_mirror() {
    if desc_diag_enabled() {
        DESC_ALLOC_PER_CB_MIRROR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Count a pool created for [`PersistentExtraSet`]s.
#[inline]
fn note_extra_pool_created() {
    if desc_diag_enabled() {
        DESC_EXTRA_POOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Print per-set descriptor allocation breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_desc_diag_stats() {
    if !desc_diag_enabled() {
        return;
    }
    crate::pipeline::dump_texel_mirror_diag_stats();
    BINDLESS_RING_STATS.dump();
    let s0 = DESC_ALLOC_SET0.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s1 = DESC_ALLOC_SET1.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s2 = DESC_ALLOC_SET2.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s3 = DESC_ALLOC_SET3.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s4 = DESC_ALLOC_SET4P.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pn = DESC_ALLOC_PERS_NEW.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pr = DESC_ALLOC_PERS_RECYCLE.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pcm = DESC_ALLOC_PER_CB_MIRROR.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pr_ssbo = DESC_PERS_RETIRE_SSBO.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pr_img = DESC_PERS_RETIRE_IMG.swap(0, std::sync::atomic::Ordering::Relaxed);
    let ee = DESC_EXTRA_EVICT_HANDLE.swap(0, std::sync::atomic::Ordering::Relaxed);
    let ep = DESC_EXTRA_POOLS.swap(0, std::sync::atomic::Ordering::Relaxed);
    let rb_drop = RB_RING_DROPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
    if s0 + s1 + s2 + s3 + s4 + pn + pr + pcm + pr_ssbo + pr_img + ee + ep + rb_drop > 0 {
        eprintln!(
            "[diag-desc] alloc=[s0={s0} s1={s1} s2={s2} s3={s3} s4+={s4}] bucket=[pers_new={pn} pers_recycle={pr} per_cb_mirror={pcm}] pers_retire=[s1={pr_ssbo} s2/3={pr_img}] extra_evict={ee} extra_pools={ep} rb_ring_dropped={rb_drop}"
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
    active_render_pass: Option<RenderPassTarget>,
    /// Counter queries that are open in `active_render_pass`, by counter.
    active_rp_queries: [Option<ActiveRpQuery>; 3],
    /// The counters that have an open query (`queries::BIT_*`).
    active_rp_query_mask: u8,
    /// `(submission id, target generation, layout generation, command buffer)` of the last
    /// target found to continue `active_render_pass`.
    last_continued_rp: Option<(u64, u64, u64, vk::CommandBuffer)>,
    /// Deferred `LOAD_OP_CLEAR` waiting to fuse with the next `begin_render_pass`
    /// on the same framebuffer (mutually exclusive with `active_render_pass`).
    pending_clear: Option<PendingRenderPassClear>,
    /// Currently bound graphics/compute pipeline inside `active_slot` (reset on flush).
    bound_graphics_pipeline: Option<vk::Pipeline>,
    /// Pipeline layout for currently tracked graphics descriptor sets.
    bound_graphics_layout: vk::PipelineLayout,
    /// Per-set `VkDescriptorSetLayout` handles for `bound_graphics_layout`
    /// (Vulkan §13.2.2 prefix-compatible layout preservation).
    bound_graphics_set_layouts: [vk::DescriptorSetLayout; 8],
    /// Currently bound graphics descriptor sets (sets `0..8`) inside `active_slot`.
    bound_graphics_sets: [vk::DescriptorSet; 8],
    /// Per-set fast-skip stamps `(set_layout, gen_a, gen_b)` for `bound_graphics_sets`.
    bound_graphics_set_stamps: [(vk::DescriptorSetLayout, u64, u64); 8],
    /// Per-pipeline `DirectPushTag` owning `bound_graphics_set_stamps`.
    bound_graphics_set_stamp_tag: u64,
    /// Last `VkDescriptorSet` handle actually passed to `vkCmdBindDescriptorSets`
    /// at each graphics set index inside `active_slot` (NOT cleared on layout change;
    /// cleared only on CB flush).
    last_vk_graphics_sets: [vk::DescriptorSet; 8],
    /// Push descriptors in effect at graphics Set 0.
    bound_graphics_push0: PushedSet0,
    /// Currently active dynamic graphics state inside `active_slot`.
    bound_graphics_dyn: Option<BoundDynamicGraphicsState>,
    /// Per-category fast-skip keys matching `bound_graphics_dyn` so toggling one
    /// state category (e.g. `cull_mode` or `depth_write`) skips rebuilding or
    /// comparing the other categories (notably the 768-byte viewport+scissor arrays).
    bound_vp_sc_key: Option<(u64, u8, vk::Extent2D)>,
    bound_rast_key: Option<(u64, vk::PrimitiveTopology, bool, bool, bool)>,
    bound_ds_key: Option<(u64, bool, bool)>,
    bound_blend_key: Option<(u64, u8, u8, bool)>,
    /// Hash of the most recent `vkCmdSetVertexInputEXT` bindings + attributes
    /// emitted inside `active_slot` (`None` on fresh CB or after helper draws).
    bound_vertex_input_hash: Option<(u64, u64)>,
    /// Last bound vertex buffers `(slot, vk::Buffer, offset)` in `active_slot`.
    bound_vertex_buffers: Vec<(u32, vk::Buffer, u64)>,
    /// Fast-skip stamp `(pipeline_instance_tag, vb_resolved_gen)` for `bound_vertex_buffers`.
    bound_vb_stamp: (u64, u64),
    /// Last bound index buffer `(vk::Buffer, offset, vk::IndexType)` in `active_slot`.
    bound_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// Currently bound compute pipeline inside `active_slot` (reset on flush).
    bound_compute_pipeline: Option<vk::Pipeline>,
    /// Pipeline layout for currently tracked compute descriptor sets.
    bound_compute_layout: vk::PipelineLayout,
    /// Per-set `VkDescriptorSetLayout` handles for `bound_compute_layout`
    /// (Vulkan §13.2.2 prefix-compatible layout preservation).
    bound_compute_set_layouts: [vk::DescriptorSetLayout; 8],
    /// Currently bound compute descriptor sets (sets `0..8`) inside `active_slot`.
    bound_compute_sets: [vk::DescriptorSet; 8],
    /// Per-set fast-skip stamps `(set_layout, gen_a, gen_b)` for `bound_compute_sets`.
    bound_compute_set_stamps: [(vk::DescriptorSetLayout, u64, u64); 8],
    /// Per-pipeline `DirectPushTag` owning `bound_compute_set_stamps`.
    bound_compute_set_stamp_tag: u64,
    /// Last `VkDescriptorSet` handle actually passed to `vkCmdBindDescriptorSets`
    /// at each compute set index inside `active_slot` (NOT cleared on layout change;
    /// cleared only on CB flush).
    last_vk_compute_sets: [vk::DescriptorSet; 8],
    /// Push descriptors in effect at compute Set 0.
    bound_compute_push0: PushedSet0,
    /// Monotonic counter assigned to each command buffer submission (starts at 1).
    current_submission_id: u64,
    /// Mirror of `VulkanDevice::frame_number()` synced on present / allocation
    /// for frame-aged persistent descriptor cold sweeps.
    current_frame: u32,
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
    /// `retired_submission_id` at the last [`Self::prune_retired_syncs`] sweep.
    last_pruned_sync_sub: u64,
    /// Whether `destroy` has already run.
    destroyed: bool,
    /// Currently active bump-allocated staging chunk for texture/buffer uploads.
    active_staging: Option<StagingChunk>,
    /// Full staging chunks waiting for their referencing submission to retire.
    in_flight_staging: VecDeque<StagingChunk>,
    /// Retired staging chunks ready for immediate zero-cost reuse.
    free_staging: Vec<StagingChunk>,
    /// How many chunks `free_staging` may have, once the device has been looked at.
    staging_retention: Option<StagingRetention>,
    /// Uploads into buffer ranges nothing unretired references, executed ahead of
    /// the active command buffer (see [`Self::queue_prologue_upload`]).
    prologue_uploads: Vec<PrologueCopy>,
    /// Disjoint queued uploads keyed per destination buffer as a sorted flat
    /// `Vec<(dst_offset, upload_idx)>`.
    prologue_dsts: HashMap<vk::Buffer, Vec<(u64, usize)>, BuildHasherDefault<FastDescKeyHasher>>,
    /// O(1) tail cursor `(dst, end_offset, upload_idx)` when no entry in
    /// `prologue_dsts` targets `dst` at or past `end_offset`, enabling fast
    /// overlap bypass and adjacent sequential copy coalescing.
    prologue_tail: Option<(vk::Buffer, u64, usize)>,
    /// Staging bytes held by `prologue_uploads` and `prologue_images`.
    prologue_bytes: usize,
    /// Copies into staging composites that run after `prologue_uploads`, see
    /// [`Self::queue_prologue_copy`].
    prologue_copies: Vec<PrologueCopy>,
    /// Whether the prologue touches memory that earlier submissions may still use.
    prologue_follows_use: bool,
    /// Uploads to images that the active command buffer does not use yet, see
    /// [`Self::try_hoist_image_upload`].
    prologue_images: PrologueImages,
    /// Accesses of the compute dispatches recorded since the last barrier that
    /// orders compute work.
    compute_accesses: ComputeAccesses,
    /// Whether the caller vouches that the dispatches it is recording do not depend on
    /// each other, see [`Self::set_independent_compute_batch`].
    independent_compute_batch: bool,
    /// Whether a dispatch of the independent batch already waited for everything
    /// recorded before the batch.
    independent_batch_synced: bool,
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
    /// Source `(buffer, start, end)` ranges read by GPU `vkCmdCopyBuffer`
    /// commands during the active upload batch (detects WAR hazards within
    /// the batch).
    pending_copy_src_ranges: Vec<(vk::Buffer, u64, u64)>,
    /// Active hardware conditional rendering predicate `(buffer, byte_offset, inverted)`
    /// applied to subsequent draws/clears until `end_host_conditional_rendering`.
    pending_conditional_render: Option<(vk::Buffer, u64, bool)>,
    /// The frame that last armed a hardware conditional rendering predicate.
    conditional_render_frame: Option<u32>,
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
    /// `QUERY_POOL_SLOTS`-bit bitset (`QUERY_POOL_SLOTS / 64` words) marking
    /// occlusion query slots whose result has already been copied into
    /// `occ_shadow_buf` with barrier.
    occ_slot_copied: Box<[u64]>,
    /// Optional compute reducer `(pipeline, pipeline_layout, desc_set)` bound to
    /// `occ_shadow_buf` for batch-reducing multi-draw occlusion spans at render-pass end.
    occ_reducer: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    /// Pending multi-draw occlusion spans queued inside the active prepass to be
    /// OR-reduced in one batch during [`Self::flush_pending_occ_copies`].
    occ_pending_reductions: Vec<PendingOccReduction>,
    /// Deferred staging-to-canonical copies `(dst_buf, slice)` in write order,
    /// accumulated by buffer mirroring and drained in one batch by
    /// [`Self::end_render_pass_reason`] before anything reads the canonical buffer.
    deferred_mirror_copies: Vec<(vk::Buffer, MirrorSlice)>,
    /// Whether mirrors may outlive the render pass they were recorded in (and be
    /// recorded with no pass open), so UBO/VB/IB updates between passes need no
    /// copy or barrier. Cleared for the rest of the command buffer as soon as a
    /// canonical-buffer consumer forces an early drain.
    mirror_carry: bool,
    /// Whether `deferred_mirror_copies` holds entries kept past a render pass.
    mirrors_carried: bool,
    /// Whether `deferred_mirror_copies` currently holds any BDA-exposed (`Raw` or
    /// `RawAfterInvalidate`) mirror, so BDA reason-5 drains do not disable
    /// `mirror_carry` for non-BDA `Bindings` uploads.
    raw_mirrors_queued: bool,
    /// Whether `deferred_mirror_copies` holds any entry targeting a texel buffer
    /// or read-only `SSBO` that must drain at the next render-pass boundary
    /// instead of being carried into subsequent passes.
    non_carry_mirrors_queued: bool,
    /// Recent early-drain count driving the capped back-off for non-BDA conflicts.
    mirror_conflicts: u32,
    /// Command buffers left before `mirror_carry` is tried again.
    mirror_carry_backoff: u32,
    /// Cross-frame persistent Set 1 (SSBO) descriptor sets.
    persistent_ssbo_sets: PersistentSetCache,
    /// Cross-frame persistent Set 2/3 (image / sampler / texel buffer) descriptor sets.
    persistent_img_sets: PersistentSetCache,
    /// `VulkanDevice::buf_delete_gen_fast()` matching the buffers that the persistent
    /// sets reference (catches whole-registry `BufferRegistry::clear` in tests/teardown).
    persistent_buf_delete_gen: u64,
    /// Cross-CB / cross-frame persistent bindless descriptor sets keyed by
    /// `(set_layout, content_hash_lo, content_hash_hi)`, so an array that flips
    /// between a few contents reuses each set instead of reallocating.
    persistent_extra_sets: ExtraSetMap,
    /// Pools of the `persistent_extra_sets` that have none of their own.
    shared_extra_pools: SharedExtraPools,
    /// Reverse index: raw `VkImageView` -> persistent bindless set keys referencing it.
    persistent_extra_ref_img_views: ExtraRefMap,
    /// Reverse index: raw `VkBufferView` -> persistent bindless set keys referencing it.
    persistent_extra_ref_buf_views: ExtraRefMap,
    /// Reverse index: raw `VkSampler` -> persistent bindless set keys referencing it.
    persistent_extra_ref_samplers: ExtraRefMap,
    /// Keys pushed into the three `persistent_extra_ref_*` maps since the last
    /// compaction, and the count that triggers the next one.
    persistent_extra_ref_count: usize,
    persistent_extra_ref_limit: usize,
    /// Total `UPDATE_AFTER_BIND` descriptors currently reserved inside live
    /// `persistent_extra_sets` pools.
    persistent_extra_uab_reserved: u64,
    /// Retired persistent pools `(retire_after_sub_id, pool, uab_reserved, recycle_info)`
    /// reset for reuse (when `recycle_info` is `Some((kind, weight_class))` and under cap)
    /// or destroyed once their last referencing submission retires on GPU.
    persistent_retired_pools: Vec<RetiredPersistentPool>,
    /// Total `UPDATE_AFTER_BIND` descriptors held by pools awaiting retirement in
    /// `persistent_retired_pools`.
    persistent_retired_uab_reserved: u64,
    /// Set 4+ descriptor sets that follow the changes of large bindless arrays.
    bindless: BindlessRings,
    /// Optional timestamp query pool (`2 * MAX_COMMAND_BUFFERS` queries) created
    /// only when `RYUJINX_PERF_PROFILE=1` is active for zero-stall GPU timing.
    ts_query_pool: vk::QueryPool,
    /// Tracks whether GPU work has been recorded in the active command buffer
    /// since the last full barrier, full texture barrier, or tiled texture barrier.
    barrier_dirty: BarrierDirtyFlags,
    /// Texture barrier requested inside the open render pass, recorded only if
    /// another draw follows in the same pass.
    pending_tex_barrier: PendingTexBarrier,
    /// Full graphics barrier requested inside an open dynamic-rendering pass,
    /// split and emitted only if another draw continues this same pass (folded
    /// into `defer_full_gfx_barrier()` if the pass ends first).
    pending_full_barrier_in_pass: bool,
    /// Whether a graphics shader in the open render pass may have written a
    /// storage buffer or image.
    rp_shader_writes: bool,
    /// Whether transform feedback wrote buffers in the open render pass.
    rp_transform_feedback: bool,
    /// Whether any graphics shader storage write or transform-feedback write
    /// has been recorded into the active command buffer since the last flush.
    cb_gfx_buffer_writes: bool,
    /// Whether graphics shader writes were recorded since the last full barrier
    /// outside a render pass (subpass dependencies do not cover vertex fetch,
    /// index, indirect, or uniform reads of those writes).
    gfx_shader_writes_unsynced: bool,
    /// Whether the guest asked for a full barrier while a render pass was open and
    /// `gfx_shader_writes_unsynced` was set. A subpass self-dependency cannot
    /// reach later passes, so the barrier is completed when the pass ends.
    full_barrier_after_pass: bool,
    /// Deferred outside-render-pass full graphics/compute/transfer memory barrier
    /// coalesced into the next image transition, compute, upload, inter-pass, or
    /// submit barrier so consecutive `WaitForIdle` calls never emit duplicates.
    pending_full_gfx_barrier: bool,
    /// Set while a strict guest sync or an early kick is waiting for the open
    /// render pass to end before the command buffer is submitted.
    strict_flush_pending: Option<StrictDeferral>,
    /// When the last command buffer was submitted.
    last_flush_instant: std::time::Instant,
    /// Cached answer of [`Self::early_kick_enabled`].
    early_kick_enabled: Option<bool>,
    /// Whether early kicks are paced for an integrated GPU, found out together with
    /// `early_kick_enabled`.
    early_kick_integrated: bool,
    /// Whether the last thing recorded was a readback snapshot copy, so the next
    /// one is already covered by the same pre-barrier.
    last_cmd_was_readback_copy: bool,
    /// Snapshots taken inside the open render pass, which nothing in it writes the
    /// source of. Recorded in one go once the pass ends.
    pending_readback_copies: Vec<ReadbackCopy>,
    /// Whether the guest waits for something in the open command buffer that it is
    /// going to read without a snapshot, see [`Self::note_direct_readback`].
    direct_readback_pending: bool,
    /// `(cmd_count, instant)` when the active slot first recorded a readback
    /// snapshot or direct readback, used to decouple readbacks from trailing draws.
    readback_recorded_at: Option<(u32, std::time::Instant)>,
    /// Render targets currently residing in persistent optimal attachment layouts
    /// (or non-pinned `GENERAL`), checked in `O(|dirty_optimal_rts|)` before
    /// bindless texture array sampling.
    dirty_optimal_rts: Vec<TrackedRtImage>,
    /// Monotonic counter bumped whenever any image layout transition barrier is
    /// recorded, invalidating cached inline Set 2/3 descriptor keys when an image
    /// switches between `GENERAL` and `SHADER_READ_ONLY_OPTIMAL`.
    layout_transition_gen: u64,
    /// Set when a dynamic rendering pass (`vkCmdEndRendering`) closes so the next
    /// dynamic rendering pass emits one coalesced inter-pass `vk::MemoryBarrier`
    /// (replacing legacy `VkRenderPass` `dep_in` / `dep_out` subpass dependencies).
    /// Stays set if that pass turns out not to need all of it, see [`Self::inter_pass`].
    pending_dr_post_barrier: bool,
    /// What `pending_dr_post_barrier` has to order.
    inter_pass: InterPassState,
    /// Lazily allocated 16 MiB persistently-mapped host-cached ring buffer for
    /// immutable GPU buffer readback snapshots (`snapshot_buffer_for_readback`), shared
    /// with the device so that they retire without locking the recorder.
    readback_ring: std::sync::Arc<parking_lot::Mutex<ReadbackRing>>,
    /// Tells the `vk-readback-watch` thread which submissions carry snapshots.
    readback_watch: std::sync::Arc<ReadbackWatchSignal>,
    /// Optional diagnostic cause tag for the next `end_render_pass_reason(9)` (`fls`).
    pending_fls_cause: Option<FlushRpCause>,
    /// Timeline semaphores, values and stages the next submission also waits for.
    #[cfg(test)]
    test_waits: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
}

/// Dirty-tracking state machine for coalescing redundant GPU barriers within an
/// open command buffer without ever dropping a wider barrier after a narrower one.
#[derive(Default)]
struct BarrierDirtyFlags {
    full: bool,
    tex: bool,
    tiled: bool,
}

impl BarrierDirtyFlags {
    #[inline]
    const fn new() -> Self {
        Self {
            full: false,
            tex: false,
            tiled: false,
        }
    }

    #[inline]
    const fn mark_dirty(&mut self) {
        self.full = true;
        self.tex = true;
        self.tiled = true;
    }

    #[inline]
    const fn clear_all(&mut self) {
        self.full = false;
        self.tex = false;
        self.tiled = false;
    }

    #[inline]
    const fn consume_full(&mut self, forced: bool) -> bool {
        let needed = forced || self.full;
        self.clear_all();
        needed
    }

    #[inline]
    const fn consume_tex(&mut self, tiled: bool, forced: bool) -> bool {
        let needed = if tiled {
            forced || self.tiled
        } else {
            forced || self.tex
        };
        self.tiled = false;
        if !tiled {
            self.tex = false;
        }
        needed
    }
}

impl CommandRecorder {
    /// Allocate the command pool, [`MAX_COMMAND_BUFFERS`] primary command
    /// buffers, and their signaling fences.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool, buffer, or fence creation fails.
    #[allow(clippy::too_many_lines)]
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
            .command_buffer_count(u32::try_from(MAX_COMMAND_BUFFERS * 2).unwrap_or(128));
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
        for pair in cmds.chunks_exact(2) {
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
                cmd: pair[0],
                prologue: pair[1],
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
                retire_readbacks: Vec::new(),
                has_timestamp: false,
            });
        }

        let ts_query_pool = if ryujinx_common::performance_counter::perf_prof::enabled() {
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(u32::try_from(MAX_COMMAND_BUFFERS * 2).unwrap_or(128));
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
            active_rp_queries: [None; 3],
            active_rp_query_mask: 0,
            last_continued_rp: None,
            pending_clear: None,
            bound_graphics_pipeline: None,
            bound_graphics_layout: vk::PipelineLayout::null(),
            bound_graphics_set_layouts: [vk::DescriptorSetLayout::null(); 8],
            bound_graphics_sets: [vk::DescriptorSet::null(); 8],
            bound_graphics_set_stamps: [EMPTY_BOUND_SET_STAMP; 8],
            bound_graphics_set_stamp_tag: 0,
            last_vk_graphics_sets: [vk::DescriptorSet::null(); 8],
            bound_graphics_push0: PushedSet0::new(),
            bound_graphics_dyn: None,
            bound_vp_sc_key: None,
            bound_rast_key: None,
            bound_ds_key: None,
            bound_blend_key: None,
            bound_vertex_input_hash: None,
            bound_vertex_buffers: Vec::with_capacity(16),
            bound_vb_stamp: (0, 0),
            bound_index_buffer: None,
            bound_compute_pipeline: None,
            bound_compute_layout: vk::PipelineLayout::null(),
            bound_compute_set_layouts: [vk::DescriptorSetLayout::null(); 8],
            bound_compute_sets: [vk::DescriptorSet::null(); 8],
            bound_compute_set_stamps: [EMPTY_BOUND_SET_STAMP; 8],
            bound_compute_set_stamp_tag: 0,
            last_vk_compute_sets: [vk::DescriptorSet::null(); 8],
            bound_compute_push0: PushedSet0::new(),
            current_submission_id: 1,
            current_frame: 0,
            retired_submission_id: 0,
            cb_generation: 1,
            syncs: HashMap::new(),
            highest_retired_sync: 0,
            last_pruned_sync_sub: 0,
            destroyed: false,
            active_staging: None,
            in_flight_staging: VecDeque::new(),
            free_staging: Vec::new(),
            staging_retention: None,
            prologue_uploads: Vec::new(),
            prologue_dsts: HashMap::default(),
            prologue_tail: None,
            prologue_bytes: 0,
            prologue_copies: Vec::new(),
            prologue_follows_use: false,
            prologue_images: PrologueImages::default(),
            compute_accesses: ComputeAccesses::default(),
            independent_compute_batch: false,
            independent_batch_synced: false,
            pending_compute_post_barrier: false,
            in_buffer_upload_batch: false,
            buffer_upload_stages: vk::PipelineStageFlags::empty(),
            pending_upload_ranges: Vec::new(),
            pending_copy_src_ranges: Vec::new(),
            pending_conditional_render: None,
            conditional_render_frame: None,
            occ_pool: vk::QueryPool::null(),
            occ_shadow_buf: vk::Buffer::null(),
            occ_shadow_const_zero_init: false,
            occ_pending_ranges: Vec::new(),
            occ_slot_copied: vec![0u64; (crate::queries::QUERY_POOL_SLOTS as usize).div_ceil(64)]
                .into_boxed_slice(),
            occ_reducer: None,
            occ_pending_reductions: Vec::new(),
            deferred_mirror_copies: Vec::new(),
            mirror_carry: true,
            mirrors_carried: false,
            raw_mirrors_queued: false,
            non_carry_mirrors_queued: false,
            mirror_conflicts: 0,
            mirror_carry_backoff: 0,
            persistent_ssbo_sets: PersistentSetCache::new(PersistentSetKind::Ssbos),
            persistent_img_sets: PersistentSetCache::new(PersistentSetKind::Images),
            persistent_buf_delete_gen: 0,
            persistent_extra_sets: ExtraSetMap::default(),
            shared_extra_pools: SharedExtraPools::default(),
            persistent_extra_ref_img_views: ExtraRefMap::default(),
            persistent_extra_ref_buf_views: ExtraRefMap::default(),
            persistent_extra_ref_samplers: ExtraRefMap::default(),
            persistent_extra_ref_count: 0,
            persistent_extra_ref_limit: DESC_REF_COMPACT_MIN,
            persistent_extra_uab_reserved: 0,
            persistent_retired_pools: Vec::new(),
            persistent_retired_uab_reserved: 0,
            bindless: BindlessRings::default(),
            ts_query_pool,
            barrier_dirty: BarrierDirtyFlags::new(),
            pending_tex_barrier: PendingTexBarrier::None,
            pending_full_barrier_in_pass: false,
            rp_shader_writes: false,
            rp_transform_feedback: false,
            cb_gfx_buffer_writes: false,
            gfx_shader_writes_unsynced: false,
            full_barrier_after_pass: false,
            pending_full_gfx_barrier: false,
            strict_flush_pending: None,
            last_flush_instant: std::time::Instant::now(),
            early_kick_enabled: None,
            early_kick_integrated: false,
            last_cmd_was_readback_copy: false,
            pending_readback_copies: Vec::new(),
            direct_readback_pending: false,
            readback_recorded_at: None,
            dirty_optimal_rts: Vec::with_capacity(16),
            layout_transition_gen: 1,
            pending_dr_post_barrier: false,
            inter_pass: InterPassState::new(),
            readback_ring: std::sync::Arc::default(),
            readback_watch: std::sync::Arc::new(ReadbackWatchSignal::new()),
            pending_fls_cause: None,
            #[cfg(test)]
            test_waits: Vec::new(),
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

    /// Number of submissions that the GPU may not have finished yet.
    #[must_use]
    pub(crate) fn queued_len(&self) -> usize {
        self.queued.len()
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
        match self.active_render_pass {
            Some(target) => Some(target.base),
            None => None,
        }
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
        if predicate.is_some() {
            self.conditional_render_frame = Some(self.current_frame);
        }
    }

    /// Whether the game predicates draws on the GPU, now or in recent frames. If so,
    /// occlusion results are copied and reduced as soon as the render pass that counts
    /// them ends, which saves the later predicate from interrupting another one. All
    /// other games are spared that work; their first predicate does it on demand.
    #[must_use]
    pub(crate) const fn conditional_render_in_use(&self) -> bool {
        match self.conditional_render_frame {
            Some(frame) => {
                self.pending_conditional_render.is_some()
                    || self.current_frame.saturating_sub(frame) <= CONDITIONAL_RENDER_RECENT_FRAMES
            }
            None => false,
        }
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

    /// Queue a multi-slot occlusion span, whose queries have been copied or are about to
    /// be (see [`Self::conditional_render_in_use`]), for batched GPU OR-reduction into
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
        let max_slots = crate::queries::QUERY_POOL_SLOTS;
        if first >= max_slots || count == 0 {
            return;
        }
        let end = first.saturating_add(count).min(max_slots);
        let first_word = (first as usize) / 64;
        let end_word = (end as usize).div_ceil(64).min(self.occ_slot_copied.len());
        if first_word < end_word {
            if first % 64 == 0 && end % 64 == 0 {
                self.occ_slot_copied[first_word..end_word].fill(0);
            } else {
                for s in first..end {
                    self.occ_slot_copied[(s as usize) >> 6] &= !(1u64 << (s & 63));
                }
            }
        }
        self.occ_pending_ranges
            .retain(|&(r_first, r_cnt)| r_first.saturating_add(r_cnt) <= first || r_first >= end);
    }

    /// Record that occlusion query `slot` was ended inside the active render pass
    /// so it will be batch-copied to `occ_shadow_buf` at render-pass end, if
    /// conditional rendering is in use.
    #[inline]
    pub fn note_occ_query_ended(&mut self, pool: vk::QueryPool, slot: u32) {
        if pool != self.occ_pool
            || pool == vk::QueryPool::null()
            || self.occ_shadow_buf == vk::Buffer::null()
            || slot >= crate::queries::QUERY_POOL_SLOTS
        {
            return;
        }
        self.occ_slot_copied[(slot as usize) >> 6] &= !(1u64 << (slot & 63));
        if !self.conditional_render_in_use() {
            return;
        }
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
            && slot < crate::queries::QUERY_POOL_SLOTS
            && (self.occ_slot_copied[(slot as usize) >> 6] & (1u64 << (slot & 63))) != 0
    }

    /// Mark `(pool, slot)` as copied into `occ_shadow_buf`.
    #[inline]
    pub fn mark_occ_slot_copied(&mut self, pool: vk::QueryPool, slot: u32) {
        if pool == self.occ_pool
            && pool != vk::QueryPool::null()
            && slot < crate::queries::QUERY_POOL_SLOTS
        {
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
            device.checkpoint(cmd, CheckpointKind::Copy, 0);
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
        self.last_cmd_was_readback_copy = false;
        self.inter_pass.needs_full = true;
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
                    device.checkpoint(cmd, CheckpointKind::QueryCopy, 0);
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
                #[cfg(test)]
                note_rp_command(RpCommand::CopyQueryResults);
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
                        device.checkpoint(cmd, CheckpointKind::Dispatch, 0);
                        dev.cmd_dispatch(cmd, 1, 1, 1);
                    }
                    #[cfg(test)]
                    note_rp_command(RpCommand::ReduceQueryResults);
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
        self.bound_graphics_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_graphics_set_stamp_tag = 0;
        self.bound_graphics_push0.forget();
        self.bound_graphics_dyn = None;
        self.bound_vp_sc_key = None;
        self.bound_rast_key = None;
        self.bound_ds_key = None;
        self.bound_blend_key = None;
        self.bound_vertex_input_hash = None;
    }

    /// Clear tracked graphics descriptor sets and dynamic state while retaining
    /// the currently bound pipeline handle (used after masked-clear helper draws).
    pub fn clear_bound_graphics_state(&mut self) {
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_graphics_set_stamp_tag = 0;
        self.bound_graphics_push0.forget();
        self.bound_graphics_dyn = None;
        self.bound_vp_sc_key = None;
        self.bound_rast_key = None;
        self.bound_ds_key = None;
        self.bound_blend_key = None;
        self.bound_vertex_input_hash = None;
        self.bound_vertex_buffers.clear();
        self.bound_vb_stamp = (0, 0);
        self.bound_index_buffer = None;
    }

    /// Currently active dynamic graphics state snapshot in the active command buffer.
    #[must_use]
    pub const fn bound_graphics_dyn(&self) -> Option<&BoundDynamicGraphicsState> {
        self.bound_graphics_dyn.as_ref()
    }

    /// Mutable access to the currently active dynamic graphics state snapshot
    /// for in-place granular updates without copying the full struct on the stack.
    pub const fn bound_graphics_dyn_mut(&mut self) -> Option<&mut BoundDynamicGraphicsState> {
        self.bound_graphics_dyn.as_mut()
    }

    /// Initialize the active dynamic graphics state snapshot in-place and return
    /// a mutable reference to it (used on the first draw of a fresh command buffer).
    pub fn init_bound_graphics_dyn(&mut self) -> &mut BoundDynamicGraphicsState {
        self.bound_graphics_dyn
            .insert(BoundDynamicGraphicsState::default())
    }

    /// Mutable access to the active dynamic graphics state snapshot, initializing
    /// it in-place if absent. Returns `(state, was_uninitialized)`.
    pub fn bound_graphics_dyn_or_init(&mut self) -> (&mut BoundDynamicGraphicsState, bool) {
        let was_none = self.bound_graphics_dyn.is_none();
        let state = self
            .bound_graphics_dyn
            .get_or_insert_with(BoundDynamicGraphicsState::default);
        (state, was_none)
    }

    /// Fast-skip key for the viewport + scissor dynamic state category.
    #[must_use]
    pub const fn bound_vp_sc_key(&self) -> Option<(u64, u8, vk::Extent2D)> {
        self.bound_vp_sc_key
    }

    /// Update the viewport + scissor fast-skip key.
    pub const fn set_bound_vp_sc_key(&mut self, key: (u64, u8, vk::Extent2D)) {
        self.bound_vp_sc_key = Some(key);
    }

    /// Fast-skip key for the rasterizer + topology + line-width + patch-control-points category.
    #[must_use]
    pub const fn bound_rast_key(&self) -> Option<(u64, vk::PrimitiveTopology, bool, bool, bool)> {
        self.bound_rast_key
    }

    /// Update the rasterizer dynamic state fast-skip key.
    pub const fn set_bound_rast_key(
        &mut self,
        key: (u64, vk::PrimitiveTopology, bool, bool, bool),
    ) {
        self.bound_rast_key = Some(key);
    }

    /// Fast-skip key for the depth + stencil dynamic state category.
    #[must_use]
    pub const fn bound_ds_key(&self) -> Option<(u64, bool, bool)> {
        self.bound_ds_key
    }

    /// Update the depth + stencil dynamic state fast-skip key.
    pub const fn set_bound_ds_key(&mut self, key: (u64, bool, bool)) {
        self.bound_ds_key = Some(key);
    }

    /// Fast-skip key for the blend + logic-op + alpha-to-coverage/one dynamic state category.
    #[must_use]
    pub const fn bound_blend_key(&self) -> Option<(u64, u8, u8, bool)> {
        self.bound_blend_key
    }

    /// Update the blend + logic-op + multisample dynamic state fast-skip key.
    pub const fn set_bound_blend_key(&mut self, key: (u64, u8, u8, bool)) {
        self.bound_blend_key = Some(key);
    }

    /// Hash of the most recent `vkCmdSetVertexInputEXT` emitted in `active_slot`.
    #[must_use]
    pub const fn bound_vertex_input_hash(&self) -> Option<(u64, u64)> {
        self.bound_vertex_input_hash
    }

    /// Record the hash of the `vkCmdSetVertexInputEXT` state just emitted.
    pub const fn set_bound_vertex_input_hash(&mut self, hash: (u64, u64)) {
        self.bound_vertex_input_hash = Some(hash);
    }

    /// Monotonic counter bumped whenever any image layout transition barrier runs.
    #[must_use]
    pub const fn layout_transition_gen(&self) -> u64 {
        self.layout_transition_gen
    }

    /// Bump the image layout transition generation after recording layout barriers.
    pub const fn bump_layout_transition_gen(&mut self) {
        self.layout_transition_gen = self.layout_transition_gen.wrapping_add(1);
    }

    /// Consume the pending dynamic-rendering inter-pass post-barrier flag.
    pub const fn take_pending_dr_post_barrier(&mut self) -> bool {
        let was = self.pending_dr_post_barrier;
        self.settle_inter_pass();
        was
    }

    /// Note a barrier that orders everything recorded so far.
    const fn settle_inter_pass(&mut self) {
        if self.pending_dr_post_barrier {
            self.inter_pass.emitted = InterPassEmitted::Full;
        }
        self.pending_dr_post_barrier = false;
        self.inter_pass.settle();
    }

    /// How dynamic-rendering passes were ordered against earlier ones so far.
    #[must_use]
    pub const fn inter_pass_barrier_stats(&self) -> InterPassBarrierStats {
        self.inter_pass.stats
    }

    /// What a dynamic-rendering pass that accesses the attachments `slots` of `target` has
    /// to wait for.
    ///
    /// Earlier passes wrote nothing but attachments unless that is noted in some way, and
    /// whatever is sampled from those through an inline binding goes through a layout
    /// transition. Draws that read in other ways call [`Self::sync_pass_before_untracked_reads`].
    fn inter_pass_barrier(&self, target: &RenderPassTarget, slots: u16) -> InterPassBarrier {
        let state = &self.inter_pass;
        if state.needs_full
            || state.next_pass_untracked
            || state.full_hold_off > 0
            || self.gfx_shader_writes_unsynced
        {
            return InterPassBarrier::Full;
        }
        let mut stages = vk::PipelineStageFlags::empty();
        for (image, layout, is_ds) in target.attachments(slots) {
            if image == vk::Image::null() || layout != InterPassState::attachment_layout(is_ds) {
                return InterPassBarrier::Full;
            }
            if let Some(i) = state.find(image) {
                stages |= InterPassState::attachment_stages(is_ds)
                    | InterPassState::attachment_stages(state.written[i].1);
            }
        }
        InterPassBarrier::Attachments(stages)
    }

    /// Whether the open dynamic-rendering pass may overlap with earlier ones.
    #[must_use]
    pub(crate) fn open_pass_overlaps_earlier(&self) -> bool {
        self.pending_dr_post_barrier
            && self
                .active_render_pass
                .is_some_and(|rp| rp.base.render_pass == vk::RenderPass::null())
    }

    /// Prepare for a draw to `target` that may write memory other than its attachments,
    /// which passes that the open one overlaps with may still be reading.
    pub(crate) fn sync_pass_before_writes(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
    ) {
        self.inter_pass.next_pass_untracked = true;
        if self.open_pass_overlaps_earlier() && self.can_continue_active_render_pass(target) {
            self.inter_pass.full_hold_off = FULL_BARRIER_HOLD_OFF_PASSES;
            self.end_render_pass_keep_mirrors(device, 0);
        }
    }

    /// Prepare for a draw to `target` that reads through descriptor arrays or buffer device
    /// addresses. Which of the earlier writes it depends on is unknown, so its pass must
    /// not overlap with any earlier one.
    ///
    /// Passes to come most likely have such draws too, and wait up front for a while.
    pub(crate) fn sync_pass_before_untracked_reads(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
    ) {
        self.sync_pass_before_writes(device, target);
        self.inter_pass.full_hold_off = FULL_BARRIER_HOLD_OFF_PASSES;
    }

    /// Act as if no draw of the last passes called [`Self::sync_pass_before_untracked_reads`].
    #[cfg(test)]
    pub(crate) const fn forget_untracked_reads(&mut self) {
        self.inter_pass.full_hold_off = 0;
    }

    /// Whether some render target cannot be sampled before rasterization yet.
    #[inline]
    #[must_use]
    pub(crate) const fn has_fragment_only_targets(&self) -> bool {
        self.inter_pass.fragment_only
    }

    /// Whether render targets about to be sampled only need to be visible to fragment and
    /// compute shaders, unless [`Self::sync_pre_raster_sampling`] is called.
    #[inline]
    #[must_use]
    pub(crate) const fn samples_targets_in_fragment_only(&self) -> bool {
        self.inter_pass.pre_raster_hold_off == 0
    }

    /// Prepare for a draw that samples images before rasterization.
    pub(crate) fn sync_pre_raster_sampling(&mut self, device: &VulkanDevice) {
        self.inter_pass.pre_raster_hold_off = PRE_RASTER_HOLD_OFF_PASSES;
        if self.inter_pass.fragment_only {
            if self.active_render_pass.is_some() {
                self.end_render_pass_keep_mirrors(device, 0);
            }
            self.pending_dr_post_barrier = true;
            self.inter_pass.needs_full = true;
        }
    }

    /// Note the end of a dynamic-rendering pass that accessed the attachments `slots` of
    /// `target`, and possibly wrote other memory.
    fn note_dr_pass_ended(&mut self, target: &RenderPassTarget, slots: u16, wrote_memory: bool) {
        self.pending_dr_post_barrier = true;
        self.inter_pass.needs_full |= wrote_memory;
        for (image, layout, is_ds) in target.attachments(slots) {
            self.inter_pass.add(image, layout, is_ds);
        }
    }

    /// Note that a dynamic-rendering pass is about to begin, with all barriers it needs
    /// recorded.
    const fn note_dr_pass_begun(&mut self) {
        let state = &mut self.inter_pass;
        state.full_hold_off = state.full_hold_off.saturating_sub(1);
        state.pre_raster_hold_off = state.pre_raster_hold_off.saturating_sub(1);
        match std::mem::replace(&mut state.emitted, InterPassEmitted::Nothing) {
            InterPassEmitted::Full => state.stats.full += 1,
            InterPassEmitted::Narrowed => state.stats.narrowed += 1,
            InterPassEmitted::Nothing if self.pending_dr_post_barrier => state.stats.omitted += 1,
            InterPassEmitted::Nothing => {}
        }
    }

    /// Whether a dynamic-rendering inter-pass post-barrier is already pending.
    #[inline]
    #[must_use]
    pub const fn has_pending_dr_post_barrier(&self) -> bool {
        self.pending_dr_post_barrier
    }

    /// Record an image currently in an optimal attachment layout (or non-pinned
    /// `GENERAL`) for `O(|dirty_optimal_rts|)` bindless transition checks.
    ///
    /// Borrows `layout` so already-tracked entries never clone/drop an `Arc`.
    pub(crate) fn track_optimal_rt(
        &mut self,
        image: vk::Image,
        layout: &ImageUseCell,
        aspect: vk::ImageAspectFlags,
    ) {
        if image == vk::Image::null() {
            return;
        }
        if let Some(existing) = self.dirty_optimal_rts.iter_mut().find(|r| r.image == image) {
            if !existing.layout.is_same(layout) {
                existing.layout = layout.clone();
            }
            existing.aspect = aspect;
            return;
        }
        self.dirty_optimal_rts.push(TrackedRtImage {
            image,
            layout: layout.clone(),
            aspect,
        });
    }

    /// Stop tracking `image` in `dirty_optimal_rts` (once transitioned to
    /// `SHADER_READ_ONLY_OPTIMAL` or destroyed).
    pub(crate) fn untrack_optimal_rt(&mut self, image: vk::Image) {
        if image != vk::Image::null() && !self.dirty_optimal_rts.is_empty() {
            self.dirty_optimal_rts.retain(|r| r.image != image);
        }
    }

    /// Look up the tracked aspect mask for `image`, if currently tracked.
    #[must_use]
    pub(crate) fn find_tracked_rt_aspect(&self, image: vk::Image) -> Option<vk::ImageAspectFlags> {
        self.dirty_optimal_rts
            .iter()
            .find(|r| r.image == image)
            .map(|r| r.aspect)
    }

    /// Prune entries already in `SHADER_READ_ONLY_OPTIMAL` and inspect remaining
    /// dirty optimal render targets.
    pub(crate) fn prune_and_get_dirty_optimal_rts(&mut self) -> &[TrackedRtImage] {
        if !self.dirty_optimal_rts.is_empty() {
            self.dirty_optimal_rts
                .retain(|r| r.layout.get() != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        &self.dirty_optimal_rts
    }

    /// Whether `self.pending_clear` is currently queued.
    #[must_use]
    pub const fn has_pending_clear(&self) -> bool {
        self.pending_clear.is_some()
    }

    /// Record `self.pending_clear` if it clears the image behind `cell`, whose layout it
    /// changes. Any other clear stays queued and may still fuse with its render pass.
    pub(crate) fn flush_pending_clear_of(&mut self, device: &VulkanDevice, cell: &ImageLayoutCell) {
        if self
            .pending_clear
            .as_ref()
            .is_some_and(|pc| pc.touches(cell))
        {
            self.flush_pending_clear(device);
        }
    }

    /// Whether `self.pending_clear` matches `target` and can fuse with it.
    #[must_use]
    pub(crate) fn pending_clear_fuses_with(&self, target: &RenderPassTarget) -> bool {
        self.pending_conditional_render.is_none()
            && self
                .pending_clear
                .as_ref()
                .is_some_and(|pc| pc.plan_fusion(target).is_some())
    }

    /// Bitmask of attachments cleared by a fusing `pending_clear`, remapped to
    /// `target`'s attachment slot indices (`0` if none).
    #[must_use]
    pub(crate) fn fused_pending_clear_mask(&self, target: &RenderPassTarget) -> u16 {
        if self.pending_conditional_render.is_some() {
            return 0;
        }
        self.pending_clear
            .as_ref()
            .and_then(|pc| pc.plan_fusion(target))
            .map_or(0, |plan| plan.clear_mask)
    }

    /// Whether the currently open render pass can continue directly for `target`
    /// without closing and reopening.
    #[must_use]
    pub(crate) fn can_continue_active_render_pass(&self, target: &RenderPassTarget) -> bool {
        self.active_render_pass.is_some_and(|active| {
            active.is_same_attachments(target)
                && active.is_layout_compatible(target)
                && target.base.rp_key.clear_mask == 0
                && self.active_slot.is_some()
        })
    }

    /// [`Self::can_continue_active_render_pass`] for a target that `target_gen` identifies
    /// among all others, so that draws with the same one do not compare it again.
    #[must_use]
    pub(crate) fn can_continue_known_render_pass(
        &mut self,
        target: &RenderPassTarget,
        target_gen: u64,
    ) -> bool {
        let Some(idx) = self.active_slot else {
            return false;
        };
        let key = (
            self.current_submission_id,
            target_gen,
            self.layout_transition_gen,
            self.slots[idx].cmd,
        );
        if self.last_continued_rp == Some(key) {
            return true;
        }
        let continues = self.can_continue_active_render_pass(target);
        self.last_continued_rp = continues.then_some(key);
        continues
    }

    /// Returns `true` if `vbs` differs from the currently bound vertex buffers
    /// in `active_slot`, updating the cached snapshot when different.
    pub fn should_bind_vertex_buffers(&mut self, vbs: &[(u32, vk::Buffer, u64)]) -> bool {
        if self.bound_vertex_buffers.as_slice() == vbs {
            return false;
        }
        self.bound_vertex_buffers.clear();
        self.bound_vertex_buffers.extend_from_slice(vbs);
        self.bound_vb_stamp = (0, 0);
        true
    }

    /// Fast O(1) stamp check skipping [`Self::changed_vertex_buffers`]'s slice
    /// comparison when `(instance_tag, vb_resolved_gen)` matches the vertex
    /// buffers already bound in `active_slot`.
    #[inline]
    pub fn changed_vertex_buffers_stamped(
        &mut self,
        instance_tag: u64,
        vb_resolved_gen: u64,
        vbs: &[(u32, vk::Buffer, u64)],
    ) -> Option<std::ops::Range<usize>> {
        if vb_resolved_gen != 0 && self.bound_vb_stamp == (instance_tag, vb_resolved_gen) {
            return None;
        }
        let span = self.changed_vertex_buffers(vbs);
        if vb_resolved_gen != 0 {
            self.bound_vb_stamp = (instance_tag, vb_resolved_gen);
        }
        span
    }

    /// Index range of `vbs` that must be re-bound because it differs from the
    /// vertex buffers bound in `active_slot` (`None` when nothing changed),
    /// updating the cached snapshot.
    pub fn changed_vertex_buffers(
        &mut self,
        vbs: &[(u32, vk::Buffer, u64)],
    ) -> Option<std::ops::Range<usize>> {
        let bound = &self.bound_vertex_buffers;
        if bound.as_slice() == vbs {
            return None;
        }
        let same_slots = bound.len() == vbs.len() && bound.iter().zip(vbs).all(|(a, b)| a.0 == b.0);
        let span = if same_slots {
            let first = bound.iter().zip(vbs).position(|(a, b)| a != b)?;
            let last = bound.iter().zip(vbs).rposition(|(a, b)| a != b)?;
            first..last + 1
        } else {
            0..vbs.len()
        };
        self.bound_vertex_buffers.clear();
        self.bound_vertex_buffers.extend_from_slice(vbs);
        self.bound_vb_stamp = (0, 0);
        Some(span)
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
        self.bound_compute_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_compute_set_stamp_tag = 0;
        self.bound_compute_push0.forget();
    }

    /// The pipeline layout and descriptor sets bound at `bind_point` in this command
    /// buffer. Sets that are not bound or were disturbed are null.
    #[must_use]
    pub(crate) fn bound_sets(
        &self,
        bind_point: vk::PipelineBindPoint,
    ) -> (vk::PipelineLayout, &[vk::DescriptorSet; 8]) {
        if bind_point == vk::PipelineBindPoint::COMPUTE {
            (self.bound_compute_layout, &self.bound_compute_sets)
        } else {
            (self.bound_graphics_layout, &self.bound_graphics_sets)
        }
    }

    /// The `VkDescriptorSet` handle most recently bound at `(bind_point, set_idx)` in
    /// this command buffer, if it would have to be rebound because the pipeline layout
    /// (or a helper pipeline) disturbed the set per Vulkan §13.2.2 prefix compatibility.
    #[must_use]
    pub(crate) fn disturbed_last_vk_set(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        set_idx: usize,
    ) -> Option<vk::DescriptorSet> {
        let (bound_layout, bound_set_layouts, bound_sets, last_vk) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    self.bound_compute_layout,
                    &self.bound_compute_set_layouts,
                    &self.bound_compute_sets,
                    &self.last_vk_compute_sets,
                )
            } else {
                (
                    self.bound_graphics_layout,
                    &self.bound_graphics_set_layouts,
                    &self.bound_graphics_sets,
                    &self.last_vk_graphics_sets,
                )
            };
        let last = last_vk
            .get(set_idx)
            .copied()
            .filter(|&set| set != vk::DescriptorSet::null())?;
        let disturbed = bound_layout != layout
            && set_idx >= first_layout_mismatch(bound_set_layouts, set_layouts);
        (disturbed || bound_sets.get(set_idx) != Some(&last)).then_some(last)
    }

    /// Returns `true` if `set` is the exact `VkDescriptorSet` handle most
    /// recently bound at `(bind_point, set_idx)` in this command buffer, yet
    /// must be rebound because the pipeline layout (or a helper pipeline)
    /// disturbed the set per Vulkan §13.2.2 prefix compatibility.
    #[must_use]
    pub fn would_rebind_same_handle_after_disturb(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        set_idx: usize,
        set: vk::DescriptorSet,
    ) -> bool {
        self.disturbed_last_vk_set(bind_point, layout, set_layouts, set_idx) == Some(set)
    }

    /// Returns `true` if `set` needs to be bound at `(bind_point, layout, set_idx)`,
    /// updating the tracked state using Vulkan §13.2.2 prefix-compatible layout
    /// preservation, or `false` if the exact set is already bound.
    pub fn should_bind_descriptor_set(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        set_idx: usize,
        set: vk::DescriptorSet,
    ) -> bool {
        let (bound_layout, bound_set_layouts, bound_sets, bound_set_stamps, bound_push0, last_vk) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    &mut self.bound_compute_layout,
                    &mut self.bound_compute_set_layouts,
                    &mut self.bound_compute_sets,
                    &mut self.bound_compute_set_stamps,
                    &mut self.bound_compute_push0,
                    &mut self.last_vk_compute_sets,
                )
            } else {
                (
                    &mut self.bound_graphics_layout,
                    &mut self.bound_graphics_set_layouts,
                    &mut self.bound_graphics_sets,
                    &mut self.bound_graphics_set_stamps,
                    &mut self.bound_graphics_push0,
                    &mut self.last_vk_graphics_sets,
                )
            };
        let mismatch = sync_bound_layout(
            bound_layout,
            bound_set_layouts,
            bound_sets,
            bound_push0,
            layout,
            set_layouts,
        );
        if mismatch < bound_set_stamps.len() {
            bound_set_stamps[mismatch..].fill(EMPTY_BOUND_SET_STAMP);
        }
        if set_idx < bound_sets.len() {
            if bound_sets[set_idx] == set {
                return false;
            }
            bound_sets[set_idx] = set;
            bound_set_stamps[set_idx] = EMPTY_BOUND_SET_STAMP;
            last_vk[set_idx] = set;
            if set_idx == 0 {
                bound_push0.forget();
            }
        }
        true
    }

    /// Whether the descriptor set currently bound at `(bind_point, set_idx)` stays
    /// valid under `(layout, set_layouts)` per Vulkan §13.2.2 prefix compatibility
    /// and is non-null.
    #[inline]
    #[must_use]
    pub(crate) fn sets_compatible_at(
        &self,
        bind_point: vk::PipelineBindPoint,
        set_idx: usize,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
    ) -> bool {
        if set_idx >= 8 {
            return false;
        }
        let (bound_layout, bound_set_layouts, bound_sets) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    self.bound_compute_layout,
                    &self.bound_compute_set_layouts,
                    &self.bound_compute_sets,
                )
            } else {
                (
                    self.bound_graphics_layout,
                    &self.bound_graphics_set_layouts,
                    &self.bound_graphics_sets,
                )
            };
        if bound_sets[set_idx] == vk::DescriptorSet::null() {
            return false;
        }
        if bound_layout == layout {
            return true;
        }
        let mut k = 0usize;
        while k <= set_idx {
            let next = set_layouts
                .get(k)
                .copied()
                .unwrap_or(vk::DescriptorSetLayout::null());
            if bound_set_layouts[k] != next {
                return false;
            }
            k += 1;
        }
        true
    }

    /// Whether the descriptor set currently bound at `(bind_point, set_idx)`
    /// matches `stamp` for pipeline `instance_tag` and remains prefix-compatible
    /// under `(layout, set_layouts)`.
    #[inline]
    #[must_use]
    pub(crate) fn bound_set_stamp_matches(
        &self,
        bind_point: vk::PipelineBindPoint,
        set_idx: usize,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        instance_tag: u64,
        stamp: (vk::DescriptorSetLayout, u64, u64),
    ) -> bool {
        if set_idx >= 8 || stamp.0 == vk::DescriptorSetLayout::null() {
            return false;
        }
        let (tag, stamps) = if bind_point == vk::PipelineBindPoint::COMPUTE {
            (
                self.bound_compute_set_stamp_tag,
                &self.bound_compute_set_stamps,
            )
        } else {
            (
                self.bound_graphics_set_stamp_tag,
                &self.bound_graphics_set_stamps,
            )
        };
        tag == instance_tag
            && stamps[set_idx] == stamp
            && self.sets_compatible_at(bind_point, set_idx, layout, set_layouts)
    }

    /// Return the stored `gen_a` (e.g. Set-2 `textures_gen`) of the descriptor
    /// set currently bound at `(bind_point, set_idx)` when `(set_layout, gen_b)`
    /// matches for `instance_tag` and the set remains prefix-compatible under
    /// `(layout, set_layouts)`.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bound_set_stamp_gen_a_if_compatible(
        &self,
        bind_point: vk::PipelineBindPoint,
        set_idx: usize,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        instance_tag: u64,
        set_layout: vk::DescriptorSetLayout,
        gen_b: u64,
    ) -> Option<u64> {
        if set_idx >= 8 || set_layout == vk::DescriptorSetLayout::null() {
            return None;
        }
        let (tag, stamps) = if bind_point == vk::PipelineBindPoint::COMPUTE {
            (
                self.bound_compute_set_stamp_tag,
                &self.bound_compute_set_stamps,
            )
        } else {
            (
                self.bound_graphics_set_stamp_tag,
                &self.bound_graphics_set_stamps,
            )
        };
        let cur = stamps[set_idx];
        (tag == instance_tag
            && cur.0 == set_layout
            && cur.2 == gen_b
            && self.sets_compatible_at(bind_point, set_idx, layout, set_layouts))
        .then_some(cur.1)
    }

    /// Record the fast-skip stamp `(set_layout, gen_a, gen_b)` for the descriptor
    /// set currently bound at `(bind_point, set_idx)` for pipeline `instance_tag`.
    #[inline]
    pub(crate) fn set_bound_set_stamp(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        set_idx: usize,
        instance_tag: u64,
        stamp: (vk::DescriptorSetLayout, u64, u64),
    ) {
        if set_idx >= 8 {
            return;
        }
        let (tag, stamps) = if bind_point == vk::PipelineBindPoint::COMPUTE {
            (
                &mut self.bound_compute_set_stamp_tag,
                &mut self.bound_compute_set_stamps,
            )
        } else {
            (
                &mut self.bound_graphics_set_stamp_tag,
                &mut self.bound_graphics_set_stamps,
            )
        };
        if *tag != instance_tag {
            *tag = instance_tag;
            *stamps = [EMPTY_BOUND_SET_STAMP; 8];
        }
        stamps[set_idx] = stamp;
    }

    /// Whether all sets bound at `bind_point` stay bound when switching to a pipeline
    /// layout made of `set_layouts`, so that sets 1 and up can be left alone while Set 0
    /// gets new push descriptors.
    ///
    /// Vulkan §13.2.2 only keeps a set if the layouts agree on every set up to it, so
    /// this includes the layout of Set 0.
    #[must_use]
    pub(crate) fn sets_compatible_from_1(
        &self,
        bind_point: vk::PipelineBindPoint,
        set_layouts: &[vk::DescriptorSetLayout],
    ) -> bool {
        let bound_set_layouts = if bind_point == vk::PipelineBindPoint::COMPUTE {
            &self.bound_compute_set_layouts
        } else {
            &self.bound_graphics_set_layouts
        };
        first_layout_mismatch(bound_set_layouts, set_layouts) == bound_set_layouts.len()
    }

    /// Push descriptors in effect at Set 0 of `bind_point`, up to date once
    /// [`Self::sync_push_descriptor_set0_direct`] or
    /// [`Self::should_push_descriptor_set0`] was called for the current layout.
    pub(crate) const fn pushed_set0(
        &mut self,
        bind_point: vk::PipelineBindPoint,
    ) -> &mut PushedSet0 {
        if bind_point.as_raw() == vk::PipelineBindPoint::COMPUTE.as_raw() {
            &mut self.bound_compute_push0
        } else {
            &mut self.bound_graphics_push0
        }
    }

    /// Synchronize the tracked pipeline layout for Set 0 direct UBO push descriptors,
    /// returning whether all `bindings` (a bitmask) already hold what
    /// `ubo_resolved_gen` stands for.
    ///
    /// Direct Set 0 UBO pushes are tagged with `ubo_resolved_gen` and a per-pipeline
    /// `instance_tag`, avoiding 128-bit content hashing when Set 0 contains only
    /// single-descriptor `UNIFORM_BUFFER` bindings while keeping multiple pipelines on
    /// one device completely isolated. The caller must push the `bindings` that
    /// [`PushedSet0::update`] reports if this returns `false`.
    pub(crate) fn sync_push_descriptor_set0_direct(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        bindings: u32,
        ubo_resolved_gen: u64,
        instance_tag: u64,
    ) -> bool {
        let (set0_layout, bound_sets, pushed) =
            self.sync_layout_for_push_set0(bind_point, layout, set_layouts);
        let tag = (set0_layout, ubo_resolved_gen, instance_tag);
        if set0_layout != vk::DescriptorSetLayout::null() && pushed.tag == tag {
            // Shaders that share the layout may read different bindings of it.
            if bindings & !pushed.tagged_mask == 0 {
                return true;
            }
        } else {
            pushed.retag(tag);
        }
        pushed.tagged_mask |= bindings;
        bound_sets[0] = vk::DescriptorSet::null();
        false
    }

    /// Returns `true` if Set 0 push descriptors need to be pushed for
    /// `(bind_point, layout, h1, h2)`, updating layout disturbance via Vulkan
    /// §13.2.2 prefix compatibility and hash state.
    pub fn should_push_descriptor_set0(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        h1: u64,
        h2: u64,
    ) -> bool {
        let (set0_layout, bound_sets, pushed) =
            self.sync_layout_for_push_set0(bind_point, layout, set_layouts);
        let tag = (set0_layout, h1, h2);
        if set0_layout != vk::DescriptorSetLayout::null() && pushed.tag == tag {
            return false;
        }
        bound_sets[0] = vk::DescriptorSet::null();
        pushed.retag(tag);
        true
    }

    /// Track `layout` as the pipeline layout at `bind_point`, returning its Set 0 layout
    /// with the tracked sets and Set 0 push descriptors.
    fn sync_layout_for_push_set0(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
    ) -> (
        vk::DescriptorSetLayout,
        &mut [vk::DescriptorSet; 8],
        &mut PushedSet0,
    ) {
        let (bound_layout, bound_set_layouts, bound_sets, bound_set_stamps, bound_push0) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    &mut self.bound_compute_layout,
                    &mut self.bound_compute_set_layouts,
                    &mut self.bound_compute_sets,
                    &mut self.bound_compute_set_stamps,
                    &mut self.bound_compute_push0,
                )
            } else {
                (
                    &mut self.bound_graphics_layout,
                    &mut self.bound_graphics_set_layouts,
                    &mut self.bound_graphics_sets,
                    &mut self.bound_graphics_set_stamps,
                    &mut self.bound_graphics_push0,
                )
            };
        let mismatch = sync_bound_layout(
            bound_layout,
            bound_set_layouts,
            bound_sets,
            bound_push0,
            layout,
            set_layouts,
        );
        if mismatch < bound_set_stamps.len() {
            bound_set_stamps[mismatch..].fill(EMPTY_BOUND_SET_STAMP);
        }
        let set0_layout = set_layouts
            .first()
            .copied()
            .unwrap_or(vk::DescriptorSetLayout::null());
        (set0_layout, bound_sets, bound_push0)
    }

    /// Non-blockingly poll signaled in-flight fences and return the updated
    /// [`Self::retired_submission_id`].
    pub fn reclaim_nonblocking(&mut self, device: &VulkanDevice) -> u64 {
        let _ = self.reclaim(device, false);
        self.retired_submission_id
    }

    /// Latest submission known to be done, without asking the driver.
    ///
    /// [`Self::retired_submission_id`] only goes up once [`Self::reclaim`] gets to the
    /// fence of a submission. Threads that wait for the GPU often notice before that, and
    /// descriptor sets and pools do not have to wait for the rest of the cleanup.
    #[inline]
    fn known_retired_submission(&self, device: &VulkanDevice) -> u64 {
        self.retired_submission_id
            .max(device.retired_submission_id_fast())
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
                let waited = device.wait_for_gpu("wait_for_fences", |timeout| unsafe {
                    dev.wait_for_fences(&[slot.fence], true, timeout)
                });
                if let Err(err) = waited {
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
                        device.note_device_lost(err, "get_fence_status");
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
        // Usually `vk-readback-watch` was faster.
        if self
            .readback_watch
            .oldest_pending()
            .is_some_and(|oldest| oldest <= finished_sub)
        {
            ReadbackRing::retire_through_unlocked(
                &self.readback_ring,
                device,
                &self.readback_watch,
                finished_sub,
            );
        }
        // The submission counts as retired already, so what it kept alive is destroyed
        // below even if one of these fails.
        // SAFETY: fence is signaled and not referenced by any submit.
        let mut reset = unsafe { dev.reset_fences(&[slot.fence]) };
        if let Some(&first_dp) = slot.descriptor_pools.first() {
            // SAFETY: all command buffers referencing sets from `first_dp` have completed.
            let pool_reset = unsafe {
                dev.reset_descriptor_pool(first_dp, vk::DescriptorPoolResetFlags::empty())
            };
            reset = reset.and(pool_reset);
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
        self.prune_retired_syncs(device);
        self.reclaim_retired_persistent_pools(device);
        Ok(reset?)
    }

    /// Destroy or reset-for-reuse any retired persistent descriptor pools whose
    /// referencing submission has completed on the GPU, updating UAB heap accounting.
    fn reclaim_retired_persistent_pools(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        let retired_sub = self.known_retired_submission(device);
        let is_very_low_vram = device.is_very_low_vram_discrete();
        let is_low_vram = device.is_low_vram_device();
        let mut i = 0;
        while i < self.persistent_retired_pools.len() {
            if self.persistent_retired_pools[i].0 <= retired_sub {
                let (_, dp, uab_res, recycle_info) = self.persistent_retired_pools.swap_remove(i);
                self.persistent_retired_uab_reserved =
                    self.persistent_retired_uab_reserved.saturating_sub(uab_res);
                let mut recycled = false;
                if let Some((kind, weight_class)) = recycle_info {
                    if self
                        .persistent_sets(kind)
                        .can_stash_recycled_pool(is_very_low_vram, is_low_vram)
                    {
                        // SAFETY: all submissions up to `retired_sub` have completed on GPU.
                        if unsafe {
                            dev.reset_descriptor_pool(dp, vk::DescriptorPoolResetFlags::empty())
                        }
                        .is_ok()
                        {
                            self.persistent_sets_mut(kind)
                                .recycled_pools
                                .push((dp, weight_class));
                            recycled = true;
                        }
                    }
                }
                if !recycled {
                    // SAFETY: all submissions up to `retired_sub` have completed on GPU.
                    unsafe { dev.destroy_descriptor_pool(dp, None) };
                }
            } else {
                i += 1;
            }
        }
    }

    /// Consume all pending deferred post-barriers (`in_buffer_upload_batch`,
    /// `pending_compute_post_barrier`, `pending_full_gfx_barrier`, and optionally
    /// `pending_dr_post_barrier`) into a single union `(src_stages, dst_stages,
    /// src_access, dst_access, flushed_buf_batch, flushed_full_gfx)` so adjacent
    /// barriers with zero intervening GPU work coalesce into one `vkCmdPipelineBarrier`.
    #[allow(clippy::too_many_lines)]
    fn take_pending_post_barriers(
        &mut self,
        include_dr_inter_pass: bool,
        transform_feedback_supported: bool,
    ) -> (
        vk::PipelineStageFlags,
        vk::PipelineStageFlags,
        vk::AccessFlags,
        vk::AccessFlags,
        bool,
        bool,
    ) {
        let mut src_stages = vk::PipelineStageFlags::empty();
        let mut dst_stages = vk::PipelineStageFlags::empty();
        let mut src_access = vk::AccessFlags::empty();
        let mut dst_access = vk::AccessFlags::empty();
        let flushed_buf_batch = if self.in_buffer_upload_batch {
            self.in_buffer_upload_batch = false;
            self.pending_upload_ranges.clear();
            self.pending_copy_src_ranges.clear();
            let stages = self.buffer_upload_stages;
            self.buffer_upload_stages = vk::PipelineStageFlags::empty();
            src_stages |= vk::PipelineStageFlags::TRANSFER;
            dst_stages |= stages;
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
            dst_access |= vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            true
        } else {
            false
        };
        if self.pending_compute_post_barrier {
            self.pending_compute_post_barrier = false;
            src_stages |= vk::PipelineStageFlags::COMPUTE_SHADER;
            dst_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::DRAW_INDIRECT;
            src_access |= vk::AccessFlags::SHADER_WRITE;
            dst_access |= vk::AccessFlags::SHADER_READ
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
                | vk::AccessFlags::TRANSFER_WRITE;
        }
        let flushed_full_gfx = if self.pending_full_gfx_barrier {
            self.pending_full_gfx_barrier = false;
            self.settle_inter_pass();
            src_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER;
            if transform_feedback_supported {
                src_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
            }
            dst_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::DRAW_INDIRECT;
            src_access |= vk::AccessFlags::MEMORY_WRITE;
            dst_access |= vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            true
        } else {
            false
        };
        if include_dr_inter_pass && self.pending_dr_post_barrier {
            self.settle_inter_pass();
            // The DR inter-pass barrier covers ALL_GRAPHICS | COMPUTE | TRANSFER
            // writes -> ALL_GRAPHICS | COMPUTE | TRANSFER | DRAW_INDIRECT
            // reads+writes, ordering every prior graphics shader write.
            self.clear_unsynced_graphics_writes();
            let dr = dr_inter_pass_memory_barrier(transform_feedback_supported);
            src_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER;
            if transform_feedback_supported {
                src_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
            }
            dst_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::DRAW_INDIRECT;
            src_access |= dr.src_access_mask;
            dst_access |= dr.dst_access_mask
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE;
        }
        (
            src_stages,
            dst_stages,
            src_access,
            dst_access,
            flushed_buf_batch,
            flushed_full_gfx,
        )
    }

    /// [`Self::take_pending_post_barriers`] with as much of the dynamic-rendering
    /// inter-pass barrier as the attachments `slots` of `next_pass` depend on, or none of
    /// it without a `next_pass`.
    fn take_post_barriers_before_pass(
        &mut self,
        next_pass: Option<(&RenderPassTarget, u16)>,
        transform_feedback_supported: bool,
    ) -> (
        vk::PipelineStageFlags,
        vk::PipelineStageFlags,
        vk::AccessFlags,
        vk::AccessFlags,
        bool,
        bool,
    ) {
        let inter_pass = next_pass.map_or(InterPassBarrier::Keep, |(target, slots)| {
            self.inter_pass_barrier(target, slots)
        });
        let mut taken = self.take_pending_post_barriers(
            inter_pass == InterPassBarrier::Full,
            transform_feedback_supported,
        );
        let (Some((target, slots)), InterPassBarrier::Attachments(stages)) =
            (next_pass, inter_pass)
        else {
            return taken;
        };
        if stages.is_empty() || !self.pending_dr_post_barrier {
            return taken;
        }
        taken.0 |= stages;
        taken.1 |= stages;
        if stages.contains(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT) {
            taken.2 |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
            taken.3 |=
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        }
        if stages.contains(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS) {
            taken.2 |= vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
            taken.3 |= vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
        for (image, ..) in target.attachments(slots) {
            self.inter_pass.remove(image);
        }
        self.inter_pass.emitted = self.inter_pass.emitted.max(InterPassEmitted::Narrowed);
        taken
    }

    /// Flush all active deferred post-barriers (buffer upload batch, compute
    /// post-barrier, deferred full graphics barrier, and optionally
    /// dynamic-rendering inter-pass barrier) in ONE single `vkCmdPipelineBarrier`.
    pub(crate) fn flush_pending_post_barriers(
        &mut self,
        device: &VulkanDevice,
        include_dr_inter_pass: bool,
    ) {
        if self.active_slot.is_some() {
            let taken = self.take_pending_post_barriers(
                include_dr_inter_pass,
                device.transform_feedback_supported(),
            );
            self.record_post_barriers(device, taken);
        }
    }

    /// Flush all active deferred post-barriers ahead of a dynamic-rendering pass to
    /// `target`, which waits for no more of the earlier ones than it depends on.
    fn flush_post_barriers_before_pass(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
    ) {
        let taken = self.take_post_barriers_before_pass(
            Some((target, ALL_ATTACHMENTS)),
            device.transform_feedback_supported(),
        );
        self.record_post_barriers(device, taken);
        self.note_dr_pass_begun();
        self.inter_pass.next_pass_untracked = false;
    }

    /// Record what [`Self::take_pending_post_barriers`] returned.
    fn record_post_barriers(
        &self,
        device: &VulkanDevice,
        (src_stages, dst_stages, src_access, dst_access, flushed_buf, flushed_full_gfx): (
            vk::PipelineStageFlags,
            vk::PipelineStageFlags,
            vk::AccessFlags,
            vk::AccessFlags,
            bool,
            bool,
        ),
    ) {
        let Some(idx) = self.active_slot else {
            return;
        };
        if src_stages.is_empty() {
            return;
        }
        let cmd = self.slots[idx].cmd;
        let mem_barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: `cmd` is recording outside any render pass; every consumed
        // pending flag carries valid stage/access pairs.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::Barrier, 0);
            device.device().cmd_pipeline_barrier(
                cmd,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &[mem_barrier],
                &[],
                &[],
            );
        }
        #[cfg(test)]
        {
            note_recorded_barrier();
            note_post_barrier_stages(src_stages, dst_stages);
        }
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            if flushed_buf {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_buf();
            } else if flushed_full_gfx {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_all();
            }
        }
    }

    /// Emit `image_barriers` coalesced with any pending buffer-upload, compute
    /// post, and (ahead of a dynamic-rendering `next_pass`, given with the attachment
    /// slots it accesses) inter-pass memory barriers into ONE single
    /// `vkCmdPipelineBarrier`. Each image barrier must cover the whole image.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning the command buffer fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush_barriers_with_images(
        &mut self,
        device: &VulkanDevice,
        image_src_stages: vk::PipelineStageFlags,
        image_dst_stages: vk::PipelineStageFlags,
        image_barriers: &[vk::ImageMemoryBarrier<'_>],
        next_pass: Option<(&RenderPassTarget, u16)>,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        let mut orders_attachments = false;
        let mut samples = false;
        for barrier in image_barriers {
            self.inter_pass.remove(barrier.image);
            orders_attachments |= barrier.src_access_mask.intersects(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
            samples |= barrier.new_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        let (p_src, p_dst, p_src_acc, p_dst_acc, flushed_buf, _) =
            self.take_post_barriers_before_pass(next_pass, device.transform_feedback_supported());
        let src_stages = p_src | image_src_stages;
        let dst_stages = p_dst | image_dst_stages;
        self.inter_pass.fragment_only |=
            samples && !dst_stages.contains(vk::PipelineStageFlags::ALL_GRAPHICS);
        if orders_attachments && self.pending_dr_post_barrier {
            self.inter_pass.emitted = self.inter_pass.emitted.max(InterPassEmitted::Narrowed);
        }
        if !src_stages.is_empty() || !image_barriers.is_empty() {
            let mem_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(p_src_acc)
                .dst_access_mask(p_dst_acc)];
            let mem_slice: &[vk::MemoryBarrier<'_>] =
                if p_src.is_empty() { &[] } else { &mem_barrier };
            // SAFETY: `cmd` is recording outside any render pass; caller guarantees
            // all `image_barriers` reference live images and match `image_*_stages`.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    mem_slice,
                    &[],
                    image_barriers,
                );
            }
            #[cfg(test)]
            {
                note_recorded_barrier();
                note_post_barrier_stages(src_stages, dst_stages);
            }
            if flushed_buf && ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_buf();
            }
        }
        self.barrier_dirty.mark_dirty();
        Ok((idx, cmd))
    }

    /// Acquire the recording command buffer for a compute dispatch and emit at
    /// most ONE coalesced `vkCmdPipelineBarrier` covering any pending buffer
    /// upload batch, compute pre-barrier, and compute image layout transitions
    /// (preserving `pending_compute_post_barrier` across compute-to-compute
    /// chains so independent dispatches emit zero barriers).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting, resetting, or beginning the command buffer fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_compute_barriers(
        &mut self,
        device: &VulkanDevice,
        accesses: &ComputeAccesses,
        program_id: u64,
        image_src_stages: vk::PipelineStageFlags,
        image_dst_stages: vk::PipelineStageFlags,
        image_barriers: &[vk::ImageMemoryBarrier<'_>],
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        let had_buf_batch = self.in_buffer_upload_batch;
        let had_prev_compute = self.pending_compute_post_barrier && !had_buf_batch;
        let needs_pre = self.needs_compute_barrier(accesses, had_prev_compute);

        let mut src_stages = image_src_stages;
        let mut dst_stages = image_dst_stages;
        let mut src_access = vk::AccessFlags::empty();
        let mut dst_access = vk::AccessFlags::empty();
        let mut has_mem = false;
        let flushed_buf = if had_buf_batch {
            self.in_buffer_upload_batch = false;
            self.pending_upload_ranges.clear();
            self.pending_copy_src_ranges.clear();
            let stages = self.buffer_upload_stages;
            self.buffer_upload_stages = vk::PipelineStageFlags::empty();
            src_stages |= vk::PipelineStageFlags::TRANSFER;
            dst_stages |= stages;
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
            dst_access |= vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
            has_mem = true;
            true
        } else {
            false
        };
        if self.pending_full_gfx_barrier {
            self.pending_full_gfx_barrier = false;
            self.settle_inter_pass();
            has_mem = true;
            src_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER;
            if device.transform_feedback_supported() {
                src_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
            }
            dst_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::DRAW_INDIRECT;
            src_access |= vk::AccessFlags::MEMORY_WRITE;
            dst_access |= vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        } else if needs_pre {
            has_mem = true;
            if had_prev_compute {
                src_stages |= vk::PipelineStageFlags::COMPUTE_SHADER;
                dst_stages |=
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT;
                src_access |= vk::AccessFlags::SHADER_WRITE;
            } else {
                src_stages |= vk::PipelineStageFlags::ALL_GRAPHICS
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::DRAW_INDIRECT;
                dst_stages |=
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT;
                src_access |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE;
                if device.transform_feedback_supported() {
                    src_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
                    src_access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
                        | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT;
                }
            }
            dst_access |= vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::UNIFORM_READ
                | vk::AccessFlags::INDIRECT_COMMAND_READ;
        }
        if has_mem || !image_barriers.is_empty() {
            let mem_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)];
            let mem_slice: &[vk::MemoryBarrier<'_>] = if has_mem { &mem_barrier } else { &[] };
            // SAFETY: `cmd` is recording outside any render pass; stages/access
            // masks cover all pending buffer uploads, compute hazards, and image
            // transitions.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, program_id);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    mem_slice,
                    &[],
                    image_barriers,
                );
            }
            #[cfg(test)]
            note_recorded_barrier();
            if flushed_buf && ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_buf();
            }
        }
        Ok((idx, cmd))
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
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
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
            #[cfg(test)]
            note_recorded_barrier();
        }
    }

    /// Record that a compute dispatch just ran on the active command buffer so
    /// subsequent compute dispatches can elide the full graphics/transfer drain.
    #[inline]
    pub const fn mark_compute_dispatched(&mut self) {
        self.pending_compute_post_barrier = true;
    }

    /// Returns the active command buffer when `self` is already recording outside
    /// any render pass, deferred clear, or buffer-upload batch at `sub_id` with a
    /// prior compute dispatch in the current window (`pending_compute_post_barrier`).
    #[inline]
    pub(crate) fn active_cmd_for_compute_fast(&self, sub_id: u64) -> Option<vk::CommandBuffer> {
        if self.current_submission_id != sub_id
            || self.active_render_pass.is_some()
            || self.pending_clear.is_some()
            || self.in_buffer_upload_batch
            || !self.pending_compute_post_barrier
        {
            return None;
        }
        self.active_slot.map(|idx| self.slots[idx].cmd)
    }

    /// Whether an independent compute batch is active and its opening barrier has
    /// already been recorded, so subsequent dispatches in the batch need no
    /// inter-dispatch barriers or access tracking.
    #[inline]
    pub(crate) const fn is_independent_compute_batch_synced(&self) -> bool {
        self.independent_compute_batch && self.independent_batch_synced
    }

    /// Whether the current compute barrier window contains zero writes and has
    /// room for `extra_accesses` more tracked entries before forcing a barrier.
    #[inline]
    pub(crate) fn compute_window_is_read_only_with_room(&self, extra_accesses: usize) -> bool {
        !self.compute_accesses.has_any_write()
            && self
                .compute_accesses
                .buffers
                .len()
                .saturating_add(self.compute_accesses.images.len())
                .saturating_add(extra_accesses)
                <= MAX_TRACKED_COMPUTE_ACCESSES
    }

    /// Record an additional read-only buffer range in the current compute barrier
    /// window so any subsequent writing dispatch still detects WAR hazards.
    #[inline]
    pub(crate) fn record_compute_read_buffer(&mut self, handle: u64, start: u64, end: u64) {
        self.compute_accesses.add_buffer(handle, start, end, false);
    }

    /// Whether a dispatch touching `next` needs a barrier first, given whether the
    /// commands before it were dispatches too (`had_prev_compute`). Starts a new
    /// tracking window when it does, and adds `next` to the window.
    ///
    /// In an independent batch, only the first dispatch and those that follow other
    /// commands or a guest barrier do.
    pub(crate) fn needs_compute_barrier(
        &mut self,
        next: &ComputeAccesses,
        had_prev_compute: bool,
    ) -> bool {
        let independent = self.independent_compute_batch && self.independent_batch_synced;
        let needed =
            !had_prev_compute || (!independent && self.compute_accesses.conflicts_with(next));
        if needed {
            self.compute_accesses.clear();
        }
        self.independent_batch_synced = self.independent_compute_batch;
        self.compute_accesses.extend(next);
        needed
    }

    /// Note an explicit guest barrier: the next dispatch must not skip its own.
    pub(crate) const fn force_compute_barrier(&mut self) {
        self.compute_accesses.set_opaque();
        self.independent_batch_synced = false;
    }

    /// Start (`active`) or end a batch of dispatches that do not depend on each other,
    /// even if what they access looks like it, such as different parts of one buffer
    /// that is bound as a whole.
    ///
    /// The first dispatch of the batch waits for everything before it, the others run
    /// alongside it, and whatever follows the batch waits for all of them.
    pub(crate) const fn set_independent_compute_batch(&mut self, active: bool) {
        if self.independent_compute_batch != active {
            self.independent_compute_batch = active;
            self.force_compute_barrier();
        }
    }

    /// Queue a copy of `data` into `dst` that executes before everything else in
    /// the active command buffer, and return the submission it belongs to.
    ///
    /// Works inside an open render pass and needs no barrier against earlier
    /// work, so no unretired submission (including the active one) may reference
    /// the destination range. Other prologue uploads may: the copies end up in order.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if no command buffer or staging memory is available.
    pub fn queue_prologue_upload(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<u64, VulkanError> {
        const UPLOAD_SPAN_ALIGN: usize = 16;
        self.ensure_recording_raw(device)?;
        let mut next_offset = dst_offset;
        for piece in data.chunks(STAGING_MAX_SUBALLOC) {
            let dst_offset = next_offset;
            let len = piece.len() as u64;
            next_offset += len;
            if self.try_coalesce_tail_prologue_upload(dst, dst_offset, piece) {
                continue;
            }
            let strictly_past_tail = self
                .prologue_tail
                .is_some_and(|(last_dst, last_end, _)| last_dst == dst && dst_offset >= last_end);
            if !strictly_past_tail && self.overwrite_prologue_upload(dst, dst_offset, piece) {
                continue;
            }
            let Some((src, src_offset, ptr)) =
                self.alloc_staging(device, piece.len(), UPLOAD_SPAN_ALIGN)?
            else {
                return Err(VulkanError::Vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
            };
            // SAFETY: `alloc_staging` returned an exclusive mapped slice of
            // `piece.len()` bytes.
            unsafe { std::ptr::copy_nonoverlapping(piece.as_ptr(), ptr, piece.len()) };
            self.push_prologue_upload(PrologueCopy {
                src,
                dst,
                src_offset,
                dst_offset,
                size: len,
            });
            self.prologue_bytes += piece.len();
        }
        Ok(self.current_submission_id)
    }

    /// Append `piece` onto the tail prologue upload in O(1) when it lands at the
    /// exact adjacent offset of the same buffer and immediately follows the tail
    /// slice in `active_staging` (eliminating lookup probes, alignment waste,
    /// and separate `VkBufferCopy` regions on sequential upload streams).
    fn try_coalesce_tail_prologue_upload(
        &mut self,
        dst: vk::Buffer,
        dst_offset: u64,
        piece: &[u8],
    ) -> bool {
        let Some((last_dst, last_end, last_idx)) = self.prologue_tail else {
            return false;
        };
        if last_dst != dst || last_end != dst_offset {
            return false;
        }
        let Some(upload) = self.prologue_uploads.get_mut(last_idx) else {
            return false;
        };
        let len = piece.len() as u64;
        if upload.size == 0
            || upload.dst != dst
            || upload.dst_offset.saturating_add(upload.size) != dst_offset
            || upload.size.saturating_add(len) > STAGING_MAX_SUBALLOC as u64
        {
            return false;
        }
        let Some(chunk) = self.active_staging.as_mut() else {
            return false;
        };
        if chunk.buffer != upload.src
            || upload.src_offset.saturating_add(upload.size) != chunk.offset as u64
        {
            return false;
        }
        let Some(new_chunk_off) = chunk.offset.checked_add(piece.len()) else {
            return false;
        };
        if new_chunk_off > chunk.capacity {
            return false;
        }
        // SAFETY: `chunk.offset + piece.len() <= chunk.capacity` inside the
        // persistently-mapped staging chunk exclusively owned by `self`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                piece.as_ptr(),
                chunk.mapped_ptr.add(chunk.offset),
                piece.len(),
            );
        }
        chunk.offset = new_chunk_off;
        chunk.last_used_sub_id = self.current_submission_id;
        upload.size += len;
        let new_end = dst_offset + len;
        self.prologue_tail = Some((dst, new_end, last_idx));
        self.prologue_bytes += piece.len();
        true
    }

    /// Index of the last queued upload that overlaps `[start, end)` of `dst`.
    fn last_overlapping_upload(&self, dst: vk::Buffer, start: u64, end: u64) -> Option<usize> {
        let list = self.prologue_dsts.get(&dst)?;
        let pos = list.partition_point(|&(off, _)| off < end);
        if pos == 0 {
            return None;
        }
        let (_, idx) = list[pos - 1];
        let upload = &self.prologue_uploads[idx];
        (upload.dst_offset + upload.size > start).then_some(idx)
    }

    /// Replace the bytes at `dst_offset` in `dst` in a queued prologue upload, if there is
    /// one that covers all of `data`. Nothing has read them from staging memory yet.
    fn overwrite_prologue_upload(&self, dst: vk::Buffer, dst_offset: u64, data: &[u8]) -> bool {
        let end = dst_offset + data.len() as u64;
        let Some(idx) = self.last_overlapping_upload(dst, dst_offset, end) else {
            return false;
        };
        let upload = self.prologue_uploads[idx];
        if upload.dst_offset > dst_offset || upload.dst_offset + upload.size < end {
            return false;
        }
        let src_offset = upload.src_offset + (dst_offset - upload.dst_offset);
        let Some(ptr) = self.staging_ptr(upload.src, src_offset, data.len()) else {
            return false;
        };
        // SAFETY: `ptr` covers `data.len()` mapped bytes of a staging slice that belongs
        // to this upload alone, whose copy is only recorded on submission.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast_mut(), data.len()) };
        true
    }

    /// Queue `upload`, carving any superseded destination bytes out of earlier
    /// uploads so all queued copies remain strictly disjoint without needing
    /// inter-group `TRANSFER -> TRANSFER` barriers.
    fn push_prologue_upload(&mut self, upload: PrologueCopy) {
        if upload.size == 0 {
            return;
        }
        let start = upload.dst_offset;
        let end = start + upload.size;
        let strictly_past_tail = self
            .prologue_tail
            .is_some_and(|(last_dst, last_end, _)| last_dst == upload.dst && start >= last_end);
        if !strictly_past_tail {
            while let Some(idx) = self.last_overlapping_upload(upload.dst, start, end) {
                if self
                    .prologue_tail
                    .is_some_and(|(last_dst, _, _)| last_dst == upload.dst)
                {
                    self.prologue_tail = None;
                }
                let earlier = self.prologue_uploads[idx];
                let e_start = earlier.dst_offset;
                let e_end = e_start + earlier.size;
                if e_start >= start && e_end <= end {
                    // Completely superseded by `upload`.
                    self.prologue_uploads[idx].size = 0;
                    if let Some(list) = self.prologue_dsts.get_mut(&upload.dst) {
                        if let Ok(pos) = list.binary_search_by_key(&e_start, |&(off, _)| off) {
                            list.remove(pos);
                        }
                    }
                } else if e_start < start && e_end <= end {
                    // Keep prefix `[e_start, start)` in-place; offset key unchanged.
                    self.prologue_uploads[idx].size = start - e_start;
                } else if e_start >= start {
                    // Keep suffix `[end, e_end)` in-place; shifted offset stays sorted.
                    let trim = end - e_start;
                    let slot = &mut self.prologue_uploads[idx];
                    slot.src_offset += trim;
                    slot.dst_offset = end;
                    slot.size = e_end - end;
                    if let Some(list) = self.prologue_dsts.get_mut(&upload.dst) {
                        if let Ok(pos) = list.binary_search_by_key(&e_start, |&(off, _)| off) {
                            list[pos].0 = end;
                        }
                    }
                } else {
                    // Earlier strictly surrounds `[start, end)`: keep prefix in-place
                    // and append disjoint suffix `[end, e_end)`.
                    self.prologue_uploads[idx].size = start - e_start;
                    let suffix_idx = self.prologue_uploads.len();
                    self.prologue_uploads.push(PrologueCopy {
                        src: earlier.src,
                        dst: earlier.dst,
                        src_offset: earlier.src_offset + (end - e_start),
                        dst_offset: end,
                        size: e_end - end,
                    });
                    if let Some(list) = self.prologue_dsts.get_mut(&upload.dst) {
                        if let Ok(pos) = list.binary_search_by_key(&e_start, |&(off, _)| off) {
                            list.insert(pos + 1, (end, suffix_idx));
                        }
                    }
                }
            }
        }
        let idx = self.prologue_uploads.len();
        let list = self.prologue_dsts.entry(upload.dst).or_default();
        let is_tail = if list.last().is_none_or(|&(off, _)| off < start) {
            list.push((start, idx));
            true
        } else {
            let pos = list.partition_point(|&(off, _)| off < start);
            if pos < list.len() && list[pos].0 == start {
                list[pos].1 = idx;
            } else {
                list.insert(pos, (start, idx));
            }
            pos + 1 == list.len()
        };
        self.prologue_uploads.push(upload);
        if strictly_past_tail || is_tail {
            self.prologue_tail = Some((upload.dst, end, idx));
        }
    }

    /// Like [`Self::queue_prologue_upload`], for a destination that submitted command
    /// buffers may still use, but not the active one: the copy waits for all of them.
    ///
    /// Returns `None` without queueing anything once so much is queued that more would
    /// force an early submission.
    pub fn try_hoist_upload(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
    ) -> Option<u64> {
        if self.prologue_bytes.saturating_add(data.len()) >= PROLOGUE_FLUSH_BYTES {
            return None;
        }
        let queued = self.queue_prologue_upload(device, dst, dst_offset, data);
        self.prologue_follows_use = true;
        queued
            .inspect_err(|err| tracing::error!(%err, len = data.len(), "buffer upload failed"))
            .ok()
    }

    /// Like [`Self::queue_prologue_upload`], for several disjoint `(offset, bytes)`
    /// spans of an idle destination buffer that share one staging slice without
    /// adding a pre-prologue barrier.
    pub fn queue_idle_prologue_spans(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        spans: &[(usize, &[u8])],
    ) -> Option<u64> {
        let len: usize = spans
            .iter()
            .map(|(_, data)| data.len().next_multiple_of(UPLOAD_SPAN_ALIGN))
            .sum();
        self.queue_prologue_spans(device, dst, spans, len)
            .inspect_err(|err| tracing::error!(%err, len, "batched idle buffer upload failed"))
            .ok()
    }

    /// Like [`Self::try_hoist_upload`], for several `(offset, bytes)` spans of `dst`, which
    /// share one staging slice.
    pub fn try_hoist_spans(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        spans: &[(usize, &[u8])],
    ) -> Option<u64> {
        let len: usize = spans
            .iter()
            .map(|(_, data)| data.len().next_multiple_of(UPLOAD_SPAN_ALIGN))
            .sum();
        if self.prologue_bytes.saturating_add(len) >= PROLOGUE_FLUSH_BYTES {
            return None;
        }
        let queued = self.queue_prologue_spans(device, dst, spans, len);
        self.prologue_follows_use = true;
        queued
            .inspect_err(|err| tracing::error!(%err, len, "batched buffer upload failed"))
            .ok()
    }

    /// Queue prologue uploads of `spans`, which take `len` bytes of staging memory if each
    /// of them is aligned to [`UPLOAD_SPAN_ALIGN`].
    fn queue_prologue_spans(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        spans: &[(usize, &[u8])],
        len: usize,
    ) -> Result<u64, VulkanError> {
        self.ensure_recording_raw(device)?;
        let Some((src, src_start, ptr)) = self.alloc_staging(device, len, 256)? else {
            // Too much for one slice.
            for &(offset, data) in spans {
                self.queue_prologue_upload(device, dst, offset as u64, data)?;
            }
            return Ok(self.current_submission_id);
        };
        self.prologue_bytes += len;
        let mut pos = 0;
        for &(offset, data) in spans {
            let dst_offset = offset as u64;
            if self.overwrite_prologue_upload(dst, dst_offset, data) {
                continue;
            }
            // SAFETY: the exclusive mapped slice of `len` bytes has room for every span.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(pos), data.len()) };
            self.push_prologue_upload(PrologueCopy {
                src,
                dst,
                src_offset: src_start + pos as u64,
                dst_offset,
                size: data.len() as u64,
            });
            pos += data.len().next_multiple_of(UPLOAD_SPAN_ALIGN);
        }
        Ok(self.current_submission_id)
    }

    /// Queue a copy of `len` bytes from one `(buffer, offset)` to another, a staging
    /// slice, which executes after the prologue uploads and before everything else in
    /// the active command buffer. The command buffer must not have written the source.
    pub fn queue_prologue_copy(
        &mut self,
        (src, src_offset): (vk::Buffer, u64),
        (dst, dst_offset): (vk::Buffer, u64),
        len: usize,
    ) {
        self.prologue_copies.push(PrologueCopy {
            src,
            dst,
            src_offset,
            dst_offset,
            size: len as u64,
        });
        self.prologue_follows_use = true;
    }

    /// Queue a copy of `size` bytes from `src` to `dst`, two different buffers, which
    /// executes after the prologue uploads and before everything else in the active command
    /// buffer, so that the open render pass can stay open. Returns the submission it belongs
    /// to, or `None` without queueing anything outside a render pass.
    ///
    /// Submitted command buffers may still use both ranges. The active one must not have
    /// written the source nor used the destination, and none of the copies queued here
    /// before may overlap the destination or have written the source.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_hoist_copy(
        &mut self,
        device: &VulkanDevice,
        src: vk::Buffer,
        dst: vk::Buffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> Option<u64> {
        let same_buf_overlap = src == dst
            && src_offset < dst_offset.saturating_add(size)
            && dst_offset < src_offset.saturating_add(size);
        if self.active_render_pass.is_none() || same_buf_overlap {
            return None;
        }
        self.ensure_recording_raw(device)
            .inspect_err(|err| tracing::error!(%err, size, "buffer copy failed"))
            .ok()?;
        self.prologue_copies.push(PrologueCopy {
            src,
            dst,
            src_offset,
            dst_offset,
            size,
        });
        self.prologue_follows_use = true;
        Some(self.current_submission_id)
    }

    /// Start an upload to `image`, which is in `old_layout`, that executes before everything
    /// else in the active command buffer, so that the open render pass can stay open. The
    /// staging memory of `len` bytes has to come from [`Self::alloc_staging`].
    ///
    /// Returns `None` outside a render pass, if the active command buffer may already use the
    /// image, and if the upload would force an early submission.
    pub(crate) fn try_hoist_image_upload(
        &mut self,
        device: &VulkanDevice,
        image: &UploadImage,
        aspect: vk::ImageAspectFlags,
        old_layout: vk::ImageLayout,
        len: usize,
    ) -> Option<HoistedImageUpload> {
        // A queued clear is the start of the next render pass.
        let pass = self
            .active_render_pass
            .as_ref()
            .or_else(|| self.pending_clear.as_ref().map(|clear| &clear.target))?;
        let usage = image.usage.as_ref()?;
        let last_used = usage
            .last_used
            .as_ref()?
            .load(std::sync::atomic::Ordering::Acquire);
        let UploadImage { image, .. } = *image;
        if last_used >= self.current_submission_id
            || pass.references_image(image)
            || len > STAGING_MAX_SUBALLOC
            || self.prologue_bytes.saturating_add(len) >= PROLOGUE_FLUSH_BYTES
        {
            return None;
        }
        self.ensure_recording_raw(device)
            .inspect_err(|err| tracing::error!(%err, len, "image upload failed"))
            .ok()?;
        let images = &mut self.prologue_images;
        let phase = images.images.get(&image).map(|queued| queued.next_phase);
        // Presentation reads images in submissions of its own, which the stamp does not
        // name, so only an image that nothing ever used is idle for certain. Newly bound
        // sparse memory is waited for in all stages.
        let idle = phase.is_none() && last_used == 0 && !device.has_pending_sparse_wait();
        let follows = if idle {
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty(),
            )
        } else {
            (
                crate::device::image_access_stages(aspect),
                vk::AccessFlags::MEMORY_WRITE,
            )
        };
        images.images.entry(image).or_insert_with(|| PrologueImage {
            next_phase: 0,
            usage: usage.clone(),
            old_layout,
        });
        self.prologue_bytes += len;
        Some(HoistedImageUpload {
            image,
            follows,
            bytes: len,
            queued: (images.commands.len(), images.regions.len()),
            phase,
        })
    }

    /// Queue `barrier`, between the scopes `stages`, after the other commands of `upload`.
    pub(crate) fn push_hoisted_barrier(
        &mut self,
        upload: HoistedImageUpload,
        barrier: &vk::ImageMemoryBarrier<'_>,
        stages: (vk::PipelineStageFlags, vk::PipelineStageFlags),
    ) {
        let images = &mut self.prologue_images;
        let Some(queued) = images.images.get_mut(&upload.image) else {
            return;
        };
        images.commands.push((
            queued.next_phase,
            PrologueImageCommand::Barrier {
                image: upload.image,
                range: barrier.subresource_range,
                layouts: (barrier.old_layout, barrier.new_layout),
                access: (barrier.src_access_mask, barrier.dst_access_mask),
                stages,
            },
        ));
        queued.next_phase += 2;
    }

    /// Queue a copy of `regions` from the staging buffer `src`, after the other commands of
    /// `upload`. The image must be in `TRANSFER_DST_OPTIMAL` by then.
    pub(crate) fn push_hoisted_copy(
        &mut self,
        upload: HoistedImageUpload,
        src: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        let images = &mut self.prologue_images;
        let Some(queued) = images.images.get(&upload.image) else {
            return;
        };
        let start = images.regions.len();
        images.regions.extend_from_slice(regions);
        images.commands.push((
            queued.next_phase.saturating_sub(1),
            PrologueImageCommand::Copy {
                src,
                dst: upload.image,
                regions: start..images.regions.len(),
            },
        ));
    }

    /// Take back everything that was queued for `upload`, the last one that was started.
    pub(crate) fn cancel_hoisted_upload(&mut self, upload: HoistedImageUpload) {
        let images = &mut self.prologue_images;
        let (commands, regions) = upload.queued;
        images.commands.truncate(commands);
        images.regions.truncate(regions);
        match upload.phase {
            None => {
                images.images.remove(&upload.image);
            }
            Some(phase) => {
                if let Some(queued) = images.images.get_mut(&upload.image) {
                    queued.next_phase = phase;
                }
            }
        }
        self.prologue_bytes = self.prologue_bytes.saturating_sub(upload.bytes);
    }

    /// Host address of `len` bytes at `offset` in the staging chunk `buffer`, if that is
    /// one of those in use.
    #[must_use]
    pub fn staging_ptr(&self, buffer: vk::Buffer, offset: u64, len: usize) -> Option<*const u8> {
        let chunk = self
            .active_staging
            .iter()
            .chain(self.in_flight_staging.iter().rev())
            .find(|chunk| chunk.buffer == buffer)?;
        let offset = usize::try_from(offset).ok()?;
        if offset.checked_add(len)? > chunk.capacity {
            return None;
        }
        // SAFETY: the range was just checked to lie inside the mapped chunk.
        Some(unsafe { chunk.mapped_ptr.add(offset) }.cast_const())
    }

    /// Whether queued prologue uploads exceed the flush threshold.
    #[inline]
    #[must_use]
    pub const fn needs_heavy_prologue_flush(&self) -> bool {
        let limit = if self.active_render_pass.is_some() || self.pending_clear.is_some() {
            PROLOGUE_FLUSH_BYTES_IN_PASS
        } else {
            PROLOGUE_FLUSH_BYTES
        };
        self.prologue_bytes >= limit
    }

    /// Submit the active command buffer if its prologue uploads hold too much
    /// staging memory.
    pub fn flush_heavy_prologue(&mut self, device: &VulkanDevice) {
        if self.needs_heavy_prologue_flush() {
            let _ = self.flush_tagged(device, FlushRpCause::HeavyPrologue);
        }
    }

    /// Record a global barrier between two `(stages, access)` scopes around buffer copies.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording outside a render pass.
    unsafe fn buffer_memory_barrier(
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        (src_stages, src_access): (vk::PipelineStageFlags, vk::AccessFlags),
        (dst_stages, dst_access): (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: guaranteed by the caller.
        unsafe {
            device.device().cmd_pipeline_barrier(
                cmd,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        #[cfg(test)]
        note_recorded_barrier();
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_barrier_buf();
        }
    }

    /// Record `copies`, whose destination ranges are disjoint, in any order. Empty ones are
    /// skipped.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording outside a render pass, the ranges must be in bounds, and
    /// the buffers must stay alive until the submission retires.
    unsafe fn record_prologue_copies(
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        copies: &mut [PrologueCopy],
    ) {
        copies.sort_unstable_by_key(|u| (u.dst, u.src, u.dst_offset));
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for group in copies.chunk_by(|a, b| a.dst == b.dst && a.src == b.src) {
            regions.clear();
            let same_buf = group[0].src == group[0].dst;
            for u in group.iter().filter(|u| u.size > 0) {
                if let Some(last) = regions.last_mut() {
                    if last.src_offset + last.size == u.src_offset
                        && last.dst_offset + last.size == u.dst_offset
                    {
                        let merged_size = last.size + u.size;
                        let merged_overlaps = same_buf
                            && last.src_offset < last.dst_offset.saturating_add(merged_size)
                            && last.dst_offset < last.src_offset.saturating_add(merged_size);
                        if !merged_overlaps {
                            last.size = merged_size;
                            continue;
                        }
                    }
                }
                regions.push(vk::BufferCopy {
                    src_offset: u.src_offset,
                    dst_offset: u.dst_offset,
                    size: u.size,
                });
            }
            if regions.is_empty() {
                continue;
            }
            // SAFETY: guaranteed by the caller.
            unsafe {
                device
                    .device()
                    .cmd_copy_buffer(cmd, group[0].src, group[0].dst, &regions);
            }
        }
    }

    /// Record the queued image uploads into `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording outside a render pass, the regions must be in bounds, and the
    /// staging buffers and images must stay alive until the submission retires.
    unsafe fn record_prologue_images(&mut self, device: &VulkanDevice, cmd: vk::CommandBuffer) {
        let images = &mut self.prologue_images;
        images.commands.sort_by_key(|&(phase, _)| phase);
        let mut barriers = Vec::new();
        for commands in images.commands.chunk_by(|a, b| a.0 == b.0) {
            barriers.clear();
            let mut src_stages = vk::PipelineStageFlags::empty();
            let mut dst_stages = vk::PipelineStageFlags::empty();
            for (_, command) in commands {
                match command {
                    PrologueImageCommand::Barrier {
                        image,
                        range,
                        layouts,
                        access,
                        stages,
                    } => {
                        src_stages |= stages.0;
                        dst_stages |= stages.1;
                        barriers.push(
                            vk::ImageMemoryBarrier::default()
                                .src_access_mask(access.0)
                                .dst_access_mask(access.1)
                                .old_layout(layouts.0)
                                .new_layout(layouts.1)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(*image)
                                .subresource_range(*range),
                        );
                    }
                    PrologueImageCommand::Copy { src, dst, regions } => {
                        // SAFETY: guaranteed by the caller. The barrier of the phase before
                        // this one left the image in this layout.
                        unsafe {
                            device.device().cmd_copy_buffer_to_image(
                                cmd,
                                *src,
                                *dst,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &images.regions[regions.clone()],
                            );
                        }
                    }
                }
            }
            if barriers.is_empty() {
                continue;
            }
            // SAFETY: guaranteed by the caller.
            unsafe {
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
            #[cfg(test)]
            note_recorded_barrier();
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_tex();
            }
        }
        images.commands.clear();
        images.regions.clear();
    }

    /// Record all queued prologue uploads and copies into the prologue command buffer of
    /// slot `idx`, or return `None` if there are none.
    fn record_prologue(
        &mut self,
        device: &VulkanDevice,
        idx: usize,
    ) -> Result<Option<vk::CommandBuffer>, VulkanError> {
        self.prologue_bytes = 0;
        if self.prologue_dsts.len() <= 64 {
            for list in self.prologue_dsts.values_mut() {
                list.clear();
            }
        } else {
            self.prologue_dsts.clear();
        }
        self.prologue_tail = None;
        let follows_use = std::mem::take(&mut self.prologue_follows_use);
        let has_buffer_copies =
            !self.prologue_uploads.is_empty() || !self.prologue_copies.is_empty();
        if !has_buffer_copies && self.prologue_images.commands.is_empty() {
            return Ok(None);
        }
        #[cfg(test)]
        check_submit_failure(SubmitStep::RecordPrologue)?;
        let mut uploads = std::mem::take(&mut self.prologue_uploads);
        let mut copies = std::mem::take(&mut self.prologue_copies);

        let dev = device.device();
        let cmd = self.slots[idx].prologue;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: slot `idx` is not in flight, so neither is its prologue, and the
        // pool was created with RESET_COMMAND_BUFFER.
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(cmd, &begin_info)?;
            device.checkpoint(cmd, CheckpointKind::Prologue, 0);
        }
        let stages = buffer_pipeline_stages(device);
        let any_access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let transfer = |access| (vk::PipelineStageFlags::TRANSFER, access);
        // SAFETY: `cmd` is recording outside a render pass, whoever queued the copies kept
        // them in bounds, all uploads are carved to disjoint destinations, and all buffers
        // stay alive until this submission retires. When `self.queued.is_empty()` and there
        // are no GPU-source `copies`, every prior submission has already retired on its fence
        // and host writes to staging are ordered by Vulkan §6.9 without a pre-barrier.
        unsafe {
            self.record_prologue_images(device, cmd);
            if follows_use && (!self.queued.is_empty() || !copies.is_empty()) {
                Self::buffer_memory_barrier(
                    device,
                    cmd,
                    (stages, any_access),
                    transfer(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE),
                );
            }
            if !uploads.is_empty() {
                Self::record_prologue_copies(device, cmd, &mut uploads);
            }
            if !copies.is_empty() {
                if !uploads.is_empty() {
                    // Hoisted copies may read as well as overwrite what was uploaded.
                    Self::buffer_memory_barrier(
                        device,
                        cmd,
                        transfer(vk::AccessFlags::TRANSFER_WRITE),
                        transfer(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE),
                    );
                }
                Self::record_prologue_copies(device, cmd, &mut copies);
            }
            if has_buffer_copies {
                Self::buffer_memory_barrier(
                    device,
                    cmd,
                    transfer(vk::AccessFlags::TRANSFER_WRITE),
                    (stages, any_access),
                );
            }
            dev.end_command_buffer(cmd)?;
        }
        uploads.clear();
        copies.clear();
        self.prologue_uploads = uploads;
        self.prologue_copies = copies;
        Ok(Some(cmd))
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
        if self.pending_full_gfx_barrier {
            self.flush_pending_post_barriers(device, false);
            return Ok((idx, cmd, false));
        }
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
        self.pending_copy_src_ranges.clear();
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
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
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
            #[cfg(test)]
            note_recorded_barrier();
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
        let end = offset.saturating_add(len);
        if self.in_buffer_upload_batch {
            if self.pending_full_gfx_barrier {
                self.flush_pending_post_barriers(device, false);
            } else {
                self.flush_compute_post_barrier(device);
            }
            self.buffer_upload_stages |= stages;
            let overlaps = self.pending_upload_ranges.len() >= 256
                || self.pending_copy_src_ranges.len() >= 256
                || self
                    .pending_upload_ranges
                    .iter()
                    .any(|&(b, s, e)| b == dst && offset < e && s < end)
                || self
                    .pending_copy_src_ranges
                    .iter()
                    .any(|&(b, s, e)| b == dst && offset < e && s < end);
            if overlaps {
                let hazard_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    );
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                    device.device().cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[hazard_barrier],
                        &[],
                        &[],
                    );
                }
                #[cfg(test)]
                note_recorded_barrier();
                self.pending_upload_ranges.clear();
                self.pending_copy_src_ranges.clear();
            }
        } else {
            // Coalesce any pending compute post-barrier (and dynamic-rendering
            // inter-pass barrier when paired with it) directly with the upload
            // pre-barrier into ONE single `vkCmdPipelineBarrier`.
            let (pre_src, pre_dst, pre_dst_access) = if self.pending_full_gfx_barrier {
                self.pending_full_gfx_barrier = false;
                self.pending_compute_post_barrier = false;
                self.settle_inter_pass();
                (
                    stages
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            } else if self.pending_compute_post_barrier {
                self.pending_compute_post_barrier = false;
                let mut src = stages | vk::PipelineStageFlags::COMPUTE_SHADER;
                if self.pending_dr_post_barrier {
                    self.settle_inter_pass();
                    self.clear_unsynced_graphics_writes();
                    src |= vk::PipelineStageFlags::ALL_GRAPHICS;
                }
                (
                    src,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            } else {
                (
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                )
            };
            let pre_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(pre_dst_access);
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    pre_src,
                    pre_dst,
                    vk::DependencyFlags::empty(),
                    &[pre_barrier],
                    &[],
                    &[],
                );
            }
            #[cfg(test)]
            note_recorded_barrier();
            self.in_buffer_upload_batch = true;
            self.buffer_upload_stages = stages;
            self.pending_upload_ranges.clear();
            self.pending_copy_src_ranges.clear();
        }
        self.pending_upload_ranges.push((dst, offset, end));
        self.barrier_dirty.mark_dirty();
        Ok((idx, cmd))
    }

    /// Enter (or continue) a batched GPU buffer copy on the active command
    /// buffer, sharing the upload-batch `stages -> TRANSFER` pre-barrier and
    /// deferred `TRANSFER -> stages` post-barrier across back-to-back copies
    /// and uploads. Emits a lightweight `TRANSFER -> TRANSFER` barrier only
    /// when `src` overlaps a prior pending destination (RAW) or `dst` overlaps
    /// a prior pending destination/source (WAW/WAR).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning the command buffer fails.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_buffer_copy_in_batch(
        &mut self,
        device: &VulkanDevice,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        len: u64,
        stages: vk::PipelineStageFlags,
        rp_end_reason: u8,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        self.end_render_pass_reason(device, rp_end_reason);
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        let src_end = src_offset.saturating_add(len);
        let dst_end = dst_offset.saturating_add(len);
        if self.in_buffer_upload_batch {
            if self.pending_full_gfx_barrier {
                self.flush_pending_post_barriers(device, false);
            } else {
                self.flush_compute_post_barrier(device);
            }
            self.buffer_upload_stages |= stages;
            let overlaps = self.pending_upload_ranges.len() >= 256
                || self.pending_copy_src_ranges.len() >= 256
                || self.pending_upload_ranges.iter().any(|&(b, s, e)| {
                    (b == src && src_offset < e && s < src_end)
                        || (b == dst && dst_offset < e && s < dst_end)
                })
                || self
                    .pending_copy_src_ranges
                    .iter()
                    .any(|&(b, s, e)| b == dst && dst_offset < e && s < dst_end);
            if overlaps {
                let hazard_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    );
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                    device.device().cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[hazard_barrier],
                        &[],
                        &[],
                    );
                }
                #[cfg(test)]
                note_recorded_barrier();
                self.pending_upload_ranges.clear();
                self.pending_copy_src_ranges.clear();
            }
        } else {
            let (pre_src, pre_dst, pre_dst_access) = if self.pending_full_gfx_barrier {
                self.pending_full_gfx_barrier = false;
                self.pending_compute_post_barrier = false;
                self.settle_inter_pass();
                (
                    stages
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            } else if self.pending_compute_post_barrier {
                self.pending_compute_post_barrier = false;
                let mut src_st = stages | vk::PipelineStageFlags::COMPUTE_SHADER;
                if self.pending_dr_post_barrier {
                    self.settle_inter_pass();
                    self.clear_unsynced_graphics_writes();
                    src_st |= vk::PipelineStageFlags::ALL_GRAPHICS;
                }
                (
                    src_st,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            } else {
                (
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                )
            };
            let pre_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(pre_dst_access);
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    pre_src,
                    pre_dst,
                    vk::DependencyFlags::empty(),
                    &[pre_barrier],
                    &[],
                    &[],
                );
            }
            #[cfg(test)]
            note_recorded_barrier();
            self.in_buffer_upload_batch = true;
            self.buffer_upload_stages = stages;
            self.pending_upload_ranges.clear();
            self.pending_copy_src_ranges.clear();
        }
        self.pending_upload_ranges.push((dst, dst_offset, dst_end));
        self.pending_copy_src_ranges
            .push((src, src_offset, src_end));
        self.barrier_dirty.mark_dirty();
        Ok((idx, cmd))
    }

    /// Ensure there is an active recording command buffer and return
    /// `(slot_index, command_buffer)`, flushing any pending batched buffer
    /// upload post-barrier and compute post-barrier in one coalesced barrier
    /// first so all subsequent draws/transfers/computes observe the written data,
    /// and marking GPU work dirty for subsequent barriers.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning fails.
    pub fn ensure_recording(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let pair = self.ensure_recording_raw(device)?;
        self.flush_pending_post_barriers(device, false);
        self.barrier_dirty.mark_dirty();
        // The next render pass cannot tell what is about to be recorded.
        self.inter_pass.needs_full |= self.pending_dr_post_barrier;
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
        self.flush_pending_post_barriers(device, false);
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
        self.pending_copy_src_ranges.clear();
        self.buffer_upload_stages = vk::PipelineStageFlags::empty();
        self.pending_compute_post_barrier = false;
        self.settle_inter_pass();
        self.pending_full_gfx_barrier = false;
        Ok(pair)
    }

    /// Internal command-buffer acquisition that does not flush an active buffer
    /// upload batch.
    fn ensure_recording_raw(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        // The caller is about to record something.
        self.last_cmd_was_readback_copy = false;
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
        if let Some(checkpoints) = device.checkpoints() {
            // SAFETY: `cmd` just began recording.
            unsafe { checkpoints.begin_submission(cmd, self.current_submission_id) };
        }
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
        self.active_rp_queries = [None; 3];
        self.active_rp_query_mask = 0;
        device.set_in_render_pass_fast(false);
        self.last_continued_rp = None;
        self.bound_graphics_pipeline = None;
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_graphics_set_stamp_tag = 0;
        self.last_vk_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0.forget();
        self.bound_graphics_dyn = None;
        self.bound_vp_sc_key = None;
        self.bound_rast_key = None;
        self.bound_ds_key = None;
        self.bound_blend_key = None;
        self.bound_vertex_input_hash = None;
        self.bound_vertex_buffers.clear();
        self.bound_vb_stamp = (0, 0);
        self.bound_index_buffer = None;
        self.bound_compute_pipeline = None;
        self.bound_compute_layout = vk::PipelineLayout::null();
        self.bound_compute_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_compute_set_stamp_tag = 0;
        self.last_vk_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_push0.forget();
        self.barrier_dirty.clear_all();
        self.settle_inter_pass();
        self.inter_pass.emitted = InterPassEmitted::Nothing;
        if self.mirror_carry_backoff > 0 {
            self.mirror_carry_backoff -= 1;
            self.mirror_carry = false;
        } else {
            if self.mirror_carry {
                self.mirror_conflicts = self.mirror_conflicts.saturating_sub(1);
            }
            self.mirror_carry = true;
        }
        Ok((idx, cmd))
    }

    /// Returns `true` if the active command buffer has recorded GPU work since
    /// the last full barrier (clearing full, texture, and tiled barrier dirty flags).
    /// Returns `false` when no command buffer is open or no GPU writes occurred
    /// since the last full barrier, coalescing redundant back-to-back barriers.
    #[inline]
    pub const fn consume_full_barrier_needed(&mut self) -> bool {
        if self.active_slot.is_none() {
            return false;
        }
        let forced = self.pending_compute_post_barrier || self.in_buffer_upload_batch;
        self.barrier_dirty.consume_full(forced)
    }

    /// Returns `true` if the active command buffer has recorded GPU work since
    /// the last full or texture barrier. Non-tiled barriers clear both texture
    /// and tiled dirty flags; `BY_REGION` tiled barriers leave full and non-tiled
    /// texture barrier tracking intact while coalescing duplicate tiled barriers
    /// with no intervening GPU work.
    #[inline]
    pub const fn consume_tex_barrier_needed(&mut self, tiled: bool) -> bool {
        if self.active_slot.is_none() {
            return false;
        }
        let forced = self.pending_compute_post_barrier || self.in_buffer_upload_batch;
        self.barrier_dirty.consume_tex(tiled, forced)
    }

    /// Note a guest texture barrier. Nothing is recorded yet: with no render pass
    /// open, the next pass's `EXTERNAL -> 0` dependency, the next dispatch's
    /// pre-barrier, or the next transfer's own barrier already orders all prior
    /// writes. Inside a pass the barrier is recorded only if another draw follows
    /// in that same pass (`0 -> EXTERNAL` covers everything after it ends).
    pub const fn request_texture_barrier(&mut self, tiled: bool) {
        self.force_compute_barrier();
        let dirty = self.consume_tex_barrier_needed(tiled);
        if !self.pending_full_barrier_in_pass
            && (self.pending_clear.is_some() || (dirty && self.active_render_pass.is_some()))
        {
            self.pending_tex_barrier = match (tiled, self.pending_tex_barrier) {
                (true, PendingTexBarrier::None | PendingTexBarrier::Tiled) => {
                    PendingTexBarrier::Tiled
                }
                _ => PendingTexBarrier::Full,
            };
        }
    }

    /// Whether the open render pass can contain or follow a write that a later
    /// draw in the same pass reads: a sampled attachment (feedback loop), a
    /// graphics shader storage write (in this pass or an earlier unsynced
    /// pass), or transform feedback output. Without any of these there is
    /// nothing for a self-dependency or intra-pass barrier to order.
    #[must_use]
    pub fn open_pass_has_self_hazard(&self) -> bool {
        self.active_render_pass.is_some_and(|rp| {
            self.rp_shader_writes
                || self.rp_transform_feedback
                || self.gfx_shader_writes_unsynced
                || rp.base.rp_key.general_subpass_mask != 0
        })
    }

    /// Record that the draw just recorded may write storage buffers or images
    /// from a graphics shader stage.
    pub const fn note_graphics_shader_writes(&mut self) {
        self.rp_shader_writes = true;
        self.gfx_shader_writes_unsynced = true;
        self.cb_gfx_buffer_writes = true;
    }

    /// Record that the draw just recorded wrote buffers through transform feedback.
    pub(crate) const fn note_transform_feedback_writes(&mut self) {
        self.rp_transform_feedback = true;
        self.cb_gfx_buffer_writes = true;
    }

    /// Whether the open render pass recorded any transform-feedback writes.
    #[must_use]
    pub(crate) const fn has_rp_transform_feedback(&self) -> bool {
        self.rp_transform_feedback
    }

    /// End the open render pass if it holds back snapshots that a draw about to write
    /// buffers could change. Call before preparing the render pass of that draw.
    pub(crate) fn finish_snapshots_before_buffer_writes(&mut self, device: &VulkanDevice) {
        if !self.pending_readback_copies.is_empty() {
            self.end_render_pass_keep_mirrors(device, 8);
        }
    }

    /// Whether any deferred readback copies are queued waiting for the open render pass
    /// to end.
    #[inline]
    #[must_use]
    pub(crate) fn has_pending_readback_copies(&self) -> bool {
        !self.pending_readback_copies.is_empty()
    }

    /// Whether graphics shader writes still need a full barrier outside a render
    /// pass before vertex, index, indirect, or uniform reads can observe them.
    #[must_use]
    pub const fn has_unsynced_graphics_writes(&self) -> bool {
        self.gfx_shader_writes_unsynced
    }

    /// Record that a full barrier outside a render pass ordered all prior
    /// graphics shader writes.
    pub const fn clear_unsynced_graphics_writes(&mut self) {
        self.gfx_shader_writes_unsynced = false;
        self.full_barrier_after_pass = false;
    }

    /// Note a guest full barrier inside the open render pass, to be completed for
    /// later passes once this one ends (if graphics shaders wrote storage or
    /// transform feedback wrote buffers).
    pub const fn request_full_barrier_after_pass(&mut self) {
        self.full_barrier_after_pass |=
            self.gfx_shader_writes_unsynced || self.rp_transform_feedback;
    }

    /// Defer a full graphics barrier inside an open dynamic-rendering pass until
    /// another draw or clear actually continues this same pass. If the pass ends
    /// first, `close_render_pass` folds it into [`Self::defer_full_gfx_barrier`]
    /// without breaking and reopening the pass.
    pub const fn request_full_barrier_in_pass(&mut self) {
        self.pending_full_barrier_in_pass = true;
        self.pending_tex_barrier = PendingTexBarrier::None;
        self.request_full_barrier_after_pass();
    }

    /// Defer an outside-render-pass full graphics/compute/transfer memory barrier
    /// so consecutive `WaitForIdle` calls coalesce and fold into the next image
    /// transition, compute, upload, inter-pass, or submit barrier.
    pub const fn defer_full_gfx_barrier(&mut self) {
        self.clear_unsynced_graphics_writes();
        self.settle_inter_pass();
        self.pending_full_gfx_barrier = true;
    }

    /// Drop a requested texture barrier that a wider barrier just subsumed.
    pub const fn clear_pending_texture_barrier(&mut self) {
        self.pending_tex_barrier = PendingTexBarrier::None;
    }

    /// Record a texture barrier requested earlier in the open render pass, now
    /// that another draw or clear is about to be recorded in the same pass.
    /// Whether continuing the open render pass has to interrupt it for a requested
    /// barrier, because dynamic rendering does not allow any inside.
    #[must_use]
    pub(crate) fn tex_barrier_restarts_pass(&self) -> bool {
        (self.pending_full_barrier_in_pass
            || !matches!(self.pending_tex_barrier, PendingTexBarrier::None))
            && self.open_pass_has_self_hazard()
            && self
                .active_render_pass
                .is_some_and(|rp| rp.base.render_pass == vk::RenderPass::null())
    }

    /// The counters that have a query open in the current render pass.
    #[inline]
    #[must_use]
    pub(crate) const fn active_rp_query_mask(&self) -> u8 {
        self.active_rp_query_mask
    }

    /// Start a query that counts every draw until the end of the open render pass, or
    /// until it is ended by itself. Its slot must have been reset.
    ///
    /// # Panics
    ///
    /// Panics if no render pass is open.
    pub(crate) fn begin_rp_query(&mut self, device: &VulkanDevice, active: ActiveRpQuery) {
        self.end_active_rp_query(device, active.counter_type);
        let cmd = self
            .active_cmd_in_render_pass()
            .expect("counter queries start inside a render pass");
        let q = active.query;
        let flags = if q.precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        if q.indexed {
            if let Some(tf) = device.transform_feedback_loader() {
                // SAFETY: `cmd` is inside a render pass, and the slot was reset before it.
                unsafe { (tf.fp().cmd_begin_query_indexed_ext)(cmd, q.pool, q.slot, flags, 0) };
            }
        } else {
            // SAFETY: `cmd` is inside a render pass, and the slot was reset before it.
            unsafe { device.device().cmd_begin_query(cmd, q.pool, q.slot, flags) };
        }
        #[cfg(test)]
        note_rp_command(RpCommand::BeginQuery(active.counter_type));
        self.active_rp_queries[counter_index(active.counter_type)] = Some(active);
        self.active_rp_query_mask |= counter_bit(active.counter_type);
    }

    /// End the open query of `counter_type`, if there is one, without ending the render
    /// pass. Draws are not counted again until the next query starts.
    pub(crate) fn end_active_rp_query(&mut self, device: &VulkanDevice, counter_type: CounterType) {
        let Some(active) = self.active_rp_queries[counter_index(counter_type)].take() else {
            return;
        };
        self.active_rp_query_mask &= !counter_bit(counter_type);
        let Some(idx) = self.active_slot else {
            return;
        };
        let cmd = self.slots[idx].cmd;
        let q = active.query;
        if q.indexed {
            if let Some(tf) = device.transform_feedback_loader() {
                // SAFETY: `begin_rp_query` started the query in the pass that `cmd` is in.
                unsafe { (tf.fp().cmd_end_query_indexed_ext)(cmd, q.pool, q.slot, 0) };
            }
        } else {
            // SAFETY: `begin_rp_query` started the query in the pass that `cmd` is in.
            unsafe { device.device().cmd_end_query(cmd, q.pool, q.slot) };
            self.note_occ_query_ended(q.pool, q.slot);
        }
        #[cfg(test)]
        note_rp_command(RpCommand::EndQuery(counter_type));
    }

    /// End all queries that are open in the current render pass.
    pub(crate) fn end_all_active_rp_queries(&mut self, device: &VulkanDevice) {
        if self.active_rp_query_mask == 0 {
            return;
        }
        for counter_type in COUNTER_TYPES {
            self.end_active_rp_query(device, counter_type);
        }
    }

    /// Reset query slots, ending the open render pass since that is only allowed outside
    /// of one. Resets touch no buffers, so mirrors and a deferred clear can stay queued.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting a command buffer fails.
    pub(crate) fn record_query_resets(
        &mut self,
        device: &VulkanDevice,
        resets: &[ChunkReset],
    ) -> Result<(), VulkanError> {
        if self.active_render_pass.is_some() {
            self.end_render_pass_keep_mirrors(device, 6);
        }
        let (_, cmd) = self.ensure_recording_raw(device)?;
        for &(pool, first, count) in resets {
            // SAFETY: `cmd` is recording outside a render pass, and all earlier results in
            // the range were read.
            unsafe {
                device
                    .device()
                    .cmd_reset_query_pool(cmd, pool, first, count);
            }
            self.note_occ_chunk_reset(pool, first, count);
            #[cfg(test)]
            note_rp_command(RpCommand::ResetQueries);
        }
        Ok(())
    }

    fn flush_pending_full_barrier_in_pass(&mut self, device: &VulkanDevice) {
        self.pending_full_barrier_in_pass = false;
        self.pending_tex_barrier = PendingTexBarrier::None;
        if !self.open_pass_has_self_hazard() {
            return;
        }
        let Some(active) = self.active_render_pass else {
            return;
        };
        let Some(cmd) = self.active_cmd_in_render_pass() else {
            return;
        };
        if active.base.render_pass == vk::RenderPass::null() {
            self.end_all_active_rp_queries(device);
            self.bound_graphics_push0.forget();
            #[cfg(test)]
            note_rp_command(RpCommand::EndPass);
            // SAFETY: `cmd` is inside an active dynamic rendering pass started
            // by `begin_render_pass_target`; ending moves recording outside any
            // render pass so pending readbacks, occlusion query copies, and the
            // scoped barrier execute legally before reopening.
            unsafe {
                device.cmd_end_rendering(cmd);
            }
            // Clear `active_render_pass` while outside dynamic rendering so
            // `flush_pending_occ_copies` executes instead of deferring.
            self.active_render_pass = None;
            let had_occ = (!self.occ_pending_ranges.is_empty()
                || !self.occ_pending_reductions.is_empty())
                && self.occ_shadow_buf != vk::Buffer::null()
                && self.occ_pool != vk::QueryPool::null();
            let had_readback = !self.pending_readback_copies.is_empty();
            let had_readback_or_occ = had_readback || had_occ;
            if had_readback {
                self.record_readback_copies(device, true);
                self.barrier_dirty.mark_dirty();
            }
            self.flush_pending_occ_copies(device);
            self.last_cmd_was_readback_copy = false;
            let tf = device.transform_feedback_supported();
            let mut src_stages = vk::PipelineStageFlags::ALL_GRAPHICS;
            let mut dst_stages =
                vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::DRAW_INDIRECT;
            let mut src_access = vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
            let mut dst_access = vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::UNIFORM_READ
                | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                | vk::AccessFlags::INDEX_READ
                | vk::AccessFlags::INDIRECT_COMMAND_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
            if tf {
                src_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
                dst_stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
                src_access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT;
                dst_access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT;
            }
            if had_readback_or_occ {
                src_stages |=
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
                dst_stages |=
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
                src_access |= vk::AccessFlags::TRANSFER_WRITE;
                dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            }
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access);
            // SAFETY: `cmd` is recording outside any render pass; this scoped
            // barrier orders prior graphics/attachment/shader/XFB writes (and
            // drained readback/occlusion transfers when present) before
            // reopening with `STORE_OP_STORE` + `LOAD_OP_LOAD`.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                record_begin_rendering(device, cmd, &active, 0, None, false);
            }
            self.active_render_pass = Some(active);
            self.rp_shader_writes = false;
            self.rp_transform_feedback = false;
            self.clear_unsynced_graphics_writes();
            // That did not order the writes before later transfers and dispatches.
            self.inter_pass.needs_full = true;
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_all();
            }
        }
    }

    fn flush_pending_tex_barrier(&mut self, device: &VulkanDevice) {
        if self.pending_full_barrier_in_pass {
            self.flush_pending_full_barrier_in_pass(device);
            return;
        }
        let tiled = match self.pending_tex_barrier {
            PendingTexBarrier::None => return,
            PendingTexBarrier::Tiled => true,
            PendingTexBarrier::Full => false,
        };
        self.pending_tex_barrier = PendingTexBarrier::None;
        if !self.open_pass_has_self_hazard() {
            return;
        }
        let Some(active) = self.active_render_pass else {
            return;
        };
        let Some(cmd) = self.active_cmd_in_render_pass() else {
            return;
        };
        let mut barrier = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
        let mut src_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags::FRAGMENT_SHADER;
        let mut dst_stages = vk::PipelineStageFlags::FRAGMENT_SHADER
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
        let flags = if tiled {
            vk::DependencyFlags::BY_REGION
        } else {
            src_stages |= vk::PipelineStageFlags::VERTEX_SHADER;
            dst_stages |= vk::PipelineStageFlags::VERTEX_SHADER;
            vk::DependencyFlags::empty()
        };
        if active.base.render_pass == vk::RenderPass::null() {
            // Dynamic rendering without `VK_KHR_dynamic_rendering_local_read`
            // forbids `vkCmdPipelineBarrier` inside `vkCmdBeginRendering`
            // (`VUID-vkCmdPipelineBarrier-None-09553` / `07318` / `07891`).
            // End rendering, drain queued readbacks/occlusion copies, emit the
            // barrier outside rendering, and reopen immediately with
            // `LOAD_OP_LOAD`. Queries cannot span the two, and Set 0 push
            // descriptors must be forgotten across the dynamic rendering split.
            self.end_all_active_rp_queries(device);
            self.bound_graphics_push0.forget();
            // SAFETY: `cmd` is inside an active dynamic rendering pass started
            // by `begin_render_pass`; ending moves recording outside any render
            // pass so pending readbacks, occlusion query copies, and the
            // barrier execute legally before reopening with `LOAD_OP_LOAD`.
            #[cfg(test)]
            note_rp_command(RpCommand::EndPass);
            unsafe {
                device.cmd_end_rendering(cmd);
            }
            self.active_render_pass = None;
            let had_transfers = !self.pending_readback_copies.is_empty()
                || !self.occ_pending_ranges.is_empty()
                || !self.occ_pending_reductions.is_empty();
            if !self.pending_readback_copies.is_empty() {
                self.record_readback_copies(device, true);
                self.barrier_dirty.mark_dirty();
            }
            self.flush_pending_occ_copies(device);
            self.last_cmd_was_readback_copy = false;
            if had_transfers {
                src_stages |= vk::PipelineStageFlags::TRANSFER;
                barrier.src_access_mask |=
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            }
            // SAFETY: `cmd` is recording outside any render pass; this barrier
            // orders prior graphics/attachment writes as well as drained
            // readback/occlusion transfers before reopening with `LOAD_OP_LOAD`.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    flags,
                    &[barrier],
                    &[],
                    &[],
                );
                record_begin_rendering(device, cmd, &active, 0, None, false);
            }
            self.active_render_pass = Some(active);
        } else {
            // SAFETY: `cmd` is inside a legacy `VkRenderPass` whose subpass
            // self-dependency covers `ALL_GRAPHICS -> ALL_GRAPHICS` with these masks.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    flags,
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_barrier_tex();
        }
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
    /// so clears with no subsequent draws on the same attachments are never lost.
    #[allow(clippy::too_many_lines)]
    pub fn flush_pending_clear(&mut self, device: &VulkanDevice) {
        let Some(mut pc) = self.pending_clear.take() else {
            return;
        };
        self.update_idle_kick_eligible(device);
        if device.dynamic_rendering_supported()
            && pc.target.base.render_pass == vk::RenderPass::null()
        {
            let Ok((_, _)) = self.ensure_recording_raw(device) else {
                return;
            };
            pc.note_used(self.current_submission_id);
            let clear_mask = pc.target.base.rp_key.clear_mask;
            let color_count =
                usize::from(pc.target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
            let mut barriers: Vec<vk::ImageMemoryBarrier<'static>> =
                Vec::with_capacity(MAX_COLOR_ATTACHMENTS + 1);
            let mut touched: Vec<(
                vk::Image,
                vk::ImageLayout,
                ImageUseCell,
                vk::ImageAspectFlags,
            )> = Vec::with_capacity(MAX_COLOR_ATTACHMENTS + 1);
            let mut src_stages = vk::PipelineStageFlags::empty();
            let mut dst_stages = vk::PipelineStageFlags::empty();

            for i in 0..color_count {
                if (clear_mask & (1u16 << i)) == 0
                    || pc.target.base.rp_key.color_formats[i] == vk::Format::UNDEFINED
                    || pc.target.color_views[i] == vk::ImageView::null()
                {
                    continue;
                }
                let Some(ref cell) = pc.color_cells[i] else {
                    continue;
                };
                let cur = cell.get();
                let desired = if PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE {
                    cell.preferred_attachment_layout(vk::ImageAspectFlags::COLOR)
                } else {
                    vk::ImageLayout::GENERAL
                };
                pc.target.color_layouts[i] = desired;
                let img = pc.target.color_images[i];
                let old_layout = if pc.color_full_image[i] {
                    vk::ImageLayout::UNDEFINED
                } else {
                    cur
                };
                if (cur != desired || pc.color_full_image[i])
                    && img != vk::Image::null()
                    && !touched.iter().any(|(existing, ..)| *existing == img)
                {
                    let (s_st, s_acc) =
                        layout_stage_and_access(cur, vk::ImageAspectFlags::COLOR, true);
                    let (d_st, d_acc) =
                        layout_stage_and_access(desired, vk::ImageAspectFlags::COLOR, false);
                    let (levels, layers) = cell.backing_subresource_counts();
                    barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(s_acc)
                            .dst_access_mask(d_acc)
                            .old_layout(old_layout)
                            .new_layout(desired)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(img)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: levels,
                                base_array_layer: 0,
                                layer_count: layers,
                            }),
                    );
                    src_stages |= s_st;
                    dst_stages |= d_st;
                    touched.push((img, desired, cell.clone(), vk::ImageAspectFlags::COLOR));
                }
                if desired != vk::ImageLayout::GENERAL || !cell.is_pinned_general() {
                    self.track_optimal_rt(img, cell, vk::ImageAspectFlags::COLOR);
                }
            }

            let clear_d = (clear_mask & (1u16 << 8)) != 0;
            let clear_s = (clear_mask & (1u16 << 9)) != 0;
            if (clear_d || clear_s) && pc.target.ds_view != vk::ImageView::null() {
                if let Some(ref cell) = pc.ds_cell {
                    let cur = cell.get();
                    let aspect = pc.target.ds_aspect;
                    let desired = if PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE {
                        cell.preferred_attachment_layout(aspect)
                    } else {
                        vk::ImageLayout::GENERAL
                    };
                    pc.target.ds_layout = desired;
                    let all_aspects = (!aspect.contains(vk::ImageAspectFlags::DEPTH) || clear_d)
                        && (!aspect.contains(vk::ImageAspectFlags::STENCIL) || clear_s);
                    let full_discard = all_aspects && pc.ds_full_image;
                    let old_layout = if full_discard {
                        vk::ImageLayout::UNDEFINED
                    } else {
                        cur
                    };
                    let img = pc.target.ds_image;
                    if (cur != desired || full_discard)
                        && img != vk::Image::null()
                        && !touched.iter().any(|(existing, ..)| *existing == img)
                    {
                        let (s_st, s_acc) = layout_stage_and_access(cur, aspect, true);
                        let (d_st, d_acc) = layout_stage_and_access(desired, aspect, false);
                        let (levels, layers) = cell.backing_subresource_counts();
                        barriers.push(
                            vk::ImageMemoryBarrier::default()
                                .src_access_mask(s_acc)
                                .dst_access_mask(d_acc)
                                .old_layout(old_layout)
                                .new_layout(desired)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(img)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: aspect,
                                    base_mip_level: 0,
                                    level_count: levels,
                                    base_array_layer: 0,
                                    layer_count: layers,
                                }),
                        );
                        src_stages |= s_st;
                        dst_stages |= d_st;
                        touched.push((img, desired, cell.clone(), aspect));
                    }
                    if desired != vk::ImageLayout::GENERAL || !cell.is_pinned_general() {
                        self.track_optimal_rt(img, cell, aspect);
                    }
                }
            }

            let Ok((_, cmd)) = self.flush_barriers_with_images(
                device,
                src_stages,
                dst_stages,
                &barriers,
                Some((&pc.target, clear_mask)),
            ) else {
                return;
            };
            self.note_dr_pass_begun();
            if !barriers.is_empty() {
                for (_, layout, cell, _) in &touched {
                    cell.set(*layout);
                }
                self.bump_layout_transition_gen();
            }

            // SAFETY: `cmd` is recording outside any render pass; all cleared
            // attachments have been transitioned to their target layouts above.
            unsafe {
                record_begin_rendering(
                    device,
                    cmd,
                    &pc.target,
                    clear_mask,
                    Some(&pc.clear_values),
                    true,
                );
                device.cmd_end_rendering(cmd);
            }
            self.note_dr_pass_ended(&pc.target, clear_mask, self.gfx_shader_writes_unsynced);
            self.barrier_dirty.mark_dirty();
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_end();
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_fast_clear();
            }
            return;
        }

        let Ok(rp) = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), pc.target.base.rp_key)
        else {
            return;
        };
        let Ok((_, cmd)) = self.ensure_recording(device) else {
            return;
        };
        pc.note_used(self.current_submission_id);
        // Legacy `VkRenderPass` expects `initialLayout = GENERAL` for all attachments.
        if PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE {
            self.transition_legacy_rp_attachments_to_general(
                device,
                cmd,
                &pc.target,
                &pc.color_cells,
                pc.ds_cell.as_ref(),
            );
        }
        let (packed, count) = pc.pack_clear_values();
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(pc.target.base.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: pc.target.base.extent,
            })
            .clear_values(&packed[..count]);
        let dev = device.device();
        // SAFETY: `cmd` is recording outside a render pass; `rp` and `framebuffer` are live.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::RenderPass, 0);
            dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            dev.cmd_end_render_pass(cmd);
        }
        self.barrier_dirty.mark_dirty();
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_end();
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_fast_clear();
        }
    }

    /// Transition legacy `< 1.3` `VkRenderPass` attachments to `GENERAL` when
    /// `PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE` is enabled so `initialLayout = GENERAL`
    /// stays VUID-compliant on pre-1.3 GPUs.
    fn transition_legacy_rp_attachments_to_general(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        target: &RenderPassTarget,
        color_cells: &[Option<ImageUseCell>; MAX_COLOR_ATTACHMENTS],
        ds_cell: Option<&ImageUseCell>,
    ) {
        let mut barriers: Vec<vk::ImageMemoryBarrier<'static>> = Vec::new();
        let mut touched: Vec<ImageUseCell> = Vec::new();
        let mut src_stages = vk::PipelineStageFlags::empty();
        let mut dst_stages = vk::PipelineStageFlags::empty();
        let color_count = usize::from(target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        for i in 0..color_count {
            let img = target.color_images[i];
            if img == vk::Image::null() {
                continue;
            }
            if let Some(ref cell) = color_cells[i] {
                let cur = cell.get();
                if cur != vk::ImageLayout::GENERAL && !barriers.iter().any(|b| b.image == img) {
                    let (s_st, s_acc) =
                        layout_stage_and_access(cur, vk::ImageAspectFlags::COLOR, true);
                    let (d_st, d_acc) = layout_stage_and_access(
                        vk::ImageLayout::GENERAL,
                        vk::ImageAspectFlags::COLOR,
                        false,
                    );
                    let (levels, layers) = cell.backing_subresource_counts();
                    barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(s_acc)
                            .dst_access_mask(d_acc)
                            .old_layout(cur)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(img)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: levels,
                                base_array_layer: 0,
                                layer_count: layers,
                            }),
                    );
                    src_stages |= s_st;
                    dst_stages |= d_st;
                    touched.push(cell.clone());
                }
            }
        }
        if target.ds_image != vk::Image::null() {
            if let Some(cell) = ds_cell {
                let cur = cell.get();
                if cur != vk::ImageLayout::GENERAL
                    && !barriers.iter().any(|b| b.image == target.ds_image)
                {
                    let (s_st, s_acc) = layout_stage_and_access(cur, target.ds_aspect, true);
                    let (d_st, d_acc) =
                        layout_stage_and_access(vk::ImageLayout::GENERAL, target.ds_aspect, false);
                    let (levels, layers) = cell.backing_subresource_counts();
                    barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(s_acc)
                            .dst_access_mask(d_acc)
                            .old_layout(cur)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(target.ds_image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: target.ds_aspect,
                                base_mip_level: 0,
                                level_count: levels,
                                base_array_layer: 0,
                                layer_count: layers,
                            }),
                    );
                    src_stages |= s_st;
                    dst_stages |= d_st;
                    touched.push(cell.clone());
                }
            }
        }
        if !barriers.is_empty() {
            // SAFETY: `cmd` is recording outside any render pass.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Barrier, 0);
                device.device().cmd_pipeline_barrier(
                    cmd,
                    src_stages,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
            for cell in touched {
                cell.set(vk::ImageLayout::GENERAL);
            }
            self.bump_layout_transition_gen();
        }
    }

    /// Queue a full-target color or depth/stencil clear for `LOAD_OP_CLEAR`
    /// coalescing when no render pass is currently open on `target`.
    ///
    /// Returns `true` if the clear was queued/coalesced (caller does NOT need to
    /// emit `vkCmdClearAttachments`), or `false` if a render pass is already open
    /// on the same attachments (caller should emit `vkCmdClearAttachments`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_render_pass_clear(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
        color_cells: [Option<ImageUseCell>; MAX_COLOR_ATTACHMENTS],
        color_full_image: [bool; MAX_COLOR_ATTACHMENTS],
        ds_cell: Option<ImageUseCell>,
        ds_full_image: bool,
        clear_bit_mask: u16,
        color_slot: Option<(usize, vk::ClearValue)>,
        ds_clear: Option<(bool, f32, bool, u32)>,
    ) -> bool {
        if self.pending_conditional_render.is_some() || clear_bit_mask == 0 {
            return false;
        }
        if let Some(active) = self.active_render_pass {
            if active.is_same_attachments(target) {
                return false;
            }
            self.end_render_pass_keep_mirrors(device, 0);
        }
        let use_dr = device.dynamic_rendering_supported() && is_dynamic_rendering_target(target);
        if use_dr {
            if let Some(pc) = self.pending_clear.as_mut() {
                if pc.try_merge_dr(
                    target,
                    &color_cells,
                    color_full_image,
                    ds_cell.as_ref(),
                    ds_full_image,
                    clear_bit_mask,
                    color_slot,
                    ds_clear,
                ) {
                    pc.note_used(self.current_submission_id);
                    return true;
                }
            }
            self.flush_pending_clear(device);
            let mut fresh = PendingRenderPassClear::new_dr_empty(target);
            if fresh.try_merge_dr(
                target,
                &color_cells,
                color_full_image,
                ds_cell.as_ref(),
                ds_full_image,
                clear_bit_mask,
                color_slot,
                ds_clear,
            ) {
                fresh.note_used(self.current_submission_id);
                self.pending_clear = Some(fresh);
                self.update_idle_kick_eligible(device);
                return true;
            }
            return false;
        }
        let can_coalesce = self
            .pending_clear
            .as_ref()
            .is_some_and(|pc| pc.target.is_same_attachments(target));
        if !can_coalesce {
            self.flush_pending_clear(device);
            let mut normalized_target = *target;
            normalized_target.base.rp_key = target.base.rp_key.compatible_key();
            self.pending_clear = Some(PendingRenderPassClear {
                target: normalized_target,
                clear_values: [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1],
                color_cells,
                color_full_image,
                ds_cell,
                ds_full_image,
            });
            self.update_idle_kick_eligible(device);
        }
        if let Some(pc) = self.pending_clear.as_mut() {
            pc.note_used(self.current_submission_id);
            pc.target.base.rp_key.clear_mask |= clear_bit_mask;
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

    /// Record a diagnostic cause for the next `end_render_pass_reason(9)` (`fls`).
    #[inline]
    pub(crate) const fn set_pending_fls_cause(&mut self, cause: FlushRpCause) {
        self.pending_fls_cause = Some(cause);
    }

    /// End the open render pass with reason `9` (`fls`) attributed to `cause`.
    #[inline]
    pub(crate) fn end_render_pass_flush(&mut self, device: &VulkanDevice, cause: FlushRpCause) {
        self.pending_fls_cause = Some(cause);
        self.end_render_pass_reason(device, 9);
    }

    /// Reason-tagged variant of [`Self::end_render_pass`]
    /// (`0=rt, 1=buf, 2=cond, 3=comp, 4=batched, 5=mirror, 6=query, 7=tex_up, 8=buf_cp, 9=flush, 10=other`).
    pub fn end_render_pass_reason(&mut self, device: &VulkanDevice, reason: u8) {
        let had_open_rp = self.active_render_pass.is_some();
        let fls_cause = self.pending_fls_cause.take();
        if had_open_rp && reason == 9 && diag_rpe_fls_enabled() {
            let cause = fls_cause.unwrap_or(FlushRpCause::Untagged);
            RPE_FLS_CAUSES[cause as usize].fetch_add(1, AtomicOrdering::Relaxed);
        }
        self.close_render_pass(device, reason);
        let is_bda_drain = self.raw_mirrors_queued
            || device.has_bda_deferred_mirrors_fast()
            || device.ubo_inline_mirror_gen() != 0;
        if !had_open_rp && reason == 5 && self.mirrors_carried && self.mirror_carry && !is_bda_drain
        {
            // Something needed the canonical buffer for a non-BDA `Bindings`
            // consumer after mirrors were carried past an earlier pass: stop
            // carrying mirrors in this command buffer and retry soon with a
            // short capped back-off. BDA drains (`MirrorExposure::Raw` /
            // `RawAfterInvalidate`) never disable `mirror_carry` so non-BDA
            // `Bindings` uploads keep using fast staging mirrors.
            self.mirror_carry = false;
            self.mirror_conflicts = (self.mirror_conflicts + 1).min(MAX_MIRROR_BACKOFF_SHIFT);
            self.mirror_carry_backoff = 1u32 << self.mirror_conflicts;
        }
        self.drain_deferred_mirrors(device);
    }

    /// Whether mirrors may currently be carried past render-pass ends.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn is_mirror_carry_enabled(&self) -> bool {
        self.mirror_carry
    }

    /// End the open render pass (if any) ahead of work that resolves guest
    /// buffers through their staging mirrors or does not touch them at all, so
    /// pending mirror copies can stay queued. Any later consumer of a canonical
    /// buffer drains them through [`Self::end_render_pass_reason`].
    pub fn end_render_pass_keep_mirrors(&mut self, device: &VulkanDevice, reason: u8) {
        self.close_render_pass(device, reason);
        if self.mirror_carry && !self.non_carry_mirrors_queued {
            self.mirrors_carried |= !self.deferred_mirror_copies.is_empty();
        } else {
            self.drain_deferred_mirrors(device);
        }
    }

    /// Execute a deferred clear and end the open render pass, leaving mirror
    /// copies queued.
    fn close_render_pass(&mut self, device: &VulkanDevice, reason: u8) {
        if self.pending_clear.is_some() {
            self.flush_pending_clear(device);
        }
        // Inter-pass synchronization orders everything a requested texture barrier would
        // have. That includes reads through descriptor arrays and addresses, whose passes
        // always wait for everything.
        self.pending_tex_barrier = PendingTexBarrier::None;
        self.pending_full_barrier_in_pass = false;
        let wrote_memory = self.rp_shader_writes
            || self.rp_transform_feedback
            || self.gfx_shader_writes_unsynced
            || self.full_barrier_after_pass;
        self.rp_shader_writes = false;
        self.rp_transform_feedback = false;
        self.last_continued_rp = None;
        if let Some(active) = self.active_render_pass.take() {
            // Queries have to end in the render pass that they started in.
            self.end_all_active_rp_queries(device);
            device.set_in_render_pass_fast(false);
            #[cfg(test)]
            ENDED_PASSES.with(|c| c.set(c.get() + 1));
            self.update_idle_kick_eligible(device);
            self.bound_graphics_push0.forget();
            if let Some(idx) = self.active_slot {
                let cmd = self.slots[idx].cmd;
                #[cfg(test)]
                note_rp_command(RpCommand::EndPass);
                if active.base.render_pass == vk::RenderPass::null() {
                    // Dynamic rendering: MUST call `cmd_end_rendering` FIRST —
                    // emitting a non-`BY_REGION` barrier inside `vkCmdBeginRendering`
                    // violates `VUID-vkCmdPipelineBarrier-dependencyFlags-07891`
                    // and `VUID-vkCmdPipelineBarrier-None-09553`.
                    // SAFETY: `cmd` has an active dynamic rendering pass started
                    // by `begin_render_pass`.
                    unsafe { device.cmd_end_rendering(cmd) };
                    self.note_dr_pass_ended(&active, ALL_ATTACHMENTS, wrote_memory);
                } else {
                    if active.base.rp_key.general_subpass_mask != 0 {
                        // Order prior fragment shader reads of feedback-loop attachments
                        // before `vkCmdEndRenderPass` executes `STORE_OP_STORE` (prevents
                        // `SYNC-HAZARD-WRITE-AFTER-READ` on depth/color attachments).
                        // SAFETY: `cmd` is inside subpass 0 whose `dep_self` covers
                        // `ALL_GRAPHICS -> ALL_GRAPHICS` with `DependencyFlags::empty()`.
                        unsafe {
                            device.checkpoint(cmd, CheckpointKind::Barrier, 0);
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
                }
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_rp_end();
                    ryujinx_common::performance_counter::perf_prof::record_vk_rpe_reason(reason);
                }
                if self.full_barrier_after_pass {
                    if active.base.render_pass == vk::RenderPass::null() {
                        // `pending_dr_post_barrier` was just set above and already covers
                        // all graphics/attachment/shader/transform-feedback writes cleanly.
                        self.full_barrier_after_pass = false;
                    } else {
                        self.defer_full_gfx_barrier();
                    }
                }
            }
        }
        // Before the mirrors, whose data is newer than the snapshots.
        if !self.pending_readback_copies.is_empty() {
            self.record_readback_copies(device, true);
            self.barrier_dirty.mark_dirty();
        }
        self.flush_pending_occ_copies(device);
    }

    /// Copy every queued mirror into its canonical `VkBuffer` in one transfer
    /// batch and start a new mirror epoch. Must run outside a render pass.
    fn drain_deferred_mirrors(&mut self, device: &VulkanDevice) {
        self.mirrors_carried = false;
        self.raw_mirrors_queued = false;
        self.non_carry_mirrors_queued = false;
        if self.deferred_mirror_copies.is_empty() {
            return;
        }
        let mut copies = std::mem::take(&mut self.deferred_mirror_copies);
        // A stable sort groups copies by destination while keeping write order, so
        // later writes can carve superseded bytes out of earlier ones. The copies
        // left per buffer are disjoint and need no barriers between them.
        copies.sort_by_key(|&(dst, _)| dst);
        let stages = buffer_pipeline_stages(device);
        let dev = device.device();
        let mut segments: Vec<MirrorSlice> = Vec::new();
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for group in copies.chunk_by(|a, b| a.0 == b.0) {
            segments.clear();
            for &(_, slice) in group {
                insert_mirror_segment(&mut segments, slice);
            }
            let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
                continue;
            };
            let dst = group[0].0;
            let start = first.offset as u64;
            let len = (last.offset + last.len) as u64 - start;
            let Ok((_, cmd)) = self.begin_buffer_upload_in_batch(device, dst, start, len, stages)
            else {
                continue;
            };
            for run in segments.chunk_by(|a, b| a.stg_buf == b.stg_buf) {
                regions.clear();
                regions.extend(run.iter().map(|seg| {
                    vk::BufferCopy::default()
                        .src_offset(seg.stg_off)
                        .dst_offset(seg.offset as u64)
                        .size(seg.len as u64)
                }));
                // SAFETY: `cmd` is recording outside a render pass with the batch
                // pre-barrier emitted, `regions` are disjoint and non-empty, and
                // the staging chunk stays alive until this submission retires.
                unsafe {
                    device.checkpoint(cmd, CheckpointKind::Copy, 0);
                    dev.cmd_copy_buffer(cmd, run[0].stg_buf, dst, &regions);
                }
            }
        }
        copies.clear();
        self.deferred_mirror_copies = copies;
        device.bump_mirror_epoch();
        device.set_has_deferred_mirrors(false);
        device.set_has_bda_deferred_mirrors(false);
        device.clear_ubo_inline_mirrors();
    }

    /// Whether a Vulkan render pass is currently open on the active command buffer.
    #[inline]
    #[must_use]
    pub const fn has_active_render_pass(&self) -> bool {
        self.active_render_pass.is_some()
    }

    /// Copy `data` into a staging slice WITHOUT closing the open render pass (or
    /// recording any barrier), queueing a deferred `vkCmdCopyBuffer` back to `dst`
    /// at `dst_offset`. Accepts up to 1 MiB inside a render pass and, while
    /// mirrors are being carried across passes, up to 64 KiB outside one.
    ///
    /// The slice keeps `dst_offset`'s position within a 256-byte block, so any
    /// binding offset that is aligned in `dst` is equally aligned in staging.
    ///
    /// Returns `Some((sub_id, staging_buf, staging_off, staging_ptr, mirror_epoch))` on success.
    pub(crate) fn try_alloc_mirror_upload(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
        exposure: MirrorExposure,
        no_carry: bool,
    ) -> Option<(u64, vk::Buffer, u64, *const u8, u64)> {
        if self.active_slot.is_none() || data.is_empty() || data.len() > self.max_mirror_len() {
            return None;
        }
        let offset = usize::try_from(dst_offset).ok()?;
        let pad = offset & 255;
        let (stg_buf, stg_base, base_ptr) =
            self.alloc_staging(device, data.len() + pad, 256).ok()??;
        let stg_off = stg_base + pad as u64;
        // SAFETY: `alloc_staging` guarantees `base_ptr` is valid and non-aliasing
        // for `pad + data.len()` bytes.
        let dst_ptr = unsafe {
            let ptr = base_ptr.add(pad);
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            ptr
        };
        self.deferred_mirror_copies.push((
            dst,
            MirrorSlice {
                offset,
                len: data.len(),
                stg_buf,
                stg_off,
            },
        ));
        self.note_mirrors_queued(device, exposure, no_carry);
        Some((
            self.current_submission_id,
            stg_buf,
            stg_off,
            dst_ptr.cast_const(),
            device.mirror_epoch_fast(),
        ))
    }

    /// Fill a staging mirror slice with repeated little-endian `value` WITHOUT
    /// closing the open render pass (or recording any barrier), queueing a
    /// deferred `vkCmdCopyBuffer` back to `dst` at `dst_offset`.
    ///
    /// Returns `Some((sub_id, staging_buf, staging_off, staging_ptr, mirror_epoch))` on success.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_alloc_mirror_fill(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        dst_offset: u64,
        len: usize,
        value: u32,
        exposure: MirrorExposure,
        no_carry: bool,
    ) -> Option<(u64, vk::Buffer, u64, *const u8, u64)> {
        if self.active_slot.is_none() || len == 0 || len > self.max_mirror_len() {
            return None;
        }
        let offset = usize::try_from(dst_offset).ok()?;
        let pad = offset & 255;
        let (stg_buf, stg_base, base_ptr) = self.alloc_staging(device, len + pad, 256).ok()??;
        let stg_off = stg_base + pad as u64;
        let bytes = value.to_le_bytes();
        // SAFETY: `alloc_staging` guarantees `base_ptr` is valid and writable
        // for `pad + len` bytes.
        let dst_ptr = unsafe {
            let ptr = base_ptr.add(pad);
            let words = len / 4;
            #[allow(clippy::cast_ptr_alignment)]
            let wptr = ptr.cast::<u32>();
            let le_word = value.to_le();
            for i in 0..words {
                wptr.add(i).write_unaligned(le_word);
            }
            let rem_off = words * 4;
            for (i, &byte) in bytes.iter().take(len - rem_off).enumerate() {
                ptr.add(rem_off + i).write(byte);
            }
            ptr
        };
        self.deferred_mirror_copies.push((
            dst,
            MirrorSlice {
                offset,
                len,
                stg_buf,
                stg_off,
            },
        ));
        self.note_mirrors_queued(device, exposure, no_carry);
        Some((
            self.current_submission_id,
            stg_buf,
            stg_off,
            dst_ptr.cast_const(),
            device.mirror_epoch_fast(),
        ))
    }

    /// Like [`Self::try_alloc_mirror_upload`], for several disjoint `(offset, bytes)` spans
    /// of `dst`, which share one staging slice.
    ///
    /// Returns the submission, the mirror of each span and the mirror epoch, or `None`
    /// without queueing anything if any of the spans cannot be mirrored: writing that one
    /// to `dst` itself writes back all mirrors in any case.
    pub(crate) fn try_alloc_mirror_uploads(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        spans: &[(usize, &[u8])],
        exposure: MirrorExposure,
        no_carry: bool,
    ) -> Option<(u64, Vec<MirrorSlice>, u64)> {
        let max_len = self.max_mirror_len();
        if self.active_slot.is_none() || spans.iter().any(|(_, data)| data.len() > max_len) {
            return None;
        }
        let mirrors = self.alloc_staging_spans(device, spans)?;
        self.deferred_mirror_copies
            .extend(mirrors.iter().map(|&mirror| (dst, mirror)));
        self.note_mirrors_queued(device, exposure, no_carry);
        Some((
            self.current_submission_id,
            mirrors,
            device.mirror_epoch_fast(),
        ))
    }

    /// Largest buffer update that may be mirrored into staging right now.
    const fn max_mirror_len(&self) -> usize {
        if self.active_render_pass.is_some() {
            1_048_576
        } else if self.mirror_carry {
            MAX_CARRIED_MIRROR_BYTES
        } else {
            0
        }
    }

    /// Note that mirrors of a buffer with `exposure` were just queued.
    fn note_mirrors_queued(
        &mut self,
        device: &VulkanDevice,
        exposure: MirrorExposure,
        no_carry: bool,
    ) {
        self.mirrors_carried |= self.active_render_pass.is_none();
        self.non_carry_mirrors_queued |= no_carry;
        device.set_has_deferred_mirrors(true);
        match exposure {
            MirrorExposure::Bindings => {}
            MirrorExposure::Raw => {
                self.raw_mirrors_queued = true;
                device.set_has_bda_deferred_mirrors(true);
            }
            MirrorExposure::RawAfterInvalidate => {
                self.raw_mirrors_queued = true;
                device.note_ubo_inline_mirror();
            }
        }
    }

    /// Copy the `(offset, bytes)` spans of a buffer into one staging slice, and return where
    /// each of them is. Same requirements as for [`Self::alloc_staging`].
    ///
    /// Each span keeps its position within a 256-byte block, as in
    /// [`Self::try_alloc_mirror_upload`]. Returns `None` if they are too large for that.
    pub(crate) fn alloc_staging_spans(
        &mut self,
        device: &VulkanDevice,
        spans: &[(usize, &[u8])],
    ) -> Option<Vec<MirrorSlice>> {
        let mut len = 0usize;
        let mut starts = Vec::with_capacity(spans.len());
        for &(offset, data) in spans {
            let start = len + (offset.wrapping_sub(len) & 255);
            starts.push(start);
            len = start + data.len();
        }
        let (stg_buf, stg_base, base_ptr) = self.alloc_staging(device, len, 256).ok()??;
        let slices = spans.iter().zip(starts).map(|(&(offset, data), start)| {
            // SAFETY: `alloc_staging` guarantees that `base_ptr` is valid and non-aliasing for
            // `len` bytes, which has room for every span at its start.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), base_ptr.add(start), data.len());
            }
            MirrorSlice {
                offset,
                len: data.len(),
                stg_buf,
                stg_off: stg_base + start as u64,
            }
        });
        Some(slices.collect())
    }

    /// Allocate a 256-byte-aligned staging slice for a read-only composite mid-pass
    /// buffer view WITHOUT queueing a deferred copy back to any canonical buffer
    /// (used when compositing a full UBO/VB/IB binding over partial mid-pass mirrors).
    pub fn try_alloc_staging_readonly(
        &mut self,
        device: &VulkanDevice,
        len: usize,
    ) -> Option<(vk::Buffer, u64, *mut u8)> {
        if self.active_slot.is_none()
            || (self.active_render_pass.is_none() && !self.mirror_carry)
            || len == 0
            || len > 262_144
        {
            return None;
        }
        self.alloc_staging(device, len, 256).ok()?
    }

    /// Begin a legacy render pass matching `target` if not already active; if a
    /// different render pass or set of attachments is currently open, ends it first.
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
        let wrapped = RenderPassTarget::from_legacy(target);
        self.begin_render_pass_target(device, &wrapped)
    }

    /// Continue the already-verified open render pass directly without
    /// re-checking attachment equality or layout compatibility (caller already
    /// proved [`Self::can_continue_active_render_pass`] with no intervening
    /// layout barriers).
    #[inline]
    pub(crate) fn continue_active_render_pass_fast(
        &mut self,
        device: &VulkanDevice,
    ) -> Option<(usize, vk::CommandBuffer)> {
        self.active_render_pass?;
        let idx = self.active_slot?;
        self.flush_pending_tex_barrier(device);
        Some((idx, self.slots[idx].cmd))
    }

    /// Begin a render pass (dynamic rendering or legacy `VkRenderPass`) matching
    /// `target` if not already active; if a different render pass or set of
    /// attachments is currently open, ends it first.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting a command buffer fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal active-slot invariant is violated.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn begin_render_pass_target(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        if let Some(active) = self.active_render_pass {
            if active.is_same_attachments(target)
                && active.is_layout_compatible(target)
                && target.base.rp_key.clear_mask == 0
            {
                if let Some(idx) = self.active_slot {
                    self.flush_pending_tex_barrier(device);
                    return Ok((idx, self.slots[idx].cmd));
                }
            }
        }

        let use_dr = device.dynamic_rendering_supported()
            && target.base.render_pass == vk::RenderPass::null();

        // Fuse a matching (or dynamic-rendering subset) deferred `LOAD_OP_CLEAR`
        // directly into this render pass begin (zero extra render pass, full
        // Intel Gen12 HiZ / CCS_E fast-clear).
        let fusion_plan = if self.pending_conditional_render.is_none() {
            self.pending_clear
                .as_ref()
                .and_then(|pc| pc.plan_fusion(target))
        } else {
            None
        };
        if let Some(plan) = fusion_plan {
            let pc = self.pending_clear.take().expect("checked above");
            device.set_has_pending_clear_fast(false);
            let mut combined_key = target.base.rp_key;
            combined_key.clear_mask |= plan.clear_mask;
            let (idx, cmd) = self.ensure_recording_raw(device)?;
            pc.note_used(self.current_submission_id);
            if use_dr {
                self.flush_post_barriers_before_pass(device, target);
            } else {
                self.flush_pending_post_barriers(device, false);
            }
            self.barrier_dirty.mark_dirty();
            let combined_rp = if use_dr {
                // SAFETY: `cmd` is recording outside any render pass; all target
                // attachments were transitioned to `target.color_layouts` /
                // `target.ds_layout` before `begin_render_pass_target`.
                unsafe {
                    record_begin_rendering(
                        device,
                        cmd,
                        target,
                        combined_key.clear_mask,
                        Some(&plan.clear_values),
                        false,
                    );
                }
                vk::RenderPass::null()
            } else {
                let rp = device
                    .rp_cache()
                    .get_or_create_render_pass(device.device(), combined_key)?;
                let (packed, count) = pc.pack_clear_values();
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(target.base.framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: target.base.extent,
                    })
                    .clear_values(&packed[..count]);
                // SAFETY: `cmd` is recording outside a render pass; `rp` and
                // `target.base.framebuffer` are cached, compatible, and live for this submission.
                unsafe {
                    device.checkpoint(cmd, CheckpointKind::RenderPass, 0);
                    device.device().cmd_begin_render_pass(
                        cmd,
                        &rp_begin,
                        vk::SubpassContents::INLINE,
                    );
                }
                rp
            };
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_fast_clear();
            }
            self.last_continued_rp = None;
            self.active_render_pass = Some(RenderPassTarget {
                base: ActiveRenderPass {
                    render_pass: combined_rp,
                    rp_key: combined_key,
                    ..target.base
                },
                ..*target
            });
            device.set_in_render_pass_fast(true);
            self.update_idle_kick_eligible(device);
            self.rp_shader_writes = false;
            self.barrier_dirty.mark_dirty();
            // Nothing in this pass reads what was just cleared, and the inter-pass
            // barrier / subpass `EXTERNAL -> 0` dependency orders all earlier writes.
            self.pending_tex_barrier = PendingTexBarrier::None;
            self.pending_full_barrier_in_pass = false;
            return Ok((idx, cmd));
        }

        self.end_render_pass_keep_mirrors(device, 0);
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        if use_dr {
            self.flush_post_barriers_before_pass(device, target);
        } else {
            self.flush_pending_post_barriers(device, false);
        }
        self.barrier_dirty.mark_dirty();
        if use_dr {
            // SAFETY: `cmd` is recording outside any render pass; all target
            // attachments are live and in their required layouts.
            unsafe {
                record_begin_rendering(device, cmd, target, 0, None, false);
            }
        } else {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(target.base.render_pass)
                .framebuffer(target.base.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: target.base.extent,
                });
            // SAFETY: `cmd` is recording outside a render pass; render pass and
            // framebuffer are cached and live for this submission.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::RenderPass, 0);
                device
                    .device()
                    .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            }
        }
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
        }
        self.last_continued_rp = None;
        self.active_render_pass = Some(*target);
        device.set_in_render_pass_fast(true);
        self.update_idle_kick_eligible(device);
        Ok((idx, cmd))
    }

    /// Update the cached present/frame counter used for frame-aged persistent
    /// descriptor cold sweeps.
    #[inline]
    pub(crate) const fn set_frame_number(&mut self, frame: u32) {
        self.current_frame = frame;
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

    /// Fast path for [`Self::note_command`] when an active render pass is
    /// already guaranteed (called from `try_execute_draw_fast`).
    ///
    /// Increments `cmd_count` and marks `barrier_dirty`, returning immediately
    /// when `(count & 31) != 0 && count < MAX_COMMANDS_IN_RENDER_PASS && self.strict_flush_pending.is_none()`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if an auto-flush fails.
    #[inline]
    pub fn note_draw_in_pass_fast(&mut self, device: &VulkanDevice) -> Result<(), VulkanError> {
        self.barrier_dirty.mark_dirty();
        self.last_cmd_was_readback_copy = false;
        let Some(idx) = self.active_slot else {
            return Ok(());
        };
        let count = self.slots[idx].cmd_count + 1;
        self.slots[idx].cmd_count = count;
        if (count & 31) != 0
            && count < MAX_COMMANDS_IN_RENDER_PASS
            && self.strict_flush_pending.is_none()
        {
            if count == self.guest_stall_kick_min_cmds() {
                self.update_idle_kick_eligible(device);
            }
            return Ok(());
        }
        let uab_reserved = self.slots[idx].uab_reserved_descriptors;
        let uab_over_cap = uab_reserved >= 65_536
            && uab_reserved
                >= (device.max_uab_descriptors_in_all_pools().saturating_mul(3) / 4).max(65_536);
        if count.trailing_zeros() >= 5
            && has_pending_readback_snapshots()
            && device.timeline_semaphore() == vk::Semaphore::null()
        {
            let _ = self.reclaim(device, false);
        }
        let is_urgent = device.urgent_sync_sub_fast() >= self.current_submission_id;
        let should_flush = is_urgent
            || self.strict_flush_pending.is_some_and(|sync| {
                sync.allow_mid_pass_split
                    && (count.saturating_sub(sync.cmd_count) >= sync.max_cmds
                        || (count.trailing_zeros() >= 3
                            && !self.has_ring_pressure_micro_cb(device, count)
                            && sync.since.elapsed() >= sync.max_time))
            })
            || count >= MAX_COMMANDS_IN_RENDER_PASS
            || uab_over_cap
            || self.early_kick(device, count);
        if should_flush {
            let cause = if is_urgent {
                FlushRpCause::Urgent
            } else {
                FlushRpCause::NoteCmd
            };
            self.flush_tagged(device, cause)?;
        } else if count == self.guest_stall_kick_min_cmds() {
            self.update_idle_kick_eligible(device);
        }
        Ok(())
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
            self.barrier_dirty.mark_dirty();
            self.last_cmd_was_readback_copy = false;
        }
        let in_rp = self.active_render_pass.is_some();
        let mut new_count = 0u32;
        let is_urgent = device.urgent_sync_sub_fast() >= self.current_submission_id;
        let should_flush = if let Some(idx) = self.active_slot {
            self.slots[idx].cmd_count += 1;
            if compute_weight > 0 {
                self.slots[idx].compute_count =
                    self.slots[idx].compute_count.saturating_add(compute_weight);
            }
            let count = self.slots[idx].cmd_count;
            new_count = count;
            let comp_weight = self.slots[idx].compute_count;
            let cap_outside =
                count >= MAX_COMMANDS_PER_CB || comp_weight >= MAX_COMPUTE_WORK_WEIGHT_PER_CB;
            let uab_reserved = self.slots[idx].uab_reserved_descriptors;
            let uab_over_cap = uab_reserved >= 65_536
                && uab_reserved
                    >= (device.max_uab_descriptors_in_all_pools().saturating_mul(3) / 4)
                        .max(65_536);
            // Without a timeline semaphore there is no readback watcher thread, so
            // poll for retired snapshots while recording.
            if count.trailing_zeros() >= 5
                && has_pending_readback_snapshots()
                && device.timeline_semaphore() == vk::Semaphore::null()
            {
                let _ = self.reclaim(device, false);
            }
            (!in_rp && cap_outside)
                || is_urgent
                || self.strict_flush_pending.is_some_and(|sync| {
                    (sync.allow_mid_pass_split
                        || (!in_rp && (sync.is_readback_trailing || sync.is_strict_sync)))
                        && (count.saturating_sub(sync.cmd_count) >= sync.max_cmds
                            || (count.trailing_zeros() >= 3
                                && !self.has_ring_pressure_micro_cb(device, count)
                                && sync.since.elapsed() >= sync.max_time))
                })
                || count >= MAX_COMMANDS_IN_RENDER_PASS
                || uab_over_cap
                || (!in_rp
                    && device.waiting_sync_threads_fast() > 0
                    && (self
                        .strict_flush_pending
                        .is_some_and(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
                        || self.active_slot_awaits_readback()
                        || (count.trailing_zeros() >= 4
                            && self.early_kick_enabled(device)
                            && self.should_kick_for_blocked_guest(device, false))))
                || self.early_kick(device, count)
        } else {
            false
        };
        if should_flush {
            let cause = if is_urgent {
                FlushRpCause::Urgent
            } else {
                FlushRpCause::NoteCmd
            };
            self.flush_tagged(device, cause)?;
        } else if !in_rp || new_count == self.guest_stall_kick_min_cmds() {
            self.update_idle_kick_eligible(device);
        }
        Ok(())
    }

    /// Mirror into the device whether the render thread may submit the open command
    /// buffer once it runs out of commands and the GPU out of work: nothing would
    /// be split, no clear loses its chance to fuse, and it is worth a submission.
    /// Same for whether it is worth one while the guest is blocked, where an open pass
    /// is no obstacle.
    #[inline]
    fn update_idle_kick_eligible(&self, device: &VulkanDevice) {
        let has_pending_clear = self.pending_clear.is_some();
        if device.has_pending_clear_fast() != has_pending_clear {
            device.set_has_pending_clear_fast(has_pending_clear);
        }
        let cmd_count = match self.active_slot {
            Some(idx) if !has_pending_clear => self.slots[idx].cmd_count,
            _ => 0,
        };
        let eligible = self.active_render_pass.is_none() && cmd_count >= IDLE_KICK_MIN_CMDS;
        if device.idle_kick_eligible_fast() != eligible {
            device.set_idle_kick_eligible(eligible);
        }
        let has_work = cmd_count >= self.guest_stall_kick_min_cmds();
        if device.active_slot_has_work_fast() != has_work {
            device.set_active_slot_has_work(has_work);
        }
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
            .saturating_add(self.bindless.uab_reserved)
    }

    /// Destroy `pool`, which reserves `reserved` descriptors, immediately if all
    /// submissions up to `last_sub` have already retired on GPU, or else once they have.
    fn retire_uab_pool(
        &mut self,
        device: &VulkanDevice,
        pool: vk::DescriptorPool,
        reserved: u64,
        last_sub: u64,
    ) {
        if last_sub <= self.known_retired_submission(device) {
            // SAFETY: all GPU work referencing `pool` has already retired.
            unsafe { device.device().destroy_descriptor_pool(pool, None) };
        } else {
            self.persistent_retired_uab_reserved = self
                .persistent_retired_uab_reserved
                .saturating_add(reserved);
            self.persistent_retired_pools
                .push((last_sub, pool, reserved, None));
        }
    }

    /// Retire a removed [`PersistentExtraSet`] of `layout`, destroying its dedicated pool
    /// immediately if all referencing submissions have already retired on GPU. If it has
    /// none, the set is kept for new contents.
    fn retire_persistent_extra_entry(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        entry: PersistentExtraSet,
    ) {
        let Some(pool) = entry.pool else {
            self.shared_extra_pools
                .release(layout, entry.set, entry.last_used_sub_id);
            return;
        };
        self.persistent_extra_uab_reserved = self
            .persistent_extra_uab_reserved
            .saturating_sub(entry.reserved_descs);
        self.retire_uab_pool(device, pool, entry.reserved_descs, entry.last_used_sub_id);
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
        let retired = self.known_retired_submission(device);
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
                // Entries still in flight count too: their descriptors return once
                // the submission retires. Ignoring them would evict every set.
                freed_uab = freed_uab.saturating_add(entry.reserved_descs);
                self.retire_persistent_extra_entry(device, k.0, entry);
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
        if self.total_uab_reserved_descriptors().saturating_add(needed) <= safe_cap {
            return Ok(());
        }

        // Non-blocking reclaim of already finished submissions first.
        self.reclaim(device, false)?;
        self.reclaim_retired_persistent_pools(device);

        // Evict already-retired LRU persistent Set 4+ entries first (zero GPU stall).
        let total = self.total_uab_reserved_descriptors();
        if total.saturating_add(needed) > safe_cap {
            let excess = total.saturating_add(needed).saturating_sub(safe_cap);
            self.evict_persistent_extra_sets(device, excess, PERSISTENT_EXTRA_MAX_SETS, true);
            // Then the bindless rings of arrays that have not been used for long.
            let total = self.total_uab_reserved_descriptors();
            let excess = total.saturating_add(needed).saturating_sub(safe_cap);
            self.evict_bindless_rings(device, excess, self.idle_bindless_sub_id());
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
                self.flush_tagged(device, FlushRpCause::Other)?;
            }
            while self.total_uab_reserved_descriptors().saturating_add(needed) > safe_cap
                && !self.queued.is_empty()
            {
                self.reclaim_tagged(device, true, 1)?;
            }
            self.reclaim_retired_persistent_pools(device);
            let total = self.total_uab_reserved_descriptors();
            let excess = total.saturating_add(needed).saturating_sub(safe_cap);
            self.evict_bindless_rings(device, excess, u64::MAX);
        }
        Ok(())
    }

    /// Read-only check whether a valid cross-frame bindless descriptor set is
    /// already cached for `(layout, hash_lo, hash_hi, var_count)`.
    #[must_use]
    pub fn has_persistent_extra_set(
        &self,
        layout: vk::DescriptorSetLayout,
        hash_lo: u64,
        hash_hi: u64,
        var_count: Option<u32>,
    ) -> bool {
        self.persistent_extra_sets
            .get(&(layout, hash_lo, hash_hi))
            .is_some_and(|e| e.var_count == var_count)
    }

    /// Look up a cached cross-frame bindless descriptor set, bumping its
    /// `last_used_sub_id` on hit so LRU eviction keeps active arrays resident.
    pub fn get_persistent_extra_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        hash_lo: u64,
        hash_hi: u64,
        var_count: Option<u32>,
    ) -> Option<vk::DescriptorSet> {
        let entry = self
            .persistent_extra_sets
            .get_mut(&(layout, hash_lo, hash_hi))?;
        if entry.var_count == var_count {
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
        self.persistent_extra_ref_count += img_infos.len() * 2 + texel_views.len();
        if self.persistent_extra_ref_count > self.persistent_extra_ref_limit {
            // Long-lived views collect the keys of every set that ever used them;
            // drop the ones whose set has since been evicted.
            let sets = &self.persistent_extra_sets;
            let is_live = |k: &ExtraSetRefKey| sets.contains_key(k);
            let live = compact_desc_refs(&mut self.persistent_extra_ref_img_views, is_live)
                + compact_desc_refs(&mut self.persistent_extra_ref_buf_views, is_live)
                + compact_desc_refs(&mut self.persistent_extra_ref_samplers, is_live);
            self.persistent_extra_ref_count = live;
            self.persistent_extra_ref_limit = (live * 2).max(DESC_REF_COMPACT_MIN);
        }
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

    /// Take a set of `layout` from the shared pools, or `None` if it has to get a
    /// dedicated one.
    fn take_shared_extra_set(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> Option<vk::DescriptorSet> {
        let class = SharedExtraPools::class_of(required_counts)?;
        let retired = self.known_retired_submission(device);
        if let Some(set) = self.shared_extra_pools.take_free_set(layout, retired) {
            return Some(set);
        }
        if self.shared_extra_pools.is_full(&class) {
            self.retire_shared_extra_pools();
        }
        self.shared_extra_pools.allocate(device, layout, class)
    }

    /// Drop all persistent extra sets without a dedicated pool, moving the pools they
    /// share onto the fence-tracked retirement queue.
    fn retire_shared_extra_pools(&mut self) {
        let retire_sub = self.last_possible_sub_id();
        self.persistent_extra_sets
            .retain(|_, entry| entry.pool.is_some());
        let pools = self.shared_extra_pools.clear();
        self.persistent_retired_pools
            .extend(pools.map(|dp| (retire_sub, dp, 0, None)));
    }

    /// Allocate a descriptor set for the bindless array contents `(hash_lo, hash_hi)`
    /// and register it in `persistent_extra_sets` so subsequent command buffers and
    /// frames reuse it with zero pool creation or descriptor writes. It gets a dedicated
    /// 1-set pool unless it is small and without `UPDATE_AFTER_BIND`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool creation or descriptor allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_persistent_extra_set(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        hash_lo: u64,
        hash_hi: u64,
        min_descriptors: u32,
        update_after_bind: bool,
        required_counts: &[(vk::DescriptorType, u32)],
        variable_count: Option<u32>,
    ) -> Result<vk::DescriptorSet, VulkanError> {
        let (slot_idx, _) = self.ensure_recording_raw(device)?;
        // Same contents with a different variable count replace the old entry.
        if let Some(old) = self
            .persistent_extra_sets
            .remove(&(layout, hash_lo, hash_hi))
        {
            self.retire_persistent_extra_entry(device, layout, old);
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
            // Half the device heap, bounded so drivers with a practically unlimited
            // heap do not accumulate old array snapshots.
            let extra_cap =
                (device.max_uab_descriptors_in_all_pools() / 2).clamp(65_536, 1_048_576);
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

        if !update_after_bind && variable_count.is_none() {
            if let Some(set) = self.take_shared_extra_set(device, layout, required_counts) {
                self.persistent_extra_sets.insert(
                    (layout, hash_lo, hash_hi),
                    PersistentExtraSet {
                        var_count: None,
                        pool: None,
                        set,
                        reserved_descs: 0,
                        last_used_sub_id: self.current_submission_id,
                    },
                );
                return Ok(set);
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
                            note_extra_pool_created();
                            let set = sets[0];
                            let uab_res = if update_after_bind { raw_reserved } else { 0 };
                            self.persistent_extra_uab_reserved =
                                self.persistent_extra_uab_reserved.saturating_add(uab_res);
                            self.persistent_extra_sets.insert(
                                (layout, hash_lo, hash_hi),
                                PersistentExtraSet {
                                    var_count: variable_count,
                                    pool: Some(dp),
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

    /// Last submission that a bindless ring may have been used in to count as idle.
    const fn idle_bindless_sub_id(&self) -> u64 {
        self.current_submission_id
            .saturating_sub(BINDLESS_RING_IDLE_SUBMISSIONS)
    }

    /// Drop bindless rings not used after the submission `last_sub`, those unused for
    /// longest first, until `min_free_uab` descriptors are free. Returns `true` if any
    /// were dropped.
    fn evict_bindless_rings(
        &mut self,
        device: &VulkanDevice,
        min_free_uab: u64,
        last_sub: u64,
    ) -> bool {
        if min_free_uab == 0 {
            return false;
        }
        let mut victims: Vec<_> = self
            .bindless
            .rings
            .iter()
            .filter(|(_, ring)| ring.last_used_sub_id <= last_sub)
            .map(|(&key, ring)| (ring.last_used_sub_id, key))
            .collect();
        victims.sort_unstable();
        let mut freed = 0u64;
        for (last_used, key) in &victims {
            if freed >= min_free_uab {
                break;
            }
            let ring = self.bindless.rings.remove(key).unwrap_or_default();
            for (pool, reserved) in ring.pools {
                freed = freed.saturating_add(reserved);
                self.bindless.uab_reserved = self.bindless.uab_reserved.saturating_sub(reserved);
                self.retire_uab_pool(device, pool, reserved, *last_used);
            }
        }
        !victims.is_empty()
    }

    /// Number of elements that hold something in each descriptor set of all rings.
    #[cfg(test)]
    pub(crate) fn bindless_slot_sizes(&self) -> Vec<usize> {
        let rings = self.bindless.rings.values();
        rings
            .flat_map(|ring| ring.slots.iter().map(|slot| slot.written.len()))
            .collect()
    }

    /// Number of pools that small extra sets share, and of extra sets with a pool of their
    /// own.
    #[cfg(test)]
    pub(crate) fn extra_pool_counts(&self) -> (usize, usize) {
        let sets = self.persistent_extra_sets.values();
        (
            self.shared_extra_pools.pools.len(),
            sets.filter(|entry| entry.pool.is_some()).count(),
        )
    }

    /// Index of the slot of the ring `key` that can be brought up to date with the
    /// fewest writes, as no submission that is still running uses it. Leaves out the set
    /// `avoid_set`.
    fn retired_bindless_slot(
        &self,
        device: &VulkanDevice,
        key: &BindlessRingKey,
        avoid_set: Option<vk::DescriptorSet>,
    ) -> Option<usize> {
        let ring = self.bindless.rings.get(key)?;
        let known = self.known_retired_submission(device);
        ring.newest_retired_slot(known, avoid_set).or_else(|| {
            if device.timeline_semaphore() == vk::Semaphore::null() {
                return None;
            }
            ring.newest_retired_slot(device.poll_retired_submission(), avoid_set)
        })
    }

    /// Number of descriptors that [`Self::acquire_bindless_set`] has to allocate for
    /// `source` in the ring `key`, or `None` if it would not find a set at all.
    pub(crate) fn bindless_ring_demand(
        &self,
        device: &VulkanDevice,
        key: &BindlessRingKey,
        source: &impl BindlessSource,
        avoid_set: Option<vk::DescriptorSet>,
    ) -> Option<u64> {
        let Some(ring) = self.bindless.rings.get(key) else {
            return Some(u64::from(key.count));
        };
        if !ring.free_sets.is_empty()
            || ring
                .ready_slot(&source.version(), source, avoid_set)
                .is_some()
            || self.retired_bindless_slot(device, key, avoid_set).is_some()
        {
            return Some(0);
        }
        (ring.slots.len() < bindless_ring_max_slots(key.count)).then_some(u64::from(key.count))
    }

    /// Find a descriptor set other than `avoid_set` with the contents of `source` in the
    /// ring `key`, to be bound at `set_idx`. If the array changed, a set that the GPU is
    /// done with is brought up to date by writing just the elements that differ. Never
    /// creates a pool unless all are in use.
    ///
    /// Returns `None` if every set the ring may have is in use, or if there is no room
    /// for more descriptors.
    pub(crate) fn acquire_bindless_set(
        &mut self,
        device: &VulkanDevice,
        key: BindlessRingKey,
        source: &impl BindlessSource,
        avoid_set: Option<vk::DescriptorSet>,
        set_idx: usize,
    ) -> Option<vk::DescriptorSet> {
        let version = source.version();
        let sub_id = self.current_submission_id;
        if let Some(ring) = self.bindless.rings.get_mut(&key) {
            if let Some(index) = ring.ready_slot(&version, source, avoid_set) {
                ring.last_used_sub_id = sub_id;
                let slot = &mut ring.slots[index];
                slot.last_used_sub_id = sub_id;
                BindlessRingStats::count(if slot.synced.pin_generation == version.pin_generation {
                    &BINDLESS_RING_STATS.hits
                } else {
                    &BINDLESS_RING_STATS.pin_noop
                });
                // Nothing is written, so it does not matter if the GPU uses the set.
                slot.synced.pin_generation = version.pin_generation;
                return Some(slot.set);
            }
        }
        let index = self
            .retired_bindless_slot(device, &key, avoid_set)
            .or_else(|| self.grow_bindless_ring(device, key, source, set_idx))?;

        let started = BindlessRingStats::start();
        let rings = &mut self.bindless;
        let ring = rings.rings.get_mut(&key)?;
        ring.last_used_sub_id = sub_id;
        let slot = ring.slots.get_mut(index)?;
        slot.last_used_sub_id = sub_id;
        let set = slot.set;
        let scan = slot.outdated_elements(key.count, source, &mut rings.outdated_scratch);
        source.resolve(&rings.outdated_scratch, &mut rings.resolved_scratch);
        let mut writes = std::mem::take(&mut rings.writes_scratch);
        slot.apply(
            &rings.outdated_scratch,
            &rings.resolved_scratch,
            source.dummy(),
            version,
            &mut writes,
        );
        write_bindless_elements(device, source, set, &writes);
        rings.track(key, source, &writes);
        rings.writes_scratch = writes;
        BINDLESS_RING_STATS.count_scan(scan);
        BindlessRingStats::add_time(&BINDLESS_RING_STATS.update_ns, started);
        Some(set)
    }

    /// Add a slot to the ring `key`, creating the ring if needed, and return its index.
    /// The slot still has to be brought up to date before it is used.
    fn grow_bindless_ring(
        &mut self,
        device: &VulkanDevice,
        key: BindlessRingKey,
        source: &impl BindlessSource,
        set_idx: usize,
    ) -> Option<usize> {
        let max_slots = bindless_ring_max_slots(key.count);
        let full = |ring: &BindlessRing| ring.slots.len() >= max_slots;
        if self.bindless.rings.get(&key).is_some_and(full) {
            return None;
        }
        let set = self.take_bindless_set(device, key, source, set_idx)?;
        let slot = self.new_bindless_slot(device, key, source, set);
        let ring = self.bindless.rings.get_mut(&key)?;
        ring.slots.push(slot);
        Some(ring.slots.len() - 1)
    }

    /// Take an unused descriptor set of the ring `key`, creating a pool if there is none.
    fn take_bindless_set(
        &mut self,
        device: &VulkanDevice,
        key: BindlessRingKey,
        source: &impl BindlessSource,
        set_idx: usize,
    ) -> Option<vk::DescriptorSet> {
        if let Some(ring) = self.bindless.rings.get_mut(&key) {
            if let Some(set) = ring.free_sets.pop() {
                return Some(set);
            }
        }
        if self.current_submission_id < self.bindless.retry_sub_id {
            return None;
        }
        let idle_sub = self.idle_bindless_sub_id();
        if self.bindless.rings.len() >= BINDLESS_RING_MAX_RINGS
            && !self.bindless.rings.contains_key(&key)
        {
            self.evict_bindless_rings(device, u64::MAX, idle_sub);
            if self.bindless.rings.len() >= BINDLESS_RING_MAX_RINGS {
                return None;
            }
        }
        let pool_sets = |rec: &Self| {
            bindless_pool_sets(
                key.count,
                device.max_uab_descriptors_in_all_pools(),
                rec.total_uab_reserved_descriptors(),
                rec.bindless.uab_reserved,
            )
        };
        let mut count = pool_sets(self);
        if count == 0 && self.evict_bindless_rings(device, u64::MAX, idle_sub) {
            count = pool_sets(self);
        }
        if count == 0 {
            return None;
        }
        let Some((pool, mut sets)) = create_bindless_sets(device, &key, source, count) else {
            self.bindless.retry_sub_id =
                self.current_submission_id + BINDLESS_RING_RETRY_SUBMISSIONS;
            return None;
        };
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_desc_alloc();
        }
        record_desc_alloc_set(set_idx);
        let reserved = u64::from(key.count) * u64::from(count);
        self.bindless.uab_reserved = self.bindless.uab_reserved.saturating_add(reserved);
        let set = sets.pop();
        let ring = self.bindless.rings.entry(key).or_default();
        ring.pools.push((pool, reserved));
        ring.free_sets = sets;
        ring.last_used_sub_id = self.current_submission_id;
        set
    }

    /// Initialize `set` for the ring `key`: with what the newest other set of the array
    /// holds, or with dummy descriptors if there is none and the device needs them.
    ///
    /// Copying takes time for every element, even for those with a dummy. Writing the
    /// others anew takes less if they are few, and on Intel always.
    fn new_bindless_slot(
        &mut self,
        device: &VulkanDevice,
        key: BindlessRingKey,
        source: &impl BindlessSource,
        set: vk::DescriptorSet,
    ) -> BindlessSlot {
        let other = BindlessRingKey {
            alt: !key.alt,
            ..key
        };
        let newest = [key, other]
            .iter()
            .find_map(|key| self.bindless.rings.get(key)?.newest_slot())
            .filter(|newest| {
                !device.is_intel() && newest.written.len().saturating_mul(4) >= key.count as usize
            })
            .cloned();
        let started = BindlessRingStats::start();
        let Some(newest) = newest else {
            if has_sparse_bindless_sets(device) {
                return BindlessSlot::new_empty(set);
            }
            let infos = self.bindless.dummy_infos(source);
            fill_bindless_set(device, source, infos, set, key.count);
            BindlessRingStats::add_time(&BINDLESS_RING_STATS.update_ns, started);
            return BindlessSlot::new(set);
        };
        BindlessRingStats::count(&BINDLESS_RING_STATS.new_slots);
        let copied: Vec<_> = newest
            .written
            .iter()
            .filter(|&(_, &descriptor)| descriptor != BindlessDescriptor::GONE)
            .map(|(&element, &descriptor)| (element, descriptor))
            .collect();
        let ranges = if newest.is_filled {
            bindless_copy_ranges(key.count, &newest.stale)
        } else {
            bindless_element_ranges(copied.iter().map(|&(element, _)| element).collect())
        };
        copy_bindless_set(device, source, newest.set, set, &ranges);
        BindlessRingStats::add_time(&BINDLESS_RING_STATS.copy_ns, started);
        self.bindless.track(key, source, &copied);
        BindlessSlot {
            set,
            last_used_sub_id: 0,
            ..newest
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

    #[inline]
    const fn persistent_sets(&self, kind: PersistentSetKind) -> &PersistentSetCache {
        match kind {
            PersistentSetKind::Ssbos => &self.persistent_ssbo_sets,
            PersistentSetKind::Images => &self.persistent_img_sets,
        }
    }

    #[inline]
    const fn persistent_sets_mut(&mut self, kind: PersistentSetKind) -> &mut PersistentSetCache {
        match kind {
            PersistentSetKind::Ssbos => &mut self.persistent_ssbo_sets,
            PersistentSetKind::Images => &mut self.persistent_img_sets,
        }
    }

    /// Last submission that may use the descriptor sets cached so far, including the
    /// one being recorded.
    const fn last_possible_sub_id(&self) -> u64 {
        if self.active_slot.is_some() {
            self.current_submission_id
        } else {
            self.current_submission_id.saturating_sub(1)
        }
    }

    /// Catch whole-registry `BufferRegistry::clear` (which destroys buffers
    /// outside `defer_drop`) when any persistent Set 1 buffer entries exist.
    #[inline]
    pub fn sync_persistent_buf_delete_gen(&mut self, buf_delete_gen: u64) {
        if self.persistent_buf_delete_gen == buf_delete_gen {
            return;
        }
        if !self.persistent_ssbo_sets.ref_buffers.is_empty() {
            self.retire_persistent_ssbo_pools();
        }
        self.persistent_buf_delete_gen = buf_delete_gen;
    }

    /// Drop all persistent Set 1 descriptor sets, moving their pools onto the
    /// fence-tracked retirement queue. Those of Set 2/3 stay.
    fn retire_persistent_ssbo_pools(&mut self) {
        if desc_diag_enabled() {
            DESC_PERS_RETIRE_SSBO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.retire_persistent_pools(PersistentSetKind::Ssbos);
    }

    /// Drop all persistent Set 2/3 descriptor sets, moving their pools onto the
    /// fence-tracked retirement queue. Those of Set 1 stay.
    #[cfg(test)]
    fn retire_persistent_img_pools(&mut self) {
        if desc_diag_enabled() {
            DESC_PERS_RETIRE_IMG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.retire_persistent_pools(PersistentSetKind::Images);
    }

    fn retire_persistent_pools(&mut self, kind: PersistentSetKind) {
        let retire_sub = self.last_possible_sub_id();
        let pools = self.persistent_sets_mut(kind).clear();
        self.persistent_retired_pools.extend(
            pools
                .into_iter()
                .map(|(dp, weight_class)| (retire_sub, dp, 0, Some((kind, weight_class)))),
        );
    }

    /// Retire only the oldest chunk of persistent pools for `kind`, preserving
    /// warm recent descriptor sets across frames.
    fn retire_persistent_chunk(&mut self, kind: PersistentSetKind) {
        if desc_diag_enabled() {
            match kind {
                PersistentSetKind::Ssbos => {
                    DESC_PERS_RETIRE_SSBO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                PersistentSetKind::Images => {
                    DESC_PERS_RETIRE_IMG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let retire_sub = self.last_possible_sub_id();
        let pools = self.persistent_sets_mut(kind).retire_oldest_chunk();
        self.persistent_retired_pools.extend(
            pools
                .into_iter()
                .map(|(dp, weight_class)| (retire_sub, dp, 0, Some((kind, weight_class)))),
        );
    }

    /// Record every live non-dummy Vulkan handle embedded into a newly cached
    /// persistent set so `defer_drop` evicts ONLY the entries referencing a
    /// retired handle instead of flushing the entire persistent cache.
    pub fn record_persistent_refs(
        &mut self,
        device: &VulkanDevice,
        kind: PersistentSetKind,
        key: DescSetKey,
        img_infos: &[vk::DescriptorImageInfo],
        texel_views: &[vk::BufferView],
        buf_infos: &[vk::DescriptorBufferInfo],
    ) {
        self.persistent_sets_mut(kind)
            .record_refs(device, key, img_infos, texel_views, buf_infos);
    }

    /// Record every live non-dummy Vulkan handle embedded into a newly cached
    /// persistent Set-2/3 descriptor set directly from its flat
    /// [`Set2TemplateData`](crate::pipeline_cache::Set2TemplateData) update
    /// template payload, avoiding duplicate image/texel array population.
    pub fn record_persistent_refs_from_template(
        &mut self,
        device: &VulkanDevice,
        kind: PersistentSetKind,
        key: DescSetKey,
        specs: &[crate::pipeline_cache::BindingSpec],
        template_data: &[crate::pipeline_cache::Set2TemplateData],
    ) {
        self.persistent_sets_mut(kind)
            .record_refs_from_template(device, key, specs, template_data);
    }

    /// Look up a cached cross-frame Set 1/2/3 descriptor set.
    #[inline]
    #[must_use]
    pub fn get_persistent_set(
        &mut self,
        kind: PersistentSetKind,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        let cur_sub = self.current_submission_id;
        let cur_frame = self.current_frame;
        self.persistent_sets_mut(kind).get(key, cur_sub, cur_frame)
    }

    /// Insert a populated Set 1/2/3 descriptor set into the cross-frame cache.
    #[inline]
    pub fn insert_persistent_set(
        &mut self,
        kind: PersistentSetKind,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
        pool_gen: u64,
    ) {
        let cur_sub = self.current_submission_id;
        let cur_frame = self.current_frame;
        self.persistent_sets_mut(kind)
            .insert(key, set, pool_gen, cur_sub, cur_frame);
    }

    /// Look up the alternate ping-pong slot for a cross-frame Set 1/2/3 set.
    #[inline]
    #[must_use]
    pub fn get_persistent_set_alt(
        &mut self,
        kind: PersistentSetKind,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        let cur_sub = self.current_submission_id;
        let cur_frame = self.current_frame;
        self.persistent_sets_mut(kind)
            .get_alt(key, cur_sub, cur_frame)
    }

    /// Insert a populated alternate ping-pong Set 1/2/3 descriptor set.
    #[inline]
    pub fn insert_persistent_set_alt(
        &mut self,
        kind: PersistentSetKind,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
        pool_gen: u64,
    ) {
        let cur_sub = self.current_submission_id;
        let cur_frame = self.current_frame;
        self.persistent_sets_mut(kind)
            .insert_alt(key, set, pool_gen, cur_sub, cur_frame);
    }

    /// Take a descriptor set for the cross-frame persistent cache of `kind`, preferring
    /// to rewrite an evicted or cold retired set of the same `layout` before growing
    /// or retiring the persistent pool chain. Returns `(set, pool_gen)`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool creation or allocation fails.
    pub fn allocate_persistent_descriptor_set(
        &mut self,
        device: &VulkanDevice,
        kind: PersistentSetKind,
        layout: vk::DescriptorSetLayout,
        min_descriptors: u32,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> Result<(vk::DescriptorSet, u64), VulkanError> {
        let cur_sub = self.current_submission_id;
        let cur_frame = device.frame_number();
        self.current_frame = cur_frame;
        let retired = self.known_retired_submission(device);
        let is_very_low_vram = device.is_very_low_vram_discrete();
        let is_low_vram = device.is_low_vram_device();
        let max_pools = PersistentSetCache::effective_max_pools(is_very_low_vram, is_low_vram);
        let required_mask = required_descriptor_type_mask(kind, required_counts);
        let cache = self.persistent_sets_mut(kind);
        let max_sets = cache.effective_max_sets(is_very_low_vram, is_low_vram);
        cache.maybe_activate_l1_stamping(max_sets, max_pools, cur_sub, cur_frame);
        if let Some(allocated) = cache.take_free_set(layout, retired) {
            if desc_diag_enabled() {
                DESC_ALLOC_PERS_RECYCLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(allocated);
        }
        let at_cap = cache.is_at_cap(max_sets, max_pools);
        if at_cap {
            if cache.sweep_cold_sets(layout, retired, cur_frame) > 0 {
                if let Some(allocated) = cache.take_free_set(layout, retired) {
                    if desc_diag_enabled() {
                        DESC_ALLOC_PERS_RECYCLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Ok(allocated);
                }
            } else {
                let _ = cache.sweep_cold_sets_any_layout(retired, cur_frame);
            }
        }
        // Only retire a chunk when live cached sets hit `max_sets` (with no
        // sweepable cold sets) or when live pools cannot satisfy this allocation
        // without exceeding `max_pools`. When `allocated_count >= max_sets` is
        // inflated solely by evicted/cold sets waiting in `free_sets`, existing
        // pools or remaining pool headroom serve the allocation without evicting
        // warm pools.
        loop {
            let cache = self.persistent_sets(kind);
            if cache.pools.is_empty() {
                break;
            }
            let live_sets = cache.sets.len() + cache.sets_alt.len();
            let over_live_sets = live_sets >= max_sets;
            let over_pools = cache.pools.len() > max_pools
                || (cache.pools.len() >= max_pools && !cache.has_candidate_pool(required_mask));
            if !over_live_sets && !over_pools {
                break;
            }
            self.retire_persistent_chunk(kind);
        }
        if !self.persistent_retired_pools.is_empty()
            && !self.persistent_sets(kind).has_candidate_pool(required_mask)
        {
            self.reclaim_retired_persistent_pools(device);
        }
        let allocated = self.persistent_sets_mut(kind).allocate(
            device,
            layout,
            min_descriptors,
            required_counts,
        )?;
        // If every candidate pool returned `OUT_OF_POOL_MEMORY` inside `allocate`
        // and pushed a new pool past `max_pools`, retire the oldest chunk now
        // while keeping the newest pool that owns `allocated`.
        while self.persistent_sets(kind).pools.len() > max_pools
            && self.persistent_sets(kind).pools.len() > 1
        {
            self.retire_persistent_chunk(kind);
        }
        self.persistent_sets_mut(kind)
            .maybe_activate_l1_stamping(max_sets, max_pools, cur_sub, cur_frame);
        if desc_diag_enabled() {
            DESC_ALLOC_PERS_NEW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(allocated)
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
        let (slot_idx, _) = self.ensure_recording_raw(device)?;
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
            && (self.evict_persistent_extra_sets(device, 1, PERSISTENT_EXTRA_MAX_SETS, true)
                || self.evict_bindless_rings(device, 1, self.idle_bindless_sub_id()))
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
            && (self.evict_persistent_extra_sets(device, 1, PERSISTENT_EXTRA_MAX_SETS, false)
                || self.evict_bindless_rings(device, 1, u64::MAX)))
    }

    /// Unregister `resource` from `live_handles` and invalidate every bindless
    /// ring slot and persistent descriptor set that references it.
    ///
    /// Must be called while holding the recorder lock BEFORE destroying the
    /// underlying Vulkan handle, whether via [`Self::defer_drop`] or immediate
    /// retired destruction (`destroy_retired_image_view`).
    pub(crate) fn invalidate_resource_handles(
        &mut self,
        device: &VulkanDevice,
        resource: &DeferredResource,
    ) {
        device.unregister_deferred_handle(resource);
        self.bindless.invalidate(resource);
        // The evicted sets may still be bound by the open or queued command
        // buffers, so they become rewritable once those submissions retire.
        let last_sub = self.last_possible_sub_id();
        self.persistent_ssbo_sets.evict(resource, last_sub);
        self.persistent_img_sets.evict(resource, last_sub);
        let evicted_extra_keys = match resource {
            DeferredResource::ImageView(v) => {
                self.persistent_extra_ref_img_views.remove(&v.as_raw())
            }
            DeferredResource::BufferView(v) => {
                self.persistent_extra_ref_buf_views.remove(&v.as_raw())
            }
            DeferredResource::Sampler(s) => self.persistent_extra_ref_samplers.remove(&s.as_raw()),
            _ => None,
        };
        if let Some(extra_keys) = evicted_extra_keys {
            let diag = desc_diag_enabled();
            for key in extra_keys {
                if let Some(entry) = self.persistent_extra_sets.remove(&key) {
                    if diag {
                        DESC_EXTRA_EVICT_HANDLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.retire_persistent_extra_entry(device, key.0, entry);
                }
            }
            if self.persistent_extra_sets.is_empty() {
                self.persistent_extra_ref_img_views.clear();
                self.persistent_extra_ref_buf_views.clear();
                self.persistent_extra_ref_samplers.clear();
                self.persistent_extra_ref_count = 0;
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
        // Retire every device-cached `VkBufferView` belonging to a dropped buffer
        // BEFORE enqueueing the buffer itself so views are evicted from persistent
        // descriptor caches and destroyed strictly before their owning `VkBuffer`.
        if let DeferredResource::Buffer(buf, _) | DeferredResource::ImportedBuffer(buf, _) =
            &resource
        {
            let cached_views = device.take_cached_buffer_views(*buf);
            for view in cached_views {
                self.defer_drop(device, DeferredResource::BufferView(view), 0);
            }
        }
        // Record a queued clear that may use `resource` while its handles are valid; the
        // submission recording it then also keeps `resource` alive.
        let clear_uses_resource = self
            .pending_clear
            .as_ref()
            .is_some_and(|pc| match &resource {
                DeferredResource::Framebuffer(fb) => {
                    *fb != vk::Framebuffer::null() && pc.target.base.framebuffer == *fb
                }
                DeferredResource::Image(img, _) | DeferredResource::SparseImage(img, ..) => {
                    pc.target.references_image(*img) || self.active_slot.is_none()
                }
                DeferredResource::ImageView(v) => {
                    pc.target.references_view(*v) || self.active_slot.is_none()
                }
                _ => false,
            });
        if clear_uses_resource {
            self.flush_pending_clear(device);
        }
        if let DeferredResource::Image(img, _) | DeferredResource::SparseImage(img, ..) = &resource
        {
            self.untrack_optimal_rt(*img);
        }
        self.invalidate_resource_handles(device, &resource);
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

    /// Bytes that the open command buffer frees once it has finished.
    #[cfg(test)]
    pub(crate) fn deferred_byte_weight(&self) -> u64 {
        self.active_slot
            .map_or(0, |idx| self.slots[idx].deferred_byte_weight)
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

    /// Tagged variant of [`Self::flush`] attributing any open render-pass break
    /// to `cause` when `RYUJINX_DIAG_STATS` is enabled.
    pub(crate) fn flush_tagged(
        &mut self,
        device: &VulkanDevice,
        cause: FlushRpCause,
    ) -> Result<Option<u64>, VulkanError> {
        self.pending_fls_cause = Some(cause);
        self.flush_with_semaphores(device, &[], &[], &[])
    }

    /// Finish the command buffer of slot `idx` and its prologue, and submit both.
    #[allow(clippy::too_many_lines)]
    fn submit_slot(
        &mut self,
        device: &VulkanDevice,
        idx: usize,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal_sems: &[vk::Semaphore],
    ) -> Result<(), VulkanError> {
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
        let prologue = self.record_prologue(device, idx)?;
        #[cfg(test)]
        check_submit_failure(SubmitStep::EndCommandBuffer)?;
        // SAFETY: `cmd` is recording and outside any render pass.
        unsafe { dev.end_command_buffer(cmd) }?;

        let both = [prologue.unwrap_or(cmd), cmd];
        let cmds = if prologue.is_some() {
            &both[..]
        } else {
            &both[1..]
        };
        let timeline_sem = device.timeline_semaphore();
        let mut wait_sems_buf = [vk::Semaphore::null(); 6];
        let mut wait_stages_buf = [vk::PipelineStageFlags::empty(); 6];
        let mut wait_vals_buf = [0u64; 6];
        let mut sig_sems_buf = [vk::Semaphore::null(); 4];
        let mut sig_vals_buf = [0u64; 4];
        let mut n_wait = wait_sems.len();
        // Without room for it, the next submission waits instead.
        let sparse_wait = if n_wait < wait_sems_buf.len() {
            device.take_pending_sparse_wait()
        } else {
            None
        };
        if n_wait <= wait_sems_buf.len() {
            wait_sems_buf[..n_wait].copy_from_slice(wait_sems);
            wait_stages_buf[..n_wait].copy_from_slice(wait_stages);
        }
        if let Some((s_sem, s_val)) = sparse_wait {
            wait_sems_buf[n_wait] = s_sem;
            wait_stages_buf[n_wait] = vk::PipelineStageFlags::ALL_COMMANDS;
            wait_vals_buf[n_wait] = s_val;
            n_wait += 1;
        }
        #[cfg(test)]
        for (sem, val, stages) in self.test_waits.drain(..) {
            wait_sems_buf[n_wait] = sem;
            wait_stages_buf[n_wait] = stages;
            wait_vals_buf[n_wait] = val;
            n_wait += 1;
        }
        let use_timeline = (timeline_sem != vk::Semaphore::null() || sparse_wait.is_some())
            && signal_sems.len() < sig_sems_buf.len()
            && n_wait <= wait_vals_buf.len();
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        let mut submit_info = vk::SubmitInfo::default().command_buffers(cmds);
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
        if device.last_bda_submission_fast() >= sub_id {
            device.note_submitted_bda_sub(sub_id);
        }
        #[cfg(test)]
        let ready = check_submit_failure(SubmitStep::QueueSubmit);
        #[cfg(not(test))]
        let ready = Ok(());
        // SAFETY: `cmd` is executable and `fence` is unsignaled.
        let submitted =
            ready.and_then(|()| unsafe { dev.queue_submit(device.queue(), &[submit_info], fence) });
        if let Err(err) = submitted {
            static LOG_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(?err, sub_id, "Vulkan queue_submit failed");
            }
            device.note_device_lost(err, "queue_submit");
            if let Some((_, value)) = sparse_wait {
                device.restore_pending_sparse_wait(value);
            }
            return Err(err.into());
        }
        if let Some(t0) = submit_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_submit(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        Ok(())
    }

    /// Detach the active slot `idx` after its submission failed, so that nothing else is
    /// recorded into its command buffer. The commands are lost, and so are the uploads
    /// queued for its prologue.
    fn abandon_active_slot(&mut self, device: &VulkanDevice, idx: usize) {
        for image in std::mem::take(&mut self.prologue_images)
            .images
            .into_values()
        {
            image.usage.set(image.old_layout);
        }
        self.bump_layout_transition_gen();
        self.prologue_uploads.clear();
        self.prologue_copies.clear();
        self.prologue_dsts.clear();
        self.prologue_tail = None;
        self.prologue_bytes = 0;
        self.prologue_follows_use = false;

        self.clear_strict_deferral(device);
        device.set_active_slot_has_readbacks(false);
        self.direct_readback_pending = false;
        self.readback_recorded_at = None;
        self.slots[idx].in_use = false;
        self.active_slot = None;
        self.last_cmd_was_readback_copy = false;
        self.cb_gfx_buffer_writes = false;
        self.update_idle_kick_eligible(device);

        // Only the submissions before that can still use what was deleted in the meantime.
        // The slot could keep it for long after the syncs that follow.
        let deferred = std::mem::take(&mut self.slots[idx].deferred);
        let byte_weight = std::mem::take(&mut self.slots[idx].deferred_byte_weight);
        if let Some(&last) = self.queued.back() {
            let last = &mut self.slots[last];
            last.deferred.extend(deferred);
            last.deferred_byte_weight = last.deferred_byte_weight.saturating_add(byte_weight);
        } else {
            for resource in deferred {
                resource.destroy(device);
            }
        }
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
            self.pending_fls_cause = None;
            self.reclaim(device, false)?;
            self.reclaim_staging_chunks(device);
            return Ok(None);
        };
        self.end_render_pass_reason(device, 9);
        // Later submissions may sample render targets in any stage.
        self.pending_dr_post_barrier |= self.inter_pass.fragment_only;
        self.flush_pending_post_barriers(device, true);

        let sub_id = self.slots[idx].submission_id;
        if let Err(err) = self.submit_slot(device, idx, wait_sems, wait_stages, signal_sems) {
            self.abandon_active_slot(device, idx);
            return Err(err);
        }

        self.clear_strict_deferral(device);
        device.set_active_slot_has_readbacks(false);
        self.direct_readback_pending = false;
        self.readback_recorded_at = None;
        self.last_flush_instant = std::time::Instant::now();
        if !self.slots[idx].retire_readbacks.is_empty() {
            self.readback_ring.lock().queue_retires(
                &self.readback_watch,
                sub_id,
                &mut self.slots[idx].retire_readbacks,
            );
        }
        self.prologue_images.images.clear();
        self.slots[idx].in_use = false;
        self.slots[idx].in_flight = true;
        self.active_slot = None;
        self.last_cmd_was_readback_copy = false;
        self.cb_gfx_buffer_writes = false;
        self.update_idle_kick_eligible(device);
        self.bound_graphics_pipeline = None;
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_graphics_set_stamp_tag = 0;
        self.last_vk_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0.forget();
        self.bound_graphics_dyn = None;
        self.bound_vp_sc_key = None;
        self.bound_rast_key = None;
        self.bound_ds_key = None;
        self.bound_blend_key = None;
        self.bound_vertex_input_hash = None;
        self.bound_vertex_buffers.clear();
        self.bound_vb_stamp = (0, 0);
        self.bound_index_buffer = None;
        self.bound_compute_pipeline = None;
        self.bound_compute_layout = vk::PipelineLayout::null();
        self.bound_compute_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_set_stamps = [EMPTY_BOUND_SET_STAMP; 8];
        self.bound_compute_set_stamp_tag = 0;
        self.last_vk_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_push0.forget();
        self.barrier_dirty.clear_all();
        self.settle_inter_pass();
        self.queued.push_back(idx);
        self.current_submission_id += 1;
        device.set_current_submission_id_fast(self.current_submission_id);
        device.clear_urgent_sync_sub_up_to(sub_id);
        self.cb_generation += 1;

        self.reclaim(device, false)?;
        self.reclaim_staging_chunks(device);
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
            let _ = self.flush_tagged(device, FlushRpCause::WaitSync)?;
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
        let _ = self.flush_tagged(device, FlushRpCause::OneTime)?;
        while !self.queued.is_empty() {
            self.reclaim_tagged(device, true, 3)?;
        }
        Ok(())
    }

    /// Forget a deferred strict sync whose command buffer is submitted now, or an
    /// early kick the GPU no longer needs.
    fn clear_strict_deferral(&mut self, device: &VulkanDevice) {
        if self.strict_flush_pending.take().is_some() {
            device.set_strict_flush_pending(false);
        }
    }

    /// Whether the GPU has finished everything submitted so far.
    fn gpu_is_idle(&self, device: &VulkanDevice) -> bool {
        if self.queued.is_empty() {
            return true;
        }
        let sem = device.timeline_semaphore();
        if sem == vk::Semaphore::null() {
            return false;
        }
        // SAFETY: `sem` is a live timeline semaphore of this device.
        unsafe { device.device().get_semaphore_counter_value(sem) }
            .is_ok_and(|val| val >= self.current_submission_id.saturating_sub(1))
    }

    /// Whether an idle GPU should be handed work before the frame ends (cached).
    ///
    /// Enabled on both discrete and integrated hardware GPUs so an idle GPU does
    /// not sit starved while thousands of draws accumulate unsubmitted before a
    /// readback sync flushes them all at once.
    fn early_kick_enabled(&mut self, device: &VulkanDevice) -> bool {
        if let Some(enabled) = self.early_kick_enabled {
            return enabled;
        }
        // SAFETY: the physical device belongs to this instance.
        let props = unsafe {
            device
                .instance()
                .get_physical_device_properties(device.physical_device())
        };
        let enabled = is_early_kick_device_type(props.device_type);
        self.early_kick_enabled = Some(enabled);
        self.early_kick_integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        enabled
    }

    /// Fewest commands worth submitting while the guest is blocked on a sync. Assumes an
    /// integrated GPU until [`Self::early_kick_enabled`] found out what kind it is.
    const fn guest_stall_kick_min_cmds(&self) -> u32 {
        if self.early_kick_enabled.is_none() || self.early_kick_integrated {
            GUEST_STALL_KICK_MIN_CMDS
        } else {
            GUEST_STALL_KICK_MIN_CMDS_DISCRETE
        }
    }

    /// Non-readback strict-sync deferral limits `(max_cmds, max_time)`.
    /// Discrete GPUs use tighter limits (`128` cmds / `2ms`) so preceding work
    /// flushes promptly before readback passes begin; integrated / tile-based
    /// GPUs keep the wider window (`192` cmds / `4ms`).
    fn strict_defer_limits(&mut self, device: &VulkanDevice) -> (u32, std::time::Duration) {
        if self.early_kick_enabled(device) && !self.early_kick_integrated {
            (
                STRICT_DEFER_MAX_COMMANDS_DISCRETE,
                STRICT_DEFER_MAX_TIME_DISCRETE,
            )
        } else {
            (STRICT_DEFER_MAX_COMMANDS, STRICT_DEFER_MAX_TIME)
        }
    }

    /// Hand the open command buffer, now `count` commands long, to a hardware GPU
    /// that ran out of work or, outside a render pass, is about to. Returns whether
    /// to submit it right away. A discrete GPU that did run out gets it sooner than one
    /// that is still busy. An open render pass is never split mid-pass: the kick is
    /// armed for the next draw or dispatch that leaves it. A queued clear is left
    /// alone so it can still fuse.
    fn early_kick(&mut self, device: &VulkanDevice, count: u32) -> bool {
        if count < EARLY_KICK_STALL_MIN_CMDS
            || count.trailing_zeros() < 5
            || self.pending_clear.is_some()
            || !self.early_kick_enabled(device)
        {
            return false;
        }
        let stall_recent = !self.early_kick_integrated && device.had_recent_guest_readback_stall();
        if !stall_recent && count < EARLY_KICK_IDLE_MIN_CMDS {
            return false;
        }
        let (base_min_cmds, base_min_interval) = early_kick_limits(self.early_kick_integrated);
        let (min_cmds, min_interval) = if stall_recent {
            if self.queued.len() < EARLY_KICK_MAX_QUEUED / 2 {
                (EARLY_KICK_STALL_MIN_CMDS, EARLY_KICK_STALL_MIN_INTERVAL)
            } else {
                (
                    EARLY_KICK_STALL_BUSY_MIN_CMDS,
                    EARLY_KICK_STALL_BUSY_MIN_INTERVAL,
                )
            }
        } else {
            (base_min_cmds, base_min_interval)
        };
        let elapsed = self.last_flush_instant.elapsed();
        if count < min_cmds || elapsed < min_interval {
            return !self.early_kick_integrated
                && elapsed >= EARLY_KICK_IDLE_MIN_INTERVAL
                && self.active_render_pass.is_none()
                && self.gpu_is_idle(device);
        }
        if self.active_render_pass.is_none() {
            let max_queued = if self.early_kick_integrated {
                EARLY_KICK_MAX_QUEUED_INTEGRATED
            } else {
                EARLY_KICK_MAX_QUEUED
            };
            return self.queued.len() < max_queued || self.gpu_is_idle(device);
        }
        if self.strict_flush_pending.is_none()
            && count.trailing_zeros() >= 6
            && self.gpu_is_idle(device)
        {
            let (max_cmds, max_time) = self.strict_defer_limits(device);
            self.strict_flush_pending = Some(StrictDeferral {
                since: std::time::Instant::now(),
                max_time,
                max_cmds,
                cmd_count: count,
                allow_mid_pass_split: false,
                is_readback_trailing: false,
                is_strict_sync: false,
            });
            device.set_strict_flush_pending(true);
        }
        false
    }

    /// Ring holding the readback snapshots, which can be emptied without the recorder.
    pub(crate) fn readback_ring(&self) -> std::sync::Arc<parking_lot::Mutex<ReadbackRing>> {
        std::sync::Arc::clone(&self.readback_ring)
    }

    /// Wakes the thread that hands retired readback snapshots to their callbacks.
    pub(crate) fn readback_watch_signal(&self) -> std::sync::Arc<ReadbackWatchSignal> {
        std::sync::Arc::clone(&self.readback_watch)
    }

    /// Whether the command-buffer ring is at least half full with no live guest
    /// waiter and the active slot still holds a small micro-batch
    /// (`< READBACK_DEFER_MAX_COMMANDS`), so coalescing avoids exhausting
    /// [`MAX_COMMAND_BUFFERS`] (`wait[ring]`).
    #[inline]
    fn has_ring_pressure_micro_cb(&self, device: &VulkanDevice, cmd_count: u32) -> bool {
        self.queued.len() >= self.slots.len() / 2
            && device.waiting_sync_threads_fast() == 0
            && device.urgent_sync_sub_fast() < self.current_submission_id
            && cmd_count < READBACK_DEFER_MAX_COMMANDS
    }

    /// Try to defer a strict sync while the GPU still has queued work, up to
    /// [`STRICT_DEFER_MAX_COMMANDS`] commands or [`STRICT_DEFER_MAX_TIME`] so
    /// the GPU does not go idle because of the delay. Allowed both inside open
    /// render passes (avoiding pass splits) and outside open render passes while
    /// at least one submission is in flight. `wait_sync`, readbacks, and
    /// presentation submit the command buffer on demand, exactly as for
    /// non-strict syncs.
    ///
    /// Strict syncs carrying pending readbacks always submit immediately when
    /// outside a render pass, on an idle GPU, when any guest thread is waiting
    /// on a sync, when fewer than [`STRICT_DEFER_MIN_IN_FLIGHT`] submissions are
    /// in flight, or when `cmd_count >= READBACK_SUBMIT_MIN_COMMANDS` — unless
    /// the command-buffer ring is already at least half full (`in_flight >=
    /// slots.len() / 2`) with no live waiter and `cmd_count <
    /// READBACK_DEFER_MAX_COMMANDS`, in which case micro-CBs coalesce to avoid
    /// exhausting [`MAX_COMMAND_BUFFERS`] (`wait[ring]`). Only inside an open
    /// render pass on a busy GPU (`in_flight >= 2`) with a small command buffer
    /// (`cmd_count < 16`) and zero waiting guest threads do they otherwise
    /// coalesce under tight bounds ([`READBACK_DEFER_MAX_COMMANDS`] /
    /// [`READBACK_DEFER_MAX_TIME`]). Non-readback strict syncs flush immediately
    /// outside a render pass when a guest thread waits, and use tighter bounds on
    /// discrete GPUs (`128` cmds / `2ms`) than on integrated GPUs (`192` cmds /
    /// `4ms`).
    #[allow(clippy::too_many_lines)]
    fn try_defer_strict_flush(&mut self, device: &VulkanDevice) -> bool {
        let Some(idx) = self.active_slot else {
            return false;
        };
        if device.urgent_sync_sub_fast() >= self.current_submission_id {
            return false;
        }
        if self.reclaim(device, false).is_err() {
            return false;
        }
        let gpu_idle = self.gpu_is_idle(device);
        let in_flight = self.queued.len();
        let cmd_count = self.slots[idx].cmd_count;
        let in_pass = self.active_render_pass.is_some();
        let waiting = device.waiting_sync_threads_fast() > 0;
        let ring_pressure = in_flight >= self.slots.len() / 2
            && !waiting
            && cmd_count < READBACK_DEFER_MAX_COMMANDS;
        if self.active_slot_awaits_readback() {
            if !ring_pressure
                && (gpu_idle
                    || !in_pass
                    || waiting
                    || in_flight < STRICT_DEFER_MIN_IN_FLIGHT
                    || cmd_count >= READBACK_SUBMIT_MIN_COMMANDS)
            {
                return false;
            }
            if let Some(sync) = self
                .strict_flush_pending
                .as_mut()
                .filter(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
            {
                let elapsed = sync.since.elapsed();
                sync.allow_mid_pass_split = true;
                sync.tighten_for_readback(cmd_count, elapsed);
                return ring_pressure || !sync.is_overdue(cmd_count, elapsed);
            }
            self.strict_flush_pending = Some(StrictDeferral {
                since: std::time::Instant::now(),
                max_time: READBACK_DEFER_MAX_TIME,
                max_cmds: READBACK_DEFER_MAX_COMMANDS,
                cmd_count,
                allow_mid_pass_split: true,
                is_readback_trailing: false,
                is_strict_sync: true,
            });
            device.set_strict_flush_pending(true);
            return true;
        }
        if !in_pass && waiting {
            return false;
        }
        // Back-to-back outside-pass non-readback compute strict syncs on a
        // recently-flushed idle GPU (no waiting guest thread, tiny CB < 16 cmds,
        // within 250 us of the last submit) coalesce under a tight 150 us / 16-cmd
        // window; GPFIFO idle (`flush_deferred_readback_or_strict`) and `wait_sync`
        // still flush immediately so polled results never stall.
        if !ring_pressure && (gpu_idle || in_flight < 1) {
            if !in_pass
                && cmd_count < READBACK_SUBMIT_MIN_COMMANDS
                && self.last_flush_instant.elapsed() < READBACK_TRAILING_DEFER_MAX_TIME
            {
                if let Some(sync) = self
                    .strict_flush_pending
                    .filter(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
                {
                    return !sync.is_overdue(cmd_count, sync.since.elapsed());
                }
                self.strict_flush_pending = Some(StrictDeferral {
                    since: std::time::Instant::now(),
                    max_time: READBACK_DEFER_MAX_TIME,
                    max_cmds: READBACK_DEFER_MAX_COMMANDS,
                    cmd_count,
                    allow_mid_pass_split: true,
                    is_readback_trailing: false,
                    is_strict_sync: true,
                });
                device.set_strict_flush_pending(true);
                return true;
            }
            return false;
        }
        if let Some(sync) = self
            .strict_flush_pending
            .filter(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
        {
            // Non-readback strict syncs inside an open render pass wait cleanly
            // for natural pass end / idle / `urgent_sync_sub_fast` / pass cap
            // instead of splitting the pass mid-pass; outside a pass, later
            // syncs in the same deferral window do not extend the first.
            return ring_pressure
                || (in_pass && !sync.allow_mid_pass_split)
                || !sync.is_overdue(cmd_count, sync.since.elapsed());
        }
        // An armed early kick has no deadline, so the sync takes its place.
        // Non-readback strict syncs inside an open render pass set
        // `allow_mid_pass_split: false` so 4K render passes flush cleanly at
        // natural pass end, 300 us idle, `urgent_sync_sub_fast`, or
        // `MAX_COMMANDS_IN_RENDER_PASS` instead of shattering mid-pass.
        let (max_cmds, max_time) = self.strict_defer_limits(device);
        self.strict_flush_pending = Some(StrictDeferral {
            since: std::time::Instant::now(),
            max_time,
            max_cmds,
            cmd_count,
            allow_mid_pass_split: !in_pass,
            is_readback_trailing: false,
            is_strict_sync: true,
        });
        device.set_strict_flush_pending(true);
        true
    }

    /// Whether the open command buffer holds something that the guest is going to read
    /// back, be it through snapshots or directly.
    fn active_slot_awaits_readback(&self) -> bool {
        self.active_slot.is_some_and(|idx| {
            self.direct_readback_pending || !self.slots[idx].retire_readbacks.is_empty()
        })
    }

    /// Whether a continuing open render pass must split and flush immediately
    /// before the next draw because a deferred strict sync awaits readback data.
    #[inline]
    #[must_use]
    pub(crate) fn needs_mid_pass_readback_split(&self) -> bool {
        self.strict_flush_pending
            .is_some_and(|sync| sync.allow_mid_pass_split && self.active_slot_awaits_readback())
    }

    /// Whether an outside-pass command buffer holding a readback has accumulated
    /// enough trailing commands or wall time since the readback that a new draw
    /// or compute pass should flush the readback CB first.
    fn readback_trailing_due_outside_pass(&self) -> bool {
        if self.active_render_pass.is_some() || !self.active_slot_awaits_readback() {
            return false;
        }
        let Some(idx) = self.active_slot else {
            return false;
        };
        let cmd_count = self.slots[idx].cmd_count;
        if let Some((rb_cmds, rb_since)) = self.readback_recorded_at {
            if cmd_count.saturating_sub(rb_cmds) >= READBACK_TRAILING_FLUSH_CMDS
                || rb_since.elapsed() >= READBACK_TRAILING_DEFER_MAX_TIME
            {
                return true;
            }
        }
        self.strict_flush_pending.is_some_and(|sync| {
            sync.is_readback_trailing && sync.is_overdue(cmd_count, sync.since.elapsed())
        })
    }

    /// Submit a deferred strict sync or an armed early kick before a draw that
    /// leaves the open render pass for `target`. A clear already queued for
    /// `target` (including dynamic-rendering subset clears) stays queued so it
    /// still fuses with that draw. Call before snapshotting the submission id.
    ///
    /// A strict sync that waits for a readback is submitted before any draw, even one
    /// that stays in the open render pass: the guest would have to wait for the draw,
    /// and those after it, to get its data.
    pub(crate) fn flush_strict_sync_before_draw(
        &mut self,
        device: &VulkanDevice,
        target: &RenderPassTarget,
    ) {
        if self.active_slot.is_some() && device.urgent_sync_sub_fast() >= self.current_submission_id
        {
            let _ = self.flush_tagged(device, FlushRpCause::Urgent);
            return;
        }
        if self
            .active_slot
            .is_some_and(|idx| self.has_ring_pressure_micro_cb(device, self.slots[idx].cmd_count))
        {
            return;
        }
        let waiting_readback_outside_pass = self.active_render_pass.is_none()
            && self.active_slot_awaits_readback()
            && (device.waiting_sync_threads_fast() > 0
                || self.readback_trailing_due_outside_pass());
        if !waiting_readback_outside_pass {
            let Some(sync) = self.strict_flush_pending else {
                return;
            };
            // Due no matter what the GPU is doing.
            let readback = sync.allow_mid_pass_split && self.active_slot_awaits_readback();
            if !readback {
                let stays_open = self
                    .active_render_pass
                    .is_some_and(|active| active.is_same_attachments(target));
                if stays_open {
                    return;
                }
                if sync.allow_mid_pass_split {
                    if device.waiting_sync_threads_fast() == 0
                        && !self.gpu_is_idle(device)
                        && self.active_slot.is_some_and(|idx| {
                            !sync.is_overdue(self.slots[idx].cmd_count, sync.since.elapsed())
                        })
                    {
                        return;
                    }
                } else if sync.is_strict_sync || sync.is_readback_trailing {
                    // Non-splitting in-pass strict syncs flush cleanly at natural
                    // pass end; readback-trailing syncs flush before a new pass so
                    // readbacks are never buried behind a new graphics pass.
                } else if !self.gpu_is_idle(device) {
                    // The GPU got other work since the kick was armed.
                    self.clear_strict_deferral(device);
                    return;
                }
            }
        }
        let cond_free = self.pending_conditional_render.is_none();
        let keep = self
            .pending_clear
            .take_if(|pc| cond_free && pc.plan_fusion(target).is_some());
        let _ = self.flush_tagged(device, FlushRpCause::StrictDraw);
        if let Some(pc) = &keep {
            pc.note_used(self.current_submission_id);
        }
        self.pending_clear = keep;
        device.set_has_pending_clear_fast(self.pending_clear.is_some());
    }

    /// Submit a deferred strict sync before a compute dispatch only when it waits for a
    /// readback, its deferral budget is exhausted or the GPU has gone idle. An armed
    /// early kick is submitted if the GPU is still idle and dropped otherwise. Call
    /// before snapshotting the submission id.
    pub fn flush_strict_sync_before_compute(&mut self, device: &VulkanDevice) {
        if self.active_slot.is_some() && device.urgent_sync_sub_fast() >= self.current_submission_id
        {
            let _ = self.flush_tagged(device, FlushRpCause::Urgent);
            return;
        }
        if self
            .active_slot
            .is_some_and(|idx| self.has_ring_pressure_micro_cb(device, self.slots[idx].cmd_count))
        {
            return;
        }
        if self.active_render_pass.is_none()
            && self.active_slot_awaits_readback()
            && (device.waiting_sync_threads_fast() > 0 || self.readback_trailing_due_outside_pass())
        {
            let _ = self.flush_tagged(device, FlushRpCause::StrictComp);
            return;
        }
        let Some(sync) = self.strict_flush_pending else {
            return;
        };
        let Some(idx) = self.active_slot else {
            self.clear_strict_deferral(device);
            return;
        };
        let submit = if sync.allow_mid_pass_split {
            let cmd_count = self.slots[idx].cmd_count;
            let has_readbacks = self.active_slot_awaits_readback();
            let waiting =
                self.active_render_pass.is_none() && device.waiting_sync_threads_fast() > 0;
            let overdue = sync.is_overdue(cmd_count, sync.since.elapsed());
            // Keep a tight outside-pass non-readback compute coalesce window
            // (`max_cmds <= READBACK_DEFER_MAX_COMMANDS`) open until overdue or
            // a guest thread waits, even if the GPU already finished the prior CB.
            let tight_compute_coalesce = !has_readbacks
                && self.active_render_pass.is_none()
                && sync.max_cmds <= READBACK_DEFER_MAX_COMMANDS;
            has_readbacks
                || waiting
                || overdue
                || (!tight_compute_coalesce && self.gpu_is_idle(device))
        } else if sync.is_strict_sync {
            let cmd_count = self.slots[idx].cmd_count;
            let waiting =
                self.active_render_pass.is_none() && device.waiting_sync_threads_fast() > 0;
            self.active_render_pass.is_some()
                || self.active_slot_awaits_readback()
                || waiting
                || sync.is_overdue(cmd_count, sync.since.elapsed())
                || self.gpu_is_idle(device)
        } else if sync.is_readback_trailing {
            let cmd_count = self.slots[idx].cmd_count;
            self.active_render_pass.is_none()
                && (sync.is_overdue(cmd_count, sync.since.elapsed()) || self.gpu_is_idle(device))
        } else {
            self.pending_clear.is_none() && self.gpu_is_idle(device)
        };
        if submit {
            let _ = self.flush_tagged(device, FlushRpCause::StrictComp);
        } else if !sync.allow_mid_pass_split && !sync.is_strict_sync && !sync.is_readback_trailing {
            self.clear_strict_deferral(device);
        }
    }

    /// Submit a deferred strict sync immediately. Call before snapshotting the
    /// submission id.
    pub fn flush_strict_sync(&mut self, device: &VulkanDevice) {
        if self.strict_flush_pending.is_some() {
            let _ = self.flush_tagged(device, FlushRpCause::StrictDraw);
        }
    }

    /// Submit the active command buffer if we are outside an open render pass
    /// and it holds either a deferred strict sync (`allow_mid_pass_split == true`)
    /// or unsubmitted readback snapshots (`active_slot_awaits_readback()`).
    /// Used by `wait_sync` so waiting on an earlier submission `K` kicks `K+1`
    /// without ever splitting an active render pass.
    pub(crate) fn flush_deferred_if_outside_render_pass(&mut self, device: &VulkanDevice) {
        if self.active_render_pass.is_some() || self.active_slot.is_none() {
            return;
        }
        if self
            .strict_flush_pending
            .is_some_and(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
            || self.active_slot_awaits_readback()
        {
            let _ = self.flush(device);
        }
    }

    /// Whether to submit the open command buffer because the guest is blocked on a sync:
    /// it cannot add anything to it until the GPU gets there, and the GPU has nothing
    /// queued behind that. An open render pass is only split if `may_close_pass` is set
    /// and the GPU is idle already.
    ///
    /// A discrete GPU gets its work in larger pieces than an integrated one, see
    /// [`GUEST_STALL_KICK_MIN_CMDS_DISCRETE`].
    fn should_kick_for_blocked_guest(
        &mut self,
        device: &VulkanDevice,
        may_close_pass: bool,
    ) -> bool {
        let Some(idx) = self.active_slot else {
            return false;
        };
        if device.waiting_sync_threads_fast() == 0
            || self.pending_clear.is_some()
            || self.slots[idx].cmd_count < GUEST_STALL_KICK_MIN_CMDS
        {
            return false;
        }
        // Finds out what kind of GPU it is the first time.
        self.early_kick_enabled(device);
        if self.slots[idx].cmd_count < self.guest_stall_kick_min_cmds() {
            return false;
        }
        if self.active_render_pass.is_some() {
            return may_close_pass && self.gpu_is_idle(device);
        }
        self.queued.len() < EARLY_KICK_MAX_QUEUED || self.gpu_is_idle(device)
    }

    /// Submit what the render thread recorded so far while the calling thread is about
    /// to block on an earlier submission. Leaves an open render pass whole, as the
    /// render thread may be about to record the rest of it.
    pub(crate) fn kick_for_blocked_guest(&mut self, device: &VulkanDevice) {
        if self.should_kick_for_blocked_guest(device, false) {
            let _ = self.flush(device);
        }
    }

    /// Submit the active command buffer on a render-thread idle timeout:
    /// - Always submits if it holds a deferred strict sync
    ///   (`allow_mid_pass_split == true`).
    /// - Submits [`GUEST_STALL_KICK_MIN_CMDS`] or more commands (on a discrete GPU,
    ///   [`GUEST_STALL_KICK_MIN_CMDS_DISCRETE`]) while a guest thread is blocked on a
    ///   sync and the GPU is idle or about to be. If a render pass is open, the GPU must
    ///   be idle: whatever comes next may depend on that thread.
    /// - Submits unsubmitted readback snapshots without a strict sync if the GPU is
    ///   idle, a guest thread is waiting on a sync outside an open render pass, or
    ///   the last submission was [`READBACK_IDLE_FLUSH_INTERVAL`] ago, so snapshots
    ///   the readback pacer held back do not each become a submission.
    /// - Otherwise submits [`IDLE_KICK_MIN_CMDS`] or more commands to an idle GPU,
    ///   but never splits an open render pass or a pending clear waiting to fuse.
    ///   An early kick armed inside a pass keeps waiting for the pass to end, and is
    ///   dropped once the GPU is busy again.
    pub(crate) fn flush_deferred_readback_or_strict(&mut self, device: &VulkanDevice) {
        let Some(idx) = self.active_slot else {
            self.clear_strict_deferral(device);
            return;
        };
        let gpu_idle = self.gpu_is_idle(device);
        let in_pass = self.active_render_pass.is_some();
        let has_readbacks = self.active_slot_awaits_readback();
        let has_urgent_sync = device.urgent_sync_sub_fast() >= self.current_submission_id;
        let has_deferred_strict = self.strict_flush_pending.is_some_and(|sync| {
            (sync.allow_mid_pass_split || sync.is_strict_sync)
                && (!in_pass
                    || gpu_idle
                    || has_readbacks
                    || device.waiting_sync_threads_fast() > 0
                    || sync.is_overdue(self.slots[idx].cmd_count, sync.since.elapsed()))
        });
        if has_urgent_sync
            || has_deferred_strict
            || self.should_kick_for_blocked_guest(device, true)
        {
            let cause = if has_urgent_sync {
                FlushRpCause::Urgent
            } else {
                FlushRpCause::Other
            };
            let _ = self.flush_tagged(device, cause);
            return;
        }
        let has_idle_work = !in_pass
            && self.pending_clear.is_none()
            && self.slots[idx].cmd_count >= IDLE_KICK_MIN_CMDS;
        let waiting = device.waiting_sync_threads_fast() > 0;
        let readback_idle_interval = if waiting {
            READBACK_IDLE_FLUSH_INTERVAL_WAITING
        } else {
            READBACK_IDLE_FLUSH_INTERVAL
        };
        let overdue_readback_trailing_waiter = self.strict_flush_pending.is_some_and(|sync| {
            sync.is_readback_trailing
                && sync.is_overdue(self.slots[idx].cmd_count, sync.since.elapsed())
        }) && waiting
            && self.last_flush_instant.elapsed() >= readback_idle_interval;
        let submit = if has_readbacks {
            gpu_idle
                || (!in_pass && waiting)
                || overdue_readback_trailing_waiter
                || ((!in_pass || waiting)
                    && self.last_flush_instant.elapsed() >= readback_idle_interval)
        } else {
            gpu_idle && has_idle_work
        };
        if submit {
            let _ = self.flush_tagged(device, FlushRpCause::Other);
        } else if !gpu_idle
            && !self.strict_flush_pending.is_some_and(|sync| {
                sync.is_readback_trailing || sync.allow_mid_pass_split || sync.is_strict_sync
            })
        {
            self.clear_strict_deferral(device);
        }
    }

    /// Extend the lifetime of staging slices handed out for submission `old_sub`
    /// when the draw that resolved them ended up recorded in `new_sub`.
    pub fn retag_staging(&mut self, old_sub: u64, new_sub: u64) {
        for chunk in self
            .in_flight_staging
            .iter_mut()
            .chain(self.active_staging.as_mut())
        {
            if chunk.last_used_sub_id == old_sub {
                chunk.last_used_sub_id = new_sub;
            }
        }
    }

    /// Record a guest sync point (`Renderer::create_sync`). When `strict` is
    /// true, submits the active command buffer asynchronously, either right away
    /// or (while the GPU is still busy) when the open render pass ends.
    pub fn create_sync(&mut self, device: &VulkanDevice, id: u64, strict: bool) {
        let sub_id = if strict && !self.try_defer_strict_flush(device) {
            let _ = self.flush_tagged(device, FlushRpCause::CreateSync);
            self.current_submission_id.saturating_sub(1)
        } else if let Some(idx) = self.active_slot {
            if !strict && self.active_slot_awaits_readback() {
                let arm_readback_deferral = self.strict_flush_pending.is_none_or(|sync| {
                    !sync.allow_mid_pass_split && !sync.is_strict_sync && !sync.is_readback_trailing
                });
                if arm_readback_deferral {
                    let cmd_count = self.slots[idx].cmd_count;
                    self.strict_flush_pending = Some(StrictDeferral {
                        since: std::time::Instant::now(),
                        max_time: READBACK_TRAILING_DEFER_MAX_TIME,
                        max_cmds: READBACK_TRAILING_DEFER_MAX_CMDS,
                        cmd_count,
                        allow_mid_pass_split: false,
                        is_readback_trailing: true,
                        is_strict_sync: false,
                    });
                    device.set_strict_flush_pending(true);
                }
            }
            self.current_submission_id
        } else {
            self.current_submission_id.saturating_sub(1)
        };
        device.record_sync_sub(id, sub_id);
        self.syncs.insert(id, sub_id);
        if self.retired_submission_id > self.last_pruned_sync_sub || self.syncs.len() >= 64 {
            self.prune_retired_syncs(device);
        }
    }

    /// Prune guest sync points whose backing submission has already completed,
    /// advancing `highest_retired_sync` and the device's lock-free sync mirrors.
    fn prune_retired_syncs(&mut self, device: &VulkanDevice) {
        self.last_pruned_sync_sub = self.retired_submission_id;
        prune_retired_syncs_map(
            &mut self.syncs,
            self.retired_submission_id,
            &mut self.highest_retired_sync,
        );
        device.set_highest_retired_sync_fast(self.highest_retired_sync);
        device.set_cleanup_sync_fast(self.highest_retired_sync);
        device.prune_sync_sub_map(self.retired_submission_id);
    }

    /// Resolve guest sync `id` to a submitted GPU `sub_id` (flushing the active
    /// command buffer if needed) so the caller can wait on the timeline semaphore
    /// outside the `CommandRecorder` lock. Returns `None` if already retired.
    pub fn prepare_wait_sync(&mut self, device: &VulkanDevice, id: u64) -> Option<u64> {
        let target_sub = self.syncs.get(&id).copied()?;
        if target_sub <= self.retired_submission_id
            || target_sub <= device.retired_submission_id_fast()
        {
            device.clear_urgent_sync_sub_up_to(target_sub);
            self.prune_retired_syncs(device);
            return None;
        }
        if self.active_slot.is_some() {
            if target_sub >= self.current_submission_id {
                let _ = self.flush_tagged(device, FlushRpCause::WaitSync);
            } else {
                self.flush_deferred_if_outside_render_pass(device);
            }
        }
        device.clear_urgent_sync_sub_up_to(target_sub);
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
            self.prune_retired_syncs(device);
            return;
        }
        if self.active_slot.is_some() {
            if target_sub >= self.current_submission_id {
                let _ = self.flush_tagged(device, FlushRpCause::WaitSync);
            } else {
                self.flush_deferred_if_outside_render_pass(device);
            }
        }
        let _ = self.reclaim(device, false);
        while target_sub > self.retired_submission_id && !self.queued.is_empty() {
            if self.reclaim_tagged(device, true, 4).is_err() {
                break;
            }
        }
        self.prune_retired_syncs(device);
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
        let in_use = self.in_flight_staging.len() + 1;
        let frame = self.current_frame;
        self.staging_retention(device).note_demand(in_use, frame);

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

    /// How many idle staging chunks `free_staging` retains on `device`.
    fn staging_retention(&mut self, device: &VulkanDevice) -> &mut StagingRetention {
        self.staging_retention.get_or_insert_with(|| {
            // SAFETY: `physical_device` belongs to `instance`.
            let props = unsafe {
                device
                    .instance()
                    .get_physical_device_properties(device.physical_device())
            };
            let is_large_uma = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                && device.host_buffers_are_cached()
                && ryujinx_common::system_interop::total_physical_memory_bytes()
                    >= UMA_LARGE_RAM_THRESHOLD_BYTES;
            StagingRetention::new(device.primary_vram_bytes(), is_large_uma)
        })
    }

    /// Look up or create a dedicated staging-mirror `VkBufferView` cached on
    /// the live [`StagingChunk`] owning `buffer`.
    ///
    /// Checks capacity BEFORE calling `vkCreateBufferView`, never inserts into
    /// canonical `BufferViewCache` or `live_handles`, and never bumps
    /// `live_handles_gen`. All views on a chunk are destroyed directly once
    /// `retired_sub >= chunk.last_used_sub_id` in [`Self::reclaim_staging_chunks`]
    /// (and on pool teardown).
    #[must_use]
    pub(crate) fn get_or_create_staging_mirror_view(
        &mut self,
        device: &VulkanDevice,
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
        format: vk::Format,
    ) -> Option<vk::BufferView> {
        if format == vk::Format::UNDEFINED || len == 0 {
            return None;
        }
        let (_, _, bpb) = crate::format_table::vk_format_block_info(format);
        let elem_bytes = u64::from(bpb.max(1));
        let max_bytes = u64::from(device.max_texel_buffer_elements()).saturating_mul(elem_bytes);
        let aligned_range = (len.min(max_bytes) / elem_bytes) * elem_bytes;
        if aligned_range == 0 {
            return None;
        }
        let cur_sub = self.current_submission_id;
        let chunk = self
            .active_staging
            .as_mut()
            .into_iter()
            .chain(self.in_flight_staging.iter_mut().rev())
            .find(|chunk| chunk.buffer == buffer)?;
        if offset
            .checked_add(aligned_range)
            .is_none_or(|end| end > chunk.capacity as u64)
        {
            return None;
        }
        let key = (offset, aligned_range, format);
        if let Some(&existing) = chunk.mirror_views.get(&key) {
            chunk.last_used_sub_id = chunk.last_used_sub_id.max(cur_sub);
            return Some(existing);
        }
        if chunk.mirror_views.len() >= MAX_STAGING_MIRROR_VIEWS_PER_CHUNK {
            return None;
        }
        let view = device
            .create_untracked_uniform_texel_buffer_view(buffer, format, offset, aligned_range)
            .ok()?;
        chunk.mirror_views.insert(key, view);
        chunk.last_used_sub_id = chunk.last_used_sub_id.max(cur_sub);
        Some(view)
    }

    /// Move any in-flight staging chunks whose referencing submission has
    /// retired into `free_staging`, and destroy those that it does not retain.
    fn reclaim_staging_chunks(&mut self, device: &VulkanDevice) {
        let retired = self.known_retired_submission(device);
        while let Some(front) = self.in_flight_staging.front() {
            if front.last_used_sub_id <= retired {
                let mut chunk = self.in_flight_staging.pop_front().expect("checked");
                // GPU work referencing this chunk has retired; directly destroy
                // its dedicated staging mirror `VkBufferView`s (which never live
                // in `live_handles`, canonical `BufferViewCache`, or persistent
                // descriptor sets) without touching `live_handles_gen`.
                chunk.destroy_mirror_views(device);
                self.free_staging.push(chunk);
            } else {
                break;
            }
        }
        if self.free_staging.len() > STAGING_RETAINED_CHUNKS {
            let frame = self.current_frame;
            let limit = self.staging_retention(device).limit(frame);
            let excess = self.free_staging.len().saturating_sub(limit);
            // Those that were not used for the longest time.
            for chunk in self.free_staging.drain(..excess) {
                chunk.destroy(device);
            }
        }
    }

    /// Note that the guest waits for `sync_id` to read a buffer that the open command
    /// buffer writes. There is no snapshot of it, but it is submitted as early as one.
    pub(crate) fn note_direct_readback(&mut self, device: &VulkanDevice, sync_id: u64) {
        let Some(idx) = self.active_slot else {
            // Submitted already.
            return;
        };
        tracing::trace!(sync_id, "direct readback");
        self.direct_readback_pending = true;
        device.set_active_slot_has_readbacks(true);
        let cmd_count = self.slots[idx].cmd_count;
        self.readback_recorded_at
            .get_or_insert_with(|| (cmd_count, std::time::Instant::now()));
        let deferred = self.strict_flush_pending.as_mut();
        if let Some(sync) = deferred.filter(|sync| sync.allow_mid_pass_split || sync.is_strict_sync)
        {
            sync.allow_mid_pass_split = true;
            sync.tighten_for_readback(cmd_count, sync.since.elapsed());
        }
    }

    /// Whether a snapshot of `src_buf` can wait for the open render pass to end, because
    /// nothing in the pass writes buffers and the buffer itself is up to date.
    fn can_defer_readback_copy(&self, src_buf: vk::Buffer) -> bool {
        self.active_render_pass.is_some()
            && !self.rp_shader_writes
            && !self.rp_transform_feedback
            && !self
                .deferred_mirror_copies
                .iter()
                .any(|&(dst, _)| dst == src_buf)
    }

    /// Record all `pending_readback_copies` between a barrier that makes earlier writes
    /// visible to them, unless `pre_barrier` says that this happened already, and one
    /// that makes them visible to the CPU. Must run outside a render pass.
    fn record_readback_copies(&mut self, device: &VulkanDevice, pre_barrier: bool) {
        let mut copies = std::mem::take(&mut self.pending_readback_copies);
        let first = copies.iter().map(|copy| copy.ring_offset).min();
        let end = copies.iter().map(|copy| copy.ring_offset + copy.size).max();
        let (Some(first), Some(end)) = (first, end) else {
            return;
        };
        let ring_buf = self.readback_ring.lock().buffer();
        let (Some(slot_idx), Some(ring_buf)) = (self.active_slot, ring_buf) else {
            return;
        };
        let cmd = self.slots[slot_idx].cmd;
        let dev = device.device();
        // Covers every buffer, so snapshots that directly follow this one need none.
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        let after = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(ring_buf)
            .offset(first)
            .size(end - first);
        let src_stage = if self.cb_gfx_buffer_writes {
            vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
        } else {
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER
        };
        // SAFETY: `cmd` is recording outside any render pass.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::Copy, 0);
            if pre_barrier {
                dev.cmd_pipeline_barrier(
                    cmd,
                    src_stage,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[before],
                    &[],
                    &[],
                );
                #[cfg(test)]
                note_recorded_barrier();
            }
        }
        copies.sort_by_key(|copy| copy.src);
        let mut regions: Vec<vk::BufferCopy> = Vec::with_capacity(copies.len());
        for group in copies.chunk_by(|a, b| a.src == b.src) {
            regions.clear();
            regions.extend(group.iter().map(|copy| vk::BufferCopy {
                src_offset: copy.src_offset,
                dst_offset: copy.ring_offset,
                size: copy.size,
            }));
            // SAFETY: as above; the source covers all regions, and each of them has a
            // part of the ring for itself.
            unsafe { dev.cmd_copy_buffer(cmd, group[0].src, ring_buf, &regions) };
        }
        // SAFETY: as above; the range is inside the ring.
        unsafe {
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[after],
                &[],
            );
        }
        copies.clear();
        self.pending_readback_copies = copies;
        self.last_cmd_was_readback_copy = true;
    }

    /// Record an immutable GPU snapshot copy of `[offset..offset+size)` from
    /// `src_buf` into the lazily allocated 16 MiB persistently-mapped host-cached
    /// readback ring, invoking `on_retire(&snapshot_bytes)` as soon as the
    /// carrying submission retires on the GPU.
    ///
    /// Does not split an open render pass that leaves all buffers alone. The copy
    /// then follows once the pass ends.
    ///
    /// Returns `Some((copy_sub_id, retired_sub_id))` when queued, or `None` if
    /// `size == 0`, `size > 2 MiB`, `src_buf` is null, or the ring is full.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn snapshot_buffer_for_readback_tracked(
        &mut self,
        device: &VulkanDevice,
        src_buf: vk::Buffer,
        offset: usize,
        size: usize,
        sync_id: u64,
        on_retire: ReadbackRetireCallback,
    ) -> Option<(u64, u64)> {
        if self.destroyed
            || src_buf == vk::Buffer::null()
            || size == 0
            || size > READBACK_MAX_SNAPSHOT_BYTES
        {
            return None;
        }
        // Reclaim any already-signaled submissions first so retired ring slices
        // become immediately available before trying to reserve.
        let _ = self.reclaim(device, false);

        // Only the recorder adds memory, so there is no race for it.
        let has_storage = self.readback_ring.lock().storage.is_some();
        if !has_storage {
            let storage = ReadbackStorage::new(device, READBACK_RING_CAPACITY).ok()?;
            self.readback_ring.lock().attach(storage);
        }
        let ring_offset = self.readback_ring.lock().reserve(size)?;

        let deferred_to = self
            .active_slot
            .filter(|_| self.can_defer_readback_copy(src_buf));
        let mut needs_pre_barrier = false;
        let slot_idx = if let Some(idx) = deferred_to {
            idx
        } else {
            // Drain any active render pass and deferred mirrors so `src_buf` holds
            // the latest writes before recording the snapshot copy.
            self.end_render_pass_reason(device, 8);
            // Draining may have recorded writes, so only ask now.
            needs_pre_barrier = !self.last_cmd_was_readback_copy;
            let Ok((idx, _)) = self.ensure_recording(device) else {
                self.readback_ring.lock().cancel_last();
                return None;
            };
            idx
        };
        let copy_sub_id = self.slots[slot_idx].submission_id;
        self.pending_readback_copies.push(ReadbackCopy {
            src: src_buf,
            src_offset: offset as u64,
            ring_offset: ring_offset as u64,
            size: size as u64,
        });
        if deferred_to.is_none() {
            self.record_readback_copies(device, needs_pre_barrier);
        }
        // Right away even if the copy is not recorded yet: the ring is released in
        // the order of its reservations.
        self.slots[slot_idx].retire_readbacks.push(PendingReadback {
            ring_offset,
            size,
            _sync_id: sync_id,
            on_retire,
        });
        self.readback_ring.lock().untagged = Some(UntaggedSnapshot {
            sub_id: copy_sub_id,
            ring_offset,
            src: src_buf,
            src_offset: offset,
            size,
            raw_gen: device.bda_write_gen_fast(),
        });
        READBACK_SNAPSHOT_UNTAGGED.store(true, std::sync::atomic::Ordering::Release);
        let rb_cmds = self.slots[slot_idx].cmd_count;
        self.readback_recorded_at
            .get_or_insert_with(|| (rb_cmds, std::time::Instant::now()));
        device.set_active_slot_has_readbacks(true);
        PENDING_READBACK_SNAPSHOTS.fetch_add(1, std::sync::atomic::Ordering::Release);
        let retired = self.retired_submission_id;
        if deferred_to.is_some() {
            let _ = self.note_command_inner(device, 0, false);
        } else {
            let _ = self.note_command(device);
            self.last_cmd_was_readback_copy = self.active_slot.is_some();
        }
        Some((copy_sub_id, retired))
    }

    /// Snapshot `[offset..offset+size)` of `src_buf` into the host-cached
    /// readback ring and invoke `on_retire` once the submission completes.
    /// Returns `true` when queued.
    pub fn snapshot_buffer_for_readback(
        &mut self,
        device: &VulkanDevice,
        src_buf: vk::Buffer,
        offset: usize,
        size: usize,
        sync_id: u64,
        on_retire: ReadbackRetireCallback,
    ) -> bool {
        self.snapshot_buffer_for_readback_tracked(device, src_buf, offset, size, sync_id, on_retire)
            .is_some()
    }

    /// Destroy all idle cached staging chunks to relieve host/VRAM pressure.
    pub fn release_free_staging(&mut self, device: &VulkanDevice) {
        for chunk in self.free_staging.drain(..) {
            chunk.destroy(device);
        }
        self.staging_retention(device).reset();
    }

    /// Forget everything that was recorded or submitted, because the device is lost. Its
    /// objects are leaked: there is no telling when the driver is done with them.
    pub(crate) fn abandon(&mut self) {
        self.destroyed = true;
        self.readback_watch.stop();
        self.drop_queued_readbacks();
    }

    /// Drop the readback snapshots that were not handed out yet.
    fn drop_queued_readbacks(&mut self) {
        self.pending_readback_copies.clear();
        let submitted = {
            let mut ring = self.readback_ring.lock();
            ring.forget_all_buffers();
            std::mem::take(&mut ring.pending_retires)
        };
        let mut dropped = submitted.len();
        // Their callbacks may own anything, so the ring must not be locked anymore.
        drop(submitted);
        for slot in &mut self.slots {
            dropped += slot.retire_readbacks.len();
            slot.retire_readbacks.clear();
        }
        if dropped > 0 {
            PENDING_READBACK_SNAPSHOTS.fetch_sub(dropped, std::sync::atomic::Ordering::Release);
        }
    }

    /// Drain all GPU work and destroy all command pool, fence, descriptor pool,
    /// and deferred resources. Must run before `vkDestroyDevice`.
    pub fn destroy(&mut self, device: &VulkanDevice) {
        if self.destroyed {
            return;
        }
        self.readback_watch.stop();
        let _ = self.flush_and_wait(device);
        self.destroyed = true;
        self.dirty_optimal_rts.clear();
        device.set_active_slot_has_readbacks(false);
        self.readback_recorded_at = None;
        self.drop_queued_readbacks();
        let ring = {
            let _serial = self.readback_watch.retire_serial.lock();
            std::mem::take(&mut *self.readback_ring.lock())
        };
        ring.destroy(device);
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
        let mut persistent_pools: Vec<vk::DescriptorPool> = self
            .persistent_ssbo_sets
            .clear()
            .into_iter()
            .map(|(dp, _)| dp)
            .collect();
        persistent_pools.extend(
            self.persistent_ssbo_sets
                .recycled_pools
                .drain(..)
                .map(|(dp, _)| dp),
        );
        persistent_pools.extend(
            self.persistent_img_sets
                .clear()
                .into_iter()
                .map(|(dp, _)| dp),
        );
        persistent_pools.extend(
            self.persistent_img_sets
                .recycled_pools
                .drain(..)
                .map(|(dp, _)| dp),
        );
        persistent_pools.extend(self.shared_extra_pools.clear());
        persistent_pools.extend(
            self.persistent_extra_sets
                .drain()
                .filter_map(|(_, entry)| entry.pool),
        );
        self.persistent_extra_ref_img_views.clear();
        self.persistent_extra_ref_buf_views.clear();
        self.persistent_extra_ref_samplers.clear();
        self.persistent_extra_uab_reserved = 0;
        for ring in std::mem::take(&mut self.bindless).rings.into_values() {
            for (pool, _) in ring.pools {
                // SAFETY: all GPU work completed via `flush_and_wait`.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
            }
        }
        for dp in persistent_pools {
            // SAFETY: all GPU work completed via `flush_and_wait`.
            unsafe { dev.destroy_descriptor_pool(dp, None) };
        }
        for (_, dp, _, _) in self.persistent_retired_pools.drain(..) {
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

/// Coalesced inter-pass `vk::MemoryBarrier` ordering prior dynamic-rendering,
/// shader, compute, transfer, and (when `VK_EXT_transform_feedback` is enabled)
/// transform-feedback writes before a subsequent `vkCmdBeginRendering`
/// (replacing legacy `VkRenderPass` `dep_in` / `dep_out` subpass dependencies).
#[inline]
pub(crate) fn dr_inter_pass_memory_barrier(
    transform_feedback_supported: bool,
) -> vk::MemoryBarrier<'static> {
    let mut src_access = vk::AccessFlags::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        | vk::AccessFlags::SHADER_WRITE
        | vk::AccessFlags::TRANSFER_WRITE;
    if transform_feedback_supported {
        src_access |= vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
            | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT;
    }
    vk::MemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::UNIFORM_READ
                | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                | vk::AccessFlags::INDEX_READ
                | vk::AccessFlags::INDIRECT_COMMAND_READ,
        )
}

/// Record `vkCmdBeginRendering` / `vkCmdBeginRenderingKHR` for `target`.
///
/// When `cleared_only` is `true` (standalone `flush_pending_clear`), only
/// attachments whose bits are set in `clear_mask` are attached so uncleared
/// targets incur zero load/store bandwidth or layout requirements.
///
/// # Safety
///
/// `cmd` must be recording outside any render pass, all active attachment views
/// in `target` must be live and already in `target.color_layouts` / `target.ds_layout`,
/// and `device.dynamic_rendering_supported()` must be `true`.
unsafe fn record_begin_rendering(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    target: &RenderPassTarget,
    clear_mask: u16,
    clear_values: Option<&[vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1]>,
    cleared_only: bool,
) {
    let color_count = usize::from(target.base.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS);
    let mut color_atts = [vk::RenderingAttachmentInfo::default(); MAX_COLOR_ATTACHMENTS];
    let mut active_color_count = 0usize;
    for i in 0..color_count {
        let view = target.color_views[i];
        let fmt = target.base.rp_key.color_formats[i];
        let is_cleared = (clear_mask & (1u16 << i)) != 0;
        if fmt == vk::Format::UNDEFINED
            || view == vk::ImageView::null()
            || (cleared_only && !is_cleared)
        {
            color_atts[i] =
                vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null());
        } else {
            let load_op = if is_cleared {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let mut att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(target.color_layouts[i])
                .load_op(load_op)
                .store_op(vk::AttachmentStoreOp::STORE);
            if is_cleared {
                if let Some(vals) = clear_values {
                    att = att.clear_value(vals[i]);
                }
            }
            color_atts[i] = att;
            active_color_count = i + 1;
        }
    }
    let slice_len = if cleared_only {
        active_color_count
    } else {
        color_count
    };

    let clear_d = (clear_mask & (1u16 << 8)) != 0;
    let clear_s = (clear_mask & (1u16 << 9)) != 0;
    let depth_att = (target.ds_view != vk::ImageView::null()
        && target.ds_aspect.contains(vk::ImageAspectFlags::DEPTH)
        && (!cleared_only || clear_d))
        .then(|| {
            let mut att = vk::RenderingAttachmentInfo::default()
                .image_view(target.ds_view)
                .image_layout(target.ds_layout)
                .load_op(if clear_d {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE);
            if clear_d {
                if let Some(vals) = clear_values {
                    att = att.clear_value(vals[MAX_COLOR_ATTACHMENTS]);
                }
            }
            att
        });
    let stencil_att = (target.ds_view != vk::ImageView::null()
        && target.ds_aspect.contains(vk::ImageAspectFlags::STENCIL)
        && (!cleared_only || clear_s))
        .then(|| {
            let mut att = vk::RenderingAttachmentInfo::default()
                .image_view(target.ds_view)
                .image_layout(target.ds_layout)
                .load_op(if clear_s {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE);
            if clear_s {
                if let Some(vals) = clear_values {
                    att = att.clear_value(vals[MAX_COLOR_ATTACHMENTS]);
                }
            }
            att
        });

    let mut rendering_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: target.base.extent,
        })
        .layer_count(target.layers.max(1))
        .color_attachments(&color_atts[..slice_len]);
    if let Some(ref d) = depth_att {
        rendering_info = rendering_info.depth_attachment(d);
    }
    if let Some(ref s) = stencil_att {
        rendering_info = rendering_info.stencil_attachment(s);
    }
    // SAFETY: caller guarantees valid recording state, live views, and matching layouts.
    unsafe {
        device.checkpoint(cmd, CheckpointKind::RenderPass, 0);
        device.cmd_begin_rendering(cmd, &rendering_info);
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

/// Push descriptors in effect at Set 0 of one bind point.
pub(crate) struct PushedSet0 {
    /// `(set0_layout, a, b)` of the last push, where `a` and `b` are a content hash or
    /// the generation of the resolved uniform buffers and the pipeline they belong to.
    tag: (vk::DescriptorSetLayout, u64, u64),
    /// Bindings that were compared with what `tag` stands for.
    tagged_mask: u32,
    /// Bindings that `buffers` is valid for.
    valid_mask: u32,
    /// Pushed buffer descriptors, by binding.
    buffers: [vk::DescriptorBufferInfo; Self::BINDINGS],
}

impl PushedSet0 {
    /// Number of tracked bindings. Later ones are always pushed again.
    pub(crate) const BINDINGS: usize = 32;

    const fn new() -> Self {
        Self {
            tag: (vk::DescriptorSetLayout::null(), 0, 0),
            tagged_mask: 0,
            valid_mask: 0,
            buffers: [vk::DescriptorBufferInfo {
                buffer: vk::Buffer::null(),
                offset: 0,
                range: 0,
            }; Self::BINDINGS],
        }
    }

    /// Nothing is in effect anymore.
    const fn forget(&mut self) {
        self.tag = (vk::DescriptorSetLayout::null(), 0, 0);
        self.tagged_mask = 0;
        self.valid_mask = 0;
    }

    /// Start a push for `tag`. Earlier ones stay in effect under the same Set 0 layout.
    fn retag(&mut self, tag: (vk::DescriptorSetLayout, u64, u64)) {
        if self.tag.0 != tag.0 {
            self.valid_mask = 0;
        }
        self.tag = tag;
        self.tagged_mask = 0;
    }

    /// Whether any tracked binding is in effect.
    pub(crate) const fn has_any(&self) -> bool {
        self.valid_mask != 0
    }

    /// `(tag, verified_mask)` of the currently pushed Set 0 state, where
    /// `verified_mask` is the bitmask of bindings verified against `tag` and
    /// currently valid in `buffers`.
    #[inline]
    pub(crate) const fn state(&self) -> ((vk::DescriptorSetLayout, u64, u64), u32) {
        (self.tag, self.tagged_mask & self.valid_mask)
    }

    /// Mark `clean_mask` (previously verified bindings whose buffer ranges did
    /// not change since the prior generation) as still verified under the
    /// current tag.
    #[inline]
    pub(crate) const fn preserve_verified(&mut self, clean_mask: u32) {
        self.tagged_mask |= clean_mask & self.valid_mask;
    }

    /// Forget the buffers, because something else was pushed.
    pub(crate) const fn invalidate_buffers(&mut self) {
        self.valid_mask = 0;
    }

    /// Track `info` as pushed to `binding`, returning whether it still has to be.
    pub(crate) fn update(&mut self, binding: u32, info: vk::DescriptorBufferInfo) -> bool {
        let Some(slot) = self.buffers.get_mut(binding as usize) else {
            return true;
        };
        let bit = 1u32 << binding;
        if self.valid_mask & bit != 0
            && slot.buffer == info.buffer
            && slot.offset == info.offset
            && slot.range == info.range
        {
            return false;
        }
        self.valid_mask |= bit;
        *slot = info;
        true
    }
}

/// Compute the first set index (`0..=8`) where `old_layouts` and `new_layouts`
/// diverge (Vulkan §13.2.2 pipeline layout prefix compatibility).
#[inline]
fn first_layout_mismatch(
    old_layouts: &[vk::DescriptorSetLayout; 8],
    new_layouts: &[vk::DescriptorSetLayout],
) -> usize {
    let mut k = 0usize;
    while k < 8 {
        let next = new_layouts
            .get(k)
            .copied()
            .unwrap_or(vk::DescriptorSetLayout::null());
        if old_layouts[k] != next {
            break;
        }
        k += 1;
    }
    k
}

/// Update tracked pipeline layout and per-set layouts on layout transition,
/// clearing ONLY `bound_sets[k..]` starting at the first layout mismatch `k`
/// per Vulkan §13.2.2 prefix compatibility (and forgetting `bound_push0` only
/// when set 0 itself mismatched).
#[inline]
fn sync_bound_layout(
    bound_layout: &mut vk::PipelineLayout,
    bound_set_layouts: &mut [vk::DescriptorSetLayout; 8],
    bound_sets: &mut [vk::DescriptorSet; 8],
    bound_push0: &mut PushedSet0,
    layout: vk::PipelineLayout,
    set_layouts: &[vk::DescriptorSetLayout],
) -> usize {
    if *bound_layout == layout {
        return bound_sets.len();
    }
    let mismatch = first_layout_mismatch(bound_set_layouts, set_layouts);
    *bound_layout = layout;
    for (i, dst) in bound_set_layouts.iter_mut().enumerate() {
        *dst = set_layouts
            .get(i)
            .copied()
            .unwrap_or(vk::DescriptorSetLayout::null());
    }
    if mismatch < bound_sets.len() {
        bound_sets[mismatch..].fill(vk::DescriptorSet::null());
    }
    if mismatch == 0 {
        bound_push0.forget();
    }
    mismatch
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
    use std::cell::Cell;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use ash::vk;
    use ryujinx_graphics_gal::BufferHandle;

    use super::{
        BarrierDirtyFlags, BindlessDescriptor, BindlessElement, BindlessRing, BindlessRingKey,
        BindlessRings, BindlessSlot, BindlessSource, BindlessVersion, CommandRecorder,
        DeferredResource, EARLY_KICK_IDLE_MIN_CMDS, EARLY_KICK_IDLE_MIN_INTERVAL,
        EARLY_KICK_MIN_CMDS, EARLY_KICK_MIN_INTERVAL, FastU64KeyMap, GUEST_STALL_KICK_MIN_CMDS,
        GUEST_STALL_KICK_MIN_CMDS_DISCRETE, IDLE_KICK_MIN_CMDS, PendingRenderPassClear,
        READBACK_DEFER_MAX_COMMANDS, READBACK_DEFER_MAX_TIME, READBACK_IDLE_FLUSH_INTERVAL,
        READBACK_MAX_SNAPSHOT_BYTES, READBACK_RING_CAPACITY, ReadbackWatchSignal,
        STRICT_DEFER_MAX_COMMANDS, STRICT_DEFER_MAX_TIME, SUBMIT_FAILURE, StrictDeferral,
        SubmitStep, compact_desc_refs, compute_descriptor_pool_sizes, prune_retired_syncs_map,
    };
    use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
    use crate::{VulkanDevice, VulkanPipeline, VulkanProgram, VulkanTexture};

    /// Keeps submissions from running on the GPU until they are released or the gate
    /// is dropped.
    ///
    /// They wait for a timeline semaphore, which the host may signal after
    /// `vkQueueSubmit`. Setting a `VkEvent` that late is not allowed
    /// (VUID-vkCmdWaitEvents-pEvents-09543) and hangs some drivers.
    struct GpuGate {
        device: Arc<VulkanDevice>,
        sem: vk::Semaphore,
        /// Value the last held submission waits for.
        held: Cell<u64>,
        /// Value signaled so far.
        released: Cell<u64>,
    }

    impl GpuGate {
        /// Returns `None` if the device has no timeline semaphores.
        fn new(device: &Arc<VulkanDevice>) -> Option<Self> {
            if device.timeline_semaphore() == vk::Semaphore::null() {
                return None;
            }
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
            // SAFETY: the device is live and supports timeline semaphores.
            let sem = unsafe { device.device().create_semaphore(&info, None) }
                .expect("create timeline semaphore");
            Some(Self {
                device: Arc::clone(device),
                sem,
                held: Cell::new(0),
                released: Cell::new(0),
            })
        }

        /// Hold back the next submission, and with it everything submitted later. The
        /// first one waits for the value 1, the second one for 2, and so on.
        fn hold(&self, rec: &mut CommandRecorder) {
            // An open command buffer makes sure that the wait is submitted, at the
            // latest when the gate is dropped.
            rec.ensure_recording(&self.device).expect("command buffer");
            self.held.set(self.held.get() + 1);
            rec.test_waits.push((
                self.sem,
                self.held.get(),
                vk::PipelineStageFlags::ALL_COMMANDS,
            ));
        }

        /// Submit a command buffer that is held back until the gate is dropped.
        fn submit(device: &Arc<VulkanDevice>) -> Option<Self> {
            let gate = Self::new(device)?;
            gate.hold(&mut device.recorder());
            device.flush().expect("submit");
            Some(gate)
        }

        /// Let the oldest held submission run.
        fn release(&self) {
            let value = self.released.get() + 1;
            assert!(value <= self.held.get(), "no submission is held");
            self.signal(value).expect("signal timeline semaphore");
        }

        fn signal(&self, value: u64) -> Result<(), vk::Result> {
            let info = vk::SemaphoreSignalInfo::default()
                .semaphore(self.sem)
                .value(value);
            // SAFETY: the semaphore is live, and its value only ever grows.
            unsafe { self.device.device().signal_semaphore(&info) }?;
            self.released.set(value);
            Ok(())
        }
    }

    impl Drop for GpuGate {
        fn drop(&mut self) {
            // Release everything before waiting, or a panicking test would block here.
            if self.released.get() < self.held.get() {
                let _ = self.signal(self.held.get());
            }
            let _ = self.device.flush_and_wait();
            // SAFETY: no submission references the semaphore anymore.
            unsafe { self.device.device().destroy_semaphore(self.sem, None) };
        }
    }

    /// A pipeline ready to draw a triangle once it has a render target.
    fn triangle_pipeline(device: &Arc<VulkanDevice>) -> (VulkanPipeline, VulkanProgram) {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{Pipeline, ShaderSource, ShaderStage, TargetLanguage};

        let source = |words: &[u32], stage| ShaderSource {
            code: None,
            binary_code: Some(words.iter().flat_map(|w| w.to_le_bytes()).collect()),
            stage,
            language: TargetLanguage::Spirv,
        };
        let shaders = [
            source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(device), &shaders).expect("program");
        let pipeline = VulkanPipeline::new(Arc::clone(device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        (pipeline, program)
    }

    #[test]
    fn hoisted_uploads_wait_for_uses_that_were_never_stamped() {
        use super::{ImageUseCell, UploadImage};
        use ryujinx_graphics_gal::Pipeline as _;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        let used = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("used");
        let fresh = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("fresh");
        used.upload(&[1; 8 * 8 * 4]).expect("upload");
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.draw(3, 1, 0, 0);
        device.flush_and_wait().expect("drain setup");

        pipeline.draw(3, 1, 0, 0);
        let mut rec = device.recorder();
        let mut follows = |texture: &VulkanTexture| {
            let image = UploadImage::tracked(texture.image(), ImageUseCell::of(texture));
            let aspect = vk::ImageAspectFlags::COLOR;
            let upload = rec
                .try_hoist_image_upload(&device, &image, aspect, texture.current_layout(), 16)
                .expect("the open pass does not use it");
            rec.cancel_hoisted_upload(upload);
            upload.follows
        };
        // All submissions that are known to use the image have retired, but the one that
        // shows it on the screen may not have.
        assert_eq!(
            follows(&used),
            (
                crate::device::image_access_stages(vk::ImageAspectFlags::COLOR),
                vk::AccessFlags::MEMORY_WRITE
            )
        );
        assert_eq!(
            follows(&fresh),
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty()
            )
        );
        drop(rec);
        device.flush_and_wait().expect("drain");
    }

    /// A queued clear of the attachments in `rp_key.clear_mask`.
    fn queued_clear(rp_key: RenderPassKey) -> PendingRenderPassClear {
        PendingRenderPassClear {
            target: super::RenderPassTarget::from_legacy(super::ActiveRenderPass {
                render_pass: vk::RenderPass::null(),
                rp_key,
                framebuffer: vk::Framebuffer::null(),
                extent: vk::Extent2D::default(),
            }),
            clear_values: [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1],
            color_cells: std::array::from_fn(|_| None),
            color_full_image: [false; MAX_COLOR_ATTACHMENTS],
            ds_cell: None,
            ds_full_image: false,
        }
    }

    /// Elements in each set of a [`BindlessRing`] that holds a [`FakeArray`].
    const FAKE_ARRAY_LEN: u32 = 64;

    /// A texture array without any Vulkan objects behind it.
    struct FakeArray {
        version: BindlessVersion,
        /// Raw view of each element that has one.
        views: BTreeMap<u32, u64>,
        /// Number and element of every change that is still known.
        changes: Vec<(u64, u32)>,
        /// Number of the last change that was forgotten.
        forgotten: u64,
        /// Elements that need another layout since the pin generation of any set, if
        /// that is known.
        pin_changes: Option<Vec<u32>>,
    }

    impl FakeArray {
        const DUMMY: BindlessDescriptor = BindlessDescriptor {
            view: 1,
            sampler: 2,
            layout: vk::ImageLayout::GENERAL,
        };

        /// An array with the view `100 + i` in each element `i` below `len`.
        fn new(len: u32) -> Self {
            let mut array = Self {
                version: BindlessVersion {
                    fingerprint: (0, 0),
                    mutation_seq: 0,
                    pin_generation: 1,
                },
                views: BTreeMap::new(),
                changes: Vec::new(),
                forgotten: 0,
                pin_changes: None,
            };
            for element in 0..len {
                array.set(element, 100 + u64::from(element));
            }
            array
        }

        /// Put `view` in `element`, or nothing if it is `0`.
        fn set(&mut self, element: u32, view: u64) {
            if view == 0 {
                self.views.remove(&element);
            } else {
                self.views.insert(element, view);
            }
            let seq = self.version.mutation_seq + 1;
            self.version.mutation_seq = seq;
            self.version.fingerprint = (seq, !seq);
            self.changes.push((seq, element));
        }

        fn forget_changes(&mut self) {
            self.changes.clear();
            self.forgotten = self.version.mutation_seq;
        }
    }

    impl BindlessSource for FakeArray {
        fn version(&self) -> BindlessVersion {
            self.version
        }

        fn binding(&self) -> u32 {
            0
        }

        fn descriptor_type(&self) -> vk::DescriptorType {
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        }

        fn has_variable_count(&self) -> bool {
            false
        }

        fn dummy(&self) -> BindlessDescriptor {
            Self::DUMMY
        }

        fn populated(&self) -> Vec<u32> {
            self.views.keys().copied().collect()
        }

        fn aliased(&self) -> Vec<u32> {
            Vec::new()
        }

        fn changed_since(&self, mutation_seq: u64) -> Option<Vec<u32>> {
            if mutation_seq < self.forgotten {
                return None;
            }
            let newer = self.changes.iter().filter(|(seq, _)| *seq > mutation_seq);
            Some(newer.map(|&(_, element)| element).collect())
        }

        fn pin_changes_since(&self, _since_pin_gen: u64) -> Option<Vec<u32>> {
            self.pin_changes.clone()
        }

        fn resolve(&self, elements: &[u32], resolved: &mut Vec<BindlessElement>) {
            let view = |element: &u32| self.views.get(element).copied();
            resolved.clear();
            resolved.extend(elements.iter().map(|element| BindlessElement {
                descriptor: BindlessDescriptor {
                    view: view(element).unwrap_or(Self::DUMMY.view),
                    ..Self::DUMMY
                },
                aliased: false,
                dead: false,
            }));
        }
    }

    /// Elements of `slot` to look at for `array`.
    fn outdated(slot: &BindlessSlot, array: &FakeArray) -> Vec<u32> {
        let mut elements = vec![u32::MAX];
        slot.outdated_elements(FAKE_ARRAY_LEN, array, &mut elements);
        elements
    }

    /// Bring `slot` up to date with `array`, and return the descriptors written.
    fn update_slot_writes(
        slot: &mut BindlessSlot,
        array: &FakeArray,
    ) -> Vec<(u32, BindlessDescriptor)> {
        let elements = outdated(slot, array);
        let mut resolved = Vec::new();
        array.resolve(&elements, &mut resolved);
        let mut writes = vec![(u32::MAX, FakeArray::DUMMY)];
        slot.apply(
            &elements,
            &resolved,
            array.dummy(),
            array.version(),
            &mut writes,
        );
        assert!(slot.is_current(&array.version()));
        writes
    }

    /// Bring `slot` up to date with `array`, and return the elements and views written.
    fn update_slot(slot: &mut BindlessSlot, array: &FakeArray) -> Vec<(u32, u64)> {
        let writes = update_slot_writes(slot, array);
        writes.iter().map(|&(i, new)| (i, new.view)).collect()
    }

    #[test]
    fn recycled_bindless_slots_only_get_what_changed_since_their_last_use() {
        let mut array = FakeArray::new(40);
        let mut ring = BindlessRing {
            slots: vec![BindlessSlot::new(vk::DescriptorSet::null()); 2],
            ..BindlessRing::default()
        };
        assert_eq!(update_slot(&mut ring.slots[0], &array).len(), 40);
        ring.slots[0].last_used_sub_id = 1;

        // Submission 1 still reads the first slot when the array changes.
        array.set(7, 900);
        assert!(!ring.slots[0].is_current(&array.version()));
        assert_eq!(ring.newest_retired_slot(0, None), Some(1));
        assert_eq!(update_slot(&mut ring.slots[1], &array).len(), 40);
        ring.slots[1].last_used_sub_id = 2;
        assert_eq!(ring.newest_retired_slot(0, None), None, "both in use");

        // The first slot missed two changes, the second one just the last.
        array.set(9, 901);
        assert_eq!(ring.newest_retired_slot(1, None), Some(0));
        assert_eq!(ring.newest_retired_slot(2, None), Some(1), "fewer writes");
        assert_eq!(
            update_slot(&mut ring.slots[0], &array),
            [(7, 900), (9, 901)]
        );
        let slot = &mut ring.slots[1];
        assert_eq!(update_slot(slot, &array), [(9, 901)]);

        // Changes that amount to nothing are looked at, but not written.
        array.set(9, 5);
        array.set(9, 901);
        assert_eq!(outdated(slot, &array), [9]);
        assert_eq!(update_slot(slot, &array), []);

        // Neither are elements that the set does not have.
        array.set(FAKE_ARRAY_LEN, 902);
        assert_eq!(update_slot(slot, &array), []);

        // An element that was emptied gets the dummy back.
        array.set(9, 0);
        assert_eq!(update_slot(slot, &array), [(9, FakeArray::DUMMY.view)]);
        assert_eq!(slot.written.len(), 39);
    }

    #[test]
    fn bindless_slots_that_are_not_filled_get_dummies_for_used_elements() {
        const DUMMY: u64 = FakeArray::DUMMY.view;
        let mut array = FakeArray::new(0);
        array.set(5, 105);
        // In use, but there is nothing to show.
        array.set(6, DUMMY);
        let mut slot = BindlessSlot::new_empty(vk::DescriptorSet::null());
        assert_eq!(
            update_slot(&mut slot, &array),
            [(0, DUMMY), (5, 105), (6, DUMMY)]
        );
        assert_eq!(update_slot(&mut slot, &array), []);

        // So do elements that were emptied, even if the set never had them.
        array.set(5, 0);
        array.set(7, 0);
        assert_eq!(update_slot(&mut slot, &array), [(5, DUMMY), (7, DUMMY)]);
        array.set(5, 0);
        assert_eq!(update_slot(&mut slot, &array), [], "has it already");
        array.set(0, 100);
        assert_eq!(update_slot(&mut slot, &array), [(0, 100)]);

        array.set(8, 108);
        array.forget_changes();
        assert_eq!(update_slot(&mut slot, &array), [(8, 108)]);
    }

    #[test]
    fn bindless_slots_check_every_element_if_the_changes_are_not_known() {
        let mut array = FakeArray::new(40);
        let mut slot = BindlessSlot::new(vk::DescriptorSet::null());
        assert_eq!(update_slot(&mut slot, &array).len(), 40);

        // Any image may need another layout now.
        array.version.pin_generation += 1;
        assert!(!slot.is_current(&array.version()));
        assert_eq!(outdated(&slot, &array).len(), 40);
        assert_eq!(update_slot(&mut slot, &array), []);

        // Includes elements that only the set still has.
        array.set(3, 900);
        array.set(39, 0);
        array.forget_changes();
        assert_eq!(outdated(&slot, &array).len(), 40);
        assert_eq!(
            update_slot(&mut slot, &array),
            [(3, 900), (39, FakeArray::DUMMY.view)]
        );
    }

    #[test]
    fn bindless_slots_only_look_at_elements_whose_image_was_pinned() {
        use super::BindlessScan;

        let mut array = FakeArray::new(40);
        let mut ring = BindlessRing {
            slots: vec![BindlessSlot::new(vk::DescriptorSet::null())],
            ..BindlessRing::default()
        };
        let scan = |slot: &BindlessSlot, array: &FakeArray| {
            slot.outdated_elements(FAKE_ARRAY_LEN, array, &mut Vec::new())
        };
        array.pin_changes = Some(Vec::new());
        assert_eq!(scan(&ring.slots[0], &array), BindlessScan::New);
        assert_eq!(ring.ready_slot(&array.version(), &array, None), None);
        assert_eq!(update_slot(&mut ring.slots[0], &array).len(), 40);

        // Another array's image was pinned: the set is as good as before.
        array.version.pin_generation += 1;
        assert!(!ring.slots[0].is_current(&array.version()));
        assert_eq!(ring.ready_slot(&array.version(), &array, None), Some(0));
        assert_eq!(outdated(&ring.slots[0], &array), [0_u32; 0]);

        // One of its own images was, and an element changed as well.
        array.pin_changes = Some(vec![5]);
        assert_eq!(ring.ready_slot(&array.version(), &array, None), None);
        array.set(3, 900);
        assert_eq!(scan(&ring.slots[0], &array), BindlessScan::Changes);
        assert_eq!(outdated(&ring.slots[0], &array), [3, 5]);
        assert_eq!(update_slot(&mut ring.slots[0], &array), [(3, 900)]);

        // Everything may have been.
        array.version.pin_generation += 1;
        array.pin_changes = None;
        assert_eq!(ring.ready_slot(&array.version(), &array, None), None);
        assert_eq!(scan(&ring.slots[0], &array), BindlessScan::PinsUnknown);

        array.pin_changes = Some(Vec::new());
        array.set(4, 901);
        array.forget_changes();
        assert_eq!(scan(&ring.slots[0], &array), BindlessScan::ChangesUnknown);
    }

    #[test]
    fn avoided_bindless_sets_are_left_alone_and_another_one_is_updated() {
        use ash::vk::Handle as _;

        let set = vk::DescriptorSet::from_raw;
        let mut array = FakeArray::new(40);
        let mut ring = BindlessRing {
            slots: vec![BindlessSlot::new(set(11)), BindlessSlot::new(set(12))],
            ..BindlessRing::default()
        };
        assert_eq!(update_slot(&mut ring.slots[0], &array).len(), 40);
        let version = array.version();
        assert_eq!(ring.ready_slot(&version, &array, None), Some(0));
        assert_eq!(ring.ready_slot(&version, &array, Some(set(12))), Some(0));
        assert_eq!(ring.ready_slot(&version, &array, Some(set(11))), None);

        // The second set is picked right away, so that nothing is written in vain.
        assert_eq!(ring.newest_retired_slot(0, None), Some(0));
        assert_eq!(ring.newest_retired_slot(0, Some(set(11))), Some(1));
        assert_eq!(update_slot(&mut ring.slots[1], &array).len(), 40);
        assert_eq!(ring.ready_slot(&version, &array, Some(set(11))), Some(1));

        // From then on, they take turns, and each only gets what it missed.
        array.set(7, 900);
        assert_eq!(ring.newest_retired_slot(0, Some(set(12))), Some(0));
        assert_eq!(update_slot(&mut ring.slots[0], &array), [(7, 900)]);
        assert_eq!(ring.newest_retired_slot(0, Some(set(11))), Some(1));
        assert_eq!(update_slot(&mut ring.slots[1], &array), [(7, 900)]);

        ring.slots[1].last_used_sub_id = 1;
        assert_eq!(ring.newest_retired_slot(0, Some(set(11))), None, "in use");
    }

    #[test]
    fn destroyed_views_are_written_again_even_if_their_handle_is_reused() {
        use super::DeferredResource;
        use ash::vk::Handle as _;

        let destroy = |rings: &mut BindlessRings, view: u64| {
            rings.invalidate(&DeferredResource::ImageView(vk::ImageView::from_raw(view)));
        };
        let array = FakeArray::new(40);
        let key = BindlessRingKey {
            array_id: 1,
            layout: vk::DescriptorSetLayout::null(),
            count: FAKE_ARRAY_LEN,
            alt: false,
        };
        let mut slot = BindlessSlot::new(vk::DescriptorSet::null());
        let writes = update_slot_writes(&mut slot, &array);

        let mut rings = BindlessRings::default();
        rings.track(key, &array, &writes);
        assert_eq!(rings.ref_count, 40, "dummy samplers are not tracked");
        let ring = BindlessRing {
            slots: vec![slot],
            ..BindlessRing::default()
        };
        rings.rings.insert(key, ring);

        destroy(&mut rings, 5000);
        assert!(rings.rings[&key].slots[0].is_current(&array.version()));

        // The array has a new view with the same handle by the time it is used again.
        destroy(&mut rings, 103);
        assert_eq!(rings.ref_count, 39);
        let slot = &mut rings.rings.get_mut(&key).expect("ring").slots[0];
        assert!(!slot.is_current(&array.version()));
        assert_eq!(update_slot(slot, &array), [(3, 103)]);

        // Handles that no set holds anymore are forgotten.
        slot.written.remove(&4);
        rings.compact_refs();
        assert_eq!(rings.ref_count, 38);
        assert!(!rings.image_views.contains_key(&104));
        assert!(rings.image_views.contains_key(&105));
    }

    #[test]
    fn bindless_pools_and_copies_fit_the_heap_and_skip_destroyed_elements() {
        use super::{bindless_copy_ranges, bindless_element_ranges, bindless_pool_sets};

        let ranges = |count: u32, skipped: &[u32]| -> Vec<(u32, u32)> {
            bindless_copy_ranges(count, skipped)
                .iter()
                .map(|range| (range.start, range.end))
                .collect()
        };
        assert_eq!(ranges(8, &[7, 0, 3, 3]), [(1, 3), (4, 7)]);
        assert_eq!(ranges(4, &[]), [(0, 4)]);
        assert_eq!(ranges(2, &[0, 1]), []);
        assert_eq!(
            bindless_element_ranges(vec![9, 0, 4, 3, 5]),
            [0..1, 3..6, 9..10]
        );

        assert_eq!(bindless_pool_sets(1024, 1_000_000, 0, 0), 8);
        assert_eq!(bindless_pool_sets(65_536, 1_000_000, 0, 0), 1);
        assert_eq!(bindless_pool_sets(16_383, 8_000_000, 0, 0), 8);
        assert_eq!(bindless_pool_sets(16_384, 2_000_000, 0, 0), 4, "large");
        assert_eq!(bindless_pool_sets(65_536, 8_000_000, 0, 0), 4, "large");
        assert_eq!(bindless_pool_sets(65_536, 65_536, 0, 0), 1);
        assert_eq!(bindless_pool_sets(65_536, 65_536, 1, 0), 0, "heap is full");
        assert_eq!(
            bindless_pool_sets(65_536, 1_000_000, 450_000, 450_000),
            0,
            "rings leave half of the heap to others"
        );
    }

    #[test]
    fn snapshots_wait_for_the_open_pass_unless_it_writes_buffers() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        let contents: [u8; 256] = std::array::from_fn(|i| u8::try_from(i).expect("byte"));
        renderer.set_buffer_data(buf, 0, &contents);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");
        device.recorder().early_kick_enabled = Some(false);

        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let snapshot = |offset: usize, size: usize| {
            let tx = tx.clone();
            assert!(renderer.snapshot_buffer_for_readback(
                buf,
                offset,
                size,
                1,
                Box::new(move |bytes| {
                    let _ = tx.send(bytes.to_vec());
                }),
            ));
        };

        // Nothing in the pass writes buffers, so it can go on.
        pipeline.draw(3, 1, 0, 0);
        super::ENDED_PASSES.with(|c| c.set(0));
        snapshot(0, 64);
        snapshot(128, 32);
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(ended_passes(), 0);
        {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            assert_eq!(rec.pending_readback_copies.len(), 2);

            // A draw that may write the buffer has to come after the copies.
            rec.finish_snapshots_before_buffer_writes(&device);
            assert!(!rec.has_active_render_pass());
            assert!(rec.pending_readback_copies.is_empty());
            rec.finish_snapshots_before_buffer_writes(&device);
            drop(rec);
        }
        assert_eq!(ended_passes(), 1);

        // The end of the submission records what is left.
        pipeline.draw(3, 1, 0, 0);
        snapshot(200, 8);
        assert_eq!(device.recorder().pending_readback_copies.len(), 1);
        assert_eq!(ended_passes(), 1);
        device.flush_and_wait().expect("drain snapshots");
        for range in [0..64, 128..160, 200..208] {
            let got = rx.recv_timeout(Duration::from_secs(5)).expect("snapshot");
            assert_eq!(got, contents[range]);
        }

        // Writes in the pass itself have to be visible to the snapshot.
        for transform_feedback in [false, true] {
            pipeline.draw(3, 1, 0, 0);
            let mut rec = device.recorder();
            if transform_feedback {
                rec.note_transform_feedback_writes();
            } else {
                rec.note_graphics_shader_writes();
            }
            drop(rec);
            snapshot(0, 16);
            let rec = device.recorder();
            assert!(!rec.has_active_render_pass());
            assert!(rec.pending_readback_copies.is_empty());
            drop(rec);
        }
        device.flush_and_wait().expect("drain");
        renderer.delete_buffer(buf);
    }

    #[test]
    fn full_barrier_in_pass_detects_xfb_and_prior_pass_writes_and_drains_readbacks() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        let contents: [u8; 256] = std::array::from_fn(|i| u8::try_from(i).expect("byte"));
        renderer.set_buffer_data(buf, 0, &contents);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");
        device.recorder().early_kick_enabled = Some(false);

        // 1. Transform feedback writes in an open pass arm `open_pass_has_self_hazard()`.
        pipeline.draw(3, 1, 0, 0);
        {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            assert!(!rec.open_pass_has_self_hazard());
            rec.note_transform_feedback_writes();
            assert!(
                rec.open_pass_has_self_hazard(),
                "transform feedback writes must arm open_pass_has_self_hazard"
            );
            rec.end_render_pass(&device);
        }

        // 2. Prior-pass `gfx_shader_writes_unsynced` is cleared by the dynamic-
        //    rendering inter-pass barrier (which already orders ALL_GRAPHICS |
        //    COMPUTE | TRANSFER writes -> reads+writes), whereas on legacy
        //    `VkRenderPass` it persists into the next pass and arms
        //    `open_pass_has_self_hazard()`.
        pipeline.draw(3, 1, 0, 0);
        {
            let mut rec = device.recorder();
            rec.note_graphics_shader_writes();
            rec.end_render_pass(&device);
            let has_unsynced = rec.has_unsynced_graphics_writes();
            drop(rec);
            assert!(has_unsynced);
        }
        pipeline.draw(3, 1, 0, 0);
        {
            let rec = device.recorder();
            let active = rec.has_active_render_pass();
            let is_dynamic_rendering = rec
                .active_render_pass()
                .is_some_and(|rp| rp.render_pass == vk::RenderPass::null());
            let rp_writes = rec.rp_shader_writes;
            let has_unsynced = rec.has_unsynced_graphics_writes();
            let self_hazard = rec.open_pass_has_self_hazard();
            drop(rec);
            assert!(active);
            assert!(!rp_writes);
            if is_dynamic_rendering {
                assert!(
                    !has_unsynced,
                    "DR inter-pass barrier must clear prior-pass gfx_shader_writes_unsynced"
                );
                assert!(!self_hazard);
            } else {
                assert!(has_unsynced);
                assert!(
                    self_hazard,
                    "legacy render pass must preserve prior-pass gfx_shader_writes_unsynced"
                );
            }
        }

        // 3. With a pending readback queued during this clean-for-buffers pass
        //    (`!rp_shader_writes && !rp_transform_feedback`), requesting a full
        //    barrier in-pass while an unsynced graphics write hazard is active
        //    and flushing it (dynamic rendering split) MUST drain
        //    `pending_readback_copies` outside the pass, forget `bound_graphics_push0`,
        //    and deliver the exact snapshot bytes.
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        assert!(renderer.snapshot_buffer_for_readback(
            buf,
            0,
            64,
            1,
            Box::new(move |bytes| {
                let _ = tx.send(bytes.to_vec());
            }),
        ));
        {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            assert_eq!(rec.pending_readback_copies.len(), 1);
            rec.gfx_shader_writes_unsynced = true;
            assert!(rec.open_pass_has_self_hazard());
            rec.bound_graphics_push0.valid_mask = 1;
            assert!(rec.bound_graphics_push0.has_any());
            rec.request_full_barrier_in_pass();
            let is_dynamic_rendering = rec
                .active_render_pass()
                .is_some_and(|rp| rp.render_pass == vk::RenderPass::null());
            rec.flush_pending_full_barrier_in_pass(&device);
            let active = rec.has_active_render_pass();
            let empty_readbacks = rec.pending_readback_copies.is_empty();
            let unsynced = rec.has_unsynced_graphics_writes();
            let push0_any = rec.bound_graphics_push0.has_any();
            drop(rec);
            if is_dynamic_rendering {
                assert!(
                    active,
                    "dynamic rendering pass must reopen after in-pass full barrier"
                );
                assert!(
                    empty_readbacks,
                    "pending_readback_copies must drain while outside dynamic rendering"
                );
                assert!(!unsynced);
                assert!(!push0_any);
            }
        }

        device.flush_and_wait().expect("drain snapshots");
        let got = rx.recv_timeout(Duration::from_secs(5)).expect("snapshot");
        assert_eq!(got, contents[0..64]);
        renderer.delete_buffer(buf);
    }

    /// Resources that wait for a submission to finish.
    fn deferred_count(device: &VulkanDevice) -> usize {
        let rec = device.recorder();
        rec.slots.iter().map(|slot| slot.deferred.len()).sum()
    }

    fn delete_new_buffer(device: &VulkanDevice) {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC;
        let location = device.host_buffer_location();
        let (buffer, allocation) = device
            .create_host_buffer(16, usage, location)
            .expect("buffer");
        device.defer_drop(DeferredResource::Buffer(buffer, Some(allocation)), 16);
    }

    #[test]
    fn cleanup_sync_waits_until_deleted_resources_are_destroyed() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let Some(gate) = GpuGate::new(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        gate.hold(&mut device.recorder());
        delete_new_buffer(&device);
        let submission = device.recorder().flush(&device).expect("submit");
        device.recorder().create_sync(&device, 3, true);
        let syncs = || {
            (
                device.highest_retired_sync_fast(),
                device.cleanup_sync_fast(),
            )
        };
        assert_eq!(syncs(), (0, 0));

        // The GPU is done then, but the buffer is still there.
        gate.release();
        device
            .wait_submission(submission.expect("submission"))
            .expect("wait");
        assert_eq!(syncs(), (3, 0));
        assert_eq!(deferred_count(&device), 1);

        device.recorder().reclaim(&device, false).expect("reclaim");
        assert_eq!(deferred_count(&device), 0);
        assert_eq!(syncs(), (3, 3));
    }

    #[test]
    fn resources_of_failed_submissions_wait_for_the_one_before() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let Some(gate) = GpuGate::submit(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        let delete_and_fail = || {
            device
                .recorder()
                .ensure_recording(&device)
                .expect("command buffer");
            delete_new_buffer(&device);
            SUBMIT_FAILURE.set(Some(SubmitStep::QueueSubmit));
            let result = device.recorder().flush(&device);
            result.expect_err("out of memory");
        };
        delete_and_fail();
        {
            let mut rec = device.recorder();
            let held = *rec.queued.back().expect("held submission");
            assert_eq!(rec.slots[held].deferred.len(), 1);
            rec.create_sync(&device, 5, true);
        }
        assert_eq!(
            (deferred_count(&device), device.cleanup_sync_fast()),
            (1, 0)
        );
        gate.release();
        device.flush_and_wait().expect("drain");
        assert_eq!(
            (deferred_count(&device), device.cleanup_sync_fast()),
            (0, 5)
        );

        // There is nothing to wait for now.
        delete_and_fail();
        assert_eq!(deferred_count(&device), 0);
    }

    #[test]
    fn independent_dispatches_only_wait_for_what_came_before_their_batch() {
        use super::{ComputeAccesses, take_recorded_barrier_count};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // Every dispatch writes the same buffer.
        let mut accesses = ComputeAccesses::default();
        accesses.add_buffer(1, 0, 256, true);
        let dispatch = |rec: &mut CommandRecorder| {
            let _ = rec
                .prepare_compute_barriers(
                    &device,
                    &accesses,
                    1,
                    vk::PipelineStageFlags::empty(),
                    vk::PipelineStageFlags::empty(),
                    &[],
                )
                .expect("compute barriers");
            rec.mark_compute_dispatched();
            take_recorded_barrier_count()
        };

        let mut rec = device.recorder();
        let _ = take_recorded_barrier_count();
        assert_eq!(dispatch(&mut rec), 1);
        assert_eq!(dispatch(&mut rec), 1, "same buffer");

        rec.set_independent_compute_batch(true);
        assert_eq!(dispatch(&mut rec), 1, "waits for the ones before the batch");
        assert_eq!(dispatch(&mut rec), 0);
        rec.set_independent_compute_batch(true);
        assert_eq!(dispatch(&mut rec), 0, "still the same batch");

        // A barrier of the guest counts even inside a batch.
        rec.request_texture_barrier(false);
        assert_eq!(dispatch(&mut rec), 1);
        assert_eq!(dispatch(&mut rec), 0);

        // So does anything else that was recorded in between.
        rec.flush_compute_post_barrier(&device);
        assert_eq!(take_recorded_barrier_count(), 1);
        assert_eq!(dispatch(&mut rec), 1);
        assert_eq!(dispatch(&mut rec), 0);

        rec.set_independent_compute_batch(false);
        assert_eq!(dispatch(&mut rec), 1, "waits for the whole batch");
        assert_eq!(dispatch(&mut rec), 1);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
    }

    #[test]
    fn blocked_guest_gets_the_open_command_buffer_submitted() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");
        device.recorder().early_kick_enabled = Some(false);
        device.recorder().early_kick_integrated = true;

        let record = |rec: &mut CommandRecorder, count: u32| {
            for _ in 0..count {
                rec.note_command(&device).expect("note command");
            }
        };
        let key = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        );
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("command buffer");
            let open = rec.current_submission_id();
            record(&mut rec, GUEST_STALL_KICK_MIN_CMDS - 1);
            let waiting = device.enter_sync_wait();
            rec.kick_for_blocked_guest(&device);
            assert_eq!(rec.current_submission_id(), open, "too little work");
            drop(waiting);

            record(&mut rec, 1);
            rec.kick_for_blocked_guest(&device);
            assert_eq!(rec.current_submission_id(), open, "nobody waits");

            let waiting = device.enter_sync_wait();
            rec.pending_clear = Some(queued_clear(key));
            rec.kick_for_blocked_guest(&device);
            assert_eq!(rec.current_submission_id(), open, "clear may still fuse");
            rec.pending_clear = None;
            rec.kick_for_blocked_guest(&device);
            assert_eq!(rec.current_submission_id(), open + 1);
            drop(waiting);
            drop(rec);
        }
        device.flush_and_wait().expect("drain");

        // Only the render thread knows that nothing more comes for an open pass.
        pipeline.draw(3, 1, 0, 0);
        let mut rec = device.recorder();
        let open = rec.current_submission_id();
        record(&mut rec, GUEST_STALL_KICK_MIN_CMDS);
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), open, "nobody waits");
        let waiting = device.enter_sync_wait();
        rec.kick_for_blocked_guest(&device);
        assert_eq!(rec.current_submission_id(), open, "pass was split");
        assert!(rec.has_active_render_pass());
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), open + 1);
        drop(waiting);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
    }

    #[test]
    fn a_blocked_guest_only_splits_a_pass_of_an_idle_discrete_gpu() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");
        device.recorder().early_kick_enabled = Some(false);
        device.recorder().early_kick_integrated = false;
        let draw = || {
            pipeline.draw(3, 1, 0, 0);
            let mut rec = device.recorder();
            for _ in 0..GUEST_STALL_KICK_MIN_CMDS_DISCRETE {
                rec.note_command(&device).expect("note command");
            }
            assert!(rec.has_active_render_pass());
            drop(rec);
            assert!(device.active_slot_has_work_fast());
        };

        draw();
        let waiting = device.enter_sync_wait();
        {
            let mut rec = device.recorder();
            assert!(!rec.should_kick_for_blocked_guest(&device, false));
            assert!(rec.should_kick_for_blocked_guest(&device, true));
            drop(rec);
        }
        device.flush_and_wait().expect("drain");

        let Some(_gate) = GpuGate::submit(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        draw();
        {
            let mut rec = device.recorder();
            assert!(!rec.gpu_is_idle(&device));
            for may_close_pass in [false, true] {
                assert!(!rec.should_kick_for_blocked_guest(&device, may_close_pass));
            }
            // It is about to run out of work, so the guest gets what a finished pass left.
            rec.end_render_pass(&device);
            assert!(rec.should_kick_for_blocked_guest(&device, false));
            drop(rec);
        }
        drop(waiting);
    }

    #[test]
    fn a_blocked_guest_does_not_split_the_work_of_a_discrete_gpu_into_small_pieces() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.flush_and_wait().expect("drain setup");
        let mut rec = device.recorder();
        rec.early_kick_enabled = Some(false);
        rec.ensure_recording(&device).expect("command buffer");
        assert_eq!(rec.active_cmd_count(), 0);
        let open = rec.current_submission_id();
        for _ in 0..GUEST_STALL_KICK_MIN_CMDS_DISCRETE.saturating_sub(1) {
            rec.note_command(&device).expect("note command");
        }
        let waiting = device.enter_sync_wait();
        for may_close_pass in [false, true] {
            rec.early_kick_integrated = false;
            assert!(!rec.should_kick_for_blocked_guest(&device, may_close_pass));
        }

        rec.early_kick_integrated = false;
        rec.kick_for_blocked_guest(&device);
        assert_eq!(rec.current_submission_id(), open);
        assert!(!device.active_slot_has_work_fast());
        while rec.active_cmd_count() < GUEST_STALL_KICK_MIN_CMDS_DISCRETE {
            assert!(!rec.should_kick_for_blocked_guest(&device, true));
            rec.note_command(&device).expect("note command");
        }
        assert!(device.active_slot_has_work_fast());
        assert!(rec.should_kick_for_blocked_guest(&device, false));
        rec.early_kick_integrated = true;
        assert!(rec.should_kick_for_blocked_guest(&device, false));
        rec.early_kick_integrated = false;

        // A sync that was put off is what the guest may be waiting for, on any GPU.
        rec.strict_flush_pending = Some(StrictDeferral {
            since: std::time::Instant::now(),
            max_time: STRICT_DEFER_MAX_TIME,
            max_cmds: STRICT_DEFER_MAX_COMMANDS,
            cmd_count: GUEST_STALL_KICK_MIN_CMDS,
            allow_mid_pass_split: true,
            is_readback_trailing: false,
            is_strict_sync: true,
        });
        rec.flush_deferred_if_outside_render_pass(&device);
        assert_eq!(rec.current_submission_id(), open + 1);
        drop(waiting);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
    }

    #[test]
    fn clears_fuse_only_with_passes_that_do_not_sample_the_cleared_attachment() {
        let key = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::D24_UNORM_S8_UINT,
            vk::SampleCountFlags::TYPE_1,
        );
        let fuses = |clear_mask: u16, general_subpass_mask: u16| {
            let clear = queued_clear(RenderPassKey { clear_mask, ..key });
            clear.fuses_with(&RenderPassKey {
                general_subpass_mask,
                ..key
            })
        };
        let (color0, depth, stencil, sampled_ds) = (1, 1 << 8, 1 << 9, 1 << 8);
        assert!(fuses(color0 | depth | stencil, 0));
        assert!(fuses(color0, sampled_ds));
        assert!(fuses(depth | stencil, color0));
        assert!(!fuses(color0, color0));
        assert!(!fuses(depth, sampled_ds));
        assert!(
            !fuses(stencil, sampled_ds),
            "stencil shares the depth image"
        );
        assert!(!fuses(color0 | stencil, sampled_ds));
    }

    #[test]
    fn deferred_strict_sync_is_overdue_after_a_few_commands_or_some_time() {
        use std::time::{Duration, Instant};

        let max_time = STRICT_DEFER_MAX_TIME;
        let sync = StrictDeferral {
            since: Instant::now(),
            max_time,
            max_cmds: STRICT_DEFER_MAX_COMMANDS,
            cmd_count: 100,
            allow_mid_pass_split: true,
            is_readback_trailing: false,
            is_strict_sync: true,
        };
        let last = 100 + STRICT_DEFER_MAX_COMMANDS - 1;
        let just_in_time = max_time.saturating_sub(Duration::from_nanos(1));
        assert!(!sync.is_overdue(last, just_in_time));
        assert!(sync.is_overdue(last + 1, Duration::ZERO));
        assert!(sync.is_overdue(100, max_time));

        // A readback sync joining brings both limits forward, counted from when it
        // joined. The next one in the burst leaves them alone.
        let mut joined = sync;
        joined.tighten_for_readback(110, Duration::from_micros(50));
        assert_eq!(joined.max_cmds, 10 + READBACK_DEFER_MAX_COMMANDS);
        assert_eq!(
            joined.max_time,
            Duration::from_micros(50) + READBACK_DEFER_MAX_TIME
        );
        let first = joined;
        joined.tighten_for_readback(120, Duration::from_micros(200));
        assert_eq!(joined.max_cmds, first.max_cmds);
        assert_eq!(joined.max_time, first.max_time);

        // It never outlives the limits of the strict sync that started the window.
        let mut late = sync;
        late.tighten_for_readback(last, just_in_time);
        assert_eq!(late.max_cmds, STRICT_DEFER_MAX_COMMANDS);
        assert_eq!(late.max_time, max_time);
    }

    #[test]
    fn overdue_strict_sync_is_submitted_from_inside_the_render_pass() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);

        pipeline.draw(3, 1, 0, 0);
        let deferred_in = {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            // A sync that arrived while the GPU was busy. Its age is kept out of
            // this test: a slow machine must not submit it early.
            rec.strict_flush_pending = Some(StrictDeferral {
                since: std::time::Instant::now() + std::time::Duration::from_secs(60),
                max_time: STRICT_DEFER_MAX_TIME,
                max_cmds: STRICT_DEFER_MAX_COMMANDS,
                cmd_count: rec.active_cmd_count(),
                allow_mid_pass_split: true,
                is_readback_trailing: false,
                is_strict_sync: true,
            });
            device.set_strict_flush_pending(true);
            rec.current_submission_id()
        };
        for _ in 1..STRICT_DEFER_MAX_COMMANDS {
            pipeline.draw(3, 1, 0, 0);
        }
        assert_eq!(device.current_submission_id_fast(), deferred_in);
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(device.current_submission_id_fast(), deferred_in + 1);
        assert!(!device.strict_flush_pending_fast());
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn early_kick_waits_for_a_target_switch_instead_of_splitting_the_pass() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let first = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("first target");
        let second = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("second target");
        device.flush_and_wait().expect("drain setup");

        let arm = || {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            rec.strict_flush_pending = Some(StrictDeferral {
                since: std::time::Instant::now(),
                max_time: STRICT_DEFER_MAX_TIME,
                max_cmds: STRICT_DEFER_MAX_COMMANDS,
                cmd_count: rec.active_cmd_count(),
                allow_mid_pass_split: false,
                is_readback_trailing: false,
                is_strict_sync: false,
            });
            device.set_strict_flush_pending(true);
            rec.current_submission_id()
        };

        // Overdue by both limits of a strict sync, yet the pass stays whole.
        pipeline.set_render_targets(&[Some(&first)], None);
        pipeline.draw(3, 1, 0, 0);
        let armed_in = arm();
        std::thread::sleep(STRICT_DEFER_MAX_TIME * 2);
        for _ in 0..STRICT_DEFER_MAX_COMMANDS + 8 {
            pipeline.draw(3, 1, 0, 0);
        }
        assert!(device.recorder().active_cmd_count() < super::MAX_COMMANDS_IN_RENDER_PASS);
        assert_eq!(device.current_submission_id_fast(), armed_in);
        assert!(device.recorder().has_active_render_pass());
        assert!(device.strict_flush_pending_fast());

        pipeline.set_render_targets(&[Some(&second)], None);
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(device.current_submission_id_fast(), armed_in + 1);
        assert!(!device.strict_flush_pending_fast());
        assert!(device.recorder().has_active_render_pass());

        // Once the GPU has other work, leaving the pass only drops the kick.
        device.flush_and_wait().expect("drain");
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            pipeline.draw(3, 1, 0, 0);
            let armed_in = arm();
            pipeline.set_render_targets(&[Some(&first)], None);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(device.current_submission_id_fast(), armed_in);
            assert!(!device.strict_flush_pending_fast());
        }
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn long_render_pass_arms_a_kick_only_while_the_gpu_is_idle() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");
        // Do not depend on the GPU of this machine.
        device.recorder().early_kick_enabled = Some(true);

        let draw_until = |count: u32| {
            while device.recorder().active_cmd_count() < count {
                pipeline.draw(3, 1, 0, 0);
            }
        };
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
            draw_until(EARLY_KICK_MIN_CMDS + 64);
            assert!(!device.strict_flush_pending_fast(), "the GPU is busy");
        }
        let sub_id = device.current_submission_id_fast();
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
        draw_until(EARLY_KICK_MIN_CMDS - 1);
        assert!(!device.strict_flush_pending_fast(), "too little work");
        draw_until(EARLY_KICK_MIN_CMDS + 64);
        assert!(
            device
                .recorder()
                .strict_flush_pending
                .is_some_and(|kick| !kick.allow_mid_pass_split)
        );
        assert_eq!(device.current_submission_id_fast(), sub_id);
        assert!(device.recorder().has_active_render_pass());
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn commands_outside_a_pass_are_kicked_early_unless_a_clear_is_queued() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.flush_and_wait().expect("drain setup");
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
        let mut rec = device.recorder();
        // Do not depend on the GPU of this machine.
        rec.early_kick_enabled = Some(true);
        rec.ensure_recording(&device).expect("command buffer");
        let sub_id = rec.current_submission_id();
        let start = rec.active_cmd_count();

        rec.pending_clear = Some(queued_clear(RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )));
        for _ in start..EARLY_KICK_MIN_CMDS + 32 {
            rec.note_command(&device).expect("note command");
        }
        assert!(rec.pending_clear.take().is_some(), "still free to fuse");
        assert_eq!(rec.current_submission_id(), sub_id);

        for _ in 0..31 {
            rec.note_command(&device).expect("note command");
        }
        assert_eq!(rec.current_submission_id(), sub_id);
        rec.note_command(&device).expect("note command");
        assert_eq!(rec.current_submission_id(), sub_id + 1);
        rec.flush_and_wait(&device).expect("drain");
    }

    #[test]
    fn early_kick_needs_a_discrete_gpu_and_some_time_since_the_last_submission() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.flush_and_wait().expect("drain setup");
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");

        rec.early_kick_enabled = Some(false);
        assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
        rec.early_kick_enabled = Some(true);
        rec.early_kick_integrated = false;
        assert!(rec.early_kick(&device, EARLY_KICK_MIN_CMDS));

        let before = rec.last_flush_instant;
        rec.flush_and_wait(&device).expect("submit");
        assert!(rec.last_flush_instant > before);
        // Kept out of reach of a slow machine.
        rec.last_flush_instant += std::time::Duration::from_secs(60);
        assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
        drop(rec);
    }

    #[test]
    fn an_idle_discrete_gpu_gets_its_work_sooner_than_a_busy_one() {
        use std::time::{Duration, Instant};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        device.flush_and_wait().expect("drain setup");
        let mut rec = device.recorder();
        // Do not depend on the GPU of this machine.
        rec.early_kick_enabled = Some(true);
        rec.early_kick_integrated = false;
        rec.ensure_recording(&device).expect("command buffer");
        std::thread::sleep(EARLY_KICK_IDLE_MIN_INTERVAL);
        assert!(rec.gpu_is_idle(&device));
        assert!(rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS));
        assert!(!rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS - 32));
        assert!(!rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS + 1));

        rec.early_kick_integrated = true;
        assert!(!rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS));
        rec.early_kick_integrated = false;
        rec.pending_clear = Some(queued_clear(RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )));
        assert!(!rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS));
        rec.pending_clear = None;

        // Kept out of reach of a slow machine.
        let submitted = rec.last_flush_instant;
        rec.last_flush_instant = Instant::now() + Duration::from_secs(60);
        assert!(!rec.early_kick(&device, EARLY_KICK_IDLE_MIN_CMDS));
        rec.last_flush_instant = submitted;
        drop(rec);

        let Some(_gate) = GpuGate::submit(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        for count in [EARLY_KICK_IDLE_MIN_CMDS, EARLY_KICK_MIN_CMDS - 32] {
            assert!(!rec.early_kick(&device, count));
        }
        drop(rec);
    }

    #[test]
    fn early_kick_outside_a_pass_keeps_a_busy_gpu_two_submissions_ahead() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        device.flush_and_wait().expect("drain setup");
        let Some(_gate) = GpuGate::submit(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
        let mut rec = device.recorder();
        // Do not depend on the GPU of this machine.
        rec.early_kick_enabled = Some(true);
        rec.early_kick_integrated = false;
        rec.ensure_recording(&device).expect("command buffer");
        assert!(!rec.gpu_is_idle(&device));
        assert_eq!(rec.queued.len(), 1);
        assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS - 32));
        assert!(rec.early_kick(&device, EARLY_KICK_MIN_CMDS));

        for expected_queued in 2..=super::EARLY_KICK_MAX_QUEUED {
            rec.flush(&device).expect("submit");
            rec.ensure_recording(&device).expect("command buffer");
            std::thread::sleep(EARLY_KICK_MIN_INTERVAL);
            assert_eq!(rec.queued.len(), expected_queued);
            if expected_queued < super::EARLY_KICK_MAX_QUEUED {
                assert!(rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
            } else {
                assert!(
                    !rec.early_kick(&device, EARLY_KICK_MIN_CMDS),
                    "the GPU has enough queued work"
                );
            }
        }
        drop(rec);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn readback_syncs_submit_at_once_on_an_idle_gpu_and_share_one_submission_on_a_busy_one() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");
        let snapshot =
            |sync_id| renderer.snapshot_buffer_for_readback(buf, 0, 256, sync_id, Box::new(|_| {}));
        let sync = |sync_id| device.recorder().create_sync(&device, sync_id, true);
        // Keeps the age of the deferral out of the test: a slow machine must not
        // submit it early.
        let deferral = || {
            let mut rec = device.recorder();
            let pending = rec.strict_flush_pending.as_mut().expect("deferred sync");
            pending.since = Instant::now() + Duration::from_secs(60);
            *pending
        };

        let sub_id = device.current_submission_id_fast();
        assert!(snapshot(1));
        sync(1);
        assert_eq!(
            device.current_submission_id_fast(),
            sub_id + 1,
            "the GPU is idle"
        );
        assert!(!device.strict_flush_pending_fast());
        device.flush_and_wait().expect("drain");

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };

            // Inside an open render pass on a lightly loaded GPU (`in_flight == 1 < 2`),
            // a strict sync carrying a readback submits immediately.
            pipeline.draw(3, 1, 0, 0);
            let sub_id = device.current_submission_id_fast();
            assert!(snapshot(2));
            sync(2);
            assert_eq!(device.current_submission_id_fast(), sub_id + 1);
            assert!(!device.strict_flush_pending_fast());
            assert_eq!(
                device.recorder().readback_watch.oldest_pending(),
                Some(sub_id)
            );

            // With `in_flight >= 2` (`gate` + `sub_id` queued) and a small open
            // render pass (`cmd_count < READBACK_SUBMIT_MIN_COMMANDS`), a readback
            // strict sync joining an ordinary deferred strict sync tightens the
            // deferral window (`READBACK_DEFER_MAX_COMMANDS` / `READBACK_DEFER_MAX_TIME`)
            // and still submits immediately on the next draw.
            pipeline.draw(3, 1, 0, 0);
            let sub_id = device.current_submission_id_fast();
            let (expected_cmds, expected_time) = device.recorder().strict_defer_limits(&device);
            sync(7);
            let strict = deferral();
            assert_eq!(strict.max_time, expected_time);
            assert_eq!(strict.max_cmds, expected_cmds);
            assert_eq!(device.current_submission_id_fast(), sub_id);
            assert!(snapshot(8));
            sync(8);
            assert_eq!(device.current_submission_id_fast(), sub_id);
            assert!(device.strict_flush_pending_fast());
            let tightened = deferral();
            assert_eq!(tightened.max_time, READBACK_DEFER_MAX_TIME);
            assert!(tightened.max_cmds <= 1 + READBACK_DEFER_MAX_COMMANDS);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(device.current_submission_id_fast(), sub_id + 1);
            assert!(!device.strict_flush_pending_fast());
            device.recorder().end_render_pass(&device);

            // Outside an open render pass, a readback strict sync submits right
            // away even on a busy GPU (`in_flight >= 2`) so waiting guests do not stall.
            let sub_id = device.current_submission_id_fast();
            assert!(snapshot(10));
            sync(10);
            assert_eq!(device.current_submission_id_fast(), sub_id + 1);
            assert!(!device.strict_flush_pending_fast());
        }
        assert_eq!(device.recorder().readback_watch.oldest_pending(), None);
        renderer.delete_buffer(buf);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn snapshots_without_a_strict_sync_wait_for_the_interval_while_the_gpu_is_busy() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");
        let snapshot = || renderer.snapshot_buffer_for_readback(buf, 0, 256, 1, Box::new(|_| {}));

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };
            assert!(snapshot());
            let mut rec = device.recorder();
            let sub_id = rec.current_submission_id();
            // Kept out of reach of a slow machine.
            rec.last_flush_instant = Instant::now() + Duration::from_secs(60);
            rec.flush_deferred_readback_or_strict(&device);
            assert_eq!(rec.current_submission_id(), sub_id);
            assert!(device.active_slot_has_readbacks_fast());

            rec.last_flush_instant = Instant::now();
            std::thread::sleep(READBACK_IDLE_FLUSH_INTERVAL);
            rec.flush_deferred_readback_or_strict(&device);
            assert_eq!(rec.current_submission_id(), sub_id + 1);
            assert!(!device.active_slot_has_readbacks_fast());
        }

        // An idle GPU gets them at once.
        device.flush_and_wait().expect("drain");
        assert!(snapshot());
        {
            let mut rec = device.recorder();
            let sub_id = rec.current_submission_id();
            rec.last_flush_instant = Instant::now() + Duration::from_secs(60);
            rec.flush_deferred_readback_or_strict(&device);
            assert_eq!(rec.current_submission_id(), sub_id + 1);
        }
        renderer.delete_buffer(buf);
    }

    #[test]
    fn idle_kick_never_splits_a_pass_or_a_queued_clear_or_submits_a_few_commands() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        device.flush_and_wait().expect("drain setup");
        assert!(!device.idle_kick_eligible_fast());

        {
            let mut rec = device.recorder();
            rec.early_kick_enabled = Some(false);
            rec.ensure_recording(&device).expect("command buffer");
            let sub_id = rec.current_submission_id();
            for _ in 1..IDLE_KICK_MIN_CMDS {
                rec.note_command(&device).expect("note command");
            }
            assert!(!device.idle_kick_eligible_fast());
            rec.flush_deferred_readback_or_strict(&device);
            assert_eq!(rec.current_submission_id(), sub_id, "too little work");
            rec.note_command(&device).expect("note command");
            drop(rec);
            assert!(device.idle_kick_eligible_fast());
        }

        // Opening a pass takes the flag back, ending it restores the flag.
        let sub_id = device.current_submission_id_fast();
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.draw(3, 1, 0, 0);
        let mut rec = device.recorder();
        assert!(rec.has_active_render_pass());
        assert!(!device.idle_kick_eligible_fast());
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), sub_id);
        assert!(rec.has_active_render_pass(), "the pass must stay whole");

        // Not even for an early kick: it stays armed until the pass ends.
        rec.strict_flush_pending = Some(StrictDeferral {
            since: std::time::Instant::now(),
            max_time: STRICT_DEFER_MAX_TIME,
            max_cmds: STRICT_DEFER_MAX_COMMANDS,
            cmd_count: rec.active_cmd_count(),
            allow_mid_pass_split: false,
            is_readback_trailing: false,
            is_strict_sync: false,
        });
        device.set_strict_flush_pending(true);
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), sub_id);
        assert!(device.strict_flush_pending_fast());
        rec.clear_strict_deferral(&device);

        rec.end_render_pass(&device);
        assert!(device.idle_kick_eligible_fast());

        rec.pending_clear = Some(queued_clear(RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )));
        rec.update_idle_kick_eligible(&device);
        assert!(!device.idle_kick_eligible_fast());
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), sub_id);
        assert!(rec.pending_clear.take().is_some(), "still free to fuse");

        rec.update_idle_kick_eligible(&device);
        assert!(device.idle_kick_eligible_fast());
        rec.flush_deferred_readback_or_strict(&device);
        assert_eq!(rec.current_submission_id(), sub_id + 1);
        assert!(!device.idle_kick_eligible_fast());
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
    }

    #[test]
    fn idle_timeout_has_two_tiers_and_does_not_lock_the_recorder() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::BackendRenderer;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        device.flush_and_wait().expect("drain setup");
        // The recorder lock is not reentrant: taking it below would deadlock.
        let rec = device.recorder();
        assert_eq!(renderer.strict_flush_idle_timeout(), None);
        device.set_idle_kick_eligible(true);
        let lazy = Some(Duration::from_millis(2));
        assert_eq!(renderer.strict_flush_idle_timeout(), lazy);
        device.set_idle_kick_eligible(false);
        device.set_active_slot_has_readbacks(true);
        assert_eq!(
            renderer.strict_flush_idle_timeout(),
            Some(READBACK_IDLE_FLUSH_INTERVAL)
        );
        device.note_guest_sync_waiter(1);
        assert_eq!(
            renderer.strict_flush_idle_timeout(),
            Some(Duration::from_micros(300))
        );
        device.note_guest_sync_waiter(-1);
        device.set_strict_flush_pending(true);
        assert_eq!(
            renderer.strict_flush_idle_timeout(),
            Some(Duration::from_micros(300))
        );
        device.set_strict_flush_pending(false);
        device.set_active_slot_has_readbacks(false);
        drop(rec);
    }

    #[test]
    fn back_to_back_snapshots_share_one_pre_barrier_until_something_else_is_recorded() {
        use super::take_recorded_barrier_count;
        use crate::VulkanRenderer;
        use crate::buffer::buffer_pipeline_stages;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let first = renderer.create_buffer(256, BufferAccess::DEFAULT);
        let second = renderer.create_buffer(256, BufferAccess::DEFAULT);
        renderer.set_buffer_data(first, 0, &[0x11; 256]);
        renderer.set_buffer_data(second, 0, &[0x22; 256]);
        device.flush_and_wait().expect("drain setup");
        device.recorder().early_kick_enabled = Some(false);

        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let snapshot = |buf| {
            let tx = tx.clone();
            assert!(renderer.snapshot_buffer_for_readback(
                buf,
                0,
                256,
                1,
                Box::new(move |bytes| {
                    let _ = tx.send(bytes.to_vec());
                }),
            ));
            take_recorded_barrier_count()
        };
        let _ = take_recorded_barrier_count();
        assert_eq!(snapshot(first), 1);
        assert_eq!(snapshot(second), 0, "covered by the first barrier");
        assert_eq!(snapshot(first), 0);

        // Any command may have written the next source.
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("command buffer");
            rec.note_command(&device).expect("note command");
        }
        assert_eq!(snapshot(first), 1);
        assert_eq!(snapshot(second), 0);

        // So does an upload, whose own post-barrier comes on top.
        {
            let (dst, _) = renderer
                .buffers()
                .vk_buffer_and_size(second)
                .expect("buffer");
            let stages = buffer_pipeline_stages(&device);
            let (_, cmd) = device
                .recorder()
                .begin_buffer_upload_in_batch(&device, dst, 0, 256, stages)
                .expect("upload batch");
            // SAFETY: `cmd` is recording outside a render pass and `dst` holds 256 bytes.
            unsafe {
                device.device().cmd_update_buffer(cmd, dst, 0, &[0x33; 256]);
            }
        }
        let _ = take_recorded_barrier_count();
        assert_eq!(snapshot(second), 2);
        assert_eq!(snapshot(first), 0);

        // The next command buffer starts over.
        device.flush().expect("submit");
        assert_eq!(snapshot(second), 1);

        device.flush_and_wait().expect("drain");
        for want in [0x11u8, 0x22, 0x11, 0x11, 0x22, 0x33, 0x11, 0x33] {
            let got = rx.recv_timeout(Duration::from_secs(5)).expect("snapshot");
            assert_eq!(got, [want; 256]);
        }
        renderer.delete_buffer(first);
        renderer.delete_buffer(second);
    }

    #[test]
    fn readback_watch_signal_ignores_submissions_without_snapshots() {
        let signal = ReadbackWatchSignal::new();
        assert_eq!(signal.oldest_pending(), None);
        // Only submissions 5 and 9 carry snapshots.
        signal.signal_target(5);
        signal.signal_target(9);
        assert_eq!(signal.wait_oldest_pending(), Some(5));
        signal.retire_through(4);
        assert_eq!(signal.wait_oldest_pending(), Some(5));
        signal.retire_through(5);
        assert_eq!(signal.wait_oldest_pending(), Some(9));
        signal.retire_through(8);
        assert_eq!(signal.wait_oldest_pending(), Some(9));
        signal.retire_through(12);
        assert_eq!(signal.oldest_pending(), None);

        signal.signal_target(13);
        signal.stop();
        assert_eq!(signal.wait_oldest_pending(), None);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)] // `rec` is held on purpose.
    fn polling_an_unfinished_readback_does_not_lock_the_recorder() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 1, Box::new(|_| {})));
            device.flush().expect("submit");

            let rec = device.recorder();
            let signal = rec.readback_watch_signal();
            assert!(signal.oldest_pending().is_some());
            let (tx, rx) = mpsc::channel();
            let polled = std::thread::scope(|scope| {
                scope.spawn(|| {
                    let _ = tx.send(super::poll_retired_readbacks(&device, &signal).is_ok());
                });
                let polled = rx.recv_timeout(Duration::from_secs(5));
                drop(rec);
                polled
            });
            assert_eq!(polled, Ok(true));
            assert!(signal.oldest_pending().is_some(), "the GPU is still busy");
        }
        renderer.delete_buffer(buf);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)] // `rec` is held on purpose.
    fn readback_ring_is_reclaimed_while_the_recorder_is_busy() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        renderer.set_buffer_data(buf, 0, &[0x5A; 256]);
        {
            let Some(gate) = GpuGate::new(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };
            eprintln!("[DBG] 1: before gate.hold");
            gate.hold(&mut device.recorder());
            let (tx, rx) = mpsc::channel::<Vec<u8>>();
            eprintln!("[DBG] 2: before snapshot");
            assert!(renderer.snapshot_buffer_for_readback(
                buf,
                0,
                256,
                1,
                Box::new(move |bytes| {
                    let _ = tx.send(bytes.to_vec());
                }),
            ));
            eprintln!("[DBG] 3: before flush");
            device.flush().expect("submit");
            eprintln!("[DBG] 4: before recorder lock");
            let rec = device.recorder();
            let ring = rec.readback_ring();
            eprintln!("[DBG] 5: before asserts");
            {
                let guard = ring.lock();
                assert_eq!(guard.live_spans.len(), 1);
                assert_eq!(guard.pending_retires.len(), 1);
            }
            eprintln!("[DBG] 6: before gate.release");
            gate.release();
            eprintln!("[DBG] 7: before recv_timeout");
            let got = rx.recv_timeout(Duration::from_secs(5));
            eprintln!("[DBG] 8: got={:?}", got.as_ref().map(Vec::len));
            let left = {
                let guard = ring.lock();
                (guard.live_spans.len(), guard.pending_retires.len())
            };
            eprintln!("[DBG] 9: left={left:?}");
            drop(rec);
            assert_eq!(got, Ok(vec![0x5A; 256]));
            assert_eq!(left, (0, 0));
            eprintln!("[DBG] 10: leaving gate scope");
        }
        eprintln!("[DBG] 11: after gate drop");
        renderer.delete_buffer(buf);
        eprintln!("[DBG] 12: exiting test");
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn long_command_buffers_with_readbacks_are_submitted_to_a_busy_gpu() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(256, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };
            let sub_id = device.current_submission_id_fast();
            {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("command buffer");
                let idx = rec.active_slot.expect("active slot");
                rec.slots[idx].cmd_count = 32;
                // Nobody reads anything back yet, so this one can wait.
                rec.create_sync(&device, 1, true);
                let pending = rec.strict_flush_pending.as_mut().expect("deferred sync");
                // A slow machine must not submit it early.
                pending.since = Instant::now() + Duration::from_secs(60);
            }
            assert_eq!(device.current_submission_id_fast(), sub_id);

            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 2, Box::new(|_| {})));
            assert_eq!(device.current_submission_id_fast(), sub_id);
            device.recorder().create_sync(&device, 2, true);
            assert_eq!(device.current_submission_id_fast(), sub_id + 1);
            assert!(!device.strict_flush_pending_fast());
            assert_eq!(
                device.recorder().readback_watch.oldest_pending(),
                Some(sub_id)
            );
        }
        renderer.delete_buffer(buf);
    }

    #[test]
    fn readback_watcher_retires_each_snapshot_without_a_frame_or_sync_wait() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::sync::mpsc;
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let Some(gate) = GpuGate::new(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        let buf = renderer.create_buffer(512, BufferAccess::DEFAULT);
        renderer.set_buffer_data(buf, 0, &[0x11; 256]);
        renderer.set_buffer_data(buf, 256, &[0x22; 256]);
        device.flush_and_wait().expect("drain setup");
        let signal = device.recorder().readback_watch_signal();

        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let submit_snapshot = |offset: usize| {
            gate.hold(&mut device.recorder());
            let tx = tx.clone();
            assert!(renderer.snapshot_buffer_for_readback(
                buf,
                offset,
                256,
                1,
                Box::new(move |bytes| {
                    let _ = tx.send(bytes.to_vec());
                }),
            ));
            device.flush().expect("submit");
        };
        let receive = |name: &str| {
            rx.recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|err| {
                    // SAFETY: the timeline semaphore of the device is live.
                    let timeline = unsafe {
                        device
                            .device()
                            .get_semaphore_counter_value(device.timeline_semaphore())
                    };
                    let watched = signal.state.lock().pending.clone();
                    let snapshots = super::PENDING_READBACK_SNAPSHOTS
                        .load(std::sync::atomic::Ordering::Acquire);
                    panic!(
                        "{name} snapshot: {err}; GPU timeline counter: {timeline:?}, \
                         submissions left to the watcher: {watched:?}, \
                         pending snapshots (all devices): {snapshots}"
                    );
                })
        };
        submit_snapshot(0);
        submit_snapshot(256);
        assert!(rx.try_recv().is_err(), "nothing was copied yet");
        // Nothing touches the renderer from here on: only the watcher can deliver.
        gate.release();
        assert_eq!(receive("first"), [0x11; 256]);
        assert!(
            rx.try_recv().is_err(),
            "the second copy was still held back"
        );
        gate.release();
        assert_eq!(receive("second"), [0x22; 256]);
        renderer.delete_buffer(buf);
    }

    #[test]
    fn compact_desc_refs_drops_evicted_and_duplicate_keys() {
        let layout = vk::DescriptorSetLayout::null();
        let mut map = FastU64KeyMap::default();
        map.insert(1, vec![(layout, 1, 1), (layout, 2, 2), (layout, 1, 1)]);
        map.insert(2, vec![(layout, 2, 2)]);

        // Only key 1 still has a cached set: its duplicate goes away, and handle 2
        // loses its entry entirely.
        let remaining = compact_desc_refs(&mut map, |k| k.1 == 1);
        assert_eq!(remaining, 1);
        assert_eq!(map.get(&1).map(Vec::len), Some(1));
        assert!(!map.contains_key(&2));
    }

    #[test]
    fn compute_dispatches_conflict_only_on_shared_written_memory() {
        use super::ComputeAccesses;
        use ash::vk::{self, Handle as _};

        let buffer = |handle: u64, start: u64, end: u64, written: bool| {
            let mut accesses = ComputeAccesses::default();
            accesses.add_buffer(handle, start, end, written);
            accesses
        };
        let write = buffer(1, 0, 256, true);
        let read = buffer(1, 0, 256, false);
        assert!(write.conflicts_with(&buffer(1, 255, 512, false)));
        assert!(read.conflicts_with(&write), "write after read");
        assert!(write.conflicts_with(&write), "write after write");
        assert!(!read.conflicts_with(&read));
        assert!(!write.conflicts_with(&buffer(1, 256, 512, true)));
        assert!(!write.conflicts_with(&buffer(2, 0, 256, true)));

        let image = |raw: u64, written: bool| {
            let mut accesses = ComputeAccesses::default();
            accesses.add_image(vk::Image::from_raw(raw), written);
            accesses
        };
        assert!(image(7, true).conflicts_with(&image(7, false)));
        assert!(!image(7, true).conflicts_with(&image(8, true)));

        // Unnameable accesses conflict with everything, before and after.
        let mut opaque = ComputeAccesses::default();
        opaque.set_opaque();
        assert!(opaque.conflicts_with(&read) && read.conflicts_with(&opaque));
        opaque.clear();
        assert!(!opaque.conflicts_with(&write));
    }

    #[test]
    fn barrier_dirty_flags_coalesce_tiled_without_dropping_wider_barriers() {
        let mut flags = BarrierDirtyFlags::new();
        assert!(!flags.consume_tex(true, false));
        assert!(!flags.consume_tex(false, false));
        assert!(!flags.consume_full(false));

        // After GPU work, a tiled barrier emits once, then duplicate tiled
        // barriers coalesce until new GPU work arrives, while non-tiled texture
        // and full barriers remain armed.
        flags.mark_dirty();
        assert!(flags.consume_tex(true, false));
        assert!(!flags.consume_tex(true, false));
        assert!(flags.consume_tex(false, false));
        assert!(!flags.consume_tex(false, false));
        assert!(!flags.consume_tex(true, false));
        assert!(flags.consume_full(false));
        assert!(!flags.consume_full(false));

        // Full barrier clears all narrower dirty flags as well.
        flags.mark_dirty();
        assert!(flags.consume_full(false));
        assert!(!flags.consume_tex(true, false));
        assert!(!flags.consume_tex(false, false));

        // Pending compute/upload post-barrier forces emission even when clean.
        assert!(flags.consume_tex(true, true));
        assert!(flags.consume_tex(false, true));
        assert!(flags.consume_full(true));
    }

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

    /// A set layout that has one array for each type and size in `arrays`. Destroy it once
    /// it is no longer used.
    fn set_layout(
        device: &VulkanDevice,
        arrays: &[(vk::DescriptorType, u32)],
        flags: vk::DescriptorSetLayoutCreateFlags,
    ) -> vk::DescriptorSetLayout {
        let bindings: Vec<_> = (0..)
            .zip(arrays)
            .map(|(binding, &(ty, count))| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(count)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&bindings);
        // SAFETY: valid create info; the caller destroys the layout.
        unsafe { device.device().create_descriptor_set_layout(&info, None) }.expect("set layout")
    }

    /// Destroy `layouts` once the GPU is done with everything.
    fn destroy_set_layouts(device: &VulkanDevice, layouts: &[vk::DescriptorSetLayout]) {
        device.flush_and_wait().expect("drain");
        for &layout in layouts {
            // SAFETY: no submission uses sets of `layout` anymore.
            unsafe { device.device().destroy_descriptor_set_layout(layout, None) };
        }
    }

    #[test]
    fn running_out_of_storage_buffer_sets_keeps_the_image_sets_and_vice_versa() {
        use super::PersistentSetKind::{Images, Ssbos};
        use super::{PersistentSetCache, PersistentSetKind};

        assert_eq!(PersistentSetCache::new(Ssbos).max_sets, 131_072);
        assert_eq!(PersistentSetCache::new(Images).max_sets, 262_144);
        assert_eq!(
            PersistentSetCache::new(Ssbos).effective_max_sets(false, false),
            131_072
        );
        assert_eq!(
            PersistentSetCache::new(Images).effective_max_sets(false, false),
            262_144
        );
        assert_eq!(
            PersistentSetCache::new(Ssbos).effective_max_sets(false, true),
            65_536
        );
        assert_eq!(
            PersistentSetCache::new(Images).effective_max_sets(false, true),
            65_536
        );
        assert_eq!(
            PersistentSetCache::new(Ssbos).effective_max_sets(true, true),
            16_384
        );
        assert_eq!(
            PersistentSetCache::new(Images).effective_max_sets(true, true),
            8_192
        );
        let mut tiny = PersistentSetCache::new(Ssbos);
        tiny.max_sets = 3;
        assert_eq!(tiny.effective_max_sets(true, true), 3);
        assert_eq!(tiny.effective_max_sets(false, true), 3);
        assert_eq!(tiny.effective_max_sets(false, false), 3);

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let count_of = |kind| match kind {
            Ssbos => [(vk::DescriptorType::STORAGE_BUFFER, 2)],
            Images => [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 2)],
        };
        let no_flags = vk::DescriptorSetLayoutCreateFlags::empty();
        let layouts = [Ssbos, Images].map(|kind| set_layout(&device, &count_of(kind), no_flags));
        let layout_of = |kind| layouts[usize::from(kind == Images)];
        let add = |rec: &mut CommandRecorder, kind: PersistentSetKind, hash: u64| {
            let counts = count_of(kind);
            let (set, pool_gen) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout_of(kind), 2, &counts)
                .expect("set");
            rec.insert_persistent_set(kind, (layout_of(kind), hash, 0), set, pool_gen);
            set
        };
        let cached = |rec: &mut CommandRecorder, kind: PersistentSetKind| -> Vec<u64> {
            (0..8)
                .filter(|&hash| {
                    rec.get_persistent_set(kind, (layout_of(kind), hash, 0))
                        .is_some()
                })
                .collect()
        };

        for (full, other) in [(Ssbos, Images), (Images, Ssbos)] {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("command buffer");
            rec.retire_persistent_pools(full);
            rec.retire_persistent_pools(other);
            let retired_pools = rec.persistent_retired_pools.len();
            let max_sets = std::mem::replace(&mut rec.persistent_sets_mut(full).max_sets, 3);
            let kept = [0, 1].map(|hash| add(&mut rec, other, hash));
            for hash in 0..3 {
                add(&mut rec, full, hash);
            }
            assert_eq!(cached(&mut rec, full), [0, 1, 2]);
            assert_eq!(rec.persistent_retired_pools.len(), retired_pools);

            // One more only costs the sets of its own kind.
            add(&mut rec, full, 3);
            assert_eq!(cached(&mut rec, full), [3]);
            assert_eq!(rec.persistent_sets(full).allocated_count, 1);
            assert_eq!(cached(&mut rec, other), [0, 1]);
            for (hash, set) in (0..).zip(kept) {
                let key = (layout_of(other), hash, 0);
                assert_eq!(rec.get_persistent_set(other, key), Some(set));
            }
            assert_eq!(rec.persistent_retired_pools.len(), retired_pools + 1);
            let sub_id = rec.current_submission_id();
            assert_eq!(rec.persistent_retired_pools[retired_pools].0, sub_id);
            rec.persistent_sets_mut(full).max_sets = max_sets;
            drop(rec);
        }

        // Neither do all buffers going away at once.
        let mut rec = device.recorder();
        add(&mut rec, Ssbos, 0);
        rec.persistent_ssbo_sets
            .ref_buffers
            .insert(1, vec![(layout_of(Ssbos), 0, 0)]);
        let buf_delete_gen = rec.persistent_buf_delete_gen + 1;
        rec.sync_persistent_buf_delete_gen(buf_delete_gen);
        assert_eq!(cached(&mut rec, Ssbos), []);
        assert_eq!(cached(&mut rec, Images), [3]);
        rec.retire_persistent_img_pools();
        assert_eq!(cached(&mut rec, Images), []);
        drop(rec);
        destroy_set_layouts(&device, &layouts);
    }

    #[test]
    fn persistent_set_pools_only_have_room_for_their_own_kind() {
        use super::PersistentSetKind::{Images, Ssbos};

        let (max_sets, sizes) =
            Ssbos.pool_sizes(600, &[(vk::DescriptorType::STORAGE_BUFFER, 600)], false);
        assert_eq!(max_sets, 4096);
        assert_eq!(sizes.len(), 1);
        assert_eq!(sizes[0].ty, vk::DescriptorType::STORAGE_BUFFER);
        assert_eq!(sizes[0].descriptor_count, max_sets * 24);
        let (low_ssbo_sets, low_ssbo_sizes) =
            Ssbos.pool_sizes(600, &[(vk::DescriptorType::STORAGE_BUFFER, 600)], true);
        assert_eq!(low_ssbo_sets, 2048);
        assert_eq!(low_ssbo_sizes.len(), 1);
        assert_eq!(low_ssbo_sizes[0].descriptor_count, low_ssbo_sets * 24);
        // A single set that needs more than that still fits.
        let large = max_sets * 30;
        let required = [(vk::DescriptorType::STORAGE_BUFFER, large)];
        let (_, sizes) = Ssbos.pool_sizes(large, &required, false);
        assert!(sizes[0].descriptor_count >= large);

        // Non-low-VRAM `Images` pools use 4096 sets with demand-weighted
        // sizing: empty demand falls back to 20/8/6/4/8/16 ratios, while
        // non-empty demand preserves the exact `4096 * 62` budget while
        // concentrating capacity on requested descriptor types.
        let (default_hi_sets, default_hi_sizes) = Images.pool_sizes(0, &[], false);
        let find_default_hi = |ty| {
            default_hi_sizes
                .iter()
                .find(|size| size.ty == ty)
                .map(|size| size.descriptor_count)
                .expect("descriptor type present")
        };
        assert_eq!(default_hi_sets, 4096);
        assert_eq!(
            find_default_hi(vk::DescriptorType::STORAGE_IMAGE),
            default_hi_sets * 8
        );
        assert_eq!(
            find_default_hi(vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            default_hi_sets * 20
        );
        assert_eq!(
            find_default_hi(vk::DescriptorType::SAMPLED_IMAGE),
            default_hi_sets * 16
        );
        assert_eq!(
            find_default_hi(vk::DescriptorType::SAMPLER),
            default_hi_sets * 8
        );
        assert_eq!(
            find_default_hi(vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
            default_hi_sets * 6
        );
        assert_eq!(
            find_default_hi(vk::DescriptorType::STORAGE_TEXEL_BUFFER),
            default_hi_sets * 4
        );

        let required = [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 600)];
        let (max_sets, sizes) = Images.pool_sizes(600, &required, false);
        let has = |ty| sizes.iter().any(|size| size.ty == ty);
        let find_count = |ty| {
            sizes
                .iter()
                .find(|size| size.ty == ty)
                .map(|size| size.descriptor_count)
                .expect("descriptor type present")
        };
        let hi_total: u32 = sizes.iter().map(|s| s.descriptor_count).sum();
        assert_eq!(max_sets, 4096);
        assert_eq!(hi_total, max_sets * 62);
        assert!(find_count(vk::DescriptorType::COMBINED_IMAGE_SAMPLER) > max_sets * 20);
        assert!(find_count(vk::DescriptorType::COMBINED_IMAGE_SAMPLER) >= 1200);
        assert!(find_count(vk::DescriptorType::STORAGE_IMAGE) >= 2048);
        assert!(!has(vk::DescriptorType::STORAGE_BUFFER));
        assert!(!has(vk::DescriptorType::UNIFORM_BUFFER));

        // Low-VRAM discrete GPUs preserve the exact 38,912 descriptor budget per
        // pool: empty demand falls back to default 8/12/8/4/4/2 ratios, while
        // non-empty demand shifts descriptors proportionally toward requested types.
        let (default_low_sets, default_low_sizes) = Images.pool_sizes(0, &[], true);
        let find_default_low = |ty| {
            default_low_sizes
                .iter()
                .find(|size| size.ty == ty)
                .map(|size| size.descriptor_count)
                .expect("descriptor type present")
        };
        assert_eq!(default_low_sets, 1024);
        assert_eq!(
            find_default_low(vk::DescriptorType::STORAGE_IMAGE),
            default_low_sets * 8
        );
        assert_eq!(
            find_default_low(vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            default_low_sets * 12
        );
        assert_eq!(
            find_default_low(vk::DescriptorType::SAMPLED_IMAGE),
            default_low_sets * 8
        );
        assert_eq!(
            find_default_low(vk::DescriptorType::SAMPLER),
            default_low_sets * 4
        );
        assert_eq!(
            find_default_low(vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
            default_low_sets * 4
        );
        assert_eq!(
            find_default_low(vk::DescriptorType::STORAGE_TEXEL_BUFFER),
            default_low_sets * 2
        );
        let default_low_total: u32 = default_low_sizes.iter().map(|s| s.descriptor_count).sum();
        assert_eq!(default_low_total, 38_912);

        // Demand-weighted heavy Set 2 layouts keep the exact 38,912 total budget
        // (zero extra VRAM) while concentrating capacity on requested types and
        // preserving a non-zero floor for mixed layouts.
        let heavy_req = [
            (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 48),
            (vk::DescriptorType::STORAGE_TEXEL_BUFFER, 16),
        ];
        let (heavy_sets, heavy_sizes) = Images.pool_sizes(48, &heavy_req, true);
        let find_heavy = |ty| {
            heavy_sizes
                .iter()
                .find(|size| size.ty == ty)
                .map(|size| size.descriptor_count)
                .expect("descriptor type present")
        };
        let heavy_total: u32 = heavy_sizes.iter().map(|s| s.descriptor_count).sum();
        assert_eq!(heavy_sets, 1024);
        assert_eq!(heavy_total, 38_912);
        assert!(find_heavy(vk::DescriptorType::COMBINED_IMAGE_SAMPLER) > heavy_sets * 12);
        assert!(find_heavy(vk::DescriptorType::STORAGE_TEXEL_BUFFER) > heavy_sets * 2);
        assert!(find_heavy(vk::DescriptorType::STORAGE_IMAGE) >= 512);
        assert!(find_heavy(vk::DescriptorType::COMBINED_IMAGE_SAMPLER) / 48 >= 500);
        assert!(find_heavy(vk::DescriptorType::STORAGE_TEXEL_BUFFER) / 16 >= 500);
    }

    #[test]
    fn evicted_persistent_sets_are_rewritten_once_their_submission_retires() {
        use super::DeferredResource;
        use super::PersistentSetKind::{Images, Ssbos};
        use ash::vk::Handle as _;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counts = [(vk::DescriptorType::STORAGE_BUFFER, 1)];
        let no_flags = vk::DescriptorSetLayoutCreateFlags::empty();
        let layout = set_layout(&device, &counts, no_flags);
        let allocate = |rec: &mut CommandRecorder| {
            rec.allocate_persistent_descriptor_set(&device, Ssbos, layout, 1, &counts)
                .expect("set")
        };
        // Handles that are only compared, never used.
        let [gone, live] = [0xA0, 0xB0].map(vk::Buffer::from_raw);
        let [key_gone, key_live] = [1, 2].map(|hash| (layout, hash, 0));

        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        let sets = [(key_gone, gone), (key_live, live)].map(|(key, buffer)| {
            let info = vk::DescriptorBufferInfo::default().buffer(buffer);
            let (set, pool_gen) = allocate(&mut rec);
            rec.record_persistent_refs(&device, Ssbos, key, &[], &[], &[info]);
            rec.insert_persistent_set(Ssbos, key, set, pool_gen);
            set
        });
        let sub_id = rec.last_possible_sub_id();
        assert_eq!(sub_id, rec.current_submission_id());
        let resource = DeferredResource::Buffer(gone, None);
        rec.persistent_img_sets.evict(&resource, sub_id);
        assert_eq!(rec.get_persistent_set(Ssbos, key_gone), Some(sets[0]));
        rec.persistent_ssbo_sets.evict(&resource, sub_id);
        assert_eq!(rec.get_persistent_set(Ssbos, key_gone), None);
        assert_eq!(rec.get_persistent_set(Ssbos, key_live), Some(sets[1]));
        assert_eq!(rec.get_persistent_set(Images, key_live), None);

        assert_ne!(allocate(&mut rec).0, sets[0], "may still be bound");
        assert_eq!(rec.persistent_ssbo_sets.allocated_count, 3);
        rec.flush_and_wait(&device).expect("submit");
        assert_eq!(allocate(&mut rec).0, sets[0]);
        assert_eq!(rec.persistent_ssbo_sets.allocated_count, 3);
        rec.retire_persistent_ssbo_pools();
        drop(rec);
        destroy_set_layouts(&device, &[layout]);
    }

    /// Whoever waits for the GPU notices that a submission is done before the recorder
    /// gets to its fence. Sets and pools must not stay unavailable until then.
    #[test]
    fn retired_sets_and_pools_are_available_before_the_next_reclaim() {
        use super::PersistentSetKind::Ssbos;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let Some(gate) = GpuGate::new(&device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        let counts = [(vk::DescriptorType::STORAGE_BUFFER, 1)];
        let no_flags = vk::DescriptorSetLayoutCreateFlags::empty();
        let layout = set_layout(&device, &counts, no_flags);

        let mut rec = device.recorder();
        gate.hold(&mut rec);
        let sub_id = rec.current_submission_id();
        let allocate = |rec: &mut CommandRecorder| {
            rec.allocate_persistent_descriptor_set(&device, Ssbos, layout, 1, &counts)
                .expect("set")
        };
        let (old, old_gen) = allocate(&mut rec);
        let free_sets = rec.persistent_ssbo_sets.free_sets.entry(layout);
        free_sets.or_default().push_back((sub_id, old, old_gen));
        let extra = add_extra_set(&device, &mut rec, layout, &counts, false, 1);
        add_extra_set(&device, &mut rec, layout, &counts, false, 2);
        let entry = rec.persistent_extra_sets.remove(&(layout, 1, 0));
        rec.retire_persistent_extra_entry(&device, layout, entry.expect("cached"));
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&[vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            }]);
        let create_pool = || {
            // SAFETY: valid create info; the recorder destroys the pool.
            unsafe { device.device().create_descriptor_pool(&info, None) }.expect("pool")
        };
        rec.retire_uab_pool(&device, create_pool(), 0, sub_id);
        let retired_pools = |rec: &CommandRecorder| {
            let pools = rec.persistent_retired_pools.iter();
            pools.filter(|&&(last_sub, ..)| last_sub == sub_id).count()
        };
        assert_eq!(rec.flush(&device).expect("submit"), Some(sub_id));

        // The GPU has not even started.
        assert_ne!(allocate(&mut rec).0, old);
        assert_ne!(
            rec.take_shared_extra_set(&device, layout, &counts),
            Some(extra)
        );
        assert!(!rec.evict_persistent_extra_sets(&device, 0, 0, true));
        rec.reclaim_retired_persistent_pools(&device);
        assert_eq!(retired_pools(&rec), 1);

        gate.release();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while device.poll_retired_submission() < sub_id {
            assert!(std::time::Instant::now() < deadline, "submission is stuck");
            std::thread::yield_now();
        }
        assert!(rec.retired_submission_id() < sub_id, "not reclaimed yet");
        assert_eq!(allocate(&mut rec), (old, old_gen));
        assert_eq!(
            rec.take_shared_extra_set(&device, layout, &counts),
            Some(extra)
        );
        assert!(rec.evict_persistent_extra_sets(&device, 0, 0, true));
        assert!(rec.persistent_extra_sets.is_empty());
        rec.reclaim_retired_persistent_pools(&device);
        assert_eq!(retired_pools(&rec), 0);
        // No need to queue another one.
        rec.retire_uab_pool(&device, create_pool(), 0, sub_id);
        assert_eq!(retired_pools(&rec), 0);
        assert!(rec.retired_submission_id() < sub_id, "still not reclaimed");

        rec.retire_persistent_ssbo_pools();
        drop(rec);
        drop(gate);
        destroy_set_layouts(&device, &[layout]);
    }

    /// Get an extra set for the contents `hash` with the arrays of `counts`.
    fn add_extra_set(
        device: &VulkanDevice,
        rec: &mut CommandRecorder,
        layout: vk::DescriptorSetLayout,
        counts: &[(vk::DescriptorType, u32)],
        update_after_bind: bool,
        hash: u64,
    ) -> vk::DescriptorSet {
        let min_descriptors = counts.iter().map(|&(_, count)| count).sum();
        rec.allocate_persistent_extra_set(
            device,
            layout,
            hash,
            0,
            min_descriptors,
            update_after_bind,
            counts,
            None,
        )
        .expect("extra set")
    }

    #[test]
    fn small_extra_sets_of_a_kind_share_pools_and_are_rewritten() {
        use super::SHARED_EXTRA_POOL_SETS;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let [three, four] = [3, 4].map(|count| [(vk::DescriptorType::STORAGE_IMAGE, count)]);
        let texels = [(vk::DescriptorType::STORAGE_TEXEL_BUFFER, 4)];
        let layouts = [three, four, texels].map(|counts| {
            let no_flags = vk::DescriptorSetLayoutCreateFlags::empty();
            set_layout(&device, &counts, no_flags)
        });
        let add = |rec: &mut CommandRecorder, which: usize, hash: u64| {
            let counts = [three, four, texels][which];
            add_extra_set(&device, rec, layouts[which], &counts, false, hash)
        };

        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        assert_eq!(rec.extra_pool_counts(), (0, 0));
        let first = add(&mut rec, 1, 0);
        for hash in 1..u64::from(SHARED_EXTRA_POOL_SETS) {
            add(&mut rec, 1, hash);
        }
        assert_eq!(rec.extra_pool_counts(), (1, 0), "no pool per set");
        // Layouts with about as many descriptors have the next pool in common.
        add(&mut rec, 1, 1000);
        add(&mut rec, 0, 1000);
        assert_eq!(rec.extra_pool_counts(), (2, 0));
        add(&mut rec, 2, 1000);
        assert_eq!(rec.extra_pool_counts(), (3, 0), "another type");
        let cached = rec.get_persistent_extra_set(layouts[1], 0, 0, None);
        assert_eq!(cached, Some(first));
        assert_eq!(rec.persistent_extra_uab_reserved, 0);

        // A set that is no longer cached waits for the GPU before it is written again.
        let old = rec.persistent_extra_sets.remove(&(layouts[1], 0, 0));
        rec.retire_persistent_extra_entry(&device, layouts[1], old.expect("cached"));
        assert_ne!(add(&mut rec, 1, 2000), first);
        rec.flush_and_wait(&device).expect("submit");
        rec.ensure_recording(&device).expect("command buffer");
        assert_ne!(add(&mut rec, 0, 2000), first, "has another layout");
        assert_eq!(add(&mut rec, 1, 2001), first);
        assert_eq!(rec.extra_pool_counts(), (3, 0));
        drop(rec);
        destroy_set_layouts(&device, &layouts);
    }

    #[test]
    fn large_and_update_after_bind_extra_sets_keep_their_own_pools() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        let mut layouts = Vec::new();
        let mut add = |count: u32, update_after_bind: bool| {
            let flags = if update_after_bind {
                vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
            } else {
                vk::DescriptorSetLayoutCreateFlags::empty()
            };
            let counts = [(vk::DescriptorType::SAMPLED_IMAGE, count)];
            let layout = set_layout(&device, &counts, flags);
            layouts.push(layout);
            add_extra_set(&device, &mut rec, layout, &counts, update_after_bind, 1);
            (rec.extra_pool_counts(), rec.persistent_extra_uab_reserved)
        };
        assert_eq!(add(31, false), ((1, 0), 0));
        assert_eq!(add(32, false), ((1, 1), 0));
        if device.descriptor_update_after_bind_supported() {
            let (pools, uab_reserved) = add(4, true);
            assert_eq!(pools, (1, 2));
            assert!(uab_reserved >= 4);
        }
        drop(rec);
        destroy_set_layouts(&device, &layouts);
    }

    #[test]
    fn shared_extra_pools_are_retired_together_once_there_are_too_many() {
        use super::{
            SHARED_EXTRA_MAX_POOLS, SHARED_EXTRA_POOL_SETS, SharedExtraPool, SharedExtraPools,
        };

        let images = |count| (vk::DescriptorType::STORAGE_IMAGE, count);
        let sampler = (vk::DescriptorType::SAMPLER, 1);
        let class = SharedExtraPools::class_of;
        assert_eq!(class(&[images(3)]), Some(vec![images(4)]));
        assert_eq!(class(&[images(4)]), Some(vec![images(4)]));
        assert_eq!(class(&[images(5)]), Some(vec![images(8)]));
        assert_eq!(class(&[images(31)]), Some(vec![images(32)]));
        assert_eq!(class(&[images(32)]), None);
        assert_eq!(class(&[images(8), sampler]), class(&[sampler, images(8)]));
        assert_eq!(class(&[images(31), sampler]), None);
        assert_eq!(class(&[]), None);

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let no_flags = vk::DescriptorSetLayoutCreateFlags::empty();
        let layouts = [2, 40].map(|count| set_layout(&device, &[images(count)], no_flags));
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        add_extra_set(&device, &mut rec, layouts[0], &[images(2)], false, 1);
        let large = add_extra_set(&device, &mut rec, layouts[1], &[images(40)], false, 1);
        rec.shared_extra_pools.pools[0].allocated = SHARED_EXTRA_POOL_SETS;
        rec.shared_extra_pools
            .pools
            .resize_with(SHARED_EXTRA_MAX_POOLS, || SharedExtraPool {
                pool: vk::DescriptorPool::null(),
                class: vec![images(8)],
                allocated: SHARED_EXTRA_POOL_SETS,
            });
        let retired_pools = rec.persistent_retired_pools.len();
        let new = add_extra_set(&device, &mut rec, layouts[0], &[images(2)], false, 2);
        assert_eq!(rec.extra_pool_counts(), (1, 1));
        let retired_pools = rec.persistent_retired_pools.len() - retired_pools;
        assert_eq!(retired_pools, SHARED_EXTRA_MAX_POOLS);
        let mut find = |layout, hash| rec.get_persistent_extra_set(layout, hash, 0, None);
        assert_eq!(find(layouts[0], 1), None);
        assert_eq!(find(layouts[0], 2), Some(new));
        assert_eq!(find(layouts[1], 1), Some(large), "has a pool of its own");
        drop(rec);
        destroy_set_layouts(&device, &layouts);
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

    #[test]
    fn prefix_compatible_layout_change_preserves_matching_prefix_sets() {
        use super::{PushedSet0, first_layout_mismatch, sync_bound_layout};
        use ash::vk::Handle as _;

        let dsl = |raw: u64| vk::DescriptorSetLayout::from_raw(raw);
        let pl = |raw: u64| vk::PipelineLayout::from_raw(raw);
        let ds = |raw: u64| vk::DescriptorSet::from_raw(raw);

        let mut bound_layout = pl(0);
        let mut bound_set_layouts = [vk::DescriptorSetLayout::null(); 8];
        let mut bound_sets = [vk::DescriptorSet::null(); 8];
        let mut bound_push0 = PushedSet0::new();
        let info = |raw: u64| {
            vk::DescriptorBufferInfo::default()
                .buffer(vk::Buffer::from_raw(raw))
                .range(256)
        };

        // Initial bind under layout A = [L1, L2, L3].
        let layout_a = [dsl(1), dsl(2), dsl(3)];
        sync_bound_layout(
            &mut bound_layout,
            &mut bound_set_layouts,
            &mut bound_sets,
            &mut bound_push0,
            pl(100),
            &layout_a,
        );
        bound_sets[0] = ds(10);
        bound_sets[1] = ds(20);
        bound_sets[2] = ds(30);
        bound_push0.retag((dsl(1), 0xAA, 0xBB));
        assert!(bound_push0.update(3, info(7)));

        // Transition to layout B = [L1, L2, L4]: sets 0 & 1 and push0 stay valid;
        // only sets 2.. are cleared (Vulkan §13.2.2 prefix compatibility).
        let layout_b = [dsl(1), dsl(2), dsl(4)];
        assert_eq!(first_layout_mismatch(&bound_set_layouts, &layout_b), 2);
        sync_bound_layout(
            &mut bound_layout,
            &mut bound_set_layouts,
            &mut bound_sets,
            &mut bound_push0,
            pl(200),
            &layout_b,
        );
        assert_eq!(bound_sets[0], ds(10));
        assert_eq!(bound_sets[1], ds(20));
        assert_eq!(bound_sets[2], vk::DescriptorSet::null());
        assert_eq!(bound_push0.tag, (dsl(1), 0xAA, 0xBB));
        assert!(!bound_push0.update(3, info(7)));

        // Rebind set 2 under layout B, then transition to layout C = [L1, L5, L4]:
        // mismatch at set 1 preserves set 0 & push0, clears sets 1 and 2.
        bound_sets[2] = ds(31);
        let layout_c = [dsl(1), dsl(5), dsl(4)];
        assert_eq!(first_layout_mismatch(&bound_set_layouts, &layout_c), 1);
        sync_bound_layout(
            &mut bound_layout,
            &mut bound_set_layouts,
            &mut bound_sets,
            &mut bound_push0,
            pl(300),
            &layout_c,
        );
        assert_eq!(bound_sets[0], ds(10));
        assert_eq!(bound_sets[1], vk::DescriptorSet::null());
        assert_eq!(bound_sets[2], vk::DescriptorSet::null());
        assert_eq!(bound_push0.tag, (dsl(1), 0xAA, 0xBB));
        assert!(!bound_push0.update(3, info(7)));

        // Transition to layout D = [L9, L5, L4]: mismatch at set 0 clears everything.
        let layout_d = [dsl(9), dsl(5), dsl(4)];
        assert_eq!(first_layout_mismatch(&bound_set_layouts, &layout_d), 0);
        sync_bound_layout(
            &mut bound_layout,
            &mut bound_set_layouts,
            &mut bound_sets,
            &mut bound_push0,
            pl(400),
            &layout_d,
        );
        assert_eq!(bound_sets[0], vk::DescriptorSet::null());
        assert_eq!(bound_push0.tag, (vk::DescriptorSetLayout::null(), 0, 0));
        assert!(!bound_push0.has_any());

        // End-to-end check on a live `CommandRecorder` if Vulkan is available.
        let Ok(device) = crate::VulkanDevice::new() else {
            return;
        };
        let mut rec = device.recorder();
        rec.clear_bound_graphics_pipeline();
        assert!(rec.should_push_descriptor_set0(
            vk::PipelineBindPoint::GRAPHICS,
            pl(100),
            &layout_a,
            1,
            2,
        ));
        assert!(rec.should_bind_descriptor_set(
            vk::PipelineBindPoint::GRAPHICS,
            pl(100),
            &layout_a,
            1,
            ds(20),
        ));
        assert!(rec.should_bind_descriptor_set(
            vk::PipelineBindPoint::GRAPHICS,
            pl(100),
            &layout_a,
            2,
            ds(30),
        ));
        assert!(rec.sets_compatible_from_1(vk::PipelineBindPoint::GRAPHICS, &layout_a));
        assert!(!rec.sets_compatible_from_1(vk::PipelineBindPoint::GRAPHICS, &layout_b));
        // Switching to layout B preserves Set 0 push descriptors AND Set 1!
        assert!(!rec.should_push_descriptor_set0(
            vk::PipelineBindPoint::GRAPHICS,
            pl(200),
            &layout_b,
            1,
            2,
        ));
        assert!(!rec.would_rebind_same_handle_after_disturb(
            vk::PipelineBindPoint::GRAPHICS,
            pl(200),
            &layout_b,
            1,
            ds(20),
        ));
        assert!(!rec.should_bind_descriptor_set(
            vk::PipelineBindPoint::GRAPHICS,
            pl(200),
            &layout_b,
            1,
            ds(20),
        ));
        // Set 2 WAS disturbed by the mismatch at k = 2.
        assert!(rec.would_rebind_same_handle_after_disturb(
            vk::PipelineBindPoint::GRAPHICS,
            pl(200),
            &layout_b,
            2,
            ds(30),
        ));
        assert!(rec.should_bind_descriptor_set(
            vk::PipelineBindPoint::GRAPHICS,
            pl(200),
            &layout_b,
            2,
            ds(30),
        ));
        rec.clear_bound_graphics_pipeline();
    }

    #[test]
    fn pushed_set0_tracks_what_each_shader_has_seen() {
        use ash::vk::Handle as _;

        let Ok(device) = crate::VulkanDevice::new() else {
            return;
        };
        let layouts = [1, 2].map(vk::DescriptorSetLayout::from_raw);
        let [pl_a, pl_b] = [100, 200].map(vk::PipelineLayout::from_raw);
        let info = |raw: u64| {
            vk::DescriptorBufferInfo::default()
                .buffer(vk::Buffer::from_raw(raw))
                .range(256)
        };
        let point = vk::PipelineBindPoint::GRAPHICS;
        let mut rec = device.recorder();
        rec.clear_bound_graphics_pipeline();
        let mut push = |layout, bindings: u32, generation: u64, first_buffer: u64| {
            if rec
                .sync_push_descriptor_set0_direct(point, layout, &layouts, bindings, generation, 1)
            {
                return None;
            }
            let pushed = rec.pushed_set0(point);
            Some(
                (0..32)
                    .filter(|b| bindings & (1 << b) != 0)
                    .filter(|&b| pushed.update(b, info(first_buffer + u64::from(b))))
                    .collect::<Vec<_>>(),
            )
        };

        assert_eq!(push(pl_a, 0b0111, 1, 10), Some(vec![0, 1, 2]));
        assert_eq!(push(pl_a, 0b0111, 1, 10), None);
        // Another shader under the same Set 0 layout only adds what it alone reads.
        assert_eq!(push(pl_b, 0b1011, 1, 10), Some(vec![3]));
        assert_eq!(push(pl_a, 0b0111, 1, 10), None);
        // What the first shader left out at the new generation is still old.
        assert_eq!(push(pl_a, 0b0011, 2, 50), Some(vec![0, 1]));
        assert_eq!(push(pl_b, 0b1011, 2, 50), Some(vec![3]));
        assert_eq!(push(pl_a, 0b0111, 2, 50), Some(vec![2]));
        assert_eq!(push(pl_a, 0b1111, 3, 50), Some(vec![]));

        rec.clear_bound_graphics_pipeline();
        assert!(!rec.pushed_set0(point).has_any());
        drop(rec);
    }

    #[test]
    fn cb_pool_budgets_and_strict_deferral_outside_rp_respect_caps() {
        use super::{
            MAX_COMMANDS_PER_CB, MAX_COMPUTE_WORK_WEIGHT_PER_CB, PERSISTENT_MAX_POOLS,
            PERSISTENT_MAX_POOLS_LOW_VRAM, READBACK_SUBMIT_MIN_COMMANDS,
            READBACK_TRAILING_DEFER_MAX_CMDS, READBACK_TRAILING_DEFER_MAX_TIME,
            READBACK_TRAILING_FLUSH_CMDS, STRICT_DEFER_MAX_COMMANDS, STRICT_DEFER_MAX_TIME,
        };
        assert_eq!(super::MAX_COMMAND_BUFFERS, 64);
        assert_eq!(PERSISTENT_MAX_POOLS, 64);
        assert_eq!(super::PERSISTENT_MAX_POOLS_MID_VRAM, 16);
        assert_eq!(PERSISTENT_MAX_POOLS_LOW_VRAM, 8);
        assert_eq!(super::PERSISTENT_COLD_SWEEP_LIMIT, 128);
        assert_eq!(EARLY_KICK_MIN_CMDS, 256);
        assert_eq!(super::EARLY_KICK_STALL_MIN_CMDS, 64);
        assert_eq!(
            super::EARLY_KICK_STALL_MIN_INTERVAL,
            std::time::Duration::from_micros(500)
        );
        assert_eq!(super::EARLY_KICK_STALL_BUSY_MIN_CMDS, 128);
        assert_eq!(
            super::EARLY_KICK_STALL_BUSY_MIN_INTERVAL,
            std::time::Duration::from_millis(1)
        );
        assert_eq!(EARLY_KICK_IDLE_MIN_CMDS, 192);
        assert_eq!(super::EARLY_KICK_MAX_QUEUED, 6);
        assert_eq!(super::EARLY_KICK_MAX_QUEUED_INTEGRATED, 3);
        assert_eq!(EARLY_KICK_MIN_INTERVAL, std::time::Duration::from_millis(1));
        assert_eq!(
            EARLY_KICK_IDLE_MIN_INTERVAL,
            std::time::Duration::from_micros(1_000)
        );
        assert_eq!(IDLE_KICK_MIN_CMDS, 128);
        assert_eq!(READBACK_DEFER_MAX_COMMANDS, 16);
        assert_eq!(READBACK_SUBMIT_MIN_COMMANDS, 16);
        assert_eq!(
            READBACK_DEFER_MAX_TIME,
            std::time::Duration::from_micros(150)
        );
        assert_eq!(
            READBACK_TRAILING_DEFER_MAX_TIME,
            std::time::Duration::from_micros(250)
        );
        assert_eq!(READBACK_TRAILING_DEFER_MAX_CMDS, 32);
        assert_eq!(READBACK_TRAILING_FLUSH_CMDS, 16);
        assert_eq!(
            READBACK_IDLE_FLUSH_INTERVAL,
            std::time::Duration::from_micros(500)
        );
        assert_eq!(MAX_COMMANDS_PER_CB, 4096);
        assert_eq!(MAX_COMPUTE_WORK_WEIGHT_PER_CB, 4096);
        assert_eq!(STRICT_DEFER_MAX_COMMANDS, 192);
        assert_eq!(STRICT_DEFER_MAX_TIME, std::time::Duration::from_millis(4));
        assert_eq!(super::STRICT_DEFER_MAX_COMMANDS_DISCRETE, 128);
        assert_eq!(
            super::STRICT_DEFER_MAX_TIME_DISCRETE,
            std::time::Duration::from_millis(2)
        );
    }

    #[test]
    fn readback_ring_wraparound_alignment_and_full_detection() {
        use super::{READBACK_MAX_SNAPSHOT_BYTES, align_readback_len, reserve_ring_span};
        use std::collections::VecDeque;

        let cap = 1024usize;
        let mut live: VecDeque<(usize, usize)> = VecDeque::new();

        // Rejects empty and >512 KiB requests.
        assert_eq!(reserve_ring_span(&live, cap, 0), None);
        assert_eq!(
            reserve_ring_span(&live, cap, READBACK_MAX_SNAPSHOT_BYTES + 1),
            None
        );

        // 256-byte aligned allocations fill the ring cleanly.
        let o0 = reserve_ring_span(&live, cap, 10).expect("alloc 0");
        assert_eq!(o0, 0);
        live.push_back((o0, align_readback_len(10)));

        let o1 = reserve_ring_span(&live, cap, 256).expect("alloc 1");
        assert_eq!(o1, 256);
        live.push_back((o1, align_readback_len(256)));

        let o2 = reserve_ring_span(&live, cap, 300).expect("alloc 2");
        assert_eq!(o2, 512);
        live.push_back((o2, align_readback_len(300))); // 512..1024

        // Ring is full: cannot allocate another 256 bytes.
        assert_eq!(reserve_ring_span(&live, cap, 1), None);

        // Retire oldest span [0..256): wraparound to 0 succeeds, filling [0..256).
        live.pop_front();
        let o3 = reserve_ring_span(&live, cap, 200).expect("wrap alloc");
        assert_eq!(o3, 0);
        live.push_back((o3, align_readback_len(200)));

        // Now head == tail == 256 while live is non-empty -> MUST report full!
        assert_eq!(reserve_ring_span(&live, cap, 1), None);

        // Retire [256..512): now [256..512) is free between wrapped head (256) and tail (512).
        live.pop_front();
        let o4 = reserve_ring_span(&live, cap, 256).expect("wrapped middle alloc");
        assert_eq!(o4, 256);
        live.push_back((o4, 256));
        assert_eq!(reserve_ring_span(&live, cap, 1), None);
    }

    #[test]
    fn readback_ring_keeps_the_last_retired_snapshots_that_were_tagged() {
        use super::{READBACK_MAX_RETIRED_SLICES, ReadbackRing, UntaggedSnapshot};
        use ash::vk::Handle;

        let src = vk::Buffer::from_raw(7);
        let [a, b] = [1, 2].map(BufferHandle::from_raw);
        let snapshot = |ring: &mut ReadbackRing, sub_id, ring_offset| {
            ring.untagged = Some(UntaggedSnapshot {
                sub_id,
                ring_offset,
                src,
                src_offset: 256,
                size: 64,
                raw_gen: 9,
            });
        };
        let retire = |ring: &mut ReadbackRing, sub_id, ring_offset, value: u8| {
            ring.retain_retired(sub_id, ring_offset, &Arc::from([value; 64]));
        };
        let find = |ring: &ReadbackRing, handle, min_valid_sub| {
            ring.find_retired_slice(handle, 260, 60, min_valid_sub)
                .map(|(bytes, start)| (bytes[start], start))
        };

        let mut ring = ReadbackRing::default();
        snapshot(&mut ring, 5, 0);
        assert_eq!(
            ring.tag_snapshot(src, 0, 64, 5, Some(a)),
            None,
            "other range"
        );
        assert_eq!(ring.tag_snapshot(src, 256, 64, 4, Some(a)), None);
        assert_eq!(ring.tag_snapshot(src, 256, 64, 5, Some(a)), Some(9));
        assert_eq!(
            ring.tag_snapshot(src, 256, 64, 5, Some(a)),
            None,
            "only once"
        );
        assert_eq!(find(&ring, a, 0), None, "not retired yet");
        retire(&mut ring, 5, 0, 1);
        assert_eq!(find(&ring, a, 5), Some((1, 4)));
        assert_eq!(find(&ring, a, 6), None, "too old");
        assert_eq!(find(&ring, b, 0), None);
        assert!(ring.find_retired_slice(a, 260, 61, 0).is_none());
        assert!(ring.find_retired_slice(a, 255, 1, 0).is_none());

        // Neither one that should not be kept, nor one that retired before it was tagged.
        snapshot(&mut ring, 6, 256);
        assert_eq!(ring.tag_snapshot(src, 256, 64, 6, None), None);
        retire(&mut ring, 6, 256, 2);
        snapshot(&mut ring, 6, 512);
        retire(&mut ring, 6, 512, 3);
        assert_eq!(ring.tag_snapshot(src, 256, 64, 6, Some(a)), None);
        assert_eq!(find(&ring, a, 0), Some((1, 4)));

        // A newer one replaces what it covers. One that never retired is skipped.
        for (sub_id, ring_offset) in [(7, 0), (8, 256)] {
            snapshot(&mut ring, sub_id, ring_offset);
            ring.tag_snapshot(src, 256, 64, sub_id, Some(a));
        }
        retire(&mut ring, 8, 256, 4);
        assert!(ring.tags.is_empty());
        assert_eq!(ring.retired_slices.len(), 1);
        assert_eq!(find(&ring, a, 8), Some((4, 4)));

        // Those of a deleted buffer go away, retired or not.
        for sub_id in [9, 10] {
            snapshot(&mut ring, sub_id, 0);
            ring.tag_snapshot(src, 256, 64, sub_id, Some(if sub_id == 9 { a } else { b }));
        }
        ring.forget_buffer(a);
        retire(&mut ring, 9, 0, 5);
        retire(&mut ring, 10, 0, 6);
        assert_eq!(find(&ring, a, 0), None);
        assert_eq!(find(&ring, b, 0), Some((6, 4)));

        for i in 0..READBACK_MAX_RETIRED_SLICES as u64 {
            snapshot(&mut ring, 11 + i, 0);
            ring.tag_snapshot(src, 256, 64, 11 + i, Some(BufferHandle::from_raw(100 + i)));
            retire(&mut ring, 11 + i, 0, 7);
        }
        assert_eq!(ring.retired_slices.len(), READBACK_MAX_RETIRED_SLICES);
        assert_eq!(find(&ring, b, 0), None, "the oldest one had to go");
        assert_eq!(find(&ring, BufferHandle::from_raw(100), 0), Some((7, 4)));
        ring.forget_all_buffers();
        assert!(ring.retired_slices.is_empty());
    }

    #[test]
    fn snapshot_buffer_for_readback_copies_gpu_bytes_and_fires_on_retire() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};
        use std::sync::{Arc, mpsc};
        use std::time::Duration;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        let pattern: Vec<u8> = (0u32..512)
            .flat_map(|i| i.wrapping_mul(0x9E37_79B1).to_le_bytes())
            .collect();
        renderer.set_buffer_data(buf, 256, &pattern);

        // Reject out-of-range / empty / oversized snapshots cleanly.
        assert!(!renderer.snapshot_buffer_for_readback(buf, 0, 0, 1, Box::new(|_| {})));
        assert!(!renderer.snapshot_buffer_for_readback(
            buf,
            0,
            super::READBACK_MAX_SNAPSHOT_BYTES + 1,
            1,
            Box::new(|_| {}),
        ));
        assert!(!renderer.snapshot_buffer_for_readback(buf, 3072, 2048, 1, Box::new(|_| {})));

        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let dev_in_cb = Arc::clone(renderer.device());
        let queued = renderer.snapshot_buffer_for_readback(
            buf,
            256,
            pattern.len(),
            42,
            Box::new(move |bytes| {
                // Proves `on_retire` runs OUTSIDE `CommandRecorder` lock (would
                // self-deadlock if invoked while holding `device.recorder()`!).
                let _ = dev_in_cb.recorder().current_sync();
                let _ = tx.send(bytes.to_vec());
            }),
        );
        assert!(queued, "valid snapshot must be accepted into 8 MiB ring");

        // Immediately overwrite the source buffer BEFORE waiting — proves the
        // snapshot ring captured an immutable GPU copy before the overwrite!
        let overwritten = vec![0xAAu8; pattern.len()];
        renderer.set_buffer_data(buf, 256, &overwritten);

        renderer.device().flush_and_wait().expect("drain GPU");
        let got = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("on_retire callback must fire promptly without deadlocking on recorder lock");
        assert_eq!(
            got, pattern,
            "snapshot bytes must match pre-overwrite GPU contents exactly"
        );
        renderer.delete_buffer(buf);
    }

    #[test]
    fn early_kick_device_types_include_integrated_and_discrete_gpus() {
        assert!(super::is_early_kick_device_type(
            vk::PhysicalDeviceType::DISCRETE_GPU
        ));
        assert!(super::is_early_kick_device_type(
            vk::PhysicalDeviceType::INTEGRATED_GPU
        ));
        assert!(!super::is_early_kick_device_type(
            vk::PhysicalDeviceType::CPU
        ));
        assert!(!super::is_early_kick_device_type(
            vk::PhysicalDeviceType::VIRTUAL_GPU
        ));
        assert!(!super::is_early_kick_device_type(
            vk::PhysicalDeviceType::OTHER
        ));
    }

    #[test]
    fn compute_accesses_opaque_read_allows_back_to_back_reads_but_orders_writes() {
        use super::ComputeAccesses;

        let mut ro_a = ComputeAccesses::default();
        ro_a.set_opaque_read();
        let mut ro_b = ComputeAccesses::default();
        ro_b.set_opaque_read();
        assert!(!ro_a.conflicts_with(&ro_b));
        assert!(!ro_a.has_any_write());

        let mut rw = ComputeAccesses::default();
        rw.set_opaque();
        assert!(rw.has_any_write());
        assert!(ro_a.conflicts_with(&rw));
        assert!(rw.conflicts_with(&ro_a));
        assert!(rw.conflicts_with(&rw));

        let mut explicit_read = ComputeAccesses::default();
        explicit_read.add_buffer(1, 0, 256, false);
        assert!(!ro_a.conflicts_with(&explicit_read));
        assert!(!explicit_read.conflicts_with(&ro_a));

        let mut explicit_write = ComputeAccesses::default();
        explicit_write.add_buffer(1, 0, 256, true);
        assert!(ro_a.conflicts_with(&explicit_write));
        assert!(explicit_write.conflicts_with(&ro_a));
    }

    #[test]
    fn coalesced_barriers_merge_upload_compute_and_preserve_mirror_carry() {
        use super::{ComputeAccesses, take_recorded_barrier_count};
        use crate::buffer::buffer_pipeline_stages;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (buf, alloc) = device
            .create_host_buffer(
                4096,
                vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER,
                device.host_buffer_location(),
            )
            .expect("buffer");
        let stages = buffer_pipeline_stages(&device);

        {
            let mut rec = device.recorder();
            let _ = take_recorded_barrier_count();

            // Three disjoint uploads inside one batch emit ONLY 1 pre-barrier.
            for off in [0u64, 256, 512] {
                let _ = rec
                    .begin_buffer_upload_in_batch(&device, buf, off, 256, stages)
                    .expect("upload batch");
            }
            assert_eq!(
                take_recorded_barrier_count(),
                1,
                "3 disjoint uploads share 1 pre-barrier"
            );

            // Entering compute coalesces the buffer-upload post-barrier AND the
            // compute pre-barrier into ONE single vkCmdPipelineBarrier.
            let mut ro = ComputeAccesses::default();
            ro.set_opaque_read();
            let _ = rec
                .prepare_compute_barriers(
                    &device,
                    &ro,
                    1,
                    vk::PipelineStageFlags::empty(),
                    vk::PipelineStageFlags::empty(),
                    &[],
                )
                .expect("compute 1");
            rec.mark_compute_dispatched();
            assert_eq!(
                take_recorded_barrier_count(),
                1,
                "upload post-barrier + compute pre-barrier coalesce into 1 barrier"
            );

            // Back-to-back read-only opaque compute dispatch emits ZERO barriers.
            let _ = rec
                .prepare_compute_barriers(
                    &device,
                    &ro,
                    2,
                    vk::PipelineStageFlags::empty(),
                    vk::PipelineStageFlags::empty(),
                    &[],
                )
                .expect("compute 2");
            rec.mark_compute_dispatched();
            assert_eq!(
                take_recorded_barrier_count(),
                0,
                "consecutive read-only opaque compute dispatches need 0 barriers"
            );

            // Entering a buffer upload after compute coalesces the compute
            // post-barrier and the upload pre-barrier into ONE barrier.
            let _ = rec
                .begin_buffer_upload_in_batch(&device, buf, 1024, 256, stages)
                .expect("upload after compute");
            assert_eq!(
                take_recorded_barrier_count(),
                1,
                "compute post-barrier + upload pre-barrier coalesce into 1 barrier"
            );

            // Draining mirrors via `end_render_pass_reason` without carried mirrors
            // keeps `mirror_carry` enabled; draining a carried BDA (`Raw`) mirror
            // via reason 5 also keeps `mirror_carry` enabled for non-BDA `Bindings`
            // uploads, while a pure non-BDA carried reason-5 conflict disables it
            // with capped backoff (`<= 2` CBs).
            assert!(rec.is_mirror_carry_enabled());
            rec.end_render_pass_reason(&device, 3);
            assert!(rec.is_mirror_carry_enabled());
            assert!(
                rec.try_alloc_mirror_upload(
                    &device,
                    buf,
                    0,
                    &[0xAB; 64],
                    super::MirrorExposure::Raw,
                    false,
                )
                .is_some()
            );
            rec.end_render_pass_reason(&device, 5);
            assert!(
                rec.is_mirror_carry_enabled(),
                "BDA reason-5 drain must not disable mirror_carry for Bindings uploads"
            );
            assert_eq!(rec.mirror_conflicts, 0);
            rec.mirrors_carried = true;
            rec.end_render_pass_reason(&device, 5);
            assert!(!rec.is_mirror_carry_enabled());
            assert!(rec.mirror_carry_backoff <= 2);

            rec.flush_and_wait(&device).expect("drain");
        }
        device.destroy_buffer_alloc(buf, alloc);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wait_sync_flushes_deferred_strict_sync_and_outside_pass_readbacks_before_blocking() {
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");

        // Case 1: Deferred strict sync in active slot (K+1) must be submitted
        // BEFORE `wait_sync(K)` blocks on K.
        {
            let Some(gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };
            let sub_k = device.current_submission_id_fast().saturating_sub(1);
            {
                let mut rec = device.recorder();
                rec.create_sync(&device, 100, false);
                assert_eq!(rec.syncs.get(&100).copied(), Some(sub_k));
            }

            // Record work in K+1 and defer a strict sync while K is in flight.
            {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("open K+1");
                rec.create_sync(&device, 101, true);
                rec.strict_flush_pending
                    .as_mut()
                    .expect("deferred K+1")
                    .since = Instant::now() + Duration::from_secs(60);
                drop(rec);
            }
            let sub_k1 = sub_k + 1;
            assert_eq!(device.current_submission_id_fast(), sub_k1);
            assert!(device.strict_flush_pending_fast());

            // Helper waits until `wait_sync(100)` submits K+1 (advancing
            // `current_submission_id_fast` to K+2), and ONLY THEN releases K!
            let flushed_before_release = Arc::new(AtomicBool::new(false));
            let dev_clone = Arc::clone(&device);
            let flag_clone = Arc::clone(&flushed_before_release);
            let handle = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if dev_clone.current_submission_id_fast() > sub_k1 {
                        flag_clone.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::yield_now();
                }
                drop(gate);
            });

            device.wait_sync(100);
            handle.join().expect("helper thread");
            assert!(
                flushed_before_release.load(Ordering::Acquire),
                "wait_sync(K) must flush deferred strict sync K+1 BEFORE blocking on K"
            );
            device.flush_and_wait().expect("drain case 1");
        }

        // Case 2: A readback snapshot sitting outside an open render pass in
        // the active slot (K+1) IS submitted BEFORE `wait_sync(K)` blocks on K,
        // so the GPU executes K+1 immediately after K instead of waiting for
        // `READBACK_IDLE_FLUSH_INTERVAL`.
        {
            let Some(gate) = GpuGate::submit(&device) else {
                renderer.delete_buffer(buf);
                return;
            };
            let sub_k = device.current_submission_id_fast().saturating_sub(1);
            {
                let mut rec = device.recorder();
                rec.create_sync(&device, 200, false);
                assert_eq!(rec.syncs.get(&200).copied(), Some(sub_k));
            }

            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 201, Box::new(|_| {})));
            let sub_k1 = sub_k + 1;
            assert_eq!(device.current_submission_id_fast(), sub_k1);
            assert!(device.active_slot_has_readbacks_fast());
            assert!(!device.strict_flush_pending_fast());

            let flushed_before_release = Arc::new(AtomicBool::new(false));
            let dev_clone = Arc::clone(&device);
            let flag_clone = Arc::clone(&flushed_before_release);
            let handle = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if dev_clone.current_submission_id_fast() > sub_k1 {
                        flag_clone.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::yield_now();
                }
                drop(gate);
            });
            device.wait_sync(200);
            handle.join().expect("helper thread");
            assert!(
                flushed_before_release.load(Ordering::Acquire),
                "wait_sync(K) must flush outside-pass readback K+1 BEFORE blocking on K"
            );
            assert_eq!(device.current_submission_id_fast(), sub_k1 + 1);
            assert!(!device.active_slot_has_readbacks_fast());
            device.flush_and_wait().expect("drain case 2");
        }

        // Case 2b: `flush_deferred_if_outside_render_pass` MUST NOT split an
        // open render pass even when `active_slot_awaits_readback()` is true.
        {
            let (pipeline, _program) = triangle_pipeline(&device);
            let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
            pipeline.set_render_targets(&[Some(&rt)], None);
            pipeline.draw(3, 1, 0, 0);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                let sub_before = rec.current_submission_id();
                rec.note_direct_readback(&device, 205);
                assert!(device.active_slot_has_readbacks_fast());
                rec.flush_deferred_if_outside_render_pass(&device);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before,
                    "open render pass must never be split by flush_deferred_if_outside_render_pass"
                );
                assert!(rec.has_active_render_pass());
                rec.end_render_pass(&device);
                rec.flush_deferred_if_outside_render_pass(&device);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before + 1,
                    "once outside render pass, pending readback flushes immediately"
                );
                assert!(!device.active_slot_has_readbacks_fast());
                rec.flush_and_wait(&device).expect("drain case 2b");
            }
        }

        // Case 3: `flush_deferred_if_outside_render_pass` must NOT force-flush
        // an armed early kick (`allow_mid_pass_split == false`) and must NOT
        // split an open render pass.
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("open slot");
            let sub_before = rec.current_submission_id();
            rec.strict_flush_pending = Some(StrictDeferral {
                since: Instant::now(),
                max_time: STRICT_DEFER_MAX_TIME,
                max_cmds: STRICT_DEFER_MAX_COMMANDS,
                cmd_count: EARLY_KICK_MIN_CMDS,
                allow_mid_pass_split: false,
                is_readback_trailing: false,
                is_strict_sync: false,
            });
            device.set_strict_flush_pending(true);
            rec.flush_deferred_if_outside_render_pass(&device);
            assert_eq!(
                rec.current_submission_id(),
                sub_before,
                "armed early kick without mid-pass split must not force-flush on wait_sync"
            );
            rec.flush_and_wait(&device).expect("drain case 3");
        }

        // Case 4: Idle-timeout `flush_deferred_readback_or_strict` disarms an armed
        // early kick when the GPU is busy.
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                renderer.delete_buffer(buf);
                return;
            };
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("open slot");
            let idx = rec.active_slot.expect("active");
            rec.slots[idx].cmd_count = 32;
            rec.strict_flush_pending = Some(StrictDeferral {
                since: Instant::now(),
                max_time: STRICT_DEFER_MAX_TIME,
                max_cmds: STRICT_DEFER_MAX_COMMANDS,
                cmd_count: 32,
                allow_mid_pass_split: false,
                is_readback_trailing: false,
                is_strict_sync: false,
            });
            device.set_strict_flush_pending(true);
            let sub_before = rec.current_submission_id();
            rec.flush_deferred_readback_or_strict(&device);
            assert_eq!(
                rec.current_submission_id(),
                sub_before,
                "busy GPU must not flush armed early kick on idle timeout"
            );
            assert!(
                !device.strict_flush_pending_fast(),
                "armed early kick must be disarmed when GPU is busy"
            );
            drop(rec);
        }

        renderer.delete_buffer(buf);
    }

    #[test]
    fn guest_sync_waiter_skips_outside_pass_deferral_and_preserves_open_pass() {
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        // Create pipeline + render target BEFORE `GpuGate::submit` so `_gate`
        // drops before `pipeline` (`VulkanPipeline::drop` calls `flush_and_wait`).
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };

            // Outside a render pass: an active guest sync waiter prevents
            // `try_defer_strict_flush` from deferring a strict sync and causes
            // `note_command` to flush an unsubmitted readback immediately.
            device.note_guest_sync_waiter(1);
            assert_eq!(device.waiting_sync_threads_fast(), 1);
            {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("open slot");
                let sub_before = rec.current_submission_id();
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "outside-pass strict sync must not defer while a guest thread waits"
                );
                rec.note_direct_readback(&device, 301);
                rec.note_command(&device).expect("note command");
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before + 1,
                    "outside-pass pending readback must flush while a guest thread waits"
                );
            }

            // Inside an open render pass: an active guest sync waiter MUST NOT
            // split the pass on `note_command` even with a pending readback.
            pipeline.draw(3, 1, 0, 0);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                let sub_before = rec.current_submission_id();
                rec.note_direct_readback(&device, 302);
                rec.note_command(&device).expect("note command in pass");
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before,
                    "open render pass must not split for guest_sync_waiter readback"
                );
                assert!(rec.has_active_render_pass());
                rec.end_render_pass(&device);
            }
            device.note_guest_sync_waiter(-1);
            assert_eq!(device.waiting_sync_threads_fast(), 0);
        }

        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn readback_ring_accepts_2mib_snapshot_in_16mib_ring() {
        use super::{align_readback_len, reserve_ring_span};
        use std::collections::VecDeque;

        assert_eq!(READBACK_RING_CAPACITY, 32 * 1024 * 1024);
        assert_eq!(READBACK_MAX_SNAPSHOT_BYTES, 4 * 1024 * 1024);

        let mut live: VecDeque<(usize, usize)> = VecDeque::new();
        for i in 0..8usize {
            let off = reserve_ring_span(&live, READBACK_RING_CAPACITY, READBACK_MAX_SNAPSHOT_BYTES)
                .expect("4 MiB snapshot fits in 32 MiB ring");
            assert_eq!(off, i * READBACK_MAX_SNAPSHOT_BYTES);
            live.push_back((off, align_readback_len(READBACK_MAX_SNAPSHOT_BYTES)));
        }
        // 32 MiB ring is now completely full.
        assert_eq!(
            reserve_ring_span(&live, READBACK_RING_CAPACITY, READBACK_MAX_SNAPSHOT_BYTES),
            None
        );
        // Oversized (> 4 MiB) is rejected even when space exists.
        live.pop_front();
        assert_eq!(
            reserve_ring_span(
                &live,
                READBACK_RING_CAPACITY,
                READBACK_MAX_SNAPSHOT_BYTES + 1
            ),
            None
        );
        // Releasing oldest 4 MiB allows wraparound 4 MiB allocation at offset 0.
        assert_eq!(
            reserve_ring_span(&live, READBACK_RING_CAPACITY, READBACK_MAX_SNAPSHOT_BYTES),
            Some(0)
        );
    }

    #[test]
    fn readback_ring_drop_counter() {
        use super::{RB_RING_DROPPED, try_reserve_ring_span};
        use std::collections::VecDeque;
        use std::sync::atomic::Ordering;

        let before = RB_RING_DROPPED.load(Ordering::Relaxed);
        let mut live: VecDeque<(usize, usize)> = VecDeque::new();
        assert_eq!(
            try_reserve_ring_span(&mut live, 512, 256, &RB_RING_DROPPED),
            Some(0)
        );
        assert_eq!(
            try_reserve_ring_span(&mut live, 512, 256, &RB_RING_DROPPED),
            Some(256)
        );
        assert_eq!(RB_RING_DROPPED.load(Ordering::Relaxed), before);

        // Ring is full: two failed reservations increment RB_RING_DROPPED by 2.
        assert_eq!(
            try_reserve_ring_span(&mut live, 512, 128, &RB_RING_DROPPED),
            None
        );
        assert_eq!(
            try_reserve_ring_span(&mut live, 512, 64, &RB_RING_DROPPED),
            None
        );
        assert_eq!(RB_RING_DROPPED.load(Ordering::Relaxed), before + 2);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn subset_clear_fusion_merges_color_and_depth_clears_into_mrt_target() {
        use super::{ActiveRenderPass, RenderPassTarget};
        use ash::vk::Handle as _;

        let img = |raw: u64| vk::Image::from_raw(raw);
        let view = |raw: u64| vk::ImageView::from_raw(raw);
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let d24s8 = vk::Format::D24_UNORM_S8_UINT;
        let extent = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        let empty_cells: [Option<super::ImageUseCell>; MAX_COLOR_ATTACHMENTS] =
            std::array::from_fn(|_| None);
        let full_flags = [true; MAX_COLOR_ATTACHMENTS];

        let make_dr_target =
            |colors: &[(vk::ImageView, vk::Image, vk::Format)],
             ds: Option<(vk::ImageView, vk::Image, vk::Format, vk::ImageAspectFlags)>,
             ext: vk::Extent2D,
             layers: u32,
             samples: vk::SampleCountFlags,
             general_mask: u16| {
                let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
                let mut color_views = [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS];
                let mut color_images = [vk::Image::null(); MAX_COLOR_ATTACHMENTS];
                for (i, &(v, im, f)) in colors.iter().enumerate() {
                    color_views[i] = v;
                    color_images[i] = im;
                    color_formats[i] = f;
                }
                let (ds_view, ds_image, ds_format, ds_aspect) = ds.unwrap_or((
                    vk::ImageView::null(),
                    vk::Image::null(),
                    vk::Format::UNDEFINED,
                    vk::ImageAspectFlags::empty(),
                ));
                RenderPassTarget {
                    base: ActiveRenderPass {
                        render_pass: vk::RenderPass::null(),
                        rp_key: RenderPassKey {
                            color_count: u8::try_from(colors.len()).unwrap_or(0),
                            color_formats,
                            depth_stencil_format: ds_format,
                            samples,
                            clear_mask: 0,
                            general_subpass_mask: general_mask,
                        },
                        framebuffer: vk::Framebuffer::null(),
                        extent: ext,
                    },
                    layers,
                    color_views,
                    color_images,
                    color_layouts: [vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                        MAX_COLOR_ATTACHMENTS],
                    ds_view,
                    ds_image,
                    ds_aspect,
                    ds_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                }
            };

        let ds_aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let color_a_target = make_dr_target(
            &[(view(10), img(100), rgba)],
            None,
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        let color_b_target = make_dr_target(
            &[(view(20), img(200), rgba)],
            None,
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        let depth_only_target = make_dr_target(
            &[],
            Some((view(30), img(300), d24s8, ds_aspect)),
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );

        let val_a1 = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [1.0, 0.0, 0.0, 1.0],
            },
        };
        let val_a2 = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 1.0, 1.0],
            },
        };
        let val_b = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 1.0, 0.0, 1.0],
            },
        };

        // 1. Merge color-only (View A), depth-only (View D), stencil-only (View D),
        //    second color-only (View B), and overwriting color-only (View A).
        let mut pc = PendingRenderPassClear::new_dr_empty(&color_a_target);
        assert!(pc.try_merge_dr(
            &color_a_target,
            &empty_cells,
            full_flags,
            None,
            false,
            1 << 0,
            Some((0, val_a1)),
            None,
        ));
        assert!(pc.try_merge_dr(
            &depth_only_target,
            &empty_cells,
            full_flags,
            None,
            true,
            1 << 8,
            None,
            Some((true, 0.25, false, 0)),
        ));
        assert!(pc.try_merge_dr(
            &depth_only_target,
            &empty_cells,
            full_flags,
            None,
            true,
            1 << 9,
            None,
            Some((false, 0.0, true, 7)),
        ));
        assert!(pc.try_merge_dr(
            &color_b_target,
            &empty_cells,
            full_flags,
            None,
            false,
            1 << 0,
            Some((0, val_b)),
            None,
        ));
        assert!(pc.try_merge_dr(
            &color_a_target,
            &empty_cells,
            full_flags,
            None,
            false,
            1 << 0,
            Some((0, val_a2)),
            None,
        ));

        // Incompatible clears must fail transactionally without mutating `pc`:
        // - different extent
        let wrong_extent = make_dr_target(
            &[(view(40), img(400), rgba)],
            None,
            vk::Extent2D {
                width: 640,
                height: 360,
            },
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(!pc.try_merge_dr(
            &wrong_extent,
            &empty_cells,
            full_flags,
            None,
            false,
            1 << 0,
            Some((0, val_b)),
            None,
        ));
        // - different view aliasing View A's backing image
        let aliased_img_target = make_dr_target(
            &[(view(11), img(100), rgba)],
            None,
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(!pc.try_merge_dr(
            &aliased_img_target,
            &empty_cells,
            full_flags,
            None,
            false,
            1 << 0,
            Some((0, val_b)),
            None,
        ));
        // - conflicting DS view
        let other_ds_target = make_dr_target(
            &[],
            Some((view(31), img(301), d24s8, ds_aspect)),
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(!pc.try_merge_dr(
            &other_ds_target,
            &empty_cells,
            full_flags,
            None,
            true,
            1 << 8,
            None,
            Some((true, 1.0, false, 0)),
        ));

        // 2. Fuse into MRT draw target binding [View C (uncleared), View A, View B] + View D.
        let mrt_draw = make_dr_target(
            &[
                (view(50), img(500), rgba),
                (view(10), img(100), rgba),
                (view(20), img(200), rgba),
            ],
            Some((view(30), img(300), d24s8, ds_aspect)),
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            1 << 0, // uncleared slot 0 sampled in feedback loop is still allowed!
        );
        let plan = pc
            .plan_fusion(&mrt_draw)
            .expect("MRT superset target must fuse merged subset clears");
        assert_eq!(plan.clear_mask, (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9));
        // SAFETY: slots 1 & 2 hold color clear values, slot 8 holds depth_stencil.
        unsafe {
            assert_eq!(plan.clear_values[1].color.float32, [0.0, 0.0, 1.0, 1.0]);
            assert_eq!(plan.clear_values[2].color.float32, [0.0, 1.0, 0.0, 1.0]);
            assert_eq!(
                plan.clear_values[MAX_COLOR_ATTACHMENTS].depth_stencil.depth,
                0.25
            );
            assert_eq!(
                plan.clear_values[MAX_COLOR_ATTACHMENTS]
                    .depth_stencil
                    .stencil,
                7
            );
        }

        // 3. Fallback (returns `None` so caller flushes standalone):
        // - Missing depth attachment (would lose pending DS clear!)
        let missing_ds = make_dr_target(
            &[(view(10), img(100), rgba), (view(20), img(200), rgba)],
            None,
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(pc.plan_fusion(&missing_ds).is_none());

        // - Missing one cleared color attachment (View B)
        let missing_color = make_dr_target(
            &[(view(10), img(100), rgba)],
            Some((view(30), img(300), d24s8, ds_aspect)),
            extent,
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(pc.plan_fusion(&missing_color).is_none());

        // - Extent mismatch
        let mismatched_extent = make_dr_target(
            &[(view(10), img(100), rgba), (view(20), img(200), rgba)],
            Some((view(30), img(300), d24s8, ds_aspect)),
            vk::Extent2D {
                width: 640,
                height: 360,
            },
            1,
            vk::SampleCountFlags::TYPE_1,
            0,
        );
        assert!(pc.plan_fusion(&mismatched_extent).is_none());

        // - Cleared attachment sampled in pass (feedback loop on remapped slot 1 or DS)
        let mut sampled_color = mrt_draw;
        sampled_color.base.rp_key.general_subpass_mask = 1 << 1;
        assert!(pc.plan_fusion(&sampled_color).is_none());

        let mut sampled_ds = mrt_draw;
        sampled_ds.base.rp_key.general_subpass_mask = 1 << 8;
        assert!(pc.plan_fusion(&sampled_ds).is_none());

        // - Layer count or sample count mismatch
        let mut wrong_layers = mrt_draw;
        wrong_layers.layers = 2;
        assert!(pc.plan_fusion(&wrong_layers).is_none());

        let mut wrong_samples = mrt_draw;
        wrong_samples.base.rp_key.samples = vk::SampleCountFlags::TYPE_4;
        assert!(pc.plan_fusion(&wrong_samples).is_none());
    }

    /// Fragment shader returning `c[0] + c[64]` of the `readonly buffer { vec4 c[]; }` at
    /// set 1, binding 0.
    const SSBO_READ_FRAG_SPV: &[u32] = &[
        0x0723_0203,
        0x0001_0500,
        0x000d_000b,
        0x0000_0017,
        0x0000_0000,
        0x0002_0011,
        0x0000_0001,
        0x0006_000b,
        0x0000_0001,
        0x4c53_4c47,
        0x6474_732e,
        0x3035_342e,
        0x0000_0000,
        0x0003_000e,
        0x0000_0000,
        0x0000_0001,
        0x0007_000f,
        0x0000_0004,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0000_0009,
        0x0000_000d,
        0x0003_0010,
        0x0000_0004,
        0x0000_0007,
        0x0003_0003,
        0x0000_0002,
        0x0000_01c2,
        0x000a_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x7063_5f45,
        0x7473_5f70,
        0x5f65_6c79,
        0x656e_696c,
        0x7269_645f,
        0x6974_6365,
        0x0000_6576,
        0x0008_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x6e69_5f45,
        0x6475_6c63,
        0x6964_5f65,
        0x7463_6572,
        0x0065_7669,
        0x0004_0005,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0003_0005,
        0x0000_0009,
        0x0000_006f,
        0x0003_0005,
        0x0000_000b,
        0x0000_0042,
        0x0004_0006,
        0x0000_000b,
        0x0000_0000,
        0x0000_0063,
        0x0003_0005,
        0x0000_000d,
        0x0000_0062,
        0x0004_0047,
        0x0000_0009,
        0x0000_001e,
        0x0000_0000,
        0x0004_0047,
        0x0000_000a,
        0x0000_0006,
        0x0000_0010,
        0x0003_0047,
        0x0000_000b,
        0x0000_0002,
        0x0004_0048,
        0x0000_000b,
        0x0000_0000,
        0x0000_0018,
        0x0005_0048,
        0x0000_000b,
        0x0000_0000,
        0x0000_0023,
        0x0000_0000,
        0x0003_0047,
        0x0000_000d,
        0x0000_0018,
        0x0004_0047,
        0x0000_000d,
        0x0000_0021,
        0x0000_0000,
        0x0004_0047,
        0x0000_000d,
        0x0000_0022,
        0x0000_0001,
        0x0002_0013,
        0x0000_0002,
        0x0003_0021,
        0x0000_0003,
        0x0000_0002,
        0x0003_0016,
        0x0000_0006,
        0x0000_0020,
        0x0004_0017,
        0x0000_0007,
        0x0000_0006,
        0x0000_0004,
        0x0004_0020,
        0x0000_0008,
        0x0000_0003,
        0x0000_0007,
        0x0004_003b,
        0x0000_0008,
        0x0000_0009,
        0x0000_0003,
        0x0003_001d,
        0x0000_000a,
        0x0000_0007,
        0x0003_001e,
        0x0000_000b,
        0x0000_000a,
        0x0004_0020,
        0x0000_000c,
        0x0000_000c,
        0x0000_000b,
        0x0004_003b,
        0x0000_000c,
        0x0000_000d,
        0x0000_000c,
        0x0004_0015,
        0x0000_000e,
        0x0000_0020,
        0x0000_0001,
        0x0004_002b,
        0x0000_000e,
        0x0000_000f,
        0x0000_0000,
        0x0004_0020,
        0x0000_0010,
        0x0000_000c,
        0x0000_0007,
        0x0004_002b,
        0x0000_000e,
        0x0000_0013,
        0x0000_0040,
        0x0005_0036,
        0x0000_0002,
        0x0000_0004,
        0x0000_0000,
        0x0000_0003,
        0x0002_00f8,
        0x0000_0005,
        0x0006_0041,
        0x0000_0010,
        0x0000_0011,
        0x0000_000d,
        0x0000_000f,
        0x0000_000f,
        0x0004_003d,
        0x0000_0007,
        0x0000_0012,
        0x0000_0011,
        0x0006_0041,
        0x0000_0010,
        0x0000_0014,
        0x0000_000d,
        0x0000_000f,
        0x0000_0013,
        0x0004_003d,
        0x0000_0007,
        0x0000_0015,
        0x0000_0014,
        0x0005_0081,
        0x0000_0007,
        0x0000_0016,
        0x0000_0012,
        0x0000_0015,
        0x0003_003e,
        0x0000_0009,
        0x0000_0016,
        0x0001_00fd,
        0x0001_0038,
    ];

    /// Fragment shader storing `vec4(0, 0, 1, 1)` to `c[0]` of the `buffer { vec4 c[]; }` at
    /// set 1, binding 0, and returning opaque black.
    const SSBO_WRITE_FRAG_SPV: &[u32] = &[
        0x0723_0203,
        0x0001_0500,
        0x000d_000b,
        0x0000_0016,
        0x0000_0000,
        0x0002_0011,
        0x0000_0001,
        0x0006_000b,
        0x0000_0001,
        0x4c53_4c47,
        0x6474_732e,
        0x3035_342e,
        0x0000_0000,
        0x0003_000e,
        0x0000_0000,
        0x0000_0001,
        0x0007_000f,
        0x0000_0004,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0000_000b,
        0x0000_0014,
        0x0003_0010,
        0x0000_0004,
        0x0000_0007,
        0x0003_0003,
        0x0000_0002,
        0x0000_01c2,
        0x000a_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x7063_5f45,
        0x7473_5f70,
        0x5f65_6c79,
        0x656e_696c,
        0x7269_645f,
        0x6974_6365,
        0x0000_6576,
        0x0008_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x6e69_5f45,
        0x6475_6c63,
        0x6964_5f65,
        0x7463_6572,
        0x0065_7669,
        0x0004_0005,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0003_0005,
        0x0000_0009,
        0x0000_0042,
        0x0004_0006,
        0x0000_0009,
        0x0000_0000,
        0x0000_0063,
        0x0003_0005,
        0x0000_000b,
        0x0000_0062,
        0x0003_0005,
        0x0000_0014,
        0x0000_006f,
        0x0004_0047,
        0x0000_0008,
        0x0000_0006,
        0x0000_0010,
        0x0003_0047,
        0x0000_0009,
        0x0000_0002,
        0x0005_0048,
        0x0000_0009,
        0x0000_0000,
        0x0000_0023,
        0x0000_0000,
        0x0004_0047,
        0x0000_000b,
        0x0000_0021,
        0x0000_0000,
        0x0004_0047,
        0x0000_000b,
        0x0000_0022,
        0x0000_0001,
        0x0004_0047,
        0x0000_0014,
        0x0000_001e,
        0x0000_0000,
        0x0002_0013,
        0x0000_0002,
        0x0003_0021,
        0x0000_0003,
        0x0000_0002,
        0x0003_0016,
        0x0000_0006,
        0x0000_0020,
        0x0004_0017,
        0x0000_0007,
        0x0000_0006,
        0x0000_0004,
        0x0003_001d,
        0x0000_0008,
        0x0000_0007,
        0x0003_001e,
        0x0000_0009,
        0x0000_0008,
        0x0004_0020,
        0x0000_000a,
        0x0000_000c,
        0x0000_0009,
        0x0004_003b,
        0x0000_000a,
        0x0000_000b,
        0x0000_000c,
        0x0004_0015,
        0x0000_000c,
        0x0000_0020,
        0x0000_0001,
        0x0004_002b,
        0x0000_000c,
        0x0000_000d,
        0x0000_0000,
        0x0004_002b,
        0x0000_0006,
        0x0000_000e,
        0x0000_0000,
        0x0004_002b,
        0x0000_0006,
        0x0000_000f,
        0x3f80_0000,
        0x0007_002c,
        0x0000_0007,
        0x0000_0010,
        0x0000_000e,
        0x0000_000e,
        0x0000_000f,
        0x0000_000f,
        0x0004_0020,
        0x0000_0011,
        0x0000_000c,
        0x0000_0007,
        0x0004_0020,
        0x0000_0013,
        0x0000_0003,
        0x0000_0007,
        0x0004_003b,
        0x0000_0013,
        0x0000_0014,
        0x0000_0003,
        0x0007_002c,
        0x0000_0007,
        0x0000_0015,
        0x0000_000e,
        0x0000_000e,
        0x0000_000e,
        0x0000_000f,
        0x0005_0036,
        0x0000_0002,
        0x0000_0004,
        0x0000_0000,
        0x0000_0003,
        0x0002_00f8,
        0x0000_0005,
        0x0006_0041,
        0x0000_0011,
        0x0000_0012,
        0x0000_000b,
        0x0000_000d,
        0x0000_000d,
        0x0003_003e,
        0x0000_0012,
        0x0000_0010,
        0x0003_003e,
        0x0000_0014,
        0x0000_0015,
        0x0001_00fd,
        0x0001_0038,
    ];

    /// Fragment shader returning the `vec4` at the raw device address in the uniform buffer
    /// at set 0, binding 0.
    const BDA_READ_FRAG_SPV: &[u32] = &[
        0x0723_0203,
        0x0001_0500,
        0x000d_000b,
        0x0000_0017,
        0x0000_0000,
        0x0002_0011,
        0x0000_0001,
        0x0002_0011,
        0x0000_14e3,
        0x0006_000b,
        0x0000_0001,
        0x4c53_4c47,
        0x6474_732e,
        0x3035_342e,
        0x0000_0000,
        0x0003_000e,
        0x0000_14e4,
        0x0000_0001,
        0x0007_000f,
        0x0000_0004,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0000_0009,
        0x0000_000e,
        0x0003_0010,
        0x0000_0004,
        0x0000_0007,
        0x0003_0003,
        0x0000_0002,
        0x0000_01cc,
        0x0007_0004,
        0x455f_4c47,
        0x625f_5458,
        0x6566_6675,
        0x6572_5f72,
        0x6572_6566,
        0x0065_636e,
        0x000a_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x7063_5f45,
        0x7473_5f70,
        0x5f65_6c79,
        0x656e_696c,
        0x7269_645f,
        0x6974_6365,
        0x0000_6576,
        0x0008_0004,
        0x475f_4c47,
        0x4c47_4f4f,
        0x6e69_5f45,
        0x6475_6c63,
        0x6964_5f65,
        0x7463_6572,
        0x0065_7669,
        0x0004_0005,
        0x0000_0004,
        0x6e69_616d,
        0x0000_0000,
        0x0003_0005,
        0x0000_0009,
        0x0000_006f,
        0x0003_0005,
        0x0000_000b,
        0x0000_0055,
        0x0004_0006,
        0x0000_000b,
        0x0000_0000,
        0x0000_0070,
        0x0003_0005,
        0x0000_000c,
        0x0000_0050,
        0x0004_0006,
        0x0000_000c,
        0x0000_0000,
        0x0000_0063,
        0x0003_0005,
        0x0000_000e,
        0x0000_0075,
        0x0004_0047,
        0x0000_0009,
        0x0000_001e,
        0x0000_0000,
        0x0003_0047,
        0x0000_000b,
        0x0000_0002,
        0x0005_0048,
        0x0000_000b,
        0x0000_0000,
        0x0000_0023,
        0x0000_0000,
        0x0003_0047,
        0x0000_000c,
        0x0000_0002,
        0x0004_0048,
        0x0000_000c,
        0x0000_0000,
        0x0000_0018,
        0x0005_0048,
        0x0000_000c,
        0x0000_0000,
        0x0000_0023,
        0x0000_0000,
        0x0004_0047,
        0x0000_000e,
        0x0000_0021,
        0x0000_0000,
        0x0004_0047,
        0x0000_000e,
        0x0000_0022,
        0x0000_0000,
        0x0002_0013,
        0x0000_0002,
        0x0003_0021,
        0x0000_0003,
        0x0000_0002,
        0x0003_0016,
        0x0000_0006,
        0x0000_0020,
        0x0004_0017,
        0x0000_0007,
        0x0000_0006,
        0x0000_0004,
        0x0004_0020,
        0x0000_0008,
        0x0000_0003,
        0x0000_0007,
        0x0004_003b,
        0x0000_0008,
        0x0000_0009,
        0x0000_0003,
        0x0003_0027,
        0x0000_000a,
        0x0000_14e5,
        0x0003_001e,
        0x0000_000b,
        0x0000_000a,
        0x0003_001e,
        0x0000_000c,
        0x0000_0007,
        0x0004_0020,
        0x0000_000a,
        0x0000_14e5,
        0x0000_000c,
        0x0004_0020,
        0x0000_000d,
        0x0000_0002,
        0x0000_000b,
        0x0004_003b,
        0x0000_000d,
        0x0000_000e,
        0x0000_0002,
        0x0004_0015,
        0x0000_000f,
        0x0000_0020,
        0x0000_0001,
        0x0004_002b,
        0x0000_000f,
        0x0000_0010,
        0x0000_0000,
        0x0004_0020,
        0x0000_0011,
        0x0000_0002,
        0x0000_000a,
        0x0004_0020,
        0x0000_0014,
        0x0000_14e5,
        0x0000_0007,
        0x0005_0036,
        0x0000_0002,
        0x0000_0004,
        0x0000_0000,
        0x0000_0003,
        0x0002_00f8,
        0x0000_0005,
        0x0005_0041,
        0x0000_0011,
        0x0000_0012,
        0x0000_000e,
        0x0000_0010,
        0x0004_003d,
        0x0000_000a,
        0x0000_0013,
        0x0000_0012,
        0x0005_0041,
        0x0000_0014,
        0x0000_0015,
        0x0000_0013,
        0x0000_0010,
        0x0006_003d,
        0x0000_0007,
        0x0000_0016,
        0x0000_0015,
        0x0000_0002,
        0x0000_0010,
        0x0003_003e,
        0x0000_0009,
        0x0000_0016,
        0x0001_00fd,
        0x0001_0038,
    ];

    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const WHITE: [u8; 4] = [255; 4];

    /// The `vec4` that a shader returns as the given color.
    fn vec4(color: [u8; 4]) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (dst, channel) in bytes.chunks_exact_mut(4).zip(color) {
            dst.copy_from_slice(&(f32::from(channel) / 255.0).to_le_bytes());
        }
        bytes
    }

    /// Draws that each fill one column of a render target with a color read from a buffer,
    /// so that the target shows which bytes every draw got to see.
    struct ColumnDraws {
        device: Arc<VulkanDevice>,
        buffers: Arc<crate::buffer::BufferRegistry>,
        pipeline: VulkanPipeline,
        uniform: VulkanProgram,
        storage: VulkanProgram,
        storage_write: VulkanProgram,
        /// `None` without support for buffer device addresses.
        raw: Option<VulkanProgram>,
        rt: VulkanTexture,
        width: u32,
    }

    impl ColumnDraws {
        /// Returns `None` if Vulkan is unavailable.
        fn new(width: u32) -> Option<Self> {
            let Ok(device) = VulkanDevice::new() else {
                eprintln!("skipping: Vulkan unavailable");
                return None;
            };
            Some(Self::with_device(device, width))
        }

        fn with_device(device: VulkanDevice, width: u32) -> Self {
            use ryujinx_graphics_gal::{
                Pipeline, ResourceDescriptor, ResourceDescriptorCollection, ResourceLayout,
                ResourceStages, ResourceType, ShaderInfo, ShaderSource, ShaderStage,
                TargetLanguage,
            };

            let device = Arc::new(device);
            let source = |words: &[u32], stage| ShaderSource {
                code: None,
                binary_code: Some(words.iter().flat_map(|w| w.to_le_bytes()).collect()),
                stage,
                language: TargetLanguage::Spirv,
            };
            // Uniform buffers go to set 0 and storage buffers to set 1, like the guest's.
            let sets = [ResourceType::UniformBuffer, ResourceType::StorageBuffer]
                .map(|resource_type| ResourceDescriptorCollection {
                    descriptors: vec![ResourceDescriptor {
                        binding: 0,
                        count: 1,
                        resource_type,
                        stages: ResourceStages::FRAGMENT,
                    }],
                })
                .to_vec();
            let info = ShaderInfo {
                fragment_output_map: u32::MAX,
                resource_layout: ResourceLayout {
                    sets,
                    set_usages: vec![],
                },
                pipeline_state: None,
                from_cache: false,
                uses_hmma: false,
            };
            let program = |frag| {
                let shaders = [
                    source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
                    source(frag, ShaderStage::Fragment),
                ];
                VulkanProgram::new_with_info(Arc::clone(&device), &shaders, Some(&info))
                    .expect("program")
            };
            let uniform = program(crate::shaders::UBO_FRAG_SPV);
            let storage = program(SSBO_READ_FRAG_SPV);
            let storage_write = program(SSBO_WRITE_FRAG_SPV);
            let raw = device
                .buffer_device_address_supported()
                .then(|| program(BDA_READ_FRAG_SPV));
            let rt = VulkanTexture::new(Arc::clone(&device), width, 8).expect("render target");
            let buffers = Arc::new(crate::buffer::BufferRegistry::default());
            buffers.attach_device(&device);
            let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
            pipeline.set_render_targets(&[Some(&rt)], None);
            Self {
                device,
                buffers,
                pipeline,
                uniform,
                storage,
                storage_write,
                raw,
                rt,
                width,
            }
        }

        /// A buffer that goes to VRAM the CPU cannot map, if there is any, from 64 KiB on.
        fn buffer(&self, size: usize) -> BufferHandle {
            use ryujinx_graphics_gal::BufferAccess;

            self.buffers
                .create_with_access(&self.device, size, BufferAccess::DEVICE_MEMORY)
                .expect("buffer")
        }

        /// Pretend that the open command buffer changes all of `buffer`, so that only the
        /// GPU knows its bytes.
        fn forget_cpu_copy(&self, buffer: BufferHandle) {
            self.buffers.mark_gpu_written_ranges(
                &[(buffer, 0, usize::MAX)],
                self.device.current_submission_id_fast(),
                self.device.retired_submission_id_fast(),
            );
        }

        fn draw_column(&self, column: i32) {
            use ryujinx_graphics_gal::{Pipeline, Rectangle};

            self.pipeline
                .set_scissors(&[Rectangle::new(column, 0, 1, 8)]);
            self.pipeline.draw(3, 1, 0, 0);
        }

        /// Fill `column` with the `vec4` of a uniform buffer.
        fn uniform(&self, column: i32, buffer: BufferHandle, offset: i32) {
            use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

            self.pipeline.set_program(&self.uniform);
            self.pipeline.set_uniform_buffers(&[BufferAssignment::new(
                0,
                BufferRange::new(buffer, offset, 16),
            )]);
            self.draw_column(column);
        }

        /// Fill `column` with the sum of the `vec4`s at `offset` and 1024 bytes later, in a
        /// storage buffer declared to be `size` bytes long.
        fn storage(&self, column: i32, buffer: BufferHandle, offset: i32, size: i32) {
            use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

            self.pipeline.set_program(&self.storage);
            self.pipeline.set_storage_buffers(&[BufferAssignment::new(
                0,
                BufferRange::new(buffer, offset, size),
            )]);
            self.draw_column(column);
        }

        /// Fill `column` with black while storing blue at `offset`.
        fn storage_write(&self, column: i32, buffer: BufferHandle, offset: i32) {
            use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

            self.pipeline.set_program(&self.storage_write);
            self.pipeline.set_storage_buffers(&[BufferAssignment::new(
                0,
                BufferRange::with_write(buffer, offset, 16, true),
            )]);
            self.draw_column(column);
        }

        /// Fill `column` with the `vec4` at the address stored at `offset` in `pointers`.
        fn raw(&self, column: i32, pointers: BufferHandle, offset: i32) {
            use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

            self.pipeline
                .set_program(self.raw.as_ref().expect("buffer device addresses"));
            self.pipeline.set_uniform_buffers(&[BufferAssignment::new(
                0,
                BufferRange::new(pointers, offset, 16),
            )]);
            self.draw_column(column);
        }

        /// Colors of the first columns once all draws are done.
        fn columns(&self, count: usize) -> Vec<[u8; 4]> {
            let (pixels, new_layout) = self
                .device
                .download_pixels(self.rt.image(), self.rt.current_layout(), self.width, 8)
                .expect("readback");
            self.rt.set_layout(new_layout);
            pixels
                .chunks_exact(4)
                .take(count)
                .map(|texel| texel.try_into().expect("4 bytes"))
                .collect()
        }

        /// Forget the passes ended and barriers recorded so far.
        fn start_counting(&self) {
            assert!(self.device.recorder().has_active_render_pass());
            super::ENDED_PASSES.with(|c| c.set(0));
            let _ = super::take_recorded_barrier_count();
        }

        /// Check that the render pass stayed open, and without any barrier, since
        /// [`Self::start_counting`].
        fn assert_pass_unbroken(&self) {
            assert_eq!(ended_passes(), 0, "render pass was ended");
            assert_eq!(super::take_recorded_barrier_count(), 0);
            assert!(self.device.recorder().has_active_render_pass());
        }
    }

    fn ended_passes() -> u64 {
        super::ENDED_PASSES.with(Cell::get)
    }

    #[test]
    fn writes_to_bytes_only_earlier_submissions_use_go_ahead_of_the_open_pass() {
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        for size in [4096, 256 * 1024] {
            let (data, other) = (t.buffer(size), t.buffer(4096));
            t.buffers.set_data(data, 0, &vec4(RED));
            t.buffers.set_data(other, 0, &vec4(BLUE));
            t.device.flush_and_wait().expect("drain setup");

            let Some(gate) = GpuGate::submit(&t.device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            t.uniform(0, data, 0);
            t.device.flush().expect("submit");
            t.uniform(1, other, 0);
            t.start_counting();

            // The GPU has not even started the draw that needs the red.
            t.buffers.set_data(data, 0, &vec4(GREEN));
            assert!(
                !t.device.has_deferred_mirrors_fast(),
                "nothing to copy back"
            );
            t.uniform(2, data, 0);
            // The open command buffer uses the bytes now, so this one comes after them.
            t.buffers.set_data(data, 0, &vec4(WHITE));
            assert!(t.device.has_deferred_mirrors_fast());
            t.uniform(3, data, 0);
            t.assert_pass_unbroken();

            drop(gate);
            assert_eq!(t.columns(4), [RED, BLUE, GREEN, WHITE], "{size} bytes");
            assert_eq!(t.buffers.get_data(data, 0, 16), vec4(WHITE));
            t.device.flush_and_wait().expect("drain");
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn a_whole_buffer_use_in_an_earlier_submission_does_not_hide_one_in_the_open_pass() {
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        let data = t.buffer(4096);
        t.buffers.set_data(data, 0, &vec4(RED));
        t.device.flush_and_wait().expect("drain setup");
        let Some(gate) = GpuGate::submit(&t.device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        t.uniform(0, data, 0);
        let sub_id = t.device.current_submission_id_fast();
        let _ = t.buffers.vk_buffer_marked(data, sub_id);
        t.device.flush().expect("submit");

        t.uniform(1, data, 0);
        t.start_counting();
        t.buffers.set_data(data, 0, &vec4(GREEN));
        t.uniform(2, data, 0);
        t.assert_pass_unbroken();
        drop(gate);
        assert_eq!(t.columns(3), [RED, RED, GREEN]);
        t.buffers.clear(&t.device);
    }

    #[test]
    fn raw_address_reads_only_end_the_pass_for_writes_after_an_earlier_one_in_it() {
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        if t.raw.is_none() {
            eprintln!("skipping: no buffer device addresses");
            return;
        }
        let (data, other, pointers) = (t.buffer(4096), t.buffer(4096), t.buffer(4096));
        t.buffers.set_data(data, 0, &vec4(RED));
        t.buffers.set_data(other, 0, &vec4(BLUE));
        let address = t.buffers.get_device_address(data);
        t.buffers.set_data(pointers, 0, &address.to_le_bytes());
        t.device.flush_and_wait().expect("drain setup");

        let Some(gate) = GpuGate::submit(&t.device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        t.raw(0, pointers, 0);
        t.device.flush().expect("submit");
        t.uniform(1, other, 0);
        t.start_counting();
        // No draw in the open command buffer can have read this through its address.
        t.buffers.set_data(data, 0, &vec4(GREEN));
        t.raw(2, pointers, 0);
        t.assert_pass_unbroken();
        // Now one may have, and the next has to see the new value at the same address.
        t.buffers.set_data(data, 0, &vec4(WHITE));
        t.raw(3, pointers, 0);
        assert_eq!(ended_passes(), 1);

        // A raw read is the only use of the bytes in the open command buffer, and leaves no
        // mark on them. The write must still stay behind it.
        t.device.flush().expect("submit");
        t.raw(4, pointers, 0);
        t.start_counting();
        t.buffers.set_data(data, 0, &vec4(RED));
        t.raw(5, pointers, 0);
        assert_eq!(ended_passes(), 1);

        drop(gate);
        assert_eq!(t.columns(6), [RED, BLUE, GREEN, WHITE, WHITE, RED]);
        t.buffers.clear(&t.device);
    }

    /// Draws on a device that has all larger buffers in memory the CPU cannot map.
    fn vram_columns(width: u32) -> Option<ColumnDraws> {
        let Ok(mut device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return None;
        };
        device.force_vram_buffers();
        Some(ColumnDraws::with_device(device, width))
    }

    #[test]
    fn uploads_already_written_back_complete_bindings_of_later_passes() {
        const SIZE: usize = 64 * 1024;

        let Some(t) = vram_columns(8) else {
            return;
        };
        let (data, src) = (t.buffer(SIZE), t.buffer(SIZE));
        t.buffers.set_data(src, 0, &vec4(RED).repeat(SIZE / 16));
        t.buffers.copy(src, data, 0, 0, SIZE);
        t.forget_cpu_copy(data);
        t.device.flush_and_wait().expect("drain setup");

        t.uniform(0, data, 0);
        t.uniform(1, data, 1024);
        t.buffers.set_data(data, 0, &vec4(GREEN));
        t.uniform(2, data, 0);
        // The copies in between keep the first upload from being hoisted, and its bytes
        // from being copied ahead of the command buffer.
        t.device.end_render_pass_reason(5);
        t.uniform(3, data, 0);
        t.start_counting();
        for (column, color) in [(4, BLUE), (5, WHITE)] {
            t.buffers.set_data(data, 1024, &vec4(color));
            t.storage(column, data, 0, 2048);
        }
        t.assert_pass_unbroken();
        // A newer mirror of the same bytes wins.
        t.buffers.set_data(data, 0, &vec4(BLUE));
        t.storage(6, data, 0, 2048);
        t.uniform(7, data, 0);
        t.assert_pass_unbroken();
        assert_eq!(
            t.columns(8),
            [
                RED,
                RED,
                GREEN,
                GREEN,
                [0, 255, 255, 255],
                WHITE,
                WHITE,
                BLUE
            ]
        );
        t.buffers.clear(&t.device);
    }

    #[test]
    fn large_storage_buffers_take_what_is_not_mirrored_from_the_gpu() {
        let Some(t) = vram_columns(8) else {
            return;
        };
        for size in [128 * 1024, 256 * 1024] {
            let (data, src) = (t.buffer(size), t.buffer(size));
            t.buffers.set_data(src, 0, &vec4(RED).repeat(size / 16));
            t.buffers.copy(src, data, 0, 0, size);
            t.forget_cpu_copy(data);
            t.device.flush_and_wait().expect("drain setup");

            let bound = i32::try_from(size).expect("size");
            t.storage(0, data, 0, bound);
            t.start_counting();
            t.buffers.set_data(data, 1024, &vec4(GREEN));
            t.storage(1, data, 0, bound);
            t.assert_pass_unbroken();
            assert_eq!(t.columns(2), [RED, [255, 255, 0, 255]], "{size} bytes");
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn raw_writes_that_keep_breaking_passes_are_submitted_unless_much_is_queued() {
        use crate::pipeline::{BDA_SPLIT_MAX_QUEUED, BDA_SPLIT_MIN_MIRROR_BREAKS};

        const YELLOW: [u8; 4] = [255, 255, 0, 255];
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        let data = t.buffer(4096);
        t.buffers.set_data(data, 0, &vec4(RED));
        if t.buffers.get_device_address(data) == 0 {
            eprintln!("skipping: no buffer device addresses");
            t.buffers.clear(&t.device);
            return;
        }
        t.device.flush_and_wait().expect("drain setup");
        let open = || t.device.current_submission_id_fast();
        // Change a part of the color. Returns the render passes this ends.
        let update = |column: i32| {
            let green = f32::from(u8::from(column % 2 != 0));
            t.buffers.set_data(data, 4, &green.to_le_bytes());
            let before = ended_passes();
            t.uniform(column, data, 0);
            ended_passes() - before
        };

        for is_busy in [false, true] {
            let Some(gate) = GpuGate::submit(&t.device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            if is_busy {
                let mut rec = t.device.recorder();
                while rec.queued_len() < BDA_SPLIT_MAX_QUEUED {
                    rec.ensure_recording(&t.device).expect("command buffer");
                    rec.flush(&t.device).expect("submit");
                }
                drop(rec);
            }
            let first = open();
            t.uniform(0, data, 0);
            // Might have changed anything in the buffer, and the CPU does not know.
            t.device.note_bda_write();
            let split_col = i32::from(BDA_SPLIT_MIN_MIRROR_BREAKS);
            for col in 1..split_col {
                assert_eq!(update(col), 1);
                assert_eq!(open(), first, "not enough breaks to split yet");
            }
            assert_eq!(update(split_col), 1);
            if is_busy {
                for col in (split_col + 1)..=4 {
                    assert_eq!(update(col), 1);
                }
                assert_eq!(open(), first, "too many submissions in flight");
            } else {
                assert_eq!(open(), first + 1);
                for col in (split_col + 1)..=4 {
                    assert_eq!(update(col), 0);
                }
                assert_eq!(open(), first + 1);
            }
            drop(gate);
            assert_eq!(t.columns(5), [RED, YELLOW, RED, YELLOW, RED]);
            t.device.flush_and_wait().expect("drain");
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn partly_mirrored_uniforms_take_the_rest_from_the_gpu_without_ending_the_pass() {
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        // Fills of more than 256 KiB in VRAM are left to the GPU, too.
        for size in [4096, 512 * 1024] {
            let data = t.buffer(size);
            t.buffers.set_data(data, 0, &vec4(RED));
            t.device.flush_and_wait().expect("drain setup");
            let Some(gate) = GpuGate::submit(&t.device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            t.uniform(0, data, 0);
            // Only the GPU knows these bytes, and it will not write them before the gate
            // opens.
            t.buffers.fill(data, 0, size, 1.0f32.to_bits());
            t.device.flush().expect("submit");

            t.uniform(1, data, 0);
            t.start_counting();
            t.buffers.set_data(data, 4, &0.0f32.to_le_bytes());
            t.uniform(2, data, 0);
            t.buffers.set_data(data, 8, &0.0f32.to_le_bytes());
            t.uniform(3, data, 0);
            t.assert_pass_unbroken();
            drop(gate);
            let magenta = [255, 0, 255, 255];
            assert_eq!(t.columns(4), [RED, WHITE, magenta, RED], "{size} bytes");

            // Bytes written in the middle of the open command buffer exist nowhere else yet
            // once `fill` exceeds the 64 KiB in-pass staging mirror cap; smaller fills
            // mirror in-pass so subsequent partial `set_data` stays unbroken too.
            t.uniform(4, data, 0);
            t.buffers.fill(data, 0, size, 1.0f32.to_bits());
            t.uniform(5, data, 0);
            t.start_counting();
            t.buffers.set_data(data, 0, &0.0f32.to_le_bytes());
            t.uniform(6, data, 0);
            assert_eq!(ended_passes(), u64::from(size > 64 * 1024), "{size} bytes");
            let cyan = [0, 255, 255, 255];
            assert_eq!(t.columns(7)[4..], [RED, WHITE, cyan], "{size} bytes");
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn read_only_storage_sees_mirrored_bytes_behind_its_declared_range() {
        use ryujinx_graphics_gal::Pipeline;

        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        let data = t.buffer(4096);
        t.buffers.set_data(data, 0, &[0; 4096]);
        t.buffers.set_data(data, 0, &vec4(RED));
        t.storage(0, data, 0, 4096);
        t.start_counting();
        // Part of the second vector the shader adds up, 1024 bytes behind the first.
        t.buffers.set_data(data, 1024 + 4, &1.0f32.to_le_bytes());
        t.storage(1, data, 0, 4096);
        t.storage(2, data, 0, 16);
        t.assert_pass_unbroken();

        // A shader that writes needs the buffer itself, and later draws its result.
        t.storage_write(3, data, 0);
        assert_eq!(ended_passes(), 1);
        t.pipeline.barrier();
        t.storage(4, data, 0, 16);
        t.start_counting();
        t.buffers.set_data(data, 1024, &vec4(RED));
        t.storage(5, data, 0, 16);
        let yellow = [255, 255, 0, 255];
        let black = [0, 0, 0, 255];
        let magenta = [255, 0, 255, 255];
        let cyan = [0, 255, 255, 255];
        assert_eq!(t.columns(6), [RED, yellow, yellow, black, cyan, magenta]);
        t.buffers.clear(&t.device);
    }

    #[test]
    fn uploads_between_passes_share_two_barriers_ahead_of_the_command_buffer() {
        use ryujinx_graphics_gal::Pipeline;

        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        let second = VulkanTexture::new(Arc::clone(&t.device), 8, 8).expect("second target");
        let other = t.buffer(4096);
        t.buffers.set_data(other, 0, &vec4(BLUE));
        let buffers: Vec<_> = (0..8).map(|_| t.buffer(4096)).collect();
        for &buffer in &buffers {
            t.buffers.set_data(buffer, 0, &vec4(RED));
        }
        t.device.flush_and_wait().expect("drain setup");
        let Some(gate) = GpuGate::submit(&t.device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        // One pass per draw, with or without an upload ahead of it.
        let passes = |upload: Option<[u8; 4]>| {
            let _ = super::take_recorded_barrier_count();
            for (&buffer, column) in buffers.iter().zip(0..) {
                t.pipeline.set_render_targets(&[Some(&second)], None);
                t.uniform(column, other, 0);
                t.pipeline.set_render_targets(&[Some(&t.rt)], None);
                if let Some(color) = upload {
                    t.buffers.set_data(buffer, 0, &vec4(color));
                    assert!(!t.device.has_deferred_mirrors_fast());
                }
                t.uniform(column, buffer, 0);
            }
            t.device.flush().expect("submit");
            super::take_recorded_barrier_count()
        };
        // The first round also has to initialize the targets.
        let _ = passes(None);
        let without = passes(None);
        assert_eq!(passes(Some(GREEN)), without + 2);
        drop(gate);
        assert_eq!(t.columns(8), [GREEN; 8]);
        t.buffers.clear(&t.device);
    }

    #[test]
    fn gpu_copy_into_idle_dst_hoists_to_prologue_without_ending_render_pass() {
        use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        for size in [4096, 256 * 1024] {
            let (src, dst, other) = (t.buffer(size), t.buffer(size), t.buffer(4096));
            t.buffers.set_data(src, 0, &vec![0; size]);
            t.buffers.set_data(dst, 0, &vec4(RED).repeat(size / 16));
            t.buffers.set_data(other, 0, &vec4(RED));
            t.device.flush_and_wait().expect("drain setup");
            let Some(gate) = GpuGate::submit(&t.device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            // An earlier submission makes the source blue, and still needs the red.
            t.storage_write(0, src, 0);
            t.uniform(1, dst, 0);
            t.device.flush().expect("submit");
            // Every draw uses all bindings of the shared layout, so `src` and `dst` have to go.
            t.pipeline
                .set_storage_buffers(&[BufferAssignment::new(0, BufferRange::new(other, 0, 16))]);
            t.uniform(2, other, 0);
            t.start_counting();

            // Goes ahead of the pass, and so does what the copies need.
            t.buffers.set_data(src, 512, &vec4(GREEN));
            t.buffers.set_data(dst, 1024, &vec4(WHITE));
            let sub_id = t.device.current_submission_id_fast();
            t.buffers.copy(src, dst, 0, 0, 16);
            t.buffers.copy(src, dst, 512, 1024, 16);
            {
                let rec = t.device.recorder();
                let copies: Vec<_> = rec
                    .prologue_copies
                    .iter()
                    .map(|c| (c.src_offset, c.dst_offset, c.size))
                    .collect();
                drop(rec);
                assert!(copies.contains(&(0, 0, 16)), "{copies:?}");
            }
            assert_eq!(t.device.current_submission_id_fast(), sub_id);
            t.uniform(3, dst, 0);
            t.uniform(4, dst, 1024);
            // The copies already need the old bytes, so these come after them.
            t.buffers.set_data(src, 0, &vec4(RED));
            t.buffers.set_data(dst, 1024, &vec4(BLUE));
            t.uniform(5, dst, 0);
            t.uniform(6, dst, 1024);
            t.assert_pass_unbroken();

            drop(gate);
            let expected = [[0, 0, 0, 255], RED, RED, BLUE, GREEN, BLUE, BLUE];
            assert_eq!(t.columns(7), expected, "{size} bytes");
            assert_eq!(t.buffers.get_data(src, 0, 16), vec4(RED));
            assert_eq!(t.buffers.get_data(dst, 0, 16), vec4(BLUE));
            assert_eq!(t.buffers.get_data(dst, 16, 16), vec4(RED));
            assert_eq!(t.buffers.get_data(dst, 1024, 16), vec4(BLUE));
            t.device.flush_and_wait().expect("drain");
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn gpu_copy_from_in_pass_written_src_does_not_hoist() {
        let Some(t) = ColumnDraws::new(8) else {
            return;
        };
        let new = |color| {
            let buffer = t.buffer(4096);
            t.buffers.set_data(buffer, 0, &vec4(color).repeat(256));
            buffer
        };
        let (stored, mirrored, clean) = (new(RED), new(RED), new(GREEN));
        let (dst, other) = (new(RED), new(RED));
        t.device.flush_and_wait().expect("drain setup");
        let Some(gate) = GpuGate::submit(&t.device) else {
            eprintln!("skipping: no timeline semaphores");
            return;
        };
        // Keeps the CPU from writing to `dst` itself.
        t.uniform(0, dst, 0);
        t.uniform(0, dst, 1024);
        t.uniform(0, dst, 2048);
        t.device.flush().expect("submit");

        let copy_passes_ended = |src, dst_offset| {
            t.start_counting();
            t.buffers.copy(src, dst, 0, dst_offset, 16);
            assert!(t.device.recorder().prologue_copies.is_empty());
            ended_passes()
        };
        // Written by a shader in the open pass: neither hoistable nor CPU-readable,
        // so the copy must end the pass.
        t.storage_write(1, stored, 0);
        assert_eq!(copy_passes_ended(stored, 0), 1);
        t.uniform(2, dst, 0);

        // The newest bytes are only in a mirror, for a draw in the open pass still needs
        // the old ones. On host-cached buffers `shadow_pages` serves the copy through an
        // in-pass staging mirror without hoisting or breaking the pass; otherwise it
        // ends the pass for a GPU copy.
        t.uniform(3, mirrored, 0);
        t.buffers.set_data(mirrored, 0, &vec4(WHITE));
        assert!(t.device.has_deferred_mirrors_fast());
        let expected_cpu_copy_ends = u64::from(!t.device.host_buffers_are_cached());
        assert_eq!(copy_passes_ended(mirrored, 1024), expected_cpu_copy_ends);
        t.uniform(4, dst, 1024);

        // Nor can anything go ahead of a draw that reads the old bytes of `dst`:
        // host-cached `clean` mirrors in-pass (never hoisting) so draw 5 still reads
        // `RED` and draw 6 reads `GREEN`.
        t.uniform(5, dst, 2048);
        if t.device.host_buffers_are_cached() {
            assert_eq!(copy_passes_ended(clean, 2048), 0);
        } else {
            t.buffers.copy(clean, dst, 0, 2048, 16);
            assert!(t.device.recorder().prologue_copies.is_empty());
        }
        t.uniform(6, dst, 2048);
        t.uniform(7, other, 0);

        drop(gate);
        assert_eq!(
            t.columns(8),
            [RED, [0, 0, 0, 255], BLUE, RED, WHITE, RED, GREEN, RED]
        );
        assert_eq!(t.buffers.get_data(dst, 1024, 16), vec4(WHITE));
        assert_eq!(t.buffers.get_data(dst, 2048, 16), vec4(GREEN));
        t.buffers.clear(&t.device);
    }

    /// Issue random buffer writes, fills, copies, shader stores and draws, and check what
    /// every draw reads against executing everything strictly in order.
    fn check_random_buffer_traffic(size: usize, seed: u64, force_vram: bool) {
        use ryujinx_graphics_gal::{BufferAssignment, BufferRange, Pipeline};

        const WINDOW: usize = 4096;
        const COLUMNS: u32 = 512;

        let Ok(mut device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if force_vram {
            device.force_vram_buffers();
        }
        let t = ColumnDraws::with_device(device, COLUMNS);
        let (data, pointers) = (t.buffer(size), t.buffer(4096));
        // Exchanges bytes with `data`, and is used less often.
        let both = [data, t.buffer(size)];
        let spare = t.buffer(4096);
        // Everything happens at the end of the buffer, within reach of composites.
        let base = size - WINDOW;
        if t.raw.is_some() {
            let address = t.buffers.get_device_address(data) + base as u64;
            for slot in 0..16 {
                let pointer = (address + slot * 256).to_le_bytes();
                let offset = usize::try_from(slot * 256).expect("offset");
                t.buffers.set_data(pointers, offset, &pointer);
            }
        }
        // The same few byte patterns everywhere, so that sums stay exact colors.
        let word = |v: u64| if v & 1 == 0 { 0.0f32 } else { 1.0f32 }.to_le_bytes();
        let mut models = [vec![0u8; WINDOW], vec![0u8; WINDOW]];
        for buffer in both {
            t.buffers.set_data(buffer, 0, &vec![0; size]);
        }
        t.device.flush_and_wait().expect("drain setup");
        let mut gate = GpuGate::submit(&t.device);

        let mut state = seed;
        let mut random = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % bound
        };
        let index = |v: u64| usize::try_from(v).expect("index");
        let read = |model: &[u8], offset: usize| -> [f32; 4] {
            std::array::from_fn(|i| {
                let at = offset + i * 4;
                f32::from_le_bytes(model[at..at + 4].try_into().expect("4 bytes"))
            })
        };
        let to_color = |v: [f32; 4]| v.map(|c| if c > 0.0 { 255u8 } else { 0 });
        let mut expected: Vec<[u8; 4]> = Vec::new();
        let mut log = Vec::new();
        let mut submissions = 0;
        while expected.len() < COLUMNS as usize {
            let column = i32::try_from(expected.len()).expect("column");
            let slot = index(random(12)) * 256;
            let at = base + slot;
            let bound = i32::try_from(at).expect("offset");
            let which = usize::from(random(4) == 0);
            let (buffer, model) = (both[which], &mut models[which]);
            match random(32) {
                0..=8 => {
                    // Mostly parts of what draws read, sometimes whole pages.
                    let (start, words) = match random(8) {
                        0 => (0, WINDOW / 4),
                        1 => (slot, 64),
                        2 => (index(random(1000)) * 4, 1 + index(random(20))),
                        _ => (slot + index(random(4)) * 4, 1 + index(random(2))),
                    };
                    let bytes: Vec<u8> = (0..words).flat_map(|_| word(random(2))).collect();
                    t.buffers.set_data(buffer, base + start, &bytes);
                    model[start..start + bytes.len()].copy_from_slice(&bytes);
                    log.push(format!("set {which} {start}+{}", bytes.len()));
                }
                9..=10 => {
                    let to = index(random(12)) * 256;
                    let len = [16, 256, 1024][index(random(3))];
                    t.buffers.copy(buffer, both[1 - which], at, base + to, len);
                    let bytes = model[slot..slot + len].to_vec();
                    models[1 - which][to..to + len].copy_from_slice(&bytes);
                    log.push(format!("copy {which} {slot}+{len} to other {to}"));
                }
                11 => {
                    let value = word(random(2));
                    t.buffers.fill(buffer, at, 256, u32::from_le_bytes(value));
                    for dst in model[slot..slot + 256].chunks_exact_mut(4) {
                        dst.copy_from_slice(&value);
                    }
                    log.push(format!("fill {which} {slot}"));
                }
                12 => {
                    let to = (slot + 1024) % (12 * 256);
                    t.buffers.copy(buffer, buffer, at, base + to, 256);
                    model.copy_within(slot..slot + 256, to);
                    log.push(format!("copy {which} {slot} to {to}"));
                }
                13 => {
                    // Nothing orders shader stores after reads of earlier draws in a pass.
                    t.device
                        .recorder()
                        .end_render_pass_keep_mirrors(&t.device, 10);
                    t.storage_write(column, buffer, bound);
                    t.pipeline.barrier();
                    model[slot..slot + 16].copy_from_slice(&vec4(BLUE));
                    expected.push([0, 0, 0, 255]);
                    log.push(format!("store {which} {slot}"));
                }
                14..=15 if submissions < 9 => {
                    t.device.flush().expect("submit");
                    submissions += 1;
                    log.push("submit".into());
                }
                14..=15 => {
                    drop(gate.take());
                    t.device.flush_and_wait().expect("drain");
                    gate = GpuGate::submit(&t.device);
                    submissions = 0;
                    log.push("wait".into());
                }
                16..=17 if t.raw.is_some() => {
                    t.raw(column, pointers, i32::try_from(slot).expect("offset"));
                    expected.push(to_color(read(&models[0], slot)));
                    log.push(format!("raw {slot}"));
                }
                16..=23 => {
                    let declared = if random(2) == 0 { 16 } else { 2048 };
                    let slot = slot % 2048;
                    let bound = i32::try_from(base + slot).expect("offset");
                    // Direct writes only respect bytes that were declared.
                    let declared = declared.max(1040);
                    t.storage(column, buffer, bound, declared);
                    let (a, b) = (read(model, slot), read(model, slot + 1024));
                    expected.push(to_color(std::array::from_fn(|i| a[i] + b[i])));
                    log.push(format!("storage {which} {slot}"));
                }
                _ => {
                    t.uniform(column, buffer, bound);
                    expected.push(to_color(read(model, slot)));
                    log.push(format!("uniform {which} {slot}"));
                }
            }
            if random(4) != 0 {
                // Otherwise, later draws count as users of what this one had bound.
                let unused = [BufferAssignment::new(0, BufferRange::new(spare, 0, 16))];
                t.pipeline.set_storage_buffers(&unused);
                t.pipeline.set_uniform_buffers(&unused);
            }
        }
        drop(gate);
        let columns = t.columns(expected.len());
        if let Some(bad) = (0..expected.len()).find(|&i| columns[i] != expected[i]) {
            let tail = log.len().saturating_sub(4000);
            panic!(
                "size {size}, seed {seed}, {force_vram}: draw {bad} got {:?} instead of {:?}\n{}",
                columns[bad],
                expected[bad],
                log[tail..].join("\n")
            );
        }
        for (buffer, model) in both.into_iter().zip(models) {
            assert_eq!(t.buffers.get_data(buffer, base, WINDOW), model);
        }
        t.buffers.clear(&t.device);
    }

    #[test]
    fn random_buffer_traffic_matches_strict_execution_order() {
        for (size, force_vram) in [
            (4096, false),
            (8192, false),
            (256 * 1024, false),
            (256 * 1024, true),
        ] {
            for seed in 1..=4 {
                check_random_buffer_traffic(size, seed * 0x9e37_79b9, force_vram);
            }
        }
    }

    #[test]
    fn generational_persistent_set_retirement_preserves_warm_recent_sets() {
        use super::PersistentSetKind::{Images, Ssbos};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        for kind in [Ssbos, Images] {
            let counts = match kind {
                Ssbos => [(vk::DescriptorType::STORAGE_BUFFER, 2)],
                Images => [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 2)],
            };
            let layout = set_layout(
                &device,
                &counts,
                vk::DescriptorSetLayoutCreateFlags::empty(),
            );
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("command buffer");
            rec.retire_persistent_pools(kind);
            let orig_max = rec.persistent_sets(kind).max_sets;

            // Allocate sets across two distinct pools by advancing `active_pool`
            // after the first pool receives sets, then trigger chunk retirement.
            let (s_old_0, g_old_0) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout, 2, &counts)
                .expect("old 0");
            rec.insert_persistent_set(kind, (layout, 10, 0), s_old_0, g_old_0);
            let (s_old_1, g_old_1) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout, 2, &counts)
                .expect("old 1");
            rec.insert_persistent_set(kind, (layout, 11, 0), s_old_1, g_old_1);
            assert_eq!(rec.persistent_sets(kind).pools.len(), 1);

            // Force creation of a second (newer) pool.
            rec.persistent_sets_mut(kind).active_pool = 1;
            let (s_new_0, g_new_0) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout, 2, &counts)
                .expect("new 0");
            rec.insert_persistent_set(kind, (layout, 20, 0), s_new_0, g_new_0);
            let (s_new_1, g_new_1) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout, 2, &counts)
                .expect("new 1");
            rec.insert_persistent_set(kind, (layout, 21, 0), s_new_1, g_new_1);
            assert_eq!(rec.persistent_sets(kind).pools.len(), 2);
            assert_eq!(rec.persistent_sets(kind).allocated_count, 4);

            // Set cap to 4 so the next allocation retires ONLY the oldest quarter (pool 0),
            // evicting keys 10 & 11 while preserving warm recent keys 20 & 21!
            rec.persistent_sets_mut(kind).max_sets = 4;
            let (s_new_2, g_new_2) = rec
                .allocate_persistent_descriptor_set(&device, kind, layout, 2, &counts)
                .expect("new 2");
            rec.insert_persistent_set(kind, (layout, 22, 0), s_new_2, g_new_2);

            assert_eq!(rec.get_persistent_set(kind, (layout, 10, 0)), None);
            assert_eq!(rec.get_persistent_set(kind, (layout, 11, 0)), None);
            assert_eq!(rec.get_persistent_set(kind, (layout, 20, 0)), Some(s_new_0));
            assert_eq!(rec.get_persistent_set(kind, (layout, 21, 0)), Some(s_new_1));
            assert_eq!(rec.get_persistent_set(kind, (layout, 22, 0)), Some(s_new_2));
            assert_eq!(rec.persistent_sets(kind).pools.len(), 1);
            assert_eq!(rec.persistent_sets(kind).allocated_count, 3);

            rec.persistent_sets_mut(kind).max_sets = orig_max;
            rec.retire_persistent_pools(kind);
            rec.flush_and_wait(&device).expect("drain");
            drop(rec);
            destroy_set_layouts(&device, &[layout]);
        }
    }

    #[test]
    fn sequential_prologue_uploads_coalesce_via_tail_cursor() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let (buf, alloc) = device
            .create_host_buffer(
                4096,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                device.host_buffer_location(),
            )
            .expect("dst buffer");

        let a = [0x11u8; 64];
        let b = [0x22u8; 64];
        let c = [0x33u8; 64];
        let d = [0x44u8; 64];
        let patch = [0x99u8; 32];

        {
            let mut rec = device.recorder();
            // Adjacent sequential uploads [0..64), [64..128), [128..192) coalesce into 1 copy!
            rec.queue_prologue_upload(&device, buf, 0, &a).expect("a");
            rec.queue_prologue_upload(&device, buf, 64, &b).expect("b");
            rec.queue_prologue_upload(&device, buf, 128, &c).expect("c");
            let first_len = rec.prologue_uploads.len();
            let first_off = rec.prologue_uploads[0].dst_offset;
            let first_sz = rec.prologue_uploads[0].size;
            let first_tail = rec.prologue_tail;
            // Non-adjacent ascending upload [256..320) appends without overlap check.
            rec.queue_prologue_upload(&device, buf, 256, &d).expect("d");
            let second_len = rec.prologue_uploads.len();
            let second_tail = rec.prologue_tail;

            // In-place overwrite inside the coalesced [0..192) range patches staging directly.
            rec.queue_prologue_upload(&device, buf, 80, &patch)
                .expect("patch");
            let patched_len = rec.prologue_uploads.len();

            rec.flush_and_wait(&device).expect("submit prologue");
            let tail_after = rec.prologue_tail;
            drop(rec);

            assert_eq!(
                first_len, 1,
                "3 adjacent sequential uploads must coalesce into a single PrologueCopy"
            );
            assert_eq!(first_off, 0);
            assert_eq!(first_sz, 192);
            assert_eq!(first_tail, Some((buf, 192, 0)));
            assert_eq!(second_len, 2);
            assert_eq!(second_tail, Some((buf, 320, 1)));
            assert_eq!(patched_len, 2);
            assert!(tail_after.is_none());
        }

        device.invalidate_allocation(&alloc, 0, 512);
        let mapped = alloc.mapped_ptr().expect("mapped").as_ptr().cast::<u8>();
        // SAFETY: GPU idle after `flush_and_wait` and range is inside 4096-byte allocation.
        let got = unsafe { std::slice::from_raw_parts(mapped, 320) };
        assert_eq!(&got[0..64], &a);
        assert_eq!(&got[64..80], &b[..16]);
        assert_eq!(&got[80..112], &patch);
        assert_eq!(&got[112..128], &b[48..]);
        assert_eq!(&got[128..192], &c);
        assert_eq!(&got[256..320], &d);

        device.destroy_buffer_alloc(buf, alloc);
    }

    #[test]
    fn non_strict_readback_sync_arms_trailing_deferral_and_flushes_outside_pass() {
        use super::READBACK_TRAILING_FLUSH_CMDS;
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");

        assert!(renderer.snapshot_buffer_for_readback(buf, 0, 64, 500, Box::new(|_| {})));
        {
            let mut rec = device.recorder();
            let sub_before = rec.current_submission_id();
            rec.create_sync(&device, 500, false);
            assert!(device.strict_flush_pending_fast());
            let sync = rec.strict_flush_pending.expect("readback trailing armed");
            assert!(!sync.allow_mid_pass_split);
            assert!(sync.is_readback_trailing);

            // Simulate trailing commands accumulating outside a render pass.
            let idx = rec.active_slot.expect("active");
            rec.slots[idx].cmd_count += READBACK_TRAILING_FLUSH_CMDS;
            rec.flush_strict_sync_before_compute(&device);
            assert_eq!(
                rec.current_submission_id(),
                sub_before + 1,
                "trailing compute after readback must flush readback CB even with 0 sync waiters"
            );
            rec.flush_and_wait(&device).expect("drain");
        }
        renderer.delete_buffer(buf);
    }

    #[test]
    fn staging_mirror_views_live_on_chunk_and_never_bump_live_handles_gen() {
        assert_eq!(super::MAX_STAGING_MIRROR_VIEWS_PER_CHUNK, 2_048);
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.flush_and_wait().expect("drain setup");
        let live_gen_before = device.live_handles_gen();
        let cached_before = device.cached_buffer_view_count();
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("record");
            let (stg_buf, stg_off, _) = rec
                .alloc_staging(&device, 1024, 256)
                .expect("alloc staging")
                .expect("staging slice");
            let view1 = rec
                .get_or_create_staging_mirror_view(
                    &device,
                    stg_buf,
                    stg_off,
                    256,
                    vk::Format::R32G32B32A32_SFLOAT,
                )
                .expect("staging mirror view");
            let view2 = rec
                .get_or_create_staging_mirror_view(
                    &device,
                    stg_buf,
                    stg_off,
                    256,
                    vk::Format::R32G32B32A32_SFLOAT,
                )
                .expect("cached hit");
            assert_eq!(view1, view2);
            assert_ne!(view1, vk::BufferView::null());
            assert_eq!(device.live_handles_gen(), live_gen_before);
            assert_eq!(device.cached_buffer_view_count(), cached_before);
            assert!(
                !device.is_buffer_view_live(view1),
                "staging mirror views must live on StagingChunk, not live_handles"
            );

            // Move chunk into `in_flight_staging`, retire the submission, and reclaim.
            let old = rec.active_staging.take().expect("active chunk");
            rec.in_flight_staging.push_back(old);
            rec.flush_and_wait(&device).expect("retire submission");
            rec.reclaim_staging_chunks(&device);
            let free_non_empty = !rec.free_staging.is_empty();
            let all_views_empty = rec
                .free_staging
                .iter()
                .all(|chunk| chunk.mirror_views.is_empty());
            drop(rec);
            assert_eq!(device.live_handles_gen(), live_gen_before);
            assert_eq!(device.cached_buffer_view_count(), cached_before);
            assert!(free_non_empty);
            assert!(
                all_views_empty,
                "reclaimed staging chunks must destroy all mirror views"
            );
        }
    }

    #[test]
    fn staging_retention_follows_bursts_only_with_enough_memory() {
        use super::{STAGING_RETENTION_DECAY_FRAMES as DECAY, StagingRetention};
        const GIB: u64 = 1024 * 1024 * 1024;

        for (vram_bytes, is_large_uma, min, max) in [
            (0, false, 4, 4),
            (4 * GIB, false, 4, 4),
            (6 * GIB, false, 4, 4),
            // Reported by 8 GiB cards.
            (8 * GIB - 200 * 1024 * 1024, false, 4, 8),
            (11 * GIB, false, 4, 8),
            (16 * GIB, true, 6, 6),
        ] {
            let case = format!("{vram_bytes} bytes, UMA {is_large_uma}");
            let mut retention = StagingRetention::new(vram_bytes, is_large_uma);
            assert_eq!(retention.limit(0), min, "{case}");
            retention.note_demand(3, 10);
            assert_eq!(retention.limit(10), min, "{case}: little demand");
            retention.note_demand(20, 10);
            assert_eq!(retention.limit(10), max, "{case}: burst");
            retention.reset();
            assert_eq!(retention.limit(10), min, "{case}: reset");
        }

        let mut retention = StagingRetention::new(11 * GIB, false);
        retention.note_demand(7, 1000);
        assert_eq!(retention.limit(1000), 7);
        // Less demand neither lowers it at once nor holds it up.
        retention.note_demand(5, 1001);
        assert_eq!(retention.limit(1000 + DECAY - 1), 7);
        assert_eq!(retention.limit(1000 + DECAY), 6);
        // The same demand as is retained does.
        retention.note_demand(6, 1000 + DECAY);
        assert_eq!(retention.limit(1000 + 2 * DECAY - 1), 6);
        assert_eq!(retention.limit(1000 + 2 * DECAY), 5);
        assert_eq!(retention.limit(1000 + 3 * DECAY), 4);
        assert_eq!(retention.limit(1000 + 100 * DECAY), 4);
        assert_eq!(retention.limit(999), 6, "frames noted out of order");
    }

    #[test]
    fn staging_chunks_of_a_burst_are_released_step_by_step() {
        use super::{STAGING_MAX_SUBALLOC, STAGING_RETENTION_DECAY_FRAMES, StagingRetention};
        const GIB: u64 = 1024 * 1024 * 1024;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        for (vram_bytes, expected) in [(11 * GIB, [8, 8, 7, 6, 5, 4, 4]), (4 * GIB, [4; 7])] {
            let mut rec = device.recorder();
            rec.release_free_staging(&device);
            rec.staging_retention = Some(StagingRetention::new(vram_bytes, false));
            rec.ensure_recording(&device).expect("record");
            // Two of them fill a chunk.
            for _ in 0..2 * 10 {
                let slice = rec.alloc_staging(&device, STAGING_MAX_SUBALLOC, 256);
                assert!(slice.expect("staging chunk").is_some());
            }
            assert!(rec.in_flight_staging.len() >= 9);
            rec.flush_and_wait(&device).expect("drain");

            let burst_frame = rec.current_frame;
            let mut retained = Vec::new();
            for step in 0..7 {
                // Nothing is recorded anymore.
                rec.set_frame_number(burst_frame + step * (STAGING_RETENTION_DECAY_FRAMES - 1));
                rec.flush(&device).expect("flush");
                assert!(rec.in_flight_staging.is_empty());
                retained.push(rec.free_staging.len());
            }
            assert_eq!(retained, expected, "{vram_bytes} bytes");

            // Running out of memory releases all of them.
            rec.release_free_staging(&device);
            assert!(rec.free_staging.is_empty());
            drop(rec);
        }
    }

    #[test]
    fn outside_pass_readback_flushes_before_draw_only_when_waiting_or_overdue() {
        use super::READBACK_TRAILING_FLUSH_CMDS;
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");

        // Fresh outside-pass readback with no waiting sync threads and fewer
        // than `READBACK_TRAILING_FLUSH_CMDS` trailing commands stays coalesced
        // into the upcoming draw instead of forcing a micro-submit.
        let sub_before_coalesced = device.current_submission_id_fast();
        assert!(renderer.snapshot_buffer_for_readback(buf, 0, 64, 600, Box::new(|_| {})));
        assert_eq!(device.current_submission_id_fast(), sub_before_coalesced);
        {
            let mut rec = device.recorder();
            if let Some((_, since)) = rec.readback_recorded_at.as_mut() {
                *since = Instant::now() + Duration::from_secs(60);
            }
        }
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(
            device.current_submission_id_fast(),
            sub_before_coalesced,
            "fresh outside-pass readback without waiting syncs must not force a micro-submit"
        );
        device.flush_and_wait().expect("drain case 1");

        // Once trailing commands reach `READBACK_TRAILING_FLUSH_CMDS`, starting
        // a draw outside a render pass flushes the readback CB first.
        let sub_before_overdue = device.current_submission_id_fast();
        assert!(renderer.snapshot_buffer_for_readback(buf, 0, 64, 601, Box::new(|_| {})));
        assert_eq!(device.current_submission_id_fast(), sub_before_overdue);
        {
            let mut rec = device.recorder();
            let idx = rec.active_slot.expect("active");
            rec.slots[idx].cmd_count += READBACK_TRAILING_FLUSH_CMDS;
        }
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(
            device.current_submission_id_fast(),
            sub_before_overdue + 1,
            "overdue outside-pass readback must flush before starting a new render pass"
        );
        device.flush_and_wait().expect("drain case 2");

        // Case 3: Once a guest sync (`create_sync(..., false)`) has armed
        // `is_readback_trailing` on an outside-pass readback, starting a new
        // render pass submits the readback CB immediately even when the GPU is
        // busy and trailing commands are below `READBACK_TRAILING_FLUSH_CMDS`,
        // so the synced readback is never buried behind a new graphics pass.
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                renderer.delete_buffer(buf);
                return;
            };
            let sub_before_synced = device.current_submission_id_fast();
            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 64, 602, Box::new(|_| {})));
            {
                let mut rec = device.recorder();
                rec.create_sync(&device, 602, false);
                if let Some((_, since)) = rec.readback_recorded_at.as_mut() {
                    *since = Instant::now() + Duration::from_secs(60);
                }
                if let Some(sync) = rec.strict_flush_pending.as_mut() {
                    sync.since = Instant::now() + Duration::from_secs(60);
                }
            }
            assert_eq!(device.current_submission_id_fast(), sub_before_synced);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(
                device.current_submission_id_fast(),
                sub_before_synced + 1,
                "synced outside-pass readback must flush before starting a new render pass"
            );
        }
        device.flush_and_wait().expect("drain case 3");
        renderer.delete_buffer(buf);
    }

    #[test]
    fn persistent_retired_pool_reset_reuses_pool_without_recreate() {
        use super::PersistentSetKind::Images;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counts = [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 2)];
        let layout = set_layout(
            &device,
            &counts,
            vk::DescriptorSetLayoutCreateFlags::empty(),
        );
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");

        // Allocate one set to create a persistent pool, then retire and drain it.
        let (set0, gen0) = rec
            .allocate_persistent_descriptor_set(&device, Images, layout, 2, &counts)
            .expect("initial set");
        rec.insert_persistent_set(Images, (layout, 1, 0), set0, gen0);
        assert_eq!(rec.persistent_sets(Images).pools.len(), 1);
        let first_pool = rec.persistent_sets(Images).pools[0].pool;

        rec.retire_persistent_pools(Images);
        assert!(rec.persistent_sets(Images).pools.is_empty());
        rec.flush_and_wait(&device).expect("retire and reset pool");

        // The retired pool must be reset and stashed in `recycled_pools`.
        assert_eq!(
            rec.persistent_sets(Images).recycled_pools,
            vec![(first_pool, super::DESC_BIT_COMBINED_IMAGE_SAMPLER)]
        );
        assert!(
            rec.persistent_sets(Images)
                .can_stash_recycled_pool(true, true)
        );
        assert!(
            rec.persistent_sets(Images)
                .can_stash_recycled_pool(false, true)
        );
        assert!(
            rec.persistent_sets(Images)
                .can_stash_recycled_pool(false, false)
        );

        // Re-allocating must pop and reuse `first_pool` without creating a new pool.
        rec.ensure_recording(&device).expect("active cb");
        let (set1, gen1) = rec
            .allocate_persistent_descriptor_set(&device, Images, layout, 2, &counts)
            .expect("reused pool set");
        rec.insert_persistent_set(Images, (layout, 2, 0), set1, gen1);
        assert_eq!(rec.persistent_sets(Images).pools.len(), 1);
        assert_eq!(rec.persistent_sets(Images).pools[0].pool, first_pool);
        assert_eq!(rec.persistent_sets(Images).recycled_pools.len(), 0);
        assert_eq!(rec.get_persistent_set(Images, (layout, 2, 0)), Some(set1));

        rec.retire_persistent_pools(Images);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
        destroy_set_layouts(&device, &[layout]);
    }

    #[test]
    fn persistent_set_cold_recycling_reuses_retired_sets_without_pool_retire() {
        use super::PersistentSetKind::Images;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counts = [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 2)];
        let layout = set_layout(
            &device,
            &counts,
            vk::DescriptorSetLayoutCreateFlags::empty(),
        );
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        rec.retire_persistent_pools(Images);
        let orig_max = rec.persistent_sets(Images).max_sets;
        rec.persistent_sets_mut(Images).max_sets = 8;

        // Allocate 8 sets (100% of `max_sets`) in submission `sub0`, then retire
        // `sub0` plus two more empty submissions so `sub0 <= retired - 2`.
        let mut cold_sets = Vec::new();
        for hash in 0..8u64 {
            let (set, pool_gen) = rec
                .allocate_persistent_descriptor_set(&device, Images, layout, 2, &counts)
                .expect("cold set");
            rec.insert_persistent_set(Images, (layout, hash, 0), set, pool_gen);
            cold_sets.push(set);
        }
        for _ in 0..3 {
            rec.ensure_recording(&device).expect("cb");
            rec.flush_and_wait(&device).expect("retire");
        }
        for _ in 0..4 {
            device.advance_frame_number();
        }
        rec.set_frame_number(device.frame_number());
        rec.ensure_recording(&device).expect("active cb");

        // Touch hash 7 in the current submission so it stays hot while 0..7 are cold.
        // Per-entry L1 submission stamping refreshes `last_used_sub` on the first
        // hit of this submission at any fill level.
        assert_eq!(
            rec.get_persistent_set(Images, (layout, 7, 0)),
            Some(cold_sets[7])
        );
        let retired_before = rec.persistent_retired_pools.len();
        let alloc_before = rec.persistent_sets(Images).allocated_count;

        // Allocating a new key at capacity must recycle one of the cold sets in
        // place without growing `allocated_count` or retiring the pool.
        let (reused, reused_gen) = rec
            .allocate_persistent_descriptor_set(&device, Images, layout, 2, &counts)
            .expect("recycled set");
        rec.insert_persistent_set(Images, (layout, 99, 0), reused, reused_gen);

        assert!(
            cold_sets[..7].contains(&reused),
            "expected a cold set from 0..7 to be recycled"
        );
        assert_eq!(
            rec.get_persistent_set(Images, (layout, 7, 0)),
            Some(cold_sets[7]),
            "hot set touched in current submission must be preserved"
        );
        assert_eq!(
            rec.persistent_sets(Images).allocated_count,
            alloc_before,
            "cold recycling must not grow pool allocations"
        );
        assert_eq!(
            rec.persistent_retired_pools.len(),
            retired_before,
            "cold recycling must avoid retiring pools"
        );

        rec.persistent_sets_mut(Images).max_sets = orig_max;
        rec.retire_persistent_pools(Images);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
        destroy_set_layouts(&device, &[layout]);
    }

    #[test]
    fn persistent_l1_hit_below_75_percent_stamps_last_used_sub_against_sweep() {
        use super::{PersistentPool, PersistentSetCache, PersistentSetKind, persistent_l1_slot};
        use ash::vk::Handle as _;

        let mut cache = PersistentSetCache::new(PersistentSetKind::Images);
        cache.max_sets = 100;
        let layout = vk::DescriptorSetLayout::from_raw(0x1001);
        let hot_key = (layout, 1, 0);
        let cold_key = (layout, 2, 0);
        let evicted_hot_key = (layout, 3, 0);
        let hot_set = vk::DescriptorSet::from_raw(0xA001);
        let cold_set = vk::DescriptorSet::from_raw(0xA002);
        let evicted_hot_set = vk::DescriptorSet::from_raw(0xA003);

        // (a) Below both watermarks (3% fill, 1 of 16 pools): `get()` stays pure L1
        // without touching `l1_sub` or probing `sets`.
        cache.insert(hot_key, hot_set, 1, 1, 1);
        cache.insert(cold_key, cold_set, 1, 1, 1);
        cache.insert(evicted_hot_key, evicted_hot_set, 1, 1, 1);
        cache.allocated_count = 3;
        cache.pools.push(PersistentPool {
            pool: vk::DescriptorPool::from_raw(1),
            pool_gen: 1,
            allocated: 3,
            exhausted_type_mask: 0,
            weight_class: 0,
        });
        cache.maybe_activate_l1_stamping(100, 16, 1, 1);
        assert!(!cache.l1_stamp_active);
        let hot_slot = persistent_l1_slot(hot_key, cache.l1_mask);
        assert_eq!(cache.get(hot_key, 20, 10), Some(hot_set));
        assert_eq!(cache.sets[&hot_key].last_used_sub, 1);
        assert_eq!(cache.l1_sub[hot_slot], 0);

        // (b) Once `pools.len() + 2 >= max_pools` (6 + 2 >= 8 on low-VRAM, still
        // only 3% set fill!), deferred L1 stamping activates immediately.
        for g in 2..=6u64 {
            cache.pools.push(PersistentPool {
                pool: vk::DescriptorPool::from_raw(g),
                pool_gen: g,
                allocated: 0,
                exhausted_type_mask: 0,
                weight_class: 0,
            });
        }
        cache.maybe_activate_l1_stamping(100, 8, 1, 1);
        assert!(cache.l1_stamp_active);

        // L1 hits in submission 20 stamp ONLY `l1_sub[slot]` / `l1_frame[slot]` without probing `sets`.
        assert_eq!(cache.get(hot_key, 20, 10), Some(hot_set));
        assert_eq!(cache.sets[&hot_key].last_used_sub, 1);
        assert_eq!(cache.l1_sub[hot_slot], 20);
        assert_eq!(cache.l1_frame[hot_slot], 10);
        // Repeat hit in submission 20 stays pure L1.
        assert_eq!(cache.get(hot_key, 20, 10), Some(hot_set));

        // L1 collision eviction flushes `old_sub`/`old_frame` of the evicted key into `sets`!
        let evicted_slot = persistent_l1_slot(evicted_hot_key, cache.l1_mask);
        assert_eq!(cache.get(evicted_hot_key, 20, 10), Some(evicted_hot_set));
        assert_eq!(cache.sets[&evicted_hot_key].last_used_sub, 1);
        assert_eq!(cache.l1_sub[evicted_slot], 20);
        let colliding_hash = (100u64..100_000u64)
            .find(|&h| persistent_l1_slot((layout, h, 0), cache.l1_mask) == evicted_slot)
            .expect("colliding L1 hash");
        let colliding_key = (layout, colliding_hash, 0);
        let colliding_set = vk::DescriptorSet::from_raw(0xA004);
        cache.insert(colliding_key, colliding_set, 1, 20, 10);
        assert_eq!(cache.sets[&evicted_hot_key].last_used_sub, 20);
        assert_eq!(cache.sets[&evicted_hot_key].last_used_frame, 10);

        // Sweeping at `retired = 18`, `cur_frame = 10` (`cold_cutoff = 16`, age `10 - 1 = 9 >= 4`)
        // flushes `l1_sub` into `sets` first, recycling ONLY `cold_key` while protecting
        // `hot_key`, `evicted_hot_key`, and `colliding_key`.
        cache.sweep_cold_sets(layout, 18, 10);
        assert_eq!(cache.sets[&hot_key].last_used_sub, 20);
        assert_eq!(cache.sets[&hot_key].last_used_frame, 10);
        assert_eq!(cache.get(hot_key, 20, 10), Some(hot_set));
        assert_eq!(cache.get(evicted_hot_key, 20, 10), Some(evicted_hot_set));
        assert_eq!(cache.get(colliding_key, 20, 10), Some(colliding_set));
        assert_eq!(cache.get(cold_key, 20, 10), None);
        assert_eq!(cache.take_free_set(layout, 18), Some((cold_set, 1)));
        assert_eq!(cache.take_free_set(layout, 18), None);

        // Alternating 2 empty layouts at the same `(retired, cur_frame)` stay cached in the
        // 4-entry missed-layout ring, and `clear()` resets `l1_stamp_active`.
        let empty_a = vk::DescriptorSetLayout::from_raw(0x2001);
        let empty_b = vk::DescriptorSetLayout::from_raw(0x2002);
        cache.sweep_cold_sets(empty_a, 18, 10);
        cache.sweep_cold_sets(empty_b, 18, 10);
        assert!(cache.cold_sweep_missed_layouts.contains(&(empty_a, 18, 10)));
        assert!(cache.cold_sweep_missed_layouts.contains(&(empty_b, 18, 10)));

        let _ = cache.clear();
        assert!(!cache.l1_stamp_active);

        // Activating via the 75% set watermark (`allocated >= 75% * cap`) also
        // flips `l1_stamp_active` and stamps existing entries with `(cur_sub_id, cur_frame)`.
        cache.insert(hot_key, hot_set, 1, 5, 2);
        cache.allocated_count = 75;
        cache.maybe_activate_l1_stamping(100, 16, 12, 8);
        assert!(cache.l1_stamp_active);
        assert_eq!(cache.sets[&hot_key].last_used_sub, 12);
        assert_eq!(cache.sets[&hot_key].last_used_frame, 8);
    }

    #[test]
    fn sweep_cold_sets_preserves_other_layouts_and_prefers_oldest_entries() {
        use super::{PERSISTENT_COLD_SWEEP_LIMIT, PersistentSetCache, PersistentSetKind};
        use ash::vk::Handle as _;

        let mut cache = PersistentSetCache::new(PersistentSetKind::Ssbos);
        let layout_a = vk::DescriptorSetLayout::from_raw(0x2001);
        let layout_b = vk::DescriptorSetLayout::from_raw(0x2002);

        // 10 very-cold entries on unrelated `layout_b` must NEVER be evicted.
        for i in 0..10u64 {
            cache.insert(
                (layout_b, i, 0),
                vk::DescriptorSet::from_raw(0xB000 + i),
                1,
                1,
                1,
            );
        }
        // `layout_a`: `half` very-cold (`sub = 5 <= 30 - 16`, `frame = 1`),
        // `half` warm-cold (`sub = 25 <= 30 - 2`, `frame = 2`), and 20 live
        // (`sub = 29 > 30 - 2`, `frame = 10`), where
        // `half < PERSISTENT_COLD_SWEEP_LIMIT < 2 * half`.
        let half = PERSISTENT_COLD_SWEEP_LIMIT / 2 + 16;
        for i in 0..half as u64 {
            cache.insert(
                (layout_a, 1000 + i, 0),
                vk::DescriptorSet::from_raw(0xC000 + i),
                1,
                5,
                1,
            );
        }
        for i in 0..half as u64 {
            cache.insert(
                (layout_a, 10_000 + i, 0),
                vk::DescriptorSet::from_raw(0xD000 + i),
                1,
                25,
                2,
            );
        }
        for i in 0..20u64 {
            cache.insert(
                (layout_a, 20_000 + i, 0),
                vk::DescriptorSet::from_raw(0xE000 + i),
                1,
                29,
                10,
            );
        }

        cache.sweep_cold_sets(layout_a, 30, 10);

        // Every unrelated `layout_b` entry must survive untouched.
        for i in 0..10u64 {
            assert_eq!(
                cache.get((layout_b, i, 0), 31, 10),
                Some(vk::DescriptorSet::from_raw(0xB000 + i))
            );
        }
        // Every live `layout_a` (`sub = 29`) entry must survive untouched.
        for i in 0..20u64 {
            assert_eq!(
                cache.get((layout_a, 20_000 + i, 0), 31, 10),
                Some(vk::DescriptorSet::from_raw(0xE000 + i))
            );
        }
        // All `half` very-cold (`sub = 5`) entries must be swept before any
        // `sub = 25` entry, and invalidated in L1 so `get()` never returns a recycled handle.
        for i in 0..half as u64 {
            assert_eq!(cache.get((layout_a, 1000 + i, 0), 31, 10), None);
        }
        let surviving_warm_cold = (0..half as u64)
            .filter(|&i| cache.get((layout_a, 10_000 + i, 0), 31, 10).is_some())
            .count();
        assert_eq!(
            surviving_warm_cold,
            half - (PERSISTENT_COLD_SWEEP_LIMIT - half),
            "sweep must take all very-cold entries and only the remaining budget from warm-cold"
        );
        // Total swept free sets for `layout_a` equals `PERSISTENT_COLD_SWEEP_LIMIT`,
        // with zero free sets created for `layout_b`.
        assert_eq!(cache.take_free_set(layout_b, 30), None);
        let mut taken = 0usize;
        while cache.take_free_set(layout_a, 30).is_some() {
            taken += 1;
        }
        assert_eq!(taken, PERSISTENT_COLD_SWEEP_LIMIT);
    }

    #[test]
    fn dr_inter_pass_memory_barrier_gates_transform_feedback_flags() {
        let tf_bits = vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT
            | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT;
        let without_tf = super::dr_inter_pass_memory_barrier(false);
        assert!(
            !without_tf.src_access_mask.intersects(tf_bits),
            "devices without VK_EXT_transform_feedback must not emit TF access bits"
        );
        assert!(
            without_tf
                .dst_access_mask
                .contains(vk::AccessFlags::VERTEX_ATTRIBUTE_READ)
        );

        let with_tf = super::dr_inter_pass_memory_barrier(true);
        assert!(
            with_tf.src_access_mask.contains(tf_bits),
            "devices with VK_EXT_transform_feedback must order TF data and counter writes"
        );
        assert!(
            with_tf
                .dst_access_mask
                .contains(vk::AccessFlags::VERTEX_ATTRIBUTE_READ)
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn smart_mid_pass_readback_coalescing_respects_coherence_guards() {
        use super::READBACK_SUBMIT_MIN_COMMANDS;
        use crate::VulkanRenderer;
        use ryujinx_graphics_gal::{BackendRenderer, BufferAccess, Pipeline};
        use std::time::{Duration, Instant};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        let buf = renderer.create_buffer(4096, BufferAccess::DEFAULT);
        device.flush_and_wait().expect("drain setup");

        // (a) Idle GPU (`in_flight == 0`): readback strict sync inside an open
        // render pass MUST flush immediately.
        pipeline.draw(3, 1, 0, 0);
        let sub_idle = device.current_submission_id_fast();
        assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 700, Box::new(|_| {})));
        {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            assert!(
                !rec.try_defer_strict_flush(&device),
                "idle GPU must never defer a readback strict sync"
            );
            rec.create_sync(&device, 700, true);
        }
        assert_eq!(device.current_submission_id_fast(), sub_idle + 1);
        assert!(!device.strict_flush_pending_fast());
        device.flush_and_wait().expect("drain idle case");

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                renderer.delete_buffer(buf);
                return;
            };

            // (b) Low GPU queue (`in_flight == 1 < 2`): readback strict sync inside
            // an open render pass MUST flush immediately.
            pipeline.draw(3, 1, 0, 0);
            let sub_low_q = device.current_submission_id_fast();
            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 701, Box::new(|_| {})));
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert_eq!(rec.queued.len(), 1);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "in_flight < 2 must never defer a readback strict sync"
                );
                rec.create_sync(&device, 701, true);
            }
            assert_eq!(device.current_submission_id_fast(), sub_low_q + 1);
            assert!(!device.strict_flush_pending_fast());

            // Now `queued.len() == 2` (`_gate` + `sub_low_q`).

            // (c) Mid-pass busy GPU (`in_pass && in_flight >= 2 && cmd_count < 16 && waiting == 0`):
            // tightly coalesces under `READBACK_DEFER_MAX_COMMANDS` / `READBACK_DEFER_MAX_TIME`,
            // never pushes back an earlier readback deadline, and flushes on the next draw.
            pipeline.draw(3, 1, 0, 0);
            let sub_coalesce = device.current_submission_id_fast();
            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 702, Box::new(|_| {})));
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(rec.queued.len() >= 2);
                assert!(rec.active_cmd_count() < READBACK_SUBMIT_MIN_COMMANDS);
                rec.create_sync(&device, 702, true);
                let first = rec
                    .strict_flush_pending
                    .as_mut()
                    .expect("mid-pass busy-GPU readback should tightly coalesce");
                assert_eq!(first.max_cmds, READBACK_DEFER_MAX_COMMANDS);
                assert_eq!(first.max_time, READBACK_DEFER_MAX_TIME);
                assert!(first.allow_mid_pass_split);
                // Anchor `since` in the future so a slow CI host cannot expire
                // `READBACK_DEFER_MAX_TIME` before checking a second joining sync.
                first.since = Instant::now() + Duration::from_secs(60);
                let first_cmds = first.max_cmds;
                let first_time = first.max_time;
                // A second joining readback sync tightens or preserves the deadline
                // without ever pushing it back.
                rec.note_direct_readback(&device, 703);
                rec.create_sync(&device, 703, true);
                let second = rec
                    .strict_flush_pending
                    .expect("second readback coalesces in same tight window");
                drop(rec);
                assert!(second.max_cmds <= first_cmds);
                assert!(second.max_time <= first_time);
            }
            assert_eq!(device.current_submission_id_fast(), sub_coalesce);
            assert!(device.strict_flush_pending_fast());
            // Next draw submits the coalesced readback CB immediately.
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(device.current_submission_id_fast(), sub_coalesce + 1);
            assert!(!device.strict_flush_pending_fast());

            // (d) Waiting guest sync thread (`waiting_sync_threads_fast() > 0`):
            // does NOT shatter an active non-readback render pass, but MUST flush
            // a readback strict sync immediately even inside an open pass.
            device.note_guest_sync_waiter(1);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(rec.queued.len() >= 2);
                let deferred = rec.try_defer_strict_flush(&device);
                rec.clear_strict_deferral(&device);
                drop(rec);
                assert!(
                    deferred,
                    "unrelated guest sync waiter must not shatter an active non-readback render pass"
                );
            }
            let sub_waiter = device.current_submission_id_fast();
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(rec.queued.len() >= 2);
                assert!(rec.active_cmd_count() < READBACK_SUBMIT_MIN_COMMANDS);
                rec.note_direct_readback(&device, 704);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "waiting guest sync thread must never defer a readback strict sync"
                );
                rec.create_sync(&device, 704, true);
            }
            device.note_guest_sync_waiter(-1);
            assert_eq!(device.current_submission_id_fast(), sub_waiter + 1);
            assert!(!device.strict_flush_pending_fast());

            // (e) `cmd_count >= READBACK_SUBMIT_MIN_COMMANDS`: MUST flush immediately
            // even inside an open pass with `in_flight >= 2` and zero waiters.
            pipeline.draw(3, 1, 0, 0);
            let sub_big_cb = device.current_submission_id_fast();
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                let idx = rec.active_slot.expect("active");
                rec.slots[idx].cmd_count = READBACK_SUBMIT_MIN_COMMANDS;
                rec.note_direct_readback(&device, 705);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "cmd_count >= READBACK_SUBMIT_MIN_COMMANDS must flush immediately"
                );
                rec.create_sync(&device, 705, true);
            }
            assert_eq!(device.current_submission_id_fast(), sub_big_cb + 1);
            assert!(!device.strict_flush_pending_fast());

            // (f) Outside render pass (`!in_pass`): MUST flush immediately even
            // with `in_flight >= 2`, `cmd_count < 16`, and zero waiters.
            let sub_outside = device.current_submission_id_fast();
            assert!(renderer.snapshot_buffer_for_readback(buf, 0, 256, 706, Box::new(|_| {})));
            {
                let mut rec = device.recorder();
                assert!(!rec.has_active_render_pass());
                assert!(rec.queued.len() >= 2);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "outside-pass readback strict sync must never defer"
                );
                rec.create_sync(&device, 706, true);
            }
            assert_eq!(device.current_submission_id_fast(), sub_outside + 1);
            assert!(!device.strict_flush_pending_fast());
        }

        device.flush_and_wait().expect("drain");
        renderer.delete_buffer(buf);
    }

    #[test]
    fn retire_oldest_chunk_retires_eighth_and_preserves_seven_eighths() {
        use super::{PersistentPool, PersistentSetCache, PersistentSetKind};
        use ash::vk::Handle as _;

        let build_cache = |num_pools: usize| {
            let mut cache = PersistentSetCache::new(PersistentSetKind::Images);
            let layout = vk::DescriptorSetLayout::from_raw(0x3001);
            for idx in 0..num_pools {
                let gen_id = u64::try_from(idx + 1).expect("gen");
                cache.pools.push(PersistentPool {
                    pool: vk::DescriptorPool::from_raw(0x100 + gen_id),
                    pool_gen: gen_id,
                    allocated: 10,
                    exhausted_type_mask: 0,
                    weight_class: 0,
                });
                cache.allocated_count += 10;
                cache.insert(
                    (layout, gen_id, 0),
                    vk::DescriptorSet::from_raw(0xA000 + gen_id),
                    gen_id,
                    gen_id,
                    1,
                );
                cache.insert_alt(
                    (layout, gen_id, 0),
                    vk::DescriptorSet::from_raw(0xB000 + gen_id),
                    gen_id,
                    gen_id,
                    1,
                );
                cache.free_sets.entry(layout).or_default().push_back((
                    gen_id,
                    vk::DescriptorSet::from_raw(0xC000 + gen_id),
                    gen_id,
                ));
            }
            cache.active_pool = num_pools.saturating_sub(1);
            (cache, layout)
        };

        // 16 pools -> retires 2 oldest pools (12.5%), preserves 14 newest (87.5%).
        let (mut c16, layout) = build_cache(16);
        let retired16 = c16.retire_oldest_chunk();
        assert_eq!(retired16.len(), 2);
        assert_eq!(c16.pools.len(), 14);
        assert_eq!(c16.allocated_count, 140);
        assert_eq!(c16.active_pool, 13);
        for g in 1..=2u64 {
            assert_eq!(c16.get((layout, g, 0), 100, 0), None);
            assert_eq!(c16.get_alt((layout, g, 0), 100, 0), None);
        }
        for g in 3..=16u64 {
            assert_eq!(
                c16.get((layout, g, 0), 100, 0),
                Some(vk::DescriptorSet::from_raw(0xA000 + g))
            );
            assert_eq!(
                c16.get_alt((layout, g, 0), 100, 0),
                Some(vk::DescriptorSet::from_raw(0xB000 + g))
            );
        }
        assert_eq!(c16.free_sets[&layout].len(), 14);

        // 8 -> retires 1 (7 left); 4 -> retires 1 (3 left); 2 -> retires 1 (1 left);
        // 1 -> clears all (0 left).
        for (total, expect_retired, expect_left) in [(8, 1, 7), (4, 1, 3), (2, 1, 1), (1, 1, 0)] {
            let (mut cache, _) = build_cache(total);
            let retired = cache.retire_oldest_chunk();
            assert_eq!(retired.len(), expect_retired, "total={total}");
            assert_eq!(cache.pools.len(), expect_left, "total={total}");
            assert_eq!(cache.allocated_count, expect_left * 10, "total={total}");
        }
    }

    #[test]
    fn weighted_image_pool_sizes_keeps_balanced_floor_for_all_types() {
        use super::{PERSISTENT_IMG_POOL_MAX_SETS, POOL_MAX_SETS, PersistentSetKind};

        let cases: [(_, _); 2] = [
            (
                PERSISTENT_IMG_POOL_MAX_SETS,
                PersistentSetKind::HIGH_VRAM_IMG_DEFAULTS,
            ),
            (POOL_MAX_SETS, PersistentSetKind::LOW_VRAM_IMG_DEFAULTS),
        ];
        let workloads: [&[(vk::DescriptorType, u32)]; 3] = [
            &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 20)],
            &[(vk::DescriptorType::STORAGE_IMAGE, 16)],
            &[
                (vk::DescriptorType::SAMPLED_IMAGE, 16),
                (vk::DescriptorType::SAMPLER, 8),
            ],
        ];

        for (max_sets, defaults) in cases {
            let expected_budget: u32 = defaults
                .iter()
                .map(|&(_, per_set)| max_sets * per_set)
                .sum();
            for reqs in workloads {
                let (got_max_sets, sizes) =
                    PersistentSetKind::weighted_image_pool_sizes(max_sets, defaults, 0, reqs);
                assert_eq!(got_max_sets, max_sets);
                let total_allocated: u32 = sizes.iter().map(|s| s.descriptor_count).sum();
                assert_eq!(
                    total_allocated, expected_budget,
                    "weighted pool sizing must preserve exact per-pool descriptor budget"
                );
                for &(ty, per_set) in &defaults {
                    let default_share = max_sets * per_set;
                    let min_allowed = default_share / 5; // >= 20% of default share
                    let got = sizes
                        .iter()
                        .find(|s| s.ty == ty)
                        .expect("descriptor type present")
                        .descriptor_count;
                    assert!(
                        got >= min_allowed,
                        "type {ty:?} dropped to {got} (< 20% of default {default_share}) for reqs={reqs:?}"
                    );
                }
                // Demanded primary type still receives strictly more than its default share.
                let primary_ty = reqs[0].0;
                let primary_default = defaults
                    .iter()
                    .find(|&&(ty, _)| ty == primary_ty)
                    .expect("primary default")
                    .1
                    * max_sets;
                let primary_got = sizes
                    .iter()
                    .find(|s| s.ty == primary_ty)
                    .expect("primary size")
                    .descriptor_count;
                assert!(
                    primary_got > primary_default,
                    "demanded type {primary_ty:?} should exceed default share {primary_default}, got {primary_got}"
                );
            }
        }
    }

    #[test]
    fn persistent_pool_exhausted_type_mask_reuses_pool_and_matches_recycled_weight_class() {
        use super::{
            DESC_BIT_COMBINED_IMAGE_SAMPLER, DESC_BIT_STORAGE_IMAGE, DESC_MASK_IMAGES,
            PersistentPool, PersistentSetCache, PersistentSetKind, pool_weight_class,
            required_descriptor_type_mask,
        };
        use ash::vk::Handle as _;

        let set2_reqs = [(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 16)];
        let set3_reqs = [(vk::DescriptorType::STORAGE_IMAGE, 8)];
        let set2_mask = required_descriptor_type_mask(PersistentSetKind::Images, &set2_reqs);
        let set3_mask = required_descriptor_type_mask(PersistentSetKind::Images, &set3_reqs);
        let set2_wc = pool_weight_class(PersistentSetKind::Images, &set2_reqs);
        let set3_wc = pool_weight_class(PersistentSetKind::Images, &set3_reqs);
        assert_eq!(set2_mask, DESC_BIT_COMBINED_IMAGE_SAMPLER);
        assert_eq!(set3_mask, DESC_BIT_STORAGE_IMAGE);
        assert_eq!(set2_wc, DESC_BIT_COMBINED_IMAGE_SAMPLER);
        assert_eq!(set3_wc, DESC_BIT_STORAGE_IMAGE);

        let mut cache = PersistentSetCache::new(PersistentSetKind::Images);
        cache.pools.push(PersistentPool {
            pool: vk::DescriptorPool::from_raw(0x10),
            pool_gen: 1,
            allocated: 100,
            exhausted_type_mask: 0,
            weight_class: set2_wc,
        });
        cache.pools.push(PersistentPool {
            pool: vk::DescriptorPool::from_raw(0x20),
            pool_gen: 2,
            allocated: 10,
            exhausted_type_mask: 0,
            weight_class: set3_wc,
        });

        // Exhausting `STORAGE_IMAGE` on pool 0 must NOT advance `active_pool` or
        // abandon pool 0 for `COMBINED_IMAGE_SAMPLER` allocations.
        cache.mark_pool_exhausted(0, set3_mask);
        assert_eq!(cache.active_pool, 0);
        assert_eq!(cache.find_candidate_pool(set2_mask), Some(0));
        assert_eq!(cache.find_candidate_pool(set3_mask), Some(1));
        assert!(cache.has_candidate_pool(set2_mask));
        assert!(cache.has_candidate_pool(set3_mask));

        // Exhausting all image descriptor types on pool 0 advances `active_pool` to pool 1.
        cache.mark_pool_exhausted(0, DESC_MASK_IMAGES);
        assert_eq!(cache.active_pool, 1);
        assert_eq!(cache.find_candidate_pool(set2_mask), Some(1));

        // Recycled pool selection prefers matching `weight_class`, falling back
        // to any available recycled pool only when none match.
        let p_set2 = vk::DescriptorPool::from_raw(0x31);
        let p_set3 = vk::DescriptorPool::from_raw(0x32);
        cache.recycled_pools.push((p_set2, set2_wc));
        cache.recycled_pools.push((p_set3, set3_wc));
        assert_eq!(
            cache.take_matching_recycled_pool(set2_wc),
            Some((p_set2, set2_wc)),
            "must match Set 2 weight_class even when Set 3 pool is at stack top"
        );
        assert_eq!(
            cache.take_matching_recycled_pool(set2_wc),
            Some((p_set3, set3_wc)),
            "must fall back to remaining recycled pool when no matching weight_class exists"
        );
        assert_eq!(cache.take_matching_recycled_pool(set2_wc), None);

        // Cross-layout cold sweep recycles cold entries from other layouts when
        // `target_layout` itself has no cold sets.
        let layout_hot = vk::DescriptorSetLayout::from_raw(0x4001);
        let layout_cold = vk::DescriptorSetLayout::from_raw(0x4002);
        cache.insert(
            (layout_hot, 1, 0),
            vk::DescriptorSet::from_raw(0x5001),
            2,
            30,
            10,
        );
        cache.insert(
            (layout_cold, 2, 0),
            vk::DescriptorSet::from_raw(0x5002),
            2,
            5,
            1,
        );
        assert_eq!(cache.sweep_cold_sets(layout_hot, 30, 10), 0);
        assert_eq!(cache.sweep_cold_sets_any_layout(30, 10), 1);
        assert_eq!(
            cache.take_free_set(layout_cold, 30),
            Some((vk::DescriptorSet::from_raw(0x5002), 2))
        );
        assert_eq!(
            cache.get((layout_hot, 1, 0), 31, 10),
            Some(vk::DescriptorSet::from_raw(0x5001))
        );
    }

    #[test]
    fn live_sets_cold_sweep_gating_and_frame_age_requirement() {
        use super::{PersistentPool, PersistentSetCache, PersistentSetKind};
        use ash::vk::Handle as _;

        let mut cache = PersistentSetCache::new(PersistentSetKind::Images);
        let layout = vk::DescriptorSetLayout::from_raw(0x6001);
        cache.pools.push(PersistentPool {
            pool: vk::DescriptorPool::from_raw(0x7001),
            pool_gen: 1,
            allocated: 20,
            exhausted_type_mask: 0,
            weight_class: 0,
        });
        // Inflated `allocated_count` (`20 >= max_sets=10`) with only 2 live sets and
        // 1 pool (`< max_pools=8`) must NOT trigger `is_at_cap`.
        cache.allocated_count = 20;
        let k_recent = (layout, 1, 0);
        let k_old = (layout, 2, 0);
        cache.insert(k_recent, vk::DescriptorSet::from_raw(0x8001), 1, 5, 7);
        cache.insert(k_old, vk::DescriptorSet::from_raw(0x8002), 1, 5, 3);
        assert!(!cache.is_at_cap(10, 8));
        // Once live sets reach `max_sets` (or pools reach `max_pools`), `is_at_cap` is true.
        assert!(cache.is_at_cap(2, 8));
        assert!(cache.is_at_cap(10, 1));

        // At `retired = 30`, `cur_frame = 10`:
        // - `k_old` has age `10 - 3 = 7 >= 4` and `sub = 5 <= 28` -> swept.
        // - `k_recent` has `sub = 5 <= 28` BUT age `10 - 7 = 3 < 4` -> preserved!
        assert_eq!(cache.sweep_cold_sets(layout, 30, 10), 1);
        assert_eq!(cache.get(k_old, 31, 10), None);
        assert_eq!(
            cache.sets.get(&k_recent).map(|e| e.last_used_frame),
            Some(7)
        );

        // At `cur_frame = 11`, `k_recent` reaches age `11 - 7 = 4 >= 4` -> swept.
        assert_eq!(cache.sweep_cold_sets(layout, 30, 11), 1);
        assert_eq!(cache.get(k_recent, 31, 11), None);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn in_pass_readback_wakes_waiting_guest_and_preserves_strict_deferrals() {
        use super::{
            GUEST_STALL_KICK_MIN_CMDS, READBACK_MAX_RETIRED_SLICES,
            READBACK_TRAILING_DEFER_MAX_CMDS,
        };
        use ryujinx_graphics_gal::Pipeline;
        use std::time::{Duration, Instant};

        assert_eq!(READBACK_MAX_RETIRED_SLICES, 32);

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };

            // (1) Wave 21.66 anti-hang invariant (`70cfa82bc`): skipping a busy open
            // render pass in `flush_deferred_readback_or_strict` must preserve BOTH
            // `allow_mid_pass_split` and `is_readback_trailing` so
            // `strict_flush_idle_timeout` stays armed and can never strand a sync.
            pipeline.draw(3, 1, 0, 0);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(!rec.gpu_is_idle(&device));
                let sub_before = rec.current_submission_id();
                rec.strict_flush_pending = Some(StrictDeferral {
                    since: Instant::now() + Duration::from_secs(60),
                    max_time: STRICT_DEFER_MAX_TIME,
                    max_cmds: STRICT_DEFER_MAX_COMMANDS,
                    cmd_count: rec.active_cmd_count(),
                    allow_mid_pass_split: true,
                    is_readback_trailing: false,
                    is_strict_sync: true,
                });
                device.set_strict_flush_pending(true);
                rec.flush_deferred_readback_or_strict(&device);
                assert_eq!(rec.current_submission_id(), sub_before);
                assert!(rec.has_active_render_pass());
                assert!(
                    rec.strict_flush_pending
                        .is_some_and(|sync| sync.allow_mid_pass_split),
                    "allow_mid_pass_split must remain armed when skipping a busy open pass"
                );
                assert!(device.strict_flush_pending_fast());
                rec.clear_strict_deferral(&device);
            }

            // (2) With an in-pass readback and `is_readback_trailing` armed:
            // - Inside a busy open render pass, neither 0 waiters nor an unrelated
            //   guest waiter (`waiting_sync_threads_fast() > 0` for an older sync
            //   `K < current_submission_id`) splits the pass, and
            //   `is_readback_trailing` remains preserved.
            // - Once outside the render pass (`!in_pass`), `has_readbacks` with
            //   `waiting_sync_threads_fast() > 0` flushes cleanly even when
            //   `active_cmd_count() < GUEST_STALL_KICK_MIN_CMDS`.
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(rec.active_cmd_count() < GUEST_STALL_KICK_MIN_CMDS);
                let sub_before = rec.current_submission_id();
                rec.note_direct_readback(&device, 800);
                rec.create_sync(&device, 800, false);
                assert!(
                    rec.strict_flush_pending
                        .is_some_and(|sync| sync.is_readback_trailing && !sync.allow_mid_pass_split)
                );
                rec.last_flush_instant = Instant::now() + Duration::from_secs(60);
                if let Some(sync) = rec.strict_flush_pending.as_mut() {
                    sync.since = Instant::now() + Duration::from_secs(60);
                }

                rec.flush_deferred_readback_or_strict(&device);
                assert_eq!(rec.current_submission_id(), sub_before);
                assert!(rec.has_active_render_pass());
                assert!(
                    rec.strict_flush_pending
                        .is_some_and(|sync| sync.is_readback_trailing),
                    "is_readback_trailing must remain armed when skipping a busy open pass"
                );
                assert!(device.strict_flush_pending_fast());

                let waiting = device.enter_sync_wait();
                rec.flush_deferred_readback_or_strict(&device);
                drop(waiting);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before,
                    "unrelated waiting thread must not split a busy open pass for has_readbacks"
                );
                assert!(rec.has_active_render_pass());
                assert!(
                    rec.strict_flush_pending
                        .is_some_and(|sync| sync.is_readback_trailing),
                    "is_readback_trailing must remain armed when skipping a busy open pass with unrelated waiter"
                );
                assert!(device.strict_flush_pending_fast());

                // Closing the render pass puts us in `!in_pass`: 0 waiters still
                // holds back, and `waiting_sync_threads_fast() > 0` flushes cleanly.
                rec.end_render_pass(&device);
                assert!(!rec.has_active_render_pass());
                assert!(rec.active_cmd_count() < GUEST_STALL_KICK_MIN_CMDS);

                rec.flush_deferred_readback_or_strict(&device);
                assert_eq!(rec.current_submission_id(), sub_before);
                assert!(
                    rec.strict_flush_pending
                        .is_some_and(|sync| sync.is_readback_trailing)
                );

                let waiting = device.enter_sync_wait();
                rec.flush_deferred_readback_or_strict(&device);
                drop(waiting);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before + 1,
                    "has_readbacks && !in_pass && waiting_sync_threads_fast() > 0 must flush cleanly"
                );
                drop(rec);
                assert!(!device.active_slot_has_readbacks_fast());
                assert!(!device.strict_flush_pending_fast());
            }

            // (3) Even without `strict_flush_pending`, an in-pass readback does not
            // split a busy open pass for an unrelated waiter, and flushes cleanly once
            // outside the render pass when `waiting_sync_threads_fast() > 0`.
            pipeline.draw(3, 1, 0, 0);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(rec.active_cmd_count() < GUEST_STALL_KICK_MIN_CMDS);
                let sub_before = rec.current_submission_id();
                rec.note_direct_readback(&device, 801);
                assert!(rec.strict_flush_pending.is_none());
                rec.last_flush_instant = Instant::now() + Duration::from_secs(60);

                let waiting = device.enter_sync_wait();
                rec.flush_deferred_readback_or_strict(&device);
                drop(waiting);
                assert_eq!(rec.current_submission_id(), sub_before);
                assert!(rec.has_active_render_pass());

                rec.end_render_pass(&device);
                assert!(!rec.has_active_render_pass());

                let waiting = device.enter_sync_wait();
                rec.flush_deferred_readback_or_strict(&device);
                drop(waiting);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before + 1,
                    "outside-pass readback without strict_flush_pending must flush for waiting thread"
                );
                drop(rec);
                assert!(!device.active_slot_has_readbacks_fast());
            }

            // (4) `flush_strict_sync_before_draw` with `is_readback_trailing` and
            // `stays_open == true` (drawing to the same render target):
            // - stays coalesced while 0 waiters and not overdue
            // - stays coalesced even when an unrelated thread waits on an older sync
            // - stays coalesced even when overdue (by command count and/or wall time)
            // - wakes immediately when an urgent sync waiter targets `current_submission_id`
            pipeline.draw(3, 1, 0, 0);
            let sub_draw = device.current_submission_id_fast();
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                rec.note_direct_readback(&device, 802);
                rec.create_sync(&device, 802, false);
                if let Some((_, since)) = rec.readback_recorded_at.as_mut() {
                    *since = Instant::now() + Duration::from_secs(60);
                }
                if let Some(sync) = rec.strict_flush_pending.as_mut() {
                    sync.since = Instant::now() + Duration::from_secs(60);
                }
            }
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(
                device.current_submission_id_fast(),
                sub_draw,
                "non-overdue in-pass is_readback_trailing with 0 waiters stays coalesced"
            );
            assert!(
                device
                    .recorder()
                    .strict_flush_pending
                    .is_some_and(|sync| sync.is_readback_trailing)
            );

            let waiting = device.enter_sync_wait();
            pipeline.draw(3, 1, 0, 0);
            drop(waiting);
            assert_eq!(
                device.current_submission_id_fast(),
                sub_draw,
                "unrelated waiting guest thread must not split open pass for is_readback_trailing"
            );
            assert!(
                device
                    .recorder()
                    .strict_flush_pending
                    .is_some_and(|sync| sync.is_readback_trailing)
            );
            assert!(device.recorder().has_active_render_pass());

            {
                let mut rec = device.recorder();
                if let Some(sync) = rec.strict_flush_pending.as_mut() {
                    sync.since = Instant::now()
                        .checked_sub(Duration::from_secs(1))
                        .unwrap_or_else(Instant::now);
                }
                let idx = rec.active_slot.expect("active");
                rec.slots[idx].cmd_count += READBACK_TRAILING_DEFER_MAX_CMDS;
            }
            let waiting = device.enter_sync_wait();
            pipeline.draw(3, 1, 0, 0);
            drop(waiting);
            assert_eq!(
                device.current_submission_id_fast(),
                sub_draw,
                "overdue is_readback_trailing must stay coalesced while stays_open == true"
            );
            assert!(
                device
                    .recorder()
                    .strict_flush_pending
                    .is_some_and(|sync| sync.is_readback_trailing)
            );
            assert!(device.recorder().has_active_render_pass());

            // A real waiter targeting `current_submission_id` wakes via `urgent_sync_sub`.
            device.request_urgent_sync_flush(sub_draw);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(
                device.current_submission_id_fast(),
                sub_draw + 1,
                "urgent waiter on current_submission_id must still flush before draw"
            );
            assert!(!device.strict_flush_pending_fast());
            assert!(device.recorder().has_active_render_pass());

            // (5) An overdue `is_readback_trailing` inside a busy open pass DOES flush
            //     in `flush_deferred_readback_or_strict` once a guest thread is waiting
            //     and `last_flush_instant.elapsed() >= READBACK_TRAILING_DEFER_MAX_TIME`.
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                let sub_before = rec.current_submission_id();
                rec.note_direct_readback(&device, 803);
                rec.create_sync(&device, 803, false);
                rec.last_flush_instant = Instant::now()
                    .checked_sub(super::READBACK_TRAILING_DEFER_MAX_TIME)
                    .unwrap_or_else(Instant::now);
                if let Some(sync) = rec.strict_flush_pending.as_mut() {
                    sync.since = Instant::now()
                        .checked_sub(super::READBACK_TRAILING_DEFER_MAX_TIME * 2)
                        .unwrap_or_else(Instant::now);
                }
                let waiting = device.enter_sync_wait();
                rec.flush_deferred_readback_or_strict(&device);
                drop(waiting);
                let sub_after = rec.current_submission_id();
                let active_after = rec.has_active_render_pass();
                drop(rec);
                assert_eq!(
                    sub_after,
                    sub_before + 1,
                    "overdue in-pass is_readback_trailing with waiter must flush cleanly"
                );
                assert!(!active_after);
            }
        }

        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn readback_ring_retire_worker_preserves_fifo_order() {
        use super::ReadbackRing;
        use std::sync::{Arc, Mutex};

        let mut ring = ReadbackRing::default();
        ring.start_workers();

        let order = Arc::new(Mutex::new(Vec::<u8>::new()));
        for seq in 0..8u8 {
            let order_c = Arc::clone(&order);
            let payload: Arc<[u8]> =
                Arc::from(vec![seq; if seq % 2 == 0 { 128 * 1024 } else { 64 }]);
            ring.dispatch_retired(
                payload,
                Box::new(move |data| {
                    assert_eq!(data[0], seq);
                    order_c.lock().unwrap().push(seq);
                }),
            );
        }
        ring.join_workers();
        assert_eq!(*order.lock().unwrap(), (0..8u8).collect::<Vec<_>>());
    }

    #[test]
    fn outside_pass_non_readback_compute_strict_sync_coalesces_when_recent_idle_and_flushes_on_waiter()
     {
        use crate::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::clone(renderer.device());
        device.flush_and_wait().expect("drain setup");

        // On an idle GPU (`in_flight == 0`) with a recently-flushed CB (`last_flush_instant`
        // fresh), zero readbacks, zero waiting guest threads, and `cmd_count < 16`,
        // an outside-pass non-readback strict sync coalesces under the tight
        // `READBACK_DEFER_MAX_COMMANDS` / `READBACK_DEFER_MAX_TIME` window.
        let sub_before = device.current_submission_id_fast();
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("open slot");
            rec.last_flush_instant = std::time::Instant::now();
            assert!(!rec.has_active_render_pass());
            assert!(!rec.active_slot_awaits_readback());
            assert!(rec.try_defer_strict_flush(&device));
            let pending = rec
                .strict_flush_pending
                .expect("tight compute coalesce window armed");
            drop(rec);
            assert_eq!(pending.max_cmds, READBACK_DEFER_MAX_COMMANDS);
            assert_eq!(pending.max_time, READBACK_DEFER_MAX_TIME);
        }
        assert_eq!(device.current_submission_id_fast(), sub_before);
        assert!(device.strict_flush_pending_fast());

        // GPFIFO idle (`flush_deferred_readback_or_strict`) still flushes immediately
        // so polled compute results can never stall.
        device.recorder().flush_deferred_readback_or_strict(&device);
        assert_eq!(device.current_submission_id_fast(), sub_before + 1);
        assert!(!device.strict_flush_pending_fast());

        // With an active guest sync waiter, outside-pass strict sync MUST flush immediately.
        device.note_guest_sync_waiter(1);
        {
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("open slot");
            rec.last_flush_instant = std::time::Instant::now();
            let deferred = rec.try_defer_strict_flush(&device);
            drop(rec);
            assert!(
                !deferred,
                "waiting guest thread must prevent outside-pass compute strict deferral"
            );
        }
        device.note_guest_sync_waiter(-1);
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn early_kick_never_splits_an_open_render_pass_mid_pass_on_discrete_or_integrated() {
        use super::{STRICT_DEFER_MAX_COMMANDS_DISCRETE, STRICT_DEFER_MAX_TIME_DISCRETE};
        use ryujinx_graphics_gal::Pipeline;
        use std::time::{Duration, Instant};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");

        pipeline.draw(3, 1, 0, 0);
        std::thread::sleep(EARLY_KICK_MIN_INTERVAL + Duration::from_millis(2));
        {
            let mut rec = device.recorder();
            assert!(rec.has_active_render_pass());
            assert!(rec.gpu_is_idle(&device));
            rec.early_kick_enabled = Some(true);
            rec.early_kick_integrated = false;

            // With a pending clear: neither splits nor arms deferral.
            rec.pending_clear = Some(queued_clear(RenderPassKey::single(
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::UNDEFINED,
                vk::SampleCountFlags::TYPE_1,
            )));
            assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
            assert!(rec.strict_flush_pending.is_none());
            rec.pending_clear = None;

            // Elapsed < min_interval: neither splits nor arms deferral.
            let old_flush = rec.last_flush_instant;
            rec.last_flush_instant = Instant::now() + Duration::from_secs(60);
            assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
            assert!(rec.strict_flush_pending.is_none());
            rec.last_flush_instant = old_flush;

            // Integrated / tile-based GPU: never splits mid-pass.
            rec.early_kick_integrated = true;
            assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS * 2));
            rec.clear_strict_deferral(&device);

            // Idle discrete GPU at >= EARLY_KICK_MIN_CMDS: NEVER splits mid-pass;
            // instead arms non-splitting deferral for when the pass naturally ends.
            rec.early_kick_integrated = false;
            assert!(!rec.early_kick(&device, EARLY_KICK_MIN_CMDS));
            let armed = rec
                .strict_flush_pending
                .expect("idle discrete mid-pass should arm non-splitting deferral");
            assert!(!armed.allow_mid_pass_split);
            assert_eq!(armed.max_cmds, STRICT_DEFER_MAX_COMMANDS_DISCRETE);
            assert_eq!(armed.max_time, STRICT_DEFER_MAX_TIME_DISCRETE);
            rec.clear_strict_deferral(&device);
        }

        // Busy discrete GPU: neither splits mid-pass nor arms deferral.
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping busy check: no timeline semaphores");
                device.flush_and_wait().expect("drain");
                return;
            };
            pipeline.draw(3, 1, 0, 0);
            std::thread::sleep(EARLY_KICK_MIN_INTERVAL + Duration::from_millis(2));
            let (kicked, pending) = {
                let mut rec = device.recorder();
                rec.early_kick_enabled = Some(true);
                rec.early_kick_integrated = false;
                assert!(rec.has_active_render_pass());
                assert!(!rec.gpu_is_idle(&device));
                let kicked = rec.early_kick(&device, EARLY_KICK_MIN_CMDS * 2);
                let pending = rec.strict_flush_pending.is_some();
                drop(rec);
                (kicked, pending)
            };
            assert!(!kicked);
            assert!(!pending);
        }
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn flush_with_semaphores_emits_dr_inter_pass_barrier_with_compute_and_transfer_stages() {
        use super::take_recorded_barrier_count;
        use ryujinx_graphics_gal::Pipeline;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        // 1. Verify `take_pending_post_barriers(true, _)` widens DR inter-pass
        //    `dst_stages` and `dst_access` to include `COMPUTE_SHADER | TRANSFER`
        //    and `TRANSFER_READ | TRANSFER_WRITE` for cross-CB safety.
        for tf in [false, true] {
            let (src_stages, dst_stages, src_access, dst_access, still_pending) = {
                let mut rec = device.recorder();
                rec.pending_dr_post_barrier = true;
                let (src_stages, dst_stages, src_access, dst_access, _, _) =
                    rec.take_pending_post_barriers(true, tf);
                (
                    src_stages,
                    dst_stages,
                    src_access,
                    dst_access,
                    rec.pending_dr_post_barrier,
                )
            };
            assert!(!still_pending);
            assert!(src_stages.contains(
                vk::PipelineStageFlags::ALL_GRAPHICS
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
            ));
            assert_eq!(
                src_stages.contains(vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT),
                tf
            );
            assert!(dst_stages.contains(
                vk::PipelineStageFlags::ALL_GRAPHICS
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::DRAW_INDIRECT
            ));
            assert!(src_access.contains(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
            ));
            assert!(dst_access.contains(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
            ));
        }

        // 2. Verify `flush_with_semaphores` flushes `pending_dr_post_barrier`
        //    before submitting the CB (even with no other pending barriers).
        {
            let (flushed, still_pending) = {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("open slot");
                rec.pending_dr_post_barrier = true;
                let _ = take_recorded_barrier_count();
                let flushed = rec
                    .flush_with_semaphores(&device, &[], &[], &[])
                    .expect("flush")
                    .is_some();
                (flushed, rec.pending_dr_post_barrier)
            };
            assert!(flushed);
            assert_eq!(
                take_recorded_barrier_count(),
                1,
                "flush_with_semaphores must emit the pending DR inter-pass barrier before submit"
            );
            assert!(!still_pending);
        }

        // 3. On devices supporting Vulkan 1.3 dynamic rendering, flushing an open
        //    dynamic rendering pass emits the inter-pass barrier before submit.
        if device.dynamic_rendering_supported() {
            let (pipeline, _program) = triangle_pipeline(&device);
            let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
            pipeline.set_render_targets(&[Some(&rt)], None);
            device.flush_and_wait().expect("drain setup");

            pipeline.draw(3, 1, 0, 0);
            let (is_dr_pass, flushed, still_pending) = {
                let mut rec = device.recorder();
                let is_dr_pass = rec
                    .active_render_pass
                    .as_ref()
                    .is_some_and(|rp| rp.base.render_pass == vk::RenderPass::null());
                let _ = take_recorded_barrier_count();
                let flushed = rec
                    .flush_with_semaphores(&device, &[], &[], &[])
                    .expect("flush open DR pass")
                    .is_some();
                (is_dr_pass, flushed, rec.pending_dr_post_barrier)
            };
            assert!(is_dr_pass, "expected active dynamic rendering pass");
            assert!(flushed);
            assert!(
                take_recorded_barrier_count() >= 1,
                "flushing an open dynamic rendering pass must emit an inter-pass barrier before submit"
            );
            assert!(!still_pending);
        }
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn persistent_set_allocation_skips_chunk_retire_when_evicted_sets_inflate_allocated_count() {
        use super::PersistentSetKind::Ssbos;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let counts = [(vk::DescriptorType::STORAGE_BUFFER, 2)];
        let layout_a = set_layout(
            &device,
            &counts,
            vk::DescriptorSetLayoutCreateFlags::empty(),
        );
        let layout_b = set_layout(
            &device,
            &counts,
            vk::DescriptorSetLayoutCreateFlags::empty(),
        );
        let mut rec = device.recorder();
        rec.ensure_recording(&device).expect("command buffer");
        rec.retire_persistent_pools(Ssbos);
        let orig_max = rec.persistent_sets(Ssbos).max_sets;
        rec.persistent_sets_mut(Ssbos).max_sets = 4;

        // Allocate 4 sets on `layout_a` (hitting `allocated_count == max_sets`),
        // then evict 2 of them into `free_sets[layout_a]` so `live_sets == 2 < 4`
        // while `allocated_count == 4 >= max_sets`.
        for hash in 0..4u64 {
            let (set, pool_gen) = rec
                .allocate_persistent_descriptor_set(&device, Ssbos, layout_a, 2, &counts)
                .expect("set a");
            rec.insert_persistent_set(Ssbos, (layout_a, hash, 0), set, pool_gen);
        }
        let sub_id = rec.current_submission_id();
        for hash in 0..2u64 {
            let key = (layout_a, hash, 0);
            if let Some(entry) = rec.persistent_sets_mut(Ssbos).sets.remove(&key) {
                rec.persistent_sets_mut(Ssbos)
                    .free_sets
                    .entry(layout_a)
                    .or_default()
                    .push_back((sub_id, entry.set, entry.pool_gen));
            }
        }
        assert_eq!(rec.persistent_sets(Ssbos).allocated_count, 4);
        assert_eq!(rec.persistent_sets(Ssbos).sets.len(), 2);
        let retired_before = rec.persistent_retired_pools.len();

        // Allocating for `layout_b` (no free sets for `layout_b`) must NOT retire
        // the pool while `live_sets < max_sets` and pool headroom exists.
        let (set_b, gen_b) = rec
            .allocate_persistent_descriptor_set(&device, Ssbos, layout_b, 2, &counts)
            .expect("set b");
        rec.insert_persistent_set(Ssbos, (layout_b, 10, 0), set_b, gen_b);
        assert_eq!(rec.persistent_retired_pools.len(), retired_before);
        assert_eq!(rec.persistent_sets(Ssbos).pools.len(), 1);
        assert!(rec.get_persistent_set(Ssbos, (layout_a, 2, 0)).is_some());
        assert!(rec.get_persistent_set(Ssbos, (layout_a, 3, 0)).is_some());
        assert_eq!(
            rec.get_persistent_set(Ssbos, (layout_b, 10, 0)),
            Some(set_b)
        );

        rec.persistent_sets_mut(Ssbos).max_sets = orig_max;
        rec.retire_persistent_pools(Ssbos);
        rec.flush_and_wait(&device).expect("drain");
        drop(rec);
        destroy_set_layouts(&device, &[layout_a, layout_b]);
    }

    #[test]
    fn discrete_non_readback_strict_deferral_uses_tighter_limits_than_integrated() {
        use super::{STRICT_DEFER_MAX_COMMANDS_DISCRETE, STRICT_DEFER_MAX_TIME_DISCRETE};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        device.flush_and_wait().expect("drain setup");

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                return;
            };
            let mut rec = device.recorder();
            rec.ensure_recording(&device).expect("open slot");

            rec.early_kick_enabled = Some(true);
            rec.early_kick_integrated = false;
            assert!(rec.try_defer_strict_flush(&device));
            let discrete = rec.strict_flush_pending.expect("discrete deferred");
            assert_eq!(discrete.max_cmds, STRICT_DEFER_MAX_COMMANDS_DISCRETE);
            assert_eq!(discrete.max_time, STRICT_DEFER_MAX_TIME_DISCRETE);
            rec.clear_strict_deferral(&device);

            rec.early_kick_enabled = Some(true);
            rec.early_kick_integrated = true;
            assert!(rec.try_defer_strict_flush(&device));
            let integrated = rec.strict_flush_pending.expect("integrated deferred");
            assert_eq!(integrated.max_cmds, STRICT_DEFER_MAX_COMMANDS);
            assert_eq!(integrated.max_time, STRICT_DEFER_MAX_TIME);
            rec.clear_strict_deferral(&device);
        }
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn take_pending_post_barriers_clears_unsynced_graphics_writes_only_on_dr_inter_pass() {
        use ryujinx_graphics_gal::Pipeline;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        // 1. Legacy `VkRenderPass` (`pending_dr_post_barrier == false`) or calling
        //    `take_pending_post_barriers(false, _)` MUST preserve `gfx_shader_writes_unsynced`.
        {
            let mut rec = device.recorder();
            rec.note_graphics_shader_writes();
            rec.pending_dr_post_barrier = true;
            let _ = rec.take_pending_post_barriers(false, device.transform_feedback_supported());
            assert!(
                rec.has_unsynced_graphics_writes(),
                "include_dr_inter_pass=false must preserve gfx_shader_writes_unsynced"
            );
            assert!(rec.pending_dr_post_barrier);

            rec.pending_dr_post_barrier = false;
            let _ = rec.take_pending_post_barriers(true, device.transform_feedback_supported());
            let still_unsynced = rec.has_unsynced_graphics_writes();
            drop(rec);
            assert!(
                still_unsynced,
                "legacy render pass without pending_dr_post_barrier must preserve gfx_shader_writes_unsynced"
            );
        }

        // 2. Dynamic rendering (`include_dr_inter_pass=true && pending_dr_post_barrier=true`)
        //    emits the full DR inter-pass barrier (including COMPUTE_SHADER | TRANSFER +
        //    TRANSFER_READ | TRANSFER_WRITE) AND clears `gfx_shader_writes_unsynced`.
        {
            let mut rec = device.recorder();
            rec.note_graphics_shader_writes();
            rec.pending_dr_post_barrier = true;
            let (src_stages, dst_stages, _, dst_access, _, _) =
                rec.take_pending_post_barriers(true, device.transform_feedback_supported());
            assert!(!rec.pending_dr_post_barrier);
            assert!(
                !rec.has_unsynced_graphics_writes(),
                "DR inter-pass barrier must clear gfx_shader_writes_unsynced"
            );
            drop(rec);
            assert!(src_stages.contains(
                vk::PipelineStageFlags::ALL_GRAPHICS
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
            ));
            assert!(dst_stages.contains(
                vk::PipelineStageFlags::ALL_GRAPHICS
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::DRAW_INDIRECT
            ));
            assert!(
                dst_access
                    .contains(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
            );
        }

        // 3. In-pass non-readback strict sync sets `allow_mid_pass_split: false` +
        //    `is_strict_sync: true`, does not shatter the pass mid-pass, and flushes
        //    cleanly on natural pass end.
        let (pipeline, _program) = triangle_pipeline(&device);
        let rt_a = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt_a");
        let rt_b = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt_b");
        pipeline.set_render_targets(&[Some(&rt_a)], None);
        device.flush_and_wait().expect("drain setup");
        {
            let Some(_gate) = GpuGate::submit(&device) else {
                device.flush_and_wait().expect("drain");
                return;
            };
            pipeline.draw(3, 1, 0, 0);
            let sub_in_pass = {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert!(!rec.active_slot_awaits_readback());
                assert!(rec.try_defer_strict_flush(&device));
                let sync = rec
                    .strict_flush_pending
                    .expect("in-pass non-readback strict sync deferred");
                assert!(!sync.allow_mid_pass_split);
                assert!(sync.is_strict_sync);
                rec.current_submission_id()
            };
            // Switching targets (natural pass end) flushes cleanly.
            pipeline.set_render_targets(&[Some(&rt_b)], None);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(device.current_submission_id_fast(), sub_in_pass + 1);
            assert!(!device.strict_flush_pending_fast());
        }
        device.flush_and_wait().expect("drain");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn ring_pressure_defers_micro_cbs_and_early_kick_stall_gates_on_queue_depth() {
        use super::{
            EARLY_KICK_MAX_QUEUED, EARLY_KICK_STALL_BUSY_MIN_CMDS, EARLY_KICK_STALL_MIN_CMDS,
            MAX_COMMAND_BUFFERS,
        };
        use ryujinx_graphics_gal::Pipeline;
        use std::time::Duration;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        assert_eq!(device.recorder().slots.len(), MAX_COMMAND_BUFFERS);
        assert_eq!(MAX_COMMAND_BUFFERS, 64);

        let (pipeline, _program) = triangle_pipeline(&device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        pipeline.set_render_targets(&[Some(&rt)], None);
        device.flush_and_wait().expect("drain setup");

        // Record a recent guest readback stall with zero live waiters.
        device.note_guest_sync_waiter(1);
        device.note_guest_sync_waiter(-1);
        assert_eq!(device.waiting_sync_threads_fast(), 0);
        assert!(device.had_recent_guest_readback_stall());

        {
            let Some(_gate) = GpuGate::submit(&device) else {
                eprintln!("skipping: no timeline semaphores");
                device.flush_and_wait().expect("drain");
                return;
            };

            // Bring in-flight queue depth to 2 (< EARLY_KICK_MAX_QUEUED / 2 == 3).
            {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("slot");
                rec.flush(&device).expect("flush");
                assert_eq!(rec.queued.len(), 2);
            }

            // 1. With queued < EARLY_KICK_MAX_QUEUED / 2 and recent stall, discrete
            //    early_kick fires at EARLY_KICK_STALL_MIN_CMDS (64).
            std::thread::sleep(Duration::from_millis(2));
            {
                let mut rec = device.recorder();
                rec.early_kick_enabled = Some(true);
                rec.early_kick_integrated = false;
                let has_rp = rec.has_active_render_pass();
                let queued_len = rec.queued.len();
                let kicked = rec.early_kick(&device, EARLY_KICK_STALL_MIN_CMDS);
                drop(rec);
                assert!(!has_rp);
                assert!(queued_len < EARLY_KICK_MAX_QUEUED / 2);
                assert!(kicked);
            }

            // 2. Sticky `had_recent_guest_readback_stall()` must NOT disable mid-pass
            //    readback strict deferral when no live guest thread is waiting.
            pipeline.draw(3, 1, 0, 0);
            {
                let mut rec = device.recorder();
                assert!(rec.has_active_render_pass());
                assert_eq!(rec.queued.len(), 2);
                rec.note_direct_readback(&device, 901);
                assert!(
                    rec.try_defer_strict_flush(&device),
                    "sticky recent readback stall without a live waiter must not block mid-pass deferral"
                );
                rec.clear_strict_deferral(&device);
                rec.flush(&device).expect("flush to depth 3");
                assert_eq!(rec.queued.len(), EARLY_KICK_MAX_QUEUED / 2);
            }

            // 3. Once queued >= EARLY_KICK_MAX_QUEUED / 2, discrete stall early_kick
            //    gates up from 64 to EARLY_KICK_STALL_BUSY_MIN_CMDS (128).
            std::thread::sleep(Duration::from_millis(2));
            {
                let mut rec = device.recorder();
                rec.early_kick_enabled = Some(true);
                rec.early_kick_integrated = false;
                let has_rp = rec.has_active_render_pass();
                let kicked_low = rec.early_kick(&device, EARLY_KICK_STALL_MIN_CMDS);
                let kicked_busy = rec.early_kick(&device, EARLY_KICK_STALL_BUSY_MIN_CMDS);
                drop(rec);
                assert!(!has_rp);
                assert!(!kicked_low);
                assert!(kicked_busy);
            }

            // 4. Fill queue to half the 64-slot ring (`in_flight == 32`, zero wait[ring])
            //    and verify the ring-pressure deferral guard coalesces outside-pass
            //    readback micro-CBs while still yielding to cmd cap, live waiters,
            //    and urgent syncs.
            {
                let mut rec = device.recorder();
                while rec.queued.len() < rec.slots.len() / 2 {
                    rec.ensure_recording(&device).expect("slot");
                    rec.flush(&device).expect("flush");
                }
                assert_eq!(rec.queued.len(), MAX_COMMAND_BUFFERS / 2);

                rec.ensure_recording(&device).expect("active slot");
                let idx = rec.active_slot.expect("active");
                rec.slots[idx].cmd_count = 1;
                rec.note_direct_readback(&device, 902);
                assert!(!rec.has_active_render_pass());
                assert!(rec.active_slot_awaits_readback());

                assert!(
                    rec.try_defer_strict_flush(&device),
                    "ring-pressure guard must coalesce micro-CBs when in_flight >= slots/2"
                );
                let sub_before = rec.current_submission_id();
                rec.flush_strict_sync_before_compute(&device);
                assert_eq!(
                    rec.current_submission_id(),
                    sub_before,
                    "flush_strict_sync_before_compute must keep coalescing micro-CBs under ring pressure"
                );

                // Once cmd_count reaches READBACK_DEFER_MAX_COMMANDS, deferral stops.
                rec.slots[idx].cmd_count = READBACK_DEFER_MAX_COMMANDS;
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "reaching READBACK_DEFER_MAX_COMMANDS must stop ring-pressure deferral"
                );

                // Live guest waiter overrides ring-pressure deferral immediately.
                rec.slots[idx].cmd_count = 1;
                rec.clear_strict_deferral(&device);
                device.note_guest_sync_waiter(1);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "live guest waiter must override ring-pressure deferral"
                );
                device.note_guest_sync_waiter(-1);

                // Urgent sync overrides ring-pressure deferral immediately.
                let cur_sub = rec.current_submission_id();
                device.request_urgent_sync_flush(cur_sub);
                assert!(
                    !rec.try_defer_strict_flush(&device),
                    "urgent sync must override ring-pressure deferral"
                );
                device.clear_urgent_sync_sub_up_to(cur_sub);
                rec.clear_strict_deferral(&device);
            }
        }
        device.flush_and_wait().expect("drain");
    }
}
