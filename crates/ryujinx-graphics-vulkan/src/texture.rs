// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A persistent Vulkan texture resource (the basis of the GAL `Texture`).
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.TextureStorage` + `TextureView`:
//! owns a reference-counted device-local image with its real GAL-mapped
//! `vk::Format` and supported `vk::ImageUsageFlags`, persistent cached
//! `sampled_view` and `attachment_view` handles (avoiding per-draw view
//! creation), and `GENERAL` layout tracking. Dropping a texture invalidates any
//! cached framebuffers referencing its attachment view and defers Vulkan
//! resource destruction until in-flight GPU submissions retire.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use ryujinx_graphics_gal::{
    DepthStencilMode, Format, Rectangle, SwizzleComponent, Target, TextureCreateInfo,
    TextureHostCaps,
};

use crate::VulkanError;
use crate::cb_pool::{DeferredResource, ImageUseCell, UploadImage};
use crate::device::VulkanDevice;
use crate::format_table::{
    gal_to_vk_format, select_image_format_and_usage, vk_format_aligned_image_byte_size,
    vk_format_block_info, vk_format_image_byte_size, vk_format_is_compressed, vk_format_is_integer,
    vk_format_usual_view_formats,
};
use crate::sparse_image::{SparseImageState, SparseLayout, SparseRegion};

/// Layer, level and rectangle of a part of a texture, as the frontend passes them.
type TextureRegion = (i32, i32, Rectangle<i32>);

/// What an image with sparse memory has in addition.
struct SparseBacking {
    state: Arc<parking_lot::Mutex<SparseImageState>>,
    /// Regions that could not be uploaded since the last
    /// [`ryujinx_graphics_gal::Texture::take_failed_sparse_regions`].
    failed_regions: parking_lot::Mutex<Vec<TextureRegion>>,
}

type BlitScratchEntry = (u32, u32, vk::Format, vk::Image, crate::memory::Allocation);

/// Exact `vkCreateImageView` parameters identifying one view of an image.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ImageViewKey {
    view_type: vk::ImageViewType,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    swizzle: [vk::ComponentSwizzle; 4],
    base_level: u32,
    levels: u32,
    base_layer: u32,
    layers: u32,
    usage: vk::ImageUsageFlags,
}

impl ImageViewKey {
    #[allow(clippy::too_many_arguments)]
    const fn new(
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: vk::ComponentMapping,
        base_level: u32,
        levels: u32,
        base_layer: u32,
        layers: u32,
        usage: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            view_type,
            format,
            aspect,
            swizzle: [swizzle.r, swizzle.g, swizzle.b, swizzle.a],
            base_level,
            levels,
            base_layer,
            layers,
            usage,
        }
    }

    fn create(
        &self,
        device: &VulkanDevice,
        image: vk::Image,
    ) -> Result<vk::ImageView, VulkanError> {
        let [r, g, b, a] = self.swizzle;
        device.create_image_view(
            image,
            self.view_type,
            self.format,
            self.aspect,
            vk::ComponentMapping { r, g, b, a },
            self.base_level,
            self.levels,
            self.base_layer,
            self.layers,
            self.usage,
        )
    }
}

/// Views cached per image before further ones fall back to being owned (and
/// destroyed) by the texture that created them.
const MAX_CACHED_VIEWS: usize = 256;

/// Shared ownership of a backing `VkImage` + allocation so child texture views
/// (`create_view`) keep the underlying image alive even if the parent drops.
struct ImageBacking {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    image_vk_format: vk::Format,
    allocation: Option<crate::memory::Allocation>,
    sparse: Option<SparseBacking>,
    /// Formats that views of `image` can have, or empty for all compatible ones.
    allowed_view_formats: &'static [vk::Format],
    /// Whether `image` was created without `STORAGE` usage only because nothing had
    /// bound it as a storage image yet.
    omits_storage: bool,
    /// Cached scratch image for format-reinterpreted source views
    /// (`image_vk_format != view.vk_format`) in `copy_to_region`, because
    /// `vkCmdBlitImage` uses the backing `VkImage` format rather than the
    /// `VkImageView` format (e.g. `A2B10G10R10_UNORM` view over a
    /// `B10G11R11_UFLOAT` backing image).
    src_blit_scratch: Mutex<Option<BlitScratchEntry>>,
    /// Cached scratch image for format-reinterpreted destination views
    /// (`image_vk_format != view.vk_format`) in `copy_to_region` (e.g. `UNORM`
    /// over `SRGB` or `A2B10G10R10_UNORM` over `B10G11R11_UFLOAT`).
    dst_blit_scratch: Mutex<Option<BlitScratchEntry>>,
    /// Every distinct view created over `image`, kept until the image itself is
    /// destroyed. The frontend drops and recreates identical views constantly
    /// (sRGB/UNORM or 2D/array aliases of one texture, per-blit subresource
    /// views); a fresh `VkImageView` each time would evict every descriptor set
    /// and framebuffer referencing the old one.
    views: parking_lot::Mutex<Vec<(ImageViewKey, vk::ImageView)>>,
    /// Highest submission id that referenced this backing image, enabling
    /// synchronous VRAM reclamation on `Drop` once retired. 0 until something uses it.
    last_used_submission: Arc<std::sync::atomic::AtomicU64>,
    /// The submission that was being recorded when the image was created.
    created_submission: u64,
    /// Set once any view of this backing is placed into a persistent bindless
    /// descriptor array (`VulkanTextureArray` / `VulkanImageArray`).
    in_descriptor_array: std::sync::atomic::AtomicBool,
    /// Set once the image or a view of it is given to code outside this module.
    /// Draws and dispatches do not update `last_used_submission`, and cached
    /// descriptor sets, framebuffers and bound state are keyed by the raw handles,
    /// so only [`VulkanDevice::defer_drop`] can retire them.
    handed_out: std::sync::atomic::AtomicBool,
}

impl ImageBacking {
    /// Record that this backing image was referenced by submission `sub_id`.
    #[inline]
    fn note_used(&self, sub_id: u64) {
        self.last_used_submission
            .fetch_max(sub_id, std::sync::atomic::Ordering::Release);
    }

    /// Mark this backing image as referenced by a persistent bindless descriptor array.
    #[inline]
    fn mark_in_descriptor_array(&self) {
        self.in_descriptor_array
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Mark the image or a view of it as given to code outside this module.
    #[inline]
    fn mark_handed_out(&self) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        // Set for every draw, so avoid writing to the shared cache line again.
        // Release/Acquire pairs with `can_destroy_now()` so a drop on another
        // thread always observes the hand-out and defers through `recorder`.
        if !self.handed_out.load(Acquire) {
            self.handed_out.store(true, Release);
        }
    }

    /// Whether every submission recorded by this module that uses the image, or its
    /// blit scratch images, has finished, along with the one it was created during.
    fn transfers_retired(&self) -> bool {
        self.last_used_submission
            .load(std::sync::atomic::Ordering::Acquire)
            .max(self.created_submission)
            <= self.device.retired_submission_id_fast()
    }

    /// Whether no GPU work, descriptor or cache can still refer to the image or its
    /// views, so that they can be destroyed without [`VulkanDevice::defer_drop`].
    fn can_destroy_now(&self) -> bool {
        !self
            .in_descriptor_array
            .load(std::sync::atomic::Ordering::Acquire)
            && !self.handed_out.load(std::sync::atomic::Ordering::Acquire)
            && self.transfers_retired()
    }

    /// Whether `fmt` is a valid format for views of this image, if compatible with it.
    fn allows_view_format(&self, fmt: vk::Format) -> bool {
        self.allowed_view_formats.is_empty() || self.allowed_view_formats.contains(&fmt)
    }

    /// Return the cached view matching `key`, creating it on first use.
    #[allow(clippy::significant_drop_tightening)]
    fn acquire_view(&self, key: ImageViewKey) -> Result<vk::ImageView, VulkanError> {
        let mut views = self.views.lock();
        if let Some(&(_, view)) = views.iter().find(|(k, _)| *k == key) {
            return Ok(view);
        }
        let view = key.create(&self.device, self.image)?;
        if views.len() < MAX_CACHED_VIEWS {
            views.push((key, view));
        }
        Ok(view)
    }

    /// Whether `view` lives as long as this image rather than a single texture.
    fn owns_view(&self, view: vk::ImageView) -> bool {
        self.views.lock().iter().any(|&(_, v)| v == view)
    }

    fn get_or_alloc_blit_scratch(
        &self,
        is_dst: bool,
        w: u32,
        h: u32,
        fmt: vk::Format,
    ) -> Option<vk::Image> {
        let slot = if is_dst {
            &self.dst_blit_scratch
        } else {
            &self.src_blit_scratch
        };
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let needs_alloc = guard
            .as_ref()
            .is_none_or(|(ew, eh, ef, _, _)| *ew != w || *eh != h || *ef != fmt);
        if needs_alloc {
            if let Some((_, _, _, img, alloc)) = guard.take() {
                defer_image_drop(&self.device, img, Some(alloc));
            }
            if let Ok((img, alloc)) = self.device.create_image_2d(
                w,
                h,
                1,
                vk::ImageType::TYPE_2D,
                fmt,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            ) {
                let _ = self.device.transition_image_to_general(
                    img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageAspectFlags::COLOR,
                    1,
                    1,
                );
                *guard = Some((w, h, fmt, img, alloc));
            }
        }
        guard.as_ref().map(|(_, _, _, img, _)| *img)
    }
}

impl Drop for ImageBacking {
    fn drop(&mut self) {
        let destroy_now = self.can_destroy_now();
        // Views go first: an image must outlive every view of it.
        for (_, view) in std::mem::take(self.views.get_mut()) {
            if destroy_now {
                self.device.destroy_retired_image_view(view);
            } else {
                self.device.invalidate_view_framebuffers(view);
                self.device.defer_drop(DeferredResource::ImageView(view), 0);
            }
        }
        // Only transfers of this module use the scratch images.
        let scratch_retired = self.transfers_retired();
        for slot in [&self.src_blit_scratch, &self.dst_blit_scratch] {
            let scratch = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some((_, _, _, img, alloc)) = scratch {
                if scratch_retired {
                    self.device.destroy_retired_image_alloc(img, alloc);
                } else {
                    defer_image_drop(&self.device, img, Some(alloc));
                }
            }
        }
        if self.image == vk::Image::null() {
            return;
        }
        if let Some(sparse) = self.sparse.take() {
            let memory = sparse.state.lock().retire();
            if destroy_now && self.device.is_sparse_bind_done(memory.last_bind) {
                self.device.destroy_retired_sparse_image(self.image, memory);
            } else {
                self.device.defer_drop(
                    DeferredResource::SparseImage(self.image, memory.slabs, memory.last_bind),
                    memory.bytes,
                );
            }
            return;
        }
        match self.allocation.take() {
            Some(allocation) if destroy_now => {
                self.device
                    .destroy_retired_image_alloc(self.image, allocation);
            }
            allocation => defer_image_drop(&self.device, self.image, allocation),
        }
    }
}

/// Destroy `image` and free its memory once the GPU is done with them. All of the memory
/// counts toward the submission that [`VulkanDevice::defer_drop`] makes to free it sooner,
/// including mip levels, depth slices, layers and samples.
fn defer_image_drop(
    device: &VulkanDevice,
    image: vk::Image,
    allocation: Option<crate::memory::Allocation>,
) {
    let byte_weight = allocation
        .as_ref()
        .map_or(0, crate::memory::Allocation::size);
    device.defer_drop(DeferredResource::Image(image, allocation), byte_weight);
}

/// Stamps a texture with the current submission when dropped, after an operation that
/// recorded GPU work on it. Recording can submit part of the work, and the operation
/// can fail halfway, so the stamp is made last and on every path.
struct UseStamp<'a>(&'a VulkanTexture);

impl Drop for UseStamp<'_> {
    fn drop(&mut self) {
        self.0.note_used(self.0.device.current_submission_id_fast());
    }
}

/// A Vulkan texture (2D/array/cube/depth-stencil image or buffer texture).
pub struct VulkanTexture {
    device: Arc<VulkanDevice>,
    /// Shared backing image (`None` for buffer textures).
    backing: Option<Arc<ImageBacking>>,
    image: vk::Image,
    /// Persistent view used when sampling.
    sampled_view: vk::ImageView,
    /// Persistent identity-swizzle view used as a color or depth-stencil
    /// framebuffer attachment (may equal `sampled_view` when swizzle/aspect/usage match).
    attachment_view: vk::ImageView,
    /// Whether `attachment_view` is a distinct handle from `sampled_view`.
    distinct_attachment_view: bool,
    /// Whether `sampled_view` already has identity swizzle and `STORAGE` usage
    /// (allowing direct use as a storage image descriptor).
    sampled_view_is_storage: bool,
    /// Lazily created identity-swizzle `SAMPLED | STORAGE` view for `set_image` /
    /// `ImageArray` bindings when `sampled_view` carries a non-identity swizzle
    /// or lacks `STORAGE` usage (`VUID-VkDescriptorImageInfo-imageView-00343`).
    storage_identity_view: OnceLock<vk::ImageView>,
    /// Lazily created non-sRGB `UNORM` 2D identity-swizzle view for swapchain
    /// presentation when `vk_format` is sRGB (prevents `x^2.2` double-linearization
    /// when blitting sRGB-encoded guest framebuffers to a `UNORM` swapchain).
    present_unorm_view: OnceLock<vk::ImageView>,
    /// Usage flags the backing `VkImage` was created with (mirrors C# `TextureStorage.UsageFlags`).
    image_usage: vk::ImageUsageFlags,
    /// View type of `sampled_view` (used when lazily creating `storage_identity_view`).
    view_type: vk::ImageViewType,
    /// Whether the backing `VkImage` was created with `VK_IMAGE_TYPE_3D`.
    ///
    /// Vulkan transfer/barrier commands (`vkCmdCopyImage`, `vkCmdBlitImage`,
    /// `vkCmdCopyBufferToImage`, `vkCmdCopyImageToBuffer`, `VkImageMemoryBarrier`)
    /// always require `base_array_layer = 0, layer_count = 1` on `TYPE_3D` images
    /// and address slices through `offset.z` / `extent.depth`, even when accessed
    /// through a 2D slice view (`depth == 1, base_layer == z`).
    is_3d_image: bool,
    width: u32,
    height: u32,
    depth: u32,
    base_level: u32,
    base_layer: u32,
    levels: u32,
    layers: u32,
    vk_format: vk::Format,
    gal_format: Format,
    /// Guest-requested sample count (`1`, `2`, `4`, `8`, `16`, ...).
    requested_samples: u32,
    samples: vk::SampleCountFlags,
    /// The image's current layout, updated by uploads/downloads/draws.
    layout: ImageLayoutCell,
    /// The renderer's buffer registry (for `copy_to_buffer` and `set_storage`).
    buffers: Option<Arc<crate::buffer::BufferRegistry>>,
    /// The image's full aspect mask (`COLOR`, `DEPTH`, `STENCIL`, or `DEPTH | STENCIL`).
    aspect: vk::ImageAspectFlags,
    /// For a **buffer texture** (no image): the texel format its `VkBufferView`
    /// is created with, and the current `(view, vk_buffer, offset, range, handle, is_cached)`
    /// cache (`set_storage` points it at a buffer). `texel_format` is `UNDEFINED`
    /// for ordinary image textures. When `is_cached` is `true`, `view` is owned
    /// by `VulkanDevice`'s buffer-view cache and retired when `vk_buffer` drops.
    texel_format: vk::Format,
    buffer_view: Mutex<(
        vk::BufferView,
        vk::Buffer,
        u64,
        u64,
        ryujinx_graphics_gal::BufferHandle,
        bool,
    )>,
}

/// Compatibility bridge for Wave 6 Pillar 3 (Persistent Optimal Image Layouts).
///
/// While `false`, newly created textures eagerly transition to `GENERAL` and
/// full-image uploads/clears land in `GENERAL` so existing callers that still
/// write `GENERAL` into descriptors stay valid. Once `pipeline.rs` emits
/// pre-draw/pre-compute layout transitions and writes [`ImageLayoutCell::get`]
/// into `DescriptorImageInfo`, flipping this constant to `true` activates
/// zero-barrier `UNDEFINED` creation and persistent optimal layouts.
pub(crate) const PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE: bool = true;

/// Shared mutable layout and persistent-optimal metadata for one backing
/// `VkImage`.
#[derive(Debug)]
struct ImageLayoutState {
    layout: AtomicU32,
    pinned_general_refs: AtomicU32,
    /// See [`ImageLayoutCell::is_sampled_after_rt`].
    sampled_after_rt: AtomicBool,
    backing_levels: u32,
    backing_layers: u32,
}

/// Global monotonic counter bumped whenever any [`ImageLayoutCell`] changes its
/// tracked layout, allowing `InlineTextureEntry` to cache `(layout_gen, layout)`
/// without per-texture `Arc<AtomicU32>` loads while no layout changed.
static IMAGE_LAYOUT_CHANGE_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic generation bumped whenever any [`ImageLayoutCell`] changes layout.
#[inline]
#[must_use]
pub(crate) fn image_layout_change_gen() -> u64 {
    IMAGE_LAYOUT_CHANGE_GEN.load(Ordering::Acquire)
}

/// Tracked layout of an image, shared by all textures viewing it.
#[derive(Clone, Debug)]
pub(crate) struct ImageLayoutCell(Arc<ImageLayoutState>);

impl ImageLayoutCell {
    fn new(layout: vk::ImageLayout) -> Self {
        Self::new_with_backing(layout, 1, 1, false)
    }

    /// Create a layout cell tracking a backing image with `(backing_levels,
    /// backing_layers)` subresources and an optional initial `GENERAL` pin.
    #[must_use]
    pub(crate) fn new_with_backing(
        initial: vk::ImageLayout,
        backing_levels: u32,
        backing_layers: u32,
        pin_general: bool,
    ) -> Self {
        Self(Arc::new(ImageLayoutState {
            layout: AtomicU32::new(Self::to_bits(initial)),
            pinned_general_refs: AtomicU32::new(u32::from(pin_general)),
            sampled_after_rt: AtomicBool::new(false),
            backing_levels: backing_levels.max(1),
            backing_layers: backing_layers.max(1),
        }))
    }

    const fn to_bits(layout: vk::ImageLayout) -> u32 {
        u32::from_ne_bytes(layout.as_raw().to_ne_bytes())
    }

    /// The current layout.
    #[inline]
    #[must_use]
    pub(crate) fn get(&self) -> vk::ImageLayout {
        let bits = self.0.layout.load(Ordering::Acquire);
        vk::ImageLayout::from_raw(i32::from_ne_bytes(bits.to_ne_bytes()))
    }

    /// Overwrite the current layout.
    #[inline]
    pub(crate) fn set(&self, layout: vk::ImageLayout) {
        let bits = Self::to_bits(layout);
        if self.0.layout.swap(bits, Ordering::AcqRel) != bits {
            IMAGE_LAYOUT_CHANGE_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// Whether both cells track the same image.
    #[inline]
    #[must_use]
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether this backing image is pinned to `GENERAL` (since its creation, see
    /// [`should_pin_general_image`], or while it is live in a bindless
    /// [`crate::VulkanImageArray`]).
    #[inline]
    #[must_use]
    pub(crate) fn is_pinned_general(&self) -> bool {
        self.0.pinned_general_refs.load(Ordering::Acquire) > 0
    }

    /// Increment the `GENERAL` layout pin reference count.
    #[inline]
    pub(crate) fn pin_general(&self) {
        self.0.pinned_general_refs.fetch_add(1, Ordering::AcqRel);
    }

    /// Saturating decrement of the `GENERAL` layout pin reference count.
    #[inline]
    pub(crate) fn unpin_general(&self) {
        let mut cur = self.0.pinned_general_refs.load(Ordering::Acquire);
        while cur > 0 {
            match self.0.pinned_general_refs.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Current `GENERAL` pin reference count (for diagnostics and tests).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn pinned_general_ref_count(&self) -> u32 {
        self.0.pinned_general_refs.load(Ordering::Acquire)
    }

    /// Whether sampling this image after rendering to it ever had to split a render
    /// pass. If so, it is worth transitioning before the next pass starts.
    #[inline]
    #[must_use]
    pub(crate) fn is_sampled_after_rt(&self) -> bool {
        self.0.sampled_after_rt.load(Ordering::Relaxed)
    }

    /// Remember that sampling this image after rendering to it split a render pass.
    #[inline]
    pub(crate) fn mark_sampled_after_rt(&self) {
        self.0.sampled_after_rt.store(true, Ordering::Relaxed);
    }

    /// Preferred layout when sampling this image (`GENERAL` if pinned, else
    /// `SHADER_READ_ONLY_OPTIMAL`).
    #[inline]
    #[must_use]
    pub(crate) fn preferred_sampled_layout(&self) -> vk::ImageLayout {
        if self.is_pinned_general() {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        }
    }

    /// Preferred layout when binding this image as a render-pass / dynamic-rendering
    /// attachment (`GENERAL` if pinned, else `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`
    /// for depth/stencil aspects, else `COLOR_ATTACHMENT_OPTIMAL`).
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn preferred_attachment_layout(
        &self,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageLayout {
        if self.is_pinned_general() {
            vk::ImageLayout::GENERAL
        } else if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        }
    }

    /// Full `(backing_levels, backing_layers)` subresource counts of the
    /// backing `VkImage` (`backing_layers == 1` for 3D images).
    #[inline]
    #[must_use]
    pub(crate) fn backing_subresource_counts(&self) -> (u32, u32) {
        (self.0.backing_levels, self.0.backing_layers)
    }
}

impl PartialEq for ImageLayoutCell {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.is_same(other)
    }
}

impl Eq for ImageLayoutCell {}

/// Policy helper for [`intel_force_pin_r11g11b10`]:
///
/// - `RYUJINX_VK_INTEL_PIN_R11G11B10=1` / `true`: pin all `B10G11R11_UFLOAT_PACK32`
///   images to `GENERAL` on Intel GPUs on any OS.
/// - `RYUJINX_VK_INTEL_PIN_R11G11B10=0` / `false`: only pin mutable/storage ones.
/// - Default: enabled on Intel Windows (`cfg!(target_os = "windows")`), where Intel
///   Gen12 `igvk64.dll` `CCS_E` compression corrupts non-mutable HDR scene buffers
///   (e.g. `Donkey Kong Bananza` Ingot Isle 3D world rendering solid black behind
///   the HUD unless `B10G11R11_UFLOAT_PACK32` is pinned to `GENERAL`).
pub(crate) fn intel_force_pin_r11g11b10_for(requested: Option<&std::ffi::OsStr>) -> bool {
    match requested.and_then(std::ffi::OsStr::to_str) {
        Some("1" | "true") => true,
        Some("0" | "false") => false,
        _ => cfg!(target_os = "windows"),
    }
}

/// Whether all `B10G11R11_UFLOAT_PACK32` images are pinned to `GENERAL` on Intel GPUs.
pub(crate) fn intel_force_pin_r11g11b10() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| {
        intel_force_pin_r11g11b10_for(std::env::var_os("RYUJINX_VK_INTEL_PIN_R11G11B10").as_deref())
    })
}

/// Whether an image must start permanently pinned to `GENERAL` on this GPU.
///
/// On Intel Gen12, the `CCS_E` auxiliary surface of a `B10G11R11_UFLOAT_PACK32` image gets
/// corrupted (quadrants of NaNs) when the image is also accessed as another format or as a
/// storage image. Images that allow neither stay compressed in the optimal layouts, unless
/// `force_pin` is set.
#[inline]
pub(crate) const fn should_pin_general_image(
    is_intel: bool,
    vk_format: vk::Format,
    flags: vk::ImageCreateFlags,
    usage: vk::ImageUsageFlags,
    force_pin: bool,
) -> bool {
    is_intel
        && vk_format.as_raw() == vk::Format::B10G11R11_UFLOAT_PACK32.as_raw()
        && (force_pin
            || (flags.as_raw() & vk::ImageCreateFlags::MUTABLE_FORMAT.as_raw()) != 0
            || (usage.as_raw() & vk::ImageUsageFlags::STORAGE.as_raw()) != 0)
}

/// How the image of a texture is created, beyond its size and format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageCreation {
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    /// See [`ImageBacking::allowed_view_formats`].
    allowed_view_formats: &'static [vk::Format],
    /// See [`ImageBacking::omits_storage`].
    omits_storage: bool,
    /// See [`VulkanDevice::create_image_2d_with_hint`].
    is_sampler_hint: bool,
    /// Whether to route the image into GPU-accessible non-`DEVICE_LOCAL`
    /// system memory instead of VRAM.
    prefer_system_memory: bool,
}

impl ImageCreation {
    /// Exactly `usage` and `flags`, and views of all compatible formats.
    const fn new(usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Self {
        Self {
            usage,
            flags,
            allowed_view_formats: &[],
            omits_storage: false,
            is_sampler_hint: false,
            prefer_system_memory: false,
        }
    }

    /// Drops what keeps the GPU from losslessly compressing an uncompressed color image of
    /// `vk_format`, except for what `caps` ask for. Images that `force_pin_hdr` pins to
    /// `GENERAL` anyway, see [`should_pin_general_image`], stay as they are. `features` are
    /// the optimal tiling features of a format.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn for_compression(
        mut self,
        vk_format: vk::Format,
        is_intel: bool,
        caps: TextureHostCaps,
        limit_view_formats: bool,
        selective_storage: bool,
        force_pin_hdr: bool,
        features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
    ) -> Self {
        if is_intel && vk_format == vk::Format::B10G11R11_UFLOAT_PACK32 && force_pin_hdr {
            return self;
        }
        if selective_storage && !caps.force_storage_usage {
            self.omits_storage = self.usage.contains(vk::ImageUsageFlags::STORAGE);
            self.usage &= !vk::ImageUsageFlags::STORAGE;
        }
        if !limit_view_formats || caps.force_unrestricted_mutable {
            return self;
        }
        let formats = vk_format_usual_view_formats(vk_format);
        // `usage` can count on the features of a format that the image would lose.
        let has_features = [
            (
                vk::ImageUsageFlags::SAMPLED,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ),
            (
                vk::ImageUsageFlags::STORAGE,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
            ),
            (
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            ),
        ]
        .into_iter()
        .filter(|&(usage, _)| self.usage.contains(usage))
        .all(|(_, feature)| formats.iter().any(|&fmt| features(fmt).contains(feature)));
        if !has_features {
            return self;
        }
        if formats.len() == 1 {
            self.flags &=
                !(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
        }
        self.allowed_view_formats = formats;
        self
    }
}

/// Whether `device`'s physical device is an Intel GPU (`vendor_id == 0x8086`).
#[inline]
fn is_intel_device(device: &VulkanDevice) -> bool {
    // SAFETY: `physical_device` belongs to `instance` for the lifetime of `device`.
    let vendor_id = unsafe {
        device
            .instance()
            .get_physical_device_properties(device.physical_device())
            .vendor_id
    };
    vendor_id == 0x8086
}

/// Derive tight Vulkan pipeline stage and access masks for one side (`is_src`)
/// of an image layout transition barrier.
#[inline]
pub(crate) fn layout_stage_and_access(
    layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
    is_src: bool,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            if is_src {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::TRANSFER_READ
            },
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER,
            if is_src {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::SHADER_READ
            },
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            if is_src {
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            } else {
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            },
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            if is_src {
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            } else {
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            },
        ),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER,
            if is_src {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::SHADER_READ
            },
        ),
        _ => (
            crate::device::image_access_stages(aspect),
            if is_src {
                vk::AccessFlags::MEMORY_WRITE
            } else {
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
            },
        ),
    }
}

/// Whether `m` is an identity component swizzle (`IDENTITY` or `R/G/B/A`).
const fn is_identity_swizzle(m: vk::ComponentMapping) -> bool {
    matches!(
        m.r,
        vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::R
    ) && matches!(
        m.g,
        vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::G
    ) && matches!(
        m.b,
        vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::B
    ) && matches!(
        m.a,
        vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::A
    )
}

/// Map a GAL [`SwizzleComponent`] to its Vulkan component swizzle.
const fn swizzle_to_vk(c: SwizzleComponent) -> vk::ComponentSwizzle {
    match c {
        SwizzleComponent::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleComponent::One => vk::ComponentSwizzle::ONE,
        SwizzleComponent::Red => vk::ComponentSwizzle::R,
        SwizzleComponent::Green => vk::ComponentSwizzle::G,
        SwizzleComponent::Blue => vk::ComponentSwizzle::B,
        SwizzleComponent::Alpha => vk::ComponentSwizzle::A,
    }
}

/// Remap a single Vulkan component swizzle for 16-bit packed formats whose
/// Vulkan bit layout reverses or swaps channels relative to Maxwell's TIC
/// channel order (`R5G5B5A1`/`R5G5B5X1`/`R5G6B5` swap `R <-> B`; `A1B5G5R5`
/// and `R4G4B4A4_UNORM_PACK16` reverse `RGBA <-> ABGR`), preserving `ZERO`/`ONE`.
/// Mirrors C# `Ryujinx.Graphics.Vulkan.TextureView` (`TextureView.cs:81-98`).
const fn remap_packed16_swizzle(
    c: vk::ComponentSwizzle,
    format: Format,
    vk_format: vk::Format,
) -> vk::ComponentSwizzle {
    if matches!(
        format,
        Format::R5G5B5A1Unorm | Format::R5G5B5X1Unorm | Format::R5G6B5Unorm
    ) && matches!(
        vk_format,
        vk::Format::A1R5G5B5_UNORM_PACK16 | vk::Format::R5G6B5_UNORM_PACK16
    ) {
        match c {
            vk::ComponentSwizzle::R => vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::B => vk::ComponentSwizzle::R,
            other => other,
        }
    } else if matches!(vk_format, vk::Format::R4G4B4A4_UNORM_PACK16)
        || (matches!(format, Format::A1B5G5R5Unorm)
            && matches!(vk_format, vk::Format::R5G5B5A1_UNORM_PACK16))
    {
        match c {
            vk::ComponentSwizzle::R => vk::ComponentSwizzle::A,
            vk::ComponentSwizzle::G => vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::B => vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::A => vk::ComponentSwizzle::R,
            other => other,
        }
    } else {
        c
    }
}

/// Build the Vulkan [`vk::ComponentMapping`] for a sampled texture view,
/// applying 16-bit packed format channel remapping when needed.
const fn component_mapping_for_format(
    format: Format,
    vk_format: vk::Format,
    info: &TextureCreateInfo,
) -> vk::ComponentMapping {
    vk::ComponentMapping {
        r: remap_packed16_swizzle(swizzle_to_vk(info.swizzle_r), format, vk_format),
        g: remap_packed16_swizzle(swizzle_to_vk(info.swizzle_g), format, vk_format),
        b: remap_packed16_swizzle(swizzle_to_vk(info.swizzle_b), format, vk_format),
        a: remap_packed16_swizzle(swizzle_to_vk(info.swizzle_a), format, vk_format),
    }
}

/// Map a GAL [`Format`] to a valid texel buffer view `vk::Format`.
const fn texel_vk_format(format: Format) -> vk::Format {
    let f = gal_to_vk_format(format);
    if f.as_raw() == vk::Format::UNDEFINED.as_raw() {
        vk::Format::R8G8B8A8_UNORM
    } else {
        f
    }
}

impl VulkanTexture {
    /// Return the shared atomic tracking the highest submission id that referenced this texture.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn last_used_submission_arc(&self) -> Option<Arc<std::sync::atomic::AtomicU64>> {
        self.backing
            .as_ref()
            .map(|b| Arc::clone(&b.last_used_submission))
    }

    /// Record that this texture's backing image was referenced by submission `sub_id`.
    #[inline]
    pub(crate) fn note_used(&self, sub_id: u64) {
        if let Some(backing) = &self.backing {
            backing.note_used(sub_id);
        }
    }

    /// Mark this texture's backing image as referenced by a persistent bindless descriptor array.
    #[inline]
    pub(crate) fn mark_in_descriptor_array(&self) {
        if let Some(backing) = &self.backing {
            backing.mark_in_descriptor_array();
        }
    }

    /// Mark this texture's backing image as given to code outside this module.
    #[inline]
    fn mark_handed_out(&self) {
        if let Some(backing) = &self.backing {
            backing.mark_handed_out();
        }
    }

    /// Run `download`, which waits for its own submission, and stamp this texture with it.
    fn stamp_download<T>(
        &self,
        download: impl FnOnce() -> Result<T, VulkanError>,
    ) -> Result<T, VulkanError> {
        self.note_used(self.device.current_submission_id_fast());
        let result = download();
        if result.is_err() {
            // The copy may have been submitted without having finished.
            self.note_used(self.device.current_submission_id_fast());
        }
        result
    }

    /// Create a `width`x`height` `R8G8B8A8_UNORM` texture usable as a sampled
    /// image, storage image, render target, and transfer source/destination.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image, view, or allocation creation fails.
    pub fn new(device: Arc<VulkanDevice>, width: u32, height: u32) -> Result<Self, VulkanError> {
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        Self::create_image_texture(
            device,
            width.max(1),
            height.max(1),
            1,
            1,
            1,
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::COLOR,
            1,
            vk::SampleCountFlags::TYPE_1,
            ImageCreation::new(
                usage,
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
            ),
            vk::ComponentMapping::default(),
        )
    }

    /// Create a Vulkan texture from `info` under an explicit `persistent_optimal`
    /// mode (used by unit tests to exercise zero-barrier `UNDEFINED` creation
    /// and persistent optimal transitions while the bridge flag is `false`).
    #[cfg(test)]
    fn from_create_info_with_mode(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
        persistent_optimal: bool,
    ) -> Result<Self, VulkanError> {
        let width = u32::try_from(info.width).unwrap_or(1).max(1);
        let height = u32::try_from(info.height).unwrap_or(1).max(1);
        let levels = u32::try_from(info.levels).unwrap_or(1).max(1);
        let layers = match info.target {
            Target::Texture2DArray | Target::Texture2DMultisampleArray => {
                u32::try_from(info.depth).unwrap_or(1).max(1)
            }
            Target::Cubemap => 6,
            _ => 1,
        };
        let view_type = if layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let (vk_format, usage, aspect) =
            select_image_format_and_usage(device.instance(), device.physical_device(), info.format);
        let flags = if aspect == vk::ImageAspectFlags::COLOR {
            vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let max_dim = width.max(height);
        let max_levels = (32 - max_dim.leading_zeros()).max(1);
        Self::create_image_texture_with_mode(
            device,
            width,
            height,
            1,
            levels.min(max_levels),
            layers,
            vk::ImageType::TYPE_2D,
            view_type,
            vk_format,
            info.format,
            aspect,
            aspect,
            1,
            vk::SampleCountFlags::TYPE_1,
            ImageCreation::new(usage, flags),
            vk::ComponentMapping::default(),
            persistent_optimal,
        )
    }

    /// Create a Vulkan texture from a full GAL [`TextureCreateInfo`] (supporting
    /// real color/compressed/depth formats, mip levels, layers, swizzles, and
    /// `Target::TextureBuffer`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image/view creation fails.
    pub fn from_create_info(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
    ) -> Result<Self, VulkanError> {
        Self::from_create_info_with_hint(device, info, false)
    }

    /// Like [`Self::from_create_info`]. `is_sampler_hint` tells that the texture is
    /// created to be sampled, so render targets come first when VRAM runs low.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image/view creation fails.
    pub fn from_create_info_with_hint(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
        is_sampler_hint: bool,
    ) -> Result<Self, VulkanError> {
        Self::from_create_info_with_caps(device, info, is_sampler_hint, TextureHostCaps::default())
    }

    /// Like [`Self::from_create_info_with_hint`], for a texture that has to support `caps`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image/view creation fails.
    #[allow(clippy::too_many_lines)]
    pub fn from_create_info_with_caps(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
        is_sampler_hint: bool,
        caps: TextureHostCaps,
    ) -> Result<Self, VulkanError> {
        if info.target == Target::TextureBuffer {
            return Ok(Self::new_buffer_texture(device, info.format));
        }

        let width = u32::try_from(info.width).unwrap_or(1).max(1);
        let height = u32::try_from(info.height).unwrap_or(1).max(1);
        let levels = u32::try_from(info.levels).unwrap_or(1).max(1);
        let (image_type, view_type, depth, layers, flags) = match info.target {
            Target::Texture1D => (
                vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_1D,
                1,
                1,
                vk::ImageCreateFlags::empty(),
            ),
            Target::Texture1DArray => (
                vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_1D_ARRAY,
                1,
                u32::try_from(info.depth).unwrap_or(1).max(1),
                vk::ImageCreateFlags::empty(),
            ),
            Target::Texture3D => (
                vk::ImageType::TYPE_3D,
                vk::ImageViewType::TYPE_3D,
                u32::try_from(info.depth).unwrap_or(1).max(1),
                1,
                vk::ImageCreateFlags::empty(),
            ),
            Target::Cubemap => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::CUBE,
                1,
                6,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            Target::CubemapArray => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::CUBE_ARRAY,
                1,
                u32::try_from(info.depth).unwrap_or(6).max(6),
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            Target::Texture2DArray | Target::Texture2DMultisampleArray => {
                let arr_layers = u32::try_from(info.depth).unwrap_or(1).max(1);
                let cube_flag = if info.target == Target::Texture2DArray
                    && arr_layers >= 6
                    && width == height
                {
                    vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    vk::ImageCreateFlags::empty()
                };
                (
                    vk::ImageType::TYPE_2D,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    1,
                    arr_layers,
                    cube_flag,
                )
            }
            _ => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
                1,
                1,
                vk::ImageCreateFlags::empty(),
            ),
        };

        let (vk_format, usage, aspect) =
            select_image_format_and_usage(device.instance(), device.physical_device(), info.format);
        // Allow compatible-class format reinterpretation views (e.g. R8G8B8A8_UNORM
        // presentation view over an R8G8B8A8_SRGB render target, SRGB over UNORM+STORAGE,
        // and raw integer texel views over BCn/ASTC compressed 2D images).
        let flags = if aspect == vk::ImageAspectFlags::COLOR {
            let mut f =
                flags | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            if vk_format_is_compressed(vk_format)
                && image_type == vk::ImageType::TYPE_2D
                && info.samples <= 1
                && device.supports_block_texel_view_compatible()
            {
                f |= vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE;
            }
            f
        } else {
            flags
        };
        // Vulkan forbids binding a `VK_IMAGE_VIEW_TYPE_3D` view directly as a
        // framebuffer attachment (or creating 2D/2D_ARRAY slice views of a 3D
        // image) unless the image carries `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`.
        // Skip on macOS/MoltenVK where Metal's `newTextureViewWithPixelFormat`
        // aborts (`_mtlValidateArgumentsForTextureViewOnDevice`) when creating
        // 2D/2D_ARRAY views of a 3D texture.
        let flags = if !cfg!(target_os = "macos")
            && image_type == vk::ImageType::TYPE_3D
            && aspect == vk::ImageAspectFlags::COLOR
            && !vk_format_is_compressed(vk_format)
        {
            flags | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE
        } else {
            flags
        };
        // Sampled view of a combined depth+stencil texture selects ONLY the
        // requested aspect (Vulkan forbids sampling DEPTH | STENCIL together).
        let sampled_aspect =
            if aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                match info.depth_stencil_mode {
                    DepthStencilMode::Stencil => vk::ImageAspectFlags::STENCIL,
                    DepthStencilMode::Depth => vk::ImageAspectFlags::DEPTH,
                }
            } else {
                aspect
            };
        let swizzle = component_mapping_for_format(info.format, vk_format, info);
        // Clamp mip levels to the maximum valid for (width, height, depth).
        let max_dim = width.max(height).max(depth);
        let max_levels = (32 - max_dim.leading_zeros()).max(1);
        let clamped_levels = levels.min(max_levels);
        let (requested_samples, samples) =
            if clamped_levels > 1 || image_type != vk::ImageType::TYPE_2D {
                (1, vk::SampleCountFlags::TYPE_1)
            } else {
                let req = u32::try_from(info.samples).unwrap_or(1).max(1);
                (req, device.clamp_sample_count(req))
            };
        // Uncompressed RT-compatible color images carry `MUTABLE_FORMAT | EXTENDED_USAGE`,
        // so 1x color targets can be written through raw-uint storage views (`CopyMSToNonMS`)
        // and MSAA images can be rendered through raw-uint attachment views (`CopyNonMSToMS`).
        // Never add `STORAGE` to non-RT HDR formats like `E5B9G9R9_UFLOAT_PACK32` (matches
        // C# `TextureStorage.GetImageUsage`).
        let mut usage = usage;
        if aspect == vk::ImageAspectFlags::COLOR
            && !vk_format_is_compressed(vk_format)
            && crate::msaa_copy::raw_uint_format_for_bpp(vk_format_block_info(vk_format).2)
                .is_some()
        {
            if samples == vk::SampleCountFlags::TYPE_1
                && usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            {
                usage |= vk::ImageUsageFlags::STORAGE;
            } else if samples != vk::SampleCountFlags::TYPE_1 {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
        }
        // `VUID-VkImageCreateInfo-usage-00968`: multisampled images must not
        // request `STORAGE` unless `shaderStorageImageMultisample` is enabled
        // (false on Intel ANV UHD 630).
        if samples != vk::SampleCountFlags::TYPE_1
            && !device.supports_shader_storage_image_multisample()
        {
            usage &= !vk::ImageUsageFlags::STORAGE;
        }
        let mut creation = ImageCreation::new(usage, flags);
        creation.is_sampler_hint = is_sampler_hint;
        creation.prefer_system_memory = caps.prefer_system_memory;
        if aspect == vk::ImageAspectFlags::COLOR && !vk_format_is_compressed(vk_format) {
            creation = creation.for_compression(
                vk_format,
                is_intel_device(&device),
                caps,
                device.limits_view_formats(),
                crate::device::selective_storage_enabled(),
                intel_force_pin_r11g11b10(),
                |fmt| device.optimal_tiling_features(fmt),
            );
        }

        Self::create_image_texture(
            device,
            width,
            height,
            depth,
            clamped_levels,
            layers,
            image_type,
            view_type,
            vk_format,
            info.format,
            aspect,
            sampled_aspect,
            requested_samples,
            samples,
            creation,
            swizzle,
        )
    }

    /// Create a sparse virtual Vulkan texture (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// allocating zero upfront VRAM and binding 64 KiB backing blocks on demand
    /// during `upload_sparse_regions`. Falls back to a texture that supports all of
    /// [`TextureHostCaps`] if the device or format does not support sparse 2D residency.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if both sparse and fallback creation fail.
    #[allow(clippy::too_many_lines)]
    pub fn from_create_info_sparse(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
    ) -> Result<Self, VulkanError> {
        let fallback = |device| {
            let caps = TextureHostCaps {
                force_storage_usage: true,
                force_unrestricted_mutable: true,
                prefer_system_memory: false,
            };
            Self::from_create_info_with_caps(device, info, false, caps)
        };
        if !device.sparse_image_2d_supported() || info.samples > 1 {
            return fallback(device);
        }
        let (view_type, layers, extra_flags) = match info.target {
            Target::Texture2D => (
                vk::ImageViewType::TYPE_2D,
                1u32,
                vk::ImageCreateFlags::empty(),
            ),
            Target::Texture2DArray => (
                vk::ImageViewType::TYPE_2D_ARRAY,
                u32::try_from(info.depth).unwrap_or(1).max(1),
                vk::ImageCreateFlags::empty(),
            ),
            Target::Cubemap => (
                vk::ImageViewType::CUBE,
                6u32,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            Target::CubemapArray => (
                vk::ImageViewType::CUBE_ARRAY,
                u32::try_from(info.depth).unwrap_or(6).max(6),
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            _ => return fallback(device),
        };

        let (vk_format, _, aspect) =
            select_image_format_and_usage(device.instance(), device.physical_device(), info.format);
        if aspect != vk::ImageAspectFlags::COLOR {
            return fallback(device);
        }
        let width = u32::try_from(info.width).unwrap_or(1).max(1);
        let height = u32::try_from(info.height).unwrap_or(1).max(1);
        let max_dim = width.max(height);
        let max_levels = (32 - max_dim.leading_zeros()).max(1);
        let levels = u32::try_from(info.levels).unwrap_or(1).clamp(1, max_levels);
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;

        let Ok((image, mem_reqs, sparse_reqs)) = device.create_sparse_image_2d(
            width,
            height,
            vk_format,
            usage,
            levels,
            layers,
            extra_flags,
        ) else {
            return fallback(device);
        };

        let Some(mem_type_index) = device.find_device_local_memory_type(mem_reqs.memory_type_bits)
        else {
            device.defer_drop(DeferredResource::Image(image, None), 0);
            return fallback(device);
        };
        let fallback_mem_type_index =
            device.find_non_device_local_memory_type(mem_reqs.memory_type_bits);

        let Some(color_req) = sparse_reqs.iter().find(|r| {
            r.format_properties
                .aspect_mask
                .contains(vk::ImageAspectFlags::COLOR)
        }) else {
            device.defer_drop(DeferredResource::Image(image, None), 0);
            return fallback(device);
        };

        let block_alignment = mem_reqs.alignment.max(65_536);
        let (bw, bh, bpb) = vk_format_block_info(vk_format);
        let raw_gran = color_req.format_properties.image_granularity;
        // Intel Windows Vulkan drivers report `imageGranularity` for compressed
        // formats (ASTC/BCn) in compressed *blocks* (e.g. 64x64 = 64 KiB) rather
        // than texels (512x512 for ASTC 8x8, 256x256 for BC6H). Convert to texels
        // whenever `(raw_w * raw_h * bpb) == block_alignment` while treating
        // `raw_gran` as texels would under-size the sparse block.
        let granularity = if bw > 1 || bh > 1 {
            let bytes_as_texels = u64::from((raw_gran.width / bw).max(1))
                .saturating_mul(u64::from((raw_gran.height / bh).max(1)))
                .saturating_mul(u64::from(bpb));
            let bytes_as_blocks = u64::from(raw_gran.width)
                .saturating_mul(u64::from(raw_gran.height))
                .saturating_mul(u64::from(bpb));
            if bytes_as_texels < block_alignment && bytes_as_blocks == block_alignment {
                vk::Extent3D {
                    width: raw_gran.width.saturating_mul(bw),
                    height: raw_gran.height.saturating_mul(bh),
                    depth: raw_gran.depth.max(1),
                }
            } else {
                raw_gran
            }
        } else {
            raw_gran
        };

        let layout = SparseLayout {
            aspect,
            width,
            height,
            layers,
            block_alignment,
            granularity,
            mip_tail_first_lod: color_req.image_mip_tail_first_lod,
            mip_tail_size: color_req.image_mip_tail_size,
            mip_tail_offset: color_req.image_mip_tail_offset,
            mip_tail_stride: color_req.image_mip_tail_stride,
            single_mip_tail: color_req
                .format_properties
                .flags
                .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL),
        };
        let mut sparse_state = SparseImageState::new(
            Arc::clone(&device),
            image,
            layout,
            mem_type_index,
            fallback_mem_type_index,
        );

        // Bind any driver-required sparse metadata aspect up front (e.g. AMD DCC/HTILE).
        if let Some(meta_req) = sparse_reqs.iter().find(|r| {
            r.format_properties
                .aspect_mask
                .contains(vk::ImageAspectFlags::METADATA)
        }) {
            if meta_req.image_mip_tail_size > 0 {
                let single = meta_req
                    .format_properties
                    .flags
                    .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
                let count = if single { 1 } else { layers };
                let bound = sparse_state.bind_metadata(
                    count,
                    meta_req.image_mip_tail_size,
                    meta_req.image_mip_tail_offset,
                    meta_req.image_mip_tail_stride,
                );
                if let Err(err) = bound {
                    tracing::warn!(target: "gpu", "binding sparse metadata failed: {err}");
                }
            }
        }

        let swizzle = component_mapping_for_format(info.format, vk_format, info);
        let backing = Arc::new(ImageBacking {
            device: Arc::clone(&device),
            image,
            image_vk_format: vk_format,
            allocation: None,
            sparse: Some(SparseBacking {
                state: Arc::new(parking_lot::Mutex::new(sparse_state)),
                failed_regions: parking_lot::Mutex::new(Vec::new()),
            }),
            allowed_view_formats: &[],
            omits_storage: false,
            src_blit_scratch: Mutex::new(None),
            dst_blit_scratch: Mutex::new(None),
            views: parking_lot::Mutex::new(Vec::new()),
            last_used_submission: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            created_submission: device.current_submission_id_fast(),
            in_descriptor_array: std::sync::atomic::AtomicBool::new(false),
            handed_out: std::sync::atomic::AtomicBool::new(false),
        });
        let sampled_view = backing.acquire_view(ImageViewKey::new(
            view_type,
            vk_format,
            aspect,
            swizzle,
            0,
            levels,
            0,
            layers,
            vk::ImageUsageFlags::SAMPLED,
        ))?;
        // `create_sparse_image_2d` makes the image mutable where the driver supports that.
        let pin_general = should_pin_general_image(
            is_intel_device(&device),
            vk_format,
            extra_flags | vk::ImageCreateFlags::MUTABLE_FORMAT,
            usage,
            intel_force_pin_r11g11b10(),
        );
        // Start newly created sparse textures in `UNDEFINED` (same lazy
        // transition invariant as non-sparse textures) so mid-frame sparse
        // allocation never splits an open render pass or records an eager
        // barrier before first upload/use.
        Ok(Self {
            device,
            backing: Some(backing),
            image,
            sampled_view,
            attachment_view: sampled_view,
            distinct_attachment_view: false,
            sampled_view_is_storage: false,
            storage_identity_view: OnceLock::new(),
            present_unorm_view: OnceLock::new(),
            image_usage: usage,
            view_type,
            is_3d_image: false,
            width,
            height,
            depth: 1,
            base_level: 0,
            base_layer: 0,
            levels,
            layers,
            vk_format,
            gal_format: info.format,
            requested_samples: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            layout: ImageLayoutCell::new_with_backing(
                vk::ImageLayout::UNDEFINED,
                levels,
                layers,
                pin_general,
            ),
            buffers: None,
            aspect,
            texel_format: vk::Format::UNDEFINED,
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
                false,
            )),
        })
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn create_image_texture(
        device: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        depth: u32,
        levels: u32,
        layers: u32,
        image_type: vk::ImageType,
        view_type: vk::ImageViewType,
        vk_format: vk::Format,
        gal_format: Format,
        aspect: vk::ImageAspectFlags,
        sampled_aspect: vk::ImageAspectFlags,
        requested_samples: u32,
        samples: vk::SampleCountFlags,
        creation: ImageCreation,
        swizzle: vk::ComponentMapping,
    ) -> Result<Self, VulkanError> {
        Self::create_image_texture_with_mode(
            device,
            width,
            height,
            depth,
            levels,
            layers,
            image_type,
            view_type,
            vk_format,
            gal_format,
            aspect,
            sampled_aspect,
            requested_samples,
            samples,
            creation,
            swizzle,
            PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn create_image_texture_with_mode(
        device: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        depth: u32,
        levels: u32,
        layers: u32,
        image_type: vk::ImageType,
        view_type: vk::ImageViewType,
        vk_format: vk::Format,
        gal_format: Format,
        aspect: vk::ImageAspectFlags,
        sampled_aspect: vk::ImageAspectFlags,
        requested_samples: u32,
        samples: vk::SampleCountFlags,
        creation: ImageCreation,
        swizzle: vk::ComponentMapping,
        persistent_optimal: bool,
    ) -> Result<Self, VulkanError> {
        let ImageCreation { usage, flags, .. } = creation;
        let max_dim = if image_type == vk::ImageType::TYPE_3D {
            2048u32
        } else {
            16_384u32
        };
        let width = width.clamp(1, max_dim);
        let height = height.clamp(1, max_dim);
        let depth = depth.clamp(1, 2048);
        let layers = layers.clamp(1, 2048);
        let max_extent = width
            .max(height)
            .max(if image_type == vk::ImageType::TYPE_3D {
                depth
            } else {
                1
            });
        let max_mips = (32 - max_extent.leading_zeros()).max(1);
        let levels = levels.clamp(1, max_mips);
        let (image, allocation) = device.create_image_2d_with_hint(
            width,
            height,
            depth,
            image_type,
            vk_format,
            usage,
            levels,
            layers,
            samples,
            flags,
            creation.allowed_view_formats,
            creation.is_sampler_hint,
            creation.prefer_system_memory,
        )?;
        let backing = Arc::new(ImageBacking {
            device: Arc::clone(&device),
            image,
            image_vk_format: vk_format,
            allocation: Some(allocation),
            sparse: None,
            allowed_view_formats: creation.allowed_view_formats,
            omits_storage: creation.omits_storage,
            src_blit_scratch: Mutex::new(None),
            dst_blit_scratch: Mutex::new(None),
            views: parking_lot::Mutex::new(Vec::with_capacity(2)),
            last_used_submission: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            created_submission: device.current_submission_id_fast(),
            in_descriptor_array: std::sync::atomic::AtomicBool::new(false),
            handed_out: std::sync::atomic::AtomicBool::new(false),
        });
        let identity = vk::ComponentMapping::default();
        let fmt_feats = device.optimal_tiling_features(vk_format);
        let can_storage = fmt_feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            && usage.contains(vk::ImageUsageFlags::STORAGE)
            && samples == vk::SampleCountFlags::TYPE_1;
        let sampled_view_is_storage = can_storage && is_identity_swizzle(swizzle);
        let mut sampled_usage = usage & vk::ImageUsageFlags::SAMPLED;
        if sampled_view_is_storage {
            sampled_usage |= vk::ImageUsageFlags::STORAGE;
        }
        let sampled_view = backing.acquire_view(ImageViewKey::new(
            view_type,
            vk_format,
            sampled_aspect,
            swizzle,
            0,
            levels,
            0,
            layers,
            sampled_usage,
        ))?;
        let mut att_usage = vk::ImageUsageFlags::empty();
        if aspect == vk::ImageAspectFlags::COLOR {
            if fmt_feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                && usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            {
                att_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
        } else if fmt_feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            && usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            att_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if !att_usage.is_empty()
            && fmt_feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && usage.contains(vk::ImageUsageFlags::SAMPLED)
            && sampled_aspect == aspect
        {
            att_usage |= vk::ImageUsageFlags::SAMPLED;
        }
        let needs_distinct_att = !att_usage.is_empty()
            && (levels > 1
                || !is_identity_swizzle(swizzle)
                || sampled_aspect != aspect
                || att_usage != sampled_usage
                || view_type == vk::ImageViewType::TYPE_3D
                || view_type == vk::ImageViewType::CUBE
                || view_type == vk::ImageViewType::CUBE_ARRAY);
        let attachment_view = if needs_distinct_att && image_type == vk::ImageType::TYPE_2D {
            let att_view_type = if layers > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            };
            backing.acquire_view(ImageViewKey::new(
                att_view_type,
                vk_format,
                aspect,
                identity,
                0,
                1,
                0,
                layers,
                att_usage,
            ))?
        } else if !att_usage.is_empty()
            && image_type == vk::ImageType::TYPE_3D
            && flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE)
        {
            // Render-target / layered attachment view over all Z slices of a 3D
            // image (e.g. UE4's 32x32x32 color-grading LUT rendered via `gl_Layer`).
            let att_view_type = if depth > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            };
            backing.acquire_view(ImageViewKey::new(
                att_view_type,
                vk_format,
                aspect,
                identity,
                0,
                1,
                0,
                depth,
                att_usage,
            ))?
        } else {
            sampled_view
        };
        let distinct_attachment_view = attachment_view != sampled_view;

        let backing_layers = if image_type == vk::ImageType::TYPE_3D {
            1
        } else {
            layers
        };
        let pin_general = should_pin_general_image(
            is_intel_device(&device),
            vk_format,
            flags,
            usage,
            intel_force_pin_r11g11b10(),
        );
        let initial_layout = if persistent_optimal {
            // Persistent optimal layouts: non-sparse images start in UNDEFINED
            // with ZERO creation-time barrier and transition on first upload,
            // clear, or render-pass / draw bind.
            vk::ImageLayout::UNDEFINED
        } else {
            // Legacy bridge mode: transition immediately to GENERAL on the
            // batched command buffer so existing callers expecting GENERAL stay
            // valid until `PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE` is enabled.
            let _ = device.transition_image_to_general(
                image,
                vk::ImageLayout::UNDEFINED,
                aspect,
                levels,
                backing_layers,
            );
            backing.note_used(device.current_submission_id_fast());
            vk::ImageLayout::GENERAL
        };

        Ok(Self {
            device,
            backing: Some(backing),
            image,
            sampled_view,
            attachment_view,
            distinct_attachment_view,
            sampled_view_is_storage,
            storage_identity_view: OnceLock::new(),
            present_unorm_view: OnceLock::new(),
            image_usage: usage,
            view_type,
            is_3d_image: image_type == vk::ImageType::TYPE_3D,
            width,
            height,
            depth: depth.max(1),
            base_level: 0,
            base_layer: 0,
            levels,
            layers,
            vk_format,
            gal_format,
            requested_samples,
            samples,
            layout: ImageLayoutCell::new_with_backing(
                initial_layout,
                levels,
                backing_layers,
                pin_general,
            ),
            buffers: None,
            aspect,
            texel_format: vk::Format::UNDEFINED,
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
                false,
            )),
        })
    }

    /// Create a **buffer texture** for the GAL `format`: it has no image; its
    /// texels come from a buffer once
    /// [`ryujinx_graphics_gal::Texture::set_storage`] points it at one,
    /// and it is sampled in shaders as a `samplerBuffer`.
    #[must_use]
    pub fn new_buffer_texture(device: Arc<VulkanDevice>, format: Format) -> Self {
        Self {
            device,
            backing: None,
            image: vk::Image::null(),
            sampled_view: vk::ImageView::null(),
            attachment_view: vk::ImageView::null(),
            distinct_attachment_view: false,
            sampled_view_is_storage: false,
            storage_identity_view: OnceLock::new(),
            present_unorm_view: OnceLock::new(),
            image_usage: vk::ImageUsageFlags::empty(),
            view_type: vk::ImageViewType::TYPE_2D,
            is_3d_image: false,
            width: 0,
            height: 0,
            depth: 1,
            base_level: 0,
            base_layer: 0,
            levels: 1,
            layers: 1,
            vk_format: vk::Format::UNDEFINED,
            gal_format: format,
            requested_samples: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            layout: ImageLayoutCell::new(vk::ImageLayout::UNDEFINED),
            buffers: None,
            aspect: vk::ImageAspectFlags::COLOR,
            texel_format: texel_vk_format(format),
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
                false,
            )),
        }
    }

    /// Create a `width`x`height` depth/stencil texture for the GAL depth
    /// `format`, usable as a depth-stencil attachment and sampled/transfer texture.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image or view creation fails.
    pub fn new_depth(
        device: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        format: Format,
    ) -> Result<Self, VulkanError> {
        let (final_fmt, usage, aspect) =
            select_image_format_and_usage(device.instance(), device.physical_device(), format);
        let sampled_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        Self::create_image_texture(
            device,
            width.max(1),
            height.max(1),
            1,
            1,
            1,
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            final_fmt,
            format,
            aspect,
            sampled_aspect,
            1,
            vk::SampleCountFlags::TYPE_1,
            ImageCreation::new(
                usage,
                if aspect == vk::ImageAspectFlags::COLOR {
                    vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
                } else {
                    vk::ImageCreateFlags::empty()
                },
            ),
            vk::ComponentMapping::default(),
        )
    }

    /// Attach the renderer's buffer registry (so `copy_to_buffer` and
    /// `set_storage` can resolve buffer handles, and `registry.get_data`
    /// coordinates flushes with this device).
    #[must_use]
    pub(crate) fn with_buffer_registry(
        mut self,
        buffers: Arc<crate::buffer::BufferRegistry>,
    ) -> Self {
        buffers.attach_device(&self.device);
        self.buffers = Some(buffers);
        self
    }

    /// Texture width in texels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Texture height in texels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Base mip level within the backing `VkImage` (non-zero for sub-views).
    #[must_use]
    pub(crate) const fn base_level(&self) -> u32 {
        self.base_level
    }

    /// Base array layer within the backing `VkImage` (non-zero for sub-views).
    #[must_use]
    pub(crate) const fn base_layer(&self) -> u32 {
        self.base_layer
    }

    /// Texture array layer count.
    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.layers
    }

    /// Number of framebuffer layers covered by `attachment_view` (`depth` for 3D
    /// textures whose attachment view is a `2D_ARRAY` over Z slices; `layers`
    /// otherwise).
    #[must_use]
    pub(crate) const fn attachment_layers(&self) -> u32 {
        if self.depth > 1 {
            self.depth
        } else {
            self.layers
        }
    }

    /// Underlying Vulkan format of this texture.
    #[must_use]
    pub const fn vk_format(&self) -> vk::Format {
        self.vk_format
    }

    /// Whether the backing `VkImage` is a `VK_IMAGE_TYPE_3D` volume texture.
    #[must_use]
    pub(crate) const fn is_3d_image(&self) -> bool {
        self.is_3d_image
    }

    /// Map a GAL slice index (array layer for 2D/cube images, Z slice for 3D
    /// images) at relative mip `lvl` to Vulkan `(array_layer, z_offset)`.
    pub(crate) fn resolve_slice_layer_z(&self, rel_slice: i32, lvl: u32) -> (u32, i32) {
        let slice_count = if self.is_3d_image {
            (self.depth >> lvl).max(1)
        } else {
            self.layers.max(1)
        };
        let rel = u32::try_from(rel_slice)
            .unwrap_or(0)
            .min(slice_count.saturating_sub(1));
        let abs_slice = self.base_layer.saturating_add(rel);
        if self.is_3d_image {
            (0, i32::try_from(abs_slice).unwrap_or(0))
        } else {
            (abs_slice, 0)
        }
    }

    /// The part of `region` in layer `layer` and level `level` that exists in the image, in
    /// its own layers and levels, and the Z slice. `None` if there is none, or if it is not
    /// aligned to the blocks of a compressed format.
    fn sparse_region(
        &self,
        layer: i32,
        level: i32,
        region: &Rectangle<i32>,
    ) -> Option<(SparseRegion, i32)> {
        let lvl = u32::try_from(level).ok().filter(|&l| l < self.levels)?;
        if layer < 0 {
            return None;
        }
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let mip_w = (self.width >> lvl).max(1);
        let mip_h = (self.height >> lvl).max(1);
        let x = u32::try_from(region.x.max(0)).ok()?;
        let y = u32::try_from(region.y.max(0)).ok()?;
        let w = u32::try_from(region.width)
            .unwrap_or(0)
            .min(mip_w.saturating_sub(x));
        let h = u32::try_from(region.height)
            .unwrap_or(0)
            .min(mip_h.saturating_sub(y));
        if w == 0 || h == 0 {
            return None;
        }
        let (bw, bh, _) = vk_format_block_info(self.vk_format);
        if (bw > 1 || bh > 1) && (x % bw != 0 || y % bh != 0) {
            return None;
        }
        Some(((arr_layer, self.base_level + lvl, x, y, w, h), z_off))
    }

    /// GAL format of this texture.
    #[must_use]
    pub const fn gal_format(&self) -> Format {
        self.gal_format
    }

    /// Sample count of this texture.
    #[must_use]
    pub const fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    /// Persistent `VkImageView` for shader sampling.
    #[must_use]
    pub(crate) fn sampled_view(&self) -> vk::ImageView {
        self.mark_handed_out();
        self.sampled_view
    }

    /// ID of the live image view `view`, which is never reused, or 0 if there is none.
    #[must_use]
    pub(crate) fn image_view_id(&self, view: vk::ImageView) -> u64 {
        self.device.image_view_id(view)
    }

    /// ID of the live buffer view `view`, which is never reused, or 0 if there is none.
    #[must_use]
    pub(crate) fn buffer_view_id(&self, view: vk::BufferView) -> u64 {
        self.device.buffer_view_id(view)
    }

    /// Return the view of the backing image matching `key`, shared with every
    /// other texture over the same image.
    fn acquire_view(&self, key: ImageViewKey) -> Result<vk::ImageView, VulkanError> {
        self.backing.as_ref().map_or_else(
            || key.create(&self.device, self.image),
            |backing| backing.acquire_view(key),
        )
    }

    /// Whether views of the backing image can have the format `fmt`, if compatible.
    fn allows_view_format(&self, fmt: vk::Format) -> bool {
        self.backing
            .as_ref()
            .is_none_or(|backing| backing.allows_view_format(fmt))
    }

    /// Persistent identity-swizzle `VkImageView` for `STORAGE_IMAGE` descriptors
    /// (`VUID-VkDescriptorImageInfo-imageView-00343` forbids non-identity swizzles
    /// on storage images; mirrors C# `TextureView.GetIdentityImageView`).
    #[must_use]
    pub(crate) fn storage_view(&self) -> vk::ImageView {
        self.mark_handed_out();
        if self.sampled_view_is_storage || self.image == vk::Image::null() {
            return self.sampled_view;
        }
        if let Some(&cached) = self.storage_identity_view.get() {
            return cached;
        }
        let feats = self.device.optimal_tiling_features(self.vk_format);
        let can_storage = feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            && self.image_usage.contains(vk::ImageUsageFlags::STORAGE)
            && self.samples == vk::SampleCountFlags::TYPE_1;
        if !can_storage {
            return self.sampled_view;
        }
        let storage_usage =
            (self.image_usage & vk::ImageUsageFlags::SAMPLED) | vk::ImageUsageFlags::STORAGE;
        let Ok(created) = self.acquire_view(ImageViewKey::new(
            self.view_type,
            self.vk_format,
            self.aspect,
            vk::ComponentMapping::default(),
            self.base_level,
            self.levels,
            self.base_layer,
            self.layers,
            storage_usage,
        )) else {
            return self.sampled_view;
        };
        if self.storage_identity_view.set(created).is_ok() {
            return created;
        }
        let current = *self.storage_identity_view.get().expect("initialized above");
        if created != current {
            // Lost an initialization race with an uncached view.
            self.device
                .defer_drop(DeferredResource::ImageView(created), 0);
        }
        current
    }

    /// Persistent `VkImageView` for render-target / depth-stencil attachment binding.
    #[must_use]
    pub(crate) fn attachment_view(&self) -> vk::ImageView {
        self.mark_handed_out();
        self.attachment_view
    }

    /// Persistent 2D `VkImageView` for swapchain presentation that interprets
    /// sRGB guest framebuffers as raw `UNORM` bytes (matching Nintendo Switch
    /// `nvdisp` hardware scanout and C# `SurfaceFlinger` + `HelperShader.BlitColor`)
    /// so sRGB-encoded pixels are never double-linearized (`x^2.2`) into a `UNORM`
    /// swapchain.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if creating the cached `UNORM` alias view fails.
    pub(crate) fn present_view(&self) -> Result<vk::ImageView, VulkanError> {
        self.mark_handed_out();
        let unorm_override = match self.vk_format {
            vk::Format::R8G8B8A8_SRGB => Some(vk::Format::R8G8B8A8_UNORM),
            vk::Format::B8G8R8A8_SRGB => Some(vk::Format::B8G8R8A8_UNORM),
            vk::Format::A8B8G8R8_SRGB_PACK32 => Some(vk::Format::A8B8G8R8_UNORM_PACK32),
            _ => None,
        };
        if let Some(unorm_fmt) = unorm_override {
            if let Some(&cached) = self.present_unorm_view.get() {
                return Ok(cached);
            }
            let mut usage_info =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(self.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(unorm_fmt)
                .components(vk::ComponentMapping::default())
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(self.base_level)
                        .level_count(1)
                        .base_array_layer(self.base_layer)
                        .layer_count(1),
                )
                .push_next(&mut usage_info);
            // SAFETY: backing image carries `MUTABLE_FORMAT | EXTENDED_USAGE`, always
            // allows the UNORM twin of its format and remains alive for the lifetime of
            // `self`; retired in `Drop`.
            let created = unsafe { self.device.device().create_image_view(&view_info, None) }?;
            if self.present_unorm_view.set(created).is_ok() {
                return Ok(created);
            }
            // Another thread raced to initialize; retire our duplicate safely.
            self.device
                .defer_drop(DeferredResource::ImageView(created), 0);
            return Ok(*self.present_unorm_view.get().expect("initialized above"));
        }
        // 16-bit packed formats require the packed channel swizzle on `sampled_view`;
        // all other color formats use identity-swizzle `attachment_view`.
        if matches!(
            self.vk_format,
            vk::Format::R5G6B5_UNORM_PACK16
                | vk::Format::R4G4B4A4_UNORM_PACK16
                | vk::Format::A1R5G5B5_UNORM_PACK16
                | vk::Format::R5G5B5A1_UNORM_PACK16
        ) {
            Ok(self.sampled_view)
        } else {
            Ok(self.attachment_view)
        }
    }

    /// The underlying Vulkan image handle.
    #[must_use]
    pub(crate) fn image(&self) -> vk::Image {
        self.mark_handed_out();
        self.image
    }

    /// The image's full aspect mask (`COLOR`, `DEPTH`, `STENCIL`, or `DEPTH | STENCIL`).
    #[must_use]
    pub(crate) const fn aspect(&self) -> vk::ImageAspectFlags {
        self.aspect
    }

    /// The texel format of a buffer texture, or `vk::Format::UNDEFINED` for
    /// ordinary image textures.
    #[must_use]
    pub(crate) const fn texel_format(&self) -> vk::Format {
        self.texel_format
    }

    /// Return a live buffer-view tuple `(view, handle, offset, range)`.
    ///
    /// If a cached `VkBufferView` is no longer live, distinguishes between a
    /// deleted owning buffer (clearing the slot so a destroyed handle never
    /// leaks) and cold LRU eviction from `BufferViewCache` (re-creating and
    /// re-caching the view transparently while the owning buffer stays alive).
    fn live_buffer_view_locked(
        &self,
    ) -> (vk::BufferView, ryujinx_graphics_gal::BufferHandle, u64, u64) {
        let evicted = {
            let mut guard = self.buffer_view.lock().expect("buffer-view lock");
            if !guard.5
                || guard.0 == vk::BufferView::null()
                || self.device.is_buffer_view_live(guard.0)
            {
                return (guard.0, guard.4, guard.2, guard.3);
            }
            let info = (guard.1, guard.2, guard.3, guard.4);
            guard.0 = vk::BufferView::null();
            guard.4 = ryujinx_graphics_gal::BufferHandle::NULL;
            guard.5 = false;
            info
        };
        let (old_vk_buf, offset, range, handle) = evicted;
        let fallback = (
            vk::BufferView::null(),
            ryujinx_graphics_gal::BufferHandle::NULL,
            offset,
            range,
        );
        if self.texel_format == vk::Format::UNDEFINED
            || handle == ryujinx_graphics_gal::BufferHandle::NULL
        {
            return fallback;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return fallback;
        };
        let Some((vk_buf, buf_size)) = registry.vk_buffer_and_size(handle) else {
            return fallback;
        };
        let buf_size_u64 = u64::try_from(buf_size).unwrap_or(u64::MAX);
        if vk_buf != old_vk_buf || offset.saturating_add(range) > buf_size_u64 {
            return fallback;
        }
        let Ok((new_view, is_cached)) =
            self.device
                .get_or_create_cached_buffer_view(vk_buf, self.texel_format, offset, range)
        else {
            return fallback;
        };
        let (result, drop_unused, unpin_unused) = {
            let mut guard = self.buffer_view.lock().expect("buffer-view lock");
            if guard.0 == vk::BufferView::null() {
                guard.0 = new_view;
                guard.1 = vk_buf;
                guard.2 = offset;
                guard.3 = range;
                guard.4 = handle;
                guard.5 = is_cached;
                ((new_view, handle, offset, range), false, false)
            } else {
                ((guard.0, guard.4, guard.2, guard.3), !is_cached, is_cached)
            }
        };
        if drop_unused {
            self.device
                .defer_drop(crate::cb_pool::DeferredResource::BufferView(new_view), 0);
        } else if unpin_unused {
            self.device.release_cached_buffer_view(new_view);
        }
        result
    }

    /// The current texel `VkBufferView` of a buffer texture, or `null` if not a
    /// buffer texture or `set_storage` has not been called yet.
    ///
    /// # Panics
    ///
    /// Panics if the buffer-view lock is poisoned.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn buffer_view(&self) -> vk::BufferView {
        self.live_buffer_view_locked().0
    }

    /// The current `(VkBufferView, BufferHandle, offset, byte_len)` of a buffer
    /// texture so draws and dispatches can mark exactly the bytes the view
    /// exposes as used for the active submission id.
    ///
    /// # Panics
    ///
    /// Panics if the buffer-view lock is poisoned.
    #[must_use]
    pub(crate) fn buffer_view_and_range(
        &self,
    ) -> (
        vk::BufferView,
        ryujinx_graphics_gal::BufferHandle,
        usize,
        usize,
    ) {
        let (view, handle, offset, range) = self.live_buffer_view_locked();
        (
            view,
            handle,
            usize::try_from(offset).unwrap_or(0),
            usize::try_from(range).unwrap_or(0),
        )
    }

    /// The current `(VkBufferView, BufferHandle)` of a buffer texture so
    /// draws and dispatches can mark the underlying buffer used for the active
    /// submission id.
    ///
    /// # Panics
    ///
    /// Panics if the buffer-view lock is poisoned.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn buffer_view_and_handle(
        &self,
    ) -> (vk::BufferView, ryujinx_graphics_gal::BufferHandle) {
        let (view, handle, _, _) = self.live_buffer_view_locked();
        (view, handle)
    }

    /// The image's current tracked layout. A clear that is still queued may change it
    /// before the next command, see [`Self::settled_layout`].
    #[must_use]
    pub(crate) fn current_layout(&self) -> vk::ImageLayout {
        self.layout.get()
    }

    /// The layout to transition the image from in the commands that follow, after
    /// recording a clear of it that is still queued.
    ///
    /// The caller must not hold the recorder.
    #[must_use]
    pub(crate) fn settled_layout(&self) -> vk::ImageLayout {
        self.device.settled_layout(&self.layout)
    }

    /// Overwrite the tracked layout (after an external transition, e.g. present).
    pub(crate) fn set_layout(&self, new: vk::ImageLayout) {
        self.layout.set(new);
    }

    /// The tracked layout cell shared by all views of the image.
    #[must_use]
    pub(crate) const fn layout_cell(&self) -> &ImageLayoutCell {
        &self.layout
    }

    /// Whether the backing image supports color or depth/stencil attachment
    /// usage (used by bindless texture arrays to classify RT-capable slots).
    #[must_use]
    pub(crate) const fn is_rt_capable(&self) -> bool {
        let rt_bits = vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT.as_raw();
        (self.image_usage.as_raw() & rt_bits) != 0
    }

    /// Target layout after a full-image upload, clear, or present under the
    /// active layout mode (`preferred_sampled_layout()` when persistent optimal
    /// layouts are active, else `GENERAL`).
    #[must_use]
    pub(crate) fn upload_target_layout(&self) -> vk::ImageLayout {
        self.upload_target_layout_for(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
    }

    /// Parameterized variant of [`Self::upload_target_layout`] allowing unit
    /// tests to exercise both legacy `GENERAL` and persistent optimal paths.
    #[must_use]
    pub(crate) fn upload_target_layout_for(&self, persistent_optimal: bool) -> vk::ImageLayout {
        if persistent_optimal {
            self.layout.preferred_sampled_layout()
        } else {
            vk::ImageLayout::GENERAL
        }
    }

    /// Whether this view covers every mip level and array layer of its backing
    /// `VkImage`.
    #[must_use]
    fn is_full_backing_image(&self) -> bool {
        let (backing_levels, backing_layers) = self.layout.backing_subresource_counts();
        let covered_layers = if self.is_3d_image { 1 } else { self.layers };
        let base_layer = if self.is_3d_image { 0 } else { self.base_layer };
        self.base_level == 0
            && self.levels == backing_levels
            && base_layer == 0
            && covered_layers == backing_layers
    }

    /// Record a batched layout transition barrier over `range` without mutating
    /// `self.layout`.
    fn transition_subresource_range(
        &self,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        range: vk::ImageSubresourceRange,
    ) -> Result<(), VulkanError> {
        if self.image == vk::Image::null() || old_layout == new_layout {
            return Ok(());
        }
        let (src_stage, src_access) = layout_stage_and_access(old_layout, self.aspect, true);
        let (dst_stage, dst_access) = layout_stage_and_access(new_layout, self.aspect, false);
        #[cfg(test)]
        crate::device::note_barrier(old_layout, new_layout);
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        let dev = self.device.device();
        let _stamp = UseStamp(self);
        self.device.record_batched(|cmd| {
            // SAFETY: `cmd` is recording outside any render pass and `self.image` is live.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
        })
    }

    /// Transition the entire backing image (`0..backing_levels`,
    /// `0..backing_layers`) from `old_layout` to `new_layout` and update
    /// `self.layout`.
    pub(crate) fn transition_whole_image(
        &self,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) -> Result<(), VulkanError> {
        if self.image == vk::Image::null() {
            return Ok(());
        }
        if old_layout != new_layout {
            let range = self.whole_image_range();
            self.transition_subresource_range(old_layout, new_layout, range)?;
        }
        self.layout.set(new_layout);
        Ok(())
    }

    /// Every level and layer of the backing image.
    fn whole_image_range(&self) -> vk::ImageSubresourceRange {
        let (backing_levels, backing_layers) = self.layout.backing_subresource_counts();
        vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .base_mip_level(0)
            .level_count(backing_levels)
            .base_array_layer(0)
            .layer_count(backing_layers)
    }

    /// Preserve the whole-image uniform layout invariant before any single-slice
    /// or sub-view operation: if `self.settled_layout() == UNDEFINED`, transitions
    /// the ENTIRE backing image (`0..backing_levels`, `0..backing_layers`) to
    /// `upload_target_layout()` first and returns that layout; otherwise
    /// returns the current uniform layout with zero barriers.
    pub(crate) fn ensure_initialized_for_partial_op(&self) -> Result<vk::ImageLayout, VulkanError> {
        self.ensure_initialized_for_partial_op_mode(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
    }

    /// Parameterized variant of [`Self::ensure_initialized_for_partial_op`]
    /// allowing unit tests to exercise both legacy and persistent optimal modes.
    pub(crate) fn ensure_initialized_for_partial_op_mode(
        &self,
        persistent_optimal: bool,
    ) -> Result<vk::ImageLayout, VulkanError> {
        let cur = self.settled_layout();
        if cur == vk::ImageLayout::UNDEFINED && self.image != vk::Image::null() {
            let target = self.upload_target_layout_for(persistent_optimal);
            self.transition_whole_image(vk::ImageLayout::UNDEFINED, target)?;
            Ok(target)
        } else {
            Ok(cur)
        }
    }

    /// [`Self::ensure_initialized_for_partial_op_mode`] for an upload, which keeps an open
    /// render pass going if the image is idle.
    fn ensure_initialized_for_upload(
        &self,
        persistent_optimal: bool,
    ) -> Result<vk::ImageLayout, VulkanError> {
        if self.image != vk::Image::null() && self.settled_layout() == vk::ImageLayout::UNDEFINED {
            let target = self.upload_target_layout_for(persistent_optimal);
            let image = self.upload_image();
            if self
                .device
                .try_hoist_initialization(&image, self.whole_image_range(), target)
            {
                self.layout.set(target);
                return Ok(target);
            }
        }
        self.ensure_initialized_for_partial_op_mode(persistent_optimal)
    }

    /// The backing image as the destination of an upload.
    fn upload_image(&self) -> UploadImage {
        match &self.backing {
            // Draws and dispatches do not update `last_used_submission` for cached
            // descriptor sets, framebuffers, or persistent descriptor arrays, so only
            // images never handed out outside this module can be safely hoisted ahead
            // of an open render pass.
            Some(backing)
                if !backing.in_descriptor_array.load(Ordering::Acquire)
                    && !backing.handed_out.load(Ordering::Acquire) =>
            {
                UploadImage::tracked(self.image, ImageUseCell::of(self))
            }
            _ => self.image.into(),
        }
    }

    /// Upload `pixels` into the texture (batched, no CPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the upload fails.
    pub fn upload(&self, pixels: &[u8]) -> Result<(), VulkanError> {
        self.upload_with_mode(pixels, PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
    }

    /// Parameterized upload helper used by [`Self::upload`] and unit tests.
    #[allow(clippy::too_many_lines)]
    fn upload_with_mode(&self, pixels: &[u8], persistent_optimal: bool) -> Result<(), VulkanError> {
        if self.image == vk::Image::null() || pixels.is_empty() {
            return Ok(());
        }
        let _stamp = UseStamp(self);
        let target_layout = self.upload_target_layout_for(persistent_optimal);
        let full_backing = self.is_full_backing_image();
        let (base_arr_layer, base_z_off) = self.resolve_slice_layer_z(0, 0);
        if self.levels <= 1 && self.layers <= 1 {
            if full_backing {
                let initial_layout = self.settled_layout();
                let new = self.device.upload_image_bytes(
                    self.upload_image(),
                    initial_layout,
                    target_layout,
                    self.aspect,
                    self.gal_format,
                    self.vk_format,
                    self.width,
                    self.height,
                    self.depth,
                    self.base_level,
                    base_arr_layer,
                    base_z_off,
                    pixels,
                )?;
                self.transition_whole_image(new, target_layout)?;
            } else {
                let uniform = self.ensure_initialized_for_upload(persistent_optimal)?;
                self.device.upload_image_bytes(
                    self.upload_image(),
                    uniform,
                    uniform,
                    self.aspect,
                    self.gal_format,
                    self.vk_format,
                    self.width,
                    self.height,
                    self.depth,
                    self.base_level,
                    base_arr_layer,
                    base_z_off,
                    pixels,
                )?;
                self.layout.set(uniform);
            }
            return Ok(());
        }
        // Multi-mip / multi-layer upload: guest `convert_to_host_compatible_format`
        // lays out mip levels outer (`0..levels`), layers inner (`0..layers`),
        // with rows aligned to `HOST_STRIDE_ALIGNMENT` (4 bytes). Every
        // subresource starts in `initial_layout` and transitions in one batch;
        // do NOT reuse the returned layout of slice 0 as `old_layout` for slices 1..N.
        let guest_vk_fmt = match self.gal_format {
            Format::S8UintD24Unorm | Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
            _ => self.vk_format,
        };
        let needs_d24s8_split = matches!(
            self.gal_format,
            Format::S8UintD24Unorm | Format::D24UnormS8Uint
        ) && self.vk_format == vk::Format::D32_SFLOAT_S8_UINT;
        if !needs_d24s8_split {
            type UploadSlice<'a> = (u32, u32, i32, u32, u32, u32, &'a [u8]);
            let mut slices: Vec<UploadSlice<'_>> =
                Vec::with_capacity((self.levels * self.layers) as usize);
            let mut offset = 0usize;
            for level in 0..self.levels {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                let d = (self.depth >> level).max(1);
                let slice_len =
                    vk_format_aligned_image_byte_size(guest_vk_fmt, w, h) * (d as usize);
                for layer in 0..self.layers {
                    if offset + slice_len > pixels.len() {
                        break;
                    }
                    let arr_layer = if self.is_3d_image {
                        0
                    } else {
                        self.base_layer + layer
                    };
                    slices.push((
                        self.base_level + level,
                        arr_layer,
                        base_z_off,
                        w,
                        h,
                        d,
                        &pixels[offset..offset + slice_len],
                    ));
                    offset += slice_len;
                }
            }
            if !slices.is_empty() {
                let batch_base_layer = if self.is_3d_image { 0 } else { self.base_layer };
                let batch_layers = if self.is_3d_image { 1 } else { self.layers };
                if full_backing {
                    let initial_layout = self.settled_layout();
                    let final_layout = self.device.upload_image_subresources_batch(
                        self.upload_image(),
                        initial_layout,
                        target_layout,
                        self.aspect,
                        self.vk_format,
                        self.base_level,
                        self.levels,
                        batch_base_layer,
                        batch_layers,
                        &slices,
                    )?;
                    self.transition_whole_image(final_layout, target_layout)?;
                } else {
                    let uniform = self.ensure_initialized_for_upload(persistent_optimal)?;
                    self.device.upload_image_subresources_batch(
                        self.upload_image(),
                        uniform,
                        uniform,
                        self.aspect,
                        self.vk_format,
                        self.base_level,
                        self.levels,
                        batch_base_layer,
                        batch_layers,
                        &slices,
                    )?;
                    self.layout.set(uniform);
                }
                return Ok(());
            }
        }
        let expected_total: usize = (0..self.levels)
            .map(|level| {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                let d = (self.depth >> level).max(1);
                vk_format_aligned_image_byte_size(guest_vk_fmt, w, h)
                    * (d as usize)
                    * (self.layers as usize)
            })
            .sum();
        let covers_all_backing = full_backing && pixels.len() >= expected_total;
        let (initial_layout, slice_layout) = if covers_all_backing {
            (self.settled_layout(), target_layout)
        } else {
            let uniform = self.ensure_initialized_for_upload(persistent_optimal)?;
            (uniform, uniform)
        };
        let mut final_layout = initial_layout;
        let mut offset = 0usize;
        for level in 0..self.levels {
            let w = (self.width >> level).max(1);
            let h = (self.height >> level).max(1);
            let d = (self.depth >> level).max(1);
            let slice_len = vk_format_aligned_image_byte_size(guest_vk_fmt, w, h) * (d as usize);
            for layer in 0..self.layers {
                if offset + slice_len > pixels.len() {
                    break;
                }
                let arr_layer = if self.is_3d_image {
                    0
                } else {
                    self.base_layer + layer
                };
                let uploaded = self.device.upload_image_bytes(
                    self.upload_image(),
                    initial_layout,
                    slice_layout,
                    self.aspect,
                    self.gal_format,
                    self.vk_format,
                    w,
                    h,
                    d,
                    self.base_level + level,
                    arr_layer,
                    base_z_off,
                    &pixels[offset..offset + slice_len],
                );
                if uploaded.is_err() && offset > 0 && slice_layout != initial_layout {
                    // The slices are in two layouts now. None has contents to keep, since
                    // the upload was going to replace them all.
                    self.layout.set(vk::ImageLayout::UNDEFINED);
                }
                final_layout = uploaded?;
                offset += slice_len;
            }
        }
        if covers_all_backing {
            self.transition_whole_image(final_layout, target_layout)?;
        } else {
            self.layout.set(initial_layout);
        }
        Ok(())
    }

    /// Download the texture's host-aligned bytes across all mip levels and
    /// array layers (flushes pending GPU work first).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the download fails.
    pub fn download(&self) -> Result<Vec<u8>, VulkanError> {
        if self.image == vk::Image::null() {
            return Ok(Vec::new());
        }
        let uniform = self.ensure_initialized_for_partial_op()?;
        let (arr_layer, z_off) = self.resolve_slice_layer_z(0, 0);
        let (data, _) = self.stamp_download(|| {
            self.device.download_image_subresources(
                self.image,
                uniform,
                uniform,
                self.aspect,
                self.gal_format,
                self.vk_format,
                self.width,
                self.height,
                self.depth,
                self.base_level,
                self.levels,
                arr_layer,
                self.layers,
                z_off,
            )
        })?;
        self.layout.set(uniform);
        Ok(data)
    }

    /// Parameterized clear-zero helper used by [`ryujinx_graphics_gal::Texture::clear_zero`]
    /// and unit tests.
    fn clear_zero_with_mode(&self, persistent_optimal: bool) -> bool {
        if !ryujinx_graphics_gal::Texture::supports_clear_zero(self) {
            return false;
        }
        let _stamp = UseStamp(self);
        let full_backing = self.is_full_backing_image();
        let target_layout = if full_backing {
            self.upload_target_layout_for(persistent_optimal)
        } else {
            let Ok(uniform) = self.ensure_initialized_for_partial_op_mode(persistent_optimal)
            else {
                return false;
            };
            uniform
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .base_mip_level(self.base_level)
            .level_count(self.levels.max(1))
            .base_array_layer(if self.is_3d_image { 0 } else { self.base_layer })
            .layer_count(if self.is_3d_image {
                1
            } else {
                self.layers.max(1)
            });
        // Discard prior contents via `UNDEFINED` so the transition is valid even
        // if `record_batched` ends an open render pass or flushes a deferred clear
        // on this image before recording our barrier, while still ordering all
        // prior GPU writes before `TRANSFER_WRITE` to prevent WAW hazards.
        let image_stages = crate::device::image_access_stages(self.aspect);
        let src_access = vk::AccessFlags::MEMORY_WRITE;
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let (dst_stage, dst_access) = layout_stage_and_access(target_layout, self.aspect, false);
        let to_target = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(target_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let dev = self.device.device();
        let image = self.image;
        let is_color = self.aspect.contains(vk::ImageAspectFlags::COLOR);
        let is_int = self.gal_format.is_int();
        if self
            .device
            .record_batched(|cmd| {
                // SAFETY: `cmd` is recording outside any render pass (`record_batched`),
                // `image` is a live non-sparse non-compressed image with `TRANSFER_DST`
                // usage, and `range` matches its aspect/levels/layers.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        image_stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_dst],
                    );
                    if is_color {
                        let clear_val = if is_int {
                            vk::ClearColorValue {
                                uint32: [0, 0, 0, 0],
                            }
                        } else {
                            vk::ClearColorValue {
                                float32: [0.0, 0.0, 0.0, 0.0],
                            }
                        };
                        dev.cmd_clear_color_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            &[range],
                        );
                    } else {
                        let clear_val = vk::ClearDepthStencilValue {
                            depth: 0.0,
                            stencil: 0,
                        };
                        dev.cmd_clear_depth_stencil_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            &[range],
                        );
                    }
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_target],
                    );
                }
            })
            .is_err()
        {
            return false;
        }
        self.set_layout(target_layout);
        true
    }

    /// Parameterized single-slice upload preserving the whole-image uniform
    /// layout invariant.
    fn set_data_layer_level_with_mode(
        &self,
        data: &[u8],
        layer: i32,
        level: i32,
        persistent_optimal: bool,
    ) -> Result<(), VulkanError> {
        if self.image == vk::Image::null() {
            return Ok(());
        }
        let _stamp = UseStamp(self);
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        let (backing_levels, backing_layers) = self.layout.backing_subresource_counts();
        if backing_levels == 1
            && backing_layers == 1
            && self.settled_layout() == vk::ImageLayout::UNDEFINED
        {
            let target = self.upload_target_layout_for(persistent_optimal);
            let new = self.device.upload_image_bytes(
                self.upload_image(),
                vk::ImageLayout::UNDEFINED,
                target,
                self.aspect,
                self.gal_format,
                self.vk_format,
                w,
                h,
                1,
                self.base_level + lvl,
                arr_layer,
                z_off,
                data,
            )?;
            self.transition_whole_image(new, target)?;
            return Ok(());
        }
        let uniform = self.ensure_initialized_for_upload(persistent_optimal)?;
        self.device.upload_image_bytes(
            self.upload_image(),
            uniform,
            uniform,
            self.aspect,
            self.gal_format,
            self.vk_format,
            w,
            h,
            1,
            self.base_level + lvl,
            arr_layer,
            z_off,
            data,
        )?;
        self.layout.set(uniform);
        Ok(())
    }

    /// Whether the texels of this color texture can be read, or written if `is_dst`, as
    /// raw integers by the shaders that copy between sample counts.
    fn supports_raw_uint_copy(&self, is_dst: bool) -> bool {
        let writes_storage = is_dst && self.samples == vk::SampleCountFlags::TYPE_1;
        crate::msaa_copy::raw_uint_format_for_bpp(vk_format_block_info(self.vk_format).2)
            .is_none_or(|raw| self.allows_view_format(raw))
            && (!writes_storage || self.image_usage.contains(vk::ImageUsageFlags::STORAGE))
    }

    /// Parameterized single-slice copy preserving the whole-image uniform
    /// layout invariant on both `self` and `dest`.
    #[allow(clippy::too_many_lines)]
    fn copy_to_layer_with_mode(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
        persistent_optimal: bool,
    ) {
        if self.image == vk::Image::null() || dest.image == vk::Image::null() {
            return;
        }
        let _stamps = (UseStamp(self), UseStamp(dest));
        let s_lvl = u32::try_from(src_level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let d_lvl = u32::try_from(dst_level)
            .unwrap_or(0)
            .min(dest.levels.saturating_sub(1));
        let (s_arr, s_z) = self.resolve_slice_layer_z(src_layer, s_lvl);
        let (d_arr, d_z) = dest.resolve_slice_layer_z(dst_layer, d_lvl);

        let sw = (self.width >> s_lvl).max(1);
        let sh = (self.height >> s_lvl).max(1);
        let dw = (dest.width >> d_lvl).max(1);
        let dh = (dest.height >> d_lvl).max(1);

        let (sbw, sbh, sbpb) = vk_format_block_info(self.vk_format);
        let (dbw, dbh, dbpb) = vk_format_block_info(dest.vk_format);

        if self.samples != dest.samples {
            // Tegra X1 MSAA <-> Non-MSAA sample pack/unpack copy
            // (mirrors C# `TextureView.CopyTo` -> `HelperShader.CopyMSToNonMS` / `CopyNonMSToMS`).
            let is_color = self.aspect.contains(vk::ImageAspectFlags::COLOR);
            if is_color != dest.aspect.contains(vk::ImageAspectFlags::COLOR) {
                return;
            }
            if is_color && sbpb != dbpb {
                return;
            }
            if is_color
                && !(self.supports_raw_uint_copy(false) && dest.supports_raw_uint_copy(true))
            {
                tracing::error!(
                    src_format = ?self.vk_format,
                    dst_format = ?dest.vk_format,
                    "MSAA copy skipped: an image was created without support for it"
                );
                return;
            }
            let src_uniform = self
                .ensure_initialized_for_partial_op_mode(persistent_optimal)
                .expect("init msaa copy src");
            let (dst_in_layout, dst_post_layout) = {
                let (dl, da) = dest.layout.backing_subresource_counts();
                if dl == 1 && da == 1 && dest.settled_layout() == vk::ImageLayout::UNDEFINED {
                    (
                        vk::ImageLayout::UNDEFINED,
                        dest.upload_target_layout_for(persistent_optimal),
                    )
                } else {
                    let u = dest
                        .ensure_initialized_for_partial_op_mode(persistent_optimal)
                        .expect("init msaa copy dst");
                    (u, u)
                }
            };
            let src_slice = crate::msaa_copy::MsaaCopySlice {
                image: self.image,
                layout: src_uniform,
                post_layout: src_uniform,
                aspect: self.aspect,
                vk_format: self.vk_format,
                bytes_per_pixel: sbpb,
                requested_samples: self.requested_samples,
                samples: self.samples,
                level: self.base_level + s_lvl,
                layer: if self.is_3d_image {
                    u32::try_from(s_z).unwrap_or(0)
                } else {
                    s_arr
                },
                width: sw,
                height: sh,
                is_3d: self.is_3d_image,
            };
            let dst_slice = crate::msaa_copy::MsaaCopySlice {
                image: dest.image,
                layout: dst_in_layout,
                post_layout: dst_post_layout,
                aspect: dest.aspect,
                vk_format: dest.vk_format,
                bytes_per_pixel: dbpb,
                requested_samples: dest.requested_samples,
                samples: dest.samples,
                level: dest.base_level + d_lvl,
                layer: if dest.is_3d_image {
                    u32::try_from(d_z).unwrap_or(0)
                } else {
                    d_arr
                },
                width: dw,
                height: dh,
                is_3d: dest.is_3d_image,
            };
            if self.samples != vk::SampleCountFlags::TYPE_1
                && dest.samples == vk::SampleCountFlags::TYPE_1
            {
                crate::msaa_copy::copy_ms_to_non_ms(&self.device, &src_slice, &dst_slice)
                    .expect("VulkanTexture::copy_to_layer copy_ms_to_non_ms");
                self.set_layout(src_uniform);
                dest.set_layout(dst_post_layout);
            } else if self.samples == vk::SampleCountFlags::TYPE_1
                && dest.samples != vk::SampleCountFlags::TYPE_1
            {
                crate::msaa_copy::copy_non_ms_to_ms(&self.device, &src_slice, &dst_slice)
                    .expect("VulkanTexture::copy_to_layer copy_non_ms_to_ms");
                self.set_layout(src_uniform);
                dest.set_layout(dst_post_layout);
            }
            return;
        }

        if self.aspect != dest.aspect {
            let single_aspect_ok = (self.aspect == vk::ImageAspectFlags::DEPTH
                && dest.aspect == vk::ImageAspectFlags::COLOR)
                || (self.aspect == vk::ImageAspectFlags::COLOR
                    && dest.aspect == vk::ImageAspectFlags::DEPTH);
            if single_aspect_ok && sbpb == dbpb && sbw == 1 && sbh == 1 && dbw == 1 && dbh == 1 {
                let width = sw.min(dw);
                let height = sh.min(dh);
                if width > 0 && height > 0 {
                    let src_uniform = self
                        .ensure_initialized_for_partial_op_mode(persistent_optimal)
                        .expect("init copy_image_via_buffer src");
                    let dst_uniform = dest
                        .ensure_initialized_for_partial_op_mode(persistent_optimal)
                        .expect("init copy_image_via_buffer dst");
                    self.device
                        .copy_image_via_buffer(
                            self.image,
                            src_uniform,
                            src_uniform,
                            self.aspect,
                            self.base_level + s_lvl,
                            s_arr,
                            s_z,
                            dest.image,
                            dst_uniform,
                            dst_uniform,
                            dest.aspect,
                            dest.base_level + d_lvl,
                            d_arr,
                            d_z,
                            width,
                            height,
                            sbpb,
                        )
                        .expect("VulkanTexture::copy_to_layer depth<->color via buffer");
                    self.layout.set(src_uniform);
                    dest.layout.set(dst_uniform);
                }
                return;
            }
            return;
        }
        if sbpb != dbpb {
            return;
        }
        // Vulkan `vkCmdCopyImage` specifies extent in source texels; ensure the
        // destination can fit the converted block extent.
        let max_src_width = dw.div_ceil(dbw).saturating_mul(sbw);
        let max_src_height = dh.div_ceil(dbh).saturating_mul(sbh);
        let width = sw.min(max_src_width);
        let height = sh.min(max_src_height);
        if width == 0 || height == 0 {
            return;
        }
        let src_uniform = self
            .ensure_initialized_for_partial_op_mode(persistent_optimal)
            .expect("init copy_image src");
        let dst_uniform = dest
            .ensure_initialized_for_partial_op_mode(persistent_optimal)
            .expect("init copy_image dst");
        self.device
            .copy_image(
                self.image,
                src_uniform,
                src_uniform,
                self.aspect,
                self.base_level + s_lvl,
                s_arr,
                s_z,
                dest.image,
                dst_uniform,
                dst_uniform,
                dest.aspect,
                dest.base_level + d_lvl,
                d_arr,
                d_z,
                width,
                height,
                1,
            )
            .expect("VulkanTexture::copy_to");
        self.layout.set(src_uniform);
        dest.layout.set(dst_uniform);
    }
}

/// GAL `Texture` for `VulkanTexture`.
#[allow(clippy::missing_panics_doc)] // Trait methods; panics are fatal GPU errors.
impl ryujinx_graphics_gal::Texture for VulkanTexture {
    fn width(&self) -> i32 {
        i32::try_from(self.width).unwrap_or(i32::MAX)
    }

    fn height(&self) -> i32 {
        i32::try_from(self.height).unwrap_or(i32::MAX)
    }

    fn get_data(&self) -> Vec<u8> {
        self.download().expect("texture download")
    }

    fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8> {
        if self.image == vk::Image::null() {
            return Vec::new();
        }
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        let uniform = self
            .ensure_initialized_for_partial_op()
            .expect("init for get_data_layer_level");
        let (data, _) = self
            .stamp_download(|| {
                self.device.download_image_bytes(
                    self.image,
                    uniform,
                    uniform,
                    self.aspect,
                    self.gal_format,
                    self.vk_format,
                    w,
                    h,
                    1,
                    self.base_level + lvl,
                    arr_layer,
                    z_off,
                )
            })
            .expect("texture download layer/level");
        self.layout.set(uniform);
        data
    }

    fn set_data(&self, data: Vec<u8>) {
        self.upload(&data).expect("texture upload");
    }

    fn has_storage_usage(&self) -> bool {
        self.backing
            .as_ref()
            .is_none_or(|backing| !backing.omits_storage)
    }

    fn has_unrestricted_views(&self) -> bool {
        self.backing
            .as_ref()
            .is_none_or(|backing| backing.allowed_view_formats.is_empty())
    }

    fn is_system_memory(&self) -> bool {
        self.backing.as_ref().is_some_and(|b| {
            b.allocation.as_ref().is_some_and(|a| {
                !a.memory_properties()
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
        })
    }

    fn supports_clear_zero(&self) -> bool {
        let (bw, bh, _) = vk_format_block_info(self.vk_format);
        let combined_ds = matches!(
            self.vk_format,
            vk::Format::D16_UNORM_S8_UINT
                | vk::Format::D24_UNORM_S8_UINT
                | vk::Format::D32_SFLOAT_S8_UINT
        );
        if self.image == vk::Image::null()
            || !self.image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
            || self.samples != vk::SampleCountFlags::TYPE_1
            || bw > 1
            || bh > 1
            || self.vk_format == vk::Format::E5B9G9R9_UFLOAT_PACK32
            || (self.is_3d_image && self.view_type != vk::ImageViewType::TYPE_3D)
            || (combined_ds
                && !self
                    .aspect
                    .contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL))
        {
            return false;
        }
        self.backing
            .as_ref()
            .is_some_and(|b| b.sparse.is_none() && b.image_vk_format == self.vk_format)
    }

    fn clear_zero(&self) -> bool {
        self.clear_zero_with_mode(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
    }

    fn set_data_slice(&self, data: &[u8]) {
        self.upload(data).expect("texture upload");
    }

    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32) {
        self.set_data_layer_level_with_mode(&data, layer, level, PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
            .expect("texture upload layer/level");
    }

    fn release(&self) {
        // Backing resources are deferred-freed in `Drop`.
    }

    #[allow(clippy::too_many_lines)]
    fn copy_to(&self, dest: &Self, first_layer: i32, first_level: i32) {
        if self.image == vk::Image::null() || dest.image == vk::Image::null() {
            return;
        }
        let dst_first_lvl = u32::try_from(first_level).unwrap_or(0);
        let dst_first_lyr = u32::try_from(first_layer).unwrap_or(0);
        let avail_dst_lvls = dest.levels.saturating_sub(dst_first_lvl).max(1);
        let level_count = self.levels.min(avail_dst_lvls).max(1);

        let (sbw, sbh, sbpb) = vk_format_block_info(self.vk_format);
        let (dbw, dbh, dbpb) = vk_format_block_info(dest.vk_format);

        // MSAA pack/unpack, mismatched aspects (depth <-> color via staging
        // buffer), or self-copies (which may alias subresources) use the
        // per-slice path.
        if self.samples != dest.samples || self.aspect != dest.aspect || self.image == dest.image {
            for lvl in 0..level_count {
                let dst_lvl = dst_first_lvl.saturating_add(lvl);
                let src_slices = if self.is_3d_image {
                    (self.depth >> lvl).max(1)
                } else {
                    self.layers.max(1)
                };
                let dst_total_slices = if dest.is_3d_image {
                    (dest.depth >> dst_lvl).max(1)
                } else {
                    dest.layers.max(1)
                };
                let dst_avail = dst_total_slices.saturating_sub(dst_first_lyr).max(1);
                let slice_count = src_slices.min(dst_avail).max(1);
                for slice in 0..slice_count {
                    self.copy_to_layer(
                        dest,
                        i32::try_from(slice).unwrap_or(0),
                        i32::try_from(dst_first_lyr.saturating_add(slice)).unwrap_or(0),
                        i32::try_from(lvl).unwrap_or(0),
                        i32::try_from(dst_lvl).unwrap_or(0),
                    );
                }
            }
            return;
        }
        if sbpb != dbpb {
            return;
        }

        let mut regions: Vec<vk::ImageCopy> =
            Vec::with_capacity(usize::try_from(level_count).unwrap_or(1));
        let mut src_min_lvl = u32::MAX;
        let mut src_max_lvl = 0u32;
        let mut dst_min_lvl = u32::MAX;
        let mut dst_max_lvl = 0u32;
        let mut src_min_lyr = u32::MAX;
        let mut src_max_lyr = 0u32;
        let mut dst_min_lyr = u32::MAX;
        let mut dst_max_lyr = 0u32;

        for lvl in 0..level_count {
            let s_lvl = lvl.min(self.levels.saturating_sub(1));
            let d_lvl = dst_first_lvl
                .saturating_add(lvl)
                .min(dest.levels.saturating_sub(1));
            let sw = (self.width >> s_lvl).max(1);
            let sh = (self.height >> s_lvl).max(1);
            let dw = (dest.width >> d_lvl).max(1);
            let dh = (dest.height >> d_lvl).max(1);
            let max_src_width = dw.div_ceil(dbw).saturating_mul(sbw);
            let max_src_height = dh.div_ceil(dbh).saturating_mul(sbh);
            let width = sw.min(max_src_width);
            let height = sh.min(max_src_height);
            if width == 0 || height == 0 {
                continue;
            }
            let src_slices = if self.is_3d_image {
                (self.depth >> s_lvl).max(1)
            } else {
                self.layers.max(1)
            };
            let dst_total_slices = if dest.is_3d_image {
                (dest.depth >> d_lvl).max(1)
            } else {
                dest.layers.max(1)
            };
            let dst_avail = dst_total_slices.saturating_sub(dst_first_lyr).max(1);
            let slice_count = src_slices.min(dst_avail).max(1);
            let src_mip = self.base_level + s_lvl;
            let dst_mip = dest.base_level + d_lvl;
            src_min_lvl = src_min_lvl.min(src_mip);
            src_max_lvl = src_max_lvl.max(src_mip + 1);
            dst_min_lvl = dst_min_lvl.min(dst_mip);
            dst_max_lvl = dst_max_lvl.max(dst_mip + 1);

            if !self.is_3d_image
                && !dest.is_3d_image
                && dst_first_lyr.saturating_add(slice_count) <= dest.layers.max(1)
            {
                let (s_arr, _) = self.resolve_slice_layer_z(0, s_lvl);
                let (d_arr, _) =
                    dest.resolve_slice_layer_z(i32::try_from(dst_first_lyr).unwrap_or(0), d_lvl);
                src_min_lyr = src_min_lyr.min(s_arr);
                src_max_lyr = src_max_lyr.max(s_arr + slice_count);
                dst_min_lyr = dst_min_lyr.min(d_arr);
                dst_max_lyr = dst_max_lyr.max(d_arr + slice_count);
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(self.aspect)
                                .mip_level(src_mip)
                                .base_array_layer(s_arr)
                                .layer_count(slice_count),
                        )
                        .src_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .dst_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(dest.aspect)
                                .mip_level(dst_mip)
                                .base_array_layer(d_arr)
                                .layer_count(slice_count),
                        )
                        .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        }),
                );
            } else if self.is_3d_image
                && dest.is_3d_image
                && self.base_layer == 0
                && dest.base_layer == 0
                && dst_first_lyr.saturating_add(slice_count) <= dst_total_slices
            {
                let (_, s_z) = self.resolve_slice_layer_z(0, s_lvl);
                let (_, d_z) =
                    dest.resolve_slice_layer_z(i32::try_from(dst_first_lyr).unwrap_or(0), d_lvl);
                src_min_lyr = 0;
                src_max_lyr = src_max_lyr.max(1);
                dst_min_lyr = 0;
                dst_max_lyr = dst_max_lyr.max(1);
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(self.aspect)
                                .mip_level(src_mip)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .src_offset(vk::Offset3D { x: 0, y: 0, z: s_z })
                        .dst_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(dest.aspect)
                                .mip_level(dst_mip)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .dst_offset(vk::Offset3D { x: 0, y: 0, z: d_z })
                        .extent(vk::Extent3D {
                            width,
                            height,
                            depth: slice_count,
                        }),
                );
            } else {
                for slice in 0..slice_count {
                    let (s_arr, s_z) =
                        self.resolve_slice_layer_z(i32::try_from(slice).unwrap_or(0), s_lvl);
                    let (d_arr, d_z) = dest.resolve_slice_layer_z(
                        i32::try_from(dst_first_lyr.saturating_add(slice)).unwrap_or(0),
                        d_lvl,
                    );
                    src_min_lyr = src_min_lyr.min(s_arr);
                    src_max_lyr = src_max_lyr.max(s_arr + 1);
                    dst_min_lyr = dst_min_lyr.min(d_arr);
                    dst_max_lyr = dst_max_lyr.max(d_arr + 1);
                    regions.push(
                        vk::ImageCopy::default()
                            .src_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(self.aspect)
                                    .mip_level(src_mip)
                                    .base_array_layer(s_arr)
                                    .layer_count(1),
                            )
                            .src_offset(vk::Offset3D { x: 0, y: 0, z: s_z })
                            .dst_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(dest.aspect)
                                    .mip_level(dst_mip)
                                    .base_array_layer(d_arr)
                                    .layer_count(1),
                            )
                            .dst_offset(vk::Offset3D { x: 0, y: 0, z: d_z })
                            .extent(vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            }),
                    );
                }
            }
        }
        if regions.is_empty() {
            return;
        }

        let _stamps = (UseStamp(self), UseStamp(dest));
        let src_uniform = self
            .ensure_initialized_for_partial_op_mode(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
            .expect("init copy_to src");
        let dst_uniform = dest
            .ensure_initialized_for_partial_op_mode(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
            .expect("init copy_to dst");

        let src_range = vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .base_mip_level(src_min_lvl)
            .level_count(src_max_lvl - src_min_lvl)
            .base_array_layer(src_min_lyr)
            .layer_count(src_max_lyr - src_min_lyr);
        let dst_range = vk::ImageSubresourceRange::default()
            .aspect_mask(dest.aspect)
            .base_mip_level(dst_min_lvl)
            .level_count(dst_max_lvl - dst_min_lvl)
            .base_array_layer(dst_min_lyr)
            .layer_count(dst_max_lyr - dst_min_lyr);

        let pre_stages = crate::device::image_access_stages(self.aspect | dest.aspect);
        let (post_dst_stage_s, post_dst_acc_s) =
            layout_stage_and_access(src_uniform, self.aspect, false);
        let (post_dst_stage_d, post_dst_acc_d) =
            layout_stage_and_access(dst_uniform, dest.aspect, false);

        let pre_barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(src_uniform)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.image)
                .subresource_range(src_range)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(dst_uniform)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dest.image)
                .subresource_range(dst_range)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
        ];
        let post_barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(src_uniform)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.image)
                .subresource_range(src_range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(post_dst_acc_s),
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(dst_uniform)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dest.image)
                .subresource_range(dst_range)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(post_dst_acc_d),
        ];
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_img_transfer();
        }
        let dev = self.device.device();
        self.device
            .record_batched(|cmd| {
                // SAFETY: `cmd` is recording outside a render pass; both images are
                // distinct and live, and all regions lie within their subresources.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        pre_stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &pre_barriers,
                    );
                    dev.cmd_copy_image(
                        cmd,
                        self.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dest.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &regions,
                    );
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        post_dst_stage_s | post_dst_stage_d,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &post_barriers,
                    );
                }
            })
            .expect("VulkanTexture::copy_to");
        self.layout.set(src_uniform);
        dest.layout.set(dst_uniform);
    }

    fn copy_to_layer(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    ) {
        self.copy_to_layer_with_mode(
            dest,
            src_layer,
            dst_layer,
            src_level,
            dst_level,
            PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE,
        );
    }

    #[allow(clippy::too_many_lines)]
    fn copy_to_region(
        &self,
        dest: &Self,
        src_region: ryujinx_graphics_gal::types::Extents2D,
        dst_region: ryujinx_graphics_gal::types::Extents2D,
        linear_filter: bool,
    ) {
        if self.image == vk::Image::null() || dest.image == vk::Image::null() {
            return;
        }
        if self.aspect != dest.aspect {
            return;
        }
        let src_w = i32::try_from(self.width).unwrap_or(i32::MAX);
        let src_h = i32::try_from(self.height).unwrap_or(i32::MAX);
        let dst_w = i32::try_from(dest.width).unwrap_or(i32::MAX);
        let dst_h = i32::try_from(dest.height).unwrap_or(i32::MAX);
        let clamp = |ext: ryujinx_graphics_gal::types::Extents2D, max_w: i32, max_h: i32| {
            [
                ext.x1.clamp(0, max_w),
                ext.y1.clamp(0, max_h),
                ext.x2.clamp(0, max_w),
                ext.y2.clamp(0, max_h),
            ]
        };
        let src_ext = clamp(src_region, src_w, src_h);
        let dst_ext = clamp(dst_region, dst_w, dst_h);
        if src_ext[0] == src_ext[2]
            || src_ext[1] == src_ext[3]
            || dst_ext[0] == dst_ext[2]
            || dst_ext[1] == dst_ext[3]
        {
            return;
        }
        let _stamps = (UseStamp(self), UseStamp(dest));
        let (s_arr, s_z) = self.resolve_slice_layer_z(0, 0);
        let (d_arr, d_z) = dest.resolve_slice_layer_z(0, 0);
        let is_one_to_one = src_ext[2] > src_ext[0]
            && src_ext[3] > src_ext[1]
            && dst_ext[2] > dst_ext[0]
            && dst_ext[3] > dst_ext[1]
            && (src_ext[2] - src_ext[0]) == (dst_ext[2] - dst_ext[0])
            && (src_ext[3] - src_ext[1]) == (dst_ext[3] - dst_ext[1]);

        // Multisampled color resolve (`src.samples > 1 -> dest.samples == 1`).
        // `vkCmdBlitImage` forbids multisampled images; resolve directly when
        // 1:1 with matching formats, or via a transient 1x image + blit when
        // scaling, flipping, or converting formats.
        if self.samples != dest.samples {
            if self.samples != vk::SampleCountFlags::TYPE_1
                && dest.samples == vk::SampleCountFlags::TYPE_1
                && self.aspect == vk::ImageAspectFlags::COLOR
            {
                if is_one_to_one && self.vk_format == dest.vk_format {
                    let src_uniform = self
                        .ensure_initialized_for_partial_op()
                        .expect("init resolve src");
                    let dst_uniform = dest
                        .ensure_initialized_for_partial_op()
                        .expect("init resolve dst");
                    let w = u32::try_from(src_ext[2] - src_ext[0]).unwrap_or(1);
                    let h = u32::try_from(src_ext[3] - src_ext[1]).unwrap_or(1);
                    self.device
                        .resolve_image(
                            (
                                self.image,
                                src_uniform,
                                self.base_level,
                                s_arr,
                                src_ext[0],
                                src_ext[1],
                                s_z,
                            ),
                            (
                                dest.image,
                                dst_uniform,
                                dest.base_level,
                                d_arr,
                                dst_ext[0],
                                dst_ext[1],
                                d_z,
                            ),
                            src_uniform,
                            dst_uniform,
                            w,
                            h,
                            1,
                        )
                        .expect("VulkanTexture::copy_to_region resolve");
                    self.layout.set(src_uniform);
                    dest.layout.set(dst_uniform);
                } else if !vk_format_is_compressed(self.vk_format)
                    && !vk_format_is_compressed(dest.vk_format)
                {
                    let min_x = src_ext[0].min(src_ext[2]);
                    let min_y = src_ext[1].min(src_ext[3]);
                    let max_x = src_ext[0].max(src_ext[2]);
                    let max_y = src_ext[1].max(src_ext[3]);
                    let rw = u32::try_from(max_x - min_x).unwrap_or(1).max(1);
                    let rh = u32::try_from(max_y - min_y).unwrap_or(1).max(1);
                    if let Ok((tmp_img, tmp_alloc)) = self.device.create_image_2d(
                        rw,
                        rh,
                        1,
                        vk::ImageType::TYPE_2D,
                        self.vk_format,
                        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                        1,
                        1,
                        vk::SampleCountFlags::TYPE_1,
                        vk::ImageCreateFlags::empty(),
                    ) {
                        let src_uniform = self
                            .ensure_initialized_for_partial_op()
                            .expect("init temp resolve src");
                        let dst_uniform = dest
                            .ensure_initialized_for_partial_op()
                            .expect("init temp resolve dst");
                        self.device
                            .resolve_image(
                                (
                                    self.image,
                                    src_uniform,
                                    self.base_level,
                                    s_arr,
                                    min_x,
                                    min_y,
                                    s_z,
                                ),
                                (tmp_img, vk::ImageLayout::UNDEFINED, 0, 0, 0, 0, 0),
                                src_uniform,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                rw,
                                rh,
                                1,
                            )
                            .expect("VulkanTexture::copy_to_region temp resolve");
                        let tmp_src_ext = [
                            src_ext[0] - min_x,
                            src_ext[1] - min_y,
                            src_ext[2] - min_x,
                            src_ext[3] - min_y,
                        ];
                        let allow_linear = linear_filter
                            && !vk_format_is_integer(self.vk_format)
                            && !vk_format_is_integer(dest.vk_format);
                        self.device
                            .blit_image_to_layouts(
                                (
                                    tmp_img,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    vk::ImageAspectFlags::COLOR,
                                    0,
                                    0,
                                    0,
                                ),
                                (
                                    dest.image,
                                    dst_uniform,
                                    dest.aspect,
                                    dest.base_level,
                                    d_arr,
                                    d_z,
                                ),
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                dst_uniform,
                                tmp_src_ext,
                                dst_ext,
                                allow_linear,
                            )
                            .expect("VulkanTexture::copy_to_region resolved blit");
                        defer_image_drop(&self.device, tmp_img, Some(tmp_alloc));
                        self.layout.set(src_uniform);
                        dest.layout.set(dst_uniform);
                    }
                }
            }
            return;
        }

        // Exact 1:1 non-flipped same-format copies can use `vkCmdCopyImage`,
        // which works for MSAA-to-MSAA, compressed, integer, depth/stencil,
        // and same-texel-size format-reinterpreted views.
        let src_img_fmt = self
            .backing
            .as_ref()
            .map_or(self.vk_format, |b| b.image_vk_format);
        let dst_img_fmt = dest
            .backing
            .as_ref()
            .map_or(dest.vk_format, |b| b.image_vk_format);
        if is_one_to_one
            && self.vk_format == dest.vk_format
            && vk_format_block_info(src_img_fmt) == vk_format_block_info(dst_img_fmt)
        {
            let src_uniform = self
                .ensure_initialized_for_partial_op()
                .expect("init copy_to_region src");
            let dst_uniform = dest
                .ensure_initialized_for_partial_op()
                .expect("init copy_to_region dst");
            let w = u32::try_from(src_ext[2] - src_ext[0]).unwrap_or(1);
            let h = u32::try_from(src_ext[3] - src_ext[1]).unwrap_or(1);
            self.device
                .copy_image_region(
                    (
                        self.image,
                        src_uniform,
                        self.aspect,
                        self.base_level,
                        s_arr,
                        src_ext[0],
                        src_ext[1],
                        s_z,
                    ),
                    (
                        dest.image,
                        dst_uniform,
                        dest.aspect,
                        dest.base_level,
                        d_arr,
                        dst_ext[0],
                        dst_ext[1],
                        d_z,
                    ),
                    src_uniform,
                    dst_uniform,
                    w,
                    h,
                    1,
                )
                .expect("VulkanTexture::copy_to_region copy");
            self.layout.set(src_uniform);
            dest.layout.set(dst_uniform);
            return;
        }

        if self.samples != vk::SampleCountFlags::TYPE_1
            || vk_format_is_compressed(self.vk_format)
            || vk_format_is_compressed(dest.vk_format)
        {
            return;
        }
        // Verify Vulkan format properties support `vkCmdBlitImage` (e.g., depth/stencil
        // or exotic formats may lack BLIT_SRC/BLIT_DST on some drivers).
        // SAFETY: instance and physical device handles are live for `self.device`'s lifetime.
        let (src_props, dst_props) = unsafe {
            let inst = self.device.instance();
            let pd = self.device.physical_device();
            (
                inst.get_physical_device_format_properties(pd, self.vk_format),
                inst.get_physical_device_format_properties(pd, dest.vk_format),
            )
        };
        if !src_props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::BLIT_SRC)
            || !dst_props
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::BLIT_DST)
        {
            return;
        }
        let allow_linear = linear_filter
            && self.aspect == vk::ImageAspectFlags::COLOR
            && !vk_format_is_integer(self.vk_format)
            && !vk_format_is_integer(dest.vk_format)
            && src_props
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
        let src_uniform = self
            .ensure_initialized_for_partial_op()
            .expect("init blit src");
        let dst_uniform = dest
            .ensure_initialized_for_partial_op()
            .expect("init blit dst");
        // `vkCmdBlitImage` always uses each `VkImage`'s creation format rather
        // than the `VkImageView` format. Whenever `src` or `dest` is a
        // format-reinterpreted view (e.g. `A2B10G10R10_UNORM` over a
        // `B10G11R11_UFLOAT` backing image, or `UNORM` over `SRGB`), stage the
        // raw bits through a cached scratch `VkImage` created with the view's
        // format via `vkCmdCopyImage` so `vkCmdBlitImage` filters and converts
        // using the exact guest view format.
        let src_reinterpreted = self.aspect == vk::ImageAspectFlags::COLOR
            && self.backing.as_ref().is_some_and(|b| {
                b.image_vk_format != self.vk_format
                    && vk_format_block_info(b.image_vk_format)
                        == vk_format_block_info(self.vk_format)
            });
        let dst_reinterpreted = dest.aspect == vk::ImageAspectFlags::COLOR
            && dest.backing.as_ref().is_some_and(|b| {
                b.image_vk_format != dest.vk_format
                    && vk_format_block_info(b.image_vk_format)
                        == vk_format_block_info(dest.vk_format)
            });

        let (blit_src, blit_src_ext) = if src_reinterpreted {
            let sx = src_ext[0].min(src_ext[2]);
            let sy = src_ext[1].min(src_ext[3]);
            let sw = (src_ext[2] - src_ext[0]).unsigned_abs().max(1);
            let sh = (src_ext[3] - src_ext[1]).unsigned_abs().max(1);
            self.backing
                .as_ref()
                .and_then(|b| b.get_or_alloc_blit_scratch(false, sw, sh, self.vk_format))
                .map_or_else(
                    || {
                        (
                            (
                                self.image,
                                src_uniform,
                                self.aspect,
                                self.base_level,
                                s_arr,
                                s_z,
                            ),
                            src_ext,
                        )
                    },
                    |scratch_img| {
                        self.device
                            .copy_image_region(
                                (
                                    self.image,
                                    src_uniform,
                                    self.aspect,
                                    self.base_level,
                                    s_arr,
                                    sx,
                                    sy,
                                    s_z,
                                ),
                                (
                                    scratch_img,
                                    vk::ImageLayout::GENERAL,
                                    vk::ImageAspectFlags::COLOR,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ),
                                src_uniform,
                                vk::ImageLayout::GENERAL,
                                sw,
                                sh,
                                1,
                            )
                            .expect("VulkanTexture::copy_to_region src reinterpret copy");
                        (
                            (
                                scratch_img,
                                vk::ImageLayout::GENERAL,
                                vk::ImageAspectFlags::COLOR,
                                0,
                                0,
                                0,
                            ),
                            [
                                src_ext[0] - sx,
                                src_ext[1] - sy,
                                src_ext[2] - sx,
                                src_ext[3] - sy,
                            ],
                        )
                    },
                )
        } else {
            (
                (
                    self.image,
                    src_uniform,
                    self.aspect,
                    self.base_level,
                    s_arr,
                    s_z,
                ),
                src_ext,
            )
        };

        if dst_reinterpreted {
            let bw = (dst_ext[2] - dst_ext[0]).unsigned_abs().max(1);
            let bh = (dst_ext[3] - dst_ext[1]).unsigned_abs().max(1);
            let dx = dst_ext[0].min(dst_ext[2]);
            let dy = dst_ext[1].min(dst_ext[3]);
            if let Some(scratch_img) = dest
                .backing
                .as_ref()
                .and_then(|b| b.get_or_alloc_blit_scratch(true, bw, bh, dest.vk_format))
            {
                let width_i = i32::try_from(bw).unwrap_or(i32::MAX);
                let height_i = i32::try_from(bh).unwrap_or(i32::MAX);
                let scratch_ext = [
                    if dst_ext[0] <= dst_ext[2] { 0 } else { width_i },
                    if dst_ext[1] <= dst_ext[3] {
                        0
                    } else {
                        height_i
                    },
                    if dst_ext[0] <= dst_ext[2] { width_i } else { 0 },
                    if dst_ext[1] <= dst_ext[3] {
                        height_i
                    } else {
                        0
                    },
                ];
                self.device
                    .blit_image_to_layouts(
                        blit_src,
                        (
                            scratch_img,
                            vk::ImageLayout::GENERAL,
                            vk::ImageAspectFlags::COLOR,
                            0,
                            0,
                            0,
                        ),
                        blit_src.1,
                        vk::ImageLayout::GENERAL,
                        blit_src_ext,
                        scratch_ext,
                        allow_linear,
                    )
                    .expect("VulkanTexture::copy_to_region dst reinterpret blit");
                self.device
                    .copy_image_region(
                        (
                            scratch_img,
                            vk::ImageLayout::GENERAL,
                            vk::ImageAspectFlags::COLOR,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ),
                        (
                            dest.image,
                            dst_uniform,
                            dest.aspect,
                            dest.base_level,
                            d_arr,
                            dx,
                            dy,
                            d_z,
                        ),
                        vk::ImageLayout::GENERAL,
                        dst_uniform,
                        bw,
                        bh,
                        1,
                    )
                    .expect("VulkanTexture::copy_to_region dst reinterpret copy");
                self.layout.set(src_uniform);
                dest.layout.set(dst_uniform);
                return;
            }
        }
        self.device
            .blit_image_to_layouts(
                blit_src,
                (
                    dest.image,
                    dst_uniform,
                    dest.aspect,
                    dest.base_level,
                    d_arr,
                    d_z,
                ),
                blit_src.1,
                dst_uniform,
                blit_src_ext,
                dst_ext,
                allow_linear,
            )
            .expect("VulkanTexture::copy_to_region");
        self.layout.set(src_uniform);
        dest.layout.set(dst_uniform);
    }

    fn copy_to_region_srgb_to_linear(
        &self,
        dest: &Self,
        src_region: ryujinx_graphics_gal::types::Extents2D,
        dst_region: ryujinx_graphics_gal::types::Extents2D,
        linear_filter: bool,
    ) {
        let src_w = i32::try_from(self.width).unwrap_or(i32::MAX);
        let src_h = i32::try_from(self.height).unwrap_or(i32::MAX);
        let dst_w = i32::try_from(dest.width).unwrap_or(i32::MAX);
        let dst_h = i32::try_from(dest.height).unwrap_or(i32::MAX);
        let full_non_flipped = src_region.x1 == 0
            && src_region.y1 == 0
            && src_region.x2 == src_w
            && src_region.y2 == src_h
            && dst_region.x1 == 0
            && dst_region.y1 == 0
            && dst_region.x2 == dst_w
            && dst_region.y2 == dst_h;
        let dst_feats = self.device.optimal_tiling_features(dest.vk_format);
        let can_compute = self.image != vk::Image::null()
            && dest.image != vk::Image::null()
            && full_non_flipped
            && self.aspect == vk::ImageAspectFlags::COLOR
            && dest.aspect == vk::ImageAspectFlags::COLOR
            && self.samples == vk::SampleCountFlags::TYPE_1
            && dest.samples == vk::SampleCountFlags::TYPE_1
            && self.view_type == vk::ImageViewType::TYPE_2D
            && dest.view_type == vk::ImageViewType::TYPE_2D
            && dest.image_usage.contains(vk::ImageUsageFlags::STORAGE)
            && dst_feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            && self
                .device
                .shader_storage_image_write_without_format_supported();
        if !can_compute {
            self.copy_to_region(dest, src_region, dst_region, linear_filter);
            return;
        }
        let _stamps = (UseStamp(self), UseStamp(dest));
        let (s_arr, _) = self.resolve_slice_layer_z(0, 0);
        let (d_arr, _) = dest.resolve_slice_layer_z(0, 0);
        let src_view = self.sampled_view();
        let dst_view = dest.storage_view();
        let src_uniform = self
            .ensure_initialized_for_partial_op()
            .expect("init srgb_to_linear src");
        let (dst_in_layout, dst_post_layout) = {
            let (dl, da) = dest.layout.backing_subresource_counts();
            if dl == 1 && da == 1 && dest.settled_layout() == vk::ImageLayout::UNDEFINED {
                (vk::ImageLayout::UNDEFINED, dest.upload_target_layout())
            } else {
                let u = dest
                    .ensure_initialized_for_partial_op()
                    .expect("init srgb_to_linear dst");
                (u, u)
            }
        };
        if crate::msaa_copy::blit_srgb_to_linear(
            &self.device,
            self.image,
            src_uniform,
            src_uniform,
            src_view,
            self.base_level,
            s_arr,
            self.is_3d_image,
            dest.image,
            dst_in_layout,
            dst_post_layout,
            dst_view,
            dest.base_level,
            d_arr,
            dest.is_3d_image,
            dest.width,
            dest.height,
        )
        .is_ok()
        {
            self.set_layout(src_uniform);
            dest.set_layout(dst_post_layout);
        } else {
            self.copy_to_region(dest, src_region, dst_region, linear_filter);
        }
    }

    fn copy_to_buffer(
        &self,
        range: ryujinx_graphics_gal::BufferRange,
        layer: i32,
        level: i32,
        stride: i32,
    ) {
        if self.image == vk::Image::null() {
            return;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return;
        };
        let Some((buffer, buf_size)) = registry.vk_buffer_and_size(range.handle) else {
            return;
        };
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        let buf_off = u64::try_from(range.offset).unwrap_or(0);
        let (bw, bh, bpb) = vk_format_block_info(self.vk_format);
        let (buffer_row_length, needed) = if stride > 0 {
            let stride_u = u32::try_from(stride).unwrap_or(0);
            if bpb > 0 && stride_u % bpb == 0 {
                let row_texels = (stride_u / bpb).saturating_mul(bw);
                let blocks_y = h.div_ceil(bh);
                let need = u64::from(stride_u).saturating_mul(u64::from(blocks_y));
                if row_texels >= w {
                    (row_texels, need)
                } else {
                    (0, vk_format_image_byte_size(self.vk_format, w, h) as u64)
                }
            } else {
                (0, vk_format_image_byte_size(self.vk_format, w, h) as u64)
            }
        } else {
            (0, vk_format_image_byte_size(self.vk_format, w, h) as u64)
        };
        if needed == 0 || buf_off.saturating_add(needed) > buf_size as u64 {
            return;
        }
        let (Ok(offset), Ok(len)) = (usize::try_from(buf_off), usize::try_from(needed)) else {
            return;
        };
        let _stamp = UseStamp(self);
        let uniform = self
            .ensure_initialized_for_partial_op()
            .expect("init copy_to_buffer");
        let written = [(range.handle, offset, len)];
        let mark_written = |sub_id: u64| {
            let retired = self.device.retired_submission_id_fast();
            registry.mark_ranges_used(&written, sub_id, retired);
            registry.mark_gpu_written_ranges(&written, sub_id, retired);
        };
        // Marked before recording so that no CPU access can miss the pending write.
        let sub_id = self.device.current_submission_id_fast();
        mark_written(sub_id);
        self.device
            .copy_image_to_buffer(
                self.image,
                uniform,
                uniform,
                self.aspect,
                self.base_level + lvl,
                arr_layer,
                z_off,
                buffer,
                buf_off,
                needed,
                buffer_row_length,
                w,
                h,
            )
            .expect("VulkanTexture::copy_to_buffer");
        // The copy is in a later submission if another one was made in the meantime.
        let recorded = self.device.current_submission_id_fast();
        if recorded != sub_id {
            mark_written(recorded);
        }
        self.layout.set(uniform);
    }

    fn supports_copy_from_buffer(&self) -> bool {
        self.image != vk::Image::null()
            && self.buffers.is_some()
            && self.image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
            && self.samples == vk::SampleCountFlags::TYPE_1
            && self.aspect == vk::ImageAspectFlags::COLOR
            && self.backing.as_ref().is_some_and(|b| {
                b.sparse.is_none()
                    && vk_format_block_info(b.image_vk_format)
                        == vk_format_block_info(self.vk_format)
            })
    }

    #[allow(clippy::too_many_lines)]
    fn copy_from_buffer(
        &self,
        src: ryujinx_graphics_gal::BufferRange,
        layer: i32,
        level: i32,
        row_stride: i32,
    ) {
        if !ryujinx_graphics_gal::Texture::supports_copy_from_buffer(self) {
            return;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return;
        };
        let Some((buffer, buf_size)) = registry.vk_buffer_and_size(src.handle) else {
            return;
        };
        let Ok(offset) = usize::try_from(src.offset) else {
            return;
        };
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        let (bw, bh, bpb) = vk_format_block_info(self.vk_format);
        let row_bytes = w.div_ceil(bw) * bpb;
        let stride = u32::try_from(row_stride)
            .ok()
            .filter(|&stride| stride > 0)
            .unwrap_or(row_bytes);
        if stride < row_bytes || stride % bpb != 0 || offset % (bpb as usize) != 0 {
            return;
        }
        // The padding behind the last row is not read, and may not exist.
        let len = (stride as usize) * (h.div_ceil(bh) as usize - 1) + row_bytes as usize;
        if offset.saturating_add(len) > buf_size {
            return;
        }
        let uniform = self
            .ensure_initialized_for_partial_op()
            .expect("init copy_from_buffer");

        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .base_mip_level(self.base_level + lvl)
            .level_count(1)
            .base_array_layer(arr_layer)
            .layer_count(1);
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(uniform)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let (dst_stages, dst_access) = layout_stage_and_access(uniform, self.aspect, false);
        let to_uniform = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(uniform)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let buf_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(offset as u64)
            .size(len as u64);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset as u64)
            .buffer_row_length((stride / bpb) * bw)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(self.aspect)
                    .mip_level(self.base_level + lvl)
                    .base_array_layer(arr_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: 0,
                y: 0,
                z: z_off,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });
        let src_stages = crate::device::image_access_stages(self.aspect)
            | crate::buffer::buffer_pipeline_stages(&self.device);
        let dev = self.device.device();
        let mut rec = self.device.recorder();
        // Also writes back queued mirror copies, so that the buffer has the latest data.
        rec.end_render_pass_reason(&self.device, 4);
        let (_, cmd) = rec
            .ensure_recording(&self.device)
            .expect("VulkanTexture::copy_from_buffer");
        let sub_id = rec.current_submission_id();
        let retired = rec.retired_submission_id();
        // SAFETY: `cmd` is recording outside any render pass, `region` is within both the
        // live `buffer` and the live image, and `range` is the subresource it writes to.
        unsafe {
            self.device
                .checkpoint(cmd, crate::checkpoints::CheckpointKind::Copy, 0);
            dev.cmd_pipeline_barrier(
                cmd,
                src_stages,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[buf_barrier],
                &[to_dst],
            );
            dev.cmd_copy_buffer_to_image(
                cmd,
                buffer,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                dst_stages,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_uniform],
            );
        }
        rec.note_command(&self.device)
            .expect("VulkanTexture::copy_from_buffer");
        drop(rec);
        self.layout.set(uniform);
        self.note_used(sub_id);
        registry.mark_ranges_used(&[(src.handle, offset, len)], sub_id, retired);
    }

    #[allow(clippy::too_many_lines)]
    fn create_view(&self, info: TextureCreateInfo, first_layer: i32, first_level: i32) -> Self {
        let rel_level = u32::try_from(first_level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let base_level = self.base_level + rel_level;
        let avail_levels = self.levels.saturating_sub(rel_level).max(1);
        let view_levels = u32::try_from(info.levels)
            .unwrap_or(1)
            .clamp(1, avail_levels);
        let mip_w = (self.width >> rel_level).max(1);
        let mip_h = (self.height >> rel_level).max(1);
        let mip_d = (self.depth >> rel_level).max(1);
        let is_3d_parent = self.is_3d_image;
        let parent_slices = if is_3d_parent { mip_d } else { self.layers };
        let rel_layer = u32::try_from(first_layer)
            .unwrap_or(0)
            .min(parent_slices.saturating_sub(1));
        let base_layer = if is_3d_parent && info.target == Target::Texture3D {
            0
        } else {
            self.base_layer + rel_layer
        };
        let avail_layers = parent_slices.saturating_sub(rel_layer).max(1);
        let (view_type, view_layers) = match info.target {
            Target::Texture1D => (vk::ImageViewType::TYPE_1D, 1),
            Target::Texture1DArray => (
                vk::ImageViewType::TYPE_1D_ARRAY,
                u32::try_from(info.depth)
                    .unwrap_or(1)
                    .clamp(1, avail_layers),
            ),
            Target::Texture3D => (vk::ImageViewType::TYPE_3D, 1),
            Target::Cubemap if avail_layers >= 6 => (vk::ImageViewType::CUBE, 6),
            Target::CubemapArray if avail_layers >= 6 => (
                vk::ImageViewType::CUBE_ARRAY,
                (u32::try_from(info.depth)
                    .unwrap_or(6)
                    .clamp(6, avail_layers)
                    / 6)
                    * 6,
            ),
            Target::Texture2DArray | Target::Texture2DMultisampleArray => (
                vk::ImageViewType::TYPE_2D_ARRAY,
                u32::try_from(info.depth)
                    .unwrap_or(1)
                    .clamp(1, avail_layers),
            ),
            _ => (vk::ImageViewType::TYPE_2D, 1),
        };
        // MoltenVK/Metal aborts when creating a 2D/2D_ARRAY texture view of a 3D
        // parent image; keep the view type 3D on macOS.
        let (view_type, base_layer, view_layers) =
            if cfg!(target_os = "macos") && is_3d_parent && view_type != vk::ImageViewType::TYPE_3D
            {
                (vk::ImageViewType::TYPE_3D, 0, 1)
            } else {
                (view_type, base_layer, view_layers)
            };
        let sampled_aspect =
            if self.aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                match info.depth_stencil_mode {
                    DepthStencilMode::Stencil => vk::ImageAspectFlags::STENCIL,
                    DepthStencilMode::Depth => vk::ImageAspectFlags::DEPTH,
                }
            } else {
                self.aspect
            };
        let view_vk_format = if self.aspect == vk::ImageAspectFlags::COLOR {
            let (cand_fmt, _, cand_aspect) = select_image_format_and_usage(
                self.device.instance(),
                self.device.physical_device(),
                info.format,
            );
            if cand_aspect == vk::ImageAspectFlags::COLOR && cand_fmt != vk::Format::UNDEFINED {
                cand_fmt
            } else {
                self.vk_format
            }
        } else {
            self.vk_format
        };
        let block_texel_incompatible = !self.device.supports_block_texel_view_compatible()
            && vk_format_is_compressed(self.vk_format) != vk_format_is_compressed(view_vk_format);
        let view_vk_format = if block_texel_incompatible {
            tracing::debug!(
                ?view_vk_format,
                ?self.vk_format,
                "create_view: falling back to parent format without BLOCK_TEXEL_VIEW_COMPATIBLE"
            );
            self.vk_format
        } else if self.allows_view_format(view_vk_format) {
            view_vk_format
        } else {
            tracing::error!(
                ?view_vk_format,
                ?self.vk_format,
                "create_view: the image was created without support for this format"
            );
            self.vk_format
        };
        // A view of another format needs a mutable image, see `should_pin_general_image`.
        debug_assert!(
            self.layout.is_pinned_general()
                || view_vk_format == vk::Format::B10G11R11_UFLOAT_PACK32
                || self.backing.as_ref().is_none_or(|backing| {
                    backing.image_vk_format != vk::Format::B10G11R11_UFLOAT_PACK32
                })
                || !is_intel_device(&self.device),
            "a compressed B10G11R11 image must not get views of other formats"
        );
        let swizzle = component_mapping_for_format(info.format, view_vk_format, &info);
        let view_depth = if view_type == vk::ImageViewType::TYPE_3D {
            u32::try_from(info.depth).unwrap_or(mip_d).clamp(1, mip_d)
        } else {
            1
        };
        let (sampled_view, attachment_view, distinct, sampled_view_is_storage) =
            if self.image == vk::Image::null() {
                (vk::ImageView::null(), vk::ImageView::null(), false, false)
            } else {
                let compute_usages = |fmt: vk::Format| {
                    let feats = self.device.optimal_tiling_features(fmt);
                    let can_storage = feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
                        && self.image_usage.contains(vk::ImageUsageFlags::STORAGE)
                        && self.samples == vk::SampleCountFlags::TYPE_1;
                    let sv_is_storage = can_storage && is_identity_swizzle(swizzle);
                    let mut sv_usage = self.image_usage & vk::ImageUsageFlags::SAMPLED;
                    if sv_is_storage {
                        sv_usage |= vk::ImageUsageFlags::STORAGE;
                    }
                    let mut av_usage = vk::ImageUsageFlags::empty();
                    if self.aspect == vk::ImageAspectFlags::COLOR {
                        if feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                            && self
                                .image_usage
                                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                        {
                            av_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                        }
                    } else if feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
                        && self
                            .image_usage
                            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    {
                        av_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                    }
                    if !av_usage.is_empty()
                        && feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                        && self.image_usage.contains(vk::ImageUsageFlags::SAMPLED)
                        && sampled_aspect == self.aspect
                    {
                        av_usage |= vk::ImageUsageFlags::SAMPLED;
                    }
                    (sv_usage, av_usage, sv_is_storage)
                };
                let (sv_usage, av_usage, mut sv_is_storage) = compute_usages(view_vk_format);
                let sv = self
                    .acquire_view(ImageViewKey::new(
                        view_type,
                        view_vk_format,
                        sampled_aspect,
                        swizzle,
                        base_level,
                        view_levels,
                        base_layer,
                        view_layers,
                        sv_usage,
                    ))
                    .or_else(|err| {
                        tracing::debug!(
                            ?err,
                            ?view_vk_format,
                            ?self.vk_format,
                            ?view_type,
                            ?sv_usage,
                            "create_view primary format failed; retrying with parent format"
                        );
                        let (fb_sv_usage, _, fb_is_storage) = compute_usages(self.vk_format);
                        sv_is_storage = fb_is_storage;
                        self.acquire_view(ImageViewKey::new(
                            view_type,
                            self.vk_format,
                            sampled_aspect,
                            swizzle,
                            base_level,
                            view_levels,
                            base_layer,
                            view_layers,
                            fb_sv_usage,
                        ))
                    })
                    .unwrap_or_else(|err| {
                        tracing::warn!(
                            ?err,
                            ?view_vk_format,
                            ?self.vk_format,
                            ?view_type,
                            base_level,
                            view_levels,
                            base_layer,
                            view_layers,
                            "create_view failed for both requested and parent formats"
                        );
                        sv_is_storage = false;
                        vk::ImageView::null()
                    });
                let needs_distinct_att = !av_usage.is_empty()
                    && (view_levels > 1
                        || !is_identity_swizzle(swizzle)
                        || sampled_aspect != self.aspect
                        || av_usage != sv_usage
                        || matches!(
                            view_type,
                            vk::ImageViewType::TYPE_3D
                                | vk::ImageViewType::CUBE
                                | vk::ImageViewType::CUBE_ARRAY
                        ));
                let av = if needs_distinct_att {
                    let (att_ty, att_layers, att_base_layer) =
                        if cfg!(target_os = "macos") && is_3d_parent {
                            (vk::ImageViewType::TYPE_3D, 1, 0)
                        } else {
                            let layers = if view_type == vk::ImageViewType::TYPE_3D {
                                view_depth
                            } else {
                                view_layers
                            };
                            let ty = if layers > 1 {
                                vk::ImageViewType::TYPE_2D_ARRAY
                            } else {
                                vk::ImageViewType::TYPE_2D
                            };
                            (ty, layers, base_layer)
                        };
                    self.acquire_view(ImageViewKey::new(
                        att_ty,
                        view_vk_format,
                        self.aspect,
                        vk::ComponentMapping::default(),
                        base_level,
                        1,
                        att_base_layer,
                        att_layers,
                        av_usage,
                    ))
                    .or_else(|_| {
                        let (_, fb_av_usage, _) = compute_usages(self.vk_format);
                        self.acquire_view(ImageViewKey::new(
                            att_ty,
                            self.vk_format,
                            self.aspect,
                            vk::ComponentMapping::default(),
                            base_level,
                            1,
                            att_base_layer,
                            att_layers,
                            fb_av_usage,
                        ))
                    })
                    .unwrap_or(sv)
                } else {
                    sv
                };
                (sv, av, av != sv, sv_is_storage)
            };
        Self {
            device: Arc::clone(&self.device),
            backing: self.backing.clone(),
            image: self.image,
            sampled_view,
            attachment_view,
            distinct_attachment_view: distinct,
            sampled_view_is_storage,
            storage_identity_view: OnceLock::new(),
            present_unorm_view: OnceLock::new(),
            image_usage: self.image_usage,
            view_type,
            is_3d_image: self.is_3d_image,
            width: u32::try_from(info.width).unwrap_or(mip_w).clamp(1, mip_w),
            height: u32::try_from(info.height).unwrap_or(mip_h).clamp(1, mip_h),
            depth: view_depth,
            base_level,
            base_layer,
            levels: view_levels,
            layers: view_layers,
            vk_format: view_vk_format,
            gal_format: info.format,
            requested_samples: self.requested_samples,
            samples: self.samples,
            layout: self.layout.clone(),
            buffers: self.buffers.clone(),
            aspect: self.aspect,
            texel_format: vk::Format::UNDEFINED,
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
                false,
            )),
        }
    }

    fn set_data_region(
        &self,
        data: Vec<u8>,
        layer: i32,
        level: i32,
        region: ryujinx_graphics_gal::types::Rectangle<i32>,
    ) {
        if self.image == vk::Image::null() || data.is_empty() {
            return;
        }
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let mip_w = (self.width >> lvl).max(1);
        let mip_h = (self.height >> lvl).max(1);
        let x = region.x.max(0);
        let y = region.y.max(0);
        let Ok(ux) = u32::try_from(x) else {
            return;
        };
        let Ok(uy) = u32::try_from(y) else {
            return;
        };
        if ux >= mip_w || uy >= mip_h {
            return;
        }
        let width = u32::try_from(region.width).unwrap_or(0).min(mip_w - ux);
        let height = u32::try_from(region.height).unwrap_or(0).min(mip_h - uy);
        if width == 0 || height == 0 {
            return;
        }
        let (bw, bh, _) = vk_format_block_info(self.vk_format);
        if (bw > 1 || bh > 1) && (ux % bw != 0 || uy % bh != 0) {
            return;
        }
        let _stamp = UseStamp(self);
        if let Some(ref backing) = self.backing {
            if let Some(ref sparse) = backing.sparse {
                let _ = sparse.state.lock().ensure_regions_bound(&[(
                    arr_layer,
                    self.base_level + lvl,
                    ux,
                    uy,
                    width,
                    height,
                )]);
            }
        }
        let uniform = self
            .ensure_initialized_for_upload(PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE)
            .expect("init set_data_region");
        self.device
            .upload_pixels_region(
                self.upload_image(),
                uniform,
                uniform,
                self.aspect,
                self.gal_format,
                self.vk_format,
                self.base_level + lvl,
                arr_layer,
                (x, y, z_off),
                width,
                height,
                &data,
            )
            .expect("VulkanTexture::set_data_region");
        self.layout.set(uniform);
    }

    fn upload_sparse_regions(
        &self,
        regions: Vec<(
            i32,
            i32,
            ryujinx_graphics_gal::types::Rectangle<i32>,
            Vec<u8>,
        )>,
    ) {
        type PixelRegionBatch<'a> = (u32, u32, i32, i32, i32, u32, u32, &'a [u8]);
        if self.image == vk::Image::null() || regions.is_empty() {
            return;
        }
        let mut bind_rects: Vec<SparseRegion> = Vec::with_capacity(regions.len());
        let mut batch: Vec<PixelRegionBatch<'_>> = Vec::with_capacity(regions.len());
        for (layer, level, region, data) in &regions {
            if data.is_empty() {
                continue;
            }
            let Some((rect, z_off)) = self.sparse_region(*layer, *level, region) else {
                continue;
            };
            let (arr_layer, lvl, x, y, w, h) = rect;
            bind_rects.push(rect);
            batch.push((
                lvl,
                arr_layer,
                i32::try_from(x).unwrap_or(i32::MAX),
                i32::try_from(y).unwrap_or(i32::MAX),
                z_off,
                w,
                h,
                data.as_slice(),
            ));
        }
        if batch.is_empty() {
            return;
        }
        let _stamp = UseStamp(self);
        let sparse = self.backing.as_ref().and_then(|b| b.sparse.as_ref());
        // The frontend tries these again.
        let note_failure = || {
            if let Some(sparse) = sparse {
                let failed = regions
                    .iter()
                    .map(|&(layer, level, region, _)| (layer, level, region));
                sparse.failed_regions.lock().extend(failed);
            }
        };
        if let Some(sparse) = sparse {
            let bind_res = sparse.state.lock().map_regions(&bind_rects);
            if let Err(err) = bind_res {
                tracing::warn!(
                    target: "gpu",
                    "VulkanTexture::upload_sparse_regions bind failed: {err}"
                );
                note_failure();
                return;
            }
        }
        let (backing_levels, backing_layers) = self.layout.backing_subresource_counts();
        let target_layout = self.upload_target_layout();
        match self.device.upload_pixels_regions_batch(
            self.upload_image(),
            self.settled_layout(),
            target_layout,
            self.aspect,
            self.vk_format,
            backing_levels,
            backing_layers,
            &batch,
        ) {
            Ok(new_layout) => {
                let _ = self.transition_whole_image(new_layout, target_layout);
            }
            Err(err) => {
                tracing::warn!(
                    target: "gpu",
                    "VulkanTexture::upload_sparse_regions upload failed: {err}"
                );
                note_failure();
            }
        }
    }

    fn unbind_sparse_regions(&self, regions: Vec<TextureRegion>) {
        let Some(sparse) = self.backing.as_ref().and_then(|b| b.sparse.as_ref()) else {
            return;
        };
        let rects: Vec<SparseRegion> = regions
            .iter()
            .filter_map(|(layer, level, region)| self.sparse_region(*layer, *level, region))
            .map(|(rect, _)| rect)
            .collect();
        if sparse.state.lock().unmap_regions(&rects) {
            self.device.queue_sparse_release(&sparse.state);
        }
    }

    fn take_failed_sparse_regions(&self) -> Vec<TextureRegion> {
        self.backing
            .as_ref()
            .and_then(|b| b.sparse.as_ref())
            .map(|sparse| std::mem::take(&mut *sparse.failed_regions.lock()))
            .unwrap_or_default()
    }

    fn set_storage(&self, buffer: ryujinx_graphics_gal::BufferRange) {
        if self.texel_format == vk::Format::UNDEFINED {
            return;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return;
        };
        // Creating the view is not a GPU use: draws mark the bytes they read, so
        // CPU updates elsewhere in the buffer keep their direct-write fast path.
        let Some((vk_buffer, buf_size)) = registry.vk_buffer_and_size(buffer.handle) else {
            return;
        };
        registry.mark_used_as_texel_buffer(buffer.handle);
        let raw_offset = u64::try_from(buffer.offset).unwrap_or(0);
        let align = self.device.min_texel_buffer_offset_alignment().max(1);
        let offset = raw_offset & !(align - 1);
        if offset >= buf_size as u64 {
            return;
        }
        let avail = (buf_size as u64) - offset;
        let req = u64::try_from(buffer.size).unwrap_or(0);
        let (_, _, bpb) = vk_format_block_info(self.texel_format);
        let elem_bytes = u64::from(bpb.max(1));
        let max_bytes =
            u64::from(self.device.max_texel_buffer_elements()).saturating_mul(elem_bytes);
        let raw_range = if req == 0 {
            avail
        } else {
            req.saturating_add(raw_offset - offset).min(avail)
        };
        let range = ((raw_range.min(max_bytes)) / elem_bytes) * elem_bytes;
        if range == 0 {
            return;
        }
        {
            let guard = self.buffer_view.lock().expect("buffer-view lock");
            if guard.0 != vk::BufferView::null()
                && guard.1 == vk_buffer
                && guard.2 == offset
                && guard.3 == range
                && guard.4 == buffer.handle
                && (!guard.5 || self.device.is_buffer_view_live(guard.0))
            {
                return;
            }
        }
        if let Ok((view, is_cached)) = self.device.get_or_create_cached_buffer_view(
            vk_buffer,
            self.texel_format,
            offset,
            range,
        ) {
            let (old, old_cached) = {
                let mut slot = self.buffer_view.lock().expect("buffer-view lock");
                let prev = std::mem::replace(
                    &mut *slot,
                    (view, vk_buffer, offset, range, buffer.handle, is_cached),
                );
                drop(slot);
                (prev.0, prev.5)
            };
            if old != vk::BufferView::null() {
                if old_cached {
                    self.device.release_cached_buffer_view(old);
                } else if old != view {
                    self.device.defer_drop(DeferredResource::BufferView(old), 0);
                }
            }
        }
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        let (view, _, _, _, _, is_cached) = *self.buffer_view.get_mut().expect("buffer-view lock");
        if view != vk::BufferView::null() {
            if is_cached {
                self.device.release_cached_buffer_view(view);
            } else {
                self.device
                    .defer_drop(DeferredResource::BufferView(view), 0);
            }
        }
        // Views cached on the image outlive this texture; only overflow views
        // created past `MAX_CACHED_VIEWS` are owned here.
        let owned = |view: vk::ImageView| {
            view != vk::ImageView::null()
                && !self.backing.as_ref().is_some_and(|b| b.owns_view(view))
        };
        let destroy_now = self.backing.as_ref().is_some_and(|b| b.can_destroy_now());
        let retire = |view: vk::ImageView| {
            if destroy_now {
                self.device.destroy_retired_image_view(view);
            } else {
                self.device.defer_drop(DeferredResource::ImageView(view), 0);
            }
        };
        if owned(self.attachment_view) {
            self.device
                .invalidate_view_framebuffers(self.attachment_view);
            if self.distinct_attachment_view {
                retire(self.attachment_view);
            }
        }
        if let Some(&view) = self.storage_identity_view.get() {
            if owned(view) && view != self.sampled_view && view != self.attachment_view {
                retire(view);
            }
        }
        if let Some(&view) = self.present_unorm_view.get() {
            if view != vk::ImageView::null() {
                retire(view);
            }
        }
        if owned(self.sampled_view) {
            retire(self.sampled_view);
        }
        // `self.backing` drops here; if this was the last reference, its `Drop`
        // destroys the cached views + image + allocation, or defers that until the
        // active CB retires.
    }
}

#[cfg(test)]
mod tests {
    use super::{ImageCreation, TextureRegion, VulkanTexture};
    use crate::device::{SPARSE_BIND_FAILURE, VulkanDevice};
    use ash::vk;
    use ryujinx_graphics_gal::{
        DepthStencilMode, Format, Rectangle, SwizzleComponent, Target, TextureCreateInfo,
        TextureHostCaps,
    };
    use std::sync::Arc;

    const ALL_CAPS: TextureHostCaps = TextureHostCaps {
        force_storage_usage: true,
        force_unrestricted_mutable: true,
        prefer_system_memory: false,
    };

    /// A texture that copies between sample counts and views of other format classes work on.
    fn create_with_all_caps(device: &Arc<VulkanDevice>, info: &TextureCreateInfo) -> VulkanTexture {
        VulkanTexture::from_create_info_with_caps(Arc::clone(device), info, false, ALL_CAPS)
            .expect("create texture with all caps")
    }

    const MUTABLE: vk::ImageCreateFlags = vk::ImageCreateFlags::from_raw(
        vk::ImageCreateFlags::MUTABLE_FORMAT.as_raw()
            | vk::ImageCreateFlags::EXTENDED_USAGE.as_raw(),
    );

    /// How a render target of `format` is created on a GPU where `features` apply to all formats.
    fn creation_for(
        format: vk::Format,
        caps: TextureHostCaps,
        toggles: (bool, bool),
        features: vk::FormatFeatureFlags,
    ) -> ImageCreation {
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let flags = MUTABLE | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        let (limit_view_formats, selective_storage) = toggles;
        ImageCreation::new(usage, flags).for_compression(
            format,
            false,
            caps,
            limit_view_formats,
            selective_storage,
            false,
            |_| features,
        )
    }

    #[test]
    fn images_are_created_for_just_the_formats_and_usage_they_need() {
        let all = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let none = TextureHostCaps::default();
        let other_flags = vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;

        // sRGB twins stay mutable, with a list of exactly both.
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB] {
            let creation = creation_for(format, none, (true, true), all);
            assert_eq!(creation.flags, MUTABLE | other_flags);
            assert_eq!(
                creation.allowed_view_formats,
                [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
            );
            assert!(!creation.usage.contains(vk::ImageUsageFlags::STORAGE));
            assert!(creation.omits_storage);
        }

        // Formats without a twin are immutable.
        let hdr = vk::Format::R16G16B16A16_SFLOAT;
        let creation = creation_for(hdr, none, (true, true), all);
        assert_eq!(creation.flags, other_flags);
        assert_eq!(creation.allowed_view_formats, [hdr]);

        // Formats that are not usual for render targets keep all their views.
        let creation = creation_for(vk::Format::R32_UINT, none, (true, true), all);
        assert_eq!(creation.flags, MUTABLE | other_flags);
        assert_eq!(creation.allowed_view_formats, []);
        assert!(creation.omits_storage);

        // Each capability only brings back its own part.
        let storage = TextureHostCaps {
            force_storage_usage: true,
            ..none
        };
        let creation = creation_for(hdr, storage, (true, true), all);
        assert!(creation.usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(!creation.omits_storage);
        assert_eq!(creation.allowed_view_formats, [hdr]);
        let mutable = TextureHostCaps {
            force_unrestricted_mutable: true,
            ..none
        };
        let creation = creation_for(hdr, mutable, (true, true), all);
        assert!(creation.omits_storage);
        assert_eq!(creation.flags, MUTABLE | other_flags);
        assert_eq!(creation.allowed_view_formats, []);

        // So does each toggle.
        let creation = creation_for(hdr, none, (false, true), all);
        assert!(creation.omits_storage && creation.allowed_view_formats.is_empty());
        let creation = creation_for(hdr, none, (true, false), all);
        assert!(!creation.omits_storage && creation.allowed_view_formats == [hdr]);
        for creation in [
            creation_for(hdr, none, (false, false), all),
            creation_for(hdr, ALL_CAPS, (true, true), all),
        ] {
            assert_eq!(creation.flags, MUTABLE | other_flags);
            assert!(creation.usage.contains(vk::ImageUsageFlags::STORAGE));
            assert!(!creation.omits_storage && creation.allowed_view_formats.is_empty());
        }

        // An image that is attached through views of other formats has to stay mutable.
        let sampled = vk::FormatFeatureFlags::SAMPLED_IMAGE;
        let creation = creation_for(hdr, none, (true, true), sampled);
        assert_eq!(creation.flags, MUTABLE | other_flags);
        assert_eq!(creation.allowed_view_formats, []);
    }

    #[test]
    fn intel_compresses_b10g11r11_unless_it_is_promoted_or_force_pinned() {
        use super::should_pin_general_image;

        let all = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let none = TextureHostCaps::default();
        let hdr = vk::Format::B10G11R11_UFLOAT_PACK32;
        let full = ImageCreation::new(
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            MUTABLE,
        );
        let create = |format, is_intel, caps, force_pin_hdr| {
            full.for_compression(format, is_intel, caps, true, true, force_pin_hdr, |_| all)
        };
        let is_pinned = |creation: ImageCreation, force_pin_hdr| {
            should_pin_general_image(true, hdr, creation.flags, creation.usage, force_pin_hdr)
        };

        // By default, it is as compressible as on all other GPUs.
        let creation = create(hdr, true, none, false);
        assert_eq!(creation, create(hdr, false, none, false));
        assert_eq!(creation.flags, vk::ImageCreateFlags::empty());
        assert_eq!(creation.usage, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert_eq!(creation.allowed_view_formats, [hdr]);
        assert!(creation.omits_storage);
        assert!(!is_pinned(creation, false));

        // Each capability only brings back its own part, but that already pins the image.
        let mutable = TextureHostCaps {
            force_unrestricted_mutable: true,
            ..none
        };
        let creation = create(hdr, true, mutable, false);
        assert_eq!(creation.flags, MUTABLE);
        assert_eq!(creation.usage, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert!(is_pinned(creation, false));
        let storage = TextureHostCaps {
            force_storage_usage: true,
            ..none
        };
        let creation = create(hdr, true, storage, false);
        assert_eq!(creation.flags, vk::ImageCreateFlags::empty());
        assert_eq!(creation.usage, full.usage);
        assert!(is_pinned(creation, false));
        assert_eq!(create(hdr, true, ALL_CAPS, false), full);

        // The diagnostic override keeps everything, but only for this format on Intel.
        assert_eq!(create(hdr, true, none, true), full);
        assert!(is_pinned(full, true));
        assert_ne!(create(hdr, false, none, true), full);
        let other = vk::Format::R16G16B16A16_SFLOAT;
        assert_ne!(create(other, true, none, true), full);
    }

    #[test]
    fn b10g11r11_is_pinned_only_on_intel_and_only_if_aliased_stored_or_forced() {
        use super::should_pin_general_image;

        let hdr = vk::Format::B10G11R11_UFLOAT_PACK32;
        let rgba16f = vk::Format::R16G16B16A16_SFLOAT;
        let fixed = vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        let target = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let stored = target | vk::ImageUsageFlags::STORAGE;
        for (is_intel, format, flags, usage, force_pin, expected) in [
            (true, hdr, fixed, target, false, false),
            (true, hdr, fixed | MUTABLE, target, false, true),
            (true, hdr, fixed, stored, false, true),
            (true, hdr, fixed, target, true, true),
            (false, hdr, fixed | MUTABLE, stored, true, false),
            (true, rgba16f, fixed | MUTABLE, stored, true, false),
        ] {
            assert_eq!(
                should_pin_general_image(is_intel, format, flags, usage, force_pin),
                expected,
                "Intel {is_intel}, {format:?}, {flags:?}, {usage:?}, forced {force_pin}"
            );
        }
    }

    #[test]
    fn b10g11r11_images_are_pinned_on_intel_once_promoted() {
        use ryujinx_graphics_gal::{Format, Target, Texture as _};
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let intel = super::is_intel_device(&device);
        let compressed = device.limits_view_formats()
            && crate::device::selective_storage_enabled()
            && !super::intel_force_pin_r11g11b10();
        let info = |format| TextureCreateInfo {
            width: 8,
            height: 8,
            format,
            bytes_per_pixel: 4,
            target: Target::Texture2D,
            ..big_array_info(1)
        };
        let create = |caps| {
            let info = info(Format::R11G11B10Float);
            VulkanTexture::from_create_info_with_caps(Arc::clone(&device), &info, false, caps)
                .expect("create R11G11B10Float texture")
        };

        let default = create(TextureHostCaps::default());
        assert_eq!(
            default.layout_cell().is_pinned_general(),
            intel && !compressed
        );
        let stored = create(TextureHostCaps {
            force_storage_usage: true,
            ..TextureHostCaps::default()
        });
        let mutable = create(TextureHostCaps {
            force_unrestricted_mutable: true,
            ..TextureHostCaps::default()
        });
        for promoted in [&stored, &mutable] {
            assert_eq!(
                promoted.layout_cell().pinned_general_ref_count(),
                u32::from(intel)
            );
        }

        // Promotion copies the contents of the compressed image.
        let pixels: Vec<u8> = (0..8 * 8 * 4u32)
            .map(|i| u8::try_from(i * 7 % 253).unwrap())
            .collect();
        default.set_data(pixels.clone());
        for promoted in [&stored, &mutable] {
            default.copy_to(promoted, 0, 0);
            if intel {
                assert_eq!(promoted.layout_cell().get(), vk::ImageLayout::GENERAL);
            }
            assert_eq!(promoted.get_data(), pixels);
            if intel {
                assert_eq!(promoted.layout_cell().get(), vk::ImageLayout::GENERAL);
            }
        }
        assert_eq!(default.get_data(), pixels);

        // Views of another format share the pin.
        let view = mutable.create_view(info(Format::R32Uint), 0, 0);
        assert_eq!(view.vk_format(), vk::Format::R32_UINT);
        assert_eq!(view.layout_cell().is_pinned_general(), intel);
        assert_eq!(view.get_data(), pixels);
    }

    #[test]
    fn restricted_images_take_twin_views_and_reject_other_classes() {
        use ryujinx_graphics_gal::{Format, Target, Texture as _};
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let limited = device.limits_view_formats();
        let selective = crate::device::selective_storage_enabled();
        let info = |format, bytes_per_pixel| TextureCreateInfo {
            width: 8,
            height: 8,
            format,
            bytes_per_pixel,
            target: Target::Texture2D,
            ..big_array_info(1)
        };
        let pixels: Vec<u8> = (0..8 * 8 * 4u32)
            .map(|i| u8::try_from(i * 7 % 253).unwrap())
            .collect();

        let unorm = info(Format::R8G8B8A8Unorm, 4);
        let tex = VulkanTexture::from_create_info(Arc::clone(&device), &unorm).expect("unorm");
        assert_eq!(tex.has_storage_usage(), !selective);
        assert_eq!(tex.has_unrestricted_views(), !limited);
        tex.set_data(pixels.clone());
        let srgb_view = tex.create_view(info(Format::R8G8B8A8Srgb, 4), 0, 0);
        assert_eq!(srgb_view.vk_format(), vk::Format::R8G8B8A8_SRGB);
        assert_eq!(srgb_view.has_unrestricted_views(), !limited);
        assert_eq!(srgb_view.get_data(), pixels);

        // A view that the image does not allow must not reach the driver.
        let uint = tex.create_view(info(Format::R32Uint, 4), 0, 0);
        let expected = if limited {
            vk::Format::R8G8B8A8_UNORM
        } else {
            vk::Format::R32_UINT
        };
        assert_eq!(uint.vk_format(), expected);

        // One created for it has the same contents after a copy.
        let all = create_with_all_caps(&device, &unorm);
        assert!(all.has_storage_usage() && all.has_unrestricted_views());
        tex.copy_to(&all, 0, 0);
        let uint = all.create_view(info(Format::R32Uint, 4), 0, 0);
        assert_eq!(uint.vk_format(), vk::Format::R32_UINT);
        assert_eq!(uint.get_data(), pixels);

        // The HDR format is limited as well, unless the diagnostic override exempts it on Intel.
        let hdr = info(Format::R11G11B10Float, 4);
        let hdr = VulkanTexture::from_create_info(Arc::clone(&device), &hdr).expect("hdr");
        let exempt = super::is_intel_device(&device) && super::intel_force_pin_r11g11b10();
        assert_eq!(hdr.has_unrestricted_views(), exempt || !limited);
        assert_eq!(hdr.has_storage_usage(), exempt || !selective);

        // Neither depth nor compressed formats are limited.
        let depth = info(Format::D32Float, 4);
        let bc7 = TextureCreateInfo {
            block_width: 4,
            block_height: 4,
            ..info(Format::Bc7Unorm, 16)
        };
        for info in [depth, bc7] {
            let tex = VulkanTexture::from_create_info(Arc::clone(&device), &info).expect("image");
            assert!(tex.has_storage_usage() && tex.has_unrestricted_views());
        }
    }

    #[test]
    fn texture_set_get_round_trips() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let tex = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("create texture");
        assert_eq!((tex.width(), tex.height()), (4, 4));

        let input: Vec<u8> = (0..(4 * 4 * 4u32))
            .map(|i| u8::try_from(i * 3 % 251).unwrap())
            .collect();
        tex.upload(&input).expect("upload");
        let output = tex.download().expect("download");
        assert_eq!(output, input, "persistent texture round-trips losslessly");

        // A second round-trip (now transitioning from GENERAL, not UNDEFINED).
        let input2: Vec<u8> = input.iter().rev().copied().collect();
        tex.upload(&input2).expect("upload 2");
        assert_eq!(tex.download().expect("download 2"), input2);
    }

    #[test]
    fn copy_to_copies_image_contents() {
        use ryujinx_graphics_gal::Texture as _;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let src = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("create src");
        let dst = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("create dst");
        let pixels: Vec<u8> = (0..(8 * 8 * 4u32))
            .map(|i| u8::try_from(i * 7 % 253).unwrap())
            .collect();
        src.upload(&pixels).expect("upload src");

        src.copy_to(&dst, 0, 0);
        assert_eq!(
            dst.download().expect("download dst"),
            pixels,
            "copy_to duplicates the image"
        );
    }

    /// Leave the open command buffer `left` bytes short of the deferred-drop flush threshold,
    /// so that a `defer_drop` of as many outside a render pass submits it. Returns its
    /// submission id.
    fn fill_deferred_byte_weight(device: &VulkanDevice, left: u64) -> u64 {
        use crate::cb_pool::{DeferredResource, MIN_BYTE_WEIGHT_FOR_FLUSH};
        use ash::vk;

        let (buf, alloc) = device
            .create_host_buffer(
                16,
                vk::BufferUsageFlags::TRANSFER_SRC,
                device.host_buffer_location(),
            )
            .expect("host buffer");
        let mut rec = device.recorder();
        rec.ensure_recording(device).expect("command buffer");
        let weight = MIN_BYTE_WEIGHT_FOR_FLUSH - left - rec.deferred_byte_weight();
        rec.defer_drop(device, DeferredResource::Buffer(buf, Some(alloc)), weight);
        rec.current_submission_id()
    }

    #[test]
    fn dropped_images_count_with_all_of_their_memory() {
        use ryujinx_graphics_gal::{Target, TextureCreateInfo};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let base = TextureCreateInfo {
            width: 256,
            height: 256,
            target: Target::Texture2D,
            ..big_array_info(1)
        };
        // Each with more texels than its largest level has in one layer, slice and sample.
        let cases = [
            ("single", base, 256 * 256),
            ("mipmapped", TextureCreateInfo { levels: 9, ..base }, 87_381),
            (
                "array",
                TextureCreateInfo {
                    depth: 6,
                    target: Target::Texture2DArray,
                    ..base
                },
                6 * 256 * 256,
            ),
            (
                "3D",
                TextureCreateInfo {
                    depth: 16,
                    target: Target::Texture3D,
                    ..base
                },
                16 * 256 * 256,
            ),
            (
                "multisampled",
                TextureCreateInfo {
                    samples: 4,
                    target: Target::Texture2DMultisample,
                    ..base
                },
                4 * 256 * 256,
            ),
        ];
        for (name, info, texels) in cases {
            let create = || {
                let tex = VulkanTexture::from_create_info(Arc::clone(&device), &info)
                    .expect("create texture");
                let backing = tex.backing.as_ref().expect("image");
                let size = backing.allocation.as_ref().expect("memory").size();
                assert!(size >= texels * 4, "{name}: {size} bytes");
                // Such as a draw that samples it.
                backing.mark_handed_out();
                (tex, size)
            };

            let (tex, size) = create();
            let before = {
                let mut rec = device.recorder();
                rec.ensure_recording(&device).expect("command buffer");
                rec.deferred_byte_weight()
            };
            drop(tex);
            assert_eq!(
                device.recorder().deferred_byte_weight() - before,
                size,
                "{name}"
            );

            // Enough of them are freed early.
            for (left, submits) in [(size + 1, false), (size, true)] {
                let (tex, _) = create();
                device.flush().expect("submit");
                let open = fill_deferred_byte_weight(&device, left);
                drop(tex);
                let submitted = device.recorder().current_submission_id() > open;
                assert_eq!(submitted, submits, "{name}: {left} bytes left");
            }
        }
        device.flush_and_wait().expect("drain");
    }

    /// Bytes that differ between the 16 MiB layers of the batched upload tests.
    fn layered_pattern(len: usize, layer_len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| {
                let layer = i / layer_len + 1;
                u8::try_from((i.wrapping_mul(31) ^ (i >> 11)).wrapping_mul(layer * 2 + 1) & 0xFF)
                    .unwrap()
            })
            .collect()
    }

    /// Info of a 2048x2048 RGBA8 array texture. A layer (16 MiB) exceeds the staging ring's
    /// largest suballocation, so each one is uploaded through its own deferred buffer.
    fn big_array_info(layers: i32) -> ryujinx_graphics_gal::TextureCreateInfo {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };
        TextureCreateInfo {
            width: 2048,
            height: 2048,
            depth: layers,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2DArray,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    #[test]
    fn layered_upload_survives_a_submit_between_its_chunks() {
        use ryujinx_graphics_gal::Texture as _;
        const LAYER_LEN: usize = 2048 * 2048 * 4;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::from_create_info(Arc::clone(&device), &big_array_info(3))
            .expect("create texture");
        let pixels = layered_pattern(3 * LAYER_LEN, LAYER_LEN);

        let before = fill_deferred_byte_weight(&device, 1);
        tex.upload(&pixels).expect("upload");
        assert!(
            device.recorder().current_submission_id() > before,
            "the first layer's staging buffer must have triggered a submit"
        );
        for (layer, expected) in pixels.chunks_exact(LAYER_LEN).enumerate() {
            let got = tex.get_data_layer_level(i32::try_from(layer).unwrap(), 0);
            assert!(got == expected, "layer {layer} lost its upload");
        }
    }

    #[test]
    fn region_batch_upload_survives_a_submit_between_its_chunks() {
        use ryujinx_graphics_gal::Texture as _;
        const LAYER_LEN: usize = 2048 * 2048 * 4;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::from_create_info(Arc::clone(&device), &big_array_info(3))
            .expect("create texture");
        let pixels = layered_pattern(3 * LAYER_LEN, LAYER_LEN);
        let regions: Vec<_> = pixels
            .chunks_exact(LAYER_LEN)
            .zip(0u32..)
            .map(|(data, layer)| (0, layer, 0, 0, 0, 2048, 2048, data))
            .collect();

        let before = fill_deferred_byte_weight(&device, 1);
        let layout = device
            .upload_pixels_regions_batch(
                tex.image,
                tex.current_layout(),
                tex.upload_target_layout(),
                tex.aspect,
                tex.vk_format,
                1,
                3,
                &regions,
            )
            .expect("upload");
        tex.transition_whole_image(layout, tex.upload_target_layout())
            .expect("transition");
        assert!(
            device.recorder().current_submission_id() > before,
            "the first region's staging buffer must have triggered a submit"
        );
        for (layer, expected) in pixels.chunks_exact(LAYER_LEN).enumerate() {
            let got = tex.get_data_layer_level(i32::try_from(layer).unwrap(), 0);
            assert!(got == expected, "layer {layer} lost its upload");
        }
    }

    #[test]
    fn sparse_compressed_image_bind_and_upload_roundtrip() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, Rectangle, SwizzleComponent, Target, Texture as _,
            TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.sparse_image_2d_supported() {
            eprintln!("skipping: sparse_image_2d unsupported");
            return;
        }
        let device = Arc::new(device);
        let caps = device.query_capabilities();
        if !caps.supports_bc67_compression {
            eprintln!("skipping: BC6H unsupported");
            return;
        }
        // 512x512x2 BC6H (2x2 tiles of 256x256 texels = 64x64 blocks = 64 KiB each).
        let info = TextureCreateInfo {
            width: 512,
            height: 512,
            depth: 2,
            levels: 10,
            samples: 1,
            block_width: 4,
            block_height: 4,
            bytes_per_pixel: 16,
            format: Format::Bc6HUfloat,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2DArray,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::One,
        };
        let tex = VulkanTexture::from_create_info_sparse(Arc::clone(&device), &info)
            .expect("create sparse BC6H");
        // Upload ONLY tile (1, 1) = texels (256..512, 256..512) of layer 1, level 0!
        let tile_data: Vec<u8> = (0..65_536usize)
            .map(|i| u8::try_from((i.wrapping_mul(13) ^ 0xA5) & 0xFF).unwrap())
            .collect();
        tex.upload_sparse_regions(vec![(
            1,
            0,
            Rectangle::new(256, 256, 256, 256),
            tile_data.clone(),
        )]);
        // Download full layer 1, level 0 (128x128 blocks * 16 B = 256 KiB) and verify:
        // - Bottom-right quadrant (rows 64..128, cols 64..128) matches `tile_data` EXACTLY!
        // - Top-left quadrant (unbound) reads back zeros (not corrupted)!
        let downloaded = tex.get_data_layer_level(1, 0);
        assert_eq!(downloaded.len(), 128 * 128 * 16);
        let full_row = 128 * 16;
        let tile_row = 64 * 16;
        for r in 0..64 {
            let expected = &tile_data[r * tile_row..(r + 1) * tile_row];
            let got =
                &downloaded[(64 + r) * full_row + tile_row..(64 + r) * full_row + 2 * tile_row];
            assert_eq!(got, expected, "sparse BC6H tile (1,1) row {r} mismatch");
        }
        // Verify unbound tile (0, 0) did not allocate > 1 block!
        let top_left_nonzero = (0..64)
            .flat_map(|r| &downloaded[r * full_row..r * full_row + tile_row])
            .filter(|&&b| b != 0)
            .count();
        assert_eq!(
            top_left_nonzero, 0,
            "unbound sparse tile (0,0) should read 0"
        );

        if caps.supports_astc_compression {
            // 1024x1024x2 ASTC 8x8 (2x2 tiles of 512x512 texels = 64x64 blocks = 64 KiB each).
            let astc_info = TextureCreateInfo {
                width: 1024,
                height: 1024,
                depth: 2,
                levels: 11,
                samples: 1,
                block_width: 8,
                block_height: 8,
                bytes_per_pixel: 16,
                format: Format::Astc8x8Srgb,
                depth_stencil_mode: DepthStencilMode::Depth,
                target: Target::Texture2DArray,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            };
            let atex = VulkanTexture::from_create_info_sparse(Arc::clone(&device), &astc_info)
                .expect("create sparse ASTC 8x8");
            atex.upload_sparse_regions(vec![(
                1,
                0,
                Rectangle::new(512, 512, 512, 512),
                tile_data.clone(),
            )]);
            let dl = atex.get_data_layer_level(1, 0);
            assert_eq!(dl.len(), 128 * 128 * 16);
            for r in 0..64 {
                let expected = &tile_data[r * tile_row..(r + 1) * tile_row];
                let got = &dl[(64 + r) * full_row + tile_row..(64 + r) * full_row + 2 * tile_row];
                assert_eq!(got, expected, "sparse ASTC 8x8 tile (1,1) row {r} mismatch");
            }
        }
    }

    /// A 512x512x2 BC6H image with sparse memory, which has 2x2 tiles of 64 KiB in the
    /// first level of a layer. `None` without support for that.
    fn sparse_bc6h_texture() -> Option<(Arc<VulkanDevice>, VulkanTexture)> {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return None;
        };
        if !device.sparse_image_2d_supported()
            || !device.query_capabilities().supports_bc67_compression
        {
            eprintln!("skipping: sparse BC6H images unsupported");
            return None;
        }
        let device = Arc::new(device);
        let info = TextureCreateInfo {
            width: 512,
            height: 512,
            depth: 2,
            levels: 10,
            samples: 1,
            block_width: 4,
            block_height: 4,
            bytes_per_pixel: 16,
            format: Format::Bc6HUfloat,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2DArray,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::One,
        };
        let tex = VulkanTexture::from_create_info_sparse(Arc::clone(&device), &info)
            .expect("create sparse BC6H");
        if tex.backing.as_ref().is_none_or(|b| b.sparse.is_none()) {
            eprintln!("skipping: the image has no sparse memory");
            return None;
        }
        Some((device, tex))
    }

    /// Layer, level and rectangle of tile `idx` of the first levels in
    /// [`sparse_bc6h_texture`].
    fn bc6h_tile(idx: i32) -> TextureRegion {
        let (x, y) = (idx % 2 * 256, idx / 2 % 2 * 256);
        (idx / 4 % 2, 0, Rectangle::new(x, y, 256, 256))
    }

    fn upload_bc6h_tile(tex: &VulkanTexture, idx: i32, value: u8) {
        use ryujinx_graphics_gal::Texture as _;
        let (layer, level, rect) = bc6h_tile(idx);
        tex.upload_sparse_regions(vec![(layer, level, rect, vec![value; 65_536])]);
    }

    /// What all bytes of tile `idx` are.
    fn read_bc6h_tile(tex: &VulkanTexture, idx: i32) -> u8 {
        use ryujinx_graphics_gal::Texture as _;
        let (layer, _, rect) = bc6h_tile(idx);
        let [x, y] = [rect.x / 4 * 16, rect.y / 4].map(|at| usize::try_from(at).unwrap());
        let data = tex.get_data_layer_level(layer, 0);
        let rows = (y..y + 64).map(|row| &data[row * 2048 + x..][..1024]);
        let bytes: Vec<u8> = rows.flatten().copied().collect();
        assert!(bytes.iter().all(|&byte| byte == bytes[0]), "tile {idx}");
        bytes[0]
    }

    /// Bytes that are allocated for and bound to the blocks of a sparse image.
    fn sparse_memory_usage(tex: &VulkanTexture) -> (u64, u64) {
        let sparse = tex.backing.as_ref().and_then(|b| b.sparse.as_ref());
        sparse.expect("sparse image").state.lock().memory_usage()
    }

    /// Has the GPU finish the current submission, which there is one of even if nothing
    /// was recorded since the last.
    fn finish_submission(device: &Arc<VulkanDevice>) {
        let _ = device.recorder().ensure_recording(device).expect("record");
        device.flush_and_wait().expect("retire");
    }

    #[test]
    fn unmapped_sparse_tiles_are_unbound_once_the_gpu_is_done() {
        use ryujinx_graphics_gal::Texture as _;
        let Some((device, tex)) = sparse_bc6h_texture() else {
            return;
        };
        let (metadata, _) = sparse_memory_usage(&tex);
        upload_bc6h_tile(&tex, 0, 1);
        upload_bc6h_tile(&tex, 7, 2);
        assert_eq!(sparse_memory_usage(&tex).1, 2 * 65_536);

        // The uploads are still recorded, and need the memory.
        tex.unbind_sparse_regions(vec![bc6h_tile(0)]);
        device.release_unused_sparse_memory();
        assert_eq!(sparse_memory_usage(&tex).1, 2 * 65_536);

        // A tile that is mapped again before that keeps its memory.
        upload_bc6h_tile(&tex, 0, 3);
        device.flush_and_wait().expect("retire");
        device.release_unused_sparse_memory();
        assert_eq!(sparse_memory_usage(&tex).1, 2 * 65_536);
        assert_eq!((read_bc6h_tile(&tex, 0), read_bc6h_tile(&tex, 7)), (3, 2));

        // Nobody needs it here anymore.
        tex.unbind_sparse_regions(vec![bc6h_tile(0), bc6h_tile(0)]);
        finish_submission(&device);
        device.release_unused_sparse_memory();
        assert_eq!(sparse_memory_usage(&tex).1, 65_536);
        assert_eq!(read_bc6h_tile(&tex, 7), 2);

        // Other tiles can have the memory.
        let (allocated, _) = sparse_memory_usage(&tex);
        upload_bc6h_tile(&tex, 2, 4);
        assert_eq!(sparse_memory_usage(&tex), (allocated, 2 * 65_536));
        assert_eq!((read_bc6h_tile(&tex, 2), read_bc6h_tile(&tex, 7)), (4, 2));

        // Without any tile, all of it is freed, which the VRAM statistics get to know.
        let live_bytes = device.sparse_vram_bytes();
        tex.unbind_sparse_regions(vec![bc6h_tile(2), bc6h_tile(7)]);
        for _ in 0..2 {
            finish_submission(&device);
            device.release_unused_sparse_memory();
            device.wait_idle().expect("unbind");
        }
        let (allocated_last, bound) = sparse_memory_usage(&tex);
        assert_eq!((allocated_last, bound), (metadata, 0));
        assert_eq!(
            live_bytes - device.sparse_vram_bytes(),
            allocated - metadata
        );

        // And it is allocated again if necessary.
        upload_bc6h_tile(&tex, 0, 5);
        assert_eq!(read_bc6h_tile(&tex, 0), 5);
        drop(tex);
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn remapping_sparse_tiles_does_not_add_up() {
        use ryujinx_graphics_gal::Texture as _;
        let Some((device, tex)) = sparse_bc6h_texture() else {
            return;
        };
        let mut largest = (0, 0);
        for i in 0..200 {
            let value = u8::try_from(i).expect("value");
            upload_bc6h_tile(&tex, i, value);
            tex.unbind_sparse_regions(vec![bc6h_tile(i - 1)]);
            if i % 50 == 49 {
                assert_eq!(read_bc6h_tile(&tex, i), value);
            }
            device.flush_unpresented_frame().expect("flush");
            if i % 4 == 3 {
                device.flush_and_wait().expect("retire");
            }
            let (allocated, bound) = sparse_memory_usage(&tex);
            largest = (allocated.max(largest.0), bound.max(largest.1));
        }
        // There are only 8 tiles, which fit into the first slab with room to spare. What the
        // loop uploads would not without the unbinds.
        assert!(largest.1 <= 8 * 65_536, "{largest:?}");
        assert!(largest.0 <= 8 * 1024 * 1024, "{largest:?}");
        device.flush_and_wait().expect("retire");
        device.release_unused_sparse_memory();
        assert_eq!(sparse_memory_usage(&tex).1, 65_536);
        assert_eq!(read_bc6h_tile(&tex, 199), 199);
    }

    #[test]
    fn failed_sparse_binds_change_nothing() {
        use ryujinx_graphics_gal::Texture as _;
        let Some((device, tex)) = sparse_bc6h_texture() else {
            return;
        };
        upload_bc6h_tile(&tex, 1, 1);
        let before = sparse_memory_usage(&tex);
        assert_eq!(tex.take_failed_sparse_regions(), []);

        let failure = Some(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        SPARSE_BIND_FAILURE.set(failure);
        upload_bc6h_tile(&tex, 2, 2);
        assert_eq!(SPARSE_BIND_FAILURE.take(), None);
        assert_eq!(sparse_memory_usage(&tex), before);
        // The frontend gets to know it once.
        assert_eq!(tex.take_failed_sparse_regions(), [bc6h_tile(2)]);
        assert_eq!(tex.take_failed_sparse_regions(), []);

        // It works the next time, with the memory that the first try would have used.
        upload_bc6h_tile(&tex, 2, 3);
        assert_eq!(sparse_memory_usage(&tex), (before.0, before.1 + 65_536));
        assert_eq!((read_bc6h_tile(&tex, 1), read_bc6h_tile(&tex, 2)), (1, 3));

        // What cannot be unbound stays there until that works.
        tex.unbind_sparse_regions(vec![bc6h_tile(2)]);
        finish_submission(&device);
        SPARSE_BIND_FAILURE.set(failure);
        device.release_unused_sparse_memory();
        assert_eq!(SPARSE_BIND_FAILURE.take(), None);
        assert_eq!(sparse_memory_usage(&tex).1, before.1 + 65_536);
        device.release_unused_sparse_memory();
        assert_eq!(sparse_memory_usage(&tex).1, before.1);
        assert_eq!(read_bc6h_tile(&tex, 1), 1);
    }

    #[test]
    fn copy_to_layer_into_texture_3d_writes_distinct_z_slices() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture as _, TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let info_3d = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 8,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture3D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let dst_3d =
            VulkanTexture::from_create_info(Arc::clone(&device), &info_3d).expect("create 3D");

        for z in 0..8i32 {
            let src_2d = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("create 2D slice");
            let tag = u8::try_from(z * 30 + 10).unwrap();
            let slice_pixels: Vec<u8> = std::iter::repeat_n([tag, 255 - tag, tag / 2, 255], 64)
                .flatten()
                .collect();
            src_2d.upload(&slice_pixels).expect("upload slice");
            src_2d.copy_to_layer(&dst_3d, 0, z, 0, 0);
        }

        let all = dst_3d.download().expect("download 3D");
        assert_eq!(all.len(), 8 * 8 * 8 * 4);
        for z in 0..8usize {
            let tag = u8::try_from(z * 30 + 10).unwrap();
            let expected = [tag, 255 - tag, tag / 2, 255];
            let off = z * 8 * 8 * 4;
            assert_eq!(
                &all[off..off + 4],
                &expected,
                "3D slice z={z} must keep its own color instead of overwriting z=0"
            );
            let single = dst_3d.get_data_layer_level(i32::try_from(z).unwrap(), 0);
            assert_eq!(single.len(), 8 * 8 * 4);
            assert_eq!(&single[0..4], &expected, "get_data_layer_level z={z}");
        }
    }

    #[test]
    fn set_data_layer_level_on_texture_3d_writes_distinct_z_slices() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture as _, TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let info_3d = TextureCreateInfo {
            width: 4,
            height: 4,
            depth: 4,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture3D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let tex_3d =
            VulkanTexture::from_create_info(Arc::clone(&device), &info_3d).expect("create 3D");

        for z in 0..4i32 {
            let tag = u8::try_from(z * 50 + 25).unwrap();
            let slice_pixels: Vec<u8> = std::iter::repeat_n([tag, tag + 1, tag + 2, 255], 16)
                .flatten()
                .collect();
            tex_3d.set_data_layer_level(slice_pixels, z, 0);
        }

        let all = tex_3d.download().expect("download 3D");
        assert_eq!(all.len(), 4 * 4 * 4 * 4);
        for z in 0..4usize {
            let tag = u8::try_from(z * 50 + 25).unwrap();
            let expected = [tag, tag + 1, tag + 2, 255];
            let off = z * 4 * 4 * 4;
            assert_eq!(
                &all[off..off + 4],
                &expected,
                "set_data_layer_level must preserve 3D slice z={z}"
            );
        }
    }

    #[test]
    fn recreated_views_share_one_handle_until_the_image_dies() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture as _, TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let unorm = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let srgb = TextureCreateInfo {
            format: Format::R8G8B8A8Srgb,
            ..unorm
        };
        let parent = VulkanTexture::from_create_info(Arc::clone(&device), &unorm).expect("image");
        let live_gen = device.live_handles_gen();

        // Alternating aliases, as when one texture is sampled both ways each frame.
        let first = parent.create_view(srgb, 0, 0);
        let srgb_view = first.sampled_view();
        assert_ne!(srgb_view, parent.sampled_view());
        drop(first);
        for _ in 0..4 {
            assert_eq!(
                parent.create_view(unorm, 0, 0).sampled_view(),
                parent.sampled_view()
            );
            assert_eq!(parent.create_view(srgb, 0, 0).sampled_view(), srgb_view);
        }
        assert_eq!(
            device.live_handles_gen(),
            live_gen,
            "dropping an aliased view must not invalidate cached bindings"
        );

        // A child keeps the image, and therefore every view of it, alive.
        let child = parent.create_view(srgb, 0, 0);
        drop(parent);
        assert!(device.is_image_view_live(srgb_view));
        drop(child);
        assert!(!device.is_image_view_live(srgb_view));
    }

    #[test]
    fn copy_to_region_blits_one_to_one() {
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::types::Extents2D;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let src = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("src");
        let dst = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("dst");
        let pixels: Vec<u8> = (0..(8 * 8 * 4u32))
            .map(|i| u8::try_from(i * 5 % 251).unwrap())
            .collect();
        src.upload(&pixels).expect("upload");

        let full = Extents2D {
            x1: 0,
            y1: 0,
            x2: 8,
            y2: 8,
        };
        src.copy_to_region(&dst, full, full, false);
        assert_eq!(
            dst.download().expect("download"),
            pixels,
            "1:1 blit copies exactly"
        );
    }

    #[test]
    fn set_data_region_uploads_a_subrect() {
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::types::Rectangle;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("tex");
        tex.upload(&vec![0u8; 8 * 8 * 4]).expect("clear");

        let patch: Vec<u8> = std::iter::repeat_n([255u8, 0, 0, 255], 4)
            .flatten()
            .collect();
        tex.set_data_region(
            patch,
            0,
            0,
            Rectangle {
                x: 1,
                y: 1,
                width: 2,
                height: 2,
            },
        );

        let out = tex.download().expect("download");
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 8 + x) * 4;
            [out[i], out[i + 1], out[i + 2], out[i + 3]]
        };
        assert_eq!(px(1, 1), [255, 0, 0, 255], "patch landed");
        assert_eq!(px(2, 2), [255, 0, 0, 255], "patch covers its rect");
        assert_eq!(px(0, 0), [0, 0, 0, 0], "outside the patch stays zero");
    }

    #[test]
    fn copy_to_buffer_writes_into_a_registry_buffer() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferRange, Texture as _};
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let tex = VulkanTexture::new(Arc::clone(&device), 4, 4)
            .expect("tex")
            .with_buffer_registry(Arc::clone(&registry));
        let pixels: Vec<u8> = (0..(4 * 4 * 4u32))
            .map(|i| u8::try_from(i * 9 % 241).unwrap())
            .collect();
        tex.upload(&pixels).expect("upload");

        let handle = registry.create(&device, 4 * 4 * 4).expect("buffer");
        tex.copy_to_buffer(
            BufferRange {
                handle,
                offset: 0,
                size: 4 * 4 * 4,
                write: true,
            },
            0,
            0,
            0,
        );
        assert_eq!(
            registry.get_data(handle, 0, 4 * 4 * 4),
            pixels,
            "copy_to_buffer copies the image into the registry buffer",
        );
        registry.clear(&device);
    }

    #[test]
    fn copy_from_buffer_reads_padded_rows_of_a_registry_buffer() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferRange, Texture as _};
        const ROW: usize = 4 * 4;
        const STRIDE: usize = 32;
        const OFFSET: usize = 16;
        // Ends with the last row, without its padding.
        const SIZE: usize = OFFSET + STRIDE * 3 + ROW;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let plain = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("tex");
        assert!(!plain.supports_copy_from_buffer(), "no buffers to look up");
        let tex = VulkanTexture::new(Arc::clone(&device), 4, 4)
            .expect("tex")
            .with_buffer_registry(Arc::clone(&registry));
        assert!(tex.supports_copy_from_buffer());

        let bytes: Vec<u8> = (0..SIZE)
            .map(|i| u8::try_from(i * 7 % 251).unwrap())
            .collect();
        let expected: Vec<u8> = (0..4)
            .flat_map(|y| bytes[OFFSET + y * STRIDE..][..ROW].to_vec())
            .collect();
        let handle = registry.create(&device, SIZE).expect("buffer");
        registry.set_data(handle, 0, &bytes);
        let src = |offset: usize| {
            BufferRange::new(
                handle,
                i32::try_from(offset).unwrap(),
                i32::try_from(SIZE - offset).unwrap(),
            )
        };
        tex.copy_from_buffer(src(OFFSET), 0, 0, i32::try_from(STRIDE).unwrap());
        assert_eq!(tex.download().expect("download"), expected);

        // Reading beyond the end of the buffer is refused.
        tex.copy_from_buffer(src(OFFSET + 4), 0, 0, i32::try_from(STRIDE).unwrap());
        assert_eq!(tex.download().expect("download"), expected);
        registry.clear(&device);
    }

    #[test]
    fn copy_from_buffer_sees_what_the_gpu_wrote_to_the_buffer() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferRange, Texture as _};
        const SIZE: usize = 8 * 8 * 4;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let make_texture = || {
            VulkanTexture::new(Arc::clone(&device), 8, 8)
                .expect("tex")
                .with_buffer_registry(Arc::clone(&registry))
        };
        let (from, to) = (make_texture(), make_texture());
        let pixels: Vec<u8> = (0..SIZE)
            .map(|i| u8::try_from(i * 11 % 239).unwrap())
            .collect();
        from.upload(&pixels).expect("upload");

        let handle = registry.create(&device, SIZE).expect("buffer");
        let range = BufferRange::new(handle, 0, i32::try_from(SIZE).unwrap());
        from.copy_to_buffer(range, 0, 0, 8 * 4);
        to.upload(&[0; SIZE]).expect("upload");
        let layout = to.current_layout();
        to.copy_from_buffer(range, 0, 0, 8 * 4);
        assert_eq!(to.current_layout(), layout, "restores the uniform layout");
        assert_eq!(to.download().expect("download"), pixels);
        registry.clear(&device);
    }

    #[test]
    fn satisfies_the_gal_texture_trait() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let tex = VulkanTexture::new(Arc::new(device), 2, 2).expect("create texture");

        assert_eq!((tex.width(), tex.height()), (2, 2));

        let data: Vec<u8> = (0..(2 * 2 * 4u32))
            .map(|i| u8::try_from(i).unwrap())
            .collect();
        ryujinx_graphics_gal::Texture::set_data(&tex, data.clone());
        assert_eq!(ryujinx_graphics_gal::Texture::get_data(&tex), data);
    }

    #[test]
    fn odd_width_r8_multilevel_upload_download_honors_host_stride_alignment() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let info = TextureCreateInfo {
            width: 5,
            height: 3,
            depth: 1,
            levels: 2,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 1,
            format: Format::R8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let tex = VulkanTexture::from_create_info(Arc::new(device), &info).expect("create r8 tex");
        // Level 0: 5x3 R8 -> aligned row stride = 8 -> 24 bytes.
        // Level 1: 2x1 R8 -> aligned row stride = 4 -> 4 bytes.
        let mut src = vec![0u8; 28];
        for y in 0..3usize {
            for x in 0..5usize {
                src[y * 8 + x] = u8::try_from(10 + y * 5 + x).unwrap();
            }
        }
        src[24] = 0xAA;
        src[25] = 0xBB;

        tex.upload(&src).expect("upload r8 multilevel");
        let dst = tex.download().expect("download r8 multilevel");
        assert_eq!(
            dst.len(),
            28,
            "download size matches host-aligned mip chain"
        );
        for y in 0..3usize {
            assert_eq!(
                &dst[y * 8..y * 8 + 5],
                &src[y * 8..y * 8 + 5],
                "mip0 row {y}"
            );
        }
        assert_eq!(&dst[24..26], &[0xAA, 0xBB], "mip1 pixels");
    }

    #[test]
    fn msaa_resolve_via_copy_to_and_copy_to_region() {
        use crate::pipeline::VulkanPipeline;
        use ryujinx_graphics_gal::traits::{Pipeline as _, Texture as _};
        use ryujinx_graphics_gal::types::{ColorF, Extents2D};
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let msaa_info = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 1,
            levels: 1,
            samples: 4,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2DMultisample,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let single_info = TextureCreateInfo {
            samples: 1,
            target: Target::Texture2D,
            ..msaa_info
        };
        let scaled_info = TextureCreateInfo {
            width: 4,
            height: 4,
            ..single_info
        };

        let msaa_src = create_with_all_caps(&device, &msaa_info);
        let dst_copy = create_with_all_caps(&device, &single_info);
        let dst_region = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
            .expect("create 1x dst_region");
        let dst_scaled = VulkanTexture::from_create_info(Arc::clone(&device), &scaled_info)
            .expect("create 1x dst_scaled");

        // Clear the 4x MSAA target to solid magenta (255, 0, 255, 255).
        let buffers = Arc::new(crate::buffer::BufferRegistry::default());
        let pipe = VulkanPipeline::new(Arc::clone(&device), buffers);
        pipe.set_render_targets(&[Some(&msaa_src)], None);
        pipe.clear_render_target_color(0, 0, 1, 0xf, ColorF::new(1.0, 0.0, 1.0, 1.0));

        // 1) Resolve via `copy_to` (full image).
        msaa_src.copy_to(&dst_copy, 0, 0);
        // 2) Resolve via `copy_to_region` (1:1).
        msaa_src.copy_to_region(
            &dst_region,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 8, 8),
            false,
        );
        // 3) Resolve + scale via `copy_to_region` (8x8 4x MSAA -> 4x4 1x).
        msaa_src.copy_to_region(
            &dst_scaled,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 4, 4),
            true,
        );

        let expected = [255u8, 0, 255, 255];
        for (name, tex, px_count) in [
            ("copy_to", &dst_copy, 64usize),
            ("copy_to_region 1:1", &dst_region, 64usize),
            ("copy_to_region scaled", &dst_scaled, 16usize),
        ] {
            let bytes = tex.get_data();
            assert_eq!(bytes.len(), px_count * 4, "{name} size");
            assert_eq!(&bytes[0..4], &expected, "{name} first pixel");
            assert_eq!(
                &bytes[(px_count - 1) * 4..px_count * 4],
                &expected,
                "{name} last pixel"
            );
        }
    }

    #[test]
    fn packed16_component_mapping_remaps_swizzle_channels_and_preserves_constants() {
        use super::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
            component_mapping_for_format, vk,
        };
        let mut info = TextureCreateInfo {
            width: 32,
            height: 32,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 2,
            format: Format::A1B5G5R5Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Alpha,
            swizzle_g: SwizzleComponent::Blue,
            swizzle_b: SwizzleComponent::Green,
            swizzle_a: SwizzleComponent::Red,
        };
        // A1B5G5R5Unorm (Maxwell A5B5G5R1) backed by R5G5B5A1_UNORM_PACK16:
        // TIC swizzle (A, B, G, R) -> Vulkan identity (R, G, B, A).
        let mapped = component_mapping_for_format(
            Format::A1B5G5R5Unorm,
            vk::Format::R5G5B5A1_UNORM_PACK16,
            &info,
        );
        assert_eq!(mapped.r, vk::ComponentSwizzle::R);
        assert_eq!(mapped.g, vk::ComponentSwizzle::G);
        assert_eq!(mapped.b, vk::ComponentSwizzle::B);
        assert_eq!(mapped.a, vk::ComponentSwizzle::A);

        // Forced alpha = One stays One (does not get swapped into Red).
        info.swizzle_a = SwizzleComponent::One;
        let opaque = component_mapping_for_format(
            Format::A1B5G5R5Unorm,
            vk::Format::R5G5B5A1_UNORM_PACK16,
            &info,
        );
        assert_eq!(opaque.r, vk::ComponentSwizzle::R);
        assert_eq!(opaque.g, vk::ComponentSwizzle::G);
        assert_eq!(opaque.b, vk::ComponentSwizzle::B);
        assert_eq!(opaque.a, vk::ComponentSwizzle::ONE);

        // R5G6B5Unorm backed by R5G6B5_UNORM_PACK16 swaps R <-> B.
        info.format = Format::R5G6B5Unorm;
        info.swizzle_r = SwizzleComponent::Red;
        info.swizzle_g = SwizzleComponent::Green;
        info.swizzle_b = SwizzleComponent::Blue;
        info.swizzle_a = SwizzleComponent::One;
        let rgb565 = component_mapping_for_format(
            Format::R5G6B5Unorm,
            vk::Format::R5G6B5_UNORM_PACK16,
            &info,
        );
        assert_eq!(rgb565.r, vk::ComponentSwizzle::B);
        assert_eq!(rgb565.g, vk::ComponentSwizzle::G);
        assert_eq!(rgb565.b, vk::ComponentSwizzle::R);
        assert_eq!(rgb565.a, vk::ComponentSwizzle::ONE);

        // B5G6R5Unorm already matches R5G6B5_UNORM_PACK16 with no swap.
        let bgr565 = component_mapping_for_format(
            Format::B5G6R5Unorm,
            vk::Format::R5G6B5_UNORM_PACK16,
            &info,
        );
        assert_eq!(bgr565.r, vk::ComponentSwizzle::R);
        assert_eq!(bgr565.g, vk::ComponentSwizzle::G);
        assert_eq!(bgr565.b, vk::ComponentSwizzle::B);
        assert_eq!(bgr565.a, vk::ComponentSwizzle::ONE);
    }

    #[test]
    fn msaa_pack_unpack_roundtrip_color_bit_exact() {
        use ryujinx_graphics_gal::traits::Texture as _;
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        for (name, format, bpp) in [
            ("R8G8B8A8Unorm", Format::R8G8B8A8Unorm, 4i32),
            ("R32Uint", Format::R32Uint, 4i32),
            ("R8G8B8A8Srgb", Format::R8G8B8A8Srgb, 4i32),
            ("R16G16B16A16Float", Format::R16G16B16A16Float, 8i32),
        ] {
            let single_info = TextureCreateInfo {
                width: 16,
                height: 16,
                depth: 1,
                levels: 1,
                samples: 1,
                block_width: 1,
                block_height: 1,
                bytes_per_pixel: bpp,
                format,
                depth_stencil_mode: DepthStencilMode::Depth,
                target: Target::Texture2D,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            };
            let msaa_info = TextureCreateInfo {
                width: 8,
                height: 8,
                samples: 4,
                target: Target::Texture2DMultisample,
                ..single_info
            };

            let src_1x = create_with_all_caps(&device, &single_info);
            let mid_4x = create_with_all_caps(&device, &msaa_info);
            let dst_1x = create_with_all_caps(&device, &single_info);

            let bpp_usize = usize::try_from(bpp).unwrap();
            let mut expected = vec![0u8; 16 * 16 * bpp_usize];
            for y in 0..16usize {
                for x in 0..16usize {
                    let base = (y * 16 + x) * bpp_usize;
                    for b in 0..bpp_usize {
                        expected[base + b] =
                            u8::try_from((x * 13 + y * 29 + b * 53 + 7) & 0xff).unwrap();
                    }
                }
            }

            src_1x.set_data(expected.clone());
            // Pack 16x16 @ 1x -> 8x8 @ 4x MSAA, then unpack 8x8 @ 4x MSAA -> 16x16 @ 1x.
            src_1x.copy_to(&mid_4x, 0, 0);
            mid_4x.copy_to(&dst_1x, 0, 0);

            let got = dst_1x.get_data();
            assert_eq!(
                got, expected,
                "{name}: 1x -> 4x MSAA -> 1x round-trip must preserve every sample bit-exactly"
            );
        }
    }

    #[test]
    fn msaa_pack_unpack_roundtrip_depth() {
        use ryujinx_graphics_gal::traits::Texture as _;
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let single_info = TextureCreateInfo {
            width: 16,
            height: 16,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::D32Float,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let msaa_info = TextureCreateInfo {
            width: 8,
            height: 8,
            samples: 4,
            target: Target::Texture2DMultisample,
            ..single_info
        };

        let src_1x = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
            .expect("create 1x depth src");
        let mid_4x = VulkanTexture::from_create_info(Arc::clone(&device), &msaa_info)
            .expect("create 4x depth msaa");
        let dst_1x = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
            .expect("create 1x depth dst");

        let mut expected = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16u32 {
            for x in 0..16u32 {
                #[allow(clippy::cast_precision_loss)]
                let d = ((y * 16 + x) as f32 + 0.5) / 256.0;
                expected.extend_from_slice(&d.to_le_bytes());
            }
        }

        src_1x.set_data(expected.clone());
        src_1x.copy_to(&mid_4x, 0, 0);
        mid_4x.copy_to(&dst_1x, 0, 0);

        let got = dst_1x.get_data();
        assert_eq!(got.len(), expected.len());
        for i in 0..(16 * 16) {
            let exp_f = f32::from_le_bytes(expected[i * 4..i * 4 + 4].try_into().unwrap());
            let got_f = f32::from_le_bytes(got[i * 4..i * 4 + 4].try_into().unwrap());
            assert!(
                (exp_f - got_f).abs() < 1e-5,
                "depth pixel {i}: expected {exp_f}, got {got_f}"
            );
        }
    }

    #[test]
    fn copy_to_region_preserves_reinterpreted_view_and_srgb_to_linear() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture, TextureCreateInfo,
            types::Extents2D,
        };
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let device = Arc::new(device);

        // Backing image created as R11G11B10Float (like Splatoon Raiders PASS #22),
        // then reinterpreted through an R10G10B10A2Unorm view (like PASS #71).
        let backing_info = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R11G11B10Float,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let view_info = TextureCreateInfo {
            format: Format::R10G10B10A2Unorm,
            ..backing_info
        };
        let dst_info = TextureCreateInfo {
            width: 12,
            height: 12,
            format: Format::R10G10B10A2Unorm,
            ..backing_info
        };

        let src_backing = create_with_all_caps(&device, &backing_info);
        let src_view = src_backing.create_view(view_info, 0, 0);
        let dst_blit = VulkanTexture::from_create_info(Arc::clone(&device), &dst_info)
            .expect("create dst_blit");
        let dst_srgb = create_with_all_caps(&device, &dst_info);

        // Pack A2B10G10R10 pixel: R=0.50 (512), G=0.03 (31), B=0.25 (256), A=1.0 (3).
        let packed: u32 = (3 << 30) | (256 << 20) | (31 << 10) | 512;
        let mut raw = Vec::with_capacity(8 * 8 * 4);
        for _ in 0..64 {
            raw.extend_from_slice(&packed.to_le_bytes());
        }
        src_view.set_data(raw);

        // 1) Scaled `copy_to_region` must interpret `src_view` as R10G10B10A2Unorm,
        // NOT as the backing R11G11B10Float (which would solarize R/B to 1.0!).
        src_view.copy_to_region(
            &dst_blit,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 12, 12),
            true,
        );
        let blit_bytes = dst_blit.get_data();
        assert_eq!(blit_bytes.len(), 12 * 12 * 4);
        let bw = u32::from_le_bytes(blit_bytes[0..4].try_into().unwrap());
        let br = f32::from(u16::try_from(bw & 0x3ff).unwrap()) / 1023.0;
        let bg = f32::from(u16::try_from((bw >> 10) & 0x3ff).unwrap()) / 1023.0;
        let bb = f32::from(u16::try_from((bw >> 20) & 0x3ff).unwrap()) / 1023.0;
        assert!((br - 512.0 / 1023.0).abs() < 0.01, "blit R={br}");
        assert!((bg - 31.0 / 1023.0).abs() < 0.01, "blit G={bg}");
        assert!((bb - 256.0 / 1023.0).abs() < 0.01, "blit B={bb}");

        // 2) Scaled `copy_to_region_srgb_to_linear` must decode IEEE sRGB -> Linear:
        //    R=0.5005 -> ((0.5005+0.055)/1.055)^2.4 = 0.2145
        //    G=0.0303 -> 0.0303 / 12.92 = 0.00234
        //    B=0.2502 -> ((0.2502+0.055)/1.055)^2.4 = 0.0509
        src_view.copy_to_region_srgb_to_linear(
            &dst_srgb,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 12, 12),
            true,
        );
        let lin_bytes = dst_srgb.get_data();
        assert_eq!(lin_bytes.len(), 12 * 12 * 4);
        let lw = u32::from_le_bytes(lin_bytes[0..4].try_into().unwrap());
        let lr = f32::from(u16::try_from(lw & 0x3ff).unwrap()) / 1023.0;
        let lg = f32::from(u16::try_from((lw >> 10) & 0x3ff).unwrap()) / 1023.0;
        let lb = f32::from(u16::try_from((lw >> 20) & 0x3ff).unwrap()) / 1023.0;
        assert!((lr - 0.2145).abs() < 0.005, "srgb->lin R={lr}");
        assert!((lg - 0.00234).abs() < 0.005, "srgb->lin G={lg}");
        assert!((lb - 0.0509).abs() < 0.005, "srgb->lin B={lb}");
    }

    #[test]
    fn clear_zero_zeros_color_int_and_depth_textures_and_rejects_compressed() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture as _, TextureCreateInfo,
        };
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let device = Arc::new(device);

        for (format, fill_byte) in [
            (Format::R8G8B8A8Srgb, 0x7Fu8),
            (Format::R32Uint, 0xABu8),
            (Format::D32Float, 0x3Fu8),
        ] {
            let info = TextureCreateInfo {
                width: 16,
                height: 16,
                depth: 1,
                levels: 1,
                samples: 1,
                block_width: 1,
                block_height: 1,
                bytes_per_pixel: 4,
                format,
                depth_stencil_mode: DepthStencilMode::Depth,
                target: Target::Texture2D,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            };
            let tex = VulkanTexture::from_create_info(Arc::clone(&device), &info)
                .expect("create clear_zero test texture");
            assert!(
                tex.supports_clear_zero(),
                "{format:?} must support clear_zero"
            );
            tex.set_data(vec![fill_byte; 16 * 16 * 4]);
            assert!(tex.clear_zero(), "{format:?} clear_zero must succeed");
            let readback = tex.get_data();
            assert_eq!(readback.len(), 16 * 16 * 4);
            assert!(
                readback.iter().all(|&b| b == 0),
                "{format:?} readback must be all zeros after clear_zero"
            );
        }

        // Compressed textures must report `supports_clear_zero() == false`.
        let bc7_info = TextureCreateInfo {
            width: 16,
            height: 16,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 4,
            block_height: 4,
            bytes_per_pixel: 16,
            format: Format::Bc7Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        if let Ok(bc7) = VulkanTexture::from_create_info(Arc::clone(&device), &bc7_info) {
            assert!(!bc7.supports_clear_zero());
            assert!(!bc7.clear_zero());
        }
    }

    #[test]
    fn image_layout_cell_refcounted_pin_and_preferred_layouts() {
        use super::ImageLayoutCell;
        use ash::vk;

        let cell = ImageLayoutCell::new_with_backing(vk::ImageLayout::UNDEFINED, 4, 6, false);
        assert_eq!(cell.get(), vk::ImageLayout::UNDEFINED);
        assert_eq!(cell.backing_subresource_counts(), (4, 6));
        assert!(!cell.is_pinned_general());
        assert_eq!(cell.pinned_general_ref_count(), 0);
        assert_eq!(
            cell.preferred_sampled_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            cell.preferred_attachment_layout(vk::ImageAspectFlags::COLOR),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            cell.preferred_attachment_layout(vk::ImageAspectFlags::DEPTH),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            cell.preferred_attachment_layout(vk::ImageAspectFlags::STENCIL),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            cell.preferred_attachment_layout(
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );

        // Saturating unpin at 0 must never underflow.
        cell.unpin_general();
        assert!(!cell.is_pinned_general());
        assert_eq!(cell.pinned_general_ref_count(), 0);

        // Shared clone reflects layout + refcount mutations.
        let alias = cell.clone();
        assert!(cell.is_same(&alias));
        assert_eq!(cell, alias);
        assert!(!cell.is_sampled_after_rt());
        alias.mark_sampled_after_rt();
        assert!(cell.is_sampled_after_rt());

        cell.pin_general();
        alias.pin_general();
        assert_eq!(cell.pinned_general_ref_count(), 2);
        assert!(alias.is_pinned_general());
        assert_eq!(cell.preferred_sampled_layout(), vk::ImageLayout::GENERAL);
        assert_eq!(
            cell.preferred_attachment_layout(vk::ImageAspectFlags::COLOR),
            vk::ImageLayout::GENERAL
        );
        assert_eq!(
            cell.preferred_attachment_layout(vk::ImageAspectFlags::DEPTH),
            vk::ImageLayout::GENERAL
        );

        cell.unpin_general();
        assert_eq!(cell.pinned_general_ref_count(), 1);
        assert!(cell.is_pinned_general());
        assert_eq!(cell.preferred_sampled_layout(), vk::ImageLayout::GENERAL);

        alias.unpin_general();
        assert_eq!(cell.pinned_general_ref_count(), 0);
        assert!(!cell.is_pinned_general());
        assert_eq!(
            cell.preferred_sampled_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
    }

    /// A `size` x `size` RGBA8 texture that is kept in optimal layouts.
    fn create_optimal(device: &Arc<VulkanDevice>, size: i32) -> VulkanTexture {
        use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};
        let info = TextureCreateInfo {
            width: size,
            height: size,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        VulkanTexture::from_create_info_with_mode(Arc::clone(device), &info, true)
            .expect("optimal texture")
    }

    #[test]
    fn failed_uploads_leave_the_texture_usable() {
        use crate::device::UPLOAD_STAGING_BUDGET;

        const STRIP: usize = 2048 * 512 * 4;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let texture = VulkanTexture::new(Arc::clone(&device), 2048, 1088).expect("texture");
        texture
            .upload(&vec![1; 2048 * 1088 * 4])
            .expect("first upload");
        let layout = texture.current_layout();

        // The second of three strips does not get any memory.
        UPLOAD_STAGING_BUDGET.set(Some(1));
        texture
            .upload(&vec![2; 2048 * 1088 * 4])
            .expect_err("out of memory");
        assert_eq!(texture.current_layout(), layout);
        let texels = texture.download().expect("download");
        assert!(texels[..STRIP].iter().all(|&byte| byte == 2), "uploaded");
        assert!(texels[STRIP..].iter().all(|&byte| byte == 1), "kept");
    }

    #[test]
    fn slices_left_in_two_layouts_by_a_failed_upload_are_discarded() {
        use crate::device::UPLOAD_STAGING_BUDGET;
        use ryujinx_graphics_gal::Format;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // D24S8 on GPUs that only have D32FS8 is uploaded one slice at a time.
        let aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let Ok(texture) = VulkanTexture::create_image_texture(
            Arc::new(device),
            8,
            8,
            1,
            1,
            2,
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::Format::D32_SFLOAT_S8_UINT,
            Format::D24UnormS8Uint,
            aspect,
            vk::ImageAspectFlags::DEPTH,
            1,
            vk::SampleCountFlags::TYPE_1,
            ImageCreation::new(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
            ),
            vk::ComponentMapping::default(),
        ) else {
            eprintln!("skipping: D32_SFLOAT_S8_UINT unsupported");
            return;
        };
        let pixels = [0x5a; 8 * 8 * 4 * 2];
        texture.upload_with_mode(&pixels, false).expect("upload");
        assert_eq!(texture.current_layout(), vk::ImageLayout::GENERAL);

        // No slice was touched yet.
        UPLOAD_STAGING_BUDGET.set(Some(0));
        let result = texture.upload_with_mode(&pixels, true);
        result.expect_err("out of memory");
        assert_eq!(texture.current_layout(), vk::ImageLayout::GENERAL);

        UPLOAD_STAGING_BUDGET.set(Some(1));
        let result = texture.upload_with_mode(&pixels, true);
        result.expect_err("out of memory");
        assert_eq!(texture.current_layout(), vk::ImageLayout::UNDEFINED);

        texture.upload_with_mode(&pixels, true).expect("upload");
        assert_eq!(
            texture.current_layout(),
            texture.upload_target_layout_for(true)
        );
        let uploaded = texture.download().expect("download");
        texture.upload_with_mode(&pixels, false).expect("upload");
        assert_eq!(texture.download().expect("download"), uploaded);
    }

    #[test]
    fn upload_and_copy_stay_in_optimal_layout_without_general_detour() {
        use crate::buffer::BufferRegistry;
        use crate::device::BARRIERS_TO_GENERAL;
        use ryujinx_graphics_gal::types::{Extents2D, Rectangle};
        use ryujinx_graphics_gal::{BufferRange, Texture as _};

        const SIZE: usize = 8 * 8 * 4;
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let src = create_optimal(&device, 8).with_buffer_registry(Arc::clone(&registry));
        let dst = create_optimal(&device, 8);
        let mut pixels: Vec<u8> = (0..SIZE).map(|i| u8::try_from(i % 251).unwrap()).collect();
        let start = BARRIERS_TO_GENERAL.get();

        src.upload_with_mode(&pixels, true).expect("upload");
        dst.upload_with_mode(&[0; SIZE], true).expect("upload");
        assert_eq!(src.current_layout(), sampled);
        src.copy_to_layer_with_mode(&dst, 0, 0, 0, 0, true);
        assert_eq!(
            (src.current_layout(), dst.current_layout()),
            (sampled, sampled)
        );
        assert_eq!(dst.download().expect("layer copy"), pixels);

        // The remaining operations keep the layout that the image already has.
        pixels[..4].copy_from_slice(&[1, 2, 3, 4]);
        let texel = Rectangle {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        src.set_data_region(pixels[..4].to_vec(), 0, 0, texel);
        let full = Extents2D {
            x1: 0,
            y1: 0,
            x2: 8,
            y2: 8,
        };
        src.copy_to_region(&dst, full, full, false);
        assert_eq!(dst.download().expect("region copy"), pixels);
        // A flipped copy is a blit.
        let flipped = Extents2D {
            y1: 8,
            y2: 0,
            ..full
        };
        src.copy_to_region(&dst, full, flipped, false);
        let rows: Vec<u8> = pixels.chunks(8 * 4).rev().flatten().copied().collect();
        assert_eq!(dst.download().expect("blit"), rows);

        let handle = registry.create(&device, SIZE + 64).expect("buffer");
        let range = BufferRange {
            handle,
            offset: 32,
            size: i32::try_from(SIZE).unwrap(),
            write: true,
        };
        src.copy_to_buffer(range, 0, 0, 0);
        assert_eq!(registry.get_data(handle, 32, SIZE), pixels);
        src.set_data_layer_level_with_mode(&pixels, 0, 0, true)
            .expect("slice upload");
        assert_eq!(
            (src.current_layout(), dst.current_layout()),
            (sampled, sampled)
        );
        assert_eq!(
            BARRIERS_TO_GENERAL.get(),
            start,
            "no detour through GENERAL"
        );

        // Copies within one subresource need GENERAL, but only during the copy.
        let half = |x1: i32| Extents2D {
            x1,
            y1: 0,
            x2: x1 + 4,
            y2: 8,
        };
        src.copy_to_region(&src, half(0), half(4), false);
        assert_eq!(src.current_layout(), sampled);
        assert_eq!(BARRIERS_TO_GENERAL.get(), start + 1);
        for row in pixels.chunks_mut(8 * 4) {
            row.copy_within(..16, 16);
        }
        assert_eq!(src.download().expect("self copy"), pixels);
        registry.clear(&device);
    }

    /// The memory size of the image of `tex`.
    fn image_bytes(tex: &VulkanTexture) -> u64 {
        let backing = tex.backing.as_ref().expect("backing");
        backing.allocation.as_ref().expect("allocation").size()
    }

    /// Open a command buffer, which keeps everything that is dropped with
    /// [`VulkanDevice::defer_drop`] until it was submitted and has finished.
    fn open_command_buffer(device: &VulkanDevice) {
        device.record_batched(|_| ()).expect("command buffer");
        assert!(device.recorder().has_active_slot());
    }

    #[test]
    fn retired_image_backing_frees_vram_immediately_on_drop() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = create_optimal(&device, 256);
        tex.upload_with_mode(&vec![0x3C; 256 * 256 * 4], true)
            .expect("upload");
        device.flush_and_wait().expect("idle");
        open_command_buffer(&device);

        let bytes = image_bytes(&tex);
        let backing = tex.backing.as_ref().expect("backing");
        let views: Vec<_> = backing.views.lock().iter().map(|&(_, v)| v).collect();
        assert_ne!(views, []);
        let allocated = device.allocated_bytes();
        let _ = device.vram_usage_mib();
        assert!(device.is_vram_usage_cached());

        drop(tex);
        assert_eq!(device.allocated_bytes(), allocated - bytes);
        assert!(!device.is_vram_usage_cached());
        assert!(views.iter().all(|&view| !device.is_image_view_live(view)));
        assert!(
            device.recorder().has_active_slot(),
            "nothing was submitted for it"
        );
    }

    #[test]
    fn in_flight_or_bindless_image_backing_still_defers_drop() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let check = |name: &str, idle: bool, prepare: &dyn Fn(&VulkanTexture)| {
            let tex = create_optimal(&device, 256);
            tex.upload_with_mode(&vec![0xC3; 256 * 256 * 4], true)
                .expect("upload");
            if idle {
                device.flush_and_wait().expect("idle");
                open_command_buffer(&device);
            }
            prepare(&tex);
            let bytes = image_bytes(&tex);
            let allocated = device.allocated_bytes();
            drop(tex);
            assert_eq!(device.allocated_bytes(), allocated, "{name}: deferred");
            device.flush_and_wait().expect("idle");
            assert!(
                device.allocated_bytes() <= allocated - bytes,
                "{name}: freed once the GPU is done"
            );
        };
        check("in flight", false, &|_| ());
        check("bindless", true, &VulkanTexture::mark_in_descriptor_array);
        check("bound for drawing", true, &|tex| {
            let _ = tex.sampled_view();
        });

        // An image that nothing used yet counts as used by the open command buffer.
        open_command_buffer(&device);
        let tex = create_optimal(&device, 256);
        let allocated = device.allocated_bytes();
        drop(tex);
        assert_eq!(device.allocated_bytes(), allocated);
    }

    #[test]
    fn persistent_optimal_whole_image_and_single_slice_uniform_layout_invariant() {
        use ash::vk;
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, Texture as _, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let info_1x1 = TextureCreateInfo {
            width: 4,
            height: 4,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };

        // 1) Non-sparse persistent-optimal texture starts in UNDEFINED with zero barrier.
        let tex = VulkanTexture::from_create_info_with_mode(Arc::clone(&device), &info_1x1, true)
            .expect("create persistent-optimal 1x1 tex");
        assert_eq!(tex.current_layout(), vk::ImageLayout::UNDEFINED);
        assert_eq!(tex.layout_cell().backing_subresource_counts(), (1, 1));
        assert_eq!(
            tex.upload_target_layout_for(true),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            tex.upload_target_layout_for(false),
            vk::ImageLayout::GENERAL
        );

        // Full-image upload transitions UNDEFINED -> SHADER_READ_ONLY_OPTIMAL, and download preserves it.
        let pixels: Vec<u8> = (0..(4 * 4 * 4u32))
            .map(|i| u8::try_from((i * 11 + 3) & 0xFF).unwrap())
            .collect();
        tex.upload_with_mode(&pixels, true).expect("optimal upload");
        assert_eq!(
            tex.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(tex.download().expect("download"), pixels);
        assert_eq!(
            tex.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );

        // Full-image clear_zero lands in SHADER_READ_ONLY_OPTIMAL when unpinned.
        assert!(tex.clear_zero_with_mode(true));
        assert_eq!(
            tex.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert!(
            tex.download()
                .expect("zero readback")
                .iter()
                .all(|&b| b == 0)
        );

        // When pinned to GENERAL, uploads and clear_zero land in GENERAL.
        tex.layout_cell().pin_general();
        tex.upload_with_mode(&pixels, true).expect("pinned upload");
        assert_eq!(tex.current_layout(), vk::ImageLayout::GENERAL);
        assert!(tex.clear_zero_with_mode(true));
        assert_eq!(tex.current_layout(), vk::ImageLayout::GENERAL);
        tex.layout_cell().unpin_general();

        // 2) Multi-mip, multi-layer texture starting from UNDEFINED: single-slice
        // upload must promote the ENTIRE backing image to SHADER_READ_ONLY_OPTIMAL
        // first and leave all subresources uniformly in SHADER_READ_ONLY_OPTIMAL.
        let multi_info = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 2,
            levels: 3,
            target: Target::Texture2DArray,
            ..info_1x1
        };
        let multi =
            VulkanTexture::from_create_info_with_mode(Arc::clone(&device), &multi_info, true)
                .expect("create multi-mip array");
        assert_eq!(multi.current_layout(), vk::ImageLayout::UNDEFINED);
        assert_eq!(multi.layout_cell().backing_subresource_counts(), (3, 2));

        let mip1_pixels = vec![0x5Au8; 4 * 4 * 4];
        multi
            .set_data_layer_level_with_mode(&mip1_pixels, 1, 1, true)
            .expect("single-slice upload from UNDEFINED");
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(multi.get_data_layer_level(1, 1), mip1_pixels);
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );

        // Subsequent single-slice upload while in SHADER_READ_ONLY_OPTIMAL keeps
        // the uniform layout intact without clobbering sibling mips.
        let mip0_pixels = vec![0xC3u8; 8 * 8 * 4];
        multi
            .set_data_layer_level_with_mode(&mip0_pixels, 0, 0, true)
            .expect("single-slice upload from SHADER_READ_ONLY_OPTIMAL");
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(multi.get_data_layer_level(0, 0), mip0_pixels);
        assert_eq!(multi.get_data_layer_level(1, 1), mip1_pixels);

        // Single-slice upload while in COLOR_ATTACHMENT_OPTIMAL restores slice back
        // to COLOR_ATTACHMENT_OPTIMAL (preserving sibling subresources).
        multi
            .transition_whole_image(
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )
            .expect("transition to color attachment optimal");
        let mip2_pixels = vec![0x99u8; 2 * 2 * 4];
        multi
            .set_data_layer_level_with_mode(&mip2_pixels, 0, 2, true)
            .expect("single-slice upload from COLOR_ATTACHMENT_OPTIMAL");
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(multi.get_data_layer_level(0, 2), mip2_pixels);
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );

        // 3) Single-slice copy from SHADER_READ_ONLY_OPTIMAL src to UNDEFINED
        // multi-mip dst initializes the whole dst image uniformly.
        multi
            .transition_whole_image(
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("transition back to shader read");
        let dst = VulkanTexture::from_create_info_with_mode(Arc::clone(&device), &multi_info, true)
            .expect("create UNDEFINED multi-mip dst");
        assert_eq!(dst.current_layout(), vk::ImageLayout::UNDEFINED);
        multi.copy_to_layer_with_mode(&dst, 0, 1, 0, 0, true);
        assert_eq!(
            multi.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            dst.current_layout(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(dst.get_data_layer_level(1, 0), mip0_pixels);
    }

    #[test]
    fn buffer_view_cache_reuses_ping_pong_views_and_cleans_up_on_buffer_drop() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferRange, Format, Texture as _};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let handle = registry.create(&device, 4096).expect("create buffer");

        let tex = VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32G32B32A32Float)
            .with_buffer_registry(Arc::clone(&registry));
        let align =
            i32::try_from(device.min_texel_buffer_offset_alignment().max(256)).unwrap_or(256);

        let range_a = BufferRange {
            handle,
            offset: 0,
            size: 256,
            write: false,
        };
        let range_b = BufferRange {
            handle,
            offset: align,
            size: 256,
            write: false,
        };

        tex.set_storage(range_a);
        let view_a1 = tex.buffer_view();
        assert_ne!(view_a1, vk::BufferView::null());
        assert_eq!(device.cached_buffer_view_count(), 1);

        // Switching to a second offset caches a second view WITHOUT dropping view_a1.
        tex.set_storage(range_b);
        let second_view = tex.buffer_view();
        assert_ne!(second_view, vk::BufferView::null());
        assert_ne!(second_view, view_a1);
        assert_eq!(device.cached_buffer_view_count(), 2);

        // Ping-ponging back to range_a and range_b reuses the exact cached VkBufferView handles!
        tex.set_storage(range_a);
        assert_eq!(tex.buffer_view(), view_a1);
        tex.set_storage(range_b);
        assert_eq!(tex.buffer_view(), second_view);
        assert_eq!(device.cached_buffer_view_count(), 2);

        // Dropping the texture keeps cached views alive until the owning buffer drops.
        drop(tex);
        assert_eq!(device.cached_buffer_view_count(), 2);

        // Deleting the owning buffer retires and removes all cached views for it.
        registry.delete(&device, handle);
        device.flush_and_wait().expect("drain deferred buffer drop");
        assert_eq!(device.cached_buffer_view_count(), 0);
    }

    #[test]
    fn buffer_texture_clears_stale_cached_view_on_buffer_delete_and_recreates_live_view() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferHandle, BufferRange, Format, Texture as _};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let handle_a = registry.create(&device, 4096).expect("create buffer a");

        let tex = VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32G32B32A32Float)
            .with_buffer_registry(Arc::clone(&registry));
        let tex_range =
            VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32G32B32A32Float)
                .with_buffer_registry(Arc::clone(&registry));
        let tex_handle =
            VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32G32B32A32Float)
                .with_buffer_registry(Arc::clone(&registry));

        let range_a = BufferRange {
            handle: handle_a,
            offset: 0,
            size: 256,
            write: false,
        };
        tex.set_storage(range_a);
        tex_range.set_storage(range_a);
        tex_handle.set_storage(range_a);
        let view_a = tex.buffer_view();
        assert_ne!(view_a, vk::BufferView::null());
        assert!(device.is_buffer_view_live(view_a));
        assert_eq!(tex_range.buffer_view_and_range().0, view_a);
        assert_eq!(tex_handle.buffer_view_and_handle(), (view_a, handle_a));

        // Deleting the backing buffer immediately unregisters its cached views,
        // so live textures must never hand out a retired/freed VkBufferView.
        registry.delete(&device, handle_a);
        assert!(!device.is_buffer_view_live(view_a));
        assert_eq!(tex.buffer_view(), vk::BufferView::null());
        assert_eq!(tex_range.buffer_view_and_range().0, vk::BufferView::null());
        assert_eq!(
            tex_handle.buffer_view_and_handle(),
            (vk::BufferView::null(), BufferHandle::NULL)
        );
        device.flush_and_wait().expect("drain deferred buffer drop");

        // Re-binding storage onto a new buffer must create and return a fresh
        // live view rather than taking a stale cache hit.
        let handle_b = registry.create(&device, 4096).expect("create buffer b");
        let range_b = BufferRange {
            handle: handle_b,
            offset: 0,
            size: 256,
            write: false,
        };
        tex.set_storage(range_b);
        let view_b = tex.buffer_view();
        assert_ne!(view_b, vk::BufferView::null());
        assert!(device.is_buffer_view_live(view_b));
        assert_eq!(tex.buffer_view_and_handle(), (view_b, handle_b));

        // Even when `set_storage` runs before any getter clears a dead view, it
        // must reject the dead cached view and create a fresh live one.
        registry.delete(&device, handle_b);
        device.flush_and_wait().expect("drain second buffer drop");
        let handle_c = registry.create(&device, 4096).expect("create buffer c");
        tex.set_storage(BufferRange {
            handle: handle_c,
            offset: 0,
            size: 256,
            write: false,
        });
        let view_c = tex.buffer_view();
        assert_ne!(view_c, vk::BufferView::null());
        assert!(device.is_buffer_view_live(view_c));
        assert_eq!(tex.buffer_view_and_handle(), (view_c, handle_c));

        drop(tex);
        drop(tex_range);
        drop(tex_handle);
        registry.delete(&device, handle_c);
        device.flush_and_wait().expect("drain third buffer drop");
        assert_eq!(device.cached_buffer_view_count(), 0);
    }

    #[test]
    fn intel_windows_pins_r11g11b10_by_default_with_env_override() {
        use std::ffi::OsStr;

        assert_eq!(
            super::intel_force_pin_r11g11b10_for(None),
            cfg!(target_os = "windows")
        );
        assert!(super::intel_force_pin_r11g11b10_for(Some(OsStr::new("1"))));
        assert!(super::intel_force_pin_r11g11b10_for(Some(OsStr::new(
            "true"
        ))));
        assert!(!super::intel_force_pin_r11g11b10_for(Some(OsStr::new("0"))));
        assert!(!super::intel_force_pin_r11g11b10_for(Some(OsStr::new(
            "false"
        ))));
    }
}
