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

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo};

use crate::VulkanError;
use crate::cb_pool::DeferredResource;
use crate::device::VulkanDevice;
use crate::format_table::{
    gal_to_vk_format, select_image_format_and_usage, vk_format_aligned_image_byte_size,
    vk_format_block_info, vk_format_image_byte_size, vk_format_is_compressed, vk_format_is_integer,
};

/// A single raw device-local `VkDeviceMemory` slab carved into sparse tiles.
struct SparseSlab {
    memory: vk::DeviceMemory,
    size: u64,
    next_offset: u64,
}

/// On-demand physical memory allocator & page-binding tracker for a Vulkan
/// `SPARSE_BINDING | SPARSE_RESIDENCY` 2D / 2D-array image.
struct SparseImageState {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    layers: u32,
    mem_type_index: u32,
    fallback_mem_type_index: Option<u32>,
    low_vram: bool,
    block_alignment: u64,
    granularity: vk::Extent3D,
    mip_tail_first_lod: u32,
    mip_tail_size: u64,
    mip_tail_offset: u64,
    mip_tail_stride: u64,
    single_mip_tail: bool,
    bound_blocks: std::collections::HashSet<(u32, u32, u32, u32)>,
    bound_mip_tails: std::collections::HashSet<u32>,
    slabs: Vec<SparseSlab>,
}

impl SparseImageState {
    fn alloc_chunk(&mut self, size: u64) -> Result<(vk::DeviceMemory, u64), VulkanError> {
        let align = self.block_alignment.max(65_536);
        let aligned = size.div_ceil(align).saturating_mul(align).max(align);
        if let Some(slab) = self.slabs.last_mut() {
            if slab.next_offset.saturating_add(aligned) <= slab.size {
                let off = slab.next_offset;
                slab.next_offset += aligned;
                return Ok((slab.memory, off));
            }
        }
        // Grow slabs from 4 MiB -> 8 MiB -> 16 MiB (capped at 8 MiB on <= 6 GiB
        // GPUs to limit sparse slack) so small sparse textures use minimal VRAM
        // while large virtual textures stay well under `maxMemoryAllocationCount`.
        let target_slab: u64 = match self.slabs.len() {
            0 => 4 * 1024 * 1024,
            1 => 8 * 1024 * 1024,
            _ if self.low_vram => 8 * 1024 * 1024,
            _ => 16 * 1024 * 1024,
        };
        let slab_size = aligned
            .max(target_slab)
            .div_ceil(align)
            .saturating_mul(align);
        let memory = self.device.allocate_sparse_memory_resilient(
            slab_size,
            self.mem_type_index,
            self.fallback_mem_type_index,
        )?;
        self.slabs.push(SparseSlab {
            memory,
            size: slab_size,
            next_offset: aligned,
        });
        Ok((memory, 0))
    }

    /// Ensures every sparse block and mip-tail touched by `regions`
    /// (`(layer, level, x, y, w, h)`) has resident device-local backing memory,
    /// submitting at most one batched `vkQueueBindSparse`.
    fn ensure_regions_bound(
        &mut self,
        regions: &[(u32, u32, u32, u32, u32, u32)],
    ) -> Result<(), VulkanError> {
        let mut image_binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
        let mut opaque_binds: Vec<vk::SparseMemoryBind> = Vec::new();

        let gx = self.granularity.width.max(1);
        let gy = self.granularity.height.max(1);

        for &(layer, level, x, y, w, h) in regions {
            if layer >= self.layers || w == 0 || h == 0 {
                continue;
            }
            if level >= self.mip_tail_first_lod {
                if self.mip_tail_size == 0 {
                    continue;
                }
                let tail_key = if self.single_mip_tail { 0 } else { layer };
                if self.bound_mip_tails.insert(tail_key) {
                    let (memory, mem_off) = self.alloc_chunk(self.mip_tail_size)?;
                    let res_off = if self.single_mip_tail {
                        self.mip_tail_offset
                    } else {
                        self.mip_tail_offset
                            .saturating_add(u64::from(layer).saturating_mul(self.mip_tail_stride))
                    };
                    opaque_binds.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(res_off)
                            .size(self.mip_tail_size)
                            .memory(memory)
                            .memory_offset(mem_off),
                    );
                }
            } else {
                let mip_w = (self.width >> level).max(1);
                let mip_h = (self.height >> level).max(1);
                let bx0 = x / gx;
                let bx1 = x.saturating_add(w).min(mip_w).div_ceil(gx);
                let by0 = y / gy;
                let by1 = y.saturating_add(h).min(mip_h).div_ceil(gy);
                for by in by0..by1 {
                    for bx in bx0..bx1 {
                        if self.bound_blocks.insert((layer, level, bx, by)) {
                            let (memory, mem_off) = self.alloc_chunk(self.block_alignment)?;
                            let ox = bx.saturating_mul(gx);
                            let oy = by.saturating_mul(gy);
                            let ew = gx.min(mip_w.saturating_sub(ox)).max(1);
                            let eh = gy.min(mip_h.saturating_sub(oy)).max(1);
                            image_binds.push(
                                vk::SparseImageMemoryBind::default()
                                    .subresource(
                                        vk::ImageSubresource::default()
                                            .aspect_mask(self.aspect)
                                            .mip_level(level)
                                            .array_layer(layer),
                                    )
                                    .offset(vk::Offset3D {
                                        x: i32::try_from(ox).unwrap_or(i32::MAX),
                                        y: i32::try_from(oy).unwrap_or(i32::MAX),
                                        z: 0,
                                    })
                                    .extent(vk::Extent3D {
                                        width: ew,
                                        height: eh,
                                        depth: 1,
                                    })
                                    .memory(memory)
                                    .memory_offset(mem_off),
                            );
                        }
                    }
                }
            }
        }

        if !image_binds.is_empty() || !opaque_binds.is_empty() {
            self.device
                .bind_sparse_image_memory(self.image, &image_binds, &opaque_binds)?;
        }
        Ok(())
    }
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
    sparse: Option<parking_lot::Mutex<SparseImageState>>,
    byte_weight: u64,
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
}

impl ImageBacking {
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
            if let Some((ow, oh, ofmt, oimg, oalloc)) = guard.take() {
                let (_, _, obpb) = vk_format_block_info(ofmt);
                self.device.defer_drop(
                    DeferredResource::Image(oimg, Some(oalloc)),
                    u64::from(ow) * u64::from(oh) * u64::from(obpb),
                );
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
        for slot in [&self.src_blit_scratch, &self.dst_blit_scratch] {
            if let Ok(mut scratch) = slot.lock() {
                if let Some((w, h, fmt, img, alloc)) = scratch.take() {
                    let (_, _, bpb) = vk_format_block_info(fmt);
                    self.device.defer_drop(
                        DeferredResource::Image(img, Some(alloc)),
                        u64::from(w) * u64::from(h) * u64::from(bpb),
                    );
                }
            }
        }
        for (_, view) in std::mem::take(self.views.get_mut()) {
            self.device.invalidate_view_framebuffers(view);
            self.device.defer_drop(DeferredResource::ImageView(view), 0);
        }
        if self.image != vk::Image::null() {
            if let Some(sparse_mtx) = self.sparse.take() {
                let state = sparse_mtx.into_inner();
                let total_bytes: u64 = state.slabs.iter().map(|s| s.size).sum();
                let slabs: Vec<vk::DeviceMemory> =
                    state.slabs.into_iter().map(|s| s.memory).collect();
                self.device.defer_drop(
                    DeferredResource::SparseImage(self.image, slabs),
                    total_bytes,
                );
            } else {
                self.device.defer_drop(
                    DeferredResource::Image(self.image, self.allocation.take()),
                    self.byte_weight,
                );
            }
        }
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
    /// is created with, and the current `(view, vk_buffer, offset, range, handle)`
    /// cache (`set_storage` points it at a buffer). `texel_format` is `UNDEFINED`
    /// for ordinary image textures.
    texel_format: vk::Format,
    buffer_view: Mutex<(
        vk::BufferView,
        vk::Buffer,
        u64,
        u64,
        ryujinx_graphics_gal::BufferHandle,
    )>,
}

/// Tracked layout of an image, shared by all textures viewing it.
#[derive(Clone)]
pub(crate) struct ImageLayoutCell(Arc<AtomicU32>);

impl ImageLayoutCell {
    fn new(layout: vk::ImageLayout) -> Self {
        Self(Arc::new(AtomicU32::new(Self::to_bits(layout))))
    }

    const fn to_bits(layout: vk::ImageLayout) -> u32 {
        u32::from_ne_bytes(layout.as_raw().to_ne_bytes())
    }

    /// The current layout.
    #[inline]
    #[must_use]
    pub(crate) fn get(&self) -> vk::ImageLayout {
        let bits = self.0.load(Ordering::Acquire);
        vk::ImageLayout::from_raw(i32::from_ne_bytes(bits.to_ne_bytes()))
    }

    /// Overwrite the current layout.
    #[inline]
    pub(crate) fn set(&self, layout: vk::ImageLayout) {
        self.0.store(Self::to_bits(layout), Ordering::Release);
    }

    /// Whether both cells track the same image.
    #[inline]
    #[must_use]
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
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
            usage,
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::COLOR,
            1,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
            vk::ComponentMapping::default(),
        )
    }

    /// Create a Vulkan texture from a full GAL [`TextureCreateInfo`] (supporting
    /// real color/compressed/depth formats, mip levels, layers, swizzles, and
    /// `Target::TextureBuffer`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image/view creation fails.
    #[allow(clippy::too_many_lines)]
    pub fn from_create_info(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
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
        let flags = if image_type == vk::ImageType::TYPE_3D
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
            usage,
            aspect,
            sampled_aspect,
            requested_samples,
            samples,
            flags,
            swizzle,
        )
    }

    /// Create a sparse virtual Vulkan texture (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// allocating zero upfront VRAM and binding 64 KiB backing blocks on demand
    /// during `upload_sparse_regions`. Falls back to [`Self::from_create_info`]
    /// if the device or format does not support sparse 2D residency.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if both sparse and fallback creation fail.
    #[allow(clippy::too_many_lines)]
    pub fn from_create_info_sparse(
        device: Arc<VulkanDevice>,
        info: &TextureCreateInfo,
    ) -> Result<Self, VulkanError> {
        if !device.sparse_image_2d_supported() || info.samples > 1 {
            return Self::from_create_info(device, info);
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
            _ => return Self::from_create_info(device, info),
        };

        let (vk_format, _, aspect) =
            select_image_format_and_usage(device.instance(), device.physical_device(), info.format);
        if aspect != vk::ImageAspectFlags::COLOR {
            return Self::from_create_info(device, info);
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
            return Self::from_create_info(device, info);
        };

        let Some(mem_type_index) = device.find_device_local_memory_type(mem_reqs.memory_type_bits)
        else {
            device.defer_drop(DeferredResource::Image(image, None), 0);
            return Self::from_create_info(device, info);
        };
        let fallback_mem_type_index =
            device.find_non_device_local_memory_type(mem_reqs.memory_type_bits);

        let Some(color_req) = sparse_reqs.iter().find(|r| {
            r.format_properties
                .aspect_mask
                .contains(vk::ImageAspectFlags::COLOR)
        }) else {
            device.defer_drop(DeferredResource::Image(image, None), 0);
            return Self::from_create_info(device, info);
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

        let mut sparse_state = SparseImageState {
            device: Arc::clone(&device),
            image,
            aspect,
            width,
            height,
            layers,
            mem_type_index,
            fallback_mem_type_index,
            low_vram: device.is_low_vram_device(),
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
            bound_blocks: std::collections::HashSet::new(),
            bound_mip_tails: std::collections::HashSet::new(),
            slabs: Vec::new(),
        };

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
                let mut meta_binds = Vec::with_capacity(count as usize);
                for layer in 0..count {
                    if let Ok((memory, mem_off)) =
                        sparse_state.alloc_chunk(meta_req.image_mip_tail_size)
                    {
                        let res_off = meta_req.image_mip_tail_offset.saturating_add(
                            u64::from(layer).saturating_mul(meta_req.image_mip_tail_stride),
                        );
                        meta_binds.push(
                            vk::SparseMemoryBind::default()
                                .resource_offset(res_off)
                                .size(meta_req.image_mip_tail_size)
                                .memory(memory)
                                .memory_offset(mem_off)
                                .flags(vk::SparseMemoryBindFlags::METADATA),
                        );
                    }
                }
                if !meta_binds.is_empty() {
                    let _ = device.bind_sparse_image_memory(image, &[], &meta_binds);
                }
            }
        }

        let swizzle = component_mapping_for_format(info.format, vk_format, info);
        let backing = Arc::new(ImageBacking {
            device: Arc::clone(&device),
            image,
            image_vk_format: vk_format,
            allocation: None,
            sparse: Some(parking_lot::Mutex::new(sparse_state)),
            byte_weight: 0,
            src_blit_scratch: Mutex::new(None),
            dst_blit_scratch: Mutex::new(None),
            views: parking_lot::Mutex::new(Vec::new()),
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
        let _ = device.transition_image_to_general(
            image,
            vk::ImageLayout::UNDEFINED,
            aspect,
            levels,
            layers,
        );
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
            layout: ImageLayoutCell::new(vk::ImageLayout::GENERAL),
            buffers: None,
            aspect,
            texel_format: vk::Format::UNDEFINED,
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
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
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        sampled_aspect: vk::ImageAspectFlags,
        requested_samples: u32,
        samples: vk::SampleCountFlags,
        flags: vk::ImageCreateFlags,
        swizzle: vk::ComponentMapping,
    ) -> Result<Self, VulkanError> {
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
        let (image, allocation) = device.create_image_2d(
            width, height, depth, image_type, vk_format, usage, levels, layers, samples, flags,
        )?;
        let byte_weight =
            (vk_format_image_byte_size(vk_format, width, height) as u64) * u64::from(layers);
        let backing = Arc::new(ImageBacking {
            device: Arc::clone(&device),
            image,
            image_vk_format: vk_format,
            allocation: Some(allocation),
            sparse: None,
            byte_weight,
            src_blit_scratch: Mutex::new(None),
            dst_blit_scratch: Mutex::new(None),
            views: parking_lot::Mutex::new(Vec::with_capacity(2)),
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

        // Transition immediately to GENERAL on the batched command buffer so
        // render passes (LOAD_OP_LOAD + GENERAL) and sampled descriptors are
        // always in a valid layout from first use.
        let _ = device.transition_image_to_general(
            image,
            vk::ImageLayout::UNDEFINED,
            aspect,
            levels,
            layers,
        );
        let initial_layout = vk::ImageLayout::GENERAL;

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
            layout: ImageLayoutCell::new(initial_layout),
            buffers: None,
            aspect,
            texel_format: vk::Format::UNDEFINED,
            buffer_view: Mutex::new((
                vk::BufferView::null(),
                vk::Buffer::null(),
                0,
                0,
                ryujinx_graphics_gal::BufferHandle::NULL,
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
            usage,
            aspect,
            sampled_aspect,
            1,
            vk::SampleCountFlags::TYPE_1,
            if aspect == vk::ImageAspectFlags::COLOR {
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
            } else {
                vk::ImageCreateFlags::empty()
            },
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
    pub(crate) const fn sampled_view(&self) -> vk::ImageView {
        self.sampled_view
    }

    /// Return the view of the backing image matching `key`, shared with every
    /// other texture over the same image.
    fn acquire_view(&self, key: ImageViewKey) -> Result<vk::ImageView, VulkanError> {
        self.backing.as_ref().map_or_else(
            || key.create(&self.device, self.image),
            |backing| backing.acquire_view(key),
        )
    }

    /// Persistent identity-swizzle `VkImageView` for `STORAGE_IMAGE` descriptors
    /// (`VUID-VkDescriptorImageInfo-imageView-00343` forbids non-identity swizzles
    /// on storage images; mirrors C# `TextureView.GetIdentityImageView`).
    #[must_use]
    pub(crate) fn storage_view(&self) -> vk::ImageView {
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
    pub(crate) const fn attachment_view(&self) -> vk::ImageView {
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
            // SAFETY: backing image carries `MUTABLE_FORMAT | EXTENDED_USAGE` and
            // remains alive for the lifetime of `self`; retired in `Drop`.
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
    pub(crate) const fn image(&self) -> vk::Image {
        self.image
    }

    /// The image's full aspect mask (`COLOR`, `DEPTH`, `STENCIL`, or `DEPTH | STENCIL`).
    #[must_use]
    pub(crate) const fn aspect(&self) -> vk::ImageAspectFlags {
        self.aspect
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
        self.buffer_view.lock().expect("buffer-view lock").0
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
        let guard = self.buffer_view.lock().expect("buffer-view lock");
        (
            guard.0,
            guard.4,
            usize::try_from(guard.2).unwrap_or(0),
            usize::try_from(guard.3).unwrap_or(0),
        )
    }

    /// The current `(VkBufferView, BufferHandle)` of a buffer texture so
    /// draws and dispatches can mark the underlying buffer used for the active
    /// submission id.
    ///
    /// # Panics
    ///
    /// Panics if the buffer-view lock is poisoned.
    #[must_use]
    pub(crate) fn buffer_view_and_handle(
        &self,
    ) -> (vk::BufferView, ryujinx_graphics_gal::BufferHandle) {
        let guard = self.buffer_view.lock().expect("buffer-view lock");
        (guard.0, guard.4)
    }

    /// The image's current tracked layout.
    #[must_use]
    pub(crate) fn current_layout(&self) -> vk::ImageLayout {
        self.layout.get()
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

    /// Upload `pixels` into the texture (batched, no CPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the upload fails.
    pub fn upload(&self, pixels: &[u8]) -> Result<(), VulkanError> {
        if self.image == vk::Image::null() || pixels.is_empty() {
            return Ok(());
        }
        let initial_layout = self.layout.get();
        let (base_arr_layer, base_z_off) = self.resolve_slice_layer_z(0, 0);
        if self.levels <= 1 && self.layers <= 1 {
            let new = self.device.upload_image_bytes(
                self.image,
                initial_layout,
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
            self.layout.set(new);
            return Ok(());
        }
        // Multi-mip / multi-layer upload: guest `convert_to_host_compatible_format`
        // lays out mip levels outer (`0..levels`), layers inner (`0..layers`),
        // with rows aligned to `HOST_STRIDE_ALIGNMENT` (4 bytes). Every
        // subresource starts in `initial_layout` (typically UNDEFINED on first
        // upload) and transitions individually to GENERAL; do NOT reuse the
        // returned GENERAL layout of slice 0 as `old_layout` for slices 1..N.
        let guest_vk_fmt = match self.gal_format {
            Format::S8UintD24Unorm | Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
            _ => self.vk_format,
        };
        // Fast batched multi-mip / multi-layer upload: emits ONE leading
        // `old_layout -> TRANSFER_DST_OPTIMAL` barrier, ONE chunked staging copy,
        // and ONE trailing `TRANSFER_DST_OPTIMAL -> GENERAL` barrier instead of
        // `2 * levels * layers` full `ALL_COMMANDS` GPU stalls.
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
                let final_layout = self.device.upload_image_subresources_batch(
                    self.image,
                    initial_layout,
                    self.aspect,
                    self.vk_format,
                    self.base_level,
                    self.levels,
                    if self.is_3d_image { 0 } else { self.base_layer },
                    if self.is_3d_image { 1 } else { self.layers },
                    &slices,
                )?;
                self.layout.set(final_layout);
                return Ok(());
            }
        }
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
                final_layout = self.device.upload_image_bytes(
                    self.image,
                    initial_layout,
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
                )?;
                offset += slice_len;
            }
        }
        self.layout.set(final_layout);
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
        let old = self.layout.get();
        let (arr_layer, z_off) = self.resolve_slice_layer_z(0, 0);
        let (data, new) = self.device.download_image_subresources(
            self.image,
            old,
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
        )?;
        self.layout.set(new);
        Ok(data)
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
        let old = self.current_layout();
        let (data, new) = self
            .device
            .download_image_bytes(
                self.image,
                old,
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
            .expect("texture download layer/level");
        self.set_layout(new);
        data
    }

    fn set_data(&self, data: Vec<u8>) {
        self.upload(&data).expect("texture upload");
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
        if !self.supports_clear_zero() {
            return false;
        }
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
        let to_gen = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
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
                        image_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_gen],
                    );
                }
            })
            .is_err()
        {
            return false;
        }
        self.set_layout(vk::ImageLayout::GENERAL);
        true
    }

    fn set_data_slice(&self, data: &[u8]) {
        self.upload(data).expect("texture upload");
    }

    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32) {
        if self.image == vk::Image::null() {
            return;
        }
        let lvl = u32::try_from(level)
            .unwrap_or(0)
            .min(self.levels.saturating_sub(1));
        let (arr_layer, z_off) = self.resolve_slice_layer_z(layer, lvl);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        let old = self.current_layout();
        let new = self
            .device
            .upload_image_bytes(
                self.image,
                old,
                self.aspect,
                self.gal_format,
                self.vk_format,
                w,
                h,
                1,
                self.base_level + lvl,
                arr_layer,
                z_off,
                &data,
            )
            .expect("texture upload layer/level");
        self.set_layout(new);
    }

    fn release(&self) {
        // Backing resources are deferred-freed in `Drop`.
    }

    fn copy_to(&self, dest: &Self, first_layer: i32, first_level: i32) {
        let dst_first_lvl = u32::try_from(first_level).unwrap_or(0);
        let dst_first_lyr = u32::try_from(first_layer).unwrap_or(0);
        let avail_dst_lvls = dest.levels.saturating_sub(dst_first_lvl).max(1);
        let level_count = self.levels.min(avail_dst_lvls).max(1);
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
    }

    #[allow(clippy::too_many_lines)]
    fn copy_to_layer(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    ) {
        if self.image == vk::Image::null() || dest.image == vk::Image::null() {
            return;
        }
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
            let src_slice = crate::msaa_copy::MsaaCopySlice {
                image: self.image,
                layout: self.current_layout(),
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
                layout: dest.current_layout(),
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
                self.set_layout(vk::ImageLayout::GENERAL);
                dest.set_layout(vk::ImageLayout::GENERAL);
            } else if self.samples == vk::SampleCountFlags::TYPE_1
                && dest.samples != vk::SampleCountFlags::TYPE_1
            {
                crate::msaa_copy::copy_non_ms_to_ms(&self.device, &src_slice, &dst_slice)
                    .expect("VulkanTexture::copy_to_layer copy_non_ms_to_ms");
                self.set_layout(vk::ImageLayout::GENERAL);
                dest.set_layout(vk::ImageLayout::GENERAL);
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
                    self.device
                        .copy_image_via_buffer(
                            self.image,
                            self.current_layout(),
                            self.aspect,
                            self.base_level + s_lvl,
                            s_arr,
                            s_z,
                            dest.image,
                            dest.current_layout(),
                            dest.aspect,
                            dest.base_level + d_lvl,
                            d_arr,
                            d_z,
                            width,
                            height,
                            sbpb,
                        )
                        .expect("VulkanTexture::copy_to_layer depth<->color via buffer");
                    self.set_layout(vk::ImageLayout::GENERAL);
                    dest.set_layout(vk::ImageLayout::GENERAL);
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
        self.device
            .copy_image(
                self.image,
                self.current_layout(),
                self.aspect,
                self.base_level + s_lvl,
                s_arr,
                s_z,
                dest.image,
                dest.current_layout(),
                dest.aspect,
                dest.base_level + d_lvl,
                d_arr,
                d_z,
                width,
                height,
                1,
            )
            .expect("VulkanTexture::copy_to");
        self.set_layout(vk::ImageLayout::GENERAL);
        dest.set_layout(vk::ImageLayout::GENERAL);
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
                    let w = u32::try_from(src_ext[2] - src_ext[0]).unwrap_or(1);
                    let h = u32::try_from(src_ext[3] - src_ext[1]).unwrap_or(1);
                    self.device
                        .resolve_image(
                            (
                                self.image,
                                self.current_layout(),
                                self.base_level,
                                s_arr,
                                src_ext[0],
                                src_ext[1],
                                s_z,
                            ),
                            (
                                dest.image,
                                dest.current_layout(),
                                dest.base_level,
                                d_arr,
                                dst_ext[0],
                                dst_ext[1],
                                d_z,
                            ),
                            w,
                            h,
                            1,
                        )
                        .expect("VulkanTexture::copy_to_region resolve");
                } else if !vk_format_is_compressed(self.vk_format)
                    && !vk_format_is_compressed(dest.vk_format)
                {
                    let min_x = src_ext[0].min(src_ext[2]);
                    let min_y = src_ext[1].min(src_ext[3]);
                    let max_x = src_ext[0].max(src_ext[2]);
                    let max_y = src_ext[1].max(src_ext[3]);
                    let rw = u32::try_from(max_x - min_x).unwrap_or(1).max(1);
                    let rh = u32::try_from(max_y - min_y).unwrap_or(1).max(1);
                    let (_, _, sbpb) = vk_format_block_info(self.vk_format);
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
                        self.device
                            .resolve_image(
                                (
                                    self.image,
                                    self.current_layout(),
                                    self.base_level,
                                    s_arr,
                                    min_x,
                                    min_y,
                                    s_z,
                                ),
                                (tmp_img, vk::ImageLayout::UNDEFINED, 0, 0, 0, 0, 0),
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
                            .blit_image(
                                (
                                    tmp_img,
                                    vk::ImageLayout::GENERAL,
                                    vk::ImageAspectFlags::COLOR,
                                    0,
                                    0,
                                    0,
                                ),
                                (
                                    dest.image,
                                    dest.current_layout(),
                                    dest.aspect,
                                    dest.base_level,
                                    d_arr,
                                    d_z,
                                ),
                                tmp_src_ext,
                                dst_ext,
                                allow_linear,
                            )
                            .expect("VulkanTexture::copy_to_region resolved blit");
                        self.device.defer_drop(
                            crate::cb_pool::DeferredResource::Image(tmp_img, Some(tmp_alloc)),
                            u64::from(rw) * u64::from(rh) * u64::from(sbpb),
                        );
                    }
                }
                self.set_layout(vk::ImageLayout::GENERAL);
                dest.set_layout(vk::ImageLayout::GENERAL);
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
            let w = u32::try_from(src_ext[2] - src_ext[0]).unwrap_or(1);
            let h = u32::try_from(src_ext[3] - src_ext[1]).unwrap_or(1);
            self.device
                .copy_image_region(
                    (
                        self.image,
                        self.current_layout(),
                        self.aspect,
                        self.base_level,
                        s_arr,
                        src_ext[0],
                        src_ext[1],
                        s_z,
                    ),
                    (
                        dest.image,
                        dest.current_layout(),
                        dest.aspect,
                        dest.base_level,
                        d_arr,
                        dst_ext[0],
                        dst_ext[1],
                        d_z,
                    ),
                    w,
                    h,
                    1,
                )
                .expect("VulkanTexture::copy_to_region copy");
            self.set_layout(vk::ImageLayout::GENERAL);
            dest.set_layout(vk::ImageLayout::GENERAL);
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
                                self.current_layout(),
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
                                    self.current_layout(),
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
                    self.current_layout(),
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
                    .blit_image(
                        blit_src,
                        (
                            scratch_img,
                            vk::ImageLayout::GENERAL,
                            vk::ImageAspectFlags::COLOR,
                            0,
                            0,
                            0,
                        ),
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
                            dest.current_layout(),
                            dest.aspect,
                            dest.base_level,
                            d_arr,
                            dx,
                            dy,
                            d_z,
                        ),
                        bw,
                        bh,
                        1,
                    )
                    .expect("VulkanTexture::copy_to_region dst reinterpret copy");
                self.set_layout(vk::ImageLayout::GENERAL);
                dest.set_layout(vk::ImageLayout::GENERAL);
                return;
            }
        }
        self.device
            .blit_image(
                blit_src,
                (
                    dest.image,
                    dest.current_layout(),
                    dest.aspect,
                    dest.base_level,
                    d_arr,
                    d_z,
                ),
                blit_src_ext,
                dst_ext,
                allow_linear,
            )
            .expect("VulkanTexture::copy_to_region");
        self.set_layout(vk::ImageLayout::GENERAL);
        dest.set_layout(vk::ImageLayout::GENERAL);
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
        let (s_arr, _) = self.resolve_slice_layer_z(0, 0);
        let (d_arr, _) = dest.resolve_slice_layer_z(0, 0);
        let src_view = self.sampled_view();
        let dst_view = dest.storage_view();
        if crate::msaa_copy::blit_srgb_to_linear(
            &self.device,
            self.image,
            self.current_layout(),
            src_view,
            self.base_level,
            s_arr,
            self.is_3d_image,
            dest.image,
            dest.current_layout(),
            dst_view,
            dest.base_level,
            d_arr,
            dest.is_3d_image,
            dest.width,
            dest.height,
        )
        .is_ok()
        {
            self.set_layout(vk::ImageLayout::GENERAL);
            dest.set_layout(vk::ImageLayout::GENERAL);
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
        let sub_id = self.device.recorder().current_submission_id();
        let Some((buffer, buf_size)) = registry.vk_buffer_marked_written(range.handle, sub_id)
        else {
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
        if buf_off.saturating_add(needed) > buf_size as u64 {
            return;
        }
        let new = self
            .device
            .copy_image_to_buffer(
                self.image,
                self.current_layout(),
                self.aspect,
                self.base_level + lvl,
                arr_layer,
                z_off,
                buffer,
                buf_off,
                buffer_row_length,
                w,
                h,
            )
            .expect("VulkanTexture::copy_to_buffer");
        self.set_layout(new);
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
                    let att_layers = if view_type == vk::ImageViewType::TYPE_3D {
                        view_depth
                    } else {
                        view_layers
                    };
                    let att_ty = if att_layers > 1 {
                        vk::ImageViewType::TYPE_2D_ARRAY
                    } else {
                        vk::ImageViewType::TYPE_2D
                    };
                    self.acquire_view(ImageViewKey::new(
                        att_ty,
                        view_vk_format,
                        self.aspect,
                        vk::ComponentMapping::default(),
                        base_level,
                        1,
                        base_layer,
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
                            base_layer,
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
        if let Some(ref backing) = self.backing {
            if let Some(ref sparse) = backing.sparse {
                let _ = sparse.lock().ensure_regions_bound(&[(
                    arr_layer,
                    self.base_level + lvl,
                    ux,
                    uy,
                    width,
                    height,
                )]);
            }
        }
        let new = self
            .device
            .upload_pixels_region(
                self.image,
                self.current_layout(),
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
        self.set_layout(new);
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
        type SparseValidIndex = (usize, u32, u32, i32, i32, i32, u32, u32);
        type PixelRegionBatch<'a> = (u32, u32, i32, i32, i32, u32, u32, &'a [u8]);
        if self.image == vk::Image::null() || regions.is_empty() {
            return;
        }
        let (bw, bh, _) = vk_format_block_info(self.vk_format);
        let mut bind_rects: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::with_capacity(regions.len());
        let mut valid_indices: Vec<SparseValidIndex> = Vec::with_capacity(regions.len());
        for (idx, (layer, level, region, data)) in regions.iter().enumerate() {
            if data.is_empty() || *level < 0 || *layer < 0 {
                continue;
            }
            let Ok(lvl) = u32::try_from(*level) else {
                continue;
            };
            if lvl >= self.levels {
                continue;
            }
            let (arr_layer, z_off) = self.resolve_slice_layer_z(*layer, lvl);
            let mip_w = (self.width >> lvl).max(1);
            let mip_h = (self.height >> lvl).max(1);
            let Ok(ux) = u32::try_from(region.x.max(0)) else {
                continue;
            };
            let Ok(uy) = u32::try_from(region.y.max(0)) else {
                continue;
            };
            if ux >= mip_w || uy >= mip_h {
                continue;
            }
            let w = u32::try_from(region.width).unwrap_or(0).min(mip_w - ux);
            let h = u32::try_from(region.height).unwrap_or(0).min(mip_h - uy);
            if w == 0 || h == 0 {
                continue;
            }
            if (bw > 1 || bh > 1) && (ux % bw != 0 || uy % bh != 0) {
                continue;
            }
            bind_rects.push((arr_layer, self.base_level + lvl, ux, uy, w, h));
            valid_indices.push((
                idx,
                self.base_level + lvl,
                arr_layer,
                i32::try_from(ux).unwrap_or(i32::MAX),
                i32::try_from(uy).unwrap_or(i32::MAX),
                z_off,
                w,
                h,
            ));
        }
        if valid_indices.is_empty() {
            return;
        }
        if let Some(ref backing) = self.backing {
            if let Some(ref sparse) = backing.sparse {
                let bind_res = sparse.lock().ensure_regions_bound(&bind_rects);
                if let Err(err) = bind_res {
                    tracing::warn!(
                        target: "gpu",
                        "VulkanTexture::upload_sparse_regions bind failed: {err}"
                    );
                    return;
                }
            }
        }
        let batch: Vec<PixelRegionBatch<'_>> = valid_indices
            .iter()
            .map(|&(idx, lvl, layer, x, y, z, w, h)| {
                (lvl, layer, x, y, z, w, h, regions[idx].3.as_slice())
            })
            .collect();
        if let Ok(new_layout) = self.device.upload_pixels_regions_batch(
            self.image,
            self.current_layout(),
            self.aspect,
            self.vk_format,
            self.levels,
            self.layers,
            &batch,
        ) {
            self.set_layout(new_layout);
        }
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
            let mut guard = self.buffer_view.lock().expect("buffer-view lock");
            if guard.0 != vk::BufferView::null()
                && guard.1 == vk_buffer
                && guard.2 == offset
                && guard.3 == range
            {
                guard.4 = buffer.handle;
                drop(guard);
                return;
            }
        }
        if let Ok(view) =
            self.device
                .create_buffer_view(vk_buffer, self.texel_format, offset, range)
        {
            let old = {
                let mut slot = self.buffer_view.lock().expect("buffer-view lock");
                std::mem::replace(&mut *slot, (view, vk_buffer, offset, range, buffer.handle)).0
            };
            if old != vk::BufferView::null() {
                self.device.defer_drop(DeferredResource::BufferView(old), 0);
            }
        }
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        let view = self.buffer_view.get_mut().expect("buffer-view lock").0;
        if view != vk::BufferView::null() {
            self.device
                .defer_drop(DeferredResource::BufferView(view), 0);
        }
        // Views cached on the image outlive this texture; only overflow views
        // created past `MAX_CACHED_VIEWS` are owned here.
        let owned = |view: vk::ImageView| {
            view != vk::ImageView::null()
                && !self.backing.as_ref().is_some_and(|b| b.owns_view(view))
        };
        if owned(self.attachment_view) {
            self.device
                .invalidate_view_framebuffers(self.attachment_view);
            if self.distinct_attachment_view {
                self.device
                    .defer_drop(DeferredResource::ImageView(self.attachment_view), 0);
            }
        }
        if let Some(&view) = self.storage_identity_view.get() {
            if owned(view) && view != self.sampled_view && view != self.attachment_view {
                self.device.defer_drop(DeferredResource::ImageView(view), 0);
            }
        }
        if let Some(&view) = self.present_unorm_view.get() {
            if view != vk::ImageView::null() {
                self.device.defer_drop(DeferredResource::ImageView(view), 0);
            }
        }
        if owned(self.sampled_view) {
            self.device
                .defer_drop(DeferredResource::ImageView(self.sampled_view), 0);
        }
        // `self.backing` drops here; if this was the last reference, its `Drop`
        // defers cached views + image + allocation cleanup until the active CB
        // retires.
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanTexture;
    use crate::device::VulkanDevice;
    use std::sync::Arc;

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

        let msaa_src = VulkanTexture::from_create_info(Arc::clone(&device), &msaa_info)
            .expect("create 4x msaa src");
        let dst_copy = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
            .expect("create 1x dst_copy");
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

            let src_1x = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
                .expect("create 1x src");
            let mid_4x = VulkanTexture::from_create_info(Arc::clone(&device), &msaa_info)
                .expect("create 4x msaa");
            let dst_1x = VulkanTexture::from_create_info(Arc::clone(&device), &single_info)
                .expect("create 1x dst");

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

        let src_backing = VulkanTexture::from_create_info(Arc::clone(&device), &backing_info)
            .expect("create R11G11B10Float backing");
        let src_view = src_backing.create_view(view_info, 0, 0);
        let dst_blit = VulkanTexture::from_create_info(Arc::clone(&device), &dst_info)
            .expect("create dst_blit");
        let dst_srgb = VulkanTexture::from_create_info(Arc::clone(&device), &dst_info)
            .expect("create dst_srgb");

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
}
