//! The on-screen present path: a real `VK_KHR_swapchain` over either a native
//! window surface (`winit` / `raw-window-handle`) or a `VK_EXT_headless_surface`.
//!
//! [`VulkanSwapchain`] manages swapchain creation, resizing/recreation, `VSync`
//! present-mode selection, color-space passthrough, and presenting rendered
//! images with full crop, horizontal/vertical flip, aspect-ratio
//! letterboxing/pillarboxing, black border clear, and RGBA/BGRA hardware blit
//! conversion via `vkCmdBlitImage` (plus verbatim `vkCmdCopyImage` when called
//! through [`present`](VulkanSwapchain::present)).
//!
//! Mirrors the swapchain half of C# `Ryujinx.Graphics.Vulkan.Window`.

use std::sync::Arc;

use ash::vk;
use ryujinx_graphics_gal::{ImageCrop, VSyncMode};

use crate::device::{VulkanDevice, VulkanError};

/// Source and destination blit coordinates in pixels, plus whether letterboxing
/// leaves uncovered border pixels that must be cleared to black.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentRegions {
    /// Source crop X0 (pixels).
    pub src_x0: i32,
    /// Source crop Y0 (pixels).
    pub src_y0: i32,
    /// Source crop X1 (pixels).
    pub src_x1: i32,
    /// Source crop Y1 (pixels).
    pub src_y1: i32,
    /// Destination blit X0 (pixels; may exceed `dst_x1` when `flip_x` is set).
    pub dst_x0: i32,
    /// Destination blit Y0 (pixels; may exceed `dst_y1` when `flip_y` is set).
    pub dst_y0: i32,
    /// Destination blit X1 (pixels).
    pub dst_x1: i32,
    /// Destination blit Y1 (pixels).
    pub dst_y1: i32,
    /// Whether letterbox/pillarbox padding requires clearing the swapchain image.
    pub needs_clear: bool,
}

/// Compute source crop and destination aspect-preserved / flipped blit bounds.
///
/// Mirrors C# `Ryujinx.Graphics.Vulkan.Window.Present` (`Window.cs:366-423`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn compute_present_regions(
    src_extent: vk::Extent2D,
    dst_extent: vk::Extent2D,
    crop: ImageCrop,
) -> PresentRegions {
    let sw = (src_extent.width.max(1)) as i32;
    let sh = (src_extent.height.max(1)) as i32;
    let dw = (dst_extent.width.max(1)) as i32;
    let dh = (dst_extent.height.max(1)) as i32;

    let (src_x0, src_x1) = if crop.left == 0 && crop.right == 0 {
        (0, sw)
    } else {
        let l = crop.left.clamp(0, sw);
        let r = crop.right.clamp(0, sw);
        if l == r { (0, sw) } else { (l, r) }
    };

    let (src_y0, src_y1) = if crop.top == 0 && crop.bottom == 0 {
        (0, sh)
    } else {
        let t = crop.top.clamp(0, sh);
        let b = crop.bottom.clamp(0, sh);
        if t == b { (0, sh) } else { (t, b) }
    };

    let dw_f = dw as f32;
    let dh_f = dh as f32;
    let aspect_valid = crop.aspect_ratio_x > 0.0 && crop.aspect_ratio_y > 0.0;
    let ratio_x = if crop.is_stretched || !aspect_valid {
        1.0
    } else {
        (dh_f * crop.aspect_ratio_x / (dw_f * crop.aspect_ratio_y)).min(1.0)
    };
    let ratio_y = if crop.is_stretched || !aspect_valid {
        1.0
    } else {
        (dw_f * crop.aspect_ratio_y / (dh_f * crop.aspect_ratio_x)).min(1.0)
    };

    let out_w = ((dw_f * ratio_x) as i32).clamp(1, dw);
    let out_h = ((dh_f * ratio_y) as i32).clamp(1, dh);
    let pad_x = (dw - out_w) / 2;
    let pad_y = (dh - out_h) / 2;

    let (dst_x0, dst_x1) = if crop.flip_x {
        (dw - pad_x, pad_x)
    } else {
        (pad_x, dw - pad_x)
    };

    let (dst_y0, dst_y1) = if crop.flip_y {
        (dh - pad_y, pad_y)
    } else {
        (pad_y, dh - pad_y)
    };

    PresentRegions {
        src_x0,
        src_y0,
        src_x1,
        src_y1,
        dst_x0,
        dst_y0,
        dst_x1,
        dst_y1,
        needs_clear: pad_x > 0 || pad_y > 0,
    }
}

/// A swapchain bound to either a headless surface or a native window surface,
/// with full crop/flip/aspect-ratio blit presentation.
pub struct VulkanSwapchain {
    device: Arc<VulkanDevice>,
    surface_fn: ash::khr::surface::Instance,
    swapchain_fn: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
    supports_storage: bool,
}

impl VulkanSwapchain {
    /// Create a swapchain of (at least) `width`x`height` on a fresh headless
    /// surface (`VK_EXT_headless_surface`).
    ///
    /// # Errors
    ///
    /// [`VulkanError::SwapchainUnsupported`] if the device lacks swapchain or
    /// headless-surface support; otherwise [`VulkanError::Vk`] on a failed
    /// Vulkan call.
    pub fn new(device: Arc<VulkanDevice>, width: u32, height: u32) -> Result<Self, VulkanError> {
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            return Err(VulkanError::SwapchainUnsupported(
                "VK_KHR_swapchain / VK_EXT_headless_surface not enabled".to_owned(),
            ));
        }
        let headless_fn =
            ash::ext::headless_surface::Instance::new(device.entry(), device.instance());
        // SAFETY: valid (empty) create info; ownership transfers into `from_owned_surface`.
        let surface = unsafe {
            headless_fn.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
        }?;

        Self::from_owned_surface(device, surface, width, height, VSyncMode::Switch, false)
    }

    /// Create a swapchain on an already-created `VkSurfaceKHR`, taking ownership
    /// of `surface` (which will be destroyed on drop or creation failure).
    ///
    /// # Errors
    ///
    /// [`VulkanError::SwapchainUnsupported`] if the device lacks swapchain
    /// support or the surface exposes no usable format; otherwise
    /// [`VulkanError::Vk`] on a failed Vulkan call.
    pub fn from_owned_surface(
        device: Arc<VulkanDevice>,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<Self, VulkanError> {
        let entry = device.entry();
        let instance = device.instance();
        let surface_fn = ash::khr::surface::Instance::new(entry, instance);
        let swapchain_fn = ash::khr::swapchain::Device::new(instance, device.device());

        if !device.swapchain_supported() {
            // SAFETY: caller transferred ownership of `surface`.
            unsafe { surface_fn.destroy_surface(surface, None) };
            return Err(VulkanError::SwapchainUnsupported(
                "VK_KHR_swapchain / VK_KHR_surface not enabled".to_owned(),
            ));
        }

        match Self::build(
            &device,
            &surface_fn,
            &swapchain_fn,
            surface,
            vk::SwapchainKHR::null(),
            width.max(1),
            height.max(1),
            vsync_mode,
            color_space_passthrough,
        ) {
            Ok(built) => Ok(Self {
                device,
                surface_fn,
                swapchain_fn,
                surface,
                swapchain: built.swapchain,
                images: built.images,
                format: built.format,
                extent: built.extent,
                vsync_mode,
                color_space_passthrough,
                supports_storage: built.supports_storage,
            }),
            Err(e) => {
                // SAFETY: `surface` is owned here and no swapchain references it.
                unsafe { surface_fn.destroy_surface(surface, None) };
                Err(e)
            }
        }
    }

    /// Recreate the swapchain on the existing surface with updated dimensions,
    /// `VSync` mode, or color-space passthrough setting.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain recreation fails.
    pub fn recreate(
        &mut self,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<(), VulkanError> {
        let device = self.device.device();
        // SAFETY: wait for any in-flight present before retiring the old swapchain.
        unsafe { device.device_wait_idle() }?;

        let old = self.swapchain;
        let built = Self::build(
            &self.device,
            &self.surface_fn,
            &self.swapchain_fn,
            self.surface,
            old,
            width.max(1),
            height.max(1),
            vsync_mode,
            color_space_passthrough,
        )?;
        // SAFETY: `old` has been retired by `create_swapchain` with `old_swapchain(old)`
        // and the device was waited idle.
        unsafe { self.swapchain_fn.destroy_swapchain(old, None) };

        self.swapchain = built.swapchain;
        self.images = built.images;
        self.format = built.format;
        self.extent = built.extent;
        self.vsync_mode = vsync_mode;
        self.color_space_passthrough = color_space_passthrough;
        self.supports_storage = built.supports_storage;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        device: &VulkanDevice,
        surface_fn: &ash::khr::surface::Instance,
        swapchain_fn: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        old_swapchain: vk::SwapchainKHR,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<BuiltSwapchain, VulkanError> {
        let physical_device = device.physical_device();
        let qfi = device.queue_family_index();
        // SAFETY: `physical_device`/`surface` belong to this instance.
        let supported = unsafe {
            surface_fn.get_physical_device_surface_support(physical_device, qfi, surface)
        }?;
        if !supported {
            return Err(VulkanError::SwapchainUnsupported(
                "graphics queue family cannot present to the surface".to_owned(),
            ));
        }
        // SAFETY: as above.
        let caps = unsafe {
            surface_fn.get_physical_device_surface_capabilities(physical_device, surface)
        }?;
        // SAFETY: as above.
        let formats =
            unsafe { surface_fn.get_physical_device_surface_formats(physical_device, surface) }?;
        // SAFETY: as above.
        let present_modes = unsafe {
            surface_fn.get_physical_device_surface_present_modes(physical_device, surface)
        }?;

        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
        {
            return Err(VulkanError::SwapchainUnsupported(
                "surface does not support TRANSFER_DST on swapchain images".to_owned(),
            ));
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let supports_storage = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::STORAGE);
        if supports_storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }

        let surface_format = choose_format(&formats, color_space_passthrough)?;
        let present_mode = choose_present_mode(&present_modes, vsync_mode);
        let extent = choose_extent(&caps, width, height);
        let image_count = if caps.max_image_count == 0 {
            caps.min_image_count.max(2)
        } else {
            caps.min_image_count.max(2).min(caps.max_image_count)
        };
        let composite_alpha = choose_composite_alpha(caps.supported_composite_alpha);

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        // SAFETY: valid create info; the swapchain is owned and destroyed on drop/recreate.
        let swapchain = unsafe { swapchain_fn.create_swapchain(&create_info, None) }?;
        // SAFETY: `swapchain` was just created on this device.
        let images = unsafe { swapchain_fn.get_swapchain_images(swapchain) }?;
        Ok(BuiltSwapchain {
            swapchain,
            images,
            format: surface_format.format,
            extent,
            supports_storage,
        })
    }

    /// The swapchain image format.
    #[must_use]
    pub const fn format(&self) -> vk::Format {
        self.format
    }

    /// The swapchain image extent.
    pub const fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Current `VSync` mode configured on this swapchain.
    #[must_use]
    pub const fn vsync_mode(&self) -> VSyncMode {
        self.vsync_mode
    }

    /// Whether color-space passthrough is enabled on this swapchain.
    #[must_use]
    pub const fn color_space_passthrough(&self) -> bool {
        self.color_space_passthrough
    }

    /// Number of swapchain images.
    #[must_use]
    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Whether swapchain images support `VK_IMAGE_USAGE_STORAGE_BIT`.
    #[must_use]
    pub const fn supports_storage(&self) -> bool {
        self.supports_storage
    }

    /// Present `source` verbatim (a `TRANSFER_SRC`-capable color image currently
    /// in `source_layout`, sized to [`extent`](Self::extent)): acquire a
    /// swapchain image, copy the frame in, transition to `PRESENT_SRC`, and
    /// present. Returns the presented image index.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, submission, or present fails.
    pub fn present(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
    ) -> Result<u32, VulkanError> {
        self.present_inner(source, source_layout, TransferMode::VerbatimCopy, None)
    }

    /// Present `source` verbatim and additionally read the presented swapchain
    /// image's pixels back to host memory (for verification).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    pub fn present_and_read_back(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        self.present_with_readback(source, source_layout, TransferMode::VerbatimCopy)
    }

    /// Present `source` (of size `src_extent`) into the swapchain with full
    /// `ImageCrop` (crop, flip X/Y, aspect-ratio letterboxing, black border
    /// clear, and linear/nearest hardware `vkCmdBlitImage` with RGBA/BGRA
    /// conversion).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, submission, or present fails.
    pub fn present_cropped(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<u32, VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let filter = if linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        self.present_inner(
            source,
            source_layout,
            TransferMode::Blit { regions, filter },
            None,
        )
    }

    /// Present `source` with full `ImageCrop` blit and read back the presented
    /// swapchain image's pixels to host memory (used for screenshots and
    /// integration verification).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    pub fn present_cropped_and_read_back(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let filter = if linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        self.present_with_readback(
            source,
            source_layout,
            TransferMode::Blit { regions, filter },
        )
    }

    fn present_with_readback(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        mode: TransferMode,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let byte_len = self.extent.width as usize * self.extent.height as usize * 4;
        let (readback, readback_alloc) = self.device.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;

        let result = self.present_inner(source, source_layout, mode, Some(readback));
        let out = result.map(|index| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: the submit fence was waited on, so the copy completed; the
            // mapped region covers `byte_len` bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() };
            (index, bytes)
        });

        self.device.destroy_buffer_alloc(readback, readback_alloc);
        out
    }

    fn present_inner(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        mode: TransferMode,
        readback: Option<vk::Buffer>,
    ) -> Result<u32, VulkanError> {
        let device = self.device.device();

        // Flush any batched GPU work on `source` before reading it for present.
        let _ = self.device.flush();

        // Acquire the next swapchain image (signalling a fence we wait on, so the
        // image is free before we write it).
        // SAFETY: valid create info; destroyed below.
        let acquire_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        // SAFETY: the swapchain/fence belong to this device.
        let acquire = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                u64::MAX,
                vk::Semaphore::null(),
                acquire_fence,
            )
        };
        let index = match acquire {
            Ok((index, _suboptimal)) => index,
            Err(e) => {
                // SAFETY: fence created above, not in use, destroyed once.
                unsafe { device.destroy_fence(acquire_fence, None) };
                return Err(e.into());
            }
        };
        // SAFETY: the acquire signals this fence; wait then destroy it.
        let waited = unsafe { device.wait_for_fences(&[acquire_fence], true, u64::MAX) };
        // SAFETY: fence no longer in use.
        unsafe { device.destroy_fence(acquire_fence, None) };
        waited?;

        let target = self.images[index as usize];
        let extent = self.extent;
        let submit = self.device.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording on a valid command buffer.
            unsafe {
                record_present_transfer(
                    device,
                    cmd,
                    source,
                    source_layout,
                    target,
                    extent,
                    mode,
                    readback,
                );
            }
        });
        submit?;

        // Present the now-`PRESENT_SRC` image. Work already completed (we waited
        // on the submit fence), so no wait semaphore is needed.
        let swapchains = [self.swapchain];
        let indices = [index];
        let present_info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices);
        // SAFETY: the swapchain image is in PRESENT_SRC and the queue is idle.
        unsafe {
            self.swapchain_fn
                .queue_present(self.device.queue(), &present_info)
        }?;
        Ok(index)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_present_transfer(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    target: vk::Image,
    extent: vk::Extent2D,
    mode: TransferMode,
    readback: Option<vk::Buffer>,
) {
    // SAFETY: per caller contract, `cmd` is recording on `device` and images are valid.
    unsafe {
        barrier(
            device,
            cmd,
            source,
            source_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            device,
            cmd,
            target,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        match mode {
            TransferMode::VerbatimCopy => {
                device.cmd_copy_image(
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[full_image_copy(extent)],
                );
            }
            TransferMode::Blit { regions, filter } => {
                if regions.needs_clear {
                    let clear = vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    };
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1);
                    device.cmd_clear_color_image(
                        cmd,
                        target,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear,
                        &[range],
                    );
                    barrier(
                        device,
                        cmd,
                        target,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                }
                let layers = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);
                let blit = vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets([
                        vk::Offset3D {
                            x: regions.src_x0,
                            y: regions.src_y0,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: regions.src_x1,
                            y: regions.src_y1,
                            z: 1,
                        },
                    ])
                    .dst_subresource(layers)
                    .dst_offsets([
                        vk::Offset3D {
                            x: regions.dst_x0,
                            y: regions.dst_y0,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: regions.dst_x1,
                            y: regions.dst_y1,
                            z: 1,
                        },
                    ]);
                device.cmd_blit_image(
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    filter,
                );
            }
        }
        // Restore `source` back to GENERAL so subsequent render passes and
        // sampled descriptors find it in the expected layout.
        barrier(
            device,
            cmd,
            source,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
        if let Some(readback) = readback {
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                &[buffer_copy(extent)],
            );
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
        } else {
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
        }
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        let device = self.device.device();
        // SAFETY: ensure no present/submit is in flight before teardown.
        unsafe {
            let _ = device.device_wait_idle();
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}

struct BuiltSwapchain {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    supports_storage: bool,
}

#[derive(Clone, Copy)]
enum TransferMode {
    VerbatimCopy,
    Blit {
        regions: PresentRegions,
        filter: vk::Filter,
    },
}

/// Pick a usable surface format, mirroring C# `ChooseSwapSurfaceFormat`.
fn choose_format(
    formats: &[vk::SurfaceFormatKHR],
    color_space_passthrough: bool,
) -> Result<vk::SurfaceFormatKHR, VulkanError> {
    if let [single] = formats {
        if single.format == vk::Format::UNDEFINED {
            return Ok(vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            });
        }
    }
    if color_space_passthrough {
        if let Some(f) = formats.iter().copied().find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            ) && f.color_space == vk::ColorSpaceKHR::PASS_THROUGH_EXT
        }) {
            return Ok(f);
        }
    }
    formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats.iter().copied().find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                )
            })
        })
        .or_else(|| formats.first().copied())
        .ok_or_else(|| VulkanError::SwapchainUnsupported("surface exposes no formats".to_owned()))
}

/// Pick a composite alpha flag supported by the surface.
const fn choose_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> vk::CompositeAlphaFlagsKHR {
    if supported.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    } else if supported.contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED) {
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
    } else {
        vk::CompositeAlphaFlagsKHR::INHERIT
    }
}

/// Pick a present mode matching C# `ChooseSwapPresentMode`.
fn choose_present_mode(
    available: &[vk::PresentModeKHR],
    vsync_mode: VSyncMode,
) -> vk::PresentModeKHR {
    if vsync_mode == VSyncMode::Unbounded && available.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else if available.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    }
}

/// Resolve the swapchain extent, honouring a fixed surface extent when set.
fn choose_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
}

/// A full-extent image<->image copy region.
fn full_image_copy(extent: vk::Extent2D) -> vk::ImageCopy {
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    vk::ImageCopy::default()
        .src_subresource(layers)
        .dst_subresource(layers)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

/// A full-extent image->buffer copy region.
fn buffer_copy(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

/// Record a conservative color-image layout transition (`ALL_COMMANDS` stages).
///
/// # Safety
///
/// `cmd` must be a recording command buffer on `device`, and `image` valid.
unsafe fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: per the contract, `cmd` is recording on `device`.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{VulkanSwapchain, compute_present_regions};
    use crate::device::VulkanDevice;
    use ash::vk;
    use ryujinx_graphics_gal::ImageCrop;
    use std::sync::Arc;

    #[test]
    fn compute_present_regions_letterboxes_and_flips() {
        // 16:9 source presented into a square 100x100 window -> vertical letterbox.
        let r = compute_present_regions(
            vk::Extent2D {
                width: 1280,
                height: 720,
            },
            vk::Extent2D {
                width: 100,
                height: 100,
            },
            ImageCrop {
                left: 0,
                right: 0,
                top: 0,
                bottom: 0,
                flip_x: false,
                flip_y: true,
                is_stretched: false,
                aspect_ratio_x: 16.0,
                aspect_ratio_y: 9.0,
            },
        );
        assert_eq!((r.src_x0, r.src_y0, r.src_x1, r.src_y1), (0, 0, 1280, 720));
        assert_eq!((r.dst_x0, r.dst_x1), (0, 100));
        assert!(r.needs_clear, "square window must letterbox 16:9 source");
        assert!(
            r.dst_y0 > r.dst_y1,
            "flip_y inverts vertical blit coordinates"
        );
    }

    #[test]
    fn presents_a_frame_through_a_headless_swapchain() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: swapchain/headless surface unsupported");
            return;
        }
        let device = Arc::new(device);

        let swapchain = match VulkanSwapchain::new(Arc::clone(&device), 64, 64) {
            Ok(sc) => sc,
            Err(e) => {
                eprintln!("skipping: swapchain creation failed: {e}");
                return;
            }
        };
        assert!(swapchain.image_count() >= 1);
        let extent = swapchain.extent();

        // A solid-magenta source frame the size of the swapchain image.
        let color = [255u8, 0, 255, 255];
        let pixels: Vec<u8> = color
            .iter()
            .copied()
            .cycle()
            .take(extent.width as usize * extent.height as usize * 4)
            .collect();
        let (source, source_alloc) = device
            .create_color_image(
                extent.width,
                extent.height,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source image");
        let layout = device
            .upload_pixels(
                source,
                vk::ImageLayout::UNDEFINED,
                extent.width,
                extent.height,
                &pixels,
            )
            .expect("upload");

        // Present it and read the presented swapchain image back.
        let (index, presented) = swapchain
            .present_and_read_back(source, layout)
            .expect("present");
        assert!((index as usize) < swapchain.image_count());
        assert_eq!(presented.len(), pixels.len());
        // The copy is verbatim, so the presented bytes equal the source bytes.
        assert_eq!(
            &presented[0..4],
            &color,
            "first presented texel matches source"
        );
        assert_eq!(presented, pixels, "entire presented frame matches source");

        device.destroy_image_alloc(source, source_alloc);

        // A second present reuses the swapchain (round-robins images).
        let (source2, alloc2) = device
            .create_color_image(
                extent.width,
                extent.height,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source2");
        let layout2 = device
            .upload_pixels(
                source2,
                vk::ImageLayout::UNDEFINED,
                extent.width,
                extent.height,
                &pixels,
            )
            .expect("upload2");
        swapchain.present(source2, layout2).expect("second present");
        device.destroy_image_alloc(source2, alloc2);
    }

    #[test]
    fn cropped_blit_flips_and_letterboxes_on_real_swapchain() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: swapchain/headless surface unsupported");
            return;
        }
        let device = Arc::new(device);
        let Ok(swapchain) = VulkanSwapchain::new(Arc::clone(&device), 64, 64) else {
            eprintln!("skipping: swapchain creation failed");
            return;
        };

        // 32x16 source (2:1 aspect): top half green, bottom half white.
        let (src_w, src_h) = (32u32, 16u32);
        let mut pixels = vec![0u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            let rgba = if y < src_h / 2 {
                [0u8, 255, 0, 255]
            } else {
                [255u8, 255, 255, 255]
            };
            for x in 0..src_w {
                let off = ((y * src_w + x) * 4) as usize;
                pixels[off..off + 4].copy_from_slice(&rgba);
            }
        }
        let (source, alloc) = device
            .create_color_image(
                src_w,
                src_h,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source");
        let layout = device
            .upload_pixels(source, vk::ImageLayout::UNDEFINED, src_w, src_h, &pixels)
            .expect("upload");

        // Blit 2:1 source into 64x64 swapchain with flip_y = true -> top/bottom
        // 16-pixel bars are black, upper content band is white (was bottom),
        // lower content band is green (was top).
        let crop = ImageCrop {
            left: 0,
            right: 32,
            top: 0,
            bottom: 16,
            flip_x: false,
            flip_y: true,
            is_stretched: false,
            aspect_ratio_x: 2.0,
            aspect_ratio_y: 1.0,
        };
        let (_, presented) = swapchain
            .present_cropped_and_read_back(
                source,
                layout,
                vk::Extent2D {
                    width: src_w,
                    height: src_h,
                },
                crop,
                false,
            )
            .expect("present_cropped");

        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 64 + x) * 4;
            [
                presented[off],
                presented[off + 1],
                presented[off + 2],
                presented[off + 3],
            ]
        };
        // Row 4 is in the top letterbox bar -> black [0, 0, 0, 255].
        assert_eq!(px(32, 4), [0, 0, 0, 255], "top letterbox bar must be black");
        // Row 20 is in the upper content half -> white (flipped from bottom).
        assert_eq!(
            px(32, 20),
            [255, 255, 255, 255],
            "upper band must be flipped bottom (white)"
        );
        // Row 44 is in the lower content half -> green (flipped from top; G channel is index 1 in both RGBA & BGRA).
        assert_eq!(
            px(32, 44),
            [0, 255, 0, 255],
            "lower band must be flipped top (green)"
        );
        // Row 60 is in the bottom letterbox bar -> black.
        assert_eq!(
            px(32, 60),
            [0, 0, 0, 255],
            "bottom letterbox bar must be black"
        );

        device.destroy_image_alloc(source, alloc);
    }
}
