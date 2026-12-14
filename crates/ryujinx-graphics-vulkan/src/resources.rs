//! GAL resource types needed to satisfy the `Renderer` associated types beyond
//! `Texture`/`Sampler`.
//!
//! - [`VulkanCounterEvent`]: carries resolved GPU query results and invalid state.
//! - [`VulkanImageArray`] / [`VulkanTextureArray`]: bindable image and
//!   texture+sampler arrays backed by live Vulkan handles.
//! - [`VulkanWindow`]: full swapchain presentation surface supporting native
//!   window surfaces (`raw-window-handle`) and headless fallback, dynamic resize,
//!   `VSync`, color-space passthrough, post-processing AA (FXAA, SMAA), scaling
//!   filters (Bilinear, Nearest, Area, FSR 1.0), crop/flip/letterbox blit, and
//!   screenshot capture.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use ryujinx_graphics_gal::{
    AntiAliasing, CounterEvent, ImageArray, ImageCrop, ScalingFilter, ScreenCaptureImageInfo,
    TextureArray, VSyncMode, Window,
};

use crate::device::{VulkanDevice, VulkanError};
use crate::effects::{AreaScalingEffect, FsrScalingEffect, FxaaEffect, SmaaEffect, SmaaQuality};
use crate::swapchain::{VulkanSwapchain, compute_present_regions};
use crate::{VulkanSampler, VulkanTexture};

/// A performance-counter event carrying the value its `report_counter` produced.
///
/// The Vulkan counter pools resolve synchronously (each draw's query is read back
/// the moment its submission completes), so the value is already final when the
/// event is created -- [`flush`](CounterEvent::flush) has nothing to wait for and
/// [`poll_result`](CounterEvent::poll_result) returns it immediately.
#[derive(Default)]
pub struct VulkanCounterEvent {
    invalid: AtomicBool,
    /// The counter value captured at report time (e.g. the occlusion sample
    /// count for `SamplesPassed`), or `None` for a default-constructed event with
    /// no associated report.
    result: Option<u64>,
}

impl VulkanCounterEvent {
    /// Creates an event carrying `result` (the value `report_counter` produced,
    /// or `None` for an event with no associated report).
    #[must_use]
    pub(crate) const fn with_result(result: Option<u64>) -> Self {
        Self {
            invalid: AtomicBool::new(false),
            result,
        }
    }
}

impl CounterEvent for VulkanCounterEvent {
    fn invalid(&self) -> bool {
        self.invalid.load(Ordering::Acquire)
    }

    fn set_invalid(&self, value: bool) {
        self.invalid.store(value, Ordering::Release);
    }

    fn reserve_for_host_access(&self) -> bool {
        false
    }

    fn flush(&self) {}

    fn poll_result(&self) -> Option<u64> {
        self.result
    }
}

// ---------------------------------------------------------------------------
// Image & Texture Arrays
// ---------------------------------------------------------------------------

/// Monotonic id generator for [`VulkanTextureArray`] and [`VulkanImageArray`]
/// (used to key per-command-buffer Set 4+ descriptor-set caches).
static NEXT_ARRAY_ID: AtomicU64 = AtomicU64::new(1);

/// One bound entry in a [`VulkanImageArray`].
#[derive(Clone, Copy, Default)]
pub(crate) struct ImageArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) is_buffer: bool,
}

/// Bindable array of storage images or storage texel buffers (`IImageArray`).
pub struct VulkanImageArray {
    id: u64,
    is_buffer: bool,
    slots: Mutex<(u64, Arc<Vec<ImageArraySlot>>)>,
}

impl Default for VulkanImageArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanImageArray {
    /// Create a new image array of `size` slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            id: NEXT_ARRAY_ID.fetch_add(1, Ordering::Relaxed),
            is_buffer,
            slots: Mutex::new((1, Arc::new(vec![ImageArraySlot::default(); len]))),
        }
    }

    /// Whether this array stores texel buffer views rather than 2D/3D image views.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("image array lock").1.len()
    }

    /// Whether the array has zero slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// O(1) shared snapshot `(id, version, slots)` for descriptor updates and caching.
    pub(crate) fn snapshot_arc(&self) -> (u64, u64, Arc<Vec<ImageArraySlot>>) {
        let guard = self.slots.lock().expect("image array lock");
        (self.id, guard.0, Arc::clone(&guard.1))
    }

    /// Snapshot the current array slots for descriptor updates.
    pub(crate) fn snapshot(&self) -> Vec<ImageArraySlot> {
        self.slots
            .lock()
            .expect("image array lock")
            .1
            .as_ref()
            .clone()
    }
}

impl ImageArray for VulkanImageArray {
    type Texture = VulkanTexture;

    fn set_images(&self, index: i32, images: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let mut guard = self.slots.lock().expect("image array lock");
        let slots = Arc::make_mut(&mut guard.1);
        if start + images.len() > slots.len() {
            slots.resize(start + images.len(), ImageArraySlot::default());
        }
        for (offset, tex) in images.iter().enumerate() {
            let bv = tex.buffer_view();
            slots[start + offset] = if bv != vk::BufferView::null() || self.is_buffer {
                ImageArraySlot {
                    image_view: vk::ImageView::null(),
                    buffer_view: bv,
                    is_buffer: true,
                }
            } else {
                ImageArraySlot {
                    image_view: tex.sampled_view(),
                    buffer_view: vk::BufferView::null(),
                    is_buffer: false,
                }
            };
        }
        guard.0 = guard.0.wrapping_add(1);
    }
}

/// One bound entry in a [`VulkanTextureArray`].
#[derive(Clone, Copy, Default)]
pub(crate) struct TextureArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) sampler: vk::Sampler,
    pub(crate) is_buffer: bool,
}

/// Bindable array of sampled textures + samplers (`ITextureArray`).
pub struct VulkanTextureArray {
    id: u64,
    is_buffer: bool,
    slots: Mutex<(u64, Arc<Vec<TextureArraySlot>>)>,
}

impl Default for VulkanTextureArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanTextureArray {
    /// Create a new texture+sampler array of `size` slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            id: NEXT_ARRAY_ID.fetch_add(1, Ordering::Relaxed),
            is_buffer,
            slots: Mutex::new((1, Arc::new(vec![TextureArraySlot::default(); len]))),
        }
    }

    /// Whether this array stores uniform texel buffers rather than sampled images.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("texture array lock").1.len()
    }

    /// Whether the array has zero slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// O(1) shared snapshot `(id, version, slots)` for descriptor updates and caching.
    pub(crate) fn snapshot_arc(&self) -> (u64, u64, Arc<Vec<TextureArraySlot>>) {
        let guard = self.slots.lock().expect("texture array lock");
        (self.id, guard.0, Arc::clone(&guard.1))
    }

    /// Snapshot the current array slots for descriptor updates.
    pub(crate) fn snapshot(&self) -> Vec<TextureArraySlot> {
        self.slots
            .lock()
            .expect("texture array lock")
            .1
            .as_ref()
            .clone()
    }
}

impl TextureArray for VulkanTextureArray {
    type Texture = VulkanTexture;
    type Sampler = VulkanSampler;

    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]) {
        // Buffer textures use VkBufferView descriptors and do not have
        // samplers (mirrors Ryubing 1.4.8 `TextureArray.cs:57`).
        if self.is_buffer {
            return;
        }
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let mut guard = self.slots.lock().expect("texture array lock");
        let slots = Arc::make_mut(&mut guard.1);
        if start + samplers.len() > slots.len() {
            slots.resize(start + samplers.len(), TextureArraySlot::default());
        }
        for (offset, sampler) in samplers.iter().enumerate() {
            slots[start + offset].sampler = sampler.handle();
        }
        guard.0 = guard.0.wrapping_add(1);
    }

    fn set_textures(&self, index: i32, textures: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let updates: Vec<(vk::ImageView, vk::BufferView, bool)> = textures
            .iter()
            .map(|tex| {
                let bv = tex.buffer_view();
                if bv != vk::BufferView::null() || self.is_buffer {
                    (vk::ImageView::null(), bv, true)
                } else {
                    (tex.sampled_view(), vk::BufferView::null(), false)
                }
            })
            .collect();
        let mut guard = self.slots.lock().expect("texture array lock");
        let slots = Arc::make_mut(&mut guard.1);
        if start + updates.len() > slots.len() {
            slots.resize(start + updates.len(), TextureArraySlot::default());
        }
        for (offset, (iv, bv, is_buf)) in updates.into_iter().enumerate() {
            let sampler = slots[start + offset].sampler;
            slots[start + offset] = TextureArraySlot {
                image_view: iv,
                buffer_view: bv,
                sampler,
                is_buffer: is_buf,
            };
        }
        guard.0 = guard.0.wrapping_add(1);
        drop(guard);
    }
}

// ---------------------------------------------------------------------------
// Presentation Window
// ---------------------------------------------------------------------------

enum ActiveAaEffect {
    Fxaa(Box<FxaaEffect>),
    Smaa(Box<SmaaEffect>),
}

enum ActiveScalingEffect {
    Area(Box<AreaScalingEffect>),
    Fsr(Box<FsrScalingEffect>),
}

struct WindowState {
    swapchain: Option<VulkanSwapchain>,
    requested_size: Option<(u32, u32)>,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
    swapchain_dirty: bool,
    anti_aliasing: AntiAliasing,
    scaling_filter: ScalingFilter,
    scaling_filter_level: f32,
    aa_effect: Option<ActiveAaEffect>,
    scaling_effect: Option<ActiveScalingEffect>,
    screenshot_requested: bool,
    last_screenshot: Option<ScreenCaptureImageInfo>,
}

impl WindowState {
    const fn new() -> Self {
        Self {
            swapchain: None,
            requested_size: None,
            vsync_mode: VSyncMode::Switch,
            color_space_passthrough: false,
            swapchain_dirty: false,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_filter_level: 80.0,
            aa_effect: None,
            scaling_effect: None,
            screenshot_requested: false,
            last_screenshot: None,
        }
    }

    fn ensure_swapchain(
        &mut self,
        device: &Arc<VulkanDevice>,
        target_w: u32,
        target_h: u32,
    ) -> Result<(), VulkanError> {
        if self.swapchain.is_none() {
            let mut sc = VulkanSwapchain::new(Arc::clone(device), target_w, target_h)?;
            if self.vsync_mode != sc.vsync_mode()
                || self.color_space_passthrough != sc.color_space_passthrough()
            {
                sc.recreate(
                    target_w,
                    target_h,
                    self.vsync_mode,
                    self.color_space_passthrough,
                )?;
            }
            self.swapchain = Some(sc);
            self.swapchain_dirty = false;
        } else if self.swapchain_dirty
            || self.swapchain.as_ref().is_some_and(|sc| {
                sc.extent().width != target_w
                    || sc.extent().height != target_h
                    || sc.vsync_mode() != self.vsync_mode
                    || sc.color_space_passthrough() != self.color_space_passthrough
            })
        {
            let vsync = self.vsync_mode;
            let passthrough = self.color_space_passthrough;
            if let Some(ref mut sc) = self.swapchain {
                sc.recreate(target_w, target_h, vsync, passthrough)?;
            }
            self.swapchain_dirty = false;
        }
        Ok(())
    }

    fn ensure_aa_effect(&mut self, device: &Arc<VulkanDevice>) {
        match self.anti_aliasing {
            AntiAliasing::None => {
                self.aa_effect = None;
            }
            AntiAliasing::Fxaa => {
                if !matches!(self.aa_effect, Some(ActiveAaEffect::Fxaa(_))) {
                    self.aa_effect = FxaaEffect::new(Arc::clone(device))
                        .ok()
                        .map(|f| ActiveAaEffect::Fxaa(Box::new(f)));
                }
            }
            AntiAliasing::SmaaLow
            | AntiAliasing::SmaaMedium
            | AntiAliasing::SmaaHigh
            | AntiAliasing::SmaaUltra => {
                let quality = match self.anti_aliasing {
                    AntiAliasing::SmaaLow => SmaaQuality::Low,
                    AntiAliasing::SmaaMedium => SmaaQuality::Medium,
                    AntiAliasing::SmaaHigh => SmaaQuality::High,
                    _ => SmaaQuality::Ultra,
                };
                if let Some(ActiveAaEffect::Smaa(ref mut smaa)) = self.aa_effect {
                    smaa.set_quality(quality);
                } else {
                    self.aa_effect = SmaaEffect::new(Arc::clone(device), quality)
                        .ok()
                        .map(|s| ActiveAaEffect::Smaa(Box::new(s)));
                }
            }
        }
    }

    fn ensure_scaling_effect(&mut self, device: &Arc<VulkanDevice>) {
        match self.scaling_filter {
            ScalingFilter::Bilinear | ScalingFilter::Nearest => {
                self.scaling_effect = None;
            }
            ScalingFilter::Area => {
                if !matches!(self.scaling_effect, Some(ActiveScalingEffect::Area(_))) {
                    self.scaling_effect = AreaScalingEffect::new(Arc::clone(device))
                        .ok()
                        .map(|a| ActiveScalingEffect::Area(Box::new(a)));
                }
            }
            ScalingFilter::Fsr => {
                if let Some(ActiveScalingEffect::Fsr(ref mut fsr)) = self.scaling_effect {
                    fsr.set_level(self.scaling_filter_level);
                } else {
                    self.scaling_effect =
                        FsrScalingEffect::new(Arc::clone(device), self.scaling_filter_level)
                            .ok()
                            .map(|f| ActiveScalingEffect::Fsr(Box::new(f)));
                }
            }
        }
    }
}

/// The presentation surface driving a live Vulkan swapchain.
///
/// Supports attached native window surfaces or a headless fallback, with
/// post-processing AA (FXAA/SMAA), compute/hardware scaling (Area/FSR/Bilinear/
/// Nearest), crop/flip/letterboxing, and screenshot capture.
pub struct VulkanWindow {
    device: Arc<VulkanDevice>,
    state: Mutex<WindowState>,
    /// Count of frames actually presented through the swapchain (diagnostics +
    /// test observability).
    presented_frames: AtomicU64,
}

impl VulkanWindow {
    /// Create a window bound to `device`.
    #[must_use]
    pub const fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            device,
            state: Mutex::new(WindowState::new()),
            presented_frames: AtomicU64::new(0),
        }
    }

    /// Attach a native OS window surface (from `winit` / `raw-window-handle`)
    /// so subsequent [`present`](Window::present) calls render directly onto
    /// the host window.
    ///
    /// # Safety
    ///
    /// `display_handle` and `window_handle` must refer to a valid native window
    /// that outlives this [`VulkanWindow`] (or until [`detach_surface`](Self::detach_surface)).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if surface or swapchain creation fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub unsafe fn attach_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<(), VulkanError> {
        // SAFETY: caller guarantees handles remain valid for surface lifetime.
        let surface = unsafe {
            self.device
                .create_surface_from_raw_handles(display_handle, window_handle)
        }?;
        let mut st = self.state.lock().expect("window state lock");
        st.swapchain = None;
        let sc = VulkanSwapchain::from_owned_surface(
            Arc::clone(&self.device),
            surface,
            width.max(1),
            height.max(1),
            st.vsync_mode,
            st.color_space_passthrough,
        )?;
        st.requested_size = Some((width.max(1), height.max(1)));
        st.swapchain = Some(sc);
        st.swapchain_dirty = false;
        drop(st);
        Ok(())
    }

    /// Detach any attached native window surface and destroy its swapchain
    /// (must be called before destroying the underlying OS window).
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub fn detach_surface(&self) {
        let mut st = self.state.lock().expect("window state lock");
        st.swapchain = None;
        drop(st);
    }

    /// Number of frames presented through the swapchain so far.
    #[must_use]
    pub fn presented_frames(&self) -> u64 {
        self.presented_frames.load(Ordering::Acquire)
    }

    /// Request that the next presented frame be captured to host memory.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub fn request_screenshot(&self) {
        self.state
            .lock()
            .expect("window state lock")
            .screenshot_requested = true;
    }

    /// Take the most recently captured screenshot, if any.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    #[must_use]
    pub fn take_screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.state
            .lock()
            .expect("window state lock")
            .last_screenshot
            .take()
    }

    /// Present `texture` through the swapchain with default full-frame crop,
    /// creating/resizing a headless swapchain as needed. Returns `Ok(true)` if
    /// the frame was presented, `Ok(false)` if the device cannot present.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain creation or present fails.
    pub fn present_texture(&self, texture: &VulkanTexture) -> Result<bool, VulkanError> {
        let crop = ImageCrop {
            left: 0,
            right: texture.width().try_into().unwrap_or(i32::MAX),
            top: 0,
            bottom: texture.height().try_into().unwrap_or(i32::MAX),
            flip_x: false,
            flip_y: false,
            is_stretched: true,
            aspect_ratio_x: 0.0,
            aspect_ratio_y: 0.0,
        };
        self.present_texture_cropped(texture, crop)
    }

    /// Present `texture` through the swapchain applying configured AA, scaling
    /// filter, crop, flip, aspect-ratio letterboxing, and optional screenshot
    /// readback.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain creation or present fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub fn present_texture_cropped(
        &self,
        texture: &VulkanTexture,
        crop: ImageCrop,
    ) -> Result<bool, VulkanError> {
        if !self.device.swapchain_supported() {
            return Ok(false);
        }

        let mut st = self.state.lock().expect("window state lock");
        if st.swapchain.is_none() && !self.device.headless_surface_supported() {
            // Even when the host Vulkan driver does not expose
            // `VK_EXT_headless_surface`, still satisfy headless screenshot
            // requests by reading back the presented texture directly.
            if st.screenshot_requested {
                if let Ok(pixels) = texture.download() {
                    let is_bgra = matches!(
                        texture.vk_format(),
                        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                    );
                    st.last_screenshot = Some(ScreenCaptureImageInfo {
                        width: texture.width().try_into().unwrap_or(0),
                        height: texture.height().try_into().unwrap_or(0),
                        is_bgra,
                        data: pixels,
                        flip_x: crop.flip_x,
                        flip_y: crop.flip_y,
                    });
                    st.screenshot_requested = false;
                }
            }
            return Ok(false);
        }

        let (target_w, target_h) = st
            .requested_size
            .unwrap_or_else(|| (texture.width().max(1), texture.height().max(1)));
        st.ensure_swapchain(&self.device, target_w, target_h)?;
        st.ensure_aa_effect(&self.device);
        st.ensure_scaling_effect(&self.device);

        // Run optional AA pass (FXAA or SMAA).
        let aa_ran = match st.aa_effect {
            Some(ActiveAaEffect::Fxaa(ref mut fxaa)) => fxaa.run(texture).is_ok(),
            Some(ActiveAaEffect::Smaa(ref mut smaa)) => smaa.run(texture).is_ok(),
            None => false,
        };

        let WindowState {
            ref mut swapchain,
            ref aa_effect,
            ref mut scaling_effect,
            scaling_filter,
            ref mut screenshot_requested,
            ref mut last_screenshot,
            vsync_mode,
            color_space_passthrough,
            ..
        } = *st;

        let post_aa: &VulkanTexture = if aa_ran {
            match aa_effect {
                Some(ActiveAaEffect::Fxaa(fxaa)) => fxaa.output_texture().unwrap_or(texture),
                Some(ActiveAaEffect::Smaa(smaa)) => smaa.output_texture().unwrap_or(texture),
                None => texture,
            }
        } else {
            texture
        };

        let sc = swapchain.as_mut().expect("swapchain initialized above");
        let dst_extent = sc.extent();
        let src_extent = vk::Extent2D {
            width: post_aa.width().max(1),
            height: post_aa.height().max(1),
        };

        // Run optional compute scaling filter (Area or FSR 1.0) into a swapchain-sized texture.
        let regions = compute_present_regions(src_extent, dst_extent, crop);
        let scaled_ran = match scaling_effect {
            Some(ActiveScalingEffect::Area(area)) => area
                .run(post_aa, dst_extent.width, dst_extent.height, regions)
                .is_ok(),
            Some(ActiveScalingEffect::Fsr(fsr)) => fsr
                .run(post_aa, dst_extent.width, dst_extent.height, regions)
                .is_ok(),
            None => false,
        };

        let (present_tex, present_crop, linear_filter) = if scaled_ran {
            let out_tex = match scaling_effect {
                Some(ActiveScalingEffect::Area(area)) => area.output_texture().unwrap_or(post_aa),
                Some(ActiveScalingEffect::Fsr(fsr)) => fsr.output_texture().unwrap_or(post_aa),
                None => post_aa,
            };
            let full_crop = ImageCrop {
                left: 0,
                right: dst_extent.width.try_into().unwrap_or(i32::MAX),
                top: 0,
                bottom: dst_extent.height.try_into().unwrap_or(i32::MAX),
                flip_x: false,
                flip_y: false,
                is_stretched: true,
                aspect_ratio_x: 0.0,
                aspect_ratio_y: 0.0,
            };
            (out_tex, full_crop, false)
        } else {
            (post_aa, crop, scaling_filter != ScalingFilter::Nearest)
        };

        let present_extent = vk::Extent2D {
            width: present_tex.width().max(1),
            height: present_tex.height().max(1),
        };
        submit_or_recreate(
            sc,
            present_tex,
            present_extent,
            present_crop,
            linear_filter,
            screenshot_requested,
            last_screenshot,
            target_w,
            target_h,
            vsync_mode,
            color_space_passthrough,
        )?;

        present_tex.set_layout(vk::ImageLayout::GENERAL);
        drop(st);
        self.presented_frames.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_or_recreate(
    sc: &mut VulkanSwapchain,
    present_tex: &VulkanTexture,
    present_extent: vk::Extent2D,
    present_crop: ImageCrop,
    linear_filter: bool,
    screenshot_requested: &mut bool,
    last_screenshot: &mut Option<ScreenCaptureImageInfo>,
    target_w: u32,
    target_h: u32,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
) -> Result<(), VulkanError> {
    let dst_extent = sc.extent();
    let is_bgra = matches!(
        sc.format(),
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
    );
    let present_result = if *screenshot_requested {
        sc.present_cropped_and_read_back(
            present_tex.image(),
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
        )
        .map(|(_, pixels)| {
            *last_screenshot = Some(ScreenCaptureImageInfo {
                width: dst_extent.width.try_into().unwrap_or(0),
                height: dst_extent.height.try_into().unwrap_or(0),
                is_bgra,
                data: pixels,
                flip_x: false,
                flip_y: false,
            });
            *screenshot_requested = false;
        })
    } else {
        sc.present_cropped(
            present_tex.image(),
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
        )
        .map(|_| ())
    };

    if let Err(VulkanError::Vk(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR)) =
        present_result
    {
        sc.recreate(target_w, target_h, vsync_mode, color_space_passthrough)?;
        sc.present_cropped(
            present_tex.image(),
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
        )?;
        Ok(())
    } else {
        present_result
    }
}

impl Window for VulkanWindow {
    type Texture = VulkanTexture;

    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        // Best-effort present (a failure must not break the frame loop); always
        // honor the buffer-swap callback contract afterwards.
        let _ = self.present_texture_cropped(texture, crop);
        swap_buffers();
    }

    fn set_size(&self, width: i32, height: i32) {
        if let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) {
            if w > 0 && h > 0 {
                let mut st = self.state.lock().expect("window state lock");
                let new_size = (w, h);
                if st.requested_size != Some(new_size) {
                    st.requested_size = Some(new_size);
                    st.swapchain_dirty = true;
                }
            }
        }
    }

    fn change_vsync_mode(&self, mode: VSyncMode) {
        let mut st = self.state.lock().expect("window state lock");
        if st.vsync_mode != mode {
            st.vsync_mode = mode;
            st.swapchain_dirty = true;
        }
    }

    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing) {
        self.state.lock().expect("window state lock").anti_aliasing = anti_aliasing;
    }

    fn set_scaling_filter(&self, filter_type: ScalingFilter) {
        self.state.lock().expect("window state lock").scaling_filter = filter_type;
    }

    fn set_scaling_filter_level(&self, level: f32) {
        self.state
            .lock()
            .expect("window state lock")
            .scaling_filter_level = level;
    }

    fn set_color_space_passthrough(&self, enabled: bool) {
        let mut st = self.state.lock().expect("window state lock");
        if st.color_space_passthrough != enabled {
            st.color_space_passthrough = enabled;
            st.swapchain_dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{VulkanCounterEvent, VulkanImageArray, VulkanTextureArray, VulkanWindow};
    use crate::device::VulkanDevice;
    use crate::{VulkanSampler, VulkanTexture};
    use ryujinx_graphics_gal::{
        AntiAliasing, CounterEvent, ImageArray, ImageCrop, MagFilter, MinFilter, SamplerCreateInfo,
        ScalingFilter, TextureArray, VSyncMode, Window,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn counter_event_tracks_invalid_flag() {
        let counter = VulkanCounterEvent::default();
        assert!(!counter.invalid());
        counter.set_invalid(true);
        assert!(counter.invalid());
        assert!(!counter.reserve_for_host_access());
        // A default event carries no result; one built from a report does.
        assert_eq!(counter.poll_result(), None);
    }

    #[test]
    fn counter_event_carries_its_reported_result() {
        let counter = VulkanCounterEvent::with_result(Some(42));
        assert_eq!(
            counter.poll_result(),
            Some(42),
            "poll_result returns the reported value"
        );
        counter.flush();
        assert_eq!(counter.poll_result(), Some(42));

        let unproduced = VulkanCounterEvent::with_result(None);
        assert_eq!(unproduced.poll_result(), None);
    }

    #[test]
    fn image_and_texture_arrays_store_live_handles() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("texture");
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("sampler");

        let img_arr = VulkanImageArray::new(4, false);
        img_arr.set_images(1, &[&tex]);
        let img_snap = img_arr.snapshot();
        assert_eq!(img_snap.len(), 4);
        assert_eq!(img_snap[1].image_view, tex.sampled_view());

        let tex_arr = VulkanTextureArray::new(4, false);
        tex_arr.set_textures(2, &[&tex]);
        tex_arr.set_samplers(2, &[&sampler]);
        let tex_snap = tex_arr.snapshot();
        assert_eq!(tex_snap.len(), 4);
        assert_eq!(tex_snap[2].image_view, tex.sampled_view());
        assert_eq!(tex_snap[2].sampler, sampler.handle());
    }

    #[test]
    fn window_presents_with_effects_and_captures_screenshot() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: headless present unsupported");
            return;
        }
        let device = Arc::new(device);
        let window = VulkanWindow::new(Arc::clone(&device));

        // A rendered frame: a texture filled with a known color.
        let texture = VulkanTexture::new(Arc::clone(&device), 64, 64).expect("texture");
        texture.upload(&vec![0x80u8; 64 * 64 * 4]).expect("upload");

        // Core present path: swapchain is created lazily and frame presented.
        assert!(window.present_texture(&texture).expect("present"));
        assert_eq!(window.presented_frames(), 1);

        // Configure FXAA + FSR + resize + Unbounded VSync + screenshot capture.
        window.set_size(128, 128);
        window.change_vsync_mode(VSyncMode::Unbounded);
        window.set_anti_aliasing(AntiAliasing::Fxaa);
        window.set_scaling_filter(ScalingFilter::Fsr);
        window.set_scaling_filter_level(80.0);
        window.request_screenshot();

        let swapped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&swapped);
        let crop = ImageCrop {
            left: 0,
            right: 64,
            top: 0,
            bottom: 64,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 1.0,
            aspect_ratio_y: 1.0,
        };
        window.present(
            &texture,
            crop,
            Box::new(move || flag.store(true, Ordering::Release)),
        );
        assert!(swapped.load(Ordering::Acquire), "swap_buffers callback ran");
        assert_eq!(window.presented_frames(), 2);

        let shot = window.take_screenshot().expect("screenshot captured");
        assert_eq!((shot.width, shot.height), (128, 128));
        assert_eq!(shot.data.len(), 128 * 128 * 4);
        assert!(
            shot.data.iter().any(|&b| b > 60),
            "screenshot has non-black pixels"
        );
    }
}
