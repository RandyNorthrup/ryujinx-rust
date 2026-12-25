// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use ryujinx_graphics_gal::{
    AntiAliasing, CounterEvent, ImageArray, ImageCrop, ScalingFilter, ScreenCaptureImageInfo,
    TextureArray, VSyncMode, Window,
};

use crate::device::{VulkanDevice, VulkanError};
use crate::effects::{AreaScalingEffect, FsrScalingEffect, FxaaEffect, SmaaEffect, SmaaQuality};
use crate::hud::{HUD_HEIGHT, HUD_WIDTH, HudMetadata, HudOverlay};
use crate::queries::AsyncCounterSpan;
use crate::swapchain::{VulkanSwapchain, compute_present_regions};
use crate::{VulkanSampler, VulkanTexture};

/// A performance-counter event carrying an asynchronous GPU query span
/// resolved lock-free once its submission retires.
#[derive(Default)]
pub struct VulkanCounterEvent {
    invalid: AtomicBool,
    /// Asynchronous GPU query span polled non-blockingly via `poll_result()`
    /// and waited on only when `flush()` is explicitly requested.
    async_span: Option<Arc<AsyncCounterSpan>>,
    /// Whether the pipeline that produced this event can predicate draws on it.
    host_conditional: bool,
}

impl VulkanCounterEvent {
    /// Creates an asynchronous event backed by `span`.
    #[must_use]
    pub(crate) const fn from_async(span: Arc<AsyncCounterSpan>) -> Self {
        Self {
            invalid: AtomicBool::new(false),
            async_span: Some(span),
            host_conditional: false,
        }
    }

    /// Declare whether the pipeline can predicate draws on this event.
    #[must_use]
    pub(crate) const fn with_host_conditional_rendering(mut self, supported: bool) -> Self {
        self.host_conditional = supported;
        self
    }

    /// Returns the underlying [`AsyncCounterSpan`], if any.
    #[must_use]
    pub(crate) const fn async_span(&self) -> Option<&Arc<AsyncCounterSpan>> {
        self.async_span.as_ref()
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
        self.async_span.is_some()
    }

    fn flush(&self) {
        if let Some(span) = &self.async_span {
            let _ = span.flush_and_resolve();
        }
    }

    fn poll_result(&self) -> Option<u64> {
        self.async_span.as_ref()?.try_resolve()
    }

    fn supports_host_conditional_rendering(&self) -> bool {
        self.host_conditional
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// Image & Texture Arrays
// ---------------------------------------------------------------------------

/// Order-independent 128-bit fingerprint of an array's populated slots.
///
/// Keys the persistent bindless descriptor-set cache, so arrays with equal
/// contents share one set and an array that returns to earlier contents finds
/// its earlier set again. Slots are combined with XOR, which lets a single-slot
/// update adjust the fingerprint without rescanning the array.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ArrayFingerprint(u64, u64);

impl ArrayFingerprint {
    /// Add (or, applied a second time, remove) slot `idx` holding `words`.
    fn toggle(&mut self, idx: usize, words: [u64; 5]) {
        /// `SplitMix64` finalizer: every input bit affects every output bit.
        const fn avalanche(mut x: u64) -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        let mut lo = avalanche(idx as u64 ^ 0x9E37_79B9_7F4A_7C15);
        let mut hi = avalanche(idx as u64 ^ 0xC2B2_AE3D_27D4_EB4F);
        for word in words {
            lo = avalanche(lo.wrapping_add(word).wrapping_add(0x9E37_79B9_7F4A_7C15));
            hi = avalanche(hi.rotate_left(23) ^ word).wrapping_add(0xD6E8_FEB8_6659_FD93);
        }
        self.0 ^= lo;
        self.1 ^= hi;
    }
}

/// One bound entry in a [`VulkanImageArray`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ImageArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) image: vk::Image,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) buffer_handle: ryujinx_graphics_gal::BufferHandle,
    pub(crate) is_buffer: bool,
}

impl ImageArraySlot {
    /// Everything that identifies the slot's contents. The image and buffer are
    /// included so a view handle reused by the driver never looks unchanged.
    fn fingerprint_words(&self) -> [u64; 5] {
        [
            self.image_view.as_raw(),
            self.image.as_raw(),
            self.buffer_view.as_raw(),
            self.buffer_handle.as_raw(),
            0,
        ]
    }
}

type ImageArrayState = (
    ArrayFingerprint,
    usize,
    bool,
    Arc<BTreeMap<usize, ImageArraySlot>>,
    Arc<HashMap<vk::Image, u32>>,
);
type TextureArrayState = (
    ArrayFingerprint,
    usize,
    bool,
    Arc<BTreeMap<usize, TextureArraySlot>>,
    Arc<HashMap<vk::Image, u32>>,
);

#[inline]
fn image_ref_dec(live: &mut HashMap<vk::Image, u32>, img: vk::Image) {
    if img == vk::Image::null() {
        return;
    }
    if let Some(cnt) = live.get_mut(&img) {
        if *cnt <= 1 {
            live.remove(&img);
        } else {
            *cnt -= 1;
        }
    }
}

#[inline]
fn image_ref_inc(live: &mut HashMap<vk::Image, u32>, img: vk::Image) {
    if img != vk::Image::null() {
        *live.entry(img).or_insert(0) += 1;
    }
}

/// Bindable array of storage images or storage texel buffers (`IImageArray`).
///
/// Backed by a sparse `BTreeMap` of populated slots so huge bindless pools
/// (e.g. 524,288 entries) allocate O(populated) memory and never `memcpy`
/// megabytes on single-slot updates.
pub struct VulkanImageArray {
    is_buffer: bool,
    slots: Mutex<ImageArrayState>,
}

impl Default for VulkanImageArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanImageArray {
    /// Create a new image array of `size` logical slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            is_buffer,
            slots: Mutex::new((
                ArrayFingerprint::default(),
                len,
                is_buffer,
                Arc::new(BTreeMap::new()),
                Arc::new(HashMap::new()),
            )),
        }
    }

    /// Whether this array stores texel buffer views rather than 2D/3D image views.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Logical number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("image array lock").1
    }

    /// Whether the array has zero logical slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// O(1) shared snapshot `(fingerprint_lo, fingerprint_hi, has_buffers, slots,
    /// live_images)` including refcounted live `vk::Image` handles for exact
    /// render-target feedback-loop detection (`general_subpass_mask`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_arc_with_images(
        &self,
    ) -> (
        u64,
        u64,
        bool,
        Arc<BTreeMap<usize, ImageArraySlot>>,
        Arc<HashMap<vk::Image, u32>>,
    ) {
        let guard = self.slots.lock().expect("image array lock");
        (
            guard.0.0,
            guard.0.1,
            guard.2,
            Arc::clone(&guard.3),
            Arc::clone(&guard.4),
        )
    }

    /// Materialize a dense snapshot of the current array slots (used for small
    /// inline arrays and tests).
    pub(crate) fn snapshot(&self) -> Vec<ImageArraySlot> {
        let (len, sparse) = {
            let guard = self.slots.lock().expect("image array lock");
            (guard.1, Arc::clone(&guard.3))
        };
        let mut out = vec![ImageArraySlot::default(); len];
        for (&idx, &slot) in sparse.as_ref() {
            if let Some(dst) = out.get_mut(idx) {
                *dst = slot;
            }
        }
        out
    }
}

impl ImageArray for VulkanImageArray {
    type Texture = VulkanTexture;

    fn set_images(&self, index: i32, images: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        if images.is_empty() {
            return;
        }
        let make_slot = |tex: &Self::Texture| -> ImageArraySlot {
            let (bv, bh) = tex.buffer_view_and_handle();
            if bv != vk::BufferView::null() || self.is_buffer {
                ImageArraySlot {
                    image_view: vk::ImageView::null(),
                    image: vk::Image::null(),
                    buffer_view: bv,
                    buffer_handle: bh,
                    is_buffer: true,
                }
            } else {
                ImageArraySlot {
                    image_view: tex.storage_view(),
                    image: tex.image(),
                    buffer_view: vk::BufferView::null(),
                    buffer_handle: ryujinx_graphics_gal::BufferHandle::NULL,
                    is_buffer: false,
                }
            }
        };
        let mut single_buf = [ImageArraySlot::default(); 1];
        let vec_buf: Vec<ImageArraySlot>;
        let updates: &[ImageArraySlot] = if images.len() == 1 {
            single_buf[0] = make_slot(images[0]);
            &single_buf
        } else {
            vec_buf = images.iter().map(|tex| make_slot(tex)).collect();
            &vec_buf
        };
        let mut guard = self.slots.lock().expect("image array lock");
        let grows = start + updates.len() > guard.1;
        let changed = grows
            || updates.iter().enumerate().any(|(offset, slot)| {
                let idx = start + offset;
                let is_empty = slot.image_view == vk::ImageView::null()
                    && slot.buffer_view == vk::BufferView::null();
                guard
                    .3
                    .get(&idx)
                    .map_or(!is_empty, |prev| is_empty || prev != slot)
            });
        if !changed {
            return;
        }
        if grows {
            guard.1 = start + updates.len();
        }
        let mut any_buf = guard.2;
        let state = &mut *guard;
        let fingerprint = &mut state.0;
        let slots = Arc::make_mut(&mut state.3);
        let live_imgs = Arc::make_mut(&mut state.4);
        for (offset, &slot) in updates.iter().enumerate() {
            let idx = start + offset;
            if slot.image_view == vk::ImageView::null()
                && slot.buffer_view == vk::BufferView::null()
            {
                if let Some(prev) = slots.remove(&idx) {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    image_ref_dec(live_imgs, prev.image);
                }
            } else {
                if slot.is_buffer && slot.buffer_handle != ryujinx_graphics_gal::BufferHandle::NULL
                {
                    any_buf = true;
                }
                fingerprint.toggle(idx, slot.fingerprint_words());
                let prev = slots.insert(idx, slot);
                if let Some(prev) = &prev {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                }
                let prev_img = prev.map_or(vk::Image::null(), |p| p.image);
                if prev_img != slot.image {
                    image_ref_dec(live_imgs, prev_img);
                    image_ref_inc(live_imgs, slot.image);
                }
            }
        }
        state.2 = any_buf;
        drop(guard);
    }
}

/// One bound entry in a [`VulkanTextureArray`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TextureArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) image: vk::Image,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) buffer_handle: ryujinx_graphics_gal::BufferHandle,
    pub(crate) sampler: vk::Sampler,
    pub(crate) is_buffer: bool,
}

impl TextureArraySlot {
    /// Everything that identifies the slot's contents. The image and buffer are
    /// included so a view handle reused by the driver never looks unchanged.
    fn fingerprint_words(&self) -> [u64; 5] {
        [
            self.image_view.as_raw(),
            self.image.as_raw(),
            self.buffer_view.as_raw(),
            self.buffer_handle.as_raw(),
            self.sampler.as_raw(),
        ]
    }
}

/// Bindable array of sampled textures + samplers (`ITextureArray`).
///
/// Backed by a sparse `BTreeMap` of populated slots so huge bindless pools
/// (e.g. 524,288 entries) allocate O(populated) memory and never `memcpy`
/// megabytes on single-slot updates.
pub struct VulkanTextureArray {
    is_buffer: bool,
    slots: Mutex<TextureArrayState>,
}

impl Default for VulkanTextureArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanTextureArray {
    /// Create a new texture+sampler array of `size` logical slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            is_buffer,
            slots: Mutex::new((
                ArrayFingerprint::default(),
                len,
                is_buffer,
                Arc::new(BTreeMap::new()),
                Arc::new(HashMap::new()),
            )),
        }
    }

    /// Whether this array stores uniform texel buffers rather than sampled images.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Logical number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("texture array lock").1
    }

    /// Whether the array has zero logical slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// O(1) shared snapshot `(fingerprint_lo, fingerprint_hi, has_buffers, slots,
    /// live_images)` including refcounted live `vk::Image` handles for exact
    /// render-target feedback-loop detection (`general_subpass_mask`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_arc_with_images(
        &self,
    ) -> (
        u64,
        u64,
        bool,
        Arc<BTreeMap<usize, TextureArraySlot>>,
        Arc<HashMap<vk::Image, u32>>,
    ) {
        let guard = self.slots.lock().expect("texture array lock");
        (
            guard.0.0,
            guard.0.1,
            guard.2,
            Arc::clone(&guard.3),
            Arc::clone(&guard.4),
        )
    }

    /// Materialize a dense snapshot of the current array slots (used for small
    /// inline arrays and tests).
    pub(crate) fn snapshot(&self) -> Vec<TextureArraySlot> {
        let (len, sparse) = {
            let guard = self.slots.lock().expect("texture array lock");
            (guard.1, Arc::clone(&guard.3))
        };
        let mut out = vec![TextureArraySlot::default(); len];
        for (&idx, &slot) in sparse.as_ref() {
            if let Some(dst) = out.get_mut(idx) {
                *dst = slot;
            }
        }
        out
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
        let grows = start + samplers.len() > guard.1;
        let changed = grows
            || samplers.iter().enumerate().any(|(offset, sampler)| {
                let idx = start + offset;
                let handle = sampler.handle();
                guard.3.get(&idx).map_or_else(
                    || handle != vk::Sampler::null(),
                    |prev| prev.sampler != handle,
                )
            });
        if !changed {
            return;
        }
        if grows {
            guard.1 = start + samplers.len();
        }
        let state = &mut *guard;
        let fingerprint = &mut state.0;
        let slots = Arc::make_mut(&mut state.3);
        for (offset, sampler) in samplers.iter().enumerate() {
            let idx = start + offset;
            let prev = slots.remove(&idx);
            if let Some(prev) = &prev {
                fingerprint.toggle(idx, prev.fingerprint_words());
            }
            let slot = TextureArraySlot {
                sampler: sampler.handle(),
                ..prev.unwrap_or_default()
            };
            if slot.image_view != vk::ImageView::null()
                || slot.buffer_view != vk::BufferView::null()
                || slot.sampler != vk::Sampler::null()
            {
                fingerprint.toggle(idx, slot.fingerprint_words());
                slots.insert(idx, slot);
            }
        }
        drop(guard);
    }

    fn set_textures(&self, index: i32, textures: &[&Self::Texture]) {
        type TexUpdate = (
            vk::ImageView,
            vk::Image,
            vk::BufferView,
            ryujinx_graphics_gal::BufferHandle,
            bool,
        );
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        if textures.is_empty() {
            return;
        }
        let make_upd = |tex: &Self::Texture| -> TexUpdate {
            let (bv, bh) = tex.buffer_view_and_handle();
            if bv != vk::BufferView::null() || self.is_buffer {
                (vk::ImageView::null(), vk::Image::null(), bv, bh, true)
            } else {
                (
                    tex.sampled_view(),
                    tex.image(),
                    vk::BufferView::null(),
                    ryujinx_graphics_gal::BufferHandle::NULL,
                    false,
                )
            }
        };
        let mut single_buf: [TexUpdate; 1] = [(
            vk::ImageView::null(),
            vk::Image::null(),
            vk::BufferView::null(),
            ryujinx_graphics_gal::BufferHandle::NULL,
            false,
        )];
        let vec_buf: Vec<TexUpdate>;
        let updates: &[TexUpdate] = if textures.len() == 1 {
            single_buf[0] = make_upd(textures[0]);
            &single_buf
        } else {
            vec_buf = textures.iter().map(|tex| make_upd(tex)).collect();
            &vec_buf
        };
        let mut guard = self.slots.lock().expect("texture array lock");
        let grows = start + updates.len() > guard.1;
        let changed = grows
            || updates
                .iter()
                .enumerate()
                .any(|(offset, &(iv, img, bv, bh, is_buf))| {
                    let idx = start + offset;
                    guard.3.get(&idx).map_or_else(
                        || iv != vk::ImageView::null() || bv != vk::BufferView::null(),
                        |prev| {
                            let next_empty = iv == vk::ImageView::null()
                                && bv == vk::BufferView::null()
                                && prev.sampler == vk::Sampler::null();
                            next_empty
                                || prev.image_view != iv
                                || prev.image != img
                                || prev.buffer_view != bv
                                || prev.buffer_handle != bh
                                || prev.is_buffer != is_buf
                        },
                    )
                });
        if !changed {
            return;
        }
        if grows {
            guard.1 = start + updates.len();
        }
        let mut any_buf = guard.2;
        let state = &mut *guard;
        let fingerprint = &mut state.0;
        let slots = Arc::make_mut(&mut state.3);
        let live_imgs = Arc::make_mut(&mut state.4);
        for (offset, &(iv, img, bv, bh, is_buf)) in updates.iter().enumerate() {
            let idx = start + offset;
            let sampler = slots.get(&idx).map_or(vk::Sampler::null(), |s| s.sampler);
            if iv == vk::ImageView::null()
                && bv == vk::BufferView::null()
                && sampler == vk::Sampler::null()
            {
                if let Some(prev) = slots.remove(&idx) {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    image_ref_dec(live_imgs, prev.image);
                }
            } else {
                if is_buf && bh != ryujinx_graphics_gal::BufferHandle::NULL {
                    any_buf = true;
                }
                let slot = TextureArraySlot {
                    image_view: iv,
                    image: img,
                    buffer_view: bv,
                    buffer_handle: bh,
                    sampler,
                    is_buffer: is_buf,
                };
                fingerprint.toggle(idx, slot.fingerprint_words());
                let prev = slots.insert(idx, slot);
                if let Some(prev) = &prev {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                }
                let prev_img = prev.map_or(vk::Image::null(), |p| p.image);
                if prev_img != img {
                    image_ref_dec(live_imgs, prev_img);
                    image_ref_inc(live_imgs, img);
                }
            }
        }
        state.2 = any_buf;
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
    /// In-window performance HUD overlay state (`F3` toggle).
    hud: parking_lot::Mutex<HudOverlay>,
    /// Count of frames actually presented through the swapchain (diagnostics +
    /// test observability).
    presented_frames: AtomicU64,
    /// Sliding 3-frame window of headless submission IDs to cap GPU queue depth
    /// cleanly (matching triple-buffered swapchain pacing without 16-frame lag).
    headless_inflight: parking_lot::Mutex<std::collections::VecDeque<u64>>,
}

impl VulkanWindow {
    /// Create a window bound to `device`.
    #[must_use]
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            device,
            state: Mutex::new(WindowState::new()),
            hud: parking_lot::Mutex::new(HudOverlay::new()),
            presented_frames: AtomicU64::new(0),
            headless_inflight: parking_lot::Mutex::new(std::collections::VecDeque::with_capacity(
                4,
            )),
        }
    }

    /// Shows or hides the in-window Vulkan performance HUD overlay.
    pub fn set_hud_enabled(&self, enabled: bool) {
        self.hud.lock().enabled = enabled;
    }

    /// Returns whether the in-window performance HUD overlay is currently visible.
    #[must_use]
    pub fn hud_enabled(&self) -> bool {
        self.hud.lock().enabled
    }

    /// Toggles the in-window performance HUD overlay (`F3`) and returns the new visibility.
    pub fn toggle_hud(&self) -> bool {
        let mut hud = self.hud.lock();
        hud.enabled = !hud.enabled;
        hud.enabled
    }

    /// Updates live runtime metadata displayed on the performance HUD overlay.
    pub fn update_hud_metadata(&self, f: impl FnOnce(&mut HudMetadata)) {
        f(&mut self.hud.lock().meta);
    }

    /// Returns `(compiled_pipelines, compiling_pipelines, gpl_fast_links)` from
    /// the underlying Vulkan device (used by the in-window performance HUD).
    #[must_use]
    pub fn pipeline_stats(&self) -> (u64, u64, u64) {
        self.device.pipeline_stats()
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
    #[allow(clippy::too_many_lines)]
    pub fn present_texture_cropped(
        &self,
        texture: &VulkanTexture,
        crop: ImageCrop,
    ) -> Result<bool, VulkanError> {
        if !self.device.swapchain_supported() {
            return Ok(false);
        }

        // Update rolling frametime stats and optionally rasterize the HUD overlay.
        let hud_rgba: Option<Vec<u8>> = {
            let mut hud = self.hud.lock();
            hud.record_frame();
            if hud.enabled {
                let (compiled, compiling, gpl_links) = self.device.pipeline_stats();
                let ram_mib = ryujinx_common::system_interop::process_resident_memory_mib();
                let (vram_used, vram_budget) = self.device.vram_usage_mib();
                Some(
                    hud.render_rgba(
                        compiled,
                        compiling,
                        gpl_links,
                        ram_mib,
                        vram_used,
                        vram_budget,
                    )
                    .to_vec(),
                )
            } else {
                None
            }
        };

        let mut st = self.state.lock().expect("window state lock");
        if st.swapchain.is_none() && !self.device.headless_surface_supported() {
            // Even when the host Vulkan driver does not expose
            // `VK_EXT_headless_surface`, still satisfy headless screenshot
            // requests by reading back the presented texture directly and
            // applying `ImageCrop` (matching `Window.cs:366-405`).
            if st.screenshot_requested {
                match texture.download() {
                    Ok(pixels) => {
                        let is_bgra = matches!(
                            texture.vk_format(),
                            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                        );
                        let (cap_w, cap_h, cropped) =
                            crop_rgba_pixels(pixels, texture.width(), texture.height(), crop);
                        let mut cropped = apply_aspect_ratio_letterbox(cropped, cap_w, cap_h, crop);
                        if let Some(ref hud_bytes) = hud_rgba {
                            composite_hud_onto_frame(
                                &mut cropped,
                                cap_w,
                                cap_h,
                                is_bgra,
                                crop.flip_x,
                                crop.flip_y,
                                hud_bytes,
                            );
                        }
                        st.last_screenshot = Some(ScreenCaptureImageInfo {
                            width: cap_w.try_into().unwrap_or(0),
                            height: cap_h.try_into().unwrap_or(0),
                            is_bgra,
                            data: cropped,
                            flip_x: crop.flip_x,
                            flip_y: crop.flip_y,
                        });
                        st.screenshot_requested = false;
                    }
                    Err(err) => {
                        static DL_LOG_COUNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if DL_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                            tracing::warn!(?err, "headless screenshot download failed");
                        }
                    }
                }
            }
            drop(st);
            // Flush the active frame's command buffer asynchronously on every
            // headless present (matching windowed swapchain submission) and cap
            // in-flight queue depth to 3 frames so CPU/GPU stay 100% pipelined
            // without snowballing a 16-frame (1s+) backlog or staging-ring stalls.
            // If a prior strict sync point already flushed this frame, still
            // track the latest submitted CB id so pacing never lapses.
            let sub_id = match self.device.flush() {
                Ok(Some(id)) => id,
                _ => self.device.current_submission_id_fast().saturating_sub(1),
            };
            if sub_id > 0 {
                let wait_sub = {
                    let mut q = self.headless_inflight.lock();
                    if q.back().copied() != Some(sub_id) {
                        q.push_back(sub_id);
                    }
                    if q.len() > 3 { q.pop_front() } else { None }
                };
                if let Some(old_sub) = wait_sub {
                    let _ = self.device.wait_submission(old_sub);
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
            hud_rgba.as_deref(),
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

/// Extracts the cropped sub-rectangle described by `crop` from a tightly packed
/// 4-bpp (`RGBA8`/`BGRA8`) texture download of `tex_width` x `tex_height`.
///
/// Mirrors C# `Ryujinx.Graphics.Vulkan.Window.Present` (`Window.cs:366-405`)
/// for headless capture when `VK_EXT_headless_surface` is unavailable.
fn crop_rgba_pixels(
    pixels: Vec<u8>,
    tex_width: u32,
    tex_height: u32,
    crop: ImageCrop,
) -> (u32, u32, Vec<u8>) {
    let sw = i32::try_from(tex_width).unwrap_or(i32::MAX).max(1);
    let sh = i32::try_from(tex_height).unwrap_or(i32::MAX).max(1);
    let (x0, x1) = if crop.left == 0 && crop.right == 0 {
        (0, sw)
    } else {
        let l = crop.left.clamp(0, sw);
        let r = crop.right.clamp(0, sw);
        if l == r {
            (0, sw)
        } else {
            (l.min(r), l.max(r))
        }
    };
    let (y0, y1) = if crop.top == 0 && crop.bottom == 0 {
        (0, sh)
    } else {
        let t = crop.top.clamp(0, sh);
        let b = crop.bottom.clamp(0, sh);
        if t == b {
            (0, sh)
        } else {
            (t.min(b), t.max(b))
        }
    };
    let out_w = u32::try_from(x1 - x0).unwrap_or(tex_width);
    let out_h = u32::try_from(y1 - y0).unwrap_or(tex_height);
    if x0 == 0 && y0 == 0 && out_w == tex_width && out_h == tex_height {
        return (tex_width, tex_height, pixels);
    }
    let Some(full_bytes) = (tex_width as usize)
        .checked_mul(tex_height as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return (tex_width, tex_height, pixels);
    };
    if pixels.len() < full_bytes {
        return (tex_width, tex_height, pixels);
    }
    let src_stride = (tex_width as usize) * 4;
    let dst_stride = (out_w as usize) * 4;
    let x_byte_off = usize::try_from(x0).unwrap_or(0) * 4;
    let y_start = usize::try_from(y0).unwrap_or(0);
    let mut cropped = Vec::with_capacity(dst_stride * (out_h as usize));
    for row in 0..(out_h as usize) {
        let row_off = (y_start + row) * src_stride + x_byte_off;
        cropped.extend_from_slice(&pixels[row_off..row_off + dst_stride]);
    }
    (out_w, out_h, cropped)
}

/// Applies `crop.aspect_ratio_x / crop.aspect_ratio_y` letterboxing or
/// pillarboxing on headless CPU readback frames so `--aspect-ratio 21:9` /
/// `4:3` / `32:9` screenshots match live swapchain presentation.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn apply_aspect_ratio_letterbox(pixels: Vec<u8>, w: u32, h: u32, crop: ImageCrop) -> Vec<u8> {
    if crop.is_stretched
        || crop.aspect_ratio_x <= 0.0
        || crop.aspect_ratio_y <= 0.0
        || w == 0
        || h == 0
    {
        return pixels;
    }
    let src_ratio = w as f32 / h as f32;
    let target_ratio = crop.aspect_ratio_x / crop.aspect_ratio_y;
    if (src_ratio - target_ratio).abs() < 0.02 {
        return pixels;
    }
    let ratio_x = (h as f32 * crop.aspect_ratio_x / (w as f32 * crop.aspect_ratio_y)).min(1.0);
    let ratio_y = (w as f32 * crop.aspect_ratio_y / (h as f32 * crop.aspect_ratio_x)).min(1.0);
    let out_w = ((w as f32 * ratio_x).round() as u32).clamp(1, w);
    let out_h = ((h as f32 * ratio_y).round() as u32).clamp(1, h);
    let pad_x = (w - out_w) / 2;
    let pad_y = (h - out_h) / 2;
    let expected = (w as usize) * (h as usize) * 4;
    if pixels.len() < expected {
        return pixels;
    }
    let mut canvas = vec![0u8; expected];
    // Opaque black letterbox bars (alpha = 255).
    for px in canvas.chunks_exact_mut(4) {
        px[3] = 255;
    }
    for dy in 0..out_h {
        let sy = ((dy as f32 + 0.5) * (h as f32) / (out_h as f32)) as u32;
        let sy = sy.min(h - 1);
        for dx in 0..out_w {
            let sx = ((dx as f32 + 0.5) * (w as f32) / (out_w as f32)) as u32;
            let sx = sx.min(w - 1);
            let src_i = ((sy * w + sx) as usize) * 4;
            let dst_i = (((pad_y + dy) * w + (pad_x + dx)) as usize) * 4;
            canvas[dst_i..dst_i + 4].copy_from_slice(&pixels[src_i..src_i + 4]);
        }
    }
    canvas
}

/// Alpha-blends the `HUD_WIDTH x HUD_HEIGHT` RGBA8 overlay onto a headless
/// CPU screenshot buffer so `--headless --show-hud` matches live GPU presents.
fn composite_hud_onto_frame(
    frame: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    is_bgra: bool,
    flip_x: bool,
    flip_y: bool,
    hud_rgba: &[u8],
) {
    if frame_w < 32 || frame_h < 32 || hud_rgba.len() < (HUD_WIDTH * HUD_HEIGHT * 4) as usize {
        return;
    }
    let margin = 12u32;
    let draw_w = HUD_WIDTH.min(frame_w.saturating_sub(margin));
    let draw_h = HUD_HEIGHT.min(frame_h.saturating_sub(margin));
    for hy in 0..draw_h {
        let dst_y = if flip_y {
            frame_h.saturating_sub(1 + margin + hy)
        } else {
            margin + hy
        };
        for hx in 0..draw_w {
            let dst_x = if flip_x {
                frame_w.saturating_sub(1 + margin + hx)
            } else {
                margin + hx
            };
            let src_idx = ((hy * HUD_WIDTH + hx) * 4) as usize;
            let dst_idx = ((dst_y * frame_w + dst_x) * 4) as usize;
            if dst_idx + 4 > frame.len() {
                continue;
            }
            let sr = u16::from(hud_rgba[src_idx]);
            let sg = u16::from(hud_rgba[src_idx + 1]);
            let sb = u16::from(hud_rgba[src_idx + 2]);
            let sa = u16::from(hud_rgba[src_idx + 3]);
            if sa == 0 {
                continue;
            }
            let inv = 255 - sa;
            let (dr, dg, db) = if is_bgra {
                (
                    u16::from(frame[dst_idx + 2]),
                    u16::from(frame[dst_idx + 1]),
                    u16::from(frame[dst_idx]),
                )
            } else {
                (
                    u16::from(frame[dst_idx]),
                    u16::from(frame[dst_idx + 1]),
                    u16::from(frame[dst_idx + 2]),
                )
            };
            #[allow(clippy::cast_possible_truncation)]
            let out_r = ((sr * sa + dr * inv) / 255) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let out_g = ((sg * sa + dg * inv) / 255) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let out_b = ((sb * sa + db * inv) / 255) as u8;
            if is_bgra {
                frame[dst_idx] = out_b;
                frame[dst_idx + 1] = out_g;
                frame[dst_idx + 2] = out_r;
            } else {
                frame[dst_idx] = out_r;
                frame[dst_idx + 1] = out_g;
                frame[dst_idx + 2] = out_b;
            }
            frame[dst_idx + 3] = 255;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_or_recreate(
    sc: &mut VulkanSwapchain,
    present_tex: &VulkanTexture,
    present_extent: vk::Extent2D,
    present_crop: ImageCrop,
    linear_filter: bool,
    hud_rgba: Option<&[u8]>,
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
    let present_view = present_tex.present_view()?;
    let present_result = if *screenshot_requested {
        sc.present_view_cropped_and_read_back_with_hud(
            present_tex.image(),
            present_view,
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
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
        sc.present_view_cropped_with_hud(
            present_tex.image(),
            present_view,
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
        )
        .map(|_| ())
    };

    if let Err(VulkanError::Vk(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR)) =
        present_result
    {
        sc.recreate(target_w, target_h, vsync_mode, color_space_passthrough)?;
        sc.present_view_cropped_with_hud(
            present_tex.image(),
            present_view,
            present_tex.current_layout(),
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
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
        if let Err(err) = self.present_texture_cropped(texture, crop) {
            static PRESENT_LOG_COUNT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            if PRESENT_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(?err, "VulkanWindow::present failed");
            }
        }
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
    use super::{
        ArrayFingerprint, VulkanCounterEvent, VulkanImageArray, VulkanTextureArray, VulkanWindow,
    };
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
        let counter = VulkanCounterEvent::from_async(
            crate::queries::AsyncCounterSpan::resolved_immediate(42),
        );
        assert!(counter.reserve_for_host_access());
        assert_eq!(
            counter.poll_result(),
            Some(42),
            "poll_result returns the reported value"
        );
        counter.flush();
        assert_eq!(counter.poll_result(), Some(42));

        let unproduced = VulkanCounterEvent::default();
        assert!(!unproduced.reserve_for_host_access());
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

        // Large bindless pools (e.g. 524,288 entries) remain sparse in `snapshot_arc_with_images`.
        let big = VulkanTextureArray::new(524_288, false);
        assert_eq!(big.len(), 524_288);
        big.set_textures(500_000, &[&tex]);
        let (lo1, hi1, _, sparse, live_imgs) = big.snapshot_arc_with_images();
        assert_eq!(sparse.len(), 1);
        assert_eq!(sparse[&500_000].image_view, tex.sampled_view());
        assert_eq!(live_imgs.get(&tex.image()).copied(), Some(1));

        // Re-binding identical handles must be a no-op so descriptor set caches stay hot.
        big.set_textures(500_000, &[&tex]);
        let (lo2, hi2, _, _, _) = big.snapshot_arc_with_images();
        assert_eq!(
            (lo1, hi1),
            (lo2, hi2),
            "identical set_textures must not change the fingerprint"
        );

        // Returning to earlier contents must restore the earlier fingerprint, and
        // another array with equal contents must share it.
        let other = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("other texture");
        big.set_textures(500_000, &[&other]);
        let (lo3, hi3, _, _, _) = big.snapshot_arc_with_images();
        assert_ne!((lo1, hi1), (lo3, hi3));
        big.set_textures(500_000, &[&tex]);
        let twin = VulkanTextureArray::new(524_288, false);
        twin.set_textures(500_000, &[&tex]);
        for arr in [&big, &twin] {
            let (lo, hi, _, _, _) = arr.snapshot_arc_with_images();
            assert_eq!((lo1, hi1), (lo, hi));
        }
    }

    #[test]
    fn array_fingerprint_depends_on_slot_index_and_word_position() {
        let of = |entries: &[(usize, [u64; 5])]| {
            let mut fp = ArrayFingerprint::default();
            for &(idx, words) in entries {
                fp.toggle(idx, words);
            }
            fp
        };
        let (a, b) = ([1, 2, 0, 0, 3], [4, 5, 0, 0, 6]);
        assert!(of(&[(0, a), (1, b)]) == of(&[(1, b), (0, a)]));
        assert!(of(&[(0, a), (1, b)]) != of(&[(0, b), (1, a)]));
        assert!(of(&[(0, a)]) != of(&[(0, [2, 1, 0, 0, 3])]));
        assert!(of(&[(0, a), (0, a)]) == ArrayFingerprint::default());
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

    #[test]
    fn crop_rgba_pixels_extracts_dynamic_resolution_subrect() {
        // 4x4 texture where each pixel encodes (x, y, 0xaa, 0xff).
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for y in 0u8..4 {
            for x in 0u8..4 {
                pixels.extend_from_slice(&[x, y, 0xaa, 0xff]);
            }
        }
        let full_crop = ImageCrop {
            left: 0,
            right: 0,
            top: 0,
            bottom: 0,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 1.0,
            aspect_ratio_y: 1.0,
        };
        // Full-frame (0, 0, 0, 0) preserves entire buffer untouched.
        let (fw, fh, full) = super::crop_rgba_pixels(pixels.clone(), 4, 4, full_crop);
        assert_eq!((fw, fh), (4, 4));
        assert_eq!(full, pixels);

        // Top-left 2x3 DRS sub-rect (like Hollow Knight 1280x720 inside 1920x1080).
        let crop = ImageCrop {
            left: 1,
            top: 1,
            right: 3,
            bottom: 4,
            ..full_crop
        };
        let (cw, ch, sub) = super::crop_rgba_pixels(pixels, 4, 4, crop);
        assert_eq!((cw, ch), (2, 3));
        assert_eq!(sub.len(), 2 * 3 * 4);
        // First pixel should be (x=1, y=1), last pixel should be (x=2, y=3).
        assert_eq!(&sub[0..4], &[1, 1, 0xaa, 0xff]);
        assert_eq!(&sub[20..24], &[2, 3, 0xaa, 0xff]);
    }
}
