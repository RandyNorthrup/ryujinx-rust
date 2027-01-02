// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GL GAL resource types beyond texture/buffer/program/sampler: the bindless
//! arrays and the window. (The performance-counter event lives in
//! [`crate::queries`], next to the query engine that drives it.)
//!
//! All types are `Send + Sync` (they hold only GL names, atomics, and mutex-
//! guarded slot tables), as the GAL traits require.

use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use ryujinx_graphics_gal::{
    AntiAliasing, ImageArray, ImageCrop, ScalingFilter, TextureArray, VSyncMode, Window,
};

use crate::{GlSampler, GlTexture};

/// A bindless image array storing `(texture_id, internal_format)` per slot.
#[derive(Default)]
pub struct GlImageArray {
    slots: Mutex<Vec<Option<(u32, u32)>>>,
    is_buffer: bool,
}

impl GlImageArray {
    /// Allocate an image array with `size` empty slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size.max(0)).unwrap_or(0);
        Self {
            slots: Mutex::new(vec![None; len]),
            is_buffer,
        }
    }

    /// Whether this array holds buffer-backed images (`GL_TEXTURE_BUFFER`).
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Snapshot the bound `(texture_id, internal_format)` entries for draw/dispatch.
    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<Option<(u32, u32)>> {
        self.slots.lock().expect("image array slots").clone()
    }
}

impl ImageArray for GlImageArray {
    type Texture = GlTexture;

    fn set_images(&self, index: i32, images: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let mut slots = self.slots.lock().expect("image array slots");
        let end = start.saturating_add(images.len());
        if end > slots.len() {
            slots.resize(end, None);
        }
        for (i, tex) in images.iter().enumerate() {
            slots[start + i] = Some((tex.id(), tex.internal_format()));
        }
    }

    fn clear_images(&self, indices: &[i32]) {
        let mut slots = self.slots.lock().expect("image array slots");
        for &index in indices {
            if let Some(slot) = usize::try_from(index).ok().and_then(|i| slots.get_mut(i)) {
                *slot = None;
            }
        }
    }
}

/// One slot in a [`GlTextureArray`]: GL texture target, texture name, sampler name.
#[derive(Clone, Copy, Default)]
pub(crate) struct TextureArraySlot {
    pub target: u32,
    pub texture: u32,
    pub sampler: u32,
}

/// A bindless texture+sampler array storing GL texture and sampler names per slot.
#[derive(Default)]
pub struct GlTextureArray {
    slots: Mutex<Vec<TextureArraySlot>>,
    is_buffer: bool,
}

impl GlTextureArray {
    /// Allocate a texture+sampler array with `size` empty slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size.max(0)).unwrap_or(0);
        Self {
            slots: Mutex::new(vec![TextureArraySlot::default(); len]),
            is_buffer,
        }
    }

    /// Whether this array holds buffer textures (`GL_TEXTURE_BUFFER`).
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Snapshot the bound `(target, texture_id, sampler_id)` entries for draw/dispatch.
    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<TextureArraySlot> {
        self.slots.lock().expect("texture array slots").clone()
    }
}

impl TextureArray for GlTextureArray {
    type Texture = GlTexture;
    type Sampler = GlSampler;

    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let mut slots = self.slots.lock().expect("texture array slots");
        let end = start.saturating_add(samplers.len());
        if end > slots.len() {
            slots.resize(end, TextureArraySlot::default());
        }
        for (i, sampler) in samplers.iter().enumerate() {
            slots[start + i].sampler = sampler.id();
        }
    }

    fn set_textures(&self, index: i32, textures: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        let mut slots = self.slots.lock().expect("texture array slots");
        let end = start.saturating_add(textures.len());
        if end > slots.len() {
            slots.resize(end, TextureArraySlot::default());
        }
        for (i, tex) in textures.iter().enumerate() {
            slots[start + i].target = tex.gl_target();
            slots[start + i].texture = tex.id();
        }
    }

    fn clear_textures(&self, indices: &[i32]) {
        let mut slots = self.slots.lock().expect("texture array slots");
        for &index in indices {
            if let Some(slot) = usize::try_from(index).ok().and_then(|i| slots.get_mut(i)) {
                slot.target = 0;
                slot.texture = 0;
            }
        }
    }
}

/// Configurable presentation settings for [`GlWindow`].
#[derive(Clone, Copy)]
struct WindowSettings {
    vsync_mode: VSyncMode,
    anti_aliasing: AntiAliasing,
    scaling_filter: ScalingFilter,
    scaling_filter_level: f32,
    color_space_passthrough: bool,
}

impl Default for WindowSettings {
    fn default() -> Self {
        Self {
            vsync_mode: VSyncMode::Switch,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_filter_level: 1.0,
            color_space_passthrough: false,
        }
    }
}

/// The presentation surface.
///
/// When a non-zero window size is configured via [`Window::set_size`] and the
/// default framebuffer (FBO 0) is complete (i.e. backed by an on-screen
/// surface), [`Window::present`] blits the texture onto FBO 0 respecting
/// [`ImageCrop`] (crop rect, horizontal/vertical flip, aspect-ratio
/// letterboxing) before invoking `swap_buffers`. On surfaceless/headless EGL
/// contexts where FBO 0 has no backing surface, it still counts the frame and
/// invokes `swap_buffers` without provoking GL framebuffer errors.
#[derive(Default)]
pub struct GlWindow {
    presented_frames: AtomicU64,
    width: AtomicI32,
    height: AtomicI32,
    settings: Mutex<WindowSettings>,
}

impl GlWindow {
    /// Number of frames presented so far (diagnostics / test observability).
    #[must_use]
    pub fn presented_frames(&self) -> u64 {
        self.presented_frames.load(Ordering::Acquire)
    }

    /// Current presentation surface dimensions `(width, height)`.
    #[must_use]
    pub fn size(&self) -> (i32, i32) {
        (
            self.width.load(Ordering::Acquire),
            self.height.load(Ordering::Acquire),
        )
    }

    /// Configured `VSync` mode.
    ///
    /// # Panics
    ///
    /// Panics if the internal settings lock is poisoned.
    #[must_use]
    pub fn vsync_mode(&self) -> VSyncMode {
        self.settings.lock().expect("window settings").vsync_mode
    }
}

/// Compute `(src_x0, src_y0, src_x1, src_y1)` and `(dst_x0, dst_y0, dst_x1, dst_y1)`
/// for presenting `tex_w`x`tex_h` into `win_w`x`win_h` with `crop`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn compute_present_rects(
    tex_w: i32,
    tex_h: i32,
    win_w: i32,
    win_h: i32,
    crop: ImageCrop,
) -> ([i32; 4], [i32; 4]) {
    let mut sx0 = if crop.left == 0 && crop.right == 0 {
        0
    } else {
        crop.left
    };
    let mut sx1 = if crop.left == 0 && crop.right == 0 {
        tex_w
    } else {
        crop.right
    };
    let mut sy0 = if crop.top == 0 && crop.bottom == 0 {
        0
    } else {
        crop.top
    };
    let mut sy1 = if crop.top == 0 && crop.bottom == 0 {
        tex_h
    } else {
        crop.bottom
    };

    if crop.flip_x {
        std::mem::swap(&mut sx0, &mut sx1);
    }
    if crop.flip_y {
        std::mem::swap(&mut sy0, &mut sy1);
    }

    if crop.is_stretched || crop.aspect_ratio_x <= 0.0 || crop.aspect_ratio_y <= 0.0 {
        return ([sx0, sy0, sx1, sy1], [0, 0, win_w, win_h]);
    }

    let target_aspect = crop.aspect_ratio_x / crop.aspect_ratio_y;
    let width_f = win_w as f32;
    let height_f = win_h as f32;
    let win_aspect = width_f / height_f.max(1.0);
    let (dst_w, dst_h) = if win_aspect > target_aspect {
        ((height_f * target_aspect).round() as i32, win_h)
    } else {
        (win_w, (width_f / target_aspect).round() as i32)
    };
    let dx0 = (win_w - dst_w) / 2;
    let dy0 = (win_h - dst_h) / 2;
    ([sx0, sy0, sx1, sy1], [dx0, dy0, dx0 + dst_w, dy0 + dst_h])
}

impl Window for GlWindow {
    type Texture = GlTexture;

    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        let (win_w, win_h) = self.size();
        let scaling_filter = self
            .settings
            .lock()
            .expect("window settings")
            .scaling_filter;
        let filter = match scaling_filter {
            ScalingFilter::Nearest => gl::NEAREST,
            _ => gl::LINEAR,
        };
        if win_w > 0 && win_h > 0 && texture.id() != 0 {
            let tex_w = i32::try_from(texture.width_px()).unwrap_or(0);
            let tex_h = i32::try_from(texture.height_px()).unwrap_or(0);
            if tex_w > 0 && tex_h > 0 {
                let (src, dst) = compute_present_rects(tex_w, tex_h, win_w, win_h, crop);
                // SAFETY: a GL context is current on the render thread; we only
                // blit into FBO 0 when FBO 0 is actually framebuffer-complete
                // (a windowed surface, not a surfaceless headless context).
                unsafe {
                    gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
                    if gl::CheckFramebufferStatus(gl::DRAW_FRAMEBUFFER) == gl::FRAMEBUFFER_COMPLETE
                    {
                        gl::Disable(gl::FRAMEBUFFER_SRGB);
                        gl::Disable(gl::SCISSOR_TEST);
                        gl::ColorMask(gl::TRUE, gl::TRUE, gl::TRUE, gl::TRUE);
                        gl::ClearColor(0.0, 0.0, 0.0, 1.0);
                        gl::Clear(gl::COLOR_BUFFER_BIT);

                        let mut read_fbo = 0u32;
                        gl::GenFramebuffers(1, &raw mut read_fbo);
                        gl::BindFramebuffer(gl::READ_FRAMEBUFFER, read_fbo);
                        gl::FramebufferTexture2D(
                            gl::READ_FRAMEBUFFER,
                            gl::COLOR_ATTACHMENT0,
                            gl::TEXTURE_2D,
                            texture.id(),
                            0,
                        );
                        gl::BlitFramebuffer(
                            src[0],
                            src[1],
                            src[2],
                            src[3],
                            dst[0],
                            dst[1],
                            dst[2],
                            dst[3],
                            gl::COLOR_BUFFER_BIT,
                            filter,
                        );
                        gl::BindFramebuffer(gl::READ_FRAMEBUFFER, 0);
                        gl::DeleteFramebuffers(1, &raw const read_fbo);
                        gl::Enable(gl::FRAMEBUFFER_SRGB);
                    }
                }
            }
        }
        self.presented_frames.fetch_add(1, Ordering::AcqRel);
        swap_buffers();
    }

    fn set_size(&self, width: i32, height: i32) {
        self.width.store(width.max(0), Ordering::Release);
        self.height.store(height.max(0), Ordering::Release);
    }

    fn change_vsync_mode(&self, mode: VSyncMode) {
        self.settings.lock().expect("window settings").vsync_mode = mode;
    }

    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing) {
        self.settings.lock().expect("window settings").anti_aliasing = anti_aliasing;
    }

    fn set_scaling_filter(&self, filter_type: ScalingFilter) {
        self.settings
            .lock()
            .expect("window settings")
            .scaling_filter = filter_type;
    }

    fn set_scaling_filter_level(&self, level: f32) {
        self.settings
            .lock()
            .expect("window settings")
            .scaling_filter_level = level;
    }

    fn set_color_space_passthrough(&self, enabled: bool) {
        self.settings
            .lock()
            .expect("window settings")
            .color_space_passthrough = enabled;
    }
}
