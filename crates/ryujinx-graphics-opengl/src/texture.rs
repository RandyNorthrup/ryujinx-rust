// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GL `Texture`: a persistent 2D or buffer texture with real `set_data`/
//! `get_data`, implementing the GAL [`Texture`] trait.
//!
//! Mirrors `VulkanTexture` -- the texture data path the gpu-crate cache drives,
//! here backed by an OpenGL texture object read back through an FBO. Mirrors the
//! texture half of C# `Ryujinx.Graphics.OpenGL.Image.TextureStorage`.

use std::sync::Arc;

use ryujinx_graphics_gal::Texture;

use crate::buffer::GlBufferRegistry;

/// A persistent OpenGL texture (colour, depth/stencil, or buffer texture).
pub struct GlTexture {
    id: u32,
    width: u32,
    height: u32,
    /// Whether this owns `id` (and so deletes it on `Drop`). A view created via
    /// `create_view` shares another texture's `id` and does not own it.
    owns: bool,
    /// The renderer's buffer registry, attached for textures created through the
    /// renderer so `copy_to_buffer` can resolve a buffer handle. `None` for
    /// stand-alone textures.
    buffers: Option<Arc<GlBufferRegistry>>,
    /// The FBO attachment point for this texture (`COLOR_ATTACHMENT0` for colour,
    /// `DEPTH_ATTACHMENT`/`DEPTH_STENCIL_ATTACHMENT`/`STENCIL_ATTACHMENT` for
    /// depth/stencil). Used by the pipeline to bind it as a depth target.
    attachment: u32,
    /// Whether the format carries a depth component.
    has_depth: bool,
    /// Whether the format carries a stencil component.
    has_stencil: bool,
    /// The GL texture target: `TEXTURE_2D` for colour/depth, `TEXTURE_BUFFER`
    /// for a buffer texture (whose texels come from a buffer via `set_storage`).
    target: u32,
    /// Sized GL internal format (used for `glTexImage2D`, `glBindImageTexture`,
    /// and `glTexBufferRange`).
    internal_format: u32,
    /// Unsized pixel-transfer format (`gl::RGBA`, `gl::BGRA`, `gl::RED`, ...).
    upload_format: u32,
    /// Pixel-transfer component type (`gl::UNSIGNED_BYTE`, `gl::FLOAT`, ...).
    upload_type: u32,
    /// Byte stride per texel for CPU upload/download operations.
    bytes_per_pixel: usize,
}

/// GL storage + pixel-transfer parameters for a colour GAL format.
#[derive(Clone, Copy)]
struct ColorGlParams {
    internal_format: u32,
    upload_format: u32,
    upload_type: u32,
    bytes_per_pixel: usize,
}

/// Map a colour GAL [`Format`](ryujinx_graphics_gal::Format) to its GL sized
/// internal format, pixel-transfer format/type, and texel byte size.
#[allow(clippy::too_many_lines)]
const fn color_gl_params(format: ryujinx_graphics_gal::Format) -> ColorGlParams {
    use ryujinx_graphics_gal::Format;
    let (internal_format, upload_format, upload_type, bytes_per_pixel) = match format {
        Format::R8Unorm => (gl::R8, gl::RED, gl::UNSIGNED_BYTE, 1),
        Format::R8Snorm => (gl::R8_SNORM, gl::RED, gl::BYTE, 1),
        Format::R8Uint => (gl::R8UI, gl::RED_INTEGER, gl::UNSIGNED_BYTE, 1),
        Format::R8Sint => (gl::R8I, gl::RED_INTEGER, gl::BYTE, 1),
        Format::R16Float => (gl::R16F, gl::RED, gl::HALF_FLOAT, 2),
        Format::R16Unorm => (gl::R16, gl::RED, gl::UNSIGNED_SHORT, 2),
        Format::R16Snorm => (gl::R16_SNORM, gl::RED, gl::SHORT, 2),
        Format::R16Uint => (gl::R16UI, gl::RED_INTEGER, gl::UNSIGNED_SHORT, 2),
        Format::R16Sint => (gl::R16I, gl::RED_INTEGER, gl::SHORT, 2),
        Format::R32Float => (gl::R32F, gl::RED, gl::FLOAT, 4),
        Format::R32Uint => (gl::R32UI, gl::RED_INTEGER, gl::UNSIGNED_INT, 4),
        Format::R32Sint => (gl::R32I, gl::RED_INTEGER, gl::INT, 4),
        Format::R8G8Unorm => (gl::RG8, gl::RG, gl::UNSIGNED_BYTE, 2),
        Format::R8G8Snorm => (gl::RG8_SNORM, gl::RG, gl::BYTE, 2),
        Format::R8G8Uint => (gl::RG8UI, gl::RG_INTEGER, gl::UNSIGNED_BYTE, 2),
        Format::R8G8Sint => (gl::RG8I, gl::RG_INTEGER, gl::BYTE, 2),
        Format::R16G16Float => (gl::RG16F, gl::RG, gl::HALF_FLOAT, 4),
        Format::R16G16Unorm => (gl::RG16, gl::RG, gl::UNSIGNED_SHORT, 4),
        Format::R16G16Snorm => (gl::RG16_SNORM, gl::RG, gl::SHORT, 4),
        Format::R16G16Uint => (gl::RG16UI, gl::RG_INTEGER, gl::UNSIGNED_SHORT, 4),
        Format::R16G16Sint => (gl::RG16I, gl::RG_INTEGER, gl::SHORT, 4),
        Format::R32G32Float => (gl::RG32F, gl::RG, gl::FLOAT, 8),
        Format::R32G32Uint => (gl::RG32UI, gl::RG_INTEGER, gl::UNSIGNED_INT, 8),
        Format::R32G32Sint => (gl::RG32I, gl::RG_INTEGER, gl::INT, 8),
        Format::R8G8B8Unorm => (gl::RGB8, gl::RGB, gl::UNSIGNED_BYTE, 3),
        Format::R8G8B8Snorm => (gl::RGB8_SNORM, gl::RGB, gl::BYTE, 3),
        Format::R8G8B8Uint => (gl::RGB8UI, gl::RGB_INTEGER, gl::UNSIGNED_BYTE, 3),
        Format::R8G8B8Sint => (gl::RGB8I, gl::RGB_INTEGER, gl::BYTE, 3),
        Format::R16G16B16Float => (gl::RGB16F, gl::RGB, gl::HALF_FLOAT, 6),
        Format::R16G16B16Unorm => (gl::RGB16, gl::RGB, gl::UNSIGNED_SHORT, 6),
        Format::R16G16B16Snorm => (gl::RGB16_SNORM, gl::RGB, gl::SHORT, 6),
        Format::R16G16B16Uint => (gl::RGB16UI, gl::RGB_INTEGER, gl::UNSIGNED_SHORT, 6),
        Format::R16G16B16Sint => (gl::RGB16I, gl::RGB_INTEGER, gl::SHORT, 6),
        Format::R32G32B32Float => (gl::RGB32F, gl::RGB, gl::FLOAT, 12),
        Format::R32G32B32Uint => (gl::RGB32UI, gl::RGB_INTEGER, gl::UNSIGNED_INT, 12),
        Format::R32G32B32Sint => (gl::RGB32I, gl::RGB_INTEGER, gl::INT, 12),
        Format::R8G8B8A8Snorm => (gl::RGBA8_SNORM, gl::RGBA, gl::BYTE, 4),
        Format::R8G8B8A8Uint => (gl::RGBA8UI, gl::RGBA_INTEGER, gl::UNSIGNED_BYTE, 4),
        Format::R8G8B8A8Sint => (gl::RGBA8I, gl::RGBA_INTEGER, gl::BYTE, 4),
        Format::R8G8B8A8Srgb => (gl::SRGB8_ALPHA8, gl::RGBA, gl::UNSIGNED_BYTE, 4),
        Format::B8G8R8A8Unorm => (gl::RGBA8, gl::BGRA, gl::UNSIGNED_BYTE, 4),
        Format::B8G8R8A8Srgb => (gl::SRGB8_ALPHA8, gl::BGRA, gl::UNSIGNED_BYTE, 4),
        Format::R16G16B16A16Float => (gl::RGBA16F, gl::RGBA, gl::HALF_FLOAT, 8),
        Format::R16G16B16A16Unorm => (gl::RGBA16, gl::RGBA, gl::UNSIGNED_SHORT, 8),
        Format::R16G16B16A16Snorm => (gl::RGBA16_SNORM, gl::RGBA, gl::SHORT, 8),
        Format::R16G16B16A16Uint => (gl::RGBA16UI, gl::RGBA_INTEGER, gl::UNSIGNED_SHORT, 8),
        Format::R16G16B16A16Sint => (gl::RGBA16I, gl::RGBA_INTEGER, gl::SHORT, 8),
        Format::R32G32B32A32Float => (gl::RGBA32F, gl::RGBA, gl::FLOAT, 16),
        Format::R32G32B32A32Uint => (gl::RGBA32UI, gl::RGBA_INTEGER, gl::UNSIGNED_INT, 16),
        Format::R32G32B32A32Sint => (gl::RGBA32I, gl::RGBA_INTEGER, gl::INT, 16),
        Format::R10G10B10A2Unorm => (gl::RGB10_A2, gl::RGBA, gl::UNSIGNED_INT_2_10_10_10_REV, 4),
        Format::B10G10R10A2Unorm => (gl::RGB10_A2, gl::BGRA, gl::UNSIGNED_INT_2_10_10_10_REV, 4),
        Format::R10G10B10A2Uint => (
            gl::RGB10_A2UI,
            gl::RGBA_INTEGER,
            gl::UNSIGNED_INT_2_10_10_10_REV,
            4,
        ),
        Format::R11G11B10Float => (
            gl::R11F_G11F_B10F,
            gl::RGB,
            gl::UNSIGNED_INT_10F_11F_11F_REV,
            4,
        ),
        Format::R9G9B9E5Float => (gl::RGB9_E5, gl::RGB, gl::UNSIGNED_INT_5_9_9_9_REV, 4),
        Format::R4G4B4A4Unorm => (gl::RGBA4, gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4_REV, 2),
        Format::R5G5B5A1Unorm | Format::R5G5B5X1Unorm => {
            (gl::RGB5_A1, gl::RGBA, gl::UNSIGNED_SHORT_1_5_5_5_REV, 2)
        }
        Format::B5G5R5A1Unorm => (gl::RGB5_A1, gl::BGRA, gl::UNSIGNED_SHORT_1_5_5_5_REV, 2),
        Format::R5G6B5Unorm => (gl::RGB565, gl::RGB, gl::UNSIGNED_SHORT_5_6_5, 2),
        Format::B5G6R5Unorm => (gl::RGB565, gl::RGB, gl::UNSIGNED_SHORT_5_6_5_REV, 2),
        // R8G8B8A8Unorm and any unsupported/compressed fallback.
        _ => (gl::RGBA8, gl::RGBA, gl::UNSIGNED_BYTE, 4),
    };
    ColorGlParams {
        internal_format,
        upload_format,
        upload_type,
        bytes_per_pixel,
    }
}

/// Map a GAL [`Format`](ryujinx_graphics_gal::Format) to the sized GL internal
/// format valid for a texture buffer (`R`/`RG`/`RGBA` 8/16/32-bit). 3-component
/// and other formats are not legal buffer-texture formats; they fall back to
/// `RGBA8`.
const fn texel_gl_format(format: ryujinx_graphics_gal::Format) -> u32 {
    use ryujinx_graphics_gal::Format;
    match format {
        Format::R8Unorm => gl::R8,
        Format::R8Snorm => gl::R8_SNORM,
        Format::R8Uint => gl::R8UI,
        Format::R8Sint => gl::R8I,
        Format::R16Float => gl::R16F,
        Format::R16Unorm => gl::R16,
        Format::R16Snorm => gl::R16_SNORM,
        Format::R16Uint => gl::R16UI,
        Format::R16Sint => gl::R16I,
        Format::R32Float => gl::R32F,
        Format::R32Uint => gl::R32UI,
        Format::R32Sint => gl::R32I,
        Format::R8G8Unorm => gl::RG8,
        Format::R8G8Snorm => gl::RG8_SNORM,
        Format::R8G8Uint => gl::RG8UI,
        Format::R8G8Sint => gl::RG8I,
        Format::R16G16Float => gl::RG16F,
        Format::R16G16Unorm => gl::RG16,
        Format::R16G16Snorm => gl::RG16_SNORM,
        Format::R16G16Uint => gl::RG16UI,
        Format::R16G16Sint => gl::RG16I,
        Format::R32G32Float => gl::RG32F,
        Format::R32G32Uint => gl::RG32UI,
        Format::R32G32Sint => gl::RG32I,
        Format::R8G8B8A8Snorm => gl::RGBA8_SNORM,
        Format::R8G8B8A8Uint => gl::RGBA8UI,
        Format::R8G8B8A8Sint => gl::RGBA8I,
        Format::R16G16B16A16Float => gl::RGBA16F,
        Format::R16G16B16A16Unorm => gl::RGBA16,
        Format::R16G16B16A16Snorm => gl::RGBA16_SNORM,
        Format::R16G16B16A16Uint => gl::RGBA16UI,
        Format::R16G16B16A16Sint => gl::RGBA16I,
        Format::R32G32B32A32Float => gl::RGBA32F,
        Format::R32G32B32A32Uint => gl::RGBA32UI,
        Format::R32G32B32A32Sint => gl::RGBA32I,
        // R8G8B8A8Unorm and any non-buffer-legal format.
        _ => gl::RGBA8,
    }
}

/// GL storage + attachment parameters for a GAL depth/stencil format.
struct DepthGlParams {
    internal_format: u32,
    upload_format: u32,
    upload_type: u32,
    attachment: u32,
    bytes_per_pixel: usize,
    has_depth: bool,
    has_stencil: bool,
}

/// Map a GAL depth/stencil [`Format`](ryujinx_graphics_gal::Format) to its GL
/// storage + attachment parameters. Non-depth formats fall back to depth32f.
const fn depth_gl_params(format: ryujinx_graphics_gal::Format) -> DepthGlParams {
    use ryujinx_graphics_gal::Format;
    let (
        internal_format,
        upload_format,
        upload_type,
        attachment,
        bytes_per_pixel,
        has_depth,
        has_stencil,
    ) = match format {
        Format::D16Unorm => (
            gl::DEPTH_COMPONENT16,
            gl::DEPTH_COMPONENT,
            gl::UNSIGNED_SHORT,
            gl::DEPTH_ATTACHMENT,
            2,
            true,
            false,
        ),
        Format::X8UintD24Unorm => (
            gl::DEPTH_COMPONENT24,
            gl::DEPTH_COMPONENT,
            gl::UNSIGNED_INT,
            gl::DEPTH_ATTACHMENT,
            4,
            true,
            false,
        ),
        Format::D24UnormS8Uint | Format::S8UintD24Unorm => (
            gl::DEPTH24_STENCIL8,
            gl::DEPTH_STENCIL,
            gl::UNSIGNED_INT_24_8,
            gl::DEPTH_STENCIL_ATTACHMENT,
            4,
            true,
            true,
        ),
        Format::D32FloatS8Uint => (
            gl::DEPTH32F_STENCIL8,
            gl::DEPTH_STENCIL,
            gl::FLOAT_32_UNSIGNED_INT_24_8_REV,
            gl::DEPTH_STENCIL_ATTACHMENT,
            8,
            true,
            true,
        ),
        Format::S8Uint => (
            gl::STENCIL_INDEX8,
            gl::STENCIL_INDEX,
            gl::UNSIGNED_BYTE,
            gl::STENCIL_ATTACHMENT,
            1,
            false,
            true,
        ),
        // D32Float and any other depth format.
        _ => (
            gl::DEPTH_COMPONENT32F,
            gl::DEPTH_COMPONENT,
            gl::FLOAT,
            gl::DEPTH_ATTACHMENT,
            4,
            true,
            false,
        ),
    };
    DepthGlParams {
        internal_format,
        upload_format,
        upload_type,
        attachment,
        bytes_per_pixel,
        has_depth,
        has_stencil,
    }
}

impl GlTexture {
    /// Create a `width`x`height` `RGBA8` texture (undefined contents).
    ///
    /// # Panics
    ///
    /// Panics if `width`/`height` are zero (a render target must be sized).
    ///
    /// # Safety note
    ///
    /// A GL context must be current (guaranteed by the owning renderer/context).
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self::new_color(width, height, ryujinx_graphics_gal::Format::R8G8B8A8Unorm)
    }

    /// Create a `width`x`height` colour 2D texture for the GAL `format`.
    ///
    /// # Panics
    ///
    /// Panics if `width`/`height` are zero (a render target must be sized).
    #[must_use]
    pub fn new_color(width: u32, height: u32, format: ryujinx_graphics_gal::Format) -> Self {
        assert!(width > 0 && height > 0, "texture must be non-empty");
        let p = color_gl_params(format);
        let nearest = i32::try_from(gl::NEAREST).unwrap_or(0);
        let clamp = i32::try_from(gl::CLAMP_TO_EDGE).unwrap_or(0);
        let mut id = 0u32;
        // SAFETY: a GL context is current; `id` receives one texture name.
        unsafe {
            gl::GenTextures(1, &raw mut id);
            gl::BindTexture(gl::TEXTURE_2D, id);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, nearest);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, nearest);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, clamp);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, clamp);
            gl::TexImage2D(
                gl::TEXTURE_2D,
                0,
                i32::try_from(p.internal_format).unwrap_or(0),
                i32::try_from(width).unwrap_or(0),
                i32::try_from(height).unwrap_or(0),
                0,
                p.upload_format,
                p.upload_type,
                std::ptr::null(),
            );
        }
        Self {
            id,
            width,
            height,
            owns: true,
            buffers: None,
            attachment: gl::COLOR_ATTACHMENT0,
            has_depth: false,
            has_stencil: false,
            target: gl::TEXTURE_2D,
            internal_format: p.internal_format,
            upload_format: p.upload_format,
            upload_type: p.upload_type,
            bytes_per_pixel: p.bytes_per_pixel,
        }
    }

    /// Create a buffer texture (`GL_TEXTURE_BUFFER`) for the GAL `format`. Its
    /// texels are not stored yet -- [`Texture::set_storage`] points it at a
    /// buffer's data. Sampled in shaders as a `samplerBuffer` via `texelFetch`.
    #[must_use]
    pub fn new_buffer(format: ryujinx_graphics_gal::Format) -> Self {
        let mut id = 0u32;
        // SAFETY: a GL context is current; `id` receives one texture name.
        unsafe {
            gl::GenTextures(1, &raw mut id);
        }
        let internal_format = texel_gl_format(format);
        Self {
            id,
            width: 0,
            height: 0,
            owns: true,
            buffers: None,
            attachment: gl::COLOR_ATTACHMENT0,
            has_depth: false,
            has_stencil: false,
            target: gl::TEXTURE_BUFFER,
            internal_format,
            upload_format: gl::RGBA,
            upload_type: gl::UNSIGNED_BYTE,
            bytes_per_pixel: 4,
        }
    }

    /// Create a `width`x`height` depth/stencil texture for the GAL depth
    /// `format` (undefined contents), usable as an FBO depth attachment.
    ///
    /// # Panics
    ///
    /// Panics if `width`/`height` are zero (a render target must be sized).
    #[must_use]
    pub fn new_depth(width: u32, height: u32, format: ryujinx_graphics_gal::Format) -> Self {
        assert!(width > 0 && height > 0, "texture must be non-empty");
        let p = depth_gl_params(format);
        let mut id = 0u32;
        // SAFETY: a GL context is current; `id` receives one texture name.
        unsafe {
            gl::GenTextures(1, &raw mut id);
            gl::BindTexture(gl::TEXTURE_2D, id);
            gl::TexParameteri(
                gl::TEXTURE_2D,
                gl::TEXTURE_MIN_FILTER,
                i32::try_from(gl::NEAREST).unwrap_or(0),
            );
            gl::TexParameteri(
                gl::TEXTURE_2D,
                gl::TEXTURE_MAG_FILTER,
                i32::try_from(gl::NEAREST).unwrap_or(0),
            );
            gl::TexImage2D(
                gl::TEXTURE_2D,
                0,
                i32::try_from(p.internal_format).unwrap_or(0),
                i32::try_from(width).unwrap_or(0),
                i32::try_from(height).unwrap_or(0),
                0,
                p.upload_format,
                p.upload_type,
                std::ptr::null(),
            );
        }
        Self {
            id,
            width,
            height,
            owns: true,
            buffers: None,
            attachment: p.attachment,
            has_depth: p.has_depth,
            has_stencil: p.has_stencil,
            target: gl::TEXTURE_2D,
            internal_format: p.internal_format,
            upload_format: p.upload_format,
            upload_type: p.upload_type,
            bytes_per_pixel: p.bytes_per_pixel,
        }
    }

    /// Attach the renderer's buffer registry (so `copy_to_buffer` can resolve
    /// buffer handles). Used by `GlRenderer::create_texture`.
    #[must_use]
    pub(crate) fn with_buffer_registry(mut self, buffers: Arc<GlBufferRegistry>) -> Self {
        self.buffers = Some(buffers);
        self
    }

    /// The underlying GL texture name (used as a render target / bound texture).
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// The sized GL internal format (e.g. `GL_RGBA8`, `GL_RGBA32F`, `GL_R32UI`).
    #[must_use]
    pub const fn internal_format(&self) -> u32 {
        self.internal_format
    }

    /// The FBO attachment point for this texture (`COLOR_ATTACHMENT0`, or a
    /// depth/stencil attachment).
    #[must_use]
    pub(crate) const fn attachment(&self) -> u32 {
        self.attachment
    }

    /// The GL texture target (`TEXTURE_2D`, or `TEXTURE_BUFFER` for a buffer
    /// texture). Used by the pipeline to bind it for sampling.
    #[must_use]
    pub(crate) const fn gl_target(&self) -> u32 {
        self.target
    }

    /// Whether the format carries a depth component.
    #[must_use]
    pub(crate) const fn has_depth(&self) -> bool {
        self.has_depth
    }

    /// Whether the format carries a stencil component.
    #[must_use]
    pub(crate) const fn has_stencil(&self) -> bool {
        self.has_stencil
    }

    /// Texture width in texels.
    #[must_use]
    pub const fn width_px(&self) -> u32 {
        self.width
    }

    /// Texture height in texels.
    #[must_use]
    pub const fn height_px(&self) -> u32 {
        self.height
    }

    /// Upload row-major texel bytes matching this texture's format into the GPU
    /// texture. The fallible core of GAL `Texture::set_data`.
    pub fn upload(&self, pixels: &[u8]) {
        if self.target != gl::TEXTURE_2D {
            return;
        }
        let expected = self.width as usize * self.height as usize * self.bytes_per_pixel;
        if pixels.len() < expected {
            return;
        }
        // SAFETY: a GL context is current; `pixels` covers the full image.
        unsafe {
            gl::BindTexture(gl::TEXTURE_2D, self.id);
            gl::PixelStorei(gl::UNPACK_ALIGNMENT, 1);
            gl::TexSubImage2D(
                gl::TEXTURE_2D,
                0,
                0,
                0,
                i32::try_from(self.width).unwrap_or(0),
                i32::try_from(self.height).unwrap_or(0),
                self.upload_format,
                self.upload_type,
                pixels.as_ptr().cast(),
            );
        }
    }

    /// Download the texture's texels (row-major, in the texture's format) via a
    /// temporary FBO. The core of GAL `Texture::get_data`.
    #[must_use]
    pub fn download(&self) -> Vec<u8> {
        if self.target != gl::TEXTURE_2D {
            return Vec::new();
        }
        let byte_len = self.width as usize * self.height as usize * self.bytes_per_pixel;
        let mut out = vec![0u8; byte_len];
        // SAFETY: a GL context is current; FBO created/deleted here; `out` is
        // sized to the image.
        unsafe {
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(gl::FRAMEBUFFER, self.attachment, gl::TEXTURE_2D, self.id, 0);
            if self.has_depth || self.has_stencil {
                gl::DrawBuffer(gl::NONE);
                gl::ReadBuffer(gl::NONE);
            }
            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                i32::try_from(self.width).unwrap_or(0),
                i32::try_from(self.height).unwrap_or(0),
                self.upload_format,
                self.upload_type,
                out.as_mut_ptr().cast(),
            );
            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
        }
        out
    }
}

#[cfg(test)]
impl GlTexture {
    /// Non-owning fake texture handle for headless state-tracking unit tests.
    pub(crate) const fn non_owning_for_test(id: u32, target: u32, internal_format: u32) -> Self {
        Self {
            id,
            width: 1,
            height: 1,
            owns: false,
            buffers: None,
            attachment: gl::COLOR_ATTACHMENT0,
            has_depth: false,
            has_stencil: false,
            target,
            internal_format,
            upload_format: gl::RGBA,
            upload_type: gl::UNSIGNED_BYTE,
            bytes_per_pixel: 4,
        }
    }
}

impl Drop for GlTexture {
    fn drop(&mut self) {
        // A non-owning view shares another texture's `id`; only the owner deletes.
        if !self.owns {
            return;
        }
        // SAFETY: `id` was created by `new`; a context is current. Deleting 0 is
        // a no-op, so this is safe even if creation failed.
        unsafe { gl::DeleteTextures(1, &raw const self.id) };
    }
}

/// GAL `Texture` for `GlTexture`. The infallible trait methods delegate to the
/// `upload`/`download` core; copies/views/sub-regions arrive with the blit work.
impl Texture for GlTexture {
    fn width(&self) -> i32 {
        i32::try_from(self.width).unwrap_or(i32::MAX)
    }

    fn height(&self) -> i32 {
        i32::try_from(self.height).unwrap_or(i32::MAX)
    }

    fn get_data(&self) -> Vec<u8> {
        self.download()
    }

    fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8> {
        debug_assert!(layer == 0 && level == 0, "GlTexture is single layer/level");
        self.download()
    }

    fn set_data(&self, data: Vec<u8>) {
        self.upload(&data);
    }

    fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32) {
        debug_assert!(layer == 0 && level == 0, "GlTexture is single layer/level");
        self.upload(&data);
    }

    fn release(&self) {
        // Backing resources are freed in `Drop`.
    }

    fn copy_to(&self, dest: &Self, _first_layer: i32, _first_level: i32) {
        // `GlTexture` is single-layer/level; copy the base subresource.
        let width = i32::try_from(self.width.min(dest.width)).unwrap_or(0);
        let height = i32::try_from(self.height.min(dest.height)).unwrap_or(0);
        // SAFETY: a GL context is current; both names are valid 2D textures.
        unsafe {
            gl::CopyImageSubData(
                self.id,
                gl::TEXTURE_2D,
                0,
                0,
                0,
                0,
                dest.id,
                gl::TEXTURE_2D,
                0,
                0,
                0,
                0,
                width,
                height,
                1,
            );
        }
    }

    fn copy_to_layer(
        &self,
        dest: &Self,
        _src_layer: i32,
        _dst_layer: i32,
        _src_level: i32,
        _dst_level: i32,
    ) {
        // Single-layer/level: the base subresource is the only one to copy.
        self.copy_to(dest, 0, 0);
    }

    fn copy_to_region(
        &self,
        dest: &Self,
        src_region: ryujinx_graphics_gal::types::Extents2D,
        dst_region: ryujinx_graphics_gal::types::Extents2D,
        linear_filter: bool,
    ) {
        let filter = if linear_filter {
            gl::LINEAR
        } else {
            gl::NEAREST
        };
        // SAFETY: a GL context is current; FBOs are created and deleted here, and
        // each texture is a valid 2D colour attachment.
        unsafe {
            let mut fbos = [0u32; 2];
            gl::GenFramebuffers(2, fbos.as_mut_ptr());
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, fbos[0]);
            gl::FramebufferTexture2D(
                gl::READ_FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                self.id,
                0,
            );
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, fbos[1]);
            gl::FramebufferTexture2D(
                gl::DRAW_FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                dest.id,
                0,
            );
            gl::BlitFramebuffer(
                src_region.x1,
                src_region.y1,
                src_region.x2,
                src_region.y2,
                dst_region.x1,
                dst_region.y1,
                dst_region.x2,
                dst_region.y2,
                gl::COLOR_BUFFER_BIT,
                filter,
            );
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, 0);
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(2, fbos.as_ptr());
        }
    }

    fn copy_to_buffer(
        &self,
        range: ryujinx_graphics_gal::BufferRange,
        _layer: i32,
        _level: i32,
        _stride: i32,
    ) {
        if self.target != gl::TEXTURE_2D {
            return;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return;
        };
        let Some(buffer) = registry.gl_id(range.handle) else {
            return;
        };
        let width = i32::try_from(self.width).unwrap_or(0);
        let height = i32::try_from(self.height).unwrap_or(0);
        let offset = usize::try_from(range.offset).unwrap_or(0) as *mut std::ffi::c_void;
        // SAFETY: a GL context is current; the FBO is created/deleted here and
        // `glReadPixels` writes into the bound pixel-pack buffer at `offset`.
        unsafe {
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::READ_FRAMEBUFFER,
                self.attachment,
                gl::TEXTURE_2D,
                self.id,
                0,
            );
            if self.has_depth || self.has_stencil {
                gl::ReadBuffer(gl::NONE);
            }
            gl::BindBuffer(gl::PIXEL_PACK_BUFFER, buffer);
            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                width,
                height,
                self.upload_format,
                self.upload_type,
                offset,
            );
            gl::BindBuffer(gl::PIXEL_PACK_BUFFER, 0);
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
        }
    }

    fn create_view(
        &self,
        info: ryujinx_graphics_gal::TextureCreateInfo,
        _first_layer: i32,
        _first_level: i32,
    ) -> Self {
        // A non-owning view sharing the parent's texture name (`owns: false`, so
        // Drop does not delete it). Retains the underlying storage's format
        // parameters while updating the view dimensions from `info`.
        Self {
            id: self.id,
            width: u32::try_from(info.width).unwrap_or(self.width).max(1),
            height: u32::try_from(info.height).unwrap_or(self.height).max(1),
            owns: false,
            buffers: self.buffers.clone(),
            attachment: self.attachment,
            has_depth: self.has_depth,
            has_stencil: self.has_stencil,
            target: self.target,
            internal_format: self.internal_format,
            upload_format: self.upload_format,
            upload_type: self.upload_type,
            bytes_per_pixel: self.bytes_per_pixel,
        }
    }

    fn set_data_region(
        &self,
        data: Vec<u8>,
        _layer: i32,
        _level: i32,
        region: ryujinx_graphics_gal::types::Rectangle<i32>,
    ) {
        if self.target != gl::TEXTURE_2D {
            return;
        }
        let (w, h) = (region.width.max(0), region.height.max(0));
        let expected = usize::try_from(w)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(h).unwrap_or(0))
            .saturating_mul(self.bytes_per_pixel);
        if w == 0 || h == 0 || data.len() < expected {
            return;
        }
        // SAFETY: a GL context is current; `data` covers the `w`x`h` sub-rect.
        unsafe {
            gl::BindTexture(gl::TEXTURE_2D, self.id);
            gl::PixelStorei(gl::UNPACK_ALIGNMENT, 1);
            gl::TexSubImage2D(
                gl::TEXTURE_2D,
                0,
                region.x,
                region.y,
                w,
                h,
                self.upload_format,
                self.upload_type,
                data.as_ptr().cast(),
            );
        }
    }

    fn set_storage(&self, buffer: ryujinx_graphics_gal::BufferRange) {
        // Point this buffer texture's texels at a range of a GL buffer. Only
        // valid on a `TEXTURE_BUFFER` texture (created via `new_buffer`).
        if self.target != gl::TEXTURE_BUFFER {
            return;
        }
        let Some(registry) = self.buffers.as_ref() else {
            return;
        };
        let Some(buffer_id) = registry.gl_id(buffer.handle) else {
            return;
        };
        let offset = isize::try_from(buffer.offset).unwrap_or(0);
        let size = isize::try_from(buffer.size).unwrap_or(0);
        // SAFETY: a GL context is current; `self.id` is a `TEXTURE_BUFFER`
        // texture, `buffer_id` is a live buffer, and `offset`/`size` lie within
        // it (the caller resolved the range from the buffer cache).
        unsafe {
            gl::BindTexture(gl::TEXTURE_BUFFER, self.id);
            gl::TexBufferRange(
                gl::TEXTURE_BUFFER,
                self.internal_format,
                buffer_id,
                offset,
                size,
            );
            gl::BindTexture(gl::TEXTURE_BUFFER, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GlTexture;
    use crate::context::GlContext;
    use ryujinx_graphics_gal::Texture;

    #[test]
    fn gl_texture_set_get_round_trips() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let texture = GlTexture::new(4, 4);
        assert_eq!(texture.width(), 4);
        assert_eq!(texture.height(), 4);

        let pixels: Vec<u8> = (0..4 * 4 * 4)
            .map(|i| u8::try_from(i % 256).unwrap())
            .collect();
        texture.set_data(pixels.clone());
        assert_eq!(
            texture.get_data(),
            pixels,
            "GAL set_data/get_data round-trips"
        );
    }

    #[test]
    fn gl_copy_to_and_set_data_region() {
        use ryujinx_graphics_gal::types::Rectangle;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };

        // copy_to (glCopyImageSubData) duplicates an image.
        let src = GlTexture::new(8, 8);
        let dst = GlTexture::new(8, 8);
        let pixels: Vec<u8> = (0..8 * 8 * 4)
            .map(|i| u8::try_from(i * 5 % 251).unwrap())
            .collect();
        src.upload(&pixels);
        src.copy_to(&dst, 0, 0);
        assert_eq!(dst.download(), pixels, "copy_to duplicates the image");

        // set_data_region uploads a 2x2 patch at (1, 1).
        let tex = GlTexture::new(8, 8);
        tex.upload(&vec![0u8; 8 * 8 * 4]);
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
        let out = tex.download();
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 8 + x) * 4;
            [out[i], out[i + 1], out[i + 2], out[i + 3]]
        };
        assert_eq!(px(1, 1), [255, 0, 0, 255], "patch landed");
        assert_eq!(px(0, 0), [0, 0, 0, 0], "outside the patch stays zero");
    }

    #[test]
    fn gl_copy_to_buffer_writes_into_a_registry_buffer() {
        use crate::buffer::GlBufferRegistry;
        use ryujinx_graphics_gal::BufferRange;
        use std::sync::Arc;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let registry = Arc::new(GlBufferRegistry::default());
        let tex = GlTexture::new(4, 4).with_buffer_registry(Arc::clone(&registry));
        let pixels: Vec<u8> = (0..4 * 4 * 4)
            .map(|i| u8::try_from(i * 9 % 241).unwrap())
            .collect();
        tex.upload(&pixels);

        let handle = registry.create(4 * 4 * 4);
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
        registry.clear();
    }
}
