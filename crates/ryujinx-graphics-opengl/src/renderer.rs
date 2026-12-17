// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The OpenGL GAL backend: `GlRenderer` implements [`BackendRenderer`].
//!
//! `GlRenderer` owns the (thread-affine, `!Send`) [`GlContext`], so it
//! implements `BackendRenderer` (which has no `Send + Sync` bound) rather than
//! `Renderer` directly. To be used as a `Send + Sync` GAL `Renderer`, wrap it in
//! [`ryujinx_graphics_gal::multithreading::ThreadedRenderer`], which constructs
//! and drives it on a dedicated render thread. Mirrors `VulkanRenderer`.

#![allow(clippy::wildcard_imports)] // The GAL Renderer trait references many types.

use std::sync::Arc;

use ryujinx_graphics_gal::*;

use crate::buffer::GlBufferRegistry;
use crate::context::GlContext;
use crate::pipeline::GlPipeline;
use crate::queries::Counters;
use crate::resources::{GlImageArray, GlTextureArray, GlWindow};
use crate::{GlCounterEvent, GlProgram, GlSampler, GlTexture, OpenGlError};

/// The OpenGL backend (a `BackendRenderer`; wrap in `ThreadedRenderer` to use).
pub struct GlRenderer {
    // The context keeps the GL context current for this renderer's thread; it is
    // never touched directly (GL calls use the ambient current context).
    context: GlContext,
    pipeline: GlPipeline,
    window: GlWindow,
    buffers: Arc<GlBufferRegistry>,
    /// GPU performance-counter queries (occlusion / primitives generated / TFE).
    counters: Counters,
}

impl GlRenderer {
    /// Bring up a headless GL context and the backend over it.
    ///
    /// # Errors
    ///
    /// Returns [`OpenGlError`] if the context cannot be created.
    pub fn new() -> Result<Self, OpenGlError> {
        // Bring up the context first so it is current; `Counters::new` then
        // allocates its GL query objects against it.
        let context = GlContext::new()?;
        let buffers = Arc::new(GlBufferRegistry::default());
        let counters = Counters::new();
        Ok(Self {
            context,
            pipeline: GlPipeline::new(Arc::clone(&buffers)),
            window: GlWindow::default(),
            buffers,
            counters,
        })
    }

    /// The GL renderer string (diagnostics).
    #[must_use]
    pub fn renderer_name(&self) -> &str {
        self.context.renderer()
    }
}

impl BackendRenderer for GlRenderer {
    type Texture = GlTexture;
    type Sampler = GlSampler;
    type Program = GlProgram;
    type CounterEvent = GlCounterEvent;
    type ImageArray = GlImageArray;
    type TextureArray = GlTextureArray;
    type Window = GlWindow;
    type Pipeline = GlPipeline;
    type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

    fn prefer_threading(&self) -> bool {
        // GL is thread-affine, so it always runs behind the threaded command
        // stream.
        true
    }

    fn pipeline(&self) -> &Self::Pipeline {
        &self.pipeline
    }

    fn window(&self) -> &Self::Window {
        &self.window
    }

    fn program_count(&self) -> u32 {
        0
    }

    fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}

    fn background_context_action(
        &self,
        action: Box<dyn FnOnce() + Send>,
        _always_background: bool,
    ) {
        action();
    }

    // -- Resource creation --

    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let texture = if info.target == Target::TextureBuffer {
            GlTexture::new_buffer(info.format)
        } else {
            let width = u32::try_from(info.width).unwrap_or(1).max(1);
            let height = u32::try_from(info.height).unwrap_or(1).max(1);
            if info.format.is_depth_or_stencil() {
                GlTexture::new_depth(width, height, info.format)
            } else {
                GlTexture::new_color(width, height, info.format)
            }
        };
        texture.with_buffer_registry(Arc::clone(&self.buffers))
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        GlSampler::new(&info)
    }

    fn create_program(&self, shaders: &[ShaderSource], _info: ShaderInfo) -> Self::Program {
        GlProgram::new(shaders)
    }

    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
        GlImageArray::new(size, is_buffer)
    }

    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
        GlTextureArray::new(size, is_buffer)
    }

    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent {
        self.counters
            .report(counter_type, f64::from(divisor), host_reserved)
    }

    // -- Capabilities / info --

    #[allow(clippy::field_reassign_with_default)] // Capabilities has ~70 fields.
    fn get_capabilities(&self) -> Capabilities {
        let get_i = |pname: u32, fallback: i32| -> i32 {
            let mut val = fallback;
            // SAFETY: a GL context is current on the renderer's thread.
            unsafe { gl::GetIntegerv(pname, &raw mut val) };
            val
        };
        let mut caps = Capabilities::default(); // api defaults to OpenGl
        self.context.renderer().clone_into(&mut caps.vendor_name);
        caps.supports_bgra_format = true;
        caps.supports_separate_sampler = true;
        caps.supports_geometry_shader = true;
        caps.supports_transform_feedback = true;
        caps.supports_indirect_parameters = true;
        caps.supports_depth_clip_control = gl::ClipControl::is_loaded();
        caps.supports_sparse_buffer = false;
        caps.maximum_uniform_buffers_per_stage =
            u32::try_from(get_i(gl::MAX_FRAGMENT_UNIFORM_BLOCKS, 14).max(1)).unwrap_or(14);
        caps.maximum_storage_buffers_per_stage =
            u32::try_from(get_i(gl::MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, 8).max(1)).unwrap_or(8);
        caps.maximum_textures_per_stage =
            u32::try_from(get_i(gl::MAX_TEXTURE_IMAGE_UNITS, 16).max(1)).unwrap_or(16);
        caps.maximum_images_per_stage =
            u32::try_from(get_i(gl::MAX_IMAGE_UNITS, 8).max(1)).unwrap_or(8);
        caps.maximum_compute_shared_memory_size =
            get_i(gl::MAX_COMPUTE_SHARED_MEMORY_SIZE, 32 * 1024).max(16 * 1024);
        caps.storage_buffer_offset_alignment =
            get_i(gl::SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, 256).max(1);
        caps.texture_buffer_offset_alignment =
            get_i(gl::TEXTURE_BUFFER_OFFSET_ALIGNMENT, 256).max(1);
        caps
    }

    fn get_hardware_info(&self) -> HardwareInfo {
        HardwareInfo {
            gpu_vendor: "OpenGL".to_owned(),
            gpu_model: self.context.renderer().to_owned(),
            gpu_driver: "gl".to_owned(),
        }
    }

    fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
        true
    }

    fn get_current_sync(&self) -> u64 {
        0
    }

    // -- No-op lifecycle hooks --

    fn create_sync(&self, _id: u64, _strict: bool) {}
    fn update_counters(&self) {
        self.counters.update();
    }
    fn pre_frame(&self) {}
    fn reset_counter(&self, counter_type: CounterType) {
        self.counters.reset(counter_type);
    }
    fn wait_sync(&self, _id: u64) {}
    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}

    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        None
    }

    // -- Buffers --

    fn create_buffer(&self, size: i32, _access: BufferAccess) -> BufferHandle {
        self.buffers.create(usize::try_from(size).unwrap_or(0))
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)] // GAL contract: caller guarantees validity.
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
        let len = usize::try_from(size).unwrap_or(0);
        let handle = self.buffers.create(len);
        if len > 0 && !pointer.is_null() {
            // SAFETY: the caller guarantees `pointer` is valid for `len` bytes.
            let data = unsafe { std::slice::from_raw_parts(pointer, len) };
            self.buffers.set_data(handle, 0, data);
        }
        handle
    }

    fn delete_buffer(&self, buffer: BufferHandle) {
        self.buffers.delete(buffer);
    }

    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.buffers.get_data(
            buffer,
            usize::try_from(offset).unwrap_or(0),
            usize::try_from(size).unwrap_or(0),
        )
    }

    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.buffers
            .set_data(buffer, usize::try_from(offset).unwrap_or(0), data);
    }

    // OpenGL cannot alias buffer memory, so sparse buffers are unsupported: a
    // faithful port of upstream Ryujinx's `OpenGLRenderer.CreateBufferSparse`,
    // which is `throw new NotSupportedException()`. `get_capabilities` reports
    // `supports_sparse_buffer = false`, so the gpu crate always takes the
    // non-sparse `MultiRangeBuffer` path and this is never reached; calling it
    // means the caller ignored the capability, so it faults the same as C#.
    fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
        panic!("OpenGL does not support sparse buffers (supports_sparse_buffer is false)")
    }

    fn load_program_binary(
        &self,
        program_binary: &[u8],
        _has_fragment_shader: bool,
        _info: ShaderInfo,
    ) -> Self::Program {
        // Reload the linked GL program the disk cache exported via
        // `GlProgram::get_binary`. A blob rejected by the driver yields a
        // failing-link program, which the caller falls back to recompiling.
        GlProgram::from_binary(program_binary)
    }
}

impl Drop for GlRenderer {
    fn drop(&mut self) {
        // Free any GL buffers while the context is still current.
        self.buffers.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::GlRenderer;
    use crate::context::GlContext;
    use ryujinx_graphics_gal::multithreading::ThreadedRenderer;
    use ryujinx_graphics_gal::{
        BackendRenderer, BufferAccess, DepthStencilMode, Format, SwizzleComponent, Target,
        Texture as _, TextureCreateInfo,
    };

    fn rgba8_info(width: i32, height: i32) -> TextureCreateInfo {
        TextureCreateInfo {
            width,
            height,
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
        }
    }

    /// The full OpenGL backend, end to end: the `!Send` `GlRenderer` is owned by a
    /// render thread and exposed as a `Send + Sync` GAL `Renderer` via
    /// `ThreadedRenderer`. Texture + buffer round-trips work on the real GPU.
    #[test]
    fn threaded_gl_renderer_round_trips_on_the_render_thread() {
        // `ThreadedRenderer<GlRenderer>` is `Send + Sync` even though `GlRenderer`
        // is `!Send` (it owns the GL context) -- the whole point of the layer.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ThreadedRenderer<GlRenderer>>();

        // Probe + drop, so the render thread can make its own context current.
        if GlContext::new().is_err() {
            eprintln!("skipping: headless GL unavailable");
            return;
        }

        let renderer = ThreadedRenderer::new(|| GlRenderer::new().expect("gl renderer"));

        // Texture round-trip through the GAL `Renderer` interface.
        let texture = renderer.create_texture(rgba8_info(4, 4));
        let data: Vec<u8> = (0..(4 * 4 * 4u32))
            .map(|i| u8::try_from(i % 256).unwrap())
            .collect();
        texture.set_data(data.clone());
        assert_eq!(
            texture.get_data(),
            data,
            "GL texture round-trips through the threaded renderer"
        );

        // Buffer round-trip likewise.
        let buffer = renderer.create_buffer(64, BufferAccess::DEFAULT);
        renderer.set_buffer_data(buffer, 0, &data);
        assert_eq!(
            renderer.get_buffer_data(buffer, 0, i32::try_from(data.len()).unwrap()),
            data,
            "GL buffer round-trips through the threaded renderer",
        );
        renderer.delete_buffer(buffer);
    }
}
