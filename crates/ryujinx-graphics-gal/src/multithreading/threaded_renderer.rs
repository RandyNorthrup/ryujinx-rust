// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The top-level `Send + Sync` renderer proxy over the [`RenderThread`].
//!
//! [`ThreadedRenderer`] wraps a (possibly thread-affine) backend renderer `R`,
//! which is constructed on and owned by a dedicated render thread, and exposes
//! the full `Send + Sync` GAL [`Renderer`] interface by shipping every call to
//! that thread. Resource creation returns the `Threaded*` proxies. This is what
//! lets a `!Send` backend (e.g. OpenGL) satisfy `Renderer: Send + Sync`. Mirrors
//! C# `Ryujinx.Graphics.GAL.Multithreading.ThreadedRenderer`.

#![allow(clippy::wildcard_imports)] // The GAL Renderer trait references many types.

use std::sync::Arc;

use super::render_thread::RenderThread;
use super::threaded_pipeline::ThreadedPipeline;
use super::threaded_resources::{
    ThreadedCounterEvent, ThreadedImageArray, ThreadedProgram, ThreadedSampler, ThreadedTexture,
    ThreadedTextureArray,
};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// A render-thread-backed window proxy.
pub struct ThreadedWindow<R: BackendRenderer + 'static> {
    thread: Arc<RenderThread<R>>,
}

impl<R: BackendRenderer + 'static> ThreadedWindow<R> {
    /// Create a window proxy bound to `thread`.
    #[must_use]
    pub const fn new(thread: Arc<RenderThread<R>>) -> Self {
        Self { thread }
    }
}

impl<R: BackendRenderer + 'static> Window for ThreadedWindow<R> {
    type Texture = ThreadedTexture<R>;

    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        let inner = Arc::clone(texture.inner());
        self.thread
            .run(move |r| r.window().present(&inner, crop, swap_buffers));
    }

    fn set_size(&self, width: i32, height: i32) {
        self.thread.run(move |r| r.window().set_size(width, height));
    }

    fn change_vsync_mode(&self, mode: VSyncMode) {
        self.thread.run(move |r| r.window().change_vsync_mode(mode));
    }

    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing) {
        self.thread
            .run(move |r| r.window().set_anti_aliasing(anti_aliasing));
    }

    fn set_scaling_filter(&self, filter_type: ScalingFilter) {
        self.thread
            .run(move |r| r.window().set_scaling_filter(filter_type));
    }

    fn set_scaling_filter_level(&self, level: f32) {
        self.thread
            .run(move |r| r.window().set_scaling_filter_level(level));
    }

    fn set_color_space_passthrough(&self, enabled: bool) {
        self.thread
            .run(move |r| r.window().set_color_space_passthrough(enabled));
    }
}

/// The top-level threaded renderer proxy.
pub struct ThreadedRenderer<R: BackendRenderer + 'static> {
    thread: Arc<RenderThread<R>>,
    pipeline: ThreadedPipeline<R>,
    window: ThreadedWindow<R>,
}

impl<R: BackendRenderer + 'static> ThreadedRenderer<R> {
    /// Spawn the render thread (which builds the backend renderer via `factory`,
    /// so `R` need not be `Send`) and wrap it.
    #[must_use]
    pub fn new<F>(factory: F) -> Self
    where
        F: FnOnce() -> R + Send + 'static,
    {
        let thread = Arc::new(RenderThread::new(factory));
        Self {
            pipeline: ThreadedPipeline::new(Arc::clone(&thread)),
            window: ThreadedWindow::new(Arc::clone(&thread)),
            thread,
        }
    }

    /// Spawn the render thread with a fallible `factory`, returning its error
    /// if the backend cannot initialize (e.g. headless OpenGL unavailable).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `factory`.
    pub fn try_new<F, E>(factory: F) -> Result<Self, E>
    where
        F: FnOnce() -> Result<R, E> + Send + 'static,
        E: Send + 'static,
    {
        let thread = Arc::new(RenderThread::try_new(factory)?);
        Ok(Self {
            pipeline: ThreadedPipeline::new(Arc::clone(&thread)),
            window: ThreadedWindow::new(Arc::clone(&thread)),
            thread,
        })
    }

    /// The render thread handle (for direct command submission / shutdown).
    #[must_use]
    pub const fn thread(&self) -> &Arc<RenderThread<R>> {
        &self.thread
    }
}

impl<R: BackendRenderer + 'static> BackendRenderer for ThreadedRenderer<R> {
    type Texture = ThreadedTexture<R>;
    type Sampler = ThreadedSampler<R>;
    type Program = ThreadedProgram<R>;
    type CounterEvent = ThreadedCounterEvent<R>;
    type ImageArray = ThreadedImageArray<R>;
    type TextureArray = ThreadedTextureArray<R>;
    type Window = ThreadedWindow<R>;
    type Pipeline = ThreadedPipeline<R>;
    type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

    fn prefer_threading(&self) -> bool {
        // This *is* the threading layer; do not request another above it.
        false
    }

    fn pipeline(&self) -> &Self::Pipeline {
        &self.pipeline
    }

    fn window(&self) -> &Self::Window {
        &self.window
    }

    fn program_count(&self) -> u32 {
        self.thread.invoke(|r| r.program_count())
    }

    fn initialize(&mut self, log_level: GraphicsDebugLevel) {
        self.thread.run(move |r| r.initialize(log_level));
    }

    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always_background: bool) {
        self.thread
            .run(move |r| r.background_context_action(action, always_background));
    }

    // -- Resource creation (returns `Threaded*` proxies) --

    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = self.thread.invoke(move |r| r.create_texture(info));
        ThreadedTexture::new(Arc::new(backend), Arc::clone(&self.thread), width, height)
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        let backend = self.thread.invoke(move |r| r.create_sampler(info));
        ThreadedSampler::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
        let owned = shaders.to_vec();
        let backend = self.thread.invoke(move |r| r.create_program(&owned, info));
        ThreadedProgram::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
        let backend = self
            .thread
            .invoke(move |r| r.create_image_array(size, is_buffer));
        ThreadedImageArray::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
        let backend = self
            .thread
            .invoke(move |r| r.create_texture_array(size, is_buffer));
        ThreadedTextureArray::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent {
        let backend = self
            .thread
            .invoke(move |r| r.report_counter(counter_type, divisor, host_reserved));
        ThreadedCounterEvent::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    fn load_program_binary(
        &self,
        program_binary: &[u8],
        has_fragment_shader: bool,
        info: ShaderInfo,
    ) -> Self::Program {
        let owned = program_binary.to_vec();
        let backend = self
            .thread
            .invoke(move |r| r.load_program_binary(&owned, has_fragment_shader, info));
        ThreadedProgram::new(Arc::new(backend), Arc::clone(&self.thread))
    }

    // -- Capabilities / info (read-back -> invoke) --

    fn get_capabilities(&self) -> Capabilities {
        self.thread.invoke(|r| r.get_capabilities())
    }

    fn get_hardware_info(&self) -> HardwareInfo {
        self.thread.invoke(|r| r.get_hardware_info())
    }

    fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
        self.thread
            .invoke(move |r| r.prepare_host_mapping(address, size))
    }

    fn get_current_sync(&self) -> u64 {
        self.thread.invoke(|r| r.get_current_sync())
    }

    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.thread.invoke(|r| r.screenshot())
    }

    // -- Lifecycle hooks --

    fn create_sync(&self, id: u64, strict: bool) {
        self.thread.run(move |r| r.create_sync(id, strict));
    }

    fn update_counters(&self) {
        self.thread.run(|r| r.update_counters());
    }

    fn pre_frame(&self) {
        self.thread.run(|r| r.pre_frame());
    }

    fn reset_counter(&self, counter_type: CounterType) {
        self.thread.run(move |r| r.reset_counter(counter_type));
    }

    fn wait_sync(&self, id: u64) {
        // Block the caller until the sync completes on the render thread.
        self.thread.invoke(move |r| r.wait_sync(id));
    }

    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {
        // Interrupt routing is handled above the GAL; accepted and dropped (the
        // backend renderers treat this as a no-op too).
    }

    // -- Buffers --

    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
        self.thread.invoke(move |r| r.create_buffer(size, access))
    }

    // The GAL contract passes a raw host pointer; reading it requires `unsafe`
    // even in this otherwise-`unsafe`-free crate (the only such site here).
    #[allow(unsafe_code, clippy::not_unsafe_ptr_arg_deref)]
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
        // The pointer is only valid on the calling thread, so copy the bytes here
        // and ship the owned data to the render thread.
        let len = usize::try_from(size).unwrap_or(0);
        let data = if len > 0 && !pointer.is_null() {
            // SAFETY: the caller guarantees `pointer` is valid for `len` bytes.
            unsafe { std::slice::from_raw_parts(pointer, len) }.to_vec()
        } else {
            Vec::new()
        };
        self.thread.invoke(move |r| {
            let handle = r.create_buffer(size, BufferAccess::DEFAULT);
            if !data.is_empty() {
                r.set_buffer_data(handle, 0, &data);
            }
            handle
        })
    }

    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
        let owned = storage_buffers.to_vec();
        self.thread.invoke(move |r| r.create_buffer_sparse(&owned))
    }

    fn delete_buffer(&self, buffer: BufferHandle) {
        self.thread.run(move |r| r.delete_buffer(buffer));
    }

    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.thread
            .invoke(move |r| r.get_buffer_data(buffer, offset, size))
    }

    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        let owned = data.to_vec();
        self.thread
            .run(move |r| r.set_buffer_data(buffer, offset, &owned));
    }
}
