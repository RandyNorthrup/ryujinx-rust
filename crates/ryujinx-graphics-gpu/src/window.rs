// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU image presentation window.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Window`.
//!
//! Manages a frame queue for presenting textures to the host window.
//! Frames are enqueued from any thread and dequeued on the render thread
//! for presentation via the renderer's window API.

use crossbeam::queue::SegQueue;
use ryujinx_graphics_gal::{Format, ImageCrop, Target};
use ryujinx_graphics_texture::size_calculator;
use ryujinx_memory::range::MultiRange;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::image::{FormatInfo, TextureInfo};

/// Acquire callback signature: `(user_obj)`.
pub type AcquireCallback = Box<dyn Fn(&dyn std::any::Any) + Send + Sync>;
/// Release callback signature: `(user_obj)`.
pub type ReleaseCallback = Box<dyn Fn(&dyn std::any::Any) + Send + Sync>;

/// A texture queued for presentation.
pub struct PresentationTexture {
    /// Owning guest process ID (used to look up its `PhysicalMemory` / `TextureCache`).
    pub pid: u64,
    /// Texture information.
    pub info: TextureInfo,
    /// Physical memory range of the texture data.
    pub range: MultiRange,
    /// Crop region.
    pub crop: ImageCrop,
    /// Acquire callback (called before texture is accessed).
    pub acquire_callback: AcquireCallback,
    /// Release callback (called after presentation).
    pub release_callback: ReleaseCallback,
    /// User-defined object for identifying the texture.
    pub user_obj: Box<dyn std::any::Any + Send + Sync>,
}

/// GPU image presentation window.
///
/// Uses a lock-free queue for thread-safe frame enqueue/dequeue.
pub struct Window {
    /// Frame queue.
    frame_queue: SegQueue<PresentationTexture>,
    /// Number of frames signaled as ready.
    frames_available: AtomicI32,
}

impl Default for Window {
    fn default() -> Self {
        Self::new()
    }
}

impl Window {
    /// Creates a new presentation window.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frame_queue: SegQueue::new(),
            frames_available: AtomicI32::new(0),
        }
    }

    /// Returns whether any frames are available for presentation.
    pub fn is_frame_available(&self) -> bool {
        self.frames_available.load(Ordering::Acquire) != 0
    }

    /// Enqueues a frame for presentation.
    ///
    /// Thread-safe. The release callback will be called after the frame
    /// is presented and no longer needed.
    ///
    /// Returns `true` if the frame was successfully enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_frame_thread_safe(
        &self,
        pid: u64,
        address: u64,
        width: i32,
        height: i32,
        stride: i32,
        is_linear: bool,
        gob_blocks_in_y: i32,
        format: Format,
        bytes_per_pixel: u8,
        crop: ImageCrop,
        acquire_callback: AcquireCallback,
        release_callback: ReleaseCallback,
        user_obj: Box<dyn std::any::Any + Send + Sync>,
    ) -> bool {
        let format_info = FormatInfo {
            format,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel,
            components: 4,
        };

        let info = TextureInfo {
            gpu_address: 0,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride,
            is_linear,
            gob_blocks_in_y,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info,
            depth_stencil_mode: ryujinx_graphics_gal::DepthStencilMode::Depth,
            swizzle_r: ryujinx_graphics_gal::SwizzleComponent::Red,
            swizzle_g: ryujinx_graphics_gal::SwizzleComponent::Green,
            swizzle_b: ryujinx_graphics_gal::SwizzleComponent::Blue,
            swizzle_a: ryujinx_graphics_gal::SwizzleComponent::Alpha,
        };

        let total_size = if is_linear {
            let row_bytes = if stride > 0 {
                stride
            } else {
                width.saturating_mul(i32::from(bytes_per_pixel))
            };
            u64::try_from(row_bytes).unwrap_or(0) * u64::try_from(height).unwrap_or(0)
        } else {
            let size_info = size_calculator::get_block_linear_texture_size(
                width,
                height,
                1, // depth
                1, // levels
                1, // layers
                1, // block width
                1, // block height
                i32::from(bytes_per_pixel),
                gob_blocks_in_y,
                1, // gob_blocks_in_z
                1, // gob_blocks_in_tile_x
                0, // gpu_layer_size
            );
            u64::try_from(size_info.total_size).unwrap_or(0)
        };

        let range = MultiRange::single(address, total_size);

        self.frame_queue.push(PresentationTexture {
            pid,
            info,
            range,
            crop,
            acquire_callback,
            release_callback,
            user_obj,
        });

        true
    }

    /// Dequeues a frame for presentation.
    ///
    /// Returns `None` if the queue is empty.
    pub fn dequeue_frame(&self) -> Option<PresentationTexture> {
        self.frame_queue.pop()
    }

    /// Signals that a frame on the queue is ready to be acquired.
    pub fn signal_frame_ready(&self) {
        self.frames_available.fetch_add(1, Ordering::Release);
    }

    /// Tries to consume a frame availability signal.
    ///
    /// Returns `true` if a frame was available (and the count was decremented).
    pub fn consume_frame_available(&self) -> bool {
        loop {
            let current = self.frames_available.load(Ordering::Acquire);
            if current == 0 {
                return false;
            }
            if self
                .frames_available
                .compare_exchange_weak(current, current - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Returns the number of frames currently in the queue.
    pub fn queue_len(&self) -> usize {
        self.frame_queue.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_gal::Format;
    use std::sync::Arc;

    fn make_dummy_crop() -> ImageCrop {
        ImageCrop {
            left: 0,
            right: 0,
            top: 0,
            bottom: 0,
            flip_x: false,
            flip_y: true,
            is_stretched: false,
            aspect_ratio_x: 0.0,
            aspect_ratio_y: 0.0,
        }
    }

    fn enqueue_dummy_frame(window: &Window) -> bool {
        let counter = Arc::new(AtomicI32::new(0));
        let c1 = counter.clone();
        let c2 = counter;

        window.enqueue_frame_thread_safe(
            1,
            0x1000,
            1280,
            720,
            0,
            false,
            16,
            Format::R8G8B8A8Unorm,
            4,
            make_dummy_crop(),
            Box::new(move |_| {
                c1.fetch_add(1, Ordering::SeqCst);
            }),
            Box::new(move |_| {
                c2.fetch_add(1, Ordering::SeqCst);
            }),
            Box::new(()),
        )
    }

    #[test]
    fn new_window_empty() {
        let w = Window::new();
        assert_eq!(w.queue_len(), 0);
        assert!(!w.is_frame_available());
        assert!(w.dequeue_frame().is_none());
    }

    #[test]
    fn enqueue_and_dequeue_frame() {
        let w = Window::new();
        assert!(enqueue_dummy_frame(&w));
        assert_eq!(w.queue_len(), 1);

        let frame = w.dequeue_frame().unwrap();
        assert_eq!(frame.info.width, 1280);
        assert_eq!(frame.info.height, 720);
        assert!(frame.crop.flip_y);
        assert_eq!(w.queue_len(), 0);
    }

    #[test]
    fn signal_and_consume_frame_available() {
        let w = Window::new();

        assert!(!w.consume_frame_available());

        w.signal_frame_ready();
        w.signal_frame_ready();
        assert!(w.is_frame_available());

        assert!(w.consume_frame_available());
        assert!(w.consume_frame_available());
        assert!(!w.consume_frame_available());
    }

    #[test]
    fn frame_callbacks_work() {
        let w = Window::new();
        let acquire_count = Arc::new(AtomicI32::new(0));
        let release_count = Arc::new(AtomicI32::new(0));
        let ac = acquire_count.clone();
        let rc = release_count.clone();

        w.enqueue_frame_thread_safe(
            1,
            0x2000,
            640,
            480,
            0,
            false,
            16,
            Format::R8G8B8A8Unorm,
            4,
            make_dummy_crop(),
            Box::new(move |_| {
                ac.fetch_add(1, Ordering::SeqCst);
            }),
            Box::new(move |_| {
                rc.fetch_add(1, Ordering::SeqCst);
            }),
            Box::new(42u32),
        );

        let frame = w.dequeue_frame().unwrap();
        (frame.acquire_callback)(&*frame.user_obj);
        (frame.release_callback)(&*frame.user_obj);

        assert_eq!(acquire_count.load(Ordering::SeqCst), 1);
        assert_eq!(release_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn multiple_frames_fifo_order() {
        let w = Window::new();

        for i in 0..5 {
            w.enqueue_frame_thread_safe(
                1,
                0x1000 + i * 0x1000,
                (100 + i) as i32,
                (100 + i) as i32,
                0,
                false,
                16,
                Format::R8G8B8A8Unorm,
                4,
                make_dummy_crop(),
                Box::new(|_| {}),
                Box::new(|_| {}),
                Box::new(()),
            );
        }

        assert_eq!(w.queue_len(), 5);

        for i in 0..5 {
            let frame = w.dequeue_frame().unwrap();
            assert_eq!(frame.info.width, (100 + i));
        }

        assert!(w.dequeue_frame().is_none());
    }

    #[test]
    fn consume_frame_concurrent_safety() {
        let w = Arc::new(Window::new());

        // Signal 100 frames
        for _ in 0..100 {
            w.signal_frame_ready();
        }

        // Consume from multiple threads
        let mut handles = vec![];
        for _ in 0..4 {
            let w2 = w.clone();
            handles.push(std::thread::spawn(move || {
                let mut count = 0;
                while w2.consume_frame_available() {
                    count += 1;
                }
                count
            }));
        }

        let total: i32 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total, 100);
    }
}
