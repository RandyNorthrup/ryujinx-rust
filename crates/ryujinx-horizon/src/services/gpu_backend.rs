// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GPU channel/address-space backend seam between `nvdrv` and the host GPU
//! executor.
//!
//! `nvdrv` (this crate) must not depend on the graphics stack, so -- like the
//! [`GpuSyncpoints`](crate::services::syncpoints::GpuSyncpoints) seam -- the
//! operations the nv device files need from the GPU cross this object-safe
//! trait. The live executor (in `ryujinx-hle`) implements it over the real
//! `ryujinx-graphics-gpu` context: channels feed `GPFifoDevice`, address-space
//! maps feed the GPU `MemoryManager` page table, and a dedicated GPU thread
//! dispatches the queued work.
//!
//! Mirrors the C# surface `NvHostChannelDeviceFile` / `NvHostAsGpuDeviceFile`
//! consume from `Ryujinx.Graphics.Gpu.GpuContext`: `CreateChannel`,
//! `CreateMemoryManager`, `Channel.PushEntries` / `PushHostCommandBuffer` /
//! `BindMemory`, `MemoryManager.Map`/`Unmap`, `GPFifo.SignalNewEntries`, and
//! `GPFifo.Interrupt` -- flattened to ids and raw words so it stays
//! object-safe and graphics-free.

/// Parameters describing a composited guest display frame.
///
/// Handed from `SurfaceFlinger` (`HosBinderDriver::compose`) to the host GPU
/// presentation window (`GpuContext::window`). Graphics-free mirror of C#
/// `SurfaceFlinger.PostFrameBuffer` -> `Gpu.Window.EnqueueFrameThreadSafe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayFrameRequest {
    /// Guest CPU virtual address of the framebuffer backing (`nvmap.address + surface.offset`).
    pub cpu_address: u64,
    /// Framebuffer width in pixels.
    pub width: i32,
    /// Framebuffer height in pixels.
    pub height: i32,
    /// Linear stride in bytes (0 for block-linear textures).
    pub stride: i32,
    /// Whether the framebuffer layout is linear (`false` for standard Switch block-linear).
    pub is_linear: bool,
    /// GOB blocks in Y (`1 << block_height_log2`).
    pub gob_blocks_in_y: i32,
    /// Raw Switch `SurfaceFlinger::ColorFormat` value (64-bit).
    pub color_format: u64,
    /// Crop left edge in pixels.
    pub crop_left: i32,
    /// Crop top edge in pixels.
    pub crop_top: i32,
    /// Crop right edge in pixels.
    pub crop_right: i32,
    /// Crop bottom edge in pixels.
    pub crop_bottom: i32,
    /// Flip horizontally on present (`NativeWindowTransform::FlipX`).
    pub flip_x: bool,
    /// Flip vertically on present (`NativeWindowTransform::FlipY`).
    pub flip_y: bool,
}

/// Direct per-channel GPFIFO submission handle bound to a GPU address space.
///
/// Returned by [`GpuChannelBackend::channel_submitter`] once a channel is bound
/// so hot-path `SubmitGpfifo` / `SubmitGpfifoEx` ioctls submit straight to the
/// channel's pre-interned processor and memory manager without per-call channel
/// table locks, `HashMap` lookups, or `Arc` clones.
pub trait GpuChannelSubmitter: Send + Sync + std::fmt::Debug {
    /// Atomically submit one complete GPFIFO submission (`wait_words` ->
    /// `entries` -> `increment_words` -> `signal_new_entries`) on this bound
    /// channel.
    fn submit_gpfifo_batch(
        &self,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    );
}

/// Host-GPU operations the nv device files drive (see module docs).
///
/// Channel and address-space ids are opaque tokens minted by the backend
/// (`create_*`) and used by the other calls; they are not guest-visible.
pub trait GpuChannelBackend: Send + Sync + std::fmt::Debug {
    /// Create a GPU channel (C# `GpuContext.CreateChannel`, done by
    /// `NvHostChannelDeviceFile`'s constructor at `/dev/nvhost-gpu` open).
    fn create_channel(&self) -> u64;

    /// Destroy a channel (C# `Channel.Dispose` at device-file close).
    fn destroy_channel(&self, channel: u64);

    /// Create a GPU address space (C# `Gpu.CreateMemoryManager`, done by
    /// `NvHostAsGpuDeviceFile`'s constructor at `/dev/nvhost-as-gpu` open).
    fn create_address_space(&self) -> u64;

    /// Destroy a GPU address space when its `/dev/nvhost-as-gpu` fd is closed, or when
    /// that adopts the one of a GSV object instead.
    ///
    /// Channels that are bound to it can go on using it until they are closed. There is
    /// nothing to free for backends that do not keep any, which is the default.
    fn destroy_address_space(&self, _as_id: u64) {}

    /// Map `size` bytes of guest memory at `cpu_va` to `gpu_va` in the address
    /// space's page table (C# `MemoryManager.Map(pa, va, size, (PteKind)kind)`
    /// from `MapBufferEx`).
    fn as_map(&self, as_id: u64, cpu_va: u64, gpu_va: u64, size: u64, kind: u8);

    /// Unmap `[gpu_va, gpu_va + size)` (C# `MemoryManager.Unmap` from
    /// `UnmapBuffer`).
    fn as_unmap(&self, as_id: u64, gpu_va: u64, size: u64);

    /// Bind `channel` to `as_id`'s memory manager (C# `Channel.BindMemory`
    /// from the as-gpu `BindChannel` ioctl).
    fn bind_channel(&self, channel: u64, as_id: u64);

    /// Returns a direct submission handle for `channel` once bound to an
    /// address space, allowing callers (`nvdrv`) to bypass per-submit channel
    /// map locking and lookups. Returns `None` if `channel` is unbound or the
    /// backend submits only through
    /// [`submit_gpfifo_batch`](Self::submit_gpfifo_batch).
    fn channel_submitter(&self, _channel: u64) -> Option<std::sync::Arc<dyn GpuChannelSubmitter>> {
        None
    }

    /// Queue raw GPFIFO entries (u64 `GpEntry` words) on the channel (C#
    /// `Channel.PushEntries` from `SubmitGpfifo`). Entries on an unbound
    /// channel are rejected (C# would fault on the null memory manager).
    fn push_entries(&self, channel: u64, entries: &[u64]);

    /// Queue a host-built command buffer -- the synthetic syncpoint wait /
    /// increment buffers `SubmitGpfifo` fabricates (C#
    /// `Channel.PushHostCommandBuffer`).
    fn push_host_command_buffer(&self, channel: u64, words: &[u32]);

    /// Wake the GPU thread to process queued work (C#
    /// `GPFifo.SignalNewEntries`).
    fn signal_new_entries(&self);

    /// Atomically submit one complete GPFIFO submission (`wait_words` ->
    /// `entries` -> `increment_words` -> `signal_new_entries`) while resolving
    /// `channel` and its processor only once.
    fn submit_gpfifo_batch(
        &self,
        channel: u64,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    ) {
        if let Some(words) = wait_words {
            self.push_host_command_buffer(channel, words);
        }
        self.push_entries(channel, entries);
        if let Some(words) = increment_words {
            self.push_host_command_buffer(channel, words);
        }
        self.signal_new_entries();
    }

    /// Interrupt the GPU dispatch loop (C# `GPFifo.Interrupt`, used when a
    /// buffer is released to the compositor).
    fn interrupt(&self);

    /// Enqueue a composited display frame onto the host GPU presentation window
    /// (C# `Gpu.Window.EnqueueFrameThreadSafe`). Returns `true` if accepted
    /// (in which case `release` is invoked by the GPU thread once presented);
    /// `false` means the caller must release the buffer slot itself.
    fn enqueue_display_frame(
        &self,
        _frame: DisplayFrameRequest,
        _release: std::sync::Arc<dyn Fn() + Send + Sync>,
    ) -> bool {
        false
    }

    /// Signal that an enqueued display frame's GPU fence has expired and it is
    /// ready for presentation (C# `Gpu.Window.SignalFrameReady`).
    fn signal_frame_ready(&self) {}

    /// Map `size` bytes of guest memory at `cpu_va` into the Host1x 32-bit
    /// SMMU address space (used by `/dev/nvhost-nvdec` and `/dev/nvhost-vic`
    /// `MapCommandBuffer`), returning the assigned 32-bit DMA address.
    fn map_host1x_buffer(&self, _cpu_va: u64, _size: u64) -> Option<u32> {
        None
    }

    /// Release one Host1x 32-bit SMMU mapping previously returned by
    /// [`map_host1x_buffer`](Self::map_host1x_buffer).
    fn unmap_host1x_buffer(&self, _dma_va: u32) {}

    /// Create a per-channel Host1x/NVDEC decoder context (C#
    /// `Host1xDevice.CreateContext`), returning its opaque context ID (`-1` if
    /// unsupported).
    fn create_host1x_context(&self) -> i64 {
        -1
    }

    /// Destroy a Host1x/NVDEC decoder context created by
    /// [`create_host1x_context`](Self::create_host1x_context).
    fn destroy_host1x_context(&self, _context_id: i64) {}

    /// Submit a Host1x command buffer (32-bit command words) to the Host1x
    /// engines (`NVDEC`, `VIC`, `Host1xClass`).
    fn submit_host1x_commands(&self, _words: &[i32]) {}

    /// Submit a Host1x command buffer bound to a specific NVDEC `context_id`.
    fn submit_host1x_commands_with_context(&self, words: &[i32], _context_id: i64) {
        self.submit_host1x_commands(words);
    }

    /// Submit `words_count` 32-bit Host1x command words read directly from
    /// guest memory at `cpu_va`.
    fn submit_host1x_guest_buffer(&self, _cpu_va: u64, _words_count: usize) {}

    /// Submit `words_count` 32-bit Host1x command words read from guest memory
    /// at `cpu_va`, bound to a specific NVDEC `context_id`.
    fn submit_host1x_guest_buffer_with_context(
        &self,
        cpu_va: u64,
        words_count: usize,
        _context_id: i64,
    ) {
        self.submit_host1x_guest_buffer(cpu_va, words_count);
    }

    /// Write `data` into guest CPU memory at `cpu_va` through the GPU's
    /// tracked `PhysicalMemory` interface so any cached host textures or
    /// buffers covering `[cpu_va, cpu_va + data.len())` are invalidated and
    /// re-uploaded without taking per-page OS write-protection faults.
    /// Returns `true` if the write was handled by the GPU memory backend.
    fn write_tracked_memory(&self, _cpu_va: u64, _data: &[u8]) -> bool {
        false
    }
}
