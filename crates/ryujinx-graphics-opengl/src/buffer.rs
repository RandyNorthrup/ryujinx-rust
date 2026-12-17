// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GL buffers + the renderer-side registry mapping opaque [`BufferHandle`]s to
//! live buffer objects.
//!
//! Each buffer is a GL buffer object; `set_data`/`get_data` use
//! `glBufferSubData`/`glGetBufferSubData`. Usable as vertex/index/uniform/storage
//! buffers and transfer sources/destinations. Mirrors the Vulkan `BufferRegistry`
//! and the buffer half of C# `Ryujinx.Graphics.OpenGL.Buffer`.

use std::collections::HashMap;
use std::sync::Mutex;

use ryujinx_graphics_gal::BufferHandle;

/// A GL buffer object of a fixed byte size.
pub struct GlBuffer {
    id: u32,
    size: usize,
}

impl GlBuffer {
    /// Create a `size`-byte buffer (zero-initialised, `DYNAMIC_DRAW` usage).
    #[must_use]
    fn new(size: usize) -> Self {
        let mut id = 0u32;
        // SAFETY: a GL context is current; `id` receives one buffer name.
        unsafe {
            gl::GenBuffers(1, &raw mut id);
            gl::BindBuffer(gl::COPY_WRITE_BUFFER, id);
            gl::BufferData(
                gl::COPY_WRITE_BUFFER,
                isize::try_from(size.max(1)).unwrap_or(0),
                std::ptr::null(),
                gl::DYNAMIC_DRAW,
            );
            gl::BindBuffer(gl::COPY_WRITE_BUFFER, 0);
        }
        Self { id, size }
    }

    /// The underlying GL buffer name.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Buffer size in bytes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Write `data` at `offset` (clamped to the buffer's bounds).
    fn write(&self, offset: usize, data: &[u8]) {
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset >= end {
            return;
        }
        let len = end - offset;
        // SAFETY: a GL context is current; the sub-range is within the buffer.
        unsafe {
            gl::BindBuffer(gl::COPY_WRITE_BUFFER, self.id);
            gl::BufferSubData(
                gl::COPY_WRITE_BUFFER,
                isize::try_from(offset).unwrap_or(0),
                isize::try_from(len).unwrap_or(0),
                data.as_ptr().cast(),
            );
            gl::BindBuffer(gl::COPY_WRITE_BUFFER, 0);
        }
    }

    /// Read `size` bytes at `offset` (clamped to the buffer's bounds).
    #[must_use]
    fn read(&self, offset: usize, size: usize) -> Vec<u8> {
        let end = offset.saturating_add(size).min(self.size);
        if offset >= end {
            return Vec::new();
        }
        let len = end - offset;
        let mut out = vec![0u8; len];
        // SAFETY: a GL context is current; the sub-range is within the buffer
        // and `out` has room for `len` bytes.
        unsafe {
            gl::BindBuffer(gl::COPY_READ_BUFFER, self.id);
            gl::GetBufferSubData(
                gl::COPY_READ_BUFFER,
                isize::try_from(offset).unwrap_or(0),
                isize::try_from(len).unwrap_or(0),
                out.as_mut_ptr().cast(),
            );
            gl::BindBuffer(gl::COPY_READ_BUFFER, 0);
        }
        out
    }

    /// Delete the GL buffer object.
    fn delete(&self) {
        // SAFETY: a GL context is current; deleting 0 is a no-op.
        unsafe { gl::DeleteBuffers(1, &raw const self.id) };
    }
}

/// Maps opaque GAL [`BufferHandle`]s to live [`GlBuffer`]s. Owned (shared) by the
/// renderer; handle ids start at 1 (0 is [`BufferHandle::NULL`]).
#[derive(Default)]
pub struct GlBufferRegistry {
    buffers: Mutex<HashMap<u64, GlBuffer>>,
    next_id: Mutex<u64>,
}

// Lock poisoning is the only panic path (another thread panicked mid-update).
#[allow(clippy::missing_panics_doc)]
impl GlBufferRegistry {
    /// Create a buffer of `size` bytes and return its handle.
    pub fn create(&self, size: usize) -> BufferHandle {
        let buffer = GlBuffer::new(size);
        let id = {
            let mut next = self.next_id.lock().expect("buffer id");
            let id = (*next).max(1);
            *next = id + 1;
            id
        };
        self.buffers.lock().expect("buffers").insert(id, buffer);
        BufferHandle::from_raw(id)
    }

    /// Write `data` at `offset` into the buffer `handle` refers to.
    pub fn set_data(&self, handle: BufferHandle, offset: usize, data: &[u8]) {
        let buffers = self.buffers.lock().expect("buffers");
        if let Some(buffer) = buffers.get(&handle.as_raw()) {
            buffer.write(offset, data);
        }
    }

    /// Read `size` bytes at `offset` from the buffer `handle` refers to.
    #[must_use]
    pub fn get_data(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        self.buffers
            .lock()
            .expect("buffers")
            .get(&handle.as_raw())
            .map_or_else(Vec::new, |buffer| buffer.read(offset, size))
    }

    /// Fill `size` bytes at `offset` of `handle` with the 32-bit `value`
    /// (little-endian, repeated). Mirrors `glClearBufferSubData`/`vkCmdFillBuffer`.
    pub fn fill(&self, handle: BufferHandle, offset: usize, size: usize, value: u32) {
        let buffers = self.buffers.lock().expect("buffers");
        if let Some(buffer) = buffers.get(&handle.as_raw()) {
            let bytes = value.to_le_bytes();
            let data: Vec<u8> = (0..size).map(|i| bytes[i % 4]).collect();
            buffer.write(offset, &data);
        }
    }

    /// Copy `size` bytes from `src` at `src_offset` to `dst` at `dst_offset`.
    pub fn copy(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: usize,
        dst_offset: usize,
        size: usize,
    ) {
        let buffers = self.buffers.lock().expect("buffers");
        let Some(data) = buffers.get(&src.as_raw()).map(|b| b.read(src_offset, size)) else {
            return;
        };
        if let Some(dest) = buffers.get(&dst.as_raw()) {
            dest.write(dst_offset, &data);
        }
    }

    /// The GL buffer name for `handle`, if it exists (for binding at draw time).
    #[must_use]
    pub fn gl_id(&self, handle: BufferHandle) -> Option<u32> {
        self.buffers
            .lock()
            .expect("buffers")
            .get(&handle.as_raw())
            .map(GlBuffer::id)
    }

    /// Delete the buffer `handle` refers to.
    pub fn delete(&self, handle: BufferHandle) {
        let removed = self
            .buffers
            .lock()
            .expect("buffers")
            .remove(&handle.as_raw());
        if let Some(buffer) = removed {
            buffer.delete();
        }
    }

    /// Free all remaining buffers (called when the renderer is dropped).
    pub fn clear(&self) {
        let mut buffers = self.buffers.lock().expect("buffers");
        for (_, buffer) in buffers.drain() {
            buffer.delete();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GlBufferRegistry;
    use crate::context::GlContext;

    #[test]
    fn gl_buffer_set_get_round_trips() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let registry = GlBufferRegistry::default();

        let handle = registry.create(256);
        let data: Vec<u8> = (0..64u32).map(|i| u8::try_from(i).unwrap()).collect();
        registry.set_data(handle, 16, &data);

        let read = registry.get_data(handle, 16, 64);
        assert_eq!(read, data, "GL buffer write/read round-trips");
        assert!(registry.gl_id(handle).is_some());

        registry.delete(handle);
        assert!(
            registry.get_data(handle, 0, 1).is_empty(),
            "deleted buffer reads empty"
        );
        registry.clear();
    }

    #[test]
    fn gl_fill_and_copy() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let registry = GlBufferRegistry::default();
        let a = registry.create(256);

        registry.fill(a, 0, 16, 0xAABB_CCDD);
        let expected: Vec<u8> = (0..16).map(|i| [0xDD, 0xCC, 0xBB, 0xAA][i % 4]).collect();
        assert_eq!(
            registry.get_data(a, 0, 16),
            expected,
            "fill writes the LE pattern"
        );

        let b = registry.create(256);
        registry.copy(a, b, 0, 32, 16);
        assert_eq!(
            registry.get_data(b, 32, 16),
            expected,
            "copy moves the bytes"
        );

        registry.clear();
    }
}
