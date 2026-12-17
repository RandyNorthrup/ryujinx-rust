// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU buffer updater with dirty-region tracking.
//!
//! Tracks which byte ranges have been modified and batches uploads to the GPU
//! when [`commit`](BufferUpdater::commit) is called. Used as a building block
//! by higher-level updaters (support buffer, vertex info, etc.).

use ryujinx_graphics_gal::{
    BufferAccess, BufferAssignment, BufferHandle, BufferRange, Pipeline, Renderer,
};
use ryujinx_graphics_shader::constants::Vector4;

/// Buffer updater with dirty-region tracking.
///
/// Embed this in higher-level updater structs and call `mark_dirty` /
/// `commit` to batch GPU data uploads.
pub struct BufferUpdater {
    handle: BufferHandle,
    start_offset: i32,
    end_offset: i32,
}

impl BufferUpdater {
    /// Creates a new buffer updater with no backing buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handle: BufferHandle::NULL,
            start_offset: -1,
            end_offset: -1,
        }
    }

    /// Returns the handle to the GPU buffer, or [`BufferHandle::NULL`] if not
    /// yet created.
    #[must_use]
    pub const fn handle(&self) -> BufferHandle {
        self.handle
    }

    /// Marks a byte range as dirty so it will be uploaded on the next commit.
    pub const fn mark_dirty(&mut self, start_offset: i32, byte_size: i32) {
        let end_offset = start_offset + byte_size;

        if self.start_offset == -1 {
            self.start_offset = start_offset;
            self.end_offset = end_offset;
        } else {
            if start_offset < self.start_offset {
                self.start_offset = start_offset;
            }
            if end_offset > self.end_offset {
                self.end_offset = end_offset;
            }
        }
    }

    /// Uploads the dirty region to the GPU.
    ///
    /// * `renderer` - The renderer to use for buffer operations.
    /// * `data` - Complete buffer data. Only the dirty sub-range is uploaded.
    /// * `binding` - If >= 0 and a new buffer is created, binds it as uniform
    ///   buffer 0 on the pipeline.
    pub fn commit<R: Renderer>(&mut self, renderer: &R, data: &[u8], binding: i32) {
        if self.start_offset != -1 {
            if self.handle == BufferHandle::NULL {
                self.handle = renderer.create_buffer(data.len() as i32, BufferAccess::STREAM);
                renderer
                    .pipeline()
                    .clear_buffer(self.handle, 0, data.len() as i32, 0);

                if binding >= 0 {
                    let range = BufferRange::new(self.handle, 0, data.len() as i32);
                    renderer
                        .pipeline()
                        .set_uniform_buffers(&[BufferAssignment::new(0, range)]);
                }
            }

            let start = self.start_offset as usize;
            let end = self.end_offset as usize;
            renderer.set_buffer_data(self.handle, self.start_offset, &data[start..end]);

            self.start_offset = -1;
            self.end_offset = -1;
        }
    }

    /// Destroys the backing buffer, if any.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.handle != BufferHandle::NULL {
            renderer.delete_buffer(self.handle);
            self.handle = BufferHandle::NULL;
        }
    }
}

impl Default for BufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns a mutable reference to element `index` (0..4) of a [`Vector4`].
///
/// # Panics
///
/// Panics if `index` is not in `0..4`.
pub fn get_element_mut<T>(vector: &mut Vector4<T>, index: usize) -> &mut T {
    match index {
        0 => &mut vector.x,
        1 => &mut vector.y,
        2 => &mut vector.z,
        3 => &mut vector.w,
        _ => panic!("element index {index} out of range 0..4"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_shader::constants::Vector4;

    #[test]
    fn new_updater_has_null_handle() {
        let u = BufferUpdater::new();
        assert_eq!(u.handle(), BufferHandle::NULL);
    }

    #[test]
    fn mark_dirty_tracks_range() {
        let mut u = BufferUpdater::new();
        u.mark_dirty(10, 20);
        assert_eq!(u.start_offset, 10);
        assert_eq!(u.end_offset, 30);
    }

    #[test]
    fn mark_dirty_expands_range() {
        let mut u = BufferUpdater::new();
        u.mark_dirty(10, 20);
        u.mark_dirty(5, 10);
        assert_eq!(u.start_offset, 5);
        assert_eq!(u.end_offset, 30);

        u.mark_dirty(25, 20);
        assert_eq!(u.start_offset, 5);
        assert_eq!(u.end_offset, 45);
    }

    #[test]
    fn get_element_mut_accesses_correct_field() {
        let mut v = Vector4 {
            x: 1,
            y: 2,
            z: 3,
            w: 4,
        };
        *get_element_mut(&mut v, 0) = 10;
        *get_element_mut(&mut v, 3) = 40;
        assert_eq!(v.x, 10);
        assert_eq!(v.y, 2);
        assert_eq!(v.z, 3);
        assert_eq!(v.w, 40);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn get_element_mut_panics_out_of_range() {
        let mut v = Vector4 {
            x: 0,
            y: 0,
            z: 0,
            w: 0,
        };
        get_element_mut::<i32>(&mut v, 4);
    }
}
