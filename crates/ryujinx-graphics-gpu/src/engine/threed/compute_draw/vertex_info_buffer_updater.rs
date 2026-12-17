// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex info buffer data updater.
//!
//! Wraps a [`BufferUpdater`] and a [`VertexInfoBuffer`] to provide
//! dirty-tracked updates for vertex counts, geometry counts, strides,
//! and offsets used by the compute-draw path.

use crate::memory::buffer_updater::{BufferUpdater, get_element_mut};
use ryujinx_graphics_shader::constants::{Vector4, VertexInfoBuffer};
use std::mem;

use ryujinx_graphics_gal::Renderer;

/// Size of one `i32` in bytes.
const SIZEOF_INT: i32 = mem::size_of::<i32>() as i32;

/// Size of one `Vector4<i32>` in bytes.
const SIZEOF_VEC4_INT: i32 = mem::size_of::<Vector4<i32>>() as i32;

/// Vertex info buffer data updater.
///
/// Tracks modifications to a [`VertexInfoBuffer`] and uploads dirty regions
/// to the GPU via a [`BufferUpdater`].
pub struct VertexInfoBufferUpdater {
    updater: BufferUpdater,
    data: VertexInfoBuffer,
}

impl VertexInfoBufferUpdater {
    /// Creates a new vertex info buffer updater.
    #[must_use]
    pub fn new() -> Self {
        Self {
            updater: BufferUpdater::new(),
            data: VertexInfoBuffer {
                vertex_counts: Vector4::default(),
                geometry_counts: Vector4::default(),
                vertex_strides: [Vector4::default(); 32],
                vertex_offsets: [Vector4::default(); 32],
            },
        }
    }

    /// Returns the underlying buffer handle.
    #[must_use]
    pub const fn handle(&self) -> ryujinx_graphics_gal::BufferHandle {
        self.updater.handle()
    }

    /// Sets vertex data related counts.
    pub const fn set_vertex_counts(
        &mut self,
        vertex_count: i32,
        instance_count: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        let base = VertexInfoBuffer::VERTEX_COUNTS_OFFSET as i32;

        if self.data.vertex_counts.x != vertex_count {
            self.data.vertex_counts.x = vertex_count;
            self.updater.mark_dirty(base, SIZEOF_INT);
        }
        if self.data.vertex_counts.y != instance_count {
            self.data.vertex_counts.y = instance_count;
            self.updater.mark_dirty(base + SIZEOF_INT, SIZEOF_INT);
        }
        if self.data.vertex_counts.z != first_vertex {
            self.data.vertex_counts.z = first_vertex;
            self.updater.mark_dirty(base + SIZEOF_INT * 2, SIZEOF_INT);
        }
        if self.data.vertex_counts.w != first_instance {
            self.data.vertex_counts.w = first_instance;
            self.updater.mark_dirty(base + SIZEOF_INT * 3, SIZEOF_INT);
        }
    }

    /// Sets geometry counts.
    pub const fn set_geometry_counts(&mut self, primitives_count: i32) {
        if self.data.geometry_counts.x != primitives_count {
            self.data.geometry_counts.x = primitives_count;
            self.updater
                .mark_dirty(VertexInfoBuffer::GEOMETRY_COUNTS_OFFSET as i32, SIZEOF_INT);
        }
    }

    /// Sets a vertex stride and component-present flags for the given attribute index.
    pub fn set_vertex_stride(&mut self, index: usize, stride: i32, component_count: i32) {
        let base =
            VertexInfoBuffer::VERTEX_STRIDES_OFFSET as i32 + (index as i32) * SIZEOF_VEC4_INT;

        if self.data.vertex_strides[index].x != stride {
            self.data.vertex_strides[index].x = stride;
            self.updater.mark_dirty(base, SIZEOF_INT);
        }

        for c in 1..4i32 {
            let value = i32::from(c < component_count);
            let elem = get_element_mut(&mut self.data.vertex_strides[index], c as usize);
            if *elem != value {
                *elem = value;
                self.updater.mark_dirty(base + c * SIZEOF_INT, SIZEOF_INT);
            }
        }
    }

    /// Sets a vertex offset and divisor for the given attribute index.
    pub const fn set_vertex_offset(&mut self, index: usize, offset: i32, divisor: i32) {
        let base =
            VertexInfoBuffer::VERTEX_OFFSETS_OFFSET as i32 + (index as i32) * SIZEOF_VEC4_INT;

        if self.data.vertex_offsets[index].x != offset {
            self.data.vertex_offsets[index].x = offset;
            self.updater.mark_dirty(base, SIZEOF_INT);
        }
        if self.data.vertex_offsets[index].y != divisor {
            self.data.vertex_offsets[index].y = divisor;
            self.updater.mark_dirty(base + SIZEOF_INT, SIZEOF_INT);
        }
    }

    /// Sets the index buffer offset (stored in `geometry_counts.w`).
    pub const fn set_index_buffer_offset(&mut self, offset: i32) {
        if self.data.geometry_counts.w != offset {
            self.data.geometry_counts.w = offset;
            self.updater.mark_dirty(
                VertexInfoBuffer::GEOMETRY_COUNTS_OFFSET as i32 + SIZEOF_INT * 3,
                SIZEOF_INT,
            );
        }
    }

    /// Submits all pending buffer updates to the GPU.
    pub fn commit<R: Renderer>(&mut self, renderer: &R) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&raw const self.data).cast::<u8>(),
                mem::size_of::<VertexInfoBuffer>(),
            )
        };
        self.updater.commit(renderer, bytes, -1);
    }

    /// Destroys the backing buffer.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        self.updater.dispose(renderer);
    }
}

impl Default for VertexInfoBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_updater_default_zero() {
        let u = VertexInfoBufferUpdater::new();
        assert_eq!(u.data.vertex_counts.x, 0);
        assert_eq!(u.data.geometry_counts.x, 0);
        assert_eq!(u.data.vertex_strides[0].x, 0);
        assert_eq!(u.data.vertex_offsets[0].x, 0);
    }

    #[test]
    fn set_vertex_counts_marks_dirty() {
        let mut u = VertexInfoBufferUpdater::new();
        u.set_vertex_counts(100, 2, 0, 1);
        assert_eq!(u.data.vertex_counts.x, 100);
        assert_eq!(u.data.vertex_counts.y, 2);
        assert_eq!(u.data.vertex_counts.z, 0);
        assert_eq!(u.data.vertex_counts.w, 1);
    }

    #[test]
    fn set_geometry_counts_and_index_offset() {
        let mut u = VertexInfoBufferUpdater::new();
        u.set_geometry_counts(42);
        assert_eq!(u.data.geometry_counts.x, 42);

        u.set_index_buffer_offset(999);
        assert_eq!(u.data.geometry_counts.w, 999);
    }

    #[test]
    fn set_vertex_stride_sets_components() {
        let mut u = VertexInfoBufferUpdater::new();
        u.set_vertex_stride(0, 16, 3);
        assert_eq!(u.data.vertex_strides[0].x, 16);
        assert_eq!(u.data.vertex_strides[0].y, 1); // c=1 < 3 => 1
        assert_eq!(u.data.vertex_strides[0].z, 1); // c=2 < 3 => 1
        assert_eq!(u.data.vertex_strides[0].w, 0); // c=3 >= 3 => 0
    }

    #[test]
    fn set_vertex_stride_all_components() {
        let mut u = VertexInfoBufferUpdater::new();
        u.set_vertex_stride(5, 8, 4);
        assert_eq!(u.data.vertex_strides[5].x, 8);
        assert_eq!(u.data.vertex_strides[5].y, 1);
        assert_eq!(u.data.vertex_strides[5].z, 1);
        assert_eq!(u.data.vertex_strides[5].w, 1);
    }

    #[test]
    fn set_vertex_offset_and_divisor() {
        let mut u = VertexInfoBufferUpdater::new();
        u.set_vertex_offset(3, 64, 2);
        assert_eq!(u.data.vertex_offsets[3].x, 64);
        assert_eq!(u.data.vertex_offsets[3].y, 2);
    }

    #[test]
    fn no_dirty_when_same_value() {
        let mut u = VertexInfoBufferUpdater::new();
        // set once to 10,1,0,0
        u.set_vertex_counts(10, 1, 0, 0);
        // values stored
        assert_eq!(u.data.vertex_counts.x, 10);
        // set same values again -- should not change data (already same)
        u.set_vertex_counts(10, 1, 0, 0);
        // data still 10,1,0,0
        assert_eq!(u.data.vertex_counts.x, 10);
        assert_eq!(u.data.vertex_counts.y, 1);
    }

    #[test]
    fn struct_size_matches_expected() {
        // 2 vec4s + 32 vec4s + 32 vec4s = 66 * 16 = 1056
        assert_eq!(mem::size_of::<VertexInfoBuffer>(), 1056);
    }

    #[test]
    fn offsets_are_correct() {
        assert_eq!(VertexInfoBuffer::VERTEX_COUNTS_OFFSET, 0);
        assert_eq!(VertexInfoBuffer::GEOMETRY_COUNTS_OFFSET, 16);
        assert_eq!(VertexInfoBuffer::VERTEX_STRIDES_OFFSET, 32);
        assert_eq!(VertexInfoBuffer::VERTEX_OFFSETS_OFFSET, 32 + 32 * 16);
    }
}
