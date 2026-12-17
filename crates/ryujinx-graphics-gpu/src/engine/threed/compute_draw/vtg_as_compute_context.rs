// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex, tessellation and geometry as compute shader context.
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsComputeContext`.
//!
//! Owns the host resources shared across compute-emulated draws: the buffer
//! textures used to read vertex/index buffers from compute, the bump-allocated
//! output vertex/index storage buffers, the topology remap index buffers, the
//! sequential index buffer, and the vertex info buffer updater.
//!
//! Design note: where C# holds a `GpuContext` back-reference, the Rust port
//! threads the renderer (and, for the storage buffer sub-allocator, the host
//! [`Capabilities`]) as explicit arguments, following the crate convention.

use std::collections::HashMap;

use ryujinx_common::utilities::bit_utils;
use ryujinx_graphics_gal::{
    BufferAccess, BufferHandle, BufferRange, Capabilities, DepthStencilMode, Format, MagFilter,
    MinFilter, Pipeline, PrimitiveTopology, Renderer, SamplerCreateInfo, SwizzleComponent, Target,
    Texture, TextureCreateInfo,
};

use super::VertexInfoBufferUpdater;
use crate::constants;

/// Size in bytes of the dummy (zero-filled) buffer.
///
/// Mirrors C# `VtgAsComputeContext.DummyBufferSize`.
const DUMMY_BUFFER_SIZE: i32 = 16;

/// Size of one `u32` index element in bytes.
const SIZEOF_U32: i32 = core::mem::size_of::<u32>() as i32;

/// Cache of buffer textures used for vertex and index buffers.
///
/// Mirrors C# `VtgAsComputeContext.BufferTextureCache`.
struct BufferTextureCache<R: Renderer> {
    cache: HashMap<Format, R::Texture>,
}

impl<R: Renderer> BufferTextureCache<R> {
    /// Creates a new instance of the buffer texture cache.
    fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    /// Gets a cached or creates and caches a buffer texture with the
    /// specified format.
    fn get(&mut self, renderer: &R, format: Format) -> &R::Texture {
        self.cache.entry(format).or_insert_with(|| {
            renderer.create_texture(TextureCreateInfo {
                width: 1,
                height: 1,
                depth: 1,
                levels: 1,
                samples: 1,
                block_width: 1,
                block_height: 1,
                bytes_per_pixel: 1,
                format,
                depth_stencil_mode: DepthStencilMode::Depth,
                target: Target::TextureBuffer,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            })
        })
    }

    /// Releases all cached buffer textures (C# `Dispose`).
    fn dispose(&mut self) {
        for texture in self.cache.values() {
            texture.release();
        }
        self.cache.clear();
    }
}

/// Buffer state.
///
/// Mirrors C# `VtgAsComputeContext.Buffer`.
#[derive(Debug, Clone, Copy)]
struct Buffer {
    /// Buffer handle.
    handle: BufferHandle,
    /// Current free buffer offset.
    offset: i32,
    /// Total buffer size in bytes.
    size: i32,
}

impl Buffer {
    /// Empty buffer state (no backing host buffer).
    const NULL: Self = Self {
        handle: BufferHandle::NULL,
        offset: 0,
        size: 0,
    };
}

/// Index buffer state.
///
/// Mirrors C# `VtgAsComputeContext.IndexBuffer`.
#[derive(Debug, Clone, Copy)]
struct IndexBuffer {
    /// Buffer handle.
    handle: BufferHandle,
    /// Index count.
    count: i32,
    /// Size in bytes.
    size: i32,
}

impl IndexBuffer {
    /// Creates a new index buffer state.
    const fn new(handle: BufferHandle, count: i32, size: i32) -> Self {
        Self {
            handle,
            count,
            size,
        }
    }

    /// Creates a full range starting from the beginning of the buffer.
    const fn to_range(self) -> BufferRange {
        BufferRange::new(self.handle, 0, self.size)
    }

    /// Creates a range starting from the beginning of the buffer, with the
    /// specified size.
    const fn to_range_sized(self, size: i32) -> BufferRange {
        BufferRange::new(self.handle, 0, size)
    }
}

/// Gets the number of complete primitives that can be formed with a given
/// vertex count, for a given topology.
///
/// Mirrors C# `VtgAsComputeContext.GetPrimitivesCount`.
#[must_use]
pub fn get_primitives_count(primitive_type: PrimitiveTopology, count: i32) -> i32 {
    match primitive_type {
        PrimitiveTopology::Lines => count / 2,
        PrimitiveTopology::LinesAdjacency => count / 4,
        PrimitiveTopology::LineLoop => {
            if count > 1 {
                count
            } else {
                0
            }
        }
        PrimitiveTopology::LineStrip => (count - 1).max(0),
        PrimitiveTopology::LineStripAdjacency => (count - 3).max(0),
        PrimitiveTopology::Triangles => count / 3,
        PrimitiveTopology::TrianglesAdjacency => count / 6,
        PrimitiveTopology::TriangleStrip
        | PrimitiveTopology::TriangleFan
        | PrimitiveTopology::Polygon => (count - 2).max(0),
        PrimitiveTopology::TriangleStripAdjacency => (count - 2).max(0) / 2,
        PrimitiveTopology::Quads => (count / 4) * 2, // In triangles.
        PrimitiveTopology::QuadStrip => ((count - 2) / 2).max(0) * 2, // In triangles.
        _ => count,
    }
}

/// Gets the total of vertices that a single primitive has, for the specified
/// topology.
///
/// Mirrors C# `VtgAsComputeContext.GetVerticesPerPrimitive`.
const fn get_vertices_per_primitive(primitive_type: PrimitiveTopology) -> i32 {
    match primitive_type {
        PrimitiveTopology::Lines | PrimitiveTopology::LineLoop | PrimitiveTopology::LineStrip => 2,
        PrimitiveTopology::LinesAdjacency | PrimitiveTopology::LineStripAdjacency => 4,
        PrimitiveTopology::Triangles
        | PrimitiveTopology::TriangleStrip
        | PrimitiveTopology::TriangleFan
        | PrimitiveTopology::Polygon => 3,
        PrimitiveTopology::TrianglesAdjacency | PrimitiveTopology::TriangleStripAdjacency => 6,
        PrimitiveTopology::Quads | PrimitiveTopology::QuadStrip => 3, // 2 triangles.
        _ => 1,
    }
}

/// Builds the index data that maps linear indices to ones of the specified
/// topology, building complete primitives.
///
/// Mirrors the data generation part of C#
/// `VtgAsComputeContext.CreateTopologyRemapBuffer`.
fn build_topology_remap_data(topology: PrimitiveTopology, count: i32) -> Vec<i32> {
    // Size can't be zero as creating zero sized buffers is invalid.
    let length = (get_primitives_count(topology, count) * get_vertices_per_primitive(topology))
        .max(1) as usize;
    let mut data = vec![0i32; length];

    match topology {
        PrimitiveTopology::Points
        | PrimitiveTopology::Lines
        | PrimitiveTopology::LinesAdjacency
        | PrimitiveTopology::Triangles
        | PrimitiveTopology::TrianglesAdjacency
        | PrimitiveTopology::Patches => {
            for (index, value) in data.iter_mut().enumerate() {
                *value = index as i32;
            }
        }
        PrimitiveTopology::LineLoop => {
            *data.last_mut().expect("remap data is never empty") = 0;

            let mut index = 0usize;
            while index < ((data.len() - 1) & !1) {
                data[index] = (index >> 1) as i32;
                data[index + 1] = (index >> 1) as i32 + 1;
                index += 2;
            }
        }
        PrimitiveTopology::LineStrip => {
            let mut index = 0usize;
            while index < ((data.len() - 1) & !1) {
                data[index] = (index >> 1) as i32;
                data[index + 1] = (index >> 1) as i32 + 1;
                index += 2;
            }
        }
        PrimitiveTopology::TriangleStrip => {
            let ts_triangles_count = data.len() / 3;
            let mut ts_out_index = 3i32;

            if ts_triangles_count > 0 {
                data[0] = 0;
                data[1] = 1;
                data[2] = 2;
            }

            for tri in 1..ts_triangles_count {
                let base_index = tri * 3;

                if (tri & 1) != 0 {
                    data[base_index] = ts_out_index - 1;
                    data[base_index + 1] = ts_out_index - 2;
                    data[base_index + 2] = ts_out_index;
                    ts_out_index += 1;
                } else {
                    data[base_index] = ts_out_index - 2;
                    data[base_index + 1] = ts_out_index - 1;
                    data[base_index + 2] = ts_out_index;
                    ts_out_index += 1;
                }
            }
        }
        PrimitiveTopology::TriangleFan | PrimitiveTopology::Polygon => {
            let tf_triangles_count = data.len() / 3;
            let mut tf_out_index = 1i32;

            let mut index = 0usize;
            while index < tf_triangles_count * 3 {
                data[index] = 0;
                data[index + 1] = tf_out_index;
                tf_out_index += 1;
                data[index + 2] = tf_out_index;
                index += 3;
            }
        }
        PrimitiveTopology::Quads => {
            let q_quads_count = data.len() / 6;

            for quad in 0..q_quads_count {
                let index = quad * 6;
                let q_index = (quad * 4) as i32;

                data[index] = q_index;
                data[index + 1] = q_index + 1;
                data[index + 2] = q_index + 2;
                data[index + 3] = q_index;
                data[index + 4] = q_index + 2;
                data[index + 5] = q_index + 3;
            }
        }
        PrimitiveTopology::QuadStrip => {
            let qs_quads_count = data.len() / 6;

            if qs_quads_count > 0 {
                data[0] = 0;
                data[1] = 1;
                data[2] = 2;
                data[3] = 0;
                data[4] = 2;
                data[5] = 3;
            }

            for quad in 1..qs_quads_count {
                let index = quad * 6;
                let q_index = (quad * 2) as i32;

                data[index] = q_index + 1;
                data[index + 1] = q_index;
                data[index + 2] = q_index + 2;
                data[index + 3] = q_index + 1;
                data[index + 4] = q_index + 2;
                data[index + 5] = q_index + 3;
            }
        }
        PrimitiveTopology::LineStripAdjacency => {
            let mut index = 0usize;
            while index + 4 <= data.len() && index < ((data.len() - 3) & !3) {
                let l_index = (index >> 2) as i32;

                data[index] = l_index;
                data[index + 1] = l_index + 1;
                data[index + 2] = l_index + 2;
                data[index + 3] = l_index + 3;
                index += 4;
            }
        }
        PrimitiveTopology::TriangleStripAdjacency => {
            let tsa_triangles_count = data.len() / 6;
            let mut tsa_out_index = 6i32;

            if tsa_triangles_count > 0 {
                data[0] = 0;
                data[1] = 1;
                data[2] = 2;
                data[3] = 3;
                data[4] = 4;
                data[5] = 5;
            }

            for tri in 1..tsa_triangles_count {
                let base_index = tri * 6;

                if (tri & 1) != 0 {
                    data[base_index] = tsa_out_index - 2;
                    data[base_index + 1] = tsa_out_index - 1;
                    data[base_index + 2] = tsa_out_index - 4;
                    data[base_index + 3] = tsa_out_index - 3;
                    data[base_index + 4] = tsa_out_index;
                    tsa_out_index += 1;
                    data[base_index + 5] = tsa_out_index;
                    tsa_out_index += 1;
                } else {
                    data[base_index] = tsa_out_index - 4;
                    data[base_index + 1] = tsa_out_index - 3;
                    data[base_index + 2] = tsa_out_index - 2;
                    data[base_index + 3] = tsa_out_index - 1;
                    data[base_index + 4] = tsa_out_index;
                    tsa_out_index += 1;
                    data[base_index + 5] = tsa_out_index;
                    tsa_out_index += 1;
                }
            }
        }
    }

    data
}

/// Vertex, tessellation and geometry as compute shader context.
///
/// Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ComputeDraw.VtgAsComputeContext`.
pub struct VtgAsComputeContext<R: Renderer> {
    /// Buffer texture caches: index 0 is the index buffer, index 1 the
    /// topology remap buffer, and `2 + n` the vertex buffer texture for
    /// attribute `n` (C# `_bufferTextures`).
    buffer_textures: [Option<BufferTextureCache<R>>; constants::TOTAL_VERTEX_BUFFERS + 2],
    dummy_buffer: BufferHandle,
    vertex_data_buffer: Buffer,
    geometry_vertex_data_buffer: Buffer,
    geometry_index_data_buffer: Buffer,
    sequential_index_buffer: BufferHandle,
    sequential_index_buffer_count: i32,
    topology_remap_buffers: HashMap<PrimitiveTopology, IndexBuffer>,
    /// Vertex information buffer updater (C# `VertexInfoBufferUpdater`
    /// property).
    pub vertex_info_buffer_updater: VertexInfoBufferUpdater,
    /// Dummy sampler bound alongside the buffer textures. Rust-only: C#
    /// passes a `null` sampler to `SetTextureAndSampler`, but the Rust GAL
    /// requires a concrete sampler reference; backends ignore the sampler
    /// for buffer textures.
    dummy_sampler: Option<R::Sampler>,
}

impl<R: Renderer> VtgAsComputeContext<R> {
    /// Creates a new instance of the vertex, tessellation and geometry as
    /// compute shader context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer_textures: std::array::from_fn(|_| None),
            dummy_buffer: BufferHandle::NULL,
            vertex_data_buffer: Buffer::NULL,
            geometry_vertex_data_buffer: Buffer::NULL,
            geometry_index_data_buffer: Buffer::NULL,
            sequential_index_buffer: BufferHandle::NULL,
            sequential_index_buffer_count: 0,
            topology_remap_buffers: HashMap::new(),
            vertex_info_buffer_updater: VertexInfoBufferUpdater::new(),
            dummy_sampler: None,
        }
    }

    /// Gets a cached or creates a new buffer that can be used to map linear
    /// indices to ones of a specified topology, and build complete
    /// primitives.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetOrCreateTopologyRemapBuffer`.
    pub fn get_or_create_topology_remap_buffer(
        &mut self,
        renderer: &R,
        topology: PrimitiveTopology,
        count: i32,
    ) -> BufferRange {
        let existing = self.topology_remap_buffers.get(&topology).copied();

        if let Some(buffer) = existing {
            if buffer.count >= count {
                return buffer.to_range_sized(
                    (get_primitives_count(topology, count) * get_vertices_per_primitive(topology))
                        .max(1)
                        * SIZEOF_U32,
                );
            }

            if buffer.handle != BufferHandle::NULL {
                renderer.delete_buffer(buffer.handle);
            }
        }

        let buffer = Self::create_topology_remap_buffer(renderer, topology, count);
        self.topology_remap_buffers.insert(topology, buffer);

        buffer.to_range()
    }

    /// Creates a new topology remap buffer.
    ///
    /// Mirrors C# `VtgAsComputeContext.CreateTopologyRemapBuffer`.
    fn create_topology_remap_buffer(
        renderer: &R,
        topology: PrimitiveTopology,
        count: i32,
    ) -> IndexBuffer {
        let data = build_topology_remap_data(topology, count);

        // SAFETY: `i32` has no padding and a stricter alignment than `u8`, so
        // reinterpreting the element storage as bytes is always valid.
        let data_bytes = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().cast::<u8>(),
                data.len() * core::mem::size_of::<i32>(),
            )
        };

        let buffer = renderer.create_buffer(data_bytes.len() as i32, BufferAccess::DEVICE_MEMORY);
        renderer.set_buffer_data(buffer, 0, data_bytes);

        IndexBuffer::new(buffer, count, data_bytes.len() as i32)
    }

    /// Gets a buffer texture with a given format, for the given index, along
    /// with the dummy sampler to bind with it.
    ///
    /// Mirrors C# `VtgAsComputeContext.EnsureBufferTexture`; the sampler is
    /// Rust-only (C# binds a `null` sampler, which the Rust GAL cannot
    /// express).
    pub fn ensure_buffer_texture(
        &mut self,
        renderer: &R,
        index: usize,
        format: Format,
    ) -> (&R::Texture, &R::Sampler) {
        let sampler: &R::Sampler = self.dummy_sampler.get_or_insert_with(|| {
            renderer.create_sampler(SamplerCreateInfo::create(
                MinFilter::Nearest,
                MagFilter::Nearest,
            ))
        });

        let texture = self.buffer_textures[index]
            .get_or_insert_with(BufferTextureCache::new)
            .get(renderer, format);

        (texture, sampler)
    }

    /// Gets the offset and size of usable storage on the output vertex
    /// buffer.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetVertexDataBuffer`.
    pub fn get_vertex_data_buffer(
        &mut self,
        renderer: &R,
        capabilities: &Capabilities,
        size: i32,
    ) -> (i32, i32) {
        Self::ensure_buffer(renderer, capabilities, &mut self.vertex_data_buffer, size)
    }

    /// Gets the offset and size of usable storage on the output geometry
    /// shader vertex buffer.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetGeometryVertexDataBuffer`.
    pub fn get_geometry_vertex_data_buffer(
        &mut self,
        renderer: &R,
        capabilities: &Capabilities,
        size: i32,
    ) -> (i32, i32) {
        Self::ensure_buffer(
            renderer,
            capabilities,
            &mut self.geometry_vertex_data_buffer,
            size,
        )
    }

    /// Gets the offset and size of usable storage on the output geometry
    /// shader index buffer.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetGeometryIndexDataBuffer`.
    pub fn get_geometry_index_data_buffer(
        &mut self,
        renderer: &R,
        capabilities: &Capabilities,
        size: i32,
    ) -> (i32, i32) {
        Self::ensure_buffer(
            renderer,
            capabilities,
            &mut self.geometry_index_data_buffer,
            size,
        )
    }

    /// Gets a range of the output vertex buffer for binding.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetVertexDataBufferRange`.
    #[must_use]
    pub const fn get_vertex_data_buffer_range(
        &self,
        offset: i32,
        size: i32,
        write: bool,
    ) -> BufferRange {
        BufferRange::with_write(self.vertex_data_buffer.handle, offset, size, write)
    }

    /// Gets a range of the output geometry shader vertex buffer for binding.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetGeometryVertexDataBufferRange`.
    #[must_use]
    pub const fn get_geometry_vertex_data_buffer_range(
        &self,
        offset: i32,
        size: i32,
        write: bool,
    ) -> BufferRange {
        BufferRange::with_write(self.geometry_vertex_data_buffer.handle, offset, size, write)
    }

    /// Gets a range of the output geometry shader index buffer for binding.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetGeometryIndexDataBufferRange`.
    #[must_use]
    pub const fn get_geometry_index_data_buffer_range(
        &self,
        offset: i32,
        size: i32,
        write: bool,
    ) -> BufferRange {
        BufferRange::with_write(self.geometry_index_data_buffer.handle, offset, size, write)
    }

    /// Gets the range for a dummy 16 bytes buffer, filled with zeros.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetDummyBufferRange`.
    pub fn get_dummy_buffer_range(&mut self, renderer: &R) -> BufferRange {
        if self.dummy_buffer == BufferHandle::NULL {
            self.dummy_buffer =
                renderer.create_buffer(DUMMY_BUFFER_SIZE, BufferAccess::DEVICE_MEMORY);
            renderer
                .pipeline()
                .clear_buffer(self.dummy_buffer, 0, DUMMY_BUFFER_SIZE, 0);
        }

        BufferRange::new(self.dummy_buffer, 0, DUMMY_BUFFER_SIZE)
    }

    /// Gets the range for a sequential index buffer, with ever incrementing
    /// index values.
    ///
    /// Mirrors C# `VtgAsComputeContext.GetSequentialIndexBuffer`.
    pub fn get_sequential_index_buffer(&mut self, renderer: &R, count: i32) -> BufferHandle {
        if self.sequential_index_buffer_count < count {
            if self.sequential_index_buffer != BufferHandle::NULL {
                renderer.delete_buffer(self.sequential_index_buffer);
            }

            self.sequential_index_buffer =
                renderer.create_buffer(count * SIZEOF_U32, BufferAccess::DEVICE_MEMORY);
            self.sequential_index_buffer_count = count;

            let data: Vec<i32> = (0..count).collect();

            // SAFETY: `i32` has no padding and a stricter alignment than
            // `u8`, so reinterpreting the element storage as bytes is always
            // valid.
            let data_bytes = unsafe {
                std::slice::from_raw_parts(
                    data.as_ptr().cast::<u8>(),
                    data.len() * core::mem::size_of::<i32>(),
                )
            };

            renderer.set_buffer_data(self.sequential_index_buffer, 0, data_bytes);
        }

        self.sequential_index_buffer
    }

    /// Ensures that a buffer exists, is large enough, and allocates a
    /// sub-region of the specified size inside the buffer.
    ///
    /// Mirrors C# `VtgAsComputeContext.EnsureBuffer`.
    fn ensure_buffer(
        renderer: &R,
        capabilities: &Capabilities,
        buffer: &mut Buffer,
        size: i32,
    ) -> (i32, i32) {
        let new_size = buffer.offset + size;

        if buffer.size < new_size {
            if buffer.handle != BufferHandle::NULL {
                renderer.delete_buffer(buffer.handle);
            }

            buffer.handle = renderer.create_buffer(new_size, BufferAccess::DEVICE_MEMORY);
            buffer.size = new_size;
        }

        let offset = buffer.offset;

        buffer.offset =
            bit_utils::align_up_i32(new_size, capabilities.storage_buffer_offset_alignment);

        (offset, size)
    }

    /// Frees all buffer sub-regions that were previously allocated.
    ///
    /// Mirrors C# `VtgAsComputeContext.FreeBuffers`.
    pub const fn free_buffers(&mut self) {
        self.vertex_data_buffer.offset = 0;
        self.geometry_vertex_data_buffer.offset = 0;
        self.geometry_index_data_buffer.offset = 0;
    }

    /// Releases all host resources owned by the context.
    ///
    /// Mirrors C# `VtgAsComputeContext.Dispose`, and additionally releases
    /// the vertex info buffer and the Rust-only dummy sampler (C# leaves the
    /// updater's buffer to renderer teardown).
    pub fn dispose(&mut self, renderer: &R) {
        for slot in &mut self.buffer_textures {
            if let Some(cache) = slot.as_mut() {
                cache.dispose();
            }
            *slot = None;
        }

        Self::destroy_if_not_null(renderer, &mut self.dummy_buffer);
        Self::destroy_if_not_null(renderer, &mut self.vertex_data_buffer.handle);
        Self::destroy_if_not_null(renderer, &mut self.geometry_vertex_data_buffer.handle);
        Self::destroy_if_not_null(renderer, &mut self.geometry_index_data_buffer.handle);
        Self::destroy_if_not_null(renderer, &mut self.sequential_index_buffer);

        for index_buffer in self.topology_remap_buffers.values() {
            renderer.delete_buffer(index_buffer.handle);
        }

        self.topology_remap_buffers.clear();

        self.vertex_info_buffer_updater.dispose(renderer);
        self.dummy_sampler = None;
    }

    /// Deletes a buffer if the handle is valid (not null), then sets the
    /// handle to null.
    ///
    /// Mirrors C# `VtgAsComputeContext.DestroyIfNotNull`.
    fn destroy_if_not_null(renderer: &R, handle: &mut BufferHandle) {
        if *handle != BufferHandle::NULL {
            renderer.delete_buffer(*handle);
            *handle = BufferHandle::NULL;
        }
    }
}

impl<R: Renderer> Default for VtgAsComputeContext<R> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use ryujinx_graphics_gal::BackendRenderer;

    fn caps() -> Capabilities {
        MockRenderer.get_capabilities()
    }

    // -- get_primitives_count --

    #[test]
    fn primitives_count_all_topologies() {
        use PrimitiveTopology as T;

        assert_eq!(get_primitives_count(T::Points, 5), 5);
        assert_eq!(get_primitives_count(T::Lines, 7), 3);
        assert_eq!(get_primitives_count(T::LinesAdjacency, 9), 2);
        assert_eq!(get_primitives_count(T::LineLoop, 1), 0);
        assert_eq!(get_primitives_count(T::LineLoop, 4), 4);
        assert_eq!(get_primitives_count(T::LineStrip, 0), 0);
        assert_eq!(get_primitives_count(T::LineStrip, 4), 3);
        assert_eq!(get_primitives_count(T::LineStripAdjacency, 2), 0);
        assert_eq!(get_primitives_count(T::LineStripAdjacency, 6), 3);
        assert_eq!(get_primitives_count(T::Triangles, 8), 2);
        assert_eq!(get_primitives_count(T::TrianglesAdjacency, 13), 2);
        assert_eq!(get_primitives_count(T::TriangleStrip, 1), 0);
        assert_eq!(get_primitives_count(T::TriangleStrip, 5), 3);
        assert_eq!(get_primitives_count(T::TriangleFan, 6), 4);
        assert_eq!(get_primitives_count(T::Polygon, 6), 4);
        assert_eq!(get_primitives_count(T::TriangleStripAdjacency, 8), 3);
        assert_eq!(get_primitives_count(T::Quads, 9), 4); // 2 quads = 4 triangles.
        assert_eq!(get_primitives_count(T::QuadStrip, 1), 0);
        assert_eq!(get_primitives_count(T::QuadStrip, 6), 4); // 2 quads = 4 triangles.
        assert_eq!(get_primitives_count(T::Patches, 11), 11);
    }

    #[test]
    fn primitives_count_never_negative_for_strips() {
        use PrimitiveTopology as T;
        for topology in [
            T::LineStrip,
            T::LineStripAdjacency,
            T::TriangleStrip,
            T::TriangleFan,
            T::Polygon,
            T::TriangleStripAdjacency,
            T::QuadStrip,
        ] {
            for count in 0..8 {
                assert!(
                    get_primitives_count(topology, count) >= 0,
                    "{topology:?} count {count}"
                );
            }
        }
    }

    // -- get_vertices_per_primitive --

    #[test]
    fn vertices_per_primitive_all_topologies() {
        use PrimitiveTopology as T;

        assert_eq!(get_vertices_per_primitive(T::Points), 1);
        assert_eq!(get_vertices_per_primitive(T::Lines), 2);
        assert_eq!(get_vertices_per_primitive(T::LineLoop), 2);
        assert_eq!(get_vertices_per_primitive(T::LineStrip), 2);
        assert_eq!(get_vertices_per_primitive(T::LinesAdjacency), 4);
        assert_eq!(get_vertices_per_primitive(T::LineStripAdjacency), 4);
        assert_eq!(get_vertices_per_primitive(T::Triangles), 3);
        assert_eq!(get_vertices_per_primitive(T::TriangleStrip), 3);
        assert_eq!(get_vertices_per_primitive(T::TriangleFan), 3);
        assert_eq!(get_vertices_per_primitive(T::Polygon), 3);
        assert_eq!(get_vertices_per_primitive(T::TrianglesAdjacency), 6);
        assert_eq!(get_vertices_per_primitive(T::TriangleStripAdjacency), 6);
        assert_eq!(get_vertices_per_primitive(T::Quads), 3);
        assert_eq!(get_vertices_per_primitive(T::QuadStrip), 3);
        assert_eq!(get_vertices_per_primitive(T::Patches), 1);
    }

    // -- build_topology_remap_data --

    #[test]
    fn remap_data_linear_topologies_are_identity() {
        let data = build_topology_remap_data(PrimitiveTopology::Triangles, 6);
        assert_eq!(data, vec![0, 1, 2, 3, 4, 5]);

        let data = build_topology_remap_data(PrimitiveTopology::Lines, 4);
        assert_eq!(data, vec![0, 1, 2, 3]);
    }

    #[test]
    fn remap_data_is_never_empty() {
        // Zero primitives still produces one (zeroed) element, as zero sized
        // buffers are invalid.
        let data = build_topology_remap_data(PrimitiveTopology::Triangles, 0);
        assert_eq!(data, vec![0]);
    }

    #[test]
    fn remap_data_line_loop() {
        // 4 vertices -> 4 lines of 2 indices. The C# fill loop stops at
        // `(len - 1) & ~1`, leaving the final pair at its initial value
        // (the explicit `data[^1] = 0` plus the unwritten zero); the port
        // mirrors that exactly.
        let data = build_topology_remap_data(PrimitiveTopology::LineLoop, 4);
        assert_eq!(data, vec![0, 1, 1, 2, 2, 3, 0, 0]);
    }

    #[test]
    fn remap_data_line_strip() {
        // 4 vertices -> 3 lines. As with LineLoop, the C# loop bound
        // `(len - 1) & ~1` excludes the final pair, which stays zeroed.
        let data = build_topology_remap_data(PrimitiveTopology::LineStrip, 4);
        assert_eq!(data, vec![0, 1, 1, 2, 0, 0]);
    }

    #[test]
    fn remap_data_triangle_strip_alternates_winding() {
        // 5 vertices -> 3 triangles; odd triangles swap the leading pair to
        // preserve winding.
        let data = build_topology_remap_data(PrimitiveTopology::TriangleStrip, 5);
        assert_eq!(data, vec![0, 1, 2, 2, 1, 3, 2, 3, 4]);
    }

    #[test]
    fn remap_data_triangle_fan() {
        // 5 vertices -> 3 triangles, all sharing vertex 0.
        let data = build_topology_remap_data(PrimitiveTopology::TriangleFan, 5);
        assert_eq!(data, vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);
    }

    #[test]
    fn remap_data_quads() {
        // 8 vertices -> 2 quads -> 4 triangles.
        let data = build_topology_remap_data(PrimitiveTopology::Quads, 8);
        assert_eq!(data, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
    }

    #[test]
    fn remap_data_quad_strip() {
        // 6 vertices -> 2 quads -> 4 triangles; subsequent quads share an
        // edge with the previous one.
        let data = build_topology_remap_data(PrimitiveTopology::QuadStrip, 6);
        assert_eq!(data, vec![0, 1, 2, 0, 2, 3, 3, 2, 4, 3, 4, 5]);
    }

    #[test]
    fn remap_data_line_strip_adjacency() {
        // 6 vertices -> 3 lines of 4 indices (with adjacency). The C# loop
        // bound `(len - 3) & ~3` excludes the final group, which stays
        // zeroed; the port mirrors that exactly.
        let data = build_topology_remap_data(PrimitiveTopology::LineStripAdjacency, 6);
        assert_eq!(data, vec![0, 1, 2, 3, 1, 2, 3, 4, 0, 0, 0, 0]);
    }

    #[test]
    fn remap_data_triangle_strip_adjacency() {
        // 8 vertices -> 3 triangles of 6 indices (with adjacency).
        let data = build_topology_remap_data(PrimitiveTopology::TriangleStripAdjacency, 8);
        assert_eq!(
            data,
            vec![0, 1, 2, 3, 4, 5, 4, 5, 2, 3, 6, 7, 4, 5, 6, 7, 8, 9]
        );
    }

    // -- Topology remap buffer cache --

    #[test]
    fn topology_remap_buffer_range_sizes() {
        let renderer = MockRenderer;
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        // First request creates the buffer and returns the full range:
        // 4 triangles * 3 vertices * 4 bytes.
        let range = ctx.get_or_create_topology_remap_buffer(&renderer, PrimitiveTopology::Quads, 8);
        assert_eq!(range.size, 4 * 3 * 4);

        // A smaller request reuses the cached buffer with a clamped size:
        // 2 triangles * 3 vertices * 4 bytes.
        let range = ctx.get_or_create_topology_remap_buffer(&renderer, PrimitiveTopology::Quads, 4);
        assert_eq!(range.size, 2 * 3 * 4);

        // A larger request recreates the buffer.
        let range =
            ctx.get_or_create_topology_remap_buffer(&renderer, PrimitiveTopology::Quads, 16);
        assert_eq!(range.size, 8 * 3 * 4);
    }

    #[test]
    fn topology_remap_buffer_zero_count_is_never_empty() {
        let renderer = MockRenderer;
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        let range =
            ctx.get_or_create_topology_remap_buffer(&renderer, PrimitiveTopology::Triangles, 0);
        assert_eq!(range.size, 4);
    }

    // -- Output buffer sub-allocation --

    #[test]
    fn ensure_buffer_bump_allocates_aligned_regions() {
        let renderer = MockRenderer;
        let capabilities = caps();
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        let alignment = capabilities.storage_buffer_offset_alignment;
        assert_eq!(alignment, 256);

        let (offset, size) = ctx.get_vertex_data_buffer(&renderer, &capabilities, 100);
        assert_eq!((offset, size), (0, 100));

        // The next region starts at the storage buffer alignment.
        let (offset, size) = ctx.get_vertex_data_buffer(&renderer, &capabilities, 100);
        assert_eq!((offset, size), (256, 100));

        // A third allocation starts at align_up(256 + 100, 256) = 512.
        let (offset, size) = ctx.get_vertex_data_buffer(&renderer, &capabilities, 700);
        assert_eq!((offset, size), (512, 700));
    }

    #[test]
    fn free_buffers_resets_offsets() {
        let renderer = MockRenderer;
        let capabilities = caps();
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        ctx.get_vertex_data_buffer(&renderer, &capabilities, 64);
        ctx.get_geometry_vertex_data_buffer(&renderer, &capabilities, 64);
        ctx.get_geometry_index_data_buffer(&renderer, &capabilities, 64);

        ctx.free_buffers();

        // After freeing, allocations start at offset 0 again.
        assert_eq!(
            ctx.get_vertex_data_buffer(&renderer, &capabilities, 32),
            (0, 32)
        );
        assert_eq!(
            ctx.get_geometry_vertex_data_buffer(&renderer, &capabilities, 32),
            (0, 32)
        );
        assert_eq!(
            ctx.get_geometry_index_data_buffer(&renderer, &capabilities, 32),
            (0, 32)
        );
    }

    #[test]
    fn buffer_ranges_carry_offset_size_and_write_flag() {
        let ctx = VtgAsComputeContext::<MockRenderer>::new();

        let range = ctx.get_vertex_data_buffer_range(16, 32, true);
        assert_eq!(range.offset, 16);
        assert_eq!(range.size, 32);
        assert!(range.write);

        let range = ctx.get_geometry_vertex_data_buffer_range(0, 8, false);
        assert!(!range.write);

        let range = ctx.get_geometry_index_data_buffer_range(4, 12, true);
        assert_eq!((range.offset, range.size), (4, 12));
    }

    #[test]
    fn dummy_buffer_range_is_16_bytes() {
        let renderer = MockRenderer;
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        let range = ctx.get_dummy_buffer_range(&renderer);
        assert_eq!(range.offset, 0);
        assert_eq!(range.size, DUMMY_BUFFER_SIZE);
    }

    #[test]
    fn dispose_clears_all_state() {
        let renderer = MockRenderer;
        let capabilities = caps();
        let mut ctx = VtgAsComputeContext::<MockRenderer>::new();

        ctx.get_vertex_data_buffer(&renderer, &capabilities, 64);
        ctx.get_or_create_topology_remap_buffer(&renderer, PrimitiveTopology::Triangles, 3);
        ctx.ensure_buffer_texture(&renderer, 0, Format::R32Uint);
        ctx.get_sequential_index_buffer(&renderer, 8);

        ctx.dispose(&renderer);

        assert!(ctx.topology_remap_buffers.is_empty());
        assert!(ctx.dummy_sampler.is_none());
        assert_eq!(ctx.vertex_data_buffer.handle, BufferHandle::NULL);
        assert_eq!(ctx.sequential_index_buffer, BufferHandle::NULL);
        assert!(ctx.buffer_textures.iter().all(Option::is_none));
    }
}
