// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader resource property storage.

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::collections::{HashMap, HashSet};

use crate::descriptors::SetBindingPair;
use crate::enums::{BufferUsageFlags, TextureFormat};
use crate::gpu_accessor::GpuAccessor;
use crate::translation::aggregate_type::AggregateType;

use super::definitions::{BufferDefinition, MemoryDefinition, TextureDefinition};

/// Tracks all buffer, texture, image, and memory bindings used by a shader.
#[derive(Debug, Clone)]
pub struct ShaderProperties {
    constant_buffers: HashMap<i32, BufferDefinition>,
    storage_buffers: HashMap<i32, BufferDefinition>,
    textures: HashMap<SetBindingPair, TextureDefinition>,
    images: HashMap<SetBindingPair, TextureDefinition>,
    local_memories: HashMap<i32, MemoryDefinition>,
    shared_memories: HashMap<i32, MemoryDefinition>,
    /// Internal shared-memory declaration IDs that must remain in native
    /// on-chip `Workgroup` storage even when guest shared memory spills to BDA.
    native_shared_memories: HashSet<i32>,
}

impl ShaderProperties {
    /// Creates an empty property set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            constant_buffers: HashMap::new(),
            storage_buffers: HashMap::new(),
            textures: HashMap::new(),
            images: HashMap::new(),
            local_memories: HashMap::new(),
            shared_memories: HashMap::new(),
            native_shared_memories: HashSet::new(),
        }
    }

    /// Returns the constant buffer bindings.
    #[must_use]
    pub fn constant_buffers(&self) -> &HashMap<i32, BufferDefinition> {
        &self.constant_buffers
    }

    /// Returns the storage buffer bindings.
    #[must_use]
    pub fn storage_buffers(&self) -> &HashMap<i32, BufferDefinition> {
        &self.storage_buffers
    }

    /// Returns the texture bindings.
    #[must_use]
    pub fn textures(&self) -> &HashMap<SetBindingPair, TextureDefinition> {
        &self.textures
    }

    /// Returns the image bindings.
    #[must_use]
    pub fn images(&self) -> &HashMap<SetBindingPair, TextureDefinition> {
        &self.images
    }

    /// Returns the local memory declarations.
    #[must_use]
    pub fn local_memories(&self) -> &HashMap<i32, MemoryDefinition> {
        &self.local_memories
    }

    /// Returns the shared memory declarations.
    #[must_use]
    pub fn shared_memories(&self) -> &HashMap<i32, MemoryDefinition> {
        &self.shared_memories
    }

    /// Adds or updates a constant buffer binding.
    pub fn add_or_update_constant_buffer(&mut self, definition: BufferDefinition) {
        self.constant_buffers.insert(definition.binding, definition);
    }

    /// Adds or updates a storage buffer binding.
    pub fn add_or_update_storage_buffer(&mut self, definition: BufferDefinition) {
        self.storage_buffers.insert(definition.binding, definition);
    }

    /// Marks the storage buffer at `binding` as written (store or atomic).
    pub fn mark_storage_buffer_written(&mut self, binding: i32) {
        if let Some(buf) = self.storage_buffers.get_mut(&binding) {
            buf.flags |= BufferUsageFlags::WRITE;
        }
    }

    /// Adds or updates a texture binding.
    pub fn add_or_update_texture(&mut self, definition: TextureDefinition) {
        let key = definition.set_binding_pair();
        self.textures.insert(key, definition);
    }

    /// Adds or updates an image binding.
    pub fn add_or_update_image(&mut self, definition: TextureDefinition) {
        let key = definition.set_binding_pair();
        self.images.insert(key, definition);
    }

    /// Adds a local memory declaration and returns its id.
    pub fn add_local_memory(&mut self, definition: MemoryDefinition) -> i32 {
        let id = self.local_memories.len() as i32;
        self.local_memories.insert(id, definition);
        id
    }

    /// Adds a shared memory declaration and returns its id.
    pub fn add_shared_memory(&mut self, definition: MemoryDefinition) -> i32 {
        let id = self.shared_memories.len() as i32;
        self.shared_memories.insert(id, definition);
        id
    }

    /// Adds an internal shared-memory declaration that stays in native
    /// `Workgroup` storage (excluded from BDA shared-memory spilling) and
    /// returns its id.
    pub fn add_native_shared_memory(&mut self, definition: MemoryDefinition) -> i32 {
        let id = self.add_shared_memory(definition);
        self.native_shared_memories.insert(id);
        id
    }

    /// Returns `true` if `id` is an internal native-only shared-memory variable.
    #[must_use]
    pub fn is_native_shared_memory(&self, id: i32) -> bool {
        self.native_shared_memories.contains(&id)
    }

    /// Total bytes occupied by internal native-only `Workgroup` shared-memory
    /// variables.
    #[must_use]
    pub fn native_shared_memory_bytes(&self) -> u64 {
        self.native_shared_memories
            .iter()
            .filter_map(|id| self.shared_memories.get(id))
            .map(|m| {
                let elem_bytes = u64::from(
                    (m.mem_type & AggregateType::ELEMENT_TYPE_MASK)
                        .size_in_bytes()
                        .max(4),
                );
                let count = u64::from(u32::try_from(m.array_length.max(1)).unwrap_or(1));
                elem_bytes.saturating_mul(count)
            })
            .sum()
    }

    /// Determines the texture format for an image load/store.
    ///
    /// When the host supports formatted loads, returns an unknown format so the
    /// backend can omit the format qualifier. It still has the component type, as
    /// that has to match the image.
    #[must_use]
    pub fn get_texture_format(
        gpu_accessor: &dyn GpuAccessor,
        handle: i32,
        cbuf_slot: i32,
    ) -> TextureFormat {
        let format = gpu_accessor.query_texture_format(handle, cbuf_slot);
        if gpu_accessor.query_host_supports_image_load_formatted() {
            return format.to_unknown();
        }

        if format == TextureFormat::Unknown {
            tracing::warn!("Unknown format for texture {handle}.");
            return TextureFormat::R8G8B8A8Unorm;
        }
        format
    }

    /// Determines the texture format for an image store (`SUST`).
    ///
    /// Returns an unknown format with the component type of the image whenever
    /// the host supports `shaderStorageImageWriteWithoutFormat` (separate from
    /// formatted loads) rather than baking a fallback `R8G8B8A8Unorm` on
    /// write-only images.
    #[must_use]
    pub fn get_texture_format_for_store(
        gpu_accessor: &dyn GpuAccessor,
        handle: i32,
        cbuf_slot: i32,
    ) -> TextureFormat {
        let format = gpu_accessor.query_texture_format(handle, cbuf_slot);
        if gpu_accessor.query_host_supports_image_store_without_format() {
            return format.to_unknown();
        }

        if format == TextureFormat::Unknown {
            tracing::warn!("Unknown format for texture {handle}.");
            return TextureFormat::R8G8B8A8Unorm;
        }
        format
    }

    /// Determines the texture format for atomic image operations.
    ///
    /// Atomics require an explicit format; defaults to `R32Sint` if the
    /// queried format does not support atomics.
    #[must_use]
    pub fn get_texture_format_atomic(
        gpu_accessor: &dyn GpuAccessor,
        handle: i32,
        cbuf_slot: i32,
    ) -> TextureFormat {
        let format = gpu_accessor.query_texture_format(handle, cbuf_slot);
        if !matches!(format, TextureFormat::R32Sint | TextureFormat::R32Uint) {
            tracing::warn!("Unsupported format for texture {handle}: {format:?}.");
            return TextureFormat::R32Sint;
        }
        format
    }
}

impl Default for ShaderProperties {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct WriteOnlyWithoutFormatAccessor(TextureFormat);

    impl GpuAccessor for WriteOnlyWithoutFormatAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 0)
        }

        fn query_host_supports_image_load_formatted(&self) -> bool {
            false
        }

        fn query_host_supports_image_store_without_format(&self) -> bool {
            true
        }

        fn query_texture_format(&self, _handle: i32, _cbuf_slot: i32) -> TextureFormat {
            self.0
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            1
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            1
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            1
        }
    }

    #[test]
    fn image_store_keeps_unknown_format_when_write_without_format_supported() {
        let gpu = WriteOnlyWithoutFormatAccessor(TextureFormat::Unknown);
        assert_eq!(
            ShaderProperties::get_texture_format_for_store(&gpu, 8, 0),
            TextureFormat::Unknown,
        );
        assert_eq!(
            ShaderProperties::get_texture_format(&gpu, 8, 0),
            TextureFormat::R8G8B8A8Unorm,
        );
    }

    #[test]
    fn image_store_keeps_component_type_when_write_without_format_supported() {
        for (format, expected) in [
            (TextureFormat::R32Uint, TextureFormat::UnknownUint),
            (TextureFormat::R10G10B10A2Uint, TextureFormat::UnknownUint),
            (TextureFormat::R8G8B8A8Sint, TextureFormat::UnknownSint),
            (TextureFormat::R8G8B8A8Unorm, TextureFormat::Unknown),
            (TextureFormat::R16G16B16A16Float, TextureFormat::Unknown),
        ] {
            let gpu = WriteOnlyWithoutFormatAccessor(format);
            let unknown = ShaderProperties::get_texture_format_for_store(&gpu, 8, 0);
            assert_eq!(unknown, expected);
            assert!(unknown.is_unknown());
            assert_eq!(unknown.component_type(), format.component_type());
            assert_eq!(ShaderProperties::get_texture_format(&gpu, 8, 0), format);
        }
    }
}
