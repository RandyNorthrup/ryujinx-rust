// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader resource property storage.

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::collections::HashMap;

use crate::descriptors::SetBindingPair;
use crate::enums::TextureFormat;
use crate::gpu_accessor::GpuAccessor;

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

    /// Determines the texture format for an image load/store.
    ///
    /// When the host supports formatted loads, returns `Unknown` so the
    /// backend can omit the format qualifier.
    #[must_use]
    pub fn get_texture_format(
        gpu_accessor: &dyn GpuAccessor,
        handle: i32,
        cbuf_slot: i32,
    ) -> TextureFormat {
        if gpu_accessor.query_host_supports_image_load_formatted() {
            return TextureFormat::Unknown;
        }

        let format = gpu_accessor.query_texture_format(handle, cbuf_slot);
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
