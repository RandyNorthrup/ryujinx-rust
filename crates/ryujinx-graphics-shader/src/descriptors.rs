// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Resource descriptor types for shader program metadata.

use std::sync::Arc;

use crate::enums::{
    BufferUsageFlags, SamplerType, TextureFormat, TextureHandleType, TextureUsageFlags,
};
use crate::texture_handle::unpack_offsets;
use crate::translation::handle_expr::HandleExpr;

/// Constant/storage buffer descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferDescriptor {
    /// Descriptor set index.
    pub set: i32,
    /// Binding index within the set.
    pub binding: i32,
    /// Constant buffer slot.
    pub slot: u8,
    /// Storage buffer constant buffer slot.
    pub sb_cb_slot: u8,
    /// Storage buffer constant buffer offset.
    pub sb_cb_offset: u16,
    /// Usage flags.
    pub flags: BufferUsageFlags,
}

impl BufferDescriptor {
    /// Create a buffer descriptor with default storage buffer fields.
    #[must_use]
    pub const fn new(set: i32, binding: i32, slot: u8) -> Self {
        Self {
            set,
            binding,
            slot,
            sb_cb_slot: 0,
            sb_cb_offset: 0,
            flags: BufferUsageFlags::NONE,
        }
    }

    /// Create a buffer descriptor with full storage buffer info.
    #[must_use]
    pub const fn with_storage(
        set: i32,
        binding: i32,
        slot: u8,
        sb_cb_slot: u8,
        sb_cb_offset: u16,
        flags: BufferUsageFlags,
    ) -> Self {
        Self {
            set,
            binding,
            slot,
            sb_cb_slot,
            sb_cb_offset,
            flags,
        }
    }
}

/// Texture/image descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// Descriptor set index.
    pub set: i32,
    /// Binding index within the set.
    pub binding: i32,
    /// Sampler type.
    pub sampler_type: SamplerType,
    /// Texture format (for images).
    pub format: TextureFormat,
    /// Constant buffer slot (-1 if not applicable).
    pub cbuf_slot: i32,
    /// Handle index.
    pub handle_index: i32,
    /// Array length (0 if not an array).
    pub array_length: i32,
    /// Whether this uses a separate sampler.
    pub separate: bool,
    /// Usage flags.
    pub flags: TextureUsageFlags,
    /// How the handle is computed. Only for `TextureHandleType::Computed` handles.
    pub handle_expr: Option<Arc<HandleExpr>>,
}

impl TextureDescriptor {
    /// Create a texture descriptor.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        set: i32,
        binding: i32,
        sampler_type: SamplerType,
        format: TextureFormat,
        cbuf_slot: i32,
        handle_index: i32,
        array_length: i32,
        separate: bool,
        flags: TextureUsageFlags,
    ) -> Self {
        Self {
            set,
            binding,
            sampler_type,
            format,
            cbuf_slot,
            handle_index,
            array_length,
            separate,
            flags,
            handle_expr: None,
        }
    }

    /// The index of the handle expression, for `TextureHandleType::Computed` handles.
    #[must_use]
    pub const fn handle_expr_index(&self) -> Option<i32> {
        match unpack_offsets(self.handle_index) {
            (index, _, TextureHandleType::Computed) => Some(index),
            _ => None,
        }
    }
}

/// A (set, binding) pair.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SetBindingPair {
    /// Descriptor set index.
    pub set_index: i32,
    /// Binding index.
    pub binding: i32,
}

impl SetBindingPair {
    /// Create a new pair.
    #[must_use]
    pub const fn new(set_index: i32, binding: i32) -> Self {
        Self { set_index, binding }
    }
}
