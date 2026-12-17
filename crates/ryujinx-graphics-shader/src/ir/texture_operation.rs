// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture operation -- an [`Operation`] extended with texture binding metadata.

use super::instruction::Instruction;
use super::operand::Operand;
use super::operation::Operation;
use super::texture_flags::TextureFlags;
use crate::enums::{SamplerType, TextureFormat};

/// Default constant-buffer slot sentinel (not bound).
pub const DEFAULT_CBUF_SLOT: i32 = -1;

/// A texture operation with binding and sampler metadata.
///
/// Wraps an [`Operation`] with additional fields for texture type, format,
/// flags, and descriptor set/binding information.
#[derive(Debug, Clone)]
pub struct TextureOperation {
    /// The underlying IR operation.
    pub op: Operation,
    /// Texture sampler type.
    pub sampler_type: SamplerType,
    /// Texture format (for image operations).
    pub format: TextureFormat,
    /// Texture operation flags.
    pub flags: TextureFlags,
    /// Descriptor set index.
    pub set: i32,
    /// Descriptor binding index.
    pub binding: i32,
    /// Sampler descriptor set index (-1 when not separate).
    pub sampler_set: i32,
    /// Sampler descriptor binding index (-1 when not separate).
    pub sampler_binding: i32,
}

impl TextureOperation {
    /// Creates a new texture operation.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        inst: Instruction,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        set: i32,
        binding: i32,
        comp_index: i32,
        dests: Vec<Operand>,
        sources: Vec<Operand>,
    ) -> Self {
        Self {
            op: Operation::new(inst, comp_index, dests, sources),
            sampler_type,
            format,
            flags,
            set,
            binding,
            sampler_set: -1,
            sampler_binding: -1,
        }
    }

    /// Converts a bindless texture into an array texture with the given
    /// set and binding.
    pub fn turn_into_array(&mut self, set_index: i32, binding: i32) {
        self.flags &= !TextureFlags::BINDLESS;
        self.set = set_index;
        self.binding = binding;
    }

    /// Converts a bindless texture into an array with separate sampler
    /// set/binding.
    pub fn turn_into_array_with_sampler(
        &mut self,
        tex_set: i32,
        tex_binding: i32,
        sampler_set: i32,
        sampler_binding: i32,
    ) {
        self.turn_into_array(tex_set, tex_binding);
        self.sampler_set = sampler_set;
        self.sampler_binding = sampler_binding;
    }

    /// Sets the descriptor set and binding, removing the bindless flag and
    /// the first source (the bindless handle) if present.
    pub fn set_binding(&mut self, set_index: i32, binding: i32) {
        if self.flags.contains(TextureFlags::BINDLESS) {
            self.flags &= !TextureFlags::BINDLESS;
            self.op.remove_source(0);
        }
        self.set = set_index;
        self.binding = binding;
    }

    /// Adds the [`TextureFlags::LOD_LEVEL`] flag.
    pub fn set_lod_level_flag(&mut self) {
        self.flags |= TextureFlags::LOD_LEVEL;
    }

    /// Inserts a source operand at the given index, shifting later sources.
    pub fn insert_source(&mut self, index: usize, operand: Operand) {
        self.op.insert_source(index, operand);
    }

    /// Sets the source operand at the given index.
    pub fn set_source(&mut self, index: usize, operand: Operand) {
        self.op.set_source(index, operand);
    }
}
