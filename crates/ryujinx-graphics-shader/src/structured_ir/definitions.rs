// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Data definitions used by the structured IR and code generation backends.

#![allow(clippy::missing_const_for_fn)]

use crate::descriptors::SetBindingPair;
use crate::enums::{BufferUsageFlags, SamplerType, TextureFormat, TextureUsageFlags};
use crate::ir::{IoVariable, StorageKind};
use crate::translation::aggregate_type::AggregateType;

// ---------------------------------------------------------------------------
// IoDefinition
// ---------------------------------------------------------------------------

/// Identifies a single shader I/O variable at a specific location/component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IoDefinition {
    /// Storage kind (input, output, etc.).
    pub storage_kind: StorageKind,
    /// The I/O variable.
    pub io_variable: IoVariable,
    /// Attribute location (0 when not per-location).
    pub location: i32,
    /// Component index (0 when not per-component).
    pub component: i32,
}

impl IoDefinition {
    /// Creates a new I/O definition.
    #[must_use]
    pub const fn new(
        storage_kind: StorageKind,
        io_variable: IoVariable,
        location: i32,
        component: i32,
    ) -> Self {
        Self {
            storage_kind,
            io_variable,
            location,
            component,
        }
    }

    /// Creates an I/O definition with default location and component.
    #[must_use]
    pub const fn simple(storage_kind: StorageKind, io_variable: IoVariable) -> Self {
        Self::new(storage_kind, io_variable, 0, 0)
    }
}

impl std::fmt::Display for IoDefinition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}.{:?}.{}.{}",
            self.storage_kind, self.io_variable, self.location, self.component
        )
    }
}

// ---------------------------------------------------------------------------
// MemoryDefinition
// ---------------------------------------------------------------------------

/// A local or shared memory declaration.
#[derive(Debug, Clone)]
pub struct MemoryDefinition {
    /// Variable name for code generation.
    pub name: String,
    /// Element type.
    pub mem_type: AggregateType,
    /// Array length (1 for scalar).
    pub array_length: i32,
}

impl MemoryDefinition {
    /// Creates a new memory definition.
    #[must_use]
    pub fn new(name: String, mem_type: AggregateType, array_length: i32) -> Self {
        Self {
            name,
            mem_type,
            array_length,
        }
    }
}

// ---------------------------------------------------------------------------
// BufferLayout
// ---------------------------------------------------------------------------

/// Uniform/storage buffer memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferLayout {
    /// std140 layout (uniform buffers).
    Std140,
    /// std430 layout (storage buffers).
    Std430,
}

// ---------------------------------------------------------------------------
// StructureField / StructureType
// ---------------------------------------------------------------------------

/// A single field within a structure type.
#[derive(Debug, Clone)]
pub struct StructureField {
    /// Element type.
    pub field_type: AggregateType,
    /// Field name for code generation.
    pub name: String,
    /// Array length (1 for scalar).
    pub array_length: i32,
}

impl StructureField {
    /// Creates a new structure field.
    #[must_use]
    pub fn new(field_type: AggregateType, name: String, array_length: i32) -> Self {
        Self {
            field_type,
            name,
            array_length,
        }
    }
}

/// A structured type (collection of fields).
#[derive(Debug, Clone)]
pub struct StructureType {
    /// Fields in declaration order.
    pub fields: Vec<StructureField>,
}

impl StructureType {
    /// Creates a new structure type.
    #[must_use]
    pub fn new(fields: Vec<StructureField>) -> Self {
        Self { fields }
    }
}

// ---------------------------------------------------------------------------
// BufferDefinition
// ---------------------------------------------------------------------------

/// A uniform or storage buffer binding.
#[derive(Debug, Clone)]
pub struct BufferDefinition {
    /// Memory layout.
    pub layout: BufferLayout,
    /// Descriptor set index.
    pub set: i32,
    /// Binding index.
    pub binding: i32,
    /// Variable name for code generation.
    pub name: String,
    /// Structure type.
    pub buffer_type: StructureType,
    /// Usage flags (e.g. [`BufferUsageFlags::WRITE`] for written storage buffers).
    pub flags: BufferUsageFlags,
}

impl BufferDefinition {
    /// Creates a new buffer definition.
    #[must_use]
    pub fn new(
        layout: BufferLayout,
        set: i32,
        binding: i32,
        name: String,
        buffer_type: StructureType,
    ) -> Self {
        Self {
            layout,
            set,
            binding,
            name,
            buffer_type,
            flags: BufferUsageFlags::NONE,
        }
    }

    /// Returns a copy with the given usage flags set.
    #[must_use]
    pub fn with_flags(mut self, flags: BufferUsageFlags) -> Self {
        self.flags |= flags;
        self
    }
}

// ---------------------------------------------------------------------------
// TextureDefinition
// ---------------------------------------------------------------------------

/// A texture or image binding.
#[derive(Debug, Clone)]
pub struct TextureDefinition {
    /// Descriptor set index.
    pub set: i32,
    /// Binding index.
    pub binding: i32,
    /// Array length (1 for non-array).
    pub array_length: i32,
    /// Whether this is a separate sampler.
    pub separate: bool,
    /// Variable name for code generation.
    pub name: String,
    /// Sampler type (dimensionality + flags).
    pub sampler_type: SamplerType,
    /// Image format.
    pub format: TextureFormat,
    /// Usage flags.
    pub flags: TextureUsageFlags,
}

impl TextureDefinition {
    /// Creates a new texture definition with all fields.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        set: i32,
        binding: i32,
        array_length: i32,
        separate: bool,
        name: String,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureUsageFlags,
    ) -> Self {
        Self {
            set,
            binding,
            array_length,
            separate,
            name,
            sampler_type,
            format,
            flags,
        }
    }

    /// Creates a simple texture definition (array length 1, not separate, no flags).
    #[must_use]
    pub fn simple(set: i32, binding: i32, name: String, sampler_type: SamplerType) -> Self {
        Self::new(
            set,
            binding,
            1,
            false,
            name,
            sampler_type,
            TextureFormat::Unknown,
            TextureUsageFlags::NONE,
        )
    }

    /// Returns a copy with the given flag added.
    #[must_use]
    pub fn with_flag(&self, flag: TextureUsageFlags) -> Self {
        Self {
            flags: self.flags | flag,
            ..self.clone()
        }
    }

    /// Returns the `SetBindingPair` for this definition.
    #[must_use]
    pub const fn set_binding_pair(&self) -> SetBindingPair {
        SetBindingPair::new(self.set, self.binding)
    }
}
