// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Attribute offset to `IoVariable` mapping.
//!
//! Maps Maxwell fixed-function attribute byte offsets to the corresponding
//! IR `IoVariable` and provides load/store generation helpers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    dead_code
)]

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{IoVariable, Operand, StorageKind};
use crate::translation::aggregate_type::AggregateType;
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::shader_definitions::ShaderDefinitions;

// ---------------------------------------------------------------------------
// Stage mask
// ---------------------------------------------------------------------------

bitflags::bitflags! {
    /// Bitmask of shader stages where an attribute is valid.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct StagesMask: u8 {
        const NONE = 0;
        const COMPUTE = 1 << 0;
        const VERTEX = 1 << 1;
        const TESSELLATION_CONTROL = 1 << 2;
        const TESSELLATION_EVALUATION = 1 << 3;
        const GEOMETRY = 1 << 4;
        const FRAGMENT = 1 << 5;

        const TESSELLATION = Self::TESSELLATION_CONTROL.bits() | Self::TESSELLATION_EVALUATION.bits();
        const VERTEX_TESSELLATION_GEOMETRY = Self::VERTEX.bits() | Self::TESSELLATION.bits() | Self::GEOMETRY.bits();
        const TESSELLATION_GEOMETRY_FRAGMENT = Self::TESSELLATION.bits() | Self::GEOMETRY.bits() | Self::FRAGMENT.bits();
        const ALL_GRAPHICS = Self::VERTEX.bits() | Self::TESSELLATION.bits() | Self::GEOMETRY.bits() | Self::FRAGMENT.bits();
    }
}

impl StagesMask {
    const fn from_stage(stage: ShaderStage) -> Self {
        Self::from_bits_truncate(1 << (stage as u8))
    }
}

// ---------------------------------------------------------------------------
// Attribute entry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct AttributeEntry {
    base_offset: i32,
    aggregate_type: AggregateType,
    io_variable: IoVariable,
    input_mask: StagesMask,
    output_mask: StagesMask,
}

// ---------------------------------------------------------------------------
// Static attribute tables
// ---------------------------------------------------------------------------

/// Number of entries in the main attribute table.
const MAIN_TABLE_SIZE: usize = 0x400 / 4;
/// Number of entries in the per-patch attribute table.
const PATCH_TABLE_SIZE: usize = 0x200 / 4;

/// Main attribute table, indexed by byte-offset / 4.
static MAIN_TABLE: std::sync::LazyLock<[Option<AttributeEntry>; MAIN_TABLE_SIZE]> =
    std::sync::LazyLock::new(build_main_table);

/// Per-patch attribute table, indexed by byte-offset / 4.
static PATCH_TABLE: std::sync::LazyLock<[Option<AttributeEntry>; PATCH_TABLE_SIZE]> =
    std::sync::LazyLock::new(build_patch_table);

fn build_main_table() -> [Option<AttributeEntry>; MAIN_TABLE_SIZE] {
    let mut table = [None; MAIN_TABLE_SIZE];

    add_entries(
        &mut table,
        0x060,
        AggregateType::S32,
        IoVariable::PrimitiveId,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x064,
        AggregateType::S32,
        IoVariable::Layer,
        StagesMask::FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x068,
        AggregateType::S32,
        IoVariable::ViewportIndex,
        StagesMask::FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x06c,
        AggregateType::FP32,
        IoVariable::PointSize,
        StagesMask::NONE,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x070,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::Position,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x080,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::UserDefined,
        StagesMask::ALL_GRAPHICS,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        32,
        0x400,
    );
    add_entries(
        &mut table,
        0x280,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::FrontColorDiffuse,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x290,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::FrontColorSpecular,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2a0,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::BackColorDiffuse,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2b0,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::BackColorSpecular,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2c0,
        AggregateType::from_bits_truncate(AggregateType::ARRAY.bits() | AggregateType::FP32.bits()),
        IoVariable::ClipDistance,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        8,
        0x400,
    );
    add_entries(
        &mut table,
        0x2e0,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR2.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::PointCoord,
        StagesMask::FRAGMENT,
        StagesMask::NONE,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2e8,
        AggregateType::FP32,
        IoVariable::FogCoord,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2f0,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR2.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::TessellationCoord,
        StagesMask::TESSELLATION_EVALUATION,
        StagesMask::NONE,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2f8,
        AggregateType::S32,
        IoVariable::InstanceId,
        StagesMask::VERTEX,
        StagesMask::NONE,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x2fc,
        AggregateType::S32,
        IoVariable::VertexId,
        StagesMask::VERTEX,
        StagesMask::NONE,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x300,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::TextureCoord,
        StagesMask::TESSELLATION_GEOMETRY_FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x3a0,
        AggregateType::from_bits_truncate(AggregateType::ARRAY.bits() | AggregateType::S32.bits()),
        IoVariable::ViewportMask,
        StagesMask::FRAGMENT,
        StagesMask::VERTEX_TESSELLATION_GEOMETRY,
        1,
        0x400,
    );
    add_entries(
        &mut table,
        0x3fc,
        AggregateType::BOOL,
        IoVariable::FrontFacing,
        StagesMask::FRAGMENT,
        StagesMask::NONE,
        1,
        0x400,
    );

    table
}

fn build_patch_table() -> [Option<AttributeEntry>; PATCH_TABLE_SIZE] {
    let mut table = [None; PATCH_TABLE_SIZE];

    add_entries(
        &mut table,
        0x000,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::TessellationLevelOuter,
        StagesMask::TESSELLATION_EVALUATION,
        StagesMask::TESSELLATION_CONTROL,
        1,
        0x200,
    );
    add_entries(
        &mut table,
        0x010,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR2.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::TessellationLevelInner,
        StagesMask::TESSELLATION_EVALUATION,
        StagesMask::TESSELLATION_CONTROL,
        1,
        0x200,
    );
    add_entries(
        &mut table,
        0x018,
        AggregateType::from_bits_truncate(
            AggregateType::VECTOR4.bits() | AggregateType::FP32.bits(),
        ),
        IoVariable::UserDefined,
        StagesMask::TESSELLATION_EVALUATION,
        StagesMask::TESSELLATION_CONTROL,
        31,
        0x200,
    );

    table
}

fn add_entries<const N: usize>(
    table: &mut [Option<AttributeEntry>; N],
    offset: usize,
    aggregate_type: AggregateType,
    io_variable: IoVariable,
    input_mask: StagesMask,
    output_mask: StagesMask,
    count: usize,
    upper_bound: usize,
) {
    let base_offset = offset as i32;
    let elem_count = get_element_count(aggregate_type);
    let mut off = offset;

    for _ in 0..count {
        for _ in 0..elem_count {
            let idx = off / 4;
            if idx < N && off < upper_bound {
                table[idx] = Some(AttributeEntry {
                    base_offset,
                    aggregate_type,
                    io_variable,
                    input_mask,
                    output_mask,
                });
            }
            off += 4;
            if off >= upper_bound {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Look up the `IoVariable` for an output attribute byte offset.
///
/// Returns `(IoVariable, location)` where location is the array index for
/// per-location outputs (e.g., user-defined varyings).
#[must_use]
pub fn get_io_variable_for_output(
    stage: ShaderStage,
    offset: i32,
    has_per_location: impl Fn(IoVariable, bool) -> bool,
) -> Option<(IoVariable, i32)> {
    let idx = (offset as usize) / 4;
    let entry = MAIN_TABLE.get(idx).copied().flatten()?;

    let stage_mask = StagesMask::from_stage(stage);
    if !entry.output_mask.intersects(stage_mask) {
        return None;
    }

    let location = if has_per_location(entry.io_variable, true) {
        (offset - entry.base_offset) / 16
    } else {
        0
    };

    Some((resolve_io_variable(stage, &entry), location))
}

/// Whether the given stage has a primitive vertex index for inputs.
#[must_use]
pub const fn has_primitive_vertex(stage: ShaderStage, is_output: bool) -> bool {
    if is_output {
        return false;
    }
    matches!(
        stage,
        ShaderStage::TessellationControl
            | ShaderStage::TessellationEvaluation
            | ShaderStage::Geometry
    )
}

/// Whether the given stage needs an invocation ID for outputs.
#[must_use]
pub const fn has_invocation_id(stage: ShaderStage, is_output: bool) -> bool {
    is_output && matches!(stage, ShaderStage::TessellationControl)
}

/// Number of user-defined attribute slots.
pub const USER_ATTRIBUTES_COUNT: i32 = 32;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn resolve_io_variable(stage: ShaderStage, entry: &AttributeEntry) -> IoVariable {
    if entry.io_variable == IoVariable::Position && stage == ShaderStage::Fragment {
        IoVariable::FragmentCoord
    } else {
        entry.io_variable
    }
}

/// Element count from the aggregate type's vector component.
const fn get_element_count(t: AggregateType) -> usize {
    let ec = t.bits() & AggregateType::ELEMENT_COUNT_MASK.bits();
    if ec == AggregateType::VECTOR2.bits() {
        2
    } else if ec == AggregateType::VECTOR3.bits() {
        3
    } else if ec == AggregateType::VECTOR4.bits() {
        4
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// Attribute load / store generation
// ---------------------------------------------------------------------------

/// Generate an IR load for the given attribute byte offset.
pub fn generate_attribute_load(
    context: &mut EmitterContext,
    prim_vertex: Option<Operand>,
    offset: i32,
    is_output: bool,
    is_per_patch: bool,
) -> Operand {
    let table: &[Option<AttributeEntry>] = if is_per_patch {
        &*PATCH_TABLE
    } else {
        &*MAIN_TABLE
    };
    let idx = (offset as usize) / 4;

    let Some(entry) = table.get(idx).copied().flatten() else {
        context.log(&format!("Attribute offset 0x{offset:X} is not valid."));
        return emitter_context::const_val(0);
    };

    let valid_mask = if is_output {
        entry.output_mask
    } else {
        entry.input_mask
    };
    let stage_mask = StagesMask::from_stage(context.definitions.stage);
    if !valid_mask.intersects(stage_mask) {
        context.log(&format!(
            "Attribute offset 0x{offset:X} ({:?}) is not valid for stage {:?}.",
            entry.io_variable, context.definitions.stage
        ));
        return emitter_context::const_val(0);
    }

    if !is_supported_by_host(
        context.gpu_accessor(),
        context.definitions.stage,
        entry.io_variable,
    ) {
        context.log(&format!(
            "Attribute offset 0x{offset:X} ({:?}) is not supported by the host for stage {:?}.",
            entry.io_variable, context.definitions.stage
        ));
        return emitter_context::const_val(0);
    }

    let prim_vertex = prim_vertex.or_else(|| {
        (has_invocation_id(context.definitions.stage, is_output) && !is_per_patch)
            .then(|| context.load_io(StorageKind::Input, IoVariable::InvocationId as i32, None))
    });

    let inner_offset = offset - entry.base_offset;
    let inner_index = inner_offset / 4;

    let storage_kind = if is_per_patch {
        if is_output {
            StorageKind::OutputPerPatch
        } else {
            StorageKind::InputPerPatch
        }
    } else if is_output {
        StorageKind::Output
    } else {
        StorageKind::Input
    };

    let io_variable = resolve_io_variable(context.definitions.stage, &entry);
    let agg_type = get_type(&context.definitions, is_output, inner_index, &entry);
    let elem_count = get_element_count(agg_type) as i32;

    let is_array = agg_type.contains(AggregateType::ARRAY);
    let has_array_index = is_array
        || context
            .definitions
            .has_per_location_input_or_output(io_variable, is_output);
    let has_element_index = elem_count > 1;

    let io_val = emitter_context::const_val(io_variable as i32);

    if has_array_index && has_element_index {
        let array_index = inner_index / elem_count;
        let element_index = inner_index - (array_index * elem_count);
        let ai = emitter_context::const_val(array_index);
        let ei = emitter_context::const_val(element_index);

        match prim_vertex {
            None => context.load_io_indexed(storage_kind, &[io_val, ai, ei]),
            Some(pv) if is_array => context.load_io_indexed(storage_kind, &[io_val, pv, ai, ei]),
            Some(pv) => context.load_io_indexed(storage_kind, &[io_val, ai, pv, ei]),
        }
    } else if has_array_index || has_element_index {
        let idx = emitter_context::const_val(inner_index);

        match prim_vertex {
            None => context.load_io_indexed(storage_kind, &[io_val, idx]),
            Some(pv) if is_array || !has_array_index => {
                context.load_io_indexed(storage_kind, &[io_val, pv, idx])
            }
            Some(pv) => context.load_io_indexed(storage_kind, &[io_val, idx, pv]),
        }
    } else {
        context.load_io(storage_kind, io_variable as i32, prim_vertex)
    }
}

/// Generate an IR store for the given attribute byte offset.
pub fn generate_attribute_store(
    context: &mut EmitterContext,
    offset: i32,
    is_per_patch: bool,
    value: Operand,
) {
    let table: &[Option<AttributeEntry>] = if is_per_patch {
        &*PATCH_TABLE
    } else {
        &*MAIN_TABLE
    };
    let idx = (offset as usize) / 4;

    let Some(entry) = table.get(idx).copied().flatten() else {
        // Ampere VRS shading-rate table index (`0x5c`, `NAK_ATTR_VPRS_TABLE_INDEX`):
        // dropping the hint preserves full 1x1 shading quality.
        if !is_per_patch && offset == 0x5c {
            return;
        }
        context.log(&format!("Attribute offset 0x{offset:X} is not valid."));
        return;
    };

    let stage_mask = StagesMask::from_stage(context.definitions.stage);
    if !entry.output_mask.intersects(stage_mask) {
        context.log(&format!(
            "Attribute offset 0x{offset:X} ({:?}) is not valid for stage {:?}.",
            entry.io_variable, context.definitions.stage
        ));
        return;
    }

    // When emulating geometry-shader passthrough in software (host lacks
    // `VK_NV_geometry_shader_passthrough`), capture `ViewportMask`,
    // `ViewportIndex`, and `Layer` into private shadow variables so
    // `EmitterContext::prepare_for_return` can cull (`mask == 0`), broadcast
    // multi-bit masks across set viewports, and re-emit per-vertex built-ins
    // before every `OpEmitVertex` (SPIR-V §15.1).
    if !is_per_patch && context.is_emulated_gp_passthrough() {
        match entry.io_variable {
            IoVariable::ViewportMask => {
                context.store_gp_passthrough_viewport_mask(value);
                return;
            }
            IoVariable::ViewportIndex => {
                context.store_gp_passthrough_viewport_index(value);
                return;
            }
            IoVariable::Layer => {
                context.store_gp_passthrough_layer(value);
                return;
            }
            _ => {}
        }
    }

    if !is_supported_by_host(
        context.gpu_accessor(),
        context.definitions.stage,
        entry.io_variable,
    ) {
        // When `VK_NV_viewport_array2` is unavailable (Intel/AMD/MoltenVK),
        // emulate single-bit `ViewportMask` (`1 << k`) via standard
        // `ViewportIndex = max(findLSB(mask), 0)` whenever the host supports
        // `ViewportIndex` in this stage (always in Geometry, or via
        // `SPV_EXT_shader_viewport_index_layer` in Vertex/Tessellation).
        let can_emulate_viewport_mask = entry.io_variable == IoVariable::ViewportMask
            && !is_per_patch
            && (context.definitions.stage == ShaderStage::Geometry
                || (matches!(
                    context.definitions.stage,
                    ShaderStage::Vertex | ShaderStage::TessellationEvaluation
                ) && context
                    .gpu_accessor()
                    .query_host_supports_viewport_index_vertex_tessellation()));
        if can_emulate_viewport_mask {
            let lsb = context.find_lsb(value);
            let vp_idx = context.i_maximum_s32(lsb, emitter_context::const_val(0));
            context.store_io(
                StorageKind::Output,
                IoVariable::ViewportIndex as i32,
                None,
                vp_idx,
            );
            return;
        }
        context.log(&format!(
            "Attribute offset 0x{offset:X} ({:?}) is not supported by the host for stage {:?}.",
            entry.io_variable, context.definitions.stage
        ));
        return;
    }

    let invocation_id = if has_invocation_id(context.definitions.stage, true) && !is_per_patch {
        Some(context.load_io(StorageKind::Input, IoVariable::InvocationId as i32, None))
    } else {
        None
    };

    let inner_offset = offset - entry.base_offset;
    let inner_index = inner_offset / 4;

    let storage_kind = if is_per_patch {
        StorageKind::OutputPerPatch
    } else {
        StorageKind::Output
    };

    let io_variable = resolve_io_variable(context.definitions.stage, &entry);
    let agg_type = get_type(&context.definitions, true, inner_index, &entry);
    let elem_count = get_element_count(agg_type) as i32;

    let is_array = agg_type.contains(AggregateType::ARRAY);
    let has_array_index = is_array
        || context
            .definitions
            .has_per_location_input_or_output(io_variable, true);
    let has_element_index = elem_count > 1;

    let io_val = emitter_context::const_val(io_variable as i32);

    if has_array_index && has_element_index {
        let array_index = inner_index / elem_count;
        let element_index = inner_index - (array_index * elem_count);
        let ai = emitter_context::const_val(array_index);
        let ei = emitter_context::const_val(element_index);

        match invocation_id {
            None => context.store_io_indexed(storage_kind, &[io_val, ai, ei, value]),
            Some(inv) if is_array => {
                context.store_io_indexed(storage_kind, &[io_val, inv, ai, ei, value]);
            }
            Some(inv) => {
                context.store_io_indexed(storage_kind, &[io_val, ai, inv, ei, value]);
            }
        }
    } else if has_array_index || has_element_index {
        let idx = emitter_context::const_val(inner_index);

        match invocation_id {
            None => context.store_io_indexed(storage_kind, &[io_val, idx, value]),
            Some(inv) if is_array || !has_array_index => {
                context.store_io_indexed(storage_kind, &[io_val, inv, idx, value]);
            }
            Some(inv) => {
                context.store_io_indexed(storage_kind, &[io_val, idx, inv, value]);
            }
        }
    } else {
        context.store_io(storage_kind, io_variable as i32, invocation_id, value);
    }
}

// ---------------------------------------------------------------------------
// Private helpers for load/store generation
// ---------------------------------------------------------------------------

fn is_supported_by_host(
    gpu_accessor: &dyn GpuAccessor,
    stage: ShaderStage,
    io_variable: IoVariable,
) -> bool {
    if io_variable == IoVariable::ViewportIndex
        && stage != ShaderStage::Geometry
        && stage != ShaderStage::Fragment
    {
        return gpu_accessor.query_host_supports_viewport_index_vertex_tessellation();
    }
    if io_variable == IoVariable::ViewportMask {
        return gpu_accessor.query_host_supports_viewport_mask();
    }
    true
}

fn get_type(
    definitions: &ShaderDefinitions,
    is_output: bool,
    inner_index: i32,
    entry: &AttributeEntry,
) -> AggregateType {
    if entry.io_variable == IoVariable::UserDefined {
        definitions.get_user_defined_type((inner_index / 4) as usize, is_output)
    } else {
        entry.aggregate_type
    }
}
