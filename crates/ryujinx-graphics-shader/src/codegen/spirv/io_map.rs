// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maps shader I/O variables to SPIR-V built-in decorations and types.

use spv_generator::spirv;

use crate::enums::ShaderStage;
use crate::ir::{IoVariable, StorageKind};
use crate::translation::aggregate_type::AggregateType;

/// Maximum guaranteed user-defined attribute locations.
const MAX_ATTRIBUTES: i32 = 16;

/// Returns the SPIR-V `BuiltIn` and its aggregate type for a given I/O variable.
///
/// Returns `None` if the variable is not a built-in.
#[must_use]
pub fn get_spirv_built_in(io_variable: IoVariable) -> Option<(spirv::BuiltIn, AggregateType)> {
    let pair = match io_variable {
        IoVariable::BaseInstance => (spirv::BuiltIn::BaseInstance, AggregateType::S32),
        IoVariable::BaseVertex => (spirv::BuiltIn::BaseVertex, AggregateType::S32),
        IoVariable::ClipDistance => (
            spirv::BuiltIn::ClipDistance,
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::CtaId => (
            spirv::BuiltIn::WorkgroupId,
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::NumWorkgroups => (
            spirv::BuiltIn::NumWorkgroups,
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::DrawIndex => (spirv::BuiltIn::DrawIndex, AggregateType::S32),
        IoVariable::FragmentCoord => (
            spirv::BuiltIn::FragCoord,
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::FragmentOutputDepth => (spirv::BuiltIn::FragDepth, AggregateType::FP32),
        IoVariable::FrontFacing => (spirv::BuiltIn::FrontFacing, AggregateType::BOOL),
        IoVariable::GlobalId => (
            spirv::BuiltIn::GlobalInvocationId,
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::InstanceId => (spirv::BuiltIn::InstanceId, AggregateType::S32),
        IoVariable::InstanceIndex => (spirv::BuiltIn::InstanceIndex, AggregateType::S32),
        IoVariable::InvocationId => (spirv::BuiltIn::InvocationId, AggregateType::S32),
        IoVariable::Layer => (spirv::BuiltIn::Layer, AggregateType::S32),
        IoVariable::PatchVertices => (spirv::BuiltIn::PatchVertices, AggregateType::S32),
        IoVariable::PointCoord => (
            spirv::BuiltIn::PointCoord,
            AggregateType::VECTOR2 | AggregateType::FP32,
        ),
        IoVariable::PointSize => (spirv::BuiltIn::PointSize, AggregateType::FP32),
        IoVariable::Position => (
            spirv::BuiltIn::Position,
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::PrimitiveId => (spirv::BuiltIn::PrimitiveId, AggregateType::S32),
        IoVariable::SampleId => (spirv::BuiltIn::SampleId, AggregateType::S32),
        IoVariable::SampleMask => (
            spirv::BuiltIn::SampleMask,
            AggregateType::ARRAY | AggregateType::S32,
        ),
        IoVariable::SubgroupEqMask => (
            spirv::BuiltIn::SubgroupEqMask,
            AggregateType::VECTOR4 | AggregateType::U32,
        ),
        IoVariable::SubgroupGeMask => (
            spirv::BuiltIn::SubgroupGeMask,
            AggregateType::VECTOR4 | AggregateType::U32,
        ),
        IoVariable::SubgroupGtMask => (
            spirv::BuiltIn::SubgroupGtMask,
            AggregateType::VECTOR4 | AggregateType::U32,
        ),
        IoVariable::SubgroupLaneId => (
            spirv::BuiltIn::SubgroupLocalInvocationId,
            AggregateType::U32,
        ),
        IoVariable::SubgroupLeMask => (
            spirv::BuiltIn::SubgroupLeMask,
            AggregateType::VECTOR4 | AggregateType::U32,
        ),
        IoVariable::SubgroupLtMask => (
            spirv::BuiltIn::SubgroupLtMask,
            AggregateType::VECTOR4 | AggregateType::U32,
        ),
        IoVariable::TessellationCoord => (
            spirv::BuiltIn::TessCoord,
            AggregateType::VECTOR3 | AggregateType::FP32,
        ),
        IoVariable::TessellationLevelInner => (
            spirv::BuiltIn::TessLevelInner,
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::TessellationLevelOuter => (
            spirv::BuiltIn::TessLevelOuter,
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::ThreadId => (
            spirv::BuiltIn::LocalInvocationId,
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::ThreadKill => (spirv::BuiltIn::HelperInvocation, AggregateType::BOOL),
        IoVariable::VertexId => (spirv::BuiltIn::VertexId, AggregateType::S32),
        IoVariable::VertexIndex => (spirv::BuiltIn::VertexIndex, AggregateType::S32),
        IoVariable::ViewportIndex => (spirv::BuiltIn::ViewportIndex, AggregateType::S32),
        IoVariable::ViewportMask => (
            spirv::BuiltIn::ViewportMaskNV,
            AggregateType::ARRAY | AggregateType::S32,
        ),
        _ => return None,
    };
    Some(pair)
}

/// Returns the array length for a built-in I/O variable.
#[must_use]
pub const fn get_spirv_built_in_array_length(io_variable: IoVariable) -> i32 {
    match io_variable {
        IoVariable::ClipDistance => 8,
        IoVariable::TessellationLevelInner => 2,
        IoVariable::TessellationLevelOuter => 4,
        IoVariable::UserDefined => MAX_ATTRIBUTES,
        _ => 1,
    }
}

/// Whether the given I/O variable is per-vertex (needs array wrapping).
#[must_use]
pub const fn is_per_vertex(io_variable: IoVariable, stage: ShaderStage, is_output: bool) -> bool {
    match io_variable {
        IoVariable::Layer
        | IoVariable::ViewportIndex
        | IoVariable::PointSize
        | IoVariable::Position
        | IoVariable::UserDefined
        | IoVariable::ClipDistance
        | IoVariable::PointCoord
        | IoVariable::ViewportMask => {
            !is_output
                && matches!(
                    stage,
                    ShaderStage::TessellationControl
                        | ShaderStage::TessellationEvaluation
                        | ShaderStage::Geometry
                )
        }
        _ => false,
    }
}

/// Whether the I/O variable is a per-vertex built-in (Position, `PointSize`, `ClipDistance`).
#[must_use]
pub const fn is_per_vertex_built_in(io_variable: IoVariable) -> bool {
    matches!(
        io_variable,
        IoVariable::Position | IoVariable::PointSize | IoVariable::ClipDistance
    )
}

/// Whether the storage kind / stage combination requires per-vertex array built-ins.
#[must_use]
#[allow(dead_code)]
pub fn is_per_vertex_array_built_in(storage_kind: StorageKind, stage: ShaderStage) -> bool {
    if storage_kind == StorageKind::Output {
        stage == ShaderStage::TessellationControl
    } else {
        matches!(
            stage,
            ShaderStage::TessellationControl
                | ShaderStage::TessellationEvaluation
                | ShaderStage::Geometry
        )
    }
}

/// Returns the per-vertex struct field index for a built-in variable.
///
/// # Panics
///
/// Panics if `io_variable` is not a per-vertex built-in.
#[must_use]
#[allow(dead_code)]
pub fn get_per_vertex_struct_field_index(io_variable: IoVariable) -> u32 {
    match io_variable {
        IoVariable::Position => 0,
        IoVariable::PointSize => 1,
        IoVariable::ClipDistance => 2,
        _ => panic!("invalid per-vertex built-in variable {io_variable:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_built_in() {
        let (built_in, ty) = get_spirv_built_in(IoVariable::Position).unwrap();
        assert_eq!(built_in, spirv::BuiltIn::Position);
        assert!(ty.contains(AggregateType::FP32));
        assert!(ty.contains(AggregateType::VECTOR4));
    }

    #[test]
    fn user_defined_returns_none() {
        assert!(get_spirv_built_in(IoVariable::UserDefined).is_none());
    }

    #[test]
    fn clip_distance_array_length() {
        assert_eq!(get_spirv_built_in_array_length(IoVariable::ClipDistance), 8);
    }

    #[test]
    fn per_vertex_geometry_input() {
        assert!(is_per_vertex(
            IoVariable::Position,
            ShaderStage::Geometry,
            false
        ));
        assert!(!is_per_vertex(
            IoVariable::Position,
            ShaderStage::Geometry,
            true
        ));
    }

    #[test]
    fn per_vertex_field_indices() {
        assert_eq!(get_per_vertex_struct_field_index(IoVariable::Position), 0);
        assert_eq!(get_per_vertex_struct_field_index(IoVariable::PointSize), 1);
        assert_eq!(
            get_per_vertex_struct_field_index(IoVariable::ClipDistance),
            2
        );
    }
}
