// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maps IR I/O variables to GLSL built-in variable names.

#![allow(dead_code, clippy::cast_sign_loss, clippy::too_many_lines)]

use crate::enums::ShaderStage;
use crate::ir::IoVariable;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::host_capabilities::HostCapabilities;
use crate::translation::shader_definitions::ShaderDefinitions;

use super::default_names;

/// Returns the GLSL variable name and type for an IR I/O variable.
///
/// # Panics
/// Panics if `io_variable` is not a recognized value.
#[must_use]
pub fn get_glsl_variable(
    definitions: &ShaderDefinitions,
    host_capabilities: &HostCapabilities,
    io_variable: IoVariable,
    location: i32,
    component: i32,
    is_output: bool,
    is_per_patch: bool,
) -> (String, AggregateType) {
    match io_variable {
        IoVariable::BackColorDiffuse => (
            "gl_BackColor".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::BackColorSpecular => (
            "gl_BackSecondaryColor".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::BaseInstance => ("gl_BaseInstanceARB".to_owned(), AggregateType::S32),
        IoVariable::BaseVertex => ("gl_BaseVertexARB".to_owned(), AggregateType::S32),
        IoVariable::ClipDistance => (
            "gl_ClipDistance".to_owned(),
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::CtaId => (
            "gl_WorkGroupID".to_owned(),
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::NumWorkgroups => (
            "gl_NumWorkGroups".to_owned(),
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::DrawIndex => ("gl_DrawIDARB".to_owned(), AggregateType::S32),
        IoVariable::FogCoord => ("gl_FogFragCoord".to_owned(), AggregateType::FP32),
        IoVariable::FragmentCoord => (
            "gl_FragCoord".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::FragmentOutputColor => {
            get_fragment_output_color_variable_name(definitions, location)
        }
        IoVariable::FragmentOutputDepth => ("gl_FragDepth".to_owned(), AggregateType::FP32),
        IoVariable::FrontColorDiffuse => (
            "gl_FrontColor".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::FrontColorSpecular => (
            "gl_FrontSecondaryColor".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::FrontFacing => ("gl_FrontFacing".to_owned(), AggregateType::BOOL),
        IoVariable::GlobalId => (
            "gl_GlobalInvocationID".to_owned(),
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::InstanceId => ("gl_InstanceID".to_owned(), AggregateType::S32),
        IoVariable::InstanceIndex => ("gl_InstanceIndex".to_owned(), AggregateType::S32),
        IoVariable::InvocationId => ("gl_InvocationID".to_owned(), AggregateType::S32),
        IoVariable::Layer => ("gl_Layer".to_owned(), AggregateType::S32),
        IoVariable::PatchVertices => ("gl_PatchVerticesIn".to_owned(), AggregateType::S32),
        IoVariable::PointCoord => (
            "gl_PointCoord".to_owned(),
            AggregateType::VECTOR2 | AggregateType::FP32,
        ),
        IoVariable::PointSize => ("gl_PointSize".to_owned(), AggregateType::FP32),
        IoVariable::Position => (
            "gl_Position".to_owned(),
            AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::PrimitiveId => get_primitive_id_variable_name(definitions.stage, is_output),
        IoVariable::SampleId => ("gl_SampleID".to_owned(), AggregateType::S32),
        IoVariable::SampleMask => (
            if is_output {
                "gl_SampleMask".to_owned()
            } else {
                "gl_SampleMaskIn".to_owned()
            },
            AggregateType::ARRAY | AggregateType::S32,
        ),
        IoVariable::SubgroupEqMask => {
            get_subgroup_mask_variable_name(host_capabilities.supports_shader_ballot, "Eq")
        }
        IoVariable::SubgroupGeMask => {
            get_subgroup_mask_variable_name(host_capabilities.supports_shader_ballot, "Ge")
        }
        IoVariable::SubgroupGtMask => {
            get_subgroup_mask_variable_name(host_capabilities.supports_shader_ballot, "Gt")
        }
        IoVariable::SubgroupLaneId => {
            get_subgroup_invocation_id_variable_name(host_capabilities.supports_shader_ballot)
        }
        IoVariable::SubgroupLeMask => {
            get_subgroup_mask_variable_name(host_capabilities.supports_shader_ballot, "Le")
        }
        IoVariable::SubgroupLtMask => {
            get_subgroup_mask_variable_name(host_capabilities.supports_shader_ballot, "Lt")
        }
        IoVariable::TessellationCoord => (
            "gl_TessCoord".to_owned(),
            AggregateType::VECTOR3 | AggregateType::FP32,
        ),
        IoVariable::TessellationLevelInner => (
            "gl_TessLevelInner".to_owned(),
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::TessellationLevelOuter => (
            "gl_TessLevelOuter".to_owned(),
            AggregateType::ARRAY | AggregateType::FP32,
        ),
        IoVariable::TextureCoord => (
            "gl_TexCoord".to_owned(),
            AggregateType::ARRAY | AggregateType::VECTOR4 | AggregateType::FP32,
        ),
        IoVariable::ThreadId => (
            "gl_LocalInvocationID".to_owned(),
            AggregateType::VECTOR3 | AggregateType::U32,
        ),
        IoVariable::ThreadKill => ("gl_HelperInvocation".to_owned(), AggregateType::BOOL),
        IoVariable::UserDefined => get_user_defined_variable_name(
            definitions,
            location,
            component,
            is_output,
            is_per_patch,
        ),
        IoVariable::VertexId => ("gl_VertexID".to_owned(), AggregateType::S32),
        IoVariable::VertexIndex => ("gl_VertexIndex".to_owned(), AggregateType::S32),
        IoVariable::ViewportIndex => ("gl_ViewportIndex".to_owned(), AggregateType::S32),
        IoVariable::ViewportMask => (
            "gl_ViewportMask".to_owned(),
            AggregateType::ARRAY | AggregateType::S32,
        ),
        IoVariable::Invalid => ("/* unknown_io */".to_owned(), AggregateType::INVALID),
    }
}

/// Whether a built-in needs per-vertex `gl_in[]`/`gl_out[]` prefix.
#[must_use]
pub fn is_per_vertex_built_in(
    stage: ShaderStage,
    io_variable: IoVariable,
    is_output: bool,
) -> bool {
    matches!(
        io_variable,
        IoVariable::Layer
            | IoVariable::ViewportIndex
            | IoVariable::PointSize
            | IoVariable::Position
            | IoVariable::ClipDistance
            | IoVariable::PointCoord
            | IoVariable::ViewportMask
    ) && if is_output {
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

fn get_fragment_output_color_variable_name(
    definitions: &ShaderDefinitions,
    location: i32,
) -> (String, AggregateType) {
    if location < 0 {
        return (
            default_names::O_ATTRIBUTE_PREFIX.to_owned(),
            definitions.get_fragment_output_color_type(0),
        );
    }
    let name = format!("{}{location}", default_names::O_ATTRIBUTE_PREFIX);
    (
        name,
        definitions.get_fragment_output_color_type(location as usize),
    )
}

fn get_primitive_id_variable_name(stage: ShaderStage, is_output: bool) -> (String, AggregateType) {
    let name = if is_output || stage != ShaderStage::Geometry {
        "gl_PrimitiveID"
    } else {
        "gl_PrimitiveIDIn"
    };
    (name.to_owned(), AggregateType::S32)
}

fn get_subgroup_mask_variable_name(
    supports_shader_ballot: bool,
    cc: &str,
) -> (String, AggregateType) {
    if supports_shader_ballot {
        (
            format!("unpackUint2x32(gl_SubGroup{cc}MaskARB)"),
            AggregateType::VECTOR2 | AggregateType::U32,
        )
    } else {
        (
            format!("gl_Subgroup{cc}Mask"),
            AggregateType::VECTOR4 | AggregateType::U32,
        )
    }
}

fn get_subgroup_invocation_id_variable_name(
    supports_shader_ballot: bool,
) -> (String, AggregateType) {
    if supports_shader_ballot {
        ("gl_SubGroupInvocationARB".to_owned(), AggregateType::U32)
    } else {
        ("gl_SubgroupInvocationID".to_owned(), AggregateType::U32)
    }
}

fn get_user_defined_variable_name(
    definitions: &ShaderDefinitions,
    location: i32,
    component: i32,
    is_output: bool,
    is_per_patch: bool,
) -> (String, AggregateType) {
    let mut name = if is_per_patch {
        default_names::PER_PATCH_ATTRIBUTE_PREFIX.to_owned()
    } else if is_output {
        default_names::O_ATTRIBUTE_PREFIX.to_owned()
    } else {
        default_names::I_ATTRIBUTE_PREFIX.to_owned()
    };

    if location < 0 {
        return (name, definitions.get_user_defined_type(0, is_output));
    }

    name.push_str(&location.to_string());

    if definitions.has_per_location_input_or_output_component(
        IoVariable::UserDefined,
        location,
        component,
        is_output,
    ) {
        name.push('_');
        name.push(b"xyzw"[(component & 3) as usize] as char);
    }

    (
        name,
        definitions.get_user_defined_type(location as usize, is_output),
    )
}
