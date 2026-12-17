// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL declaration generation (version, extensions, uniforms, I/O).

#![allow(
    clippy::missing_const_for_fn,
    clippy::too_many_lines,
    clippy::missing_panics_doc,
    clippy::cast_sign_loss
)]

use crate::constants;
use crate::enums::{ShaderStage, TextureUsageFlags};
use crate::ir::IoVariable;
use crate::ir::StorageKind;
use crate::structured_ir::ast_node::{AstArena, AstNodeData};
use crate::structured_ir::definitions::{
    BufferDefinition, BufferLayout, MemoryDefinition, TextureDefinition,
};
use crate::structured_ir::helper_functions_mask::HelperFunctionsMask;
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::target::TargetApi;

use super::context::CodeGenContext;
use super::default_names;
use super::number_formatter;

/// Emits all top-level declarations (version, extensions, uniforms, I/O).
pub fn declare(context: &mut CodeGenContext<'_>, info: &StructuredProgramInfo) {
    // Version + extensions.
    let version = if context.target_api == TargetApi::Vulkan {
        "#version 460 core"
    } else {
        "#version 450 core"
    };
    context.append_line(version);
    context.append_line("#extension GL_ARB_gpu_shader_int64 : enable");

    if context.host_capabilities.supports_shader_ballot {
        context.append_line("#extension GL_ARB_shader_ballot : enable");
    } else {
        context.append_line("#extension GL_KHR_shader_subgroup_basic : enable");
        context.append_line("#extension GL_KHR_shader_subgroup_ballot : enable");
        context.append_line("#extension GL_KHR_shader_subgroup_shuffle : enable");
    }

    context.append_line("#extension GL_ARB_shader_group_vote : enable");
    context.append_line("#extension GL_EXT_shader_image_load_formatted : enable");
    context.append_line("#extension GL_EXT_texture_shadow_lod : enable");

    if context.definitions.stage == ShaderStage::Compute {
        context.append_line("#extension GL_ARB_compute_shader : enable");
    } else if context.definitions.stage == ShaderStage::Fragment {
        if context.host_capabilities.supports_fragment_shader_interlock {
            context.append_line("#extension GL_ARB_fragment_shader_interlock : enable");
        } else if context
            .host_capabilities
            .supports_fragment_shader_ordering_intel
        {
            context.append_line("#extension GL_INTEL_fragment_shader_ordering : enable");
        }
    } else {
        if context.definitions.stage == ShaderStage::Vertex {
            context.append_line("#extension GL_ARB_shader_draw_parameters : enable");
        }
        context.append_line("#extension GL_ARB_shader_viewport_layer_array : enable");
    }

    if context.definitions.gp_passthrough
        && context
            .host_capabilities
            .supports_geometry_shader_passthrough
    {
        context.append_line("#extension GL_NV_geometry_shader_passthrough : enable");
    }

    if context.host_capabilities.supports_viewport_mask {
        context.append_line("#extension GL_NV_viewport_array2 : enable");
    }

    context.append_line("#pragma optionNV(fastmath off)");
    context.append_line_empty();
    context.append_line(&format!("const int {} = 0;", default_names::UNDEFINED_NAME));
    context.append_line_empty();

    // Declare resources.
    declare_constant_buffers(
        context,
        &context
            .properties
            .constant_buffers()
            .values()
            .collect::<Vec<_>>(),
    );
    declare_storage_buffers(
        context,
        &context
            .properties
            .storage_buffers()
            .values()
            .collect::<Vec<_>>(),
    );
    declare_memories(
        context,
        &context
            .properties
            .local_memories()
            .values()
            .collect::<Vec<_>>(),
        false,
    );
    declare_memories(
        context,
        &context
            .properties
            .shared_memories()
            .values()
            .collect::<Vec<_>>(),
        true,
    );
    declare_samplers(
        context,
        &context.properties.textures().values().collect::<Vec<_>>(),
    );
    declare_images(
        context,
        &context.properties.images().values().collect::<Vec<_>>(),
    );

    // Stage-specific layout declarations.
    if context.definitions.stage == ShaderStage::Compute {
        let lsx = number_formatter::format_int(context.definitions.compute_local_size_x);
        let lsy = number_formatter::format_int(context.definitions.compute_local_size_y);
        let lsz = number_formatter::format_int(context.definitions.compute_local_size_z);
        context.append_line(&format!(
            "layout (local_size_x = {lsx}, local_size_y = {lsy}, local_size_z = {lsz}) in;"
        ));
        context.append_line_empty();
    } else {
        declare_stage_specific(context, info);
    }

    if context.definitions.stage == ShaderStage::Fragment {
        if context.definitions.early_z_force() {
            context.append_line("layout (early_fragment_tests) in;");
            context.append_line_empty();
        }
        if context.definitions.origin_upper_left() {
            context.append_line("layout (origin_upper_left) in vec4 gl_FragCoord;");
            context.append_line_empty();
        }
    }

    // Helper functions.
    if info
        .helper_functions_mask
        .contains(HelperFunctionsMask::MULTIPLY_HIGH_S32)
    {
        append_helper_function(context, HELPER_MULTIPLY_HIGH_S32);
    }
    if info
        .helper_functions_mask
        .contains(HelperFunctionsMask::MULTIPLY_HIGH_U32)
    {
        append_helper_function(context, HELPER_MULTIPLY_HIGH_U32);
    }
    if info
        .helper_functions_mask
        .contains(HelperFunctionsMask::SWIZZLE_ADD)
    {
        append_helper_function(context, HELPER_SWIZZLE_ADD);
    }
}

/// Declares local variables for a function.
pub fn declare_locals(
    context: &mut CodeGenContext<'_>,
    function: &StructuredFunction,
    arena: &AstArena,
) {
    for &local in &function.locals {
        let name = context.operand_manager.declare_local(local);
        if let AstNodeData::Operand(op) = arena.get(local) {
            let type_name = get_var_type_name(context, op.var_type, true);
            context.append_line(&format!("{type_name} {name};"));
        }
    }
}

/// Returns the GLSL type name for an aggregate type.
#[must_use]
pub fn get_var_type_name(context: &CodeGenContext<'_>, ty: AggregateType, precise: bool) -> String {
    let precise = precise && !context.host_capabilities.reduced_precision;

    // Element type mask: keep only the lower bits (element type).
    let elem = ty & AggregateType::ELEMENT_TYPE_MASK;
    // Vector size mask: keep only the vector size bits.
    let vec = ty & AggregateType::ELEMENT_COUNT_MASK;

    let scalar_name = match elem {
        t if t == AggregateType::VOID => "void",
        t if t == AggregateType::BOOL => "bool",
        t if t == AggregateType::FP32 => {
            if precise {
                "precise float"
            } else {
                "float"
            }
        }
        t if t == AggregateType::FP64 => "double",
        t if t == AggregateType::S32 => "int",
        t if t == AggregateType::U32 => "uint",
        _ => panic!("Invalid variable type {ty:?}"),
    };

    if vec == AggregateType::SCALAR || vec == AggregateType::VOID {
        return scalar_name.to_owned();
    }

    // Vector types.
    let n = match vec {
        v if v == AggregateType::VECTOR2 => "2",
        v if v == AggregateType::VECTOR3 => "3",
        v if v == AggregateType::VECTOR4 => "4",
        _ => panic!("Invalid vector size in type {ty:?}"),
    };

    match elem {
        t if t == AggregateType::BOOL => format!("bvec{n}"),
        t if t == AggregateType::FP32 => {
            if precise {
                format!("precise vec{n}")
            } else {
                format!("vec{n}")
            }
        }
        t if t == AggregateType::FP64 => format!("dvec{n}"),
        t if t == AggregateType::S32 => format!("ivec{n}"),
        t if t == AggregateType::U32 => format!("uvec{n}"),
        _ => panic!("Invalid vector element type {ty:?}"),
    }
}

// -- Private helpers -------------------------------------------------------

fn declare_stage_specific(context: &mut CodeGenContext<'_>, info: &StructuredProgramInfo) {
    let stage = context.definitions.stage;

    if stage == ShaderStage::Geometry {
        let in_primitive = context.definitions.input_topology().glsl_string();
        let threads = context.definitions.threads_per_input_primitive;
        context.append_line(&format!(
            "layout (invocations = {threads}, {in_primitive}) in;"
        ));

        if context.definitions.gp_passthrough
            && context
                .host_capabilities
                .supports_geometry_shader_passthrough
        {
            context.append_line("layout (passthrough) in gl_PerVertex");
            context.enter_scope();
            context.append_line("vec4 gl_Position;");
            context.append_line("float gl_PointSize;");
            context.append_line("float gl_ClipDistance[];");
            context.leave_scope(";");
        } else {
            let out_primitive = context.definitions.output_topology.glsl_string();
            let max_verts = context.definitions.max_output_vertices;
            context.append_line(&format!(
                "layout ({out_primitive}, max_vertices = {max_verts}) out;"
            ));
        }
        context.append_line_empty();
    } else if stage == ShaderStage::TessellationControl {
        let threads = context.definitions.threads_per_input_primitive;
        context.append_line(&format!("layout (vertices = {threads}) out;"));
        context.append_line_empty();
    } else if stage == ShaderStage::TessellationEvaluation {
        let mut tess_cw = context.definitions.tess_cw();
        if context.target_api == TargetApi::Vulkan {
            tess_cw = !tess_cw;
        }
        let patch_type = context.definitions.tess_patch_type().glsl();
        let spacing = context.definitions.tess_spacing().glsl();
        let winding = if tess_cw { "cw" } else { "ccw" };
        context.append_line(&format!("layout ({patch_type}, {spacing}, {winding}) in;"));
        context.append_line_empty();
    }

    // Input/output attribute declarations.
    declare_io_attributes(context, info);
}

fn declare_io_attributes(context: &mut CodeGenContext<'_>, info: &StructuredProgramInfo) {
    let stage = context.definitions.stage;

    // Input user-defined attributes.
    if context.definitions.ia_indexing {
        let suffix = if stage == ShaderStage::Geometry {
            "[]"
        } else {
            ""
        };
        context.append_line(&format!(
            "layout (location = 0) in vec4 {}{suffix}[{}];",
            default_names::I_ATTRIBUTE_PREFIX,
            constants::MAX_ATTRIBUTES
        ));
        context.append_line_empty();
    } else {
        let mut has_input = false;
        let mut inputs: Vec<_> = info
            .io_definitions
            .iter()
            .filter(|d| {
                d.storage_kind == StorageKind::Input && d.io_variable == IoVariable::UserDefined
            })
            .collect();
        inputs.sort_by_key(|d| d.location);
        for def in &inputs {
            declare_input_attribute(context, def.location, def.component);
            has_input = true;
        }
        if has_input {
            context.append_line_empty();
        }
    }

    // Output user-defined attributes.
    let output_var = if stage == ShaderStage::Fragment {
        IoVariable::FragmentOutputColor
    } else {
        IoVariable::UserDefined
    };

    if context.definitions.oa_indexing {
        context.append_line(&format!(
            "layout (location = 0) out vec4 {}[{}];",
            default_names::O_ATTRIBUTE_PREFIX,
            constants::MAX_ATTRIBUTES
        ));
        context.append_line_empty();
    } else {
        let mut outputs: Vec<_> = info
            .io_definitions
            .iter()
            .filter(|d| d.storage_kind == StorageKind::Output && d.io_variable == output_var)
            .collect();
        outputs.sort_by_key(|d| d.location);

        let mut has_output = false;
        for def in &outputs {
            declare_output_attribute(context, def.location);
            has_output = true;
        }
        if has_output {
            context.append_line_empty();
        }
    }

    // Per-patch input/output.
    let mut patch_inputs: Vec<_> = info
        .io_definitions
        .iter()
        .filter(|d| {
            d.storage_kind == StorageKind::InputPerPatch && d.io_variable == IoVariable::UserDefined
        })
        .collect();
    patch_inputs.sort_by_key(|d| d.location);
    for def in &patch_inputs {
        let location = context
            .attribute_usage
            .get_per_patch_attribute_location(def.location);
        context.append_line(&format!(
            "layout (location = {location}) patch in vec4 {}{};",
            default_names::PER_PATCH_ATTRIBUTE_PREFIX,
            def.location
        ));
    }
    if !patch_inputs.is_empty() {
        context.append_line_empty();
    }

    let mut patch_outputs: Vec<_> = info
        .io_definitions
        .iter()
        .filter(|d| {
            d.storage_kind == StorageKind::OutputPerPatch
                && d.io_variable == IoVariable::UserDefined
        })
        .collect();
    patch_outputs.sort_by_key(|d| d.location);
    for def in &patch_outputs {
        let location = context
            .attribute_usage
            .get_per_patch_attribute_location(def.location);
        context.append_line(&format!(
            "layout (location = {location}) patch out vec4 {}{};",
            default_names::PER_PATCH_ATTRIBUTE_PREFIX,
            def.location
        ));
    }
    if !patch_outputs.is_empty() {
        context.append_line_empty();
    }
}

fn declare_input_attribute(context: &mut CodeGenContext<'_>, location: i32, _component: i32) {
    let suffix = if is_array_attribute(context.definitions.stage, false) {
        "[]"
    } else {
        ""
    };
    let name = format!("{}{location}", default_names::I_ATTRIBUTE_PREFIX);

    let passthrough = (context.attribute_usage.passthrough_attributes & (1u32 << location)) != 0;
    let pass = if passthrough
        && context
            .host_capabilities
            .supports_geometry_shader_passthrough
    {
        "passthrough, "
    } else {
        ""
    };

    let type_name = get_var_type_name(
        context,
        context
            .definitions
            .get_user_defined_type(location as usize, false),
        false,
    );

    context.append_line(&format!(
        "layout ({pass}location = {location}) in {type_name} {name}{suffix};"
    ));
}

fn declare_output_attribute(context: &mut CodeGenContext<'_>, location: i32) {
    let suffix = if is_array_attribute(context.definitions.stage, true) {
        "[]"
    } else {
        ""
    };
    let name = format!("{}{location}{suffix}", default_names::O_ATTRIBUTE_PREFIX);

    let type_name = if context.definitions.stage == ShaderStage::Fragment {
        get_var_type_name(
            context,
            context
                .definitions
                .get_fragment_output_color_type(location as usize),
            false,
        )
    } else {
        "vec4".to_owned()
    };

    // Transform-feedback capture: on the last vertex-pipeline stage, a captured
    // output gets `xfb_buffer`/`xfb_offset`/`xfb_stride` qualifiers so the driver
    // writes it into the bound feedback buffer. Empty for non-captured outputs
    // (and all non-TF shaders, whose feedback map is empty).
    let xfb = if context.definitions.last_in_vertex_pipeline {
        context
            .definitions
            .transform_feedback_at(location)
            .map_or(String::new(), |o| {
                format!(
                    "xfb_buffer = {}, xfb_offset = {}, xfb_stride = {}, ",
                    o.buffer, o.offset, o.stride
                )
            })
    } else {
        String::new()
    };

    if context.host_capabilities.reduced_precision
        && context.definitions.stage == ShaderStage::Vertex
        && location == 0
    {
        context.append_line(&format!(
            "layout ({xfb}location = {location}) invariant out {type_name} {name};"
        ));
    } else {
        context.append_line(&format!(
            "layout ({xfb}location = {location}) out {type_name} {name};"
        ));
    }
}

fn is_array_attribute(stage: ShaderStage, is_out: bool) -> bool {
    if is_out {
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

fn declare_constant_buffers(context: &mut CodeGenContext<'_>, buffers: &[&BufferDefinition]) {
    declare_buffers(context, buffers, "uniform");
}

fn declare_storage_buffers(context: &mut CodeGenContext<'_>, buffers: &[&BufferDefinition]) {
    declare_buffers(context, buffers, "buffer");
}

fn declare_buffers(
    context: &mut CodeGenContext<'_>,
    buffers: &[&BufferDefinition],
    decl_type: &str,
) {
    for buffer in buffers {
        let layout = match buffer.layout {
            BufferLayout::Std140 => "std140",
            BufferLayout::Std430 => "std430",
        };

        let set = if context.target_api == TargetApi::Vulkan {
            format!("set = {}, ", buffer.set)
        } else {
            String::new()
        };

        context.append_line(&format!(
            "layout ({set}binding = {}, {layout}) {decl_type} _{}",
            buffer.binding, buffer.name
        ));
        context.enter_scope();

        for field in &buffer.buffer_type.fields {
            if field.field_type.contains(AggregateType::ARRAY) {
                let type_name =
                    get_var_type_name(context, field.field_type & !AggregateType::ARRAY, true);
                if field.array_length > 0 {
                    context.append_line(&format!(
                        "{type_name} {}[{}];",
                        field.name, field.array_length
                    ));
                } else {
                    context.append_line(&format!("{type_name} {}[];", field.name));
                }
            } else {
                let type_name = get_var_type_name(context, field.field_type, true);
                context.append_line(&format!("{type_name} {};", field.name));
            }
        }

        context.leave_scope(&format!(" {};", buffer.name));
        context.append_line_empty();
    }
}

fn declare_memories(
    context: &mut CodeGenContext<'_>,
    memories: &[&MemoryDefinition],
    is_shared: bool,
) {
    let prefix = if is_shared { "shared " } else { "" };
    for memory in memories {
        let type_name = get_var_type_name(context, memory.mem_type & !AggregateType::ARRAY, true);
        if memory.mem_type.contains(AggregateType::ARRAY) {
            if memory.array_length > 0 {
                context.append_line(&format!(
                    "{prefix}{type_name} {}[{}];",
                    memory.name, memory.array_length
                ));
            } else {
                context.append_line(&format!("{prefix}{type_name} {}[];", memory.name));
            }
        } else {
            context.append_line(&format!("{prefix}{type_name} {};", memory.name));
        }
    }
}

fn declare_samplers(context: &mut CodeGenContext<'_>, definitions: &[&TextureDefinition]) {
    for def in definitions {
        let array_decl = if def.array_length > 1 {
            format!("[{}]", number_formatter::format_int(def.array_length))
        } else if def.array_length == 0 {
            "[]".to_owned()
        } else {
            String::new()
        };

        let type_name = if def.separate {
            def.sampler_type.glsl_texture_type_name()
        } else {
            def.sampler_type.glsl_sampler_type_name()
        };

        let layout = if context.target_api == TargetApi::Vulkan {
            format!(", set = {}", def.set)
        } else {
            String::new()
        };

        context.append_line(&format!(
            "layout (binding = {}{layout}) uniform {type_name} {}{array_decl};",
            def.binding, def.name
        ));
    }
}

fn declare_images(context: &mut CodeGenContext<'_>, definitions: &[&TextureDefinition]) {
    for def in definitions {
        let array_decl = if def.array_length > 1 {
            format!("[{}]", number_formatter::format_int(def.array_length))
        } else if def.array_length == 0 {
            "[]".to_owned()
        } else {
            String::new()
        };

        let mut type_name = def
            .sampler_type
            .glsl_image_type_name(def.format.component_type().into());

        if def.flags.contains(TextureUsageFlags::IMAGE_COHERENT) {
            type_name = format!("coherent {type_name}");
        }

        let glsl_format = def.format.to_glsl_format();
        let format_str = if glsl_format.is_empty() {
            String::new()
        } else {
            format!(", {glsl_format}")
        };

        let set_str = if context.target_api == TargetApi::Vulkan {
            format!(", set = {}{format_str}", def.set)
        } else {
            format_str
        };

        context.append_line(&format!(
            "layout (binding = {}{set_str}) uniform {type_name} {}{array_decl};",
            def.binding, def.name
        ));
    }
}

fn append_helper_function(context: &mut CodeGenContext<'_>, code: &str) {
    let code = code.replace('\t', "    ");
    let code = if context.host_capabilities.supports_shader_ballot {
        code.replace("$SUBGROUP_INVOCATION$", "gl_SubGroupInvocationARB")
            .replace("$SUBGROUP_BROADCAST$", "readInvocationARB")
    } else {
        code.replace("$SUBGROUP_INVOCATION$", "gl_SubgroupInvocationID")
            .replace("$SUBGROUP_BROADCAST$", "subgroupBroadcast")
    };
    context.append_line(&code);
    context.append_line_empty();
}

// -- Embedded helper function sources --------------------------------------

const HELPER_MULTIPLY_HIGH_S32: &str = "\
int Helper_MultiplyHighS32(int x, int y)
{
    int64_t lr = int64_t(x) * int64_t(y);
    return int(lr >> 32);
}";

const HELPER_MULTIPLY_HIGH_U32: &str = "\
uint Helper_MultiplyHighU32(uint x, uint y)
{
    uint64_t lr = uint64_t(x) * uint64_t(y);
    return uint(lr >> 32);
}";

const HELPER_SWIZZLE_ADD: &str = "\
float Helper_SwizzleAdd(float x, float y, int mask)
{
    vec4 xLut = vec4(1.0, -1.0, 1.0, 0.0);
    vec4 yLut = vec4(1.0, 1.0, -1.0, 1.0);
    int lutIdx = (mask >> (int($SUBGROUP_INVOCATION$ & 3u) * 2)) & 3;
    return x * xLut[lutIdx] + y * yLut[lutIdx];
}";
