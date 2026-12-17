// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `ShaderStage` to SPIR-V `ExecutionModel` conversion.

use spv_generator::spirv;

use crate::enums::ShaderStage;

/// Converts a [`ShaderStage`] into the corresponding SPIR-V execution model.
#[must_use]
pub const fn convert_stage(stage: ShaderStage) -> spirv::ExecutionModel {
    match stage {
        ShaderStage::Compute => spirv::ExecutionModel::GLCompute,
        ShaderStage::Vertex => spirv::ExecutionModel::Vertex,
        ShaderStage::TessellationControl => spirv::ExecutionModel::TessellationControl,
        ShaderStage::TessellationEvaluation => spirv::ExecutionModel::TessellationEvaluation,
        ShaderStage::Geometry => spirv::ExecutionModel::Geometry,
        ShaderStage::Fragment => spirv::ExecutionModel::Fragment,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_to_execution_model() {
        assert_eq!(
            convert_stage(ShaderStage::Compute),
            spirv::ExecutionModel::GLCompute
        );
        assert_eq!(
            convert_stage(ShaderStage::Vertex),
            spirv::ExecutionModel::Vertex
        );
        assert_eq!(
            convert_stage(ShaderStage::Fragment),
            spirv::ExecutionModel::Fragment
        );
        assert_eq!(
            convert_stage(ShaderStage::TessellationControl),
            spirv::ExecutionModel::TessellationControl
        );
        assert_eq!(
            convert_stage(ShaderStage::TessellationEvaluation),
            spirv::ExecutionModel::TessellationEvaluation
        );
        assert_eq!(
            convert_stage(ShaderStage::Geometry),
            spirv::ExecutionModel::Geometry
        );
    }
}
