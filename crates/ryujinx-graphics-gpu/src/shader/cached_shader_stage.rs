// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached shader code for a single shader stage.

use ryujinx_graphics_shader::program::ShaderProgramInfo;

/// Cached shader code for a single shader stage.
///
/// Holds the shader program info, the Maxwell binary code, and any
/// constant buffer 1 data accessed by the shader.
pub struct CachedShaderStage {
    /// Shader program information (may be absent for unused stages).
    pub info: Option<ShaderProgramInfo>,
    /// Maxwell binary shader code.
    pub code: Option<Vec<u8>>,
    /// Constant buffer 1 data accessed by the shader.
    pub cb1_data: Option<Vec<u8>>,
}

impl CachedShaderStage {
    /// Creates a new cached shader stage.
    #[must_use]
    pub const fn new(
        info: Option<ShaderProgramInfo>,
        code: Option<Vec<u8>>,
        cb1_data: Option<Vec<u8>>,
    ) -> Self {
        Self {
            info,
            code,
            cb1_data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stage() {
        let stage = CachedShaderStage::new(None, None, None);
        assert!(stage.info.is_none());
        assert!(stage.code.is_none());
        assert!(stage.cb1_data.is_none());
    }

    #[test]
    fn with_code() {
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let stage = CachedShaderStage::new(None, Some(code.clone()), None);
        assert_eq!(stage.code.as_deref(), Some(code.as_slice()));
    }
}
