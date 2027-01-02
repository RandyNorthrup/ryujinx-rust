// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached shader code for a single shader stage.

use std::sync::Arc;

use ryujinx_graphics_shader::program::ShaderProgramInfo;

/// Cached shader code for a single shader stage.
///
/// Holds the shader program info, the Maxwell binary code, and any
/// constant buffer 1 data accessed by the shader.
pub struct CachedShaderStage {
    /// Shader program information (may be absent for unused stages).
    pub info: Option<ShaderProgramInfo>,
    /// Shared Maxwell binary shader code.
    pub code: Option<Arc<[u8]>>,
    /// Constant buffer 1 data accessed by the shader (populated only transiently
    /// while serializing a newly compiled shader to the disk cache; `None` on
    /// long-lived cached programs).
    pub cb1_data: Option<Vec<u8>>,
}

impl CachedShaderStage {
    /// Creates a new cached shader stage from an owned code buffer.
    #[must_use]
    pub fn new(
        info: Option<ShaderProgramInfo>,
        code: Option<Vec<u8>>,
        cb1_data: Option<Vec<u8>>,
    ) -> Self {
        Self {
            info,
            code: code.map(Arc::from),
            cb1_data,
        }
    }

    /// Creates a new cached shader stage sharing an immutable `Arc<[u8]>` code buffer.
    #[must_use]
    pub const fn new_shared(
        info: Option<ShaderProgramInfo>,
        code: Option<Arc<[u8]>>,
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

    #[test]
    fn new_shared_preserves_arc_identity() {
        let shared: Arc<[u8]> = Arc::from([0xDE, 0xAD, 0xBE, 0xEF]);
        let stage_a = CachedShaderStage::new_shared(None, Some(Arc::clone(&shared)), None);
        let stage_b = CachedShaderStage::new_shared(None, Some(Arc::clone(&shared)), None);
        assert!(Arc::ptr_eq(
            stage_a.code.as_ref().unwrap(),
            stage_b.code.as_ref().unwrap()
        ));
    }
}
