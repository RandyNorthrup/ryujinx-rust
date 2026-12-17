// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Paths where shader code was dumped on disk.

use ryujinx_graphics_shader::program::ShaderProgram;

/// Paths where shader code was dumped on disk.
#[derive(Default)]
pub struct ShaderDumpPaths {
    /// Path where the full shader code with header was dumped.
    pub full_path: Option<String>,
    /// Path where the shader code without header was dumped.
    pub code_path: Option<String>,
}

impl ShaderDumpPaths {
    /// Creates a new shader dump paths structure.
    #[must_use]
    pub const fn new(full_path: Option<String>, code_path: Option<String>) -> Self {
        Self {
            full_path,
            code_path,
        }
    }

    /// Returns `true` if both paths are present (shader was dumped).
    #[must_use]
    pub const fn has_path(&self) -> bool {
        self.full_path.is_some() && self.code_path.is_some()
    }

    /// Prepends the shader paths as comments on the program source.
    pub fn prepend(&self, program: &mut ShaderProgram) {
        if self.has_path() {
            if let Some(ref code_path) = self.code_path {
                program.prepend(&format!("// {code_path}"));
            }
            if let Some(ref full_path) = self.full_path {
                program.prepend(&format!("// {full_path}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_path_both_set() {
        let paths = ShaderDumpPaths::new(
            Some("/tmp/full.glsl".to_string()),
            Some("/tmp/code.glsl".to_string()),
        );
        assert!(paths.has_path());
    }

    #[test]
    fn has_path_none() {
        let paths = ShaderDumpPaths::new(None, None);
        assert!(!paths.has_path());
    }

    #[test]
    fn has_path_partial() {
        let paths = ShaderDumpPaths::new(Some("/tmp/full.glsl".to_string()), None);
        assert!(!paths.has_path());
    }
}
