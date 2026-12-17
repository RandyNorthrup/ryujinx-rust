// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Shader code addresses in memory for each shader stage.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderAddresses {
    /// Vertex shader A address.
    pub vertex_a: u64,
    /// Vertex shader B address.
    pub vertex_b: u64,
    /// Tessellation control shader address.
    pub tess_control: u64,
    /// Tessellation evaluation shader address.
    pub tess_evaluation: u64,
    /// Geometry shader address.
    pub geometry: u64,
    /// Fragment shader address.
    pub fragment: u64,
}

impl ShaderAddresses {
    /// Returns a view of all 6 addresses as a slice.
    #[must_use]
    pub const fn as_array(&self) -> [u64; 6] {
        [
            self.vertex_a,
            self.vertex_b,
            self.tess_control,
            self.tess_evaluation,
            self.geometry,
            self.fragment,
        ]
    }
}
