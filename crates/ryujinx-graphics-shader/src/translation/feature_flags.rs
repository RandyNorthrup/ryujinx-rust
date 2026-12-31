// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader feature flags for the code generator.

use bitflags::bitflags;

bitflags! {
    /// Features used by the shader that must be known by the code generator.
    ///
    /// These typically affect the declarations emitted in the shader header.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct FeatureFlags: u16 {
        /// No features.
        const NONE = 0;
        /// Uses `FragCoord.xy` -- affected by resolution scaling.
        const FRAG_COORD_XY = 1 << 1;
        /// Uses bindless texture handles.
        const BINDLESS = 1 << 2;
        /// Uses `gl_InstanceID`.
        const INSTANCE_ID = 1 << 3;
        /// Uses draw parameters (base vertex / base instance).
        const DRAW_PARAMETERS = 1 << 4;
        /// Writes the render-target layer from a non-geometry stage.
        const RT_LAYER = 1 << 5;
        /// Uses warp shuffle operations.
        const SHUFFLE = 1 << 6;
        /// Uses `gl_ViewportIndex`.
        const VIEWPORT_INDEX = 1 << 7;
        /// Uses `gl_ViewportMask`.
        const VIEWPORT_MASK = 1 << 8;
        /// Uses legacy fixed-function vertex attributes.
        const FIXED_FUNC_ATTR = 1 << 9;
        /// Uses local (per-thread) memory.
        const LOCAL_MEMORY = 1 << 10;
        /// Uses shared (workgroup) memory.
        const SHARED_MEMORY = 1 << 11;
        /// Performs buffer/image store operations.
        const STORE = 1 << 12;
        /// Vertex/tessellation/geometry stage running as compute.
        const VTG_AS_COMPUTE = 1 << 13;
        /// Writes `gl_PointSize` from a VTG stage.
        const POINT_SIZE = 1 << 14;
    }
}
