// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::PrimitiveTopology;

/// Draw primitive type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PrimitiveType {
    /// Point list.
    Points = 0,
    /// Line list.
    Lines = 1,
    /// Line loop.
    LineLoop = 2,
    /// Line strip.
    LineStrip = 3,
    /// Triangle list.
    Triangles = 4,
    /// Triangle strip.
    TriangleStrip = 5,
    /// Triangle fan.
    TriangleFan = 6,
    /// Quad list.
    Quads = 7,
    /// Quad strip.
    QuadStrip = 8,
    /// Polygon.
    Polygon = 9,
    /// Lines with adjacency.
    LinesAdjacency = 10,
    /// Line strip with adjacency.
    LineStripAdjacency = 11,
    /// Triangles with adjacency.
    TrianglesAdjacency = 12,
    /// Triangle strip with adjacency.
    TriangleStripAdjacency = 13,
    /// Patches (tessellation).
    Patches = 14,
}

/// Alternative primitive type that might override [`PrimitiveType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PrimitiveTypeOverride {
    /// Point list.
    Points = 1,
    /// Line list.
    Lines = 2,
    /// Line strip.
    LineStrip = 3,
    /// Triangle list.
    Triangles = 4,
    /// Triangle strip.
    TriangleStrip = 5,
    /// Triangle fan.
    TriangleFan = 0x1015,
    /// Lines with adjacency.
    LinesAdjacency = 10,
    /// Line strip with adjacency.
    LineStripAdjacency = 11,
    /// Triangles with adjacency.
    TrianglesAdjacency = 12,
    /// Triangle strip with adjacency.
    TriangleStripAdjacency = 13,
    /// Patches (tessellation).
    Patches = 14,
}

/// Primitive type conversion utilities.
pub struct PrimitiveTypeConverter;

impl PrimitiveTypeConverter {
    /// Converts [`PrimitiveType`] to host-compatible [`PrimitiveTopology`].
    #[must_use]
    pub const fn convert(ty: PrimitiveType) -> PrimitiveTopology {
        match ty {
            PrimitiveType::Points => PrimitiveTopology::Points,
            PrimitiveType::Lines => PrimitiveTopology::Lines,
            PrimitiveType::LineLoop => PrimitiveTopology::LineLoop,
            PrimitiveType::LineStrip => PrimitiveTopology::LineStrip,
            PrimitiveType::Triangles => PrimitiveTopology::Triangles,
            PrimitiveType::TriangleStrip => PrimitiveTopology::TriangleStrip,
            PrimitiveType::TriangleFan => PrimitiveTopology::TriangleFan,
            PrimitiveType::Quads => PrimitiveTopology::Quads,
            PrimitiveType::QuadStrip => PrimitiveTopology::QuadStrip,
            PrimitiveType::Polygon => PrimitiveTopology::Polygon,
            PrimitiveType::LinesAdjacency => PrimitiveTopology::LinesAdjacency,
            PrimitiveType::LineStripAdjacency => PrimitiveTopology::LineStripAdjacency,
            PrimitiveType::TrianglesAdjacency => PrimitiveTopology::TrianglesAdjacency,
            PrimitiveType::TriangleStripAdjacency => PrimitiveTopology::TriangleStripAdjacency,
            PrimitiveType::Patches => PrimitiveTopology::Patches,
        }
    }

    /// Converts [`PrimitiveTypeOverride`] to host-compatible [`PrimitiveTopology`].
    #[must_use]
    pub const fn convert_override(ty: PrimitiveTypeOverride) -> PrimitiveTopology {
        match ty {
            PrimitiveTypeOverride::Points => PrimitiveTopology::Points,
            PrimitiveTypeOverride::Lines => PrimitiveTopology::Lines,
            PrimitiveTypeOverride::LineStrip => PrimitiveTopology::LineStrip,
            PrimitiveTypeOverride::Triangles => PrimitiveTopology::Triangles,
            PrimitiveTypeOverride::TriangleStrip => PrimitiveTopology::TriangleStrip,
            PrimitiveTypeOverride::TriangleFan => PrimitiveTopology::TriangleFan,
            PrimitiveTypeOverride::LinesAdjacency => PrimitiveTopology::LinesAdjacency,
            PrimitiveTypeOverride::LineStripAdjacency => PrimitiveTopology::LineStripAdjacency,
            PrimitiveTypeOverride::TrianglesAdjacency => PrimitiveTopology::TrianglesAdjacency,
            PrimitiveTypeOverride::TriangleStripAdjacency => {
                PrimitiveTopology::TriangleStripAdjacency
            }
            PrimitiveTypeOverride::Patches => PrimitiveTopology::Patches,
        }
    }
}
