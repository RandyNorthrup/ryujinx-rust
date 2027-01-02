// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! I/O variable identifiers for shader inputs/outputs.

/// Shader I/O variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IoVariable {
    /// Invalid/unused.
    Invalid = 0,
    /// Back-facing diffuse color.
    BackColorDiffuse = 1,
    /// Back-facing specular color.
    BackColorSpecular = 2,
    /// Base instance ID.
    BaseInstance = 3,
    /// Base vertex ID.
    BaseVertex = 4,
    /// Clip distance.
    ClipDistance = 5,
    /// Cooperative thread array ID.
    CtaId = 6,
    /// Draw index.
    DrawIndex = 7,
    /// Fog coordinate.
    FogCoord = 8,
    /// Fragment coordinate (`gl_FragCoord`).
    FragmentCoord = 9,
    /// Fragment output color.
    FragmentOutputColor = 10,
    /// Fragment output depth.
    FragmentOutputDepth = 11,
    /// Front-facing diffuse color.
    FrontColorDiffuse = 12,
    /// Front-facing specular color.
    FrontColorSpecular = 13,
    /// Front-facing flag (`gl_FrontFacing`).
    FrontFacing = 14,
    /// Global invocation ID.
    GlobalId = 15,
    /// Instance ID (`gl_InstanceID`).
    InstanceId = 16,
    /// Instance index (`gl_InstanceIndex`).
    InstanceIndex = 17,
    /// Invocation ID (tessellation/geometry).
    InvocationId = 18,
    /// Render target layer (`gl_Layer`).
    Layer = 19,
    /// Number of patch vertices.
    PatchVertices = 20,
    /// Point coordinate (`gl_PointCoord`).
    PointCoord = 21,
    /// Point size (`gl_PointSize`).
    PointSize = 22,
    /// Vertex position (`gl_Position`).
    Position = 23,
    /// Primitive ID.
    PrimitiveId = 24,
    /// Subgroup equal mask.
    SubgroupEqMask = 25,
    /// Subgroup greater-or-equal mask.
    SubgroupGeMask = 26,
    /// Subgroup greater-than mask.
    SubgroupGtMask = 27,
    /// Subgroup lane ID.
    SubgroupLaneId = 28,
    /// Subgroup less-or-equal mask.
    SubgroupLeMask = 29,
    /// Subgroup less-than mask.
    SubgroupLtMask = 30,
    /// Tessellation coordinate.
    TessellationCoord = 31,
    /// Tessellation inner level.
    TessellationLevelInner = 32,
    /// Tessellation outer level.
    TessellationLevelOuter = 33,
    /// Texture coordinate.
    TextureCoord = 34,
    /// Thread ID.
    ThreadId = 35,
    /// Thread kill flag.
    ThreadKill = 36,
    /// User-defined varying.
    UserDefined = 37,
    /// Vertex ID (`gl_VertexID`).
    VertexId = 38,
    /// Vertex index (`gl_VertexIndex`).
    VertexIndex = 39,
    /// Viewport index (`gl_ViewportIndex`).
    ViewportIndex = 40,
    /// Viewport mask (NV extension).
    ViewportMask = 41,
    /// Sample ID (`gl_SampleID`).
    SampleId = 42,
    /// Number of workgroups (`gl_NumWorkGroups`).
    NumWorkgroups = 43,
    /// Coverage mask of the fragment (`gl_SampleMaskIn`, or `gl_SampleMask` as an output).
    SampleMask = 44,
}

impl IoVariable {
    /// Convert from a raw `i32` discriminant.
    ///
    /// Returns `None` if the value is out of range.
    #[must_use]
    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Invalid),
            1 => Some(Self::BackColorDiffuse),
            2 => Some(Self::BackColorSpecular),
            3 => Some(Self::BaseInstance),
            4 => Some(Self::BaseVertex),
            5 => Some(Self::ClipDistance),
            6 => Some(Self::CtaId),
            7 => Some(Self::DrawIndex),
            8 => Some(Self::FogCoord),
            9 => Some(Self::FragmentCoord),
            10 => Some(Self::FragmentOutputColor),
            11 => Some(Self::FragmentOutputDepth),
            12 => Some(Self::FrontColorDiffuse),
            13 => Some(Self::FrontColorSpecular),
            14 => Some(Self::FrontFacing),
            15 => Some(Self::GlobalId),
            16 => Some(Self::InstanceId),
            17 => Some(Self::InstanceIndex),
            18 => Some(Self::InvocationId),
            19 => Some(Self::Layer),
            20 => Some(Self::PatchVertices),
            21 => Some(Self::PointCoord),
            22 => Some(Self::PointSize),
            23 => Some(Self::Position),
            24 => Some(Self::PrimitiveId),
            25 => Some(Self::SubgroupEqMask),
            26 => Some(Self::SubgroupGeMask),
            27 => Some(Self::SubgroupGtMask),
            28 => Some(Self::SubgroupLaneId),
            29 => Some(Self::SubgroupLeMask),
            30 => Some(Self::SubgroupLtMask),
            31 => Some(Self::TessellationCoord),
            32 => Some(Self::TessellationLevelInner),
            33 => Some(Self::TessellationLevelOuter),
            34 => Some(Self::TextureCoord),
            35 => Some(Self::ThreadId),
            36 => Some(Self::ThreadKill),
            37 => Some(Self::UserDefined),
            38 => Some(Self::VertexId),
            39 => Some(Self::VertexIndex),
            40 => Some(Self::ViewportIndex),
            41 => Some(Self::ViewportMask),
            42 => Some(Self::SampleId),
            43 => Some(Self::NumWorkgroups),
            44 => Some(Self::SampleMask),
            _ => None,
        }
    }
}
