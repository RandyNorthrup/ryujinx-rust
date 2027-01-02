// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Public enums used across the shader translator.

use bitflags::bitflags;

/// Alpha test comparison operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AlphaTestOp {
    /// Always fails.
    Never = 1,
    /// Passes if less than reference.
    Less = 2,
    /// Passes if equal to reference.
    Equal = 3,
    /// Passes if less than or equal to reference.
    LessOrEqual = 4,
    /// Passes if greater than reference.
    Greater = 5,
    /// Passes if not equal to reference.
    NotEqual = 6,
    /// Passes if greater than or equal to reference.
    GreaterOrEqual = 7,
    /// Always passes.
    #[default]
    Always = 8,
}

bitflags! {
    /// Vertex attribute type flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct AttributeType: u8 {
        /// 32-bit float.
        const FLOAT = 0;
        /// Signed 32-bit integer.
        const SINT = 1;
        /// Unsigned 32-bit integer.
        const UINT = 2;
        /// Signed scaled format.
        const SSCALED = 3;
        /// Unsigned scaled format.
        const USCALED = 4;
        /// Packed vertex format.
        const PACKED = 1 << 6;
        /// Packed RGB10A2 signed format.
        const PACKED_RGB10A2_SIGNED = 1 << 7;
        /// Any packed format mask.
        const ANY_PACKED = Self::PACKED.bits() | Self::PACKED_RGB10A2_SIGNED.bits();
    }
}

impl Default for AttributeType {
    fn default() -> Self {
        Self::FLOAT
    }
}

impl AttributeType {
    /// Element [`AggregateType`](crate::translation::aggregate_type::AggregateType)
    /// for fragment color outputs (`Float`, `Sint`, `Uint`), matching C#
    /// `AttributeTypeExtensions.Aggregate`.
    #[must_use]
    pub const fn aggregate(self) -> crate::translation::aggregate_type::AggregateType {
        use crate::translation::aggregate_type::AggregateType;
        match self.bits() & !Self::ANY_PACKED.bits() {
            1 => AggregateType::S32,
            2 => AggregateType::U32,
            _ => AggregateType::FP32,
        }
    }

    /// Element [`AggregateType`](crate::translation::aggregate_type::AggregateType)
    /// for vertex shader inputs: maps `Sscaled`/`Uscaled` to `S32`/`U32` when
    /// the host does not support scaled vertex formats natively, matching C#
    /// `AttributeTypeExtensions.AsAggregate`.
    #[must_use]
    pub const fn as_aggregate(
        self,
        supports_scaled_formats: bool,
    ) -> crate::translation::aggregate_type::AggregateType {
        use crate::translation::aggregate_type::AggregateType;
        match self.bits() & !Self::ANY_PACKED.bits() {
            1 => AggregateType::S32,
            2 => AggregateType::U32,
            3 => {
                if supports_scaled_formats {
                    AggregateType::FP32
                } else {
                    AggregateType::S32
                }
            }
            4 => {
                if supports_scaled_formats {
                    AggregateType::FP32
                } else {
                    AggregateType::U32
                }
            }
            _ => AggregateType::FP32,
        }
    }
}

bitflags! {
    /// Buffer usage flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BufferUsageFlags: u8 {
        /// No special usage.
        const NONE = 0;
        /// Buffer is written to.
        const WRITE = 1 << 0;
    }
}

/// Input primitive topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum InputTopology {
    /// Point primitives.
    Points = 0,
    /// Line primitives.
    Lines = 1,
    /// Lines with adjacency.
    LinesAdjacency = 2,
    /// Triangle primitives.
    #[default]
    Triangles = 3,
    /// Triangles with adjacency.
    TrianglesAdjacency = 4,
}

impl InputTopology {
    /// Number of input vertices per primitive.
    #[must_use]
    pub const fn input_vertex_count(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::LinesAdjacency => 4,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 6,
        }
    }

    /// Number of input vertices excluding adjacency data.
    #[must_use]
    pub const fn input_vertex_count_no_adjacency(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines | Self::LinesAdjacency => 2,
            Self::Triangles | Self::TrianglesAdjacency => 3,
        }
    }

    /// GLSL layout qualifier string.
    #[must_use]
    pub const fn glsl_string(self) -> &'static str {
        match self {
            Self::Points => "points",
            Self::Lines => "lines",
            Self::LinesAdjacency => "lines_adjacency",
            Self::Triangles => "triangles",
            Self::TrianglesAdjacency => "triangles_adjacency",
        }
    }
}

/// Output primitive topology (internal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OutputTopology {
    /// Point list.
    PointList = 1,
    /// Line strip.
    LineStrip = 6,
    /// Triangle strip.
    TriangleStrip = 7,
}

impl OutputTopology {
    /// Returns the GLSL layout qualifier string.
    #[must_use]
    pub const fn glsl_string(self) -> &'static str {
        match self {
            Self::PointList => "points",
            Self::LineStrip => "line_strip",
            Self::TriangleStrip => "triangle_strip",
        }
    }
}

/// Sampler type flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerType(u32);

impl SamplerType {
    /// No sampler.
    pub const NONE: Self = Self(0);
    /// 1D texture.
    pub const TEXTURE_1D: Self = Self(1);
    /// Buffer texture.
    pub const TEXTURE_BUFFER: Self = Self(2);
    /// 2D texture.
    pub const TEXTURE_2D: Self = Self(3);
    /// 3D texture.
    pub const TEXTURE_3D: Self = Self(4);
    /// Cube texture.
    pub const TEXTURE_CUBE: Self = Self(5);

    /// Base type mask.
    pub const MASK: u32 = 0xFF;
    /// Array texture flag.
    pub const ARRAY: Self = Self(1 << 8);
    /// Multisampled texture flag.
    pub const MULTISAMPLE: Self = Self(1 << 9);
    /// Shadow/depth comparison flag.
    pub const SHADOW: Self = Self(1 << 10);

    /// Create from raw value.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Raw value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Base sampler type without flags.
    #[must_use]
    pub const fn base_type(self) -> u32 {
        self.0 & Self::MASK
    }

    /// Whether this is an array texture.
    #[must_use]
    pub const fn is_array(self) -> bool {
        self.0 & Self::ARRAY.0 != 0
    }

    /// Whether this is multisampled.
    #[must_use]
    pub const fn is_multisample(self) -> bool {
        self.0 & Self::MULTISAMPLE.0 != 0
    }

    /// Whether this is a shadow/depth comparison sampler.
    #[must_use]
    pub const fn is_shadow(self) -> bool {
        self.0 & Self::SHADOW.0 != 0
    }

    /// Number of coordinate dimensions.
    #[must_use]
    pub const fn dimensions(self) -> u32 {
        match self.base_type() {
            1 | 2 => 1,
            3 => 2,
            4 | 5 => 3,
            _ => 0,
        }
    }

    /// Short type name suffix (e.g. `2d`, `cube`, `3dms`).
    ///
    /// # Panics
    /// Panics if the base type is not a valid sampler type.
    #[must_use]
    pub fn short_type_name(self) -> String {
        let mut name = match self.base_type() {
            1 => "1d".to_owned(),
            2 => "b".to_owned(),
            3 => "2d".to_owned(),
            4 => "3d".to_owned(),
            5 => "cube".to_owned(),
            _ => panic!("Invalid sampler type"),
        };
        if self.is_multisample() {
            name.push_str("ms");
        }
        if self.is_array() {
            name.push('a');
        }
        if self.is_shadow() {
            name.push('s');
        }
        name
    }

    /// Returns the GLSL sampler type name (e.g. `sampler2DArray`).
    ///
    /// # Panics
    /// Panics if the base type is not a valid sampler type.
    #[must_use]
    pub fn glsl_sampler_type_name(self) -> String {
        let mut name = match self.base_type() {
            0 => "sampler".to_owned(),
            1 => "sampler1D".to_owned(),
            2 => "samplerBuffer".to_owned(),
            3 => "sampler2D".to_owned(),
            4 => "sampler3D".to_owned(),
            5 => "samplerCube".to_owned(),
            _ => panic!("Invalid sampler type"),
        };
        if self.is_multisample() {
            name.push_str("MS");
        }
        if self.is_array() {
            name.push_str("Array");
        }
        if self.is_shadow() {
            name.push_str("Shadow");
        }
        name
    }

    /// Returns the GLSL texture type name (e.g. `texture2DArray`).
    ///
    /// # Panics
    /// Panics if the base type is not a valid texture type.
    #[must_use]
    pub fn glsl_texture_type_name(self) -> String {
        let mut name = match self.base_type() {
            1 => "texture1D".to_owned(),
            2 => "textureBuffer".to_owned(),
            3 => "texture2D".to_owned(),
            4 => "texture3D".to_owned(),
            5 => "textureCube".to_owned(),
            _ => panic!("Invalid texture type"),
        };
        if self.is_multisample() {
            name.push_str("MS");
        }
        if self.is_array() {
            name.push_str("Array");
        }
        name
    }

    /// Returns the GLSL image type name (e.g. `uimage2DArray`).
    ///
    /// # Panics
    /// Panics if the base type is not a valid image type.
    #[must_use]
    pub fn glsl_image_type_name(
        self,
        component_type: crate::translation::aggregate_type::AggregateType,
    ) -> String {
        let mut name = match self.base_type() {
            1 => "image1D".to_owned(),
            2 => "imageBuffer".to_owned(),
            3 => "image2D".to_owned(),
            4 => "image3D".to_owned(),
            5 => "imageCube".to_owned(),
            _ => panic!("Invalid sampler type for image"),
        };
        if self.is_multisample() {
            name.push_str("MS");
        }
        if self.is_array() {
            name.push_str("Array");
        }
        if component_type == crate::translation::aggregate_type::AggregateType::U32 {
            name.insert(0, 'u');
        } else if component_type == crate::translation::aggregate_type::AggregateType::S32 {
            name.insert(0, 'i');
        }
        name
    }
}

impl std::ops::BitOr for SamplerType {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl Default for SamplerType {
    fn default() -> Self {
        Self::TEXTURE_2D
    }
}

// Re-export canonical definitions from GAL to avoid duplication.
pub use ryujinx_graphics_gal::traits::{SHADER_STAGE_COUNT, ShaderStage, TargetLanguage};

/// Tessellation patch type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TessPatchType {
    /// Isoline subdivision.
    #[default]
    Isolines = 0,
    /// Triangle subdivision.
    Triangles = 1,
    /// Quad subdivision.
    Quads = 2,
}

impl TessPatchType {
    /// GLSL layout qualifier string.
    #[must_use]
    pub const fn glsl(self) -> &'static str {
        match self {
            Self::Isolines => "isolines",
            Self::Triangles => "triangles",
            Self::Quads => "quads",
        }
    }
}

/// Tessellation spacing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
#[allow(clippy::enum_variant_names)]
pub enum TessSpacing {
    /// Equal spacing.
    #[default]
    EqualSpacing = 0,
    /// Fractional even spacing.
    FractionalEvenSpacing = 1,
    /// Fractional odd spacing.
    FractionalOddSpacing = 2,
}

impl TessSpacing {
    /// GLSL layout qualifier string.
    #[must_use]
    pub const fn glsl(self) -> &'static str {
        match self {
            Self::EqualSpacing => "equal_spacing",
            Self::FractionalEvenSpacing => "fractional_even_spacing",
            Self::FractionalOddSpacing => "fractional_odd_spacing",
        }
    }
}

/// Texture format for image operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TextureFormat {
    /// Unknown format.
    #[default]
    Unknown = 0,
    /// R8 unsigned normalized.
    R8Unorm,
    /// R8 signed normalized.
    R8Snorm,
    /// R8 unsigned integer.
    R8Uint,
    /// R8 signed integer.
    R8Sint,
    /// R16 float.
    R16Float,
    /// R16 unsigned normalized.
    R16Unorm,
    /// R16 signed normalized.
    R16Snorm,
    /// R16 unsigned integer.
    R16Uint,
    /// R16 signed integer.
    R16Sint,
    /// R32 float.
    R32Float,
    /// R32 unsigned integer.
    R32Uint,
    /// R32 signed integer.
    R32Sint,
    /// RG8 unsigned normalized.
    R8G8Unorm,
    /// RG8 signed normalized.
    R8G8Snorm,
    /// RG8 unsigned integer.
    R8G8Uint,
    /// RG8 signed integer.
    R8G8Sint,
    /// RG16 float.
    R16G16Float,
    /// RG16 unsigned normalized.
    R16G16Unorm,
    /// RG16 signed normalized.
    R16G16Snorm,
    /// RG16 unsigned integer.
    R16G16Uint,
    /// RG16 signed integer.
    R16G16Sint,
    /// RG32 float.
    R32G32Float,
    /// RG32 unsigned integer.
    R32G32Uint,
    /// RG32 signed integer.
    R32G32Sint,
    /// RGBA8 unsigned normalized.
    R8G8B8A8Unorm,
    /// RGBA8 signed normalized.
    R8G8B8A8Snorm,
    /// RGBA8 unsigned integer.
    R8G8B8A8Uint,
    /// RGBA8 signed integer.
    R8G8B8A8Sint,
    /// RGBA16 float.
    R16G16B16A16Float,
    /// RGBA16 unsigned normalized.
    R16G16B16A16Unorm,
    /// RGBA16 signed normalized.
    R16G16B16A16Snorm,
    /// RGBA16 unsigned integer.
    R16G16B16A16Uint,
    /// RGBA16 signed integer.
    R16G16B16A16Sint,
    /// RGBA32 float.
    R32G32B32A32Float,
    /// RGBA32 unsigned integer.
    R32G32B32A32Uint,
    /// RGBA32 signed integer.
    R32G32B32A32Sint,
    /// RGB10A2 unsigned normalized.
    R10G10B10A2Unorm,
    /// RGB10A2 unsigned integer.
    R10G10B10A2Uint,
    /// R11G11B10 float.
    R11G11B10Float,
    /// Unknown format with unsigned integer components.
    UnknownUint,
    /// Unknown format with signed integer components.
    UnknownSint,
}

impl TextureFormat {
    /// Returns `true` for the formats that images are declared without a format for.
    #[must_use]
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown | Self::UnknownUint | Self::UnknownSint)
    }

    /// Unknown format with the same type of components.
    #[must_use]
    pub const fn to_unknown(self) -> Self {
        match self.component_type() {
            AggregateType::U32 => Self::UnknownUint,
            AggregateType::S32 => Self::UnknownSint,
            _ => Self::Unknown,
        }
    }

    /// GLSL image format qualifier string.
    #[must_use]
    pub const fn to_glsl_format(self) -> &'static str {
        match self {
            Self::Unknown | Self::UnknownUint | Self::UnknownSint => "",
            Self::R8Unorm => "r8",
            Self::R8Snorm => "r8_snorm",
            Self::R8Uint => "r8ui",
            Self::R8Sint => "r8i",
            Self::R16Float => "r16f",
            Self::R16Unorm => "r16",
            Self::R16Snorm => "r16_snorm",
            Self::R16Uint => "r16ui",
            Self::R16Sint => "r16i",
            Self::R32Float => "r32f",
            Self::R32Uint => "r32ui",
            Self::R32Sint => "r32i",
            Self::R8G8Unorm => "rg8",
            Self::R8G8Snorm => "rg8_snorm",
            Self::R8G8Uint => "rg8ui",
            Self::R8G8Sint => "rg8i",
            Self::R16G16Float => "rg16f",
            Self::R16G16Unorm => "rg16",
            Self::R16G16Snorm => "rg16_snorm",
            Self::R16G16Uint => "rg16ui",
            Self::R16G16Sint => "rg16i",
            Self::R32G32Float => "rg32f",
            Self::R32G32Uint => "rg32ui",
            Self::R32G32Sint => "rg32i",
            Self::R8G8B8A8Unorm => "rgba8",
            Self::R8G8B8A8Snorm => "rgba8_snorm",
            Self::R8G8B8A8Uint => "rgba8ui",
            Self::R8G8B8A8Sint => "rgba8i",
            Self::R16G16B16A16Float => "rgba16f",
            Self::R16G16B16A16Unorm => "rgba16",
            Self::R16G16B16A16Snorm => "rgba16_snorm",
            Self::R16G16B16A16Uint => "rgba16ui",
            Self::R16G16B16A16Sint => "rgba16i",
            Self::R32G32B32A32Float => "rgba32f",
            Self::R32G32B32A32Uint => "rgba32ui",
            Self::R32G32B32A32Sint => "rgba32i",
            Self::R10G10B10A2Unorm => "rgb10_a2",
            Self::R10G10B10A2Uint => "rgb10_a2ui",
            Self::R11G11B10Float => "r11f_g11f_b10f",
        }
    }

    /// Component aggregate type.
    #[must_use]
    pub const fn component_type(self) -> AggregateType {
        match self {
            Self::R8Uint
            | Self::R16Uint
            | Self::R32Uint
            | Self::R8G8Uint
            | Self::R16G16Uint
            | Self::R32G32Uint
            | Self::R8G8B8A8Uint
            | Self::R16G16B16A16Uint
            | Self::R32G32B32A32Uint
            | Self::R10G10B10A2Uint
            | Self::UnknownUint => AggregateType::U32,
            Self::R8Sint
            | Self::R16Sint
            | Self::R32Sint
            | Self::R8G8Sint
            | Self::R16G16Sint
            | Self::R32G32Sint
            | Self::R8G8B8A8Sint
            | Self::R16G16B16A16Sint
            | Self::R32G32B32A32Sint
            | Self::UnknownSint => AggregateType::S32,
            _ => AggregateType::FP32,
        }
    }
}

/// Texture handle type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TextureHandleType {
    /// Combined texture+sampler.
    CombinedSampler = 0,
    /// Separate sampler handle.
    SeparateSamplerHandle = 1,
    /// Separate sampler ID.
    SeparateSamplerId = 2,
    /// Separate constant sampler handle.
    SeparateConstantSamplerHandle = 3,
    /// Direct handle.
    Direct = 4,
    /// Handle that is computed from memory that is constant for the draw. The
    /// texture offset is an index for `ShaderProgramInfo::handle_expr`.
    Computed = 5,
}

bitflags! {
    /// Texture usage flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TextureUsageFlags: u8 {
        /// No special usage.
        const NONE = 0;
        /// Resolution scale not supported.
        const RES_SCALE_UNSUPPORTED = 1 << 0;
        /// Needs scale value in support buffer.
        const NEEDS_SCALE_VALUE = 1 << 1;
        /// Used for image store operations.
        const IMAGE_STORE = 1 << 2;
        /// Coherent image access.
        const IMAGE_COHERENT = 1 << 3;
    }
}

/// Target graphics API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TargetApi {
    /// OpenGL.
    OpenGl = 0,
    /// Vulkan.
    Vulkan = 1,
}

/// Aggregate data type used in the shader IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AggregateType {
    /// Invalid / void.
    Void = 0,
    /// Boolean (predicate).
    Bool = 1,
    /// 32-bit float.
    FP32 = 2,
    /// 64-bit float.
    FP64 = 3,
    /// Signed 32-bit integer.
    S32 = 4,
    /// Unsigned 32-bit integer.
    U32 = 5,
}
