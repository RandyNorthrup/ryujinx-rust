// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 2D engine class state enums, auto-generated from NVIDIA Maxwell definitions.

/// Notify type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NotifyType {
    /// Write only.
    WriteOnly = 0,
    /// Write then awaken.
    WriteThenAwaken = 1,
}

/// Destination surface format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum SetDstFormatV {
    /// ARGB 32-bit.
    A8r8g8b8 = 207,
    /// ARGB 32-bit linear.
    A8rl8gl8bl8 = 208,
    /// ARGB 10-10-10-2.
    A2r10g10b10 = 223,
    /// ABGR 32-bit.
    A8b8g8r8 = 213,
    /// ABGR 32-bit linear.
    A8bl8gl8rl8 = 214,
    /// ABGR 10-10-10-2.
    A2b10g10r10 = 209,
    /// XRGB 32-bit.
    X8r8g8b8 = 230,
    /// XRGB 32-bit linear.
    X8rl8gl8bl8 = 231,
    /// XBGR 32-bit.
    X8b8g8r8 = 249,
    /// XBGR 32-bit linear.
    X8bl8gl8rl8 = 250,
    /// RGB 5-6-5.
    R5g6b5 = 232,
    /// ARGB 1-5-5-5.
    A1r5g5b5 = 233,
    /// XRGB 1-5-5-5.
    X1r5g5b5 = 248,
    /// Luminance 8-bit.
    Y8 = 243,
    /// Luminance 16-bit.
    Y16 = 238,
    /// Luminance 32-bit.
    Y32 = 255,
    /// Z1 RGB 5-5-5.
    Z1r5g5b5 = 251,
    /// O1 RGB 5-5-5.
    O1r5g5b5 = 252,
    /// Z8 RGB 8-8-8.
    Z8r8g8b8 = 253,
    /// O8 RGB 8-8-8.
    O8r8g8b8 = 254,
    /// Y18 X8.
    Y18x8 = 28,
    /// Float16 R.
    Rf16 = 242,
    /// Float32 R.
    Rf32 = 229,
    /// Float32 RG.
    Rf32Gf32 = 203,
    /// Float16 RGBA.
    Rf16Gf16Bf16Af16 = 202,
    /// Float16 RGBX.
    Rf16Gf16Bf16X16 = 206,
    /// Float32 RGBA.
    Rf32Gf32Bf32Af32 = 192,
    /// Float32 RGBX.
    Rf32Gf32Bf32X32 = 195,
    /// 16-bit RGBA.
    R16G16B16A16 = 198,
    /// Normalized 16-bit RGBA.
    Rn16Gn16Bn16An16 = 199,
    /// Float B10 G11 R11.
    Bf10gf11rf11 = 224,
    /// Normalized 8-bit ABGR.
    An8bn8gn8rn8 = 215,
    /// Float16 RG.
    Rf16Gf16 = 222,
    /// 16-bit RG.
    R16G16 = 218,
    /// Normalized 16-bit RG.
    Rn16Gn16 = 219,
    /// 8-bit GR.
    G8r8 = 234,
    /// Normalized 8-bit GR.
    Gn8rn8 = 235,
    /// Normalized 16-bit R.
    Rn16 = 239,
    /// Normalized 8-bit R.
    Rn8 = 244,
    /// Alpha 8-bit.
    A8 = 247,
}

/// Destination memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstMemoryLayoutV {
    /// Block-linear.
    Blocklinear = 0,
    /// Pitch-linear.
    Pitch = 1,
}

/// Destination block size height in GOBs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstBlockSizeHeight {
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Destination block size depth in GOBs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetDstBlockSizeDepth {
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Source surface format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum SetSrcFormatV {
    /// ARGB 32-bit.
    A8r8g8b8 = 207,
    /// ARGB 32-bit linear.
    A8rl8gl8bl8 = 208,
    /// ARGB 10-10-10-2.
    A2r10g10b10 = 223,
    /// ABGR 32-bit.
    A8b8g8r8 = 213,
    /// ABGR 32-bit linear.
    A8bl8gl8rl8 = 214,
    /// ABGR 10-10-10-2.
    A2b10g10r10 = 209,
    /// XRGB 32-bit.
    X8r8g8b8 = 230,
    /// XRGB 32-bit linear.
    X8rl8gl8bl8 = 231,
    /// XBGR 32-bit.
    X8b8g8r8 = 249,
    /// XBGR 32-bit linear.
    X8bl8gl8rl8 = 250,
    /// RGB 5-6-5.
    R5g6b5 = 232,
    /// ARGB 1-5-5-5.
    A1r5g5b5 = 233,
    /// XRGB 1-5-5-5.
    X1r5g5b5 = 248,
    /// Luminance 8-bit.
    Y8 = 243,
    /// Alpha-luminance 8-bit.
    Ay8 = 29,
    /// Luminance 16-bit.
    Y16 = 238,
    /// Luminance 32-bit.
    Y32 = 255,
    /// Z1 RGB 5-5-5.
    Z1r5g5b5 = 251,
    /// O1 RGB 5-5-5.
    O1r5g5b5 = 252,
    /// Z8 RGB 8-8-8.
    Z8r8g8b8 = 253,
    /// O8 RGB 8-8-8.
    O8r8g8b8 = 254,
    /// Y18 X8.
    Y18x8 = 28,
    /// Float16 R.
    Rf16 = 242,
    /// Float32 R.
    Rf32 = 229,
    /// Float32 RG.
    Rf32Gf32 = 203,
    /// Float16 RGBA.
    Rf16Gf16Bf16Af16 = 202,
    /// Float16 RGBX.
    Rf16Gf16Bf16X16 = 206,
    /// Float32 RGBA.
    Rf32Gf32Bf32Af32 = 192,
    /// Float32 RGBX.
    Rf32Gf32Bf32X32 = 195,
    /// 16-bit RGBA.
    R16G16B16A16 = 198,
    /// Normalized 16-bit RGBA.
    Rn16Gn16Bn16An16 = 199,
    /// Float B10 G11 R11.
    Bf10gf11rf11 = 224,
    /// Normalized 8-bit ABGR.
    An8bn8gn8rn8 = 215,
    /// Float16 RG.
    Rf16Gf16 = 222,
    /// 16-bit RG.
    R16G16 = 218,
    /// Normalized 16-bit RG.
    Rn16Gn16 = 219,
    /// 8-bit GR.
    G8r8 = 234,
    /// Normalized 8-bit GR.
    Gn8rn8 = 235,
    /// Normalized 16-bit R.
    Rn16 = 239,
    /// Normalized 8-bit R.
    Rn8 = 244,
    /// Alpha 8-bit.
    A8 = 247,
}

/// Source memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetSrcMemoryLayoutV {
    /// Block-linear.
    Blocklinear = 0,
    /// Pitch-linear.
    Pitch = 1,
}

/// Source block size height in GOBs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetSrcBlockSizeHeight {
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Source block size depth in GOBs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetSrcBlockSizeDepth {
    /// One GOB.
    OneGob = 0,
    /// Two GOBs.
    TwoGobs = 1,
    /// Four GOBs.
    FourGobs = 2,
    /// Eight GOBs.
    EightGobs = 3,
    /// Sixteen GOBs.
    SixteenGobs = 4,
    /// Thirty-two GOBs.
    ThirtytwoGobs = 5,
}

/// Texture data cache invalidation scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TwodInvalidateTextureDataCacheV {
    /// L1 only.
    L1Only = 0,
    /// L2 only.
    L2Only = 1,
    /// L1 and L2.
    L1AndL2 = 2,
}

/// Sector promotion mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemorySectorPromotionV {
    /// No promotion.
    NoPromotion = 0,
    /// Promote to 2V.
    PromoteTo2V = 1,
    /// Promote to 2H.
    PromoteTo2H = 2,
    /// Promote to 4.
    PromoteTo4 = 3,
}

/// Number of processing clusters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetNumProcessingClustersV {
    /// Use all clusters.
    All = 0,
    /// Use one cluster.
    One = 1,
}

/// Color key format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetColorKeyFormatV {
    /// A16 R5G6B5.
    A16r5g6b5 = 0,
    /// A1 R5G5B5.
    A1r5g5b5 = 1,
    /// A8 R8G8B8.
    A8r8g8b8 = 2,
    /// A2 R10G10B10.
    A2r10g10b10 = 3,
    /// Y8.
    Y8 = 4,
    /// Y16.
    Y16 = 5,
    /// Y32.
    Y32 = 6,
}

/// 2D operation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetOperationV {
    /// Source copy with AND.
    SrccopyAnd = 0,
    /// ROP with AND.
    RopAnd = 1,
    /// Blend with AND.
    BlendAnd = 2,
    /// Source copy.
    Srccopy = 3,
    /// ROP.
    Rop = 4,
    /// Source copy pre-multiplied.
    SrccopyPremult = 5,
    /// Blend pre-multiplied.
    BlendPremult = 6,
}

/// Pattern select mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPatternSelectV {
    /// Monochrome 8x8.
    Monochrome8x8 = 0,
    /// Monochrome 64x1.
    Monochrome64x1 = 1,
    /// Monochrome 1x64.
    Monochrome1x64 = 2,
    /// Color pattern.
    Color = 3,
}

/// Render enable override mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetRenderEnableOverrideMode {
    /// Use render enable.
    UseRenderEnable = 0,
    /// Always render.
    AlwaysRender = 1,
    /// Never render.
    NeverRender = 2,
}

/// Horizontal copy direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemoryDirectionHorizontal {
    /// Hardware decides.
    HwDecides = 0,
    /// Left to right.
    LeftToRight = 1,
    /// Right to left.
    RightToLeft = 2,
}

/// Vertical copy direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemoryDirectionVertical {
    /// Hardware decides.
    HwDecides = 0,
    /// Top to bottom.
    TopToBottom = 1,
    /// Bottom to top.
    BottomToTop = 2,
}

/// Monochrome pattern color format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetMonochromePatternColorFormatV {
    /// A8 X8 R5G6B5.
    A8x8r5g6b5 = 0,
    /// A1 R5G5B5.
    A1r5g5b5 = 1,
    /// A8 R8G8B8.
    A8r8g8b8 = 2,
    /// A8 Y8.
    A8y8 = 3,
    /// A8 X8 Y16.
    A8x8y16 = 4,
    /// Y32.
    Y32 = 5,
    /// Byte expand.
    ByteExpand = 6,
}

/// Monochrome pattern format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetMonochromePatternFormatV {
    /// CGA 6 M1 format.
    Cga6M1 = 0,
    /// Little-endian M1 format.
    LeM1 = 1,
}

/// MME DMA reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MmeDmaReductionReductionOp {
    /// Add.
    RedAdd = 0,
    /// Minimum.
    RedMin = 1,
    /// Maximum.
    RedMax = 2,
    /// Increment.
    RedInc = 3,
    /// Decrement.
    RedDec = 4,
    /// Bitwise AND.
    RedAnd = 5,
    /// Bitwise OR.
    RedOr = 6,
    /// Bitwise XOR.
    RedXor = 7,
}

/// MME DMA reduction format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MmeDmaReductionReductionFormat {
    /// Unsigned.
    Unsigned = 0,
    /// Signed.
    Signed = 1,
}

/// MME DMA reduction size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MmeDmaReductionReductionSize {
    /// Four bytes.
    FourBytes = 0,
    /// Eight bytes.
    EightBytes = 1,
}

/// MME data FIFO configuration size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetMmeDataFifoConfigFifoSize {
    /// 0 KB.
    Size0kb = 0,
    /// 4 KB.
    Size4kb = 1,
    /// 8 KB.
    Size8kb = 2,
    /// 12 KB.
    Size12kb = 3,
    /// 16 KB.
    Size16kb = 4,
}

/// Solid primitive render mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RenderSolidPrimModeV {
    /// Points.
    Points = 0,
    /// Lines.
    Lines = 1,
    /// Polyline.
    Polyline = 2,
    /// Triangles.
    Triangles = 3,
    /// Rectangles.
    Rects = 4,
}

/// Solid primitive render color format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum SetRenderSolidPrimColorFormatV {
    /// Float32 RGBA.
    Rf32Gf32Bf32Af32 = 192,
    /// Float16 RGBA.
    Rf16Gf16Bf16Af16 = 202,
    /// Float32 RG.
    Rf32Gf32 = 203,
    /// ARGB 32-bit.
    A8r8g8b8 = 207,
    /// ARGB 10-10-10-2.
    A2r10g10b10 = 223,
    /// ABGR 32-bit.
    A8b8g8r8 = 213,
    /// ABGR 10-10-10-2.
    A2b10g10r10 = 209,
    /// XRGB 32-bit.
    X8r8g8b8 = 230,
    /// XBGR 32-bit.
    X8b8g8r8 = 249,
    /// RGB 5-6-5.
    R5g6b5 = 232,
    /// ARGB 1-5-5-5.
    A1r5g5b5 = 233,
    /// XRGB 1-5-5-5.
    X1r5g5b5 = 248,
    /// Luminance 8-bit.
    Y8 = 243,
    /// Luminance 16-bit.
    Y16 = 238,
    /// Luminance 32-bit.
    Y32 = 255,
    /// Z1 RGB 5-5-5.
    Z1r5g5b5 = 251,
    /// O1 RGB 5-5-5.
    O1r5g5b5 = 252,
    /// Z8 RGB 8-8-8.
    Z8r8g8b8 = 253,
    /// O8 RGB 8-8-8.
    O8r8g8b8 = 254,
}

/// Pixels from CPU data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromCpuDataTypeV {
    /// Color data.
    Color = 0,
    /// Index data.
    Index = 1,
}

/// Pixels from CPU color format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum SetPixelsFromCpuColorFormatV {
    /// ARGB 32-bit.
    A8r8g8b8 = 207,
    /// ARGB 10-10-10-2.
    A2r10g10b10 = 223,
    /// ABGR 32-bit.
    A8b8g8r8 = 213,
    /// ABGR 10-10-10-2.
    A2b10g10r10 = 209,
    /// XRGB 32-bit.
    X8r8g8b8 = 230,
    /// XBGR 32-bit.
    X8b8g8r8 = 249,
    /// RGB 5-6-5.
    R5g6b5 = 232,
    /// ARGB 1-5-5-5.
    A1r5g5b5 = 233,
    /// XRGB 1-5-5-5.
    X1r5g5b5 = 248,
    /// Luminance 8-bit.
    Y8 = 243,
    /// Luminance 16-bit.
    Y16 = 238,
    /// Luminance 32-bit.
    Y32 = 255,
    /// Z1 RGB 5-5-5.
    Z1r5g5b5 = 251,
    /// O1 RGB 5-5-5.
    O1r5g5b5 = 252,
    /// Z8 RGB 8-8-8.
    Z8r8g8b8 = 253,
    /// O8 RGB 8-8-8.
    O8r8g8b8 = 254,
}

/// Pixels from CPU index format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromCpuIndexFormatV {
    /// 1-bit indices.
    I1 = 0,
    /// 4-bit indices.
    I4 = 1,
    /// 8-bit indices.
    I8 = 2,
}

/// Pixels from CPU mono format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromCpuMonoFormatV {
    /// CGA 6 M1.
    Cga6M1 = 0,
    /// Little-endian M1.
    LeM1 = 1,
}

/// Pixels from CPU wrap mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromCpuWrapV {
    /// Wrap at pixel boundaries.
    WrapPixel = 0,
    /// Wrap at byte boundaries.
    WrapByte = 1,
    /// Wrap at dword boundaries.
    WrapDword = 2,
}

/// Pixels from CPU mono opacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromCpuMonoOpacityV {
    /// Transparent.
    Transparent = 0,
    /// Opaque.
    Opaque = 1,
}

/// Pixels from memory block shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemoryBlockShapeV {
    /// Auto-select.
    Auto = 0,
    /// 8x8 shape.
    Shape8x8 = 1,
    /// 16x4 shape.
    Shape16x4 = 2,
}

/// Pixels from memory sample origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemorySampleModeOrigin {
    /// Sample at center.
    Center = 0,
    /// Sample at corner.
    Corner = 1,
}

/// Pixels from memory sample filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SetPixelsFromMemorySampleModeFilter {
    /// Point sampling.
    Point = 0,
    /// Bilinear sampling.
    Bilinear = 1,
}

/// Render solid primitive point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RenderSolidPrimPoint {
    /// X coordinate.
    pub x: i32,
    /// Y coordinate.
    pub y: i32,
}
