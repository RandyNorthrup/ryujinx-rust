// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC config struct the guest points VIC at via `SetConfigStructOffset`.
//!
//! Port of C# `Ryujinx.Graphics.Vic.Types.ConfigStruct` and the nested config
//! structs (the fields the compositor uses).
//!
//! The struct is a hierarchy of 64-bit-word bit-fields. Only the fields the
//! pixel pipeline needs are parsed, but the byte offsets are exact so each
//! `SlotStruct` is located correctly:
//!
//! ```text
//! 0x000 PipeConfig            (0x10)
//! 0x010 OutputConfig          (0x10)
//! 0x020 OutputSurfaceConfig   (0x10)
//! 0x030 OutColorMatrix        (0x20)
//! 0x050 ClearRectStruct[4]    (0x40)
//! 0x090 SlotStruct[8]         (0xB0 each)
//!         +0x00 SlotConfig         (0x40)
//!         +0x40 SlotSurfaceConfig  (0x10)
//!         +0x50 LumaKeyStruct      (0x10)
//!         +0x60 ColorMatrixStruct  (0x20)
//!         +0x80 GamutMatrixStruct  (0x20)
//!         +0xA0 BlendingSlotStruct (0x10)
//! ```

use crate::bitfield::{extract, extract_bit};
use crate::matrix::ColorMatrix;

/// Size in bytes of the full config struct (`0x610`).
pub const CONFIG_STRUCT_SIZE: usize = 0x610;

/// Number of slots (`Array8<SlotStruct>`).
pub const SLOTS: usize = 8;

const OUTPUT_CONFIG: usize = 0x10;
const OUTPUT_SURFACE_CONFIG: usize = 0x20;
const OUT_COLOR_MATRIX: usize = 0x30;
const SLOTS_BASE: usize = 0x90;
const SLOT_STRIDE: usize = 0xB0;
const SLOT_SURFACE_CONFIG: usize = 0x40;
const SLOT_COLOR_MATRIX: usize = 0x60;
const SLOT_BLENDING: usize = 0xA0;

fn read_word(buf: &[u8], byte_offset: usize) -> u64 {
    u64::from_le_bytes(
        buf[byte_offset..byte_offset + 8]
            .try_into()
            .expect("8-byte window"),
    )
}

fn field_u32(word: u64, bit: u32, len: u32) -> u32 {
    u32::try_from(extract(word, bit, len)).expect("a <=32-bit field fits in u32")
}

fn field_u16(word: u64, bit: u32, len: u32) -> u16 {
    u16::try_from(extract(word, bit, len)).expect("a <=16-bit field fits in u16")
}

/// The output target rectangle, background color, and orientation flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OutputConfig {
    /// Background alpha (10-bit).
    pub background_alpha: u16,
    /// Background red/luma (10-bit).
    pub background_r: u16,
    /// Background green/U (10-bit).
    pub background_g: u16,
    /// Background blue/V (10-bit).
    pub background_b: u16,
    /// Flip final output horizontally.
    pub output_flip_x: bool,
    /// Flip final output vertically.
    pub output_flip_y: bool,
    /// Transpose final output `(x, y) <-> (y, x)`.
    pub output_transpose: bool,
    /// Target rectangle left edge.
    pub left: u32,
    /// Target rectangle right edge (inclusive).
    pub right: u32,
    /// Target rectangle top edge.
    pub top: u32,
    /// Target rectangle bottom edge (inclusive).
    pub bottom: u32,
}

impl OutputConfig {
    fn parse(buf: &[u8], base: usize) -> Self {
        let w0 = read_word(buf, base);
        let w1 = read_word(buf, base + 8);
        Self {
            background_alpha: field_u16(w0, 6, 10),
            background_r: field_u16(w0, 16, 10),
            background_g: field_u16(w0, 26, 10),
            background_b: field_u16(w0, 36, 10),
            output_flip_x: extract_bit(w0, 48),
            output_flip_y: extract_bit(w0, 49),
            output_transpose: extract_bit(w0, 50),
            left: field_u32(w1, 64, 14),
            right: field_u32(w1, 80, 14),
            top: field_u32(w1, 96, 14),
            bottom: field_u32(w1, 112, 14),
        }
    }
}

/// The output surface description (port of `OutputSurfaceConfig`). Width/height
/// fields are stored minus one (the engine adds one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OutputSurfaceConfig {
    /// `OutPixelFormat` (raw 7-bit hardware index).
    pub pixel_format: u32,
    /// `OutBlkKind` (0 = linear/pitch, otherwise block-linear).
    pub block_kind: u32,
    /// `OutBlkHeight` (GOB-blocks-in-Y exponent).
    pub block_height: u32,
    /// `OutSurfaceWidth` minus one.
    pub surface_width: u32,
    /// `OutSurfaceHeight` minus one.
    pub surface_height: u32,
    /// `OutLumaWidth` minus one.
    pub luma_width: u32,
    /// `OutLumaHeight` minus one.
    pub luma_height: u32,
    /// `OutChromaWidth` minus one.
    pub chroma_width: u32,
    /// `OutChromaHeight` minus one.
    pub chroma_height: u32,
}

impl OutputSurfaceConfig {
    fn parse(buf: &[u8], base: usize) -> Self {
        let (w0, w1) = (read_word(buf, base), read_word(buf, base + 8));
        Self {
            pixel_format: field_u32(w0, 0, 7),
            block_kind: field_u32(w0, 11, 4),
            block_height: field_u32(w0, 15, 4),
            surface_width: field_u32(w0, 32, 14),
            surface_height: field_u32(w0, 46, 14),
            luma_width: field_u32(w1, 64, 14),
            luma_height: field_u32(w1, 78, 14),
            chroma_width: field_u32(w1, 96, 14),
            chroma_height: field_u32(w1, 110, 14),
        }
    }
}

/// Input frame layout (`SlotConfig.FrameFormat`, port of C# `FrameFormat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum FrameFormat {
    /// Progressive full frame.
    #[default]
    Progressive = 0,
    /// Interlaced frame, top field first.
    InterlacedTopFieldFirst = 1,
    /// Interlaced frame, bottom field first.
    InterlacedBottomFieldFirst = 2,
    /// Single top field.
    TopField = 3,
    /// Single bottom field.
    BottomField = 4,
    /// Sub-picture progressive.
    SubPicProgressive = 5,
    /// Sub-picture interlaced top first.
    SubPicInterlacedTopFieldFirst = 6,
    /// Sub-picture interlaced bottom first.
    SubPicInterlacedBottomFieldFirst = 7,
    /// Sub-picture top field.
    SubPicTopField = 8,
    /// Sub-picture bottom field.
    SubPicBottomField = 9,
    /// Top luma field with bottom chroma field.
    TopFieldChromaBottom = 10,
    /// Bottom luma field with top chroma field.
    BottomFieldChromaTop = 11,
    /// Sub-picture top luma field with bottom chroma field.
    SubPicTopFieldChromaBottom = 12,
    /// Sub-picture bottom luma field with top chroma field.
    SubPicBottomFieldChromaTop = 13,
}

impl FrameFormat {
    /// Converts a raw 4-bit hardware `FrameFormat` index.
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::InterlacedTopFieldFirst,
            2 => Self::InterlacedBottomFieldFirst,
            3 => Self::TopField,
            4 => Self::BottomField,
            5 => Self::SubPicProgressive,
            6 => Self::SubPicInterlacedTopFieldFirst,
            7 => Self::SubPicInterlacedBottomFieldFirst,
            8 => Self::SubPicTopField,
            9 => Self::SubPicBottomField,
            10 => Self::TopFieldChromaBottom,
            11 => Self::BottomFieldChromaTop,
            12 => Self::SubPicTopFieldChromaBottom,
            13 => Self::SubPicBottomFieldChromaTop,
            _ => Self::Progressive,
        }
    }

    /// Whether the input buffer stores a single field (half height).
    #[must_use]
    pub const fn is_field(self) -> bool {
        matches!(
            self,
            Self::TopField
                | Self::BottomField
                | Self::SubPicTopField
                | Self::SubPicBottomField
                | Self::TopFieldChromaBottom
                | Self::BottomFieldChromaTop
                | Self::SubPicTopFieldChromaBottom
                | Self::SubPicBottomFieldChromaTop
        )
    }

    /// Whether the input buffer stores an interlaced frame.
    #[must_use]
    pub const fn is_interlaced(self) -> bool {
        matches!(
            self,
            Self::InterlacedTopFieldFirst
                | Self::InterlacedBottomFieldFirst
                | Self::SubPicInterlacedTopFieldFirst
                | Self::SubPicInterlacedBottomFieldFirst
        )
    }

    /// Whether an interlaced frame is bottom-field-first.
    #[must_use]
    pub const fn is_interlaced_bottom_first(self) -> bool {
        matches!(
            self,
            Self::InterlacedBottomFieldFirst | Self::SubPicInterlacedBottomFieldFirst
        )
    }

    /// Whether a field format is the top field for luma (`is_luma = true`) or chroma.
    #[must_use]
    pub const fn is_top_field(self, is_luma: bool) -> bool {
        match self {
            Self::TopField | Self::SubPicTopField => true,
            Self::TopFieldChromaBottom | Self::SubPicTopFieldChromaBottom => is_luma,
            Self::BottomFieldChromaTop | Self::SubPicBottomFieldChromaTop => !is_luma,
            _ => false,
        }
    }
}

/// Deinterlacing algorithm (`SlotConfig.DeinterlaceMode`, port of C# `DeinterlaceMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DeinterlaceMode {
    /// Weave previous field into missing scanlines.
    #[default]
    Weave = 0,
    /// Bob single-field line doubling.
    BobField = 1,
    /// Bob interlaced frame line doubling.
    Bob = 2,
    /// Motion-adaptive (`NewBob`).
    NewBob = 3,
    /// Motion-adaptive (Disi1).
    Disi1 = 4,
    /// Weave luma, bob chroma.
    WeaveLumaBobFieldChroma = 5,
}

impl DeinterlaceMode {
    /// Converts a raw 4-bit hardware `DeinterlaceMode` index.
    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Weave),
            1 => Some(Self::BobField),
            2 => Some(Self::Bob),
            3 => Some(Self::NewBob),
            4 => Some(Self::Disi1),
            5 => Some(Self::WeaveLumaBobFieldChroma),
            _ => None,
        }
    }
}

/// Bitmask of field-enable/parity flags inside [`SlotConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlotFieldFlags(pub u8);

impl SlotFieldFlags {
    /// `IsEven` (word0 bit 6).
    pub const IS_EVEN: u8 = 1 << 0;
    /// `ChromaEven` (word0 bit 7).
    pub const CHROMA_EVEN: u8 = 1 << 1;
    /// `PrevFieldEnable` (word0 bit 9).
    pub const PREV_FIELD_ENABLE: u8 = 1 << 2;
    /// `NextFieldEnable` (word0 bit 10).
    pub const NEXT_FIELD_ENABLE: u8 = 1 << 3;

    /// Returns whether `flag` is set.
    #[must_use]
    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }
}

/// A slot's processing configuration (port of `SlotConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlotConfig {
    /// Whether this slot contributes to the composite.
    pub slot_enable: bool,
    /// Field parity and previous/next field enable flags.
    pub field_flags: SlotFieldFlags,
    /// `FrameFormat` (raw; 0 = progressive).
    pub frame_format: u32,
    /// `DeinterlaceMode` (word1 bits 104..108).
    pub deinterlace_mode: u32,
    /// Lower soft-clamp bound for output components.
    pub soft_clamp_low: u16,
    /// Upper soft-clamp bound for output components.
    pub soft_clamp_high: u16,
    /// 10-bit planar/constant alpha (`word2` bits 160..170).
    pub planar_alpha: u16,
    /// Whether `planar_alpha` replaces per-pixel source alpha (`word2` bit 170).
    pub constant_alpha: bool,
    /// 14.16 fixed-point source crop rectangle left edge.
    pub source_rect_left: u32,
    /// 14.16 fixed-point source crop rectangle right edge.
    pub source_rect_right: u32,
    /// 14.16 fixed-point source crop rectangle top edge.
    pub source_rect_top: u32,
    /// 14.16 fixed-point source crop rectangle bottom edge.
    pub source_rect_bottom: u32,
    /// Per-slot destination rectangle left edge.
    pub dst_rect_left: u32,
    /// Per-slot destination rectangle right edge (inclusive).
    pub dst_rect_right: u32,
    /// Per-slot destination rectangle top edge.
    pub dst_rect_top: u32,
    /// Per-slot destination rectangle bottom edge (inclusive).
    pub dst_rect_bottom: u32,
}

impl SlotConfig {
    fn parse(buf: &[u8], base: usize) -> Self {
        let w0 = read_word(buf, base);
        let w1 = read_word(buf, base + 8);
        let w2 = read_word(buf, base + 16);
        let w4 = read_word(buf, base + 32);
        let w5 = read_word(buf, base + 40);
        let w6 = read_word(buf, base + 48);
        let mut flags = 0u8;
        if extract_bit(w0, 6) {
            flags |= SlotFieldFlags::IS_EVEN;
        }
        if extract_bit(w0, 7) {
            flags |= SlotFieldFlags::CHROMA_EVEN;
        }
        if extract_bit(w0, 9) {
            flags |= SlotFieldFlags::PREV_FIELD_ENABLE;
        }
        if extract_bit(w0, 10) {
            flags |= SlotFieldFlags::NEXT_FIELD_ENABLE;
        }
        Self {
            slot_enable: extract_bit(w0, 0),
            field_flags: SlotFieldFlags(flags),
            frame_format: field_u32(w0, 16, 4),
            deinterlace_mode: field_u32(w1, 104, 4),
            soft_clamp_low: field_u16(w2, 128, 10),
            soft_clamp_high: field_u16(w2, 138, 10),
            planar_alpha: field_u16(w2, 160, 10),
            constant_alpha: extract_bit(w2, 170),
            source_rect_left: field_u32(w4, 256, 30),
            source_rect_right: field_u32(w4, 288, 30),
            source_rect_top: field_u32(w5, 320, 30),
            source_rect_bottom: field_u32(w5, 352, 30),
            dst_rect_left: field_u32(w6, 384, 14),
            dst_rect_right: field_u32(w6, 400, 14),
            dst_rect_top: field_u32(w6, 416, 14),
            dst_rect_bottom: field_u32(w6, 432, 14),
        }
    }
}

/// Per-slot alpha blending configuration (`BlendingSlotStruct` at slot `+0xA0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct BlendingSlotConfig {
    /// Blend constant `K1` (10-bit).
    pub alpha_k1: u16,
    /// Blend constant `K2` (10-bit).
    pub alpha_k2: u16,
    /// Source color blend factor selector (`0..=7`).
    pub src_fact_c: u8,
    /// Destination color blend factor selector (`0..=7`).
    pub dst_fact_c: u8,
    /// Source alpha blend factor selector (`0..=7`).
    pub src_fact_a: u8,
    /// Destination alpha blend factor selector (`0..=7`).
    pub dst_fact_a: u8,
    /// Channel override values (10-bit).
    pub override_r: u16,
    /// Channel override green.
    pub override_g: u16,
    /// Channel override blue.
    pub override_b: u16,
    /// Channel override alpha.
    pub override_a: u16,
    /// Whether to override red.
    pub use_override_r: bool,
    /// Whether to override green.
    pub use_override_g: bool,
    /// Whether to override blue.
    pub use_override_b: bool,
    /// Whether to override alpha.
    pub use_override_a: bool,
    /// Channel write masks (true = suppress write to channel).
    pub mask_r: bool,
    /// Channel mask green.
    pub mask_g: bool,
    /// Channel mask blue.
    pub mask_b: bool,
    /// Channel mask alpha.
    pub mask_a: bool,
}

impl BlendingSlotConfig {
    fn parse(buf: &[u8], base: usize) -> Self {
        let w0 = read_word(buf, base);
        let w1 = read_word(buf, base + 8);
        Self {
            alpha_k1: field_u16(w0, 0, 10),
            alpha_k2: field_u16(w0, 16, 10),
            src_fact_c: u8::try_from(field_u32(w0, 32, 3)).unwrap_or(0),
            dst_fact_c: u8::try_from(field_u32(w0, 36, 3)).unwrap_or(0),
            src_fact_a: u8::try_from(field_u32(w0, 40, 3)).unwrap_or(0),
            dst_fact_a: u8::try_from(field_u32(w0, 44, 3)).unwrap_or(0),
            override_r: field_u16(w1, 66, 10),
            override_g: field_u16(w1, 76, 10),
            override_b: field_u16(w1, 86, 10),
            override_a: field_u16(w1, 96, 10),
            use_override_r: extract_bit(w1, 108),
            use_override_g: extract_bit(w1, 109),
            use_override_b: extract_bit(w1, 110),
            use_override_a: extract_bit(w1, 111),
            mask_r: extract_bit(w1, 112),
            mask_g: extract_bit(w1, 113),
            mask_b: extract_bit(w1, 114),
            mask_a: extract_bit(w1, 115),
        }
    }
}

/// A slot's source-surface description (port of the used `SlotSurfaceConfig`
/// fields). Width/height fields are stored minus one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlotSurfaceConfig {
    /// `SlotPixelFormat` (raw 7-bit hardware index).
    pub pixel_format: u32,
    /// `SlotBlkKind` (0 = linear/pitch, otherwise block-linear).
    pub block_kind: u32,
    /// `SlotBlkHeight` (GOB-blocks-in-Y exponent).
    pub block_height: u32,
    /// `SlotLumaWidth` minus one.
    pub luma_width: u32,
    /// `SlotLumaHeight` minus one.
    pub luma_height: u32,
    /// `SlotChromaWidth` minus one.
    pub chroma_width: u32,
    /// `SlotChromaHeight` minus one.
    pub chroma_height: u32,
}

impl SlotSurfaceConfig {
    fn parse(buf: &[u8], base: usize) -> Self {
        let (w0, w1) = (read_word(buf, base), read_word(buf, base + 8));
        Self {
            pixel_format: field_u32(w0, 0, 7),
            block_kind: field_u32(w0, 11, 4),
            block_height: field_u32(w0, 15, 4),
            // The slot's source-surface size is `SlotLumaWidth`/`SlotLumaHeight`
            // (word1 bits 64/78), NOT `SlotSurfaceWidth`/`Height` (word0 bits
            // 32/46) -- C# `SurfaceReader` sizes the source surface from the luma
            // fields and never reads the surface-width fields. (Matches the
            // `OutputSurfaceConfig` parse above.)
            luma_width: field_u32(w1, 64, 14),
            luma_height: field_u32(w1, 78, 14),
            chroma_width: field_u32(w1, 96, 14),
            chroma_height: field_u32(w1, 110, 14),
        }
    }
}

/// One composite slot: its config, source-surface description, color matrix,
/// and alpha blending parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlotInfo {
    /// Processing configuration.
    pub config: SlotConfig,
    /// Source-surface description.
    pub surface_config: SlotSurfaceConfig,
    /// Colour-conversion matrix.
    pub color_matrix: ColorMatrix,
    /// Alpha blending and channel override configuration.
    pub blending: BlendingSlotConfig,
}

impl SlotInfo {
    fn parse(buf: &[u8], base: usize) -> Self {
        Self {
            config: SlotConfig::parse(buf, base),
            surface_config: SlotSurfaceConfig::parse(buf, base + SLOT_SURFACE_CONFIG),
            color_matrix: ColorMatrix::parse(&buf[base + SLOT_COLOR_MATRIX..]).unwrap_or_default(),
            blending: BlendingSlotConfig::parse(buf, base + SLOT_BLENDING),
        }
    }
}

/// The parsed VIC config struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigStruct {
    /// The output target rectangle, background color, and flip/transpose flags.
    pub output_config: OutputConfig,
    /// The output surface description.
    pub output_surface_config: OutputSurfaceConfig,
    /// Optional output-stage color conversion matrix (`0x30`).
    pub out_color_matrix: ColorMatrix,
    /// The eight composite slots.
    pub slots: [SlotInfo; SLOTS],
}

impl ConfigStruct {
    /// Parses a config struct from `buf`. Returns `None` if `buf` is shorter than
    /// [`CONFIG_STRUCT_SIZE`].
    #[must_use]
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < CONFIG_STRUCT_SIZE {
            return None;
        }
        Some(Self {
            output_config: OutputConfig::parse(buf, OUTPUT_CONFIG),
            output_surface_config: OutputSurfaceConfig::parse(buf, OUTPUT_SURFACE_CONFIG),
            out_color_matrix: ColorMatrix::parse(&buf[OUT_COLOR_MATRIX..]).unwrap_or_default(),
            slots: core::array::from_fn(|i| SlotInfo::parse(buf, SLOTS_BASE + i * SLOT_STRIDE)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CONFIG_STRUCT_SIZE, ConfigStruct, SLOT_STRIDE, SLOTS_BASE};

    /// ORs `value << (bit % 64)` into the 64-bit word at `byte_word` (byte offset
    /// of the word's start).
    fn set(buf: &mut [u8], byte_word: usize, bit: u32, value: u64) {
        let mut word = u64::from_le_bytes(buf[byte_word..byte_word + 8].try_into().unwrap());
        word |= value << (bit & 63);
        buf[byte_word..byte_word + 8].copy_from_slice(&word.to_le_bytes());
    }

    #[test]
    fn parse_rejects_short_buffers() {
        assert!(ConfigStruct::parse(&[0u8; CONFIG_STRUCT_SIZE - 1]).is_none());
        assert!(ConfigStruct::parse(&[0u8; CONFIG_STRUCT_SIZE]).is_some());
    }

    #[test]
    fn parses_output_and_slot_fields() {
        let mut buf = vec![0u8; CONFIG_STRUCT_SIZE];

        // OutputConfig @ 0x10, word1 @ 0x18: target rect (1, 2, 64, 48) edges.
        set(&mut buf, 0x18, 64, 1); // left
        set(&mut buf, 0x18, 80, 65); // right
        set(&mut buf, 0x18, 96, 2); // top
        set(&mut buf, 0x18, 112, 50); // bottom

        // OutputSurfaceConfig @ 0x20, word0 @ 0x20: A8B8G8R8 (31), 64x48 (minus1).
        set(&mut buf, 0x20, 0, 31); // pixel_format
        set(&mut buf, 0x20, 32, 63); // surface_width - 1
        set(&mut buf, 0x20, 46, 47); // surface_height - 1

        // Slot 0 @ 0x90: SlotConfig word0 -> enable; word2 @ 0xA0 -> clamps.
        set(&mut buf, 0x90, 0, 1); // slot_enable
        set(&mut buf, 0x90 + 16, 128, 16); // soft_clamp_low
        set(&mut buf, 0x90 + 16, 138, 1000); // soft_clamp_high
        // SlotSurfaceConfig @ 0x90 + 0x40: NV12 (68). The slot source size is the
        // LUMA size (word1 bits 64/78), NOT the surface size (word0 bits 32/46).
        // Set the word0 surface fields to a different value to prove luma is read
        // from word1 (and surface-width is the unused field).
        set(&mut buf, 0x90 + 0x40, 0, 68); // pixel_format
        set(&mut buf, 0x90 + 0x40, 32, 1919); // SlotSurfaceWidth - 1 (word0, unused)
        set(&mut buf, 0x90 + 0x40 + 8, 64, 63); // luma_width - 1 (word1)
        set(&mut buf, 0x90 + 0x40 + 8, 78, 47); // luma_height - 1 (word1)
        // Slot 1 stays disabled.

        let config = ConfigStruct::parse(&buf).unwrap();

        assert_eq!(config.output_config.left, 1);
        assert_eq!(config.output_config.right, 65);
        assert_eq!(config.output_config.bottom, 50);
        assert_eq!(config.output_surface_config.pixel_format, 31);
        assert_eq!(config.output_surface_config.surface_width, 63);

        assert!(config.slots[0].config.slot_enable);
        assert_eq!(config.slots[0].config.soft_clamp_low, 16);
        assert_eq!(config.slots[0].config.soft_clamp_high, 1000);
        assert_eq!(config.slots[0].surface_config.pixel_format, 68);
        // luma_width/height come from word1 (63/47), not the word0 surface field (1919).
        assert_eq!(config.slots[0].surface_config.luma_width, 63);
        assert_eq!(config.slots[0].surface_config.luma_height, 47);
        assert!(!config.slots[1].config.slot_enable);

        // Sanity: the slot stride lands slot 1 where we expect.
        assert_eq!(SLOTS_BASE + SLOT_STRIDE, 0x140);
    }
}
