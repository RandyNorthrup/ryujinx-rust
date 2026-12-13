//! The NVDEC-layout VP9 picture-setup struct. Port of C#
//! `Ryujinx.Graphics.Nvdec.Types.Vp9.PictureInfo`.
//!
//! The byte-exact `0x100`-byte struct the guest writes to `SetDrvPicSetupOffset`
//! when `SetApplicationId == ApplicationId::Vp9`.

/// Size in bytes of the NVDEC VP9 picture-setup struct (`0x100`).
pub const PICTURE_INFO_SIZE: usize = 0x100;

/// Byte offsets of the parsed fields inside `PictureInfo` (verified against
/// C# `Ryujinx.Graphics.Nvdec.Types.Vp9.PictureInfo`, where `PaddingEB` lands
/// at `0xEB`).
mod field {
    pub const BITSTREAM_SIZE: usize = 0x30;
    pub const CURRENT_WIDTH: usize = 0x60;
    pub const CURRENT_HEIGHT: usize = 0x62;
    pub const FLAGS: usize = 0x68;
    pub const REF_FRAME_SIGN_BIAS: usize = 0x6C;
    pub const FIRST_LEVEL: usize = 0x70;
    pub const SHARPNESS_LEVEL: usize = 0x71;
    pub const BASE_Q_INDEX: usize = 0x72;
    pub const Y_DC_DELTA_Q: usize = 0x73;
    pub const UV_AC_DELTA_Q: usize = 0x74;
    pub const UV_DC_DELTA_Q: usize = 0x75;
    pub const LOSSLESS: usize = 0x76;
    pub const TX_MODE: usize = 0x77;
    pub const ALLOW_HIGH_PRECISION_MV: usize = 0x78;
    pub const INTERP_FILTER: usize = 0x79;
    pub const REFERENCE_MODE: usize = 0x7A;
    pub const LOG2_TILE_COLS: usize = 0x7E;
    pub const LOG2_TILE_ROWS: usize = 0x7F;
    pub const SEG_ENABLED: usize = 0x80;
    pub const SEG_UPDATE_MAP: usize = 0x81;
    pub const SEG_TEMPORAL_UPDATE: usize = 0x82;
    pub const SEG_ABS_DELTA: usize = 0x83;
    pub const SEG_FEATURE_MASK: usize = 0x84;
    pub const SEG_FEATURE_DATA: usize = 0xA4;
    pub const LF_MODE_REF_DELTA_ENABLED: usize = 0xE4;
    pub const LF_REF_DELTAS: usize = 0xE5;
    pub const LF_MODE_DELTAS: usize = 0xE9;
}

/// Frame flag bits inside `Vp9PictureInfo::flags`.
pub mod frame_flags {
    /// Keyframe (`FrameType::KeyFrame`).
    pub const IS_KEY_FRAME: u32 = 1 << 0;
    /// Error-resilient mode enabled.
    pub const ERROR_RESILIENT_MODE: u32 = 1 << 3;
    /// Intra-only inter frame.
    pub const INTRA_ONLY: u32 = 1 << 5;
}

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_i8(buf: &[u8], off: usize) -> i8 {
    i8::from_ne_bytes([buf[off]])
}

/// Parsed VP9 segmentation parameters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9Segmentation {
    /// Whether segmentation is enabled.
    pub enabled: bool,
    /// Whether the segmentation map is updated.
    pub update_map: bool,
    /// Whether temporal prediction is used for segment IDs.
    pub temporal_update: bool,
    /// Absolute (`1`) vs delta (`0`) quantization/loop-filter mode.
    pub abs_delta: u8,
    /// Per-segment enabled feature bitmask (`[ALT_Q, ALT_L, REF_FRAME, SKIP]`).
    pub feature_mask: [u32; 8],
    /// Per-segment feature values (`[8][4]`).
    pub feature_data: [[i16; 4]; 8],
}

/// Parsed NVDEC VP9 picture-setup struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vp9PictureSetup {
    /// Compressed tile bitstream size in bytes.
    pub bitstream_size: u32,
    /// Current frame width in pixels.
    pub width: u16,
    /// Current frame height in pixels.
    pub height: u16,
    /// Raw [`frame_flags`] bitmask.
    pub flags: u32,
    /// Sign bias for `[NONE, LAST, GOLDEN, ALTREF]`.
    pub ref_frame_sign_bias: [i8; 4],
    /// Base loop-filter level (`0..=63`).
    pub loop_filter_level: u8,
    /// Loop-filter sharpness (`0..=7`).
    pub sharpness_level: u8,
    /// Base quantizer index (`0..=255`).
    pub base_q_index: u8,
    /// Luma DC quantizer delta.
    pub y_dc_delta_q: i8,
    /// Chroma AC quantizer delta.
    pub uv_ac_delta_q: i8,
    /// Chroma DC quantizer delta.
    pub uv_dc_delta_q: i8,
    /// Lossless coding flag.
    pub lossless: bool,
    /// Transform mode (`0=ONLY_4X4, 1=ALLOW_8X8, 2=ALLOW_16X16, 3=ALLOW_32X32, 4=TX_MODE_SELECT`).
    pub tx_mode: u8,
    /// High-precision motion vectors enabled.
    pub allow_high_precision_mv: bool,
    /// Interpolation filter (`0..=4`; `4` = switchable).
    pub interp_filter: u8,
    /// Reference prediction mode (`0=SINGLE, 1=COMPOUND, 2=SELECT`).
    pub reference_mode: u8,
    /// Log2 tile columns.
    pub log2_tile_cols: u8,
    /// Log2 tile rows.
    pub log2_tile_rows: u8,
    /// Segmentation configuration.
    pub segmentation: Vp9Segmentation,
    /// Loop-filter mode/ref deltas enabled.
    pub mode_ref_delta_enabled: bool,
    /// Loop-filter reference deltas.
    pub ref_deltas: [i8; 4],
    /// Loop-filter mode deltas.
    pub mode_deltas: [i8; 2],
}

impl Vp9PictureSetup {
    /// Parses a VP9 picture-setup struct from `buf`. Returns `None` if shorter
    /// than [`PICTURE_INFO_SIZE`].
    #[must_use]
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < PICTURE_INFO_SIZE {
            return None;
        }
        let mut feature_mask = [0u32; 8];
        for (i, slot) in feature_mask.iter_mut().enumerate() {
            *slot = read_u32(buf, field::SEG_FEATURE_MASK + i * 4);
        }
        let mut feature_data = [[0i16; 4]; 8];
        for (seg, row) in feature_data.iter_mut().enumerate() {
            for (feat, cell) in row.iter_mut().enumerate() {
                *cell = read_i16(buf, field::SEG_FEATURE_DATA + (seg * 4 + feat) * 2);
            }
        }
        Some(Self {
            bitstream_size: read_u32(buf, field::BITSTREAM_SIZE),
            width: read_u16(buf, field::CURRENT_WIDTH),
            height: read_u16(buf, field::CURRENT_HEIGHT),
            flags: read_u32(buf, field::FLAGS),
            ref_frame_sign_bias: core::array::from_fn(|i| {
                read_i8(buf, field::REF_FRAME_SIGN_BIAS + i)
            }),
            loop_filter_level: buf[field::FIRST_LEVEL],
            sharpness_level: buf[field::SHARPNESS_LEVEL],
            base_q_index: buf[field::BASE_Q_INDEX],
            y_dc_delta_q: read_i8(buf, field::Y_DC_DELTA_Q),
            uv_ac_delta_q: read_i8(buf, field::UV_AC_DELTA_Q),
            uv_dc_delta_q: read_i8(buf, field::UV_DC_DELTA_Q),
            lossless: buf[field::LOSSLESS] != 0,
            tx_mode: buf[field::TX_MODE],
            allow_high_precision_mv: buf[field::ALLOW_HIGH_PRECISION_MV] != 0,
            interp_filter: buf[field::INTERP_FILTER],
            reference_mode: buf[field::REFERENCE_MODE],
            log2_tile_cols: buf[field::LOG2_TILE_COLS],
            log2_tile_rows: buf[field::LOG2_TILE_ROWS],
            segmentation: Vp9Segmentation {
                enabled: buf[field::SEG_ENABLED] != 0,
                update_map: buf[field::SEG_UPDATE_MAP] != 0,
                temporal_update: buf[field::SEG_TEMPORAL_UPDATE] != 0,
                abs_delta: buf[field::SEG_ABS_DELTA],
                feature_mask,
                feature_data,
            },
            mode_ref_delta_enabled: buf[field::LF_MODE_REF_DELTA_ENABLED] != 0,
            ref_deltas: core::array::from_fn(|i| read_i8(buf, field::LF_REF_DELTAS + i)),
            mode_deltas: core::array::from_fn(|i| read_i8(buf, field::LF_MODE_DELTAS + i)),
        })
    }

    /// Whether this frame is a VP9 keyframe.
    #[must_use]
    pub const fn is_key_frame(&self) -> bool {
        (self.flags & frame_flags::IS_KEY_FRAME) != 0
    }

    /// Whether this frame is intra-only.
    #[must_use]
    pub const fn is_intra_only(&self) -> bool {
        (self.flags & frame_flags::INTRA_ONLY) != 0
    }

    /// Whether error-resilient mode is active.
    #[must_use]
    pub const fn is_error_resilient(&self) -> bool {
        (self.flags & frame_flags::ERROR_RESILIENT_MODE) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::{PICTURE_INFO_SIZE, Vp9PictureSetup, frame_flags};

    #[test]
    fn parse_rejects_short_and_reads_fields() {
        assert!(Vp9PictureSetup::parse(&[0u8; PICTURE_INFO_SIZE - 1]).is_none());
        let mut buf = vec![0u8; PICTURE_INFO_SIZE];
        buf[0x30..0x34].copy_from_slice(&22u32.to_le_bytes());
        buf[0x60..0x62].copy_from_slice(&64u16.to_le_bytes());
        buf[0x62..0x64].copy_from_slice(&64u16.to_le_bytes());
        buf[0x68..0x6C].copy_from_slice(&frame_flags::IS_KEY_FRAME.to_le_bytes());
        buf[0x72] = 33; // base_q_index
        buf[0x77] = 4; // tx_mode = TX_MODE_SELECT
        buf[0xE4] = 1; // mode_ref_delta_enabled
        buf[0xE5] = 1; // ref_deltas[0] = +1
        buf[0xE7] = 0xFF; // ref_deltas[2] = -1

        let info = Vp9PictureSetup::parse(&buf).unwrap();
        assert_eq!(info.bitstream_size, 22);
        assert_eq!((info.width, info.height), (64, 64));
        assert!(info.is_key_frame());
        assert_eq!(info.base_q_index, 33);
        assert_eq!(info.tx_mode, 4);
        assert!(info.mode_ref_delta_enabled);
        assert_eq!(info.ref_deltas[0], 1);
        assert_eq!(info.ref_deltas[2], -1);
    }
}
