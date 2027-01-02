// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The NVDEC host1x engine: its register file and the `Execute`-triggered codec
//! dispatch and decode. Port of C# `Ryujinx.Graphics.Nvdec.NvdecDevice` +
//! `NvdecRegisters` + `H264Decoder`.
//!
//! The guest programs NVDEC by writing registers (the codec, the guest addresses
//! of the picture-setup struct / bitstream / output surfaces), then writes the
//! `Execute` register to start a decode. Address registers hold the guest address
//! shifted right by 8 (256-byte units).
//!
//! On `Execute` for H.264 the engine reads the [`PictureInfo`] picture-setup
//! struct and the slice bitstream from guest memory, decodes the frame with the
//! libavcodec decoder, and writes the result back to the selected output surface
//! in block-linear layout (via [`crate::surface_writer`]).

use std::collections::HashMap;

use crate::application_id::ApplicationId;
use crate::ffmpeg_decoder::FfmpegError;
use crate::h264::FfmpegH264Decoder;
use crate::memory::DeviceMemory;
use crate::picture_info::{PICTURE_INFO_SIZE, PictureInfo};
use crate::sps_pps;
use crate::surface_writer::{self, SwizzleScratch};
use crate::vp8::FfmpegVp8Decoder;
use crate::vp8_picture_info::{self, PictureInfo as Vp8PictureSetup};
use crate::vp9::FfmpegVp9Decoder;
use crate::vp9_picture_info::{self, Vp9EntropyProbs, Vp9PictureSetup};
use ryujinx_graphics_device::{IDeviceState, IDeviceStateWithContext};
use ryujinx_graphics_video::h264::H264Decoder;
use ryujinx_graphics_video::surface::{FrameBuffer, FrameField, Surface};
use ryujinx_graphics_video::vp8::Vp8Decoder;

/// The output-surface slot VP8 and VP9 decode into (`SetPictureLumaOffset[3]`).
const VP8_SURFACE_SLOT: usize = 3;
/// The output-surface slot VP9 decodes into (`SetPictureLumaOffset[3]`).
const VP9_SURFACE_SLOT: usize = 3;

/// Largest bitstream accepted for one picture. An uncompressed 4096x4096 4:2:0
/// frame, NVDEC's maximum, is 24 MiB.
const MAX_BITSTREAM_SIZE: usize = 64 << 20;
/// Largest picture width or height accepted, in pixels.
const MAX_PICTURE_DIMENSION: usize = 8192;
/// Consecutive failed pictures after which a codec's decoder is reopened.
const MAX_CONSECUTIVE_FAILURES: u32 = 8;

/// Number of 32-bit registers the NVDEC register file holds.
pub const REGISTER_WORDS: usize = 0x500;

/// Byte offsets of the NVDEC registers used here (port of `NvdecRegisters`).
mod offset {
    /// `SetApplicationId` -- the codec selector.
    pub const SET_APPLICATION_ID: usize = 0x200;
    /// `Execute` -- writing it starts a decode.
    pub const EXECUTE: usize = 0x300;
    /// `SetDrvPicSetupOffset` -- guest address (>>8) of the picture-setup struct.
    pub const SET_DRV_PIC_SETUP_OFFSET: usize = 0x404;
    /// `SetInBufBaseOffset` -- guest address (>>8) of the bitstream.
    pub const SET_IN_BUF_BASE_OFFSET: usize = 0x408;
    /// `SetPictureLumaOffset[0]` -- the output-surface luma offsets (17 entries).
    pub const SET_PICTURE_LUMA_OFFSET: usize = 0x430;
    /// `SetPictureChromaOffset[0]` -- the output-surface chroma offsets (17).
    pub const SET_PICTURE_CHROMA_OFFSET: usize = 0x474;
    /// `Vp9SetProbTabBufOffset` -- guest address (>>8) of the `0xEA0`-byte VP9
    /// `EntropyProbs` table (`NvdecRegisters.cs` offset `0x5C0`).
    pub const VP9_SET_PROB_TAB_BUF_OFFSET: usize = 0x5C0;
}

/// The number of output-surface offset slots (`Array17`).
pub const SURFACE_SLOTS: usize = 17;

/// Shifts a 256-byte-unit register value into a guest byte address.
const fn extend_offset(value: u32) -> u64 {
    (value as u64) << 8
}

/// The NVDEC register file: a flat word array addressed by byte offset, with
/// typed accessors for the registers the engine reads.
pub struct NvdecRegisters {
    words: Box<[u32; REGISTER_WORDS]>,
}

impl Default for NvdecRegisters {
    fn default() -> Self {
        Self::new()
    }
}

impl NvdecRegisters {
    /// Creates a zeroed register file.
    #[must_use]
    pub fn new() -> Self {
        Self {
            words: Box::new([0; REGISTER_WORDS]),
        }
    }

    /// Reads the register at `byte_offset` (out-of-range reads as 0).
    #[must_use]
    pub fn read(&self, byte_offset: usize) -> u32 {
        self.words.get(byte_offset / 4).copied().unwrap_or(0)
    }

    /// Writes the register at `byte_offset` (out-of-range is ignored).
    pub fn write(&mut self, byte_offset: usize, value: u32) {
        if let Some(word) = self.words.get_mut(byte_offset / 4) {
            *word = value;
        }
    }

    /// The selected codec, if recognised.
    #[must_use]
    pub fn application_id(&self) -> Option<ApplicationId> {
        ApplicationId::from_u32(self.read(offset::SET_APPLICATION_ID))
    }

    /// Guest address of the picture-setup struct.
    #[must_use]
    pub fn picture_setup_address(&self) -> u64 {
        extend_offset(self.read(offset::SET_DRV_PIC_SETUP_OFFSET))
    }

    /// Guest address of the input bitstream.
    #[must_use]
    pub fn bitstream_address(&self) -> u64 {
        extend_offset(self.read(offset::SET_IN_BUF_BASE_OFFSET))
    }

    /// The raw (256-byte-unit) luma offset register for output slot `index`.
    #[must_use]
    pub fn picture_luma_offset_raw(&self, index: usize) -> u32 {
        if index >= SURFACE_SLOTS {
            return 0;
        }
        self.read(offset::SET_PICTURE_LUMA_OFFSET + index * 4)
    }

    /// The raw (256-byte-unit) chroma offset register for output slot `index`.
    #[must_use]
    pub fn picture_chroma_offset_raw(&self, index: usize) -> u32 {
        if index >= SURFACE_SLOTS {
            return 0;
        }
        self.read(offset::SET_PICTURE_CHROMA_OFFSET + index * 4)
    }

    /// Guest address of output-surface slot `index`'s luma plane.
    #[must_use]
    pub fn picture_luma_address(&self, index: usize) -> u64 {
        extend_offset(self.picture_luma_offset_raw(index))
    }

    /// Guest address of output-surface slot `index`'s chroma plane.
    #[must_use]
    pub fn picture_chroma_address(&self, index: usize) -> u64 {
        extend_offset(self.picture_chroma_offset_raw(index))
    }

    /// Guest address of the VP9 `EntropyProbs` table (`Vp9SetProbTabBufOffset`),
    /// or `0` if unset.
    #[must_use]
    pub fn vp9_prob_tab_address(&self) -> u64 {
        extend_offset(self.read(offset::VP9_SET_PROB_TAB_BUF_OFFSET))
    }
}

/// A lazily opened decoder and its failure history.
struct CodecState<D> {
    decoder: Option<D>,
    consecutive_failures: u32,
    total_failures: u64,
}

impl<D> Default for CodecState<D> {
    fn default() -> Self {
        Self {
            decoder: None,
            consecutive_failures: 0,
            total_failures: 0,
        }
    }
}

impl<D> CodecState<D> {
    /// The decoder, opened with `open` if it is not already.
    fn get_or_open(
        &mut self,
        codec: ApplicationId,
        open: impl FnOnce() -> Result<D, FfmpegError>,
    ) -> Option<&mut D> {
        if self.decoder.is_none() {
            match open() {
                Ok(decoder) => self.decoder = Some(decoder),
                Err(error) => {
                    self.total_failures += 1;
                    if self.total_failures.is_power_of_two() {
                        tracing::warn!(
                            ?codec,
                            %error,
                            failures = self.total_failures,
                            "NVDEC: decoder unavailable"
                        );
                    }
                }
            }
        }
        self.decoder.as_mut()
    }

    /// Records whether a picture `produced` a frame. Failures are logged at
    /// exponentially growing intervals, and a long enough run of them discards the
    /// decoder so the next picture starts from a clean one. `may_be_pending`
    /// marks a field picture, the first of which yields nothing until its pair
    /// arrives.
    fn record(&mut self, codec: ApplicationId, produced: bool, may_be_pending: bool) {
        if produced {
            self.consecutive_failures = 0;
            return;
        }
        self.consecutive_failures += 1;
        if may_be_pending && self.consecutive_failures == 1 {
            return;
        }
        self.total_failures += 1;
        if self.total_failures.is_power_of_two() {
            tracing::warn!(
                ?codec,
                consecutive = self.consecutive_failures,
                failures = self.total_failures,
                "NVDEC: picture failed to decode"
            );
        }
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
            self.decoder = None;
            self.consecutive_failures = 0;
        }
    }
}

/// Per-channel NVDEC decoder context holding independent codec state (H.264 /
/// VP8 / VP9) so concurrent `/dev/nvhost-nvdec` channels never collide on DPB
/// reference pictures. Port of C# `Ryujinx.Graphics.Nvdec.NvdecDecoderContext`.
#[derive(Default)]
struct NvdecDecoderContext {
    h264: CodecState<FfmpegH264Decoder>,
    vp8: CodecState<FfmpegVp8Decoder>,
    vp9: CodecState<FfmpegVp9Decoder>,
}

/// Buffers reused from picture to picture. Every context shares them, as the
/// engine decodes one picture at a time.
#[derive(Default)]
struct NvdecScratch {
    bitstream: Vec<u8>,
    frame: FrameBuffer,
    swizzle: SwizzleScratch,
}

impl NvdecScratch {
    /// Replaces the bitstream with the `size` bytes at `address`.
    fn read_bitstream(&mut self, memory: &impl DeviceMemory, address: u64, size: usize) {
        // Whatever cannot be read stays zero.
        self.bitstream.clear();
        self.bitstream.resize(size, 0);
        memory.read(address, &mut self.bitstream);
    }
}

/// The NVDEC engine. Holds the register file, the guest-memory accessor, and
/// per-channel decoder contexts; decodes when the guest writes `Execute`.
pub struct NvdecDevice<M: DeviceMemory> {
    registers: NvdecRegisters,
    memory: M,
    contexts: HashMap<i64, NvdecDecoderContext>,
    current_context: i64,
    next_context_id: i64,
    /// Pictures skipped because their guest-supplied sizes were not sane.
    rejected_pictures: u64,
    /// H.264 pictures using picture order count type 1.
    poc_type_1_pictures: u64,
    scratch: NvdecScratch,
}

impl<M: DeviceMemory> NvdecDevice<M> {
    /// Creates an idle NVDEC engine over `memory`.
    pub fn new(memory: M) -> Self {
        let mut contexts = HashMap::new();
        contexts.insert(0, NvdecDecoderContext::default());
        Self {
            registers: NvdecRegisters::new(),
            memory,
            contexts,
            current_context: 0,
            next_context_id: 1,
            rejected_pictures: 0,
            poc_type_1_pictures: 0,
            scratch: NvdecScratch::default(),
        }
    }

    /// Returns a mutable reference to the currently bound decoder context
    /// (falling back to context `0` if none has been bound explicitly).
    fn active_context_mut(&mut self) -> &mut NvdecDecoderContext {
        self.contexts.entry(self.current_context).or_default()
    }

    /// The register file.
    #[must_use]
    pub const fn registers(&self) -> &NvdecRegisters {
        &self.registers
    }

    /// The guest-memory accessor.
    #[must_use]
    pub const fn memory(&self) -> &M {
        &self.memory
    }

    /// Reads the register at `byte_offset`.
    #[must_use]
    pub fn read(&self, byte_offset: usize) -> u32 {
        self.registers.read(byte_offset)
    }

    /// Writes the register at `byte_offset`. Writing `Execute` dispatches a decode
    /// and returns the codec it dispatched to (if recognised).
    pub fn write(&mut self, byte_offset: usize, value: u32) -> Option<ApplicationId> {
        self.registers.write(byte_offset, value);
        if byte_offset == offset::EXECUTE {
            self.execute()
        } else {
            None
        }
    }

    /// Dispatches a decode to the selected codec, returning which codec it
    /// dispatched to (if recognised). H.264 decodes end-to-end; the other codecs
    /// are not yet wired (see [`crate`] docs).
    fn execute(&mut self) -> Option<ApplicationId> {
        let application_id = self.registers.application_id()?;
        let mut scratch = std::mem::take(&mut self.scratch);
        match application_id {
            ApplicationId::H264 => {
                self.decode_h264(&mut scratch);
            }
            ApplicationId::Vp8 => {
                self.decode_vp8(&mut scratch);
            }
            ApplicationId::Vp9 => {
                self.decode_vp9(&mut scratch);
            }
            other => {
                tracing::warn!(codec = ?other, "NVDEC: unsupported codec, decode skipped");
            }
        }
        self.scratch = scratch;
        Some(application_id)
    }

    /// Whether a picture's guest-supplied sizes are worth allocating for. Empty
    /// pictures are skipped silently, oversized ones are rejected.
    fn accepts_picture(
        &mut self,
        codec: ApplicationId,
        bitstream_size: usize,
        width: usize,
        height: usize,
    ) -> bool {
        if bitstream_size == 0 || width == 0 || height == 0 {
            return false;
        }
        let is_sane = bitstream_size <= MAX_BITSTREAM_SIZE
            && width <= MAX_PICTURE_DIMENSION
            && height <= MAX_PICTURE_DIMENSION;
        if !is_sane {
            self.reject_picture(
                codec,
                format_args!("{width}x{height} with a {bitstream_size} byte bitstream"),
            );
        }
        is_sane
    }

    /// Counts a skipped malformed picture, with a rate-limited warning.
    fn reject_picture(&mut self, codec: ApplicationId, reason: std::fmt::Arguments<'_>) {
        self.rejected_pictures += 1;
        if self.rejected_pictures.is_power_of_two() {
            tracing::warn!(
                ?codec,
                %reason,
                rejected = self.rejected_pictures,
                "NVDEC: malformed picture skipped"
            );
        }
    }

    /// Reads the picture-setup and slice bitstream from guest memory, decodes the
    /// H.264 frame, and writes it back to the output surface in block-linear
    /// layout. Returns whether a frame was decoded and written. Port of
    /// `H264Decoder.Decode`.
    fn decode_h264(&mut self, scratch: &mut NvdecScratch) -> bool {
        let mut setup = [0u8; PICTURE_INFO_SIZE];
        self.memory
            .read(self.registers.picture_setup_address(), &mut setup);
        let Some(pic) = PictureInfo::parse(&setup) else {
            return false;
        };

        let codec = ApplicationId::H264;
        let bitstream_size = pic.bitstream_size() as usize;
        let info = pic.convert();
        // Checked first: the coded size of garbage macroblock counts overflows.
        if !sps_pps::is_valid(&info) {
            if bitstream_size != 0 {
                self.reject_picture(codec, format_args!("parameters out of range"));
            }
            return false;
        }
        let width = pic.coded_width() as usize;
        let height = pic.coded_height() as usize;
        if !self.accepts_picture(codec, bitstream_size, width, height) {
            return false;
        }
        if info.pic_order_cnt_type == 1 {
            self.poc_type_1_pictures += 1;
            if self.poc_type_1_pictures.is_power_of_two() {
                // It is B-frames that suffer, as picture order decides which
                // references they use and how these are weighted.
                tracing::warn!(
                    pictures = self.poc_type_1_pictures,
                    "NVDEC H.264: picture order count type 1 decoded without its offsets, which the guest does not pass on"
                );
            }
        }

        let bitstream_address = self.registers.bitstream_address();
        scratch.read_bitstream(&self.memory, bitstream_address, bitstream_size);

        // Lazily open the libavcodec decoder on the active channel context.
        let state = &mut self.active_context_mut().h264;
        let Some(decoder) = state.get_or_open(codec, FfmpegH264Decoder::new) else {
            return false;
        };

        let frame = &mut scratch.frame;
        frame.reset(width, height);
        // Decode-order synchronous delivery preserves reference pictures
        // across multi-frame B-frame streams within this channel context.
        let produced = decoder.decode(&info, frame, &scratch.bitstream);
        state.record(codec, produced, pic.is_field_pic());
        if !produced {
            return false;
        }

        let surface_index = pic.output_surface_index() as usize;
        if surface_index >= SURFACE_SLOTS {
            return false;
        }
        let base_luma = self.registers.picture_luma_offset_raw(surface_index);
        let base_chroma = self.registers.picture_chroma_offset_raw(surface_index);

        if frame.field() == FrameField::Interlaced {
            let luma_top = extend_offset(base_luma.wrapping_add(pic.luma_top_field_offset()));
            let luma_bottom = extend_offset(base_luma.wrapping_add(pic.luma_bottom_field_offset()));
            let chroma_top = extend_offset(base_chroma.wrapping_add(pic.chroma_top_field_offset()));
            let chroma_bottom =
                extend_offset(base_chroma.wrapping_add(pic.chroma_bottom_field_offset()));
            surface_writer::write_interlaced(
                &self.memory,
                frame,
                [luma_top, luma_bottom],
                [chroma_top, chroma_bottom],
                &mut scratch.swizzle,
            );
        } else {
            let luma_address = extend_offset(base_luma.wrapping_add(pic.luma_frame_offset()));
            let chroma_address = extend_offset(base_chroma.wrapping_add(pic.chroma_frame_offset()));
            surface_writer::write(
                &self.memory,
                frame,
                luma_address,
                chroma_address,
                &mut scratch.swizzle,
            );
        }
        true
    }

    /// Reads the picture-setup and frame bitstream from guest memory, decodes the
    /// VP8 frame, and writes it back to output surface slot 3 in block-linear
    /// layout. Returns whether a frame was decoded and written. Port of
    /// `Vp8Decoder.Decode`.
    fn decode_vp8(&mut self, scratch: &mut NvdecScratch) -> bool {
        let mut setup = [0u8; vp8_picture_info::PICTURE_INFO_SIZE];
        self.memory
            .read(self.registers.picture_setup_address(), &mut setup);
        let Some(pic) = Vp8PictureSetup::parse(&setup) else {
            return false;
        };

        let bitstream_size = pic.bitstream_size() as usize;
        let width = usize::from(pic.frame_width());
        let height = usize::from(pic.frame_height());
        if !self.accepts_picture(ApplicationId::Vp8, bitstream_size, width, height) {
            return false;
        }

        let bitstream_address = self.registers.bitstream_address();
        scratch.read_bitstream(&self.memory, bitstream_address, bitstream_size);

        let codec = ApplicationId::Vp8;
        let state = &mut self.active_context_mut().vp8;
        let Some(decoder) = state.get_or_open(codec, FfmpegVp8Decoder::new) else {
            return false;
        };

        let info = pic.convert();
        let frame = &mut scratch.frame;
        frame.reset(width, height);
        let produced = decoder.decode(&info, frame, &scratch.bitstream);
        state.record(codec, produced, false);
        if !produced || frame.field() != FrameField::Progressive {
            return false;
        }

        // VP8 always targets output-surface slot 3 (no per-frame plane offset).
        let luma_address = self.registers.picture_luma_address(VP8_SURFACE_SLOT);
        let chroma_address = self.registers.picture_chroma_address(VP8_SURFACE_SLOT);
        surface_writer::write(
            &self.memory,
            frame,
            luma_address,
            chroma_address,
            &mut scratch.swizzle,
        );
        true
    }

    /// Reads the VP9 picture-setup and tile bitstream from guest memory,
    /// reconstructs the VP9 headers, decodes via `libavcodec` VP9, and writes
    /// the frame back to output surface slot 3 in block-linear layout.
    fn decode_vp9(&mut self, scratch: &mut NvdecScratch) -> bool {
        let mut setup = [0u8; vp9_picture_info::PICTURE_INFO_SIZE];
        self.memory
            .read(self.registers.picture_setup_address(), &mut setup);
        let Some(pic) = Vp9PictureSetup::parse(&setup) else {
            return false;
        };

        let bitstream_size = pic.bitstream_size as usize;
        let width = usize::from(pic.width);
        let height = usize::from(pic.height);
        if !self.accepts_picture(ApplicationId::Vp9, bitstream_size, width, height) {
            return false;
        }

        let bitstream_address = self.registers.bitstream_address();
        scratch.read_bitstream(&self.memory, bitstream_address, bitstream_size);

        let entropy = {
            let prob_addr = self.registers.vp9_prob_tab_address();
            if prob_addr != 0 {
                let mut raw = [0u8; vp9_picture_info::ENTROPY_PROBS_SIZE];
                self.memory.read(prob_addr, &mut raw);
                Vp9EntropyProbs::parse_nvdec(&raw)
            } else {
                None
            }
        };
        let luma_addrs = [
            self.registers.picture_luma_address(0),
            self.registers.picture_luma_address(1),
            self.registers.picture_luma_address(2),
            self.registers.picture_luma_address(VP9_SURFACE_SLOT),
        ];

        let codec = ApplicationId::Vp9;
        let state = &mut self.active_context_mut().vp9;
        let Some(decoder) = state.get_or_open(codec, FfmpegVp9Decoder::new) else {
            return false;
        };

        let frame = &mut scratch.frame;
        frame.reset(width, height);
        let produced = decoder.decode_with_state(
            &pic,
            entropy.as_ref(),
            luma_addrs,
            frame,
            &scratch.bitstream,
        );
        state.record(codec, produced, false);
        if !produced || frame.field() != FrameField::Progressive {
            tracing::debug!(
                ?pic,
                prob_addr = self.registers.vp9_prob_tab_address(),
                ?luma_addrs,
                "NVDEC VP9 decode produced no frame"
            );
            return false;
        }

        let luma_address = luma_addrs[VP9_SURFACE_SLOT];
        let chroma_address = self.registers.picture_chroma_address(VP9_SURFACE_SLOT);
        tracing::debug!(
            codec = "vp9",
            width,
            height,
            bitstream_size,
            flags = format_args!("{:#x}", pic.flags),
            luma_addrs = ?luma_addrs,
            prob_addr = format_args!("{:#x}", self.registers.vp9_prob_tab_address()),
            "NVDEC VP9 decoded frame"
        );
        surface_writer::write(
            &self.memory,
            frame,
            luma_address,
            chroma_address,
            &mut scratch.swizzle,
        );
        true
    }
}

/// Allows `Host1xDevice` to drive `NvdecDevice` through THI register forwarding.
impl<M: DeviceMemory + Send + Sync> IDeviceState for NvdecDevice<M> {
    fn read(&self, offset: i32) -> i32 {
        let value = self.read(usize::try_from(offset).unwrap_or(0));
        i32::from_ne_bytes(value.to_ne_bytes())
    }

    fn write(&mut self, offset: i32, data: i32) {
        let value = u32::from_ne_bytes(data.to_ne_bytes());
        let _dispatched = self.write(usize::try_from(offset).unwrap_or(0), value);
    }
}

/// Exposes per-channel decoder context isolation to `Host1xDevice` (port of C#
/// `NvdecDevice : IDeviceStateWithContext`).
impl<M: DeviceMemory + Send + Sync> IDeviceStateWithContext for NvdecDevice<M> {
    fn create_context(&mut self) -> i64 {
        let id = self.next_context_id;
        self.next_context_id = self.next_context_id.saturating_add(1);
        self.contexts.insert(id, NvdecDecoderContext::default());
        id
    }

    fn destroy_context(&mut self, id: i64) {
        if id > 0 {
            self.contexts.remove(&id);
            if self.current_context == id {
                self.current_context = 0;
            }
        }
    }

    fn bind_context(&mut self, id: i64) {
        if id > 0 {
            self.contexts.entry(id).or_default();
            self.current_context = id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CodecState, MAX_BITSTREAM_SIZE, MAX_CONSECUTIVE_FAILURES, NvdecDevice, NvdecScratch,
        extend_offset, offset,
    };
    use crate::application_id::ApplicationId;
    use crate::memory::DeviceMemory;
    use crate::picture_info::PICTURE_INFO_SIZE;
    use crate::surface_writer::block_linear_size;
    use crate::{vp8_picture_info, vp9_picture_info};
    use ryujinx_graphics_texture::layout_converter::convert_block_linear_to_linear;
    use ryujinx_graphics_video::surface::Surface;
    use std::cell::{Cell, RefCell};

    /// A memory that reads as all-zero and discards writes (no decode triggered).
    struct NullMemory;
    impl DeviceMemory for NullMemory {
        fn read(&self, _address: u64, buffer: &mut [u8]) {
            buffer.fill(0);
        }
        fn write(&self, _address: u64, _data: &[u8]) {}
    }

    fn device() -> NvdecDevice<NullMemory> {
        NvdecDevice::new(NullMemory)
    }

    /// A flat guest-memory fake: address == byte index, reads/writes clipped.
    struct FlatMemory {
        bytes: RefCell<Vec<u8>>,
    }
    impl FlatMemory {
        fn new(size: usize) -> Self {
            Self {
                bytes: RefCell::new(vec![0; size]),
            }
        }
    }
    impl DeviceMemory for FlatMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            let bytes = self.bytes.borrow();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, out) in buffer.iter_mut().enumerate() {
                *out = bytes.get(base + i).copied().unwrap_or(0);
            }
        }
        fn write(&self, address: u64, data: &[u8]) {
            let mut bytes = self.bytes.borrow_mut();
            let base = usize::try_from(address).expect("test address fits usize");
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = bytes.get_mut(base + i) {
                    *slot = b;
                }
            }
        }
    }

    #[test]
    fn registers_round_trip_and_extend_offsets() {
        let mut device = device();
        // Picture-setup at guest 0x8_0000 -> register holds 0x800 (>>8).
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, 0x800);
        assert_eq!(device.registers().picture_setup_address(), 0x8_0000);

        device.write(offset::SET_PICTURE_LUMA_OFFSET + 2 * 4, 0x1234);
        assert_eq!(device.registers().picture_luma_address(2), 0x1234 << 8);
        assert_eq!(device.read(offset::SET_PICTURE_LUMA_OFFSET + 2 * 4), 0x1234);
    }

    #[test]
    fn execute_dispatches_to_the_selected_codec() {
        let mut device = device();
        // Non-Execute writes don't dispatch.
        assert_eq!(
            device.write(offset::SET_APPLICATION_ID, ApplicationId::H264 as u32),
            None
        );
        // Writing Execute dispatches to the codec in SetApplicationId. With all-zero
        // picture-setup the H.264 decode is a no-op, but the dispatch is reported.
        assert_eq!(device.write(offset::EXECUTE, 0), Some(ApplicationId::H264));

        device.write(offset::SET_APPLICATION_ID, ApplicationId::Vp9 as u32);
        assert_eq!(device.write(offset::EXECUTE, 0), Some(ApplicationId::Vp9));
    }

    /// A 64x64 red H.264 Annex-B keyframe (SPS + PPS + IDR), the same fixture the
    /// libavcodec decoder test uses.
    const RED_64X64: &[u8] = include_bytes!("../tests/fixtures/red_64x64.264");

    /// A 64x64 red VP8 key frame (raw, including its 10-byte uncompressed header),
    /// extracted from a libvpx-encoded IVF.
    const RED_VP8: &[u8] = include_bytes!("../tests/fixtures/red_64x64.vp8");

    /// A 64x64 red VP9 key frame (18B uncompressed + 3B compressed + 22B tiles).
    const RED_VP9: &[u8] = include_bytes!("../tests/fixtures/red_64x64.vp9");

    fn extract_h264_nal(data: &[u8], wanted: u8) -> Vec<u8> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 <= data.len() {
            if data[i..i + 3] == [0, 0, 1] {
                starts.push(i + 3);
                i += 3;
            } else {
                i += 1;
            }
        }
        for (idx, &payload) in starts.iter().enumerate() {
            if data[payload] & 0x1f == wanted {
                let end = starts.get(idx + 1).map_or(data.len(), |&next| next - 3);
                let mut nal = vec![0, 0, 0, 1];
                nal.extend_from_slice(&data[payload..end]);
                return nal;
            }
        }
        panic!("no H.264 NAL of type {wanted} found");
    }

    fn write_u16(buf: &mut [u8], off: usize, value: u16) {
        buf[off..off + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn write_u32(buf: &mut [u8], off: usize, value: u32) {
        buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn write_u64(buf: &mut [u8], off: usize, value: u64) {
        buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// The picture-setup for a headerless [`RED_64X64`] IDR slice of
    /// `bitstream_size` bytes.
    fn red_h264_setup(bitstream_size: usize) -> Vec<u8> {
        let mut setup = vec![0u8; PICTURE_INFO_SIZE];
        let bitstream_size = u32::try_from(bitstream_size).expect("fixture fits u32");
        write_u32(&mut setup, 0x48, bitstream_size); // BitstreamSize
        write_u32(&mut setup, 0x58, 2); // Log2MaxPicOrderCntLsbMinus4
        write_u32(&mut setup, 0x60, 1); // FrameMbsOnlyFlag
        write_u32(&mut setup, 0x64, 4); // PicWidthInMbs  -> 64px
        write_u32(&mut setup, 0x68, 4); // PicHeightInMbs -> 64px
        write_u32(&mut setup, 0x70, 1); // EntropyCodingModeFlag (CABAC)
        write_u32(&mut setup, 0x78, 2); // NumRefIdxL0ActiveMinus1
        write_u32(&mut setup, 0x80, 1); // DeblockingFilterControlPresentFlag
        write_u32(&mut setup, 0x88, 1); // Transform8x8ModeFlag
        let flags: u64 = (1 << 1) // direct_8x8_inference
            | (1 << 2) // weighted_pred
            | (1 << 12) // chroma_format_idc = 1
            | (0x3D << 16) // pic_init_qp_minus26 = -3
            | (0x1E << 22) // chroma_qp_index_offset = -2
            | (0x1E << 27) // second_chroma_qp_index_offset = -2
            | (2 << 32); // weighted_bipred_idc = 2
        write_u64(&mut setup, 0xB0, flags);
        // Flat default 4x4 & 8x8 scaling matrices (16).
        setup[0x1C0..0x2A0].fill(16);
        setup
    }

    /// The picture-setup for a headerless [`RED_VP8`] frame, or for its top left
    /// `width` x `height` pixels.
    fn red_vp8_setup(width: u16, height: u16) -> Vec<u8> {
        let mut setup = vec![0u8; vp8_picture_info::PICTURE_INFO_SIZE];
        write_u16(&mut setup, 0x38, width); // FrameWidth
        write_u16(&mut setup, 0x3A, height); // FrameHeight
        setup[0x3C] = 1; // KeyFrame
        setup[0x3D] = 0; // Version
        write_u32(&mut setup, 0x40, 30); // FirstPartSize
        write_u32(&mut setup, 0x48, u32::try_from(RED_VP8.len() - 10).unwrap()); // VLDBufferSize
        setup
    }

    /// The picture-setup for the tiles of [`RED_VP9`].
    fn red_vp9_setup() -> Vec<u8> {
        use crate::vp9_picture_info::frame_flags;
        let mut setup = vec![0u8; vp9_picture_info::PICTURE_INFO_SIZE];
        write_u32(&mut setup, 0x30, u32::try_from(RED_VP9.len() - 21).unwrap());
        write_u16(&mut setup, 0x60, 64); // width
        write_u16(&mut setup, 0x62, 64); // height
        write_u32(&mut setup, 0x68, frame_flags::IS_KEY_FRAME);
        setup[0x72] = 33; // base_q_index
        setup[0x77] = 3; // tx_mode = ALLOW_32X32
        setup[0xE4] = 1; // mode_ref_delta_enabled
        setup[0xE5] = 1; // ref_deltas = [1, 0, -1, -1]
        setup[0xE7] = 0xFF;
        setup[0xE8] = 0xFF;
        setup
    }

    /// End-to-end (M13.2): program the engine's registers, lay a picture-setup
    /// struct and headerless IDR slice out in guest memory, execute 3 frames
    /// consecutively on the same device (verifying no `send_eof()` poisoning),
    /// and verify the decoded block-linear surface in guest RAM.
    #[test]
    fn execute_decodes_h264_and_writes_block_linear_frame() {
        const SETUP_UNIT: u32 = 0x10; // -> 0x1000
        const BITSTREAM_UNIT: u32 = 0x20; // -> 0x2000
        const LUMA_UNIT: u32 = 0x100; // -> 0x10000
        const CHROMA_UNIT: u32 = 0x200; // -> 0x20000
        const SURFACE_INDEX: usize = 0;

        // Real Tegra NVDEC delivers headerless IDR slices + PictureInfo.
        let idr_slice = extract_h264_nal(RED_64X64, 5);
        let setup = red_h264_setup(idr_slice.len());

        let mem = FlatMemory::new(0x40000);
        mem.write(extend_offset(SETUP_UNIT), &setup);
        mem.write(extend_offset(BITSTREAM_UNIT), &idr_slice);

        let mut device = NvdecDevice::new(mem);
        device.write(offset::SET_APPLICATION_ID, ApplicationId::H264 as u32);
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, SETUP_UNIT);
        device.write(offset::SET_IN_BUF_BASE_OFFSET, BITSTREAM_UNIT);
        device.write(
            offset::SET_PICTURE_LUMA_OFFSET + SURFACE_INDEX * 4,
            LUMA_UNIT,
        );
        device.write(
            offset::SET_PICTURE_CHROMA_OFFSET + SURFACE_INDEX * 4,
            CHROMA_UNIT,
        );

        let luma_addr = device.registers().picture_luma_address(SURFACE_INDEX);
        let bl_size = block_linear_size(64, 64, 1);
        for frame_idx in 0..3 {
            // Clear output surface before each frame to prove every frame writes fresh pixels.
            device.memory().write(luma_addr, &vec![0u8; bl_size]);
            assert_eq!(device.write(offset::EXECUTE, 0), Some(ApplicationId::H264));

            let mut block_linear = vec![0u8; bl_size];
            device.memory().read(luma_addr, &mut block_linear);
            let mut luma = vec![0u8; 64 * 64];
            convert_block_linear_to_linear(&mut luma, 64, 64, 64, 1, 2, &block_linear);

            assert_ne!(
                luma[0], 0,
                "frame {frame_idx}: decoded luma should be non-zero"
            );
            assert!(
                luma.iter().all(|&p| p.abs_diff(luma[0]) <= 2),
                "frame {frame_idx}: uniform luma"
            );
        }
    }

    /// End-to-end VP8: program the registers, lay a VP8 picture-setup struct and a
    /// header-less VP8 frame (the fixture with its 10-byte uncompressed header
    /// stripped) in guest memory, write `Execute`, and verify the decoded frame is
    /// written back to output-surface slot 3 in block-linear layout.
    #[test]
    fn execute_decodes_vp8_and_writes_block_linear_frame() {
        const SETUP_UNIT: u32 = 0x10;
        const BITSTREAM_UNIT: u32 = 0x20;
        const LUMA_UNIT: u32 = 0x100;
        const CHROMA_UNIT: u32 = 0x200;

        // NVDEC delivers the frame without its 10-byte key-frame header.
        let headerless = &RED_VP8[10..];
        let setup = red_vp8_setup(64, 64);

        let mem = FlatMemory::new(0x40000);
        mem.write(extend_offset(SETUP_UNIT), &setup);
        mem.write(extend_offset(BITSTREAM_UNIT), headerless);

        let mut device = NvdecDevice::new(mem);
        device.write(offset::SET_APPLICATION_ID, ApplicationId::Vp8 as u32);
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, SETUP_UNIT);
        device.write(offset::SET_IN_BUF_BASE_OFFSET, BITSTREAM_UNIT);
        // VP8 decodes into surface slot 3.
        device.write(offset::SET_PICTURE_LUMA_OFFSET + 3 * 4, LUMA_UNIT);
        device.write(offset::SET_PICTURE_CHROMA_OFFSET + 3 * 4, CHROMA_UNIT);

        assert_eq!(device.write(offset::EXECUTE, 0), Some(ApplicationId::Vp8));

        let luma_addr = device.registers().picture_luma_address(3);
        let mut block_linear = vec![0u8; block_linear_size(64, 64, 1)];
        device.memory().read(luma_addr, &mut block_linear);

        let mut luma = vec![0u8; 64 * 64];
        convert_block_linear_to_linear(&mut luma, 64, 64, 64, 1, 2, &block_linear);

        assert_ne!(
            luma[0], 0,
            "decoded luma should be non-zero for a red frame"
        );
        assert!(
            luma.iter().all(|&p| p.abs_diff(luma[0]) <= 2),
            "decoded luma should be uniform"
        );
    }

    #[test]
    fn execute_decodes_vp9_and_writes_block_linear_frame() {
        const SETUP_UNIT: u32 = 0x10;
        const BITSTREAM_UNIT: u32 = 0x20;
        const LUMA_UNIT: u32 = 0x100;
        const CHROMA_UNIT: u32 = 0x200;

        let tiles = &RED_VP9[21..];
        let setup = red_vp9_setup();

        let mem = FlatMemory::new(0x40000);
        mem.write(extend_offset(SETUP_UNIT), &setup);
        mem.write(extend_offset(BITSTREAM_UNIT), tiles);

        let mut device = NvdecDevice::new(mem);
        device.write(offset::SET_APPLICATION_ID, ApplicationId::Vp9 as u32);
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, SETUP_UNIT);
        device.write(offset::SET_IN_BUF_BASE_OFFSET, BITSTREAM_UNIT);
        device.write(offset::SET_PICTURE_LUMA_OFFSET + 3 * 4, LUMA_UNIT);
        device.write(offset::SET_PICTURE_CHROMA_OFFSET + 3 * 4, CHROMA_UNIT);

        assert_eq!(device.write(offset::EXECUTE, 0), Some(ApplicationId::Vp9));

        let luma_addr = device.registers().picture_luma_address(3);
        let mut block_linear = vec![0u8; block_linear_size(64, 64, 1)];
        device.memory().read(luma_addr, &mut block_linear);
        let mut luma = vec![0u8; 64 * 64];
        convert_block_linear_to_linear(&mut luma, 64, 64, 64, 1, 2, &block_linear);

        assert_ne!(luma[0], 0, "decoded VP9 luma should be non-zero");
        assert!(
            luma.iter().all(|&p| p.abs_diff(luma[0]) <= 2),
            "decoded VP9 luma should be uniform"
        );
    }

    /// A memory that serves `setup` at address 0 and records the largest read.
    struct RecordingMemory {
        setup: Vec<u8>,
        largest_read: Cell<usize>,
    }
    impl DeviceMemory for RecordingMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            self.largest_read
                .set(self.largest_read.get().max(buffer.len()));
            buffer.fill(0);
            if address == 0 {
                let len = buffer.len().min(self.setup.len());
                buffer[..len].copy_from_slice(&self.setup[..len]);
            }
        }
        fn write(&self, _address: u64, _data: &[u8]) {
            panic!("a rejected picture must not write a surface");
        }
    }

    #[test]
    fn malformed_picture_sizes_are_skipped_without_allocating() {
        let too_large = u32::try_from(MAX_BITSTREAM_SIZE + 1).unwrap();
        let h264 = |size: u32, width_mbs: u32| {
            let mut setup = vec![0u8; PICTURE_INFO_SIZE];
            write_u32(&mut setup, 0x48, size);
            write_u32(&mut setup, 0x64, width_mbs);
            write_u32(&mut setup, 0x68, 4);
            (ApplicationId::H264, setup)
        };
        let h264_with_too_many_references = {
            let (codec, mut setup) = h264(16, 4);
            write_u32(&mut setup, 0x78, 33); // NumRefIdxL0ActiveMinus1
            (codec, setup)
        };
        let vp8 = |size: u32, width: u16| {
            let mut setup = vec![0u8; vp8_picture_info::PICTURE_INFO_SIZE];
            write_u16(&mut setup, 0x38, width);
            write_u16(&mut setup, 0x3A, 64);
            write_u32(&mut setup, 0x48, size);
            (ApplicationId::Vp8, setup)
        };
        let vp9 = |size: u32, width: u16| {
            let mut setup = vec![0u8; vp9_picture_info::PICTURE_INFO_SIZE];
            write_u32(&mut setup, 0x30, size);
            write_u16(&mut setup, 0x60, width);
            write_u16(&mut setup, 0x62, 64);
            (ApplicationId::Vp9, setup)
        };

        for (codec, setup) in [
            h264(u32::MAX, 4),
            h264(too_large, 4),
            h264(16, u32::MAX),
            h264(16, 513),
            h264_with_too_many_references,
            vp8(u32::MAX, 64),
            vp8(16, u16::MAX),
            vp9(u32::MAX, 64),
            vp9(16, u16::MAX),
        ] {
            let setup_len = setup.len();
            let mut device = NvdecDevice::new(RecordingMemory {
                setup,
                largest_read: Cell::new(0),
            });
            device.write(offset::SET_APPLICATION_ID, codec as u32);
            device.write(offset::SET_IN_BUF_BASE_OFFSET, 0x20);
            assert_eq!(device.write(offset::EXECUTE, 0), Some(codec));
            assert_eq!(device.rejected_pictures, 1, "{codec:?}");
            assert_eq!(
                device.memory().largest_read.get(),
                setup_len,
                "{codec:?}: only the picture setup may be read"
            );
        }
    }

    #[test]
    fn repeated_failures_reopen_the_decoder() {
        let idr_slice = extract_h264_nal(RED_64X64, 5);
        let mem = FlatMemory::new(0x40000);
        mem.write(0x1000, &red_h264_setup(idr_slice.len()));

        let mut device = NvdecDevice::new(mem);
        device.write(offset::SET_APPLICATION_ID, ApplicationId::H264 as u32);
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, 0x10);
        device.write(offset::SET_IN_BUF_BASE_OFFSET, 0x20);
        device.write(offset::SET_PICTURE_LUMA_OFFSET, 0x100);
        device.write(offset::SET_PICTURE_CHROMA_OFFSET, 0x200);

        // An all-zero slice never yields a frame.
        for failures in 1..MAX_CONSECUTIVE_FAILURES {
            device.write(offset::EXECUTE, 0);
            let state = &device.contexts[&0].h264;
            assert_eq!(state.consecutive_failures, failures);
            assert!(state.decoder.is_some());
        }
        device.write(offset::EXECUTE, 0);
        let state = &device.contexts[&0].h264;
        assert!(state.decoder.is_none(), "the decoder must be discarded");
        assert_eq!(state.total_failures, u64::from(MAX_CONSECUTIVE_FAILURES));

        // A good picture then decodes on a fresh decoder.
        device.memory().write(0x2000, &idr_slice);
        device.write(offset::EXECUTE, 0);
        let state = &device.contexts[&0].h264;
        assert!(state.decoder.is_some());
        assert_eq!(state.consecutive_failures, 0);
        let mut luma = [0u8; 1];
        device.memory().read(0x10000, &mut luma);
        assert_ne!(luma[0], 0);
    }

    #[test]
    fn first_field_of_a_pair_is_not_a_failure() {
        let mut state = CodecState::<()>::default();
        for _ in 0..MAX_CONSECUTIVE_FAILURES * 2 {
            state.record(ApplicationId::H264, false, true);
            state.record(ApplicationId::H264, true, true);
        }
        assert_eq!(state.total_failures, 0);

        // Two in a row means the second field failed as well.
        state.record(ApplicationId::H264, false, true);
        state.record(ApplicationId::H264, false, true);
        assert_eq!(state.total_failures, 1);
    }

    #[test]
    fn per_channel_contexts_isolate_and_destroy_cleanly() {
        use ryujinx_graphics_device::IDeviceStateWithContext;
        struct SyncMem;
        impl DeviceMemory for SyncMem {
            fn read(&self, _address: u64, buffer: &mut [u8]) {
                buffer.fill(0);
            }
            fn write(&self, _address: u64, _data: &[u8]) {}
        }
        let mut device = NvdecDevice::new(SyncMem);
        let ctx_a = device.create_context();
        let ctx_b = device.create_context();
        assert_ne!(ctx_a, ctx_b);
        assert!(ctx_a > 0 && ctx_b > 0);

        device.bind_context(ctx_a);
        assert_eq!(device.current_context, ctx_a);
        assert!(device.contexts.contains_key(&ctx_a));

        // Lazy context creation via external ID (Host1xExecutor style).
        device.bind_context(42);
        assert_eq!(device.current_context, 42);
        assert!(device.contexts.contains_key(&42));

        // Destroying active context resets binding to default 0.
        device.destroy_context(42);
        assert!(!device.contexts.contains_key(&42));
        assert_eq!(device.current_context, 0);
        assert!(device.contexts.contains_key(&ctx_a));
        assert!(device.contexts.contains_key(&ctx_b));
    }

    /// Has `device` decode one picture, and returns the guest memory its luma and
    /// chroma were written to.
    fn decode(
        device: &mut NvdecDevice<FlatMemory>,
        codec: ApplicationId,
        setup: &[u8],
        bitstream: &[u8],
    ) -> Vec<u8> {
        let mut output = vec![0xAA; 0x20000];
        device.memory().write(0x1000, setup);
        device.memory().write(0x2000, bitstream);
        device.memory().write(0x10000, &output);
        device.write(offset::SET_APPLICATION_ID, codec as u32);
        device.write(offset::SET_DRV_PIC_SETUP_OFFSET, 0x10);
        device.write(offset::SET_IN_BUF_BASE_OFFSET, 0x20);
        for slot in [0, 3] {
            device.write(offset::SET_PICTURE_LUMA_OFFSET + slot * 4, 0x100);
            device.write(offset::SET_PICTURE_CHROMA_OFFSET + slot * 4, 0x200);
        }
        device.write(offset::EXECUTE, 0);

        device.memory().read(0x10000, &mut output);
        assert!(output.iter().any(|&b| b != 0xAA), "{codec:?}: no output");
        output
    }

    #[test]
    fn reused_scratch_decodes_like_a_fresh_device() {
        let idr_slice = extract_h264_nal(RED_64X64, 5);
        let pictures = [
            (
                ApplicationId::H264,
                red_h264_setup(idr_slice.len()),
                &idr_slice[..],
            ),
            (ApplicationId::Vp8, red_vp8_setup(33, 17), &RED_VP8[10..]),
            (ApplicationId::Vp9, red_vp9_setup(), &RED_VP9[21..]),
            (ApplicationId::Vp8, red_vp8_setup(64, 64), &RED_VP8[10..]),
        ];
        let new_device = || NvdecDevice::new(FlatMemory::new(0x40000));
        let expected = pictures
            .each_ref()
            .map(|(codec, setup, bitstream)| decode(&mut new_device(), *codec, setup, bitstream));

        let mut device = new_device();
        let mut buffers = Vec::new();
        for pass in 0..3 {
            for ((codec, setup, bitstream), expected) in pictures.iter().zip(&expected) {
                let output = decode(&mut device, *codec, setup, bitstream);
                assert!(output == *expected, "{codec:?} differs in pass {pass}");
            }
            let NvdecScratch {
                bitstream, frame, ..
            } = &device.scratch;
            buffers.push([
                bitstream.as_ptr(),
                frame.y_plane().as_ptr(),
                frame.u_plane().as_ptr(),
                frame.v_plane().as_ptr(),
            ]);
        }
        // The first pass has grown every buffer to the size the others need.
        assert_eq!(buffers[1], buffers[0]);
        assert_eq!(buffers[2], buffers[0]);
    }

    #[test]
    fn unreadable_bitstream_bytes_are_not_those_of_the_last_picture() {
        /// A memory of which nothing is mapped.
        struct UnmappedMemory;
        impl DeviceMemory for UnmappedMemory {
            fn read(&self, _address: u64, _buffer: &mut [u8]) {}
            fn write(&self, _address: u64, _data: &[u8]) {}
        }

        let mut scratch = NvdecScratch {
            bitstream: vec![0xFF; 100],
            ..NvdecScratch::default()
        };
        scratch.read_bitstream(&UnmappedMemory, 0, 50);
        assert_eq!(scratch.bitstream, [0; 50]);
    }

    #[test]
    fn pictures_using_order_count_type_1_are_counted() {
        let idr_slice = extract_h264_nal(RED_64X64, 5);
        let mut setup = red_h264_setup(idr_slice.len());
        let mut device = NvdecDevice::new(FlatMemory::new(0x40000));
        decode(&mut device, ApplicationId::H264, &setup, &idr_slice);
        assert_eq!(device.poc_type_1_pictures, 0);

        setup[0xB1] |= 1 << 6; // pic_order_cnt_type = 1
        decode(&mut device, ApplicationId::H264, &setup, &idr_slice);
        assert_eq!(device.poc_type_1_pictures, 1);
    }
}
