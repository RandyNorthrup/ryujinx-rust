// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `hwopus` hardware Opus-codec service: `IHardwareOpusDecoderManager` and
//! its `IHardwareOpusDecoder` sub-object.
//!
//! A guest queries the decoder work-buffer size, opens an `IHardwareOpusDecoder`
//! for a sample-rate/channel configuration, then submits framed Opus packets via
//! `DecodeInterleaved` and reads back interleaved PCM16. The decode itself is real
//! (libopus, via [`ryujinx_audio::codec`]).
//!
//! Single-stream decode is fully implemented; multi-stream decode (the
//! `*ForMultiStream` commands) is a tracked follow-up -- it needs the
//! multi-stream parameter block and a multi-stream libopus decoder.

use std::sync::Arc;

use ryujinx_audio::codec::{
    CodecError, DecodeResult, OpusDecoder, OpusMultiStreamDecoder, is_valid_channel_count,
    is_valid_multi_channel_count, is_valid_number_of_streams, is_valid_sample_rate,
    work_buffer_size, work_buffer_size_ex, work_buffer_size_multistream,
    work_buffer_size_multistream_ex,
};
use ryujinx_audio::integration::AudioMemoryManager;

/// Maximum channel-mapping entries in a multi-stream parameter block.
const CHANNEL_MAPPING_SIZE: usize = 0x100;
/// Offset of the channel mapping in the base parameter (`...Internal`, 0x110).
const MULTISTREAM_MAPPING_OFFSET: usize = 16;
/// Offset of the channel mapping in the `Ex` parameter (`...InternalEx`, 0x118),
/// where a flags + reserved field precedes it.
const MULTISTREAM_MAPPING_OFFSET_EX: usize = 24;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

mod rc {
    use crate::services::result;
    const MODULE: u32 = 111; // Codec.
    pub const INVALID_LENGTH: u32 = result(MODULE, 3);
    pub const OPUS_BAD_ARG: u32 = result(MODULE, 130);
    pub const OPUS_INVALID_PACKET: u32 = result(MODULE, 133);
    pub const INVALID_SAMPLE_RATE: u32 = result(MODULE, 1001);
    pub const INVALID_CHANNEL_COUNT: u32 = result(MODULE, 1002);
}

/// Maps a codec error to the matching Switch codec result code.
const fn codec_result(error: CodecError) -> u32 {
    match error {
        CodecError::InvalidLength => rc::INVALID_LENGTH,
        CodecError::InvalidSampleRate => rc::INVALID_SAMPLE_RATE,
        CodecError::InvalidChannelCount => rc::INVALID_CHANNEL_COUNT,
        CodecError::InvalidPacket => rc::OPUS_INVALID_PACKET,
        CodecError::BadArgument => rc::OPUS_BAD_ARG,
    }
}

/// Reads `(sample_rate, channel_count)` from a decoder parameter block.
fn read_parameter(input: &[u8]) -> Option<(u32, u32)> {
    if input.len() < 8 {
        return None;
    }
    let sample_rate = u32::from_le_bytes(input[0..4].try_into().ok()?);
    let channel_count = u32::from_le_bytes(input[4..8].try_into().ok()?);
    Some((sample_rate, channel_count))
}

/// A parsed `HardwareOpusMultiStreamDecoderParameterInternal[Ex]`. The `Ex` form
/// inserts a flags + reserved field before the channel mapping.
struct MultiStreamParameter {
    sample_rate: u32,
    channel_count: u32,
    number_of_streams: u32,
    number_of_stereo_streams: u32,
    large_frame_size: bool,
    channel_mapping: Vec<u8>,
}

impl MultiStreamParameter {
    /// Wire size of the parameter block for the base / `Ex` layouts.
    const fn size(ex: bool) -> usize {
        if ex {
            MULTISTREAM_MAPPING_OFFSET_EX + CHANNEL_MAPPING_SIZE
        } else {
            MULTISTREAM_MAPPING_OFFSET + CHANNEL_MAPPING_SIZE
        }
    }

    fn from_bytes(block: &[u8], ex: bool) -> Option<Self> {
        if block.len() < Self::size(ex) {
            return None;
        }
        let read = |offset: usize| {
            u32::from_le_bytes([
                block[offset],
                block[offset + 1],
                block[offset + 2],
                block[offset + 3],
            ])
        };
        let mapping_offset = if ex {
            MULTISTREAM_MAPPING_OFFSET_EX
        } else {
            MULTISTREAM_MAPPING_OFFSET
        };
        // The `Ex` flags word sits at offset 16 (LargeFrameSize = bit 0).
        let large_frame_size = ex && read(16) & 1 != 0;
        Some(Self {
            sample_rate: read(0),
            channel_count: read(4),
            number_of_streams: read(8),
            number_of_stereo_streams: read(12),
            large_frame_size,
            channel_mapping: block[mapping_offset..mapping_offset + CHANNEL_MAPPING_SIZE].to_vec(),
        })
    }
}

/// The decoder a [`HardwareOpusDecoder`] holds: either a single-stream or a
/// multi-stream Opus decoder, chosen by the open command. Both expose the same
/// framed-decode interface, so all `DecodeInterleaved*` commands route here.
enum DecoderKind {
    Single(OpusDecoder),
    Multi(OpusMultiStreamDecoder),
}

impl DecoderKind {
    const fn channel_count(&self) -> u32 {
        match self {
            Self::Single(decoder) => decoder.channel_count(),
            Self::Multi(decoder) => decoder.channel_count(),
        }
    }

    fn decode_interleaved(
        &mut self,
        input: &[u8],
        output: &mut [i16],
        reset: bool,
    ) -> Result<DecodeResult, CodecError> {
        match self {
            Self::Single(decoder) => decoder.decode_interleaved(input, output, reset),
            Self::Multi(decoder) => decoder.decode_interleaved(input, output, reset),
        }
    }
}

/// An `IHardwareOpusDecoder`: decodes framed Opus packets to interleaved PCM16.
/// Mirrors C# `HardwareOpusDecoder`.
pub struct HardwareOpusDecoder {
    decoder: DecoderKind,
    memory: Arc<dyn AudioMemoryManager>,
}

impl HardwareOpusDecoder {
    fn new(decoder: DecoderKind, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self { decoder, memory }
    }

    /// Decodes one packet from the input buffer into the output buffer. `with_perf`
    /// selects the reply shape (the perf variants add an `i64` time-taken field,
    /// always 0 in this HLE, as in Ryujinx). Mirrors `DecodeInterleavedInternal`.
    fn decode_interleaved(
        &mut self,
        ctx: &ServiceContext,
        reset: bool,
        with_perf: bool,
    ) -> ServiceReply {
        let Some((in_addr, in_size)) = ctx.request.in_buffer(0) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };
        let Some((out_addr, out_size)) = ctx.request.out_buffer(0) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };

        let input_len = usize::try_from(in_size).unwrap_or(0);
        let output_len = usize::try_from(out_size).unwrap_or(0);
        let input = if let Some(data) = ctx.request.send_data.first().filter(|d| !d.is_empty()) {
            data.clone()
        } else {
            let mut buf = vec![0u8; input_len];
            self.memory.read(in_addr, &mut buf);
            buf
        };
        let mut pcm = vec![0i16; output_len / 2];

        match self.decoder.decode_interleaved(&input, &mut pcm, reset) {
            Ok(result) => {
                let channels = usize::try_from(self.decoder.channel_count()).unwrap_or(0);
                let written = result.samples.saturating_mul(channels).min(pcm.len());
                let mut bytes = Vec::with_capacity(written * 2);
                for &sample in &pcm[..written] {
                    bytes.extend_from_slice(&sample.to_le_bytes());
                }
                if out_addr != 0 {
                    self.memory.write(out_addr, &bytes);
                }

                let consumed = u32::try_from(result.consumed).unwrap_or(0);
                let samples = u32::try_from(result.samples).unwrap_or(0);
                ServiceReply {
                    recv_data: if ctx
                        .request
                        .recv_buffers
                        .first()
                        .is_none_or(|b| b.address == 0)
                    {
                        bytes
                    } else {
                        Vec::new()
                    },
                    ..ServiceReply::ok(decode_reply(consumed, samples, with_perf))
                }
            }
            Err(error) => ServiceReply::err(codec_result(error)),
        }
    }
}

/// Builds the `DecodeInterleaved` reply.
///
/// CMIF stable-sorts output arguments by ascending alignment
/// (`RawDataOffsetCalculator.CalculateCmif`), so
/// `(out int consumed, out long timeTaken, out int samples)` packs as
/// `[consumed: u32 @ 0][samples: u32 @ 4][timeTaken: u64 @ 8]` (16 bytes),
/// whereas the non-perf form is `[consumed: u32 @ 0][samples: u32 @ 4]` (8 bytes).
fn decode_reply(consumed: u32, samples: u32, with_perf: bool) -> Vec<u8> {
    if with_perf {
        let mut out = vec![0u8; 16];
        out[0..4].copy_from_slice(&consumed.to_le_bytes());
        out[4..8].copy_from_slice(&samples.to_le_bytes());
        // out[8..16] = timeTaken (0).
        out
    } else {
        let mut out = vec![0u8; 8];
        out[0..4].copy_from_slice(&consumed.to_le_bytes());
        out[4..8].copy_from_slice(&samples.to_le_bytes());
        out
    }
}

/// Whether the request's first input byte (the `reset` argument) is set.
fn reset_flag(ctx: &ServiceContext) -> bool {
    ctx.input.first().is_some_and(|&byte| byte != 0)
}

impl IpcService for HardwareOpusDecoder {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // The held decoder (single- or multi-stream) handles the decode; the
        // command id only selects the reply shape and the reset flag. The
        // `*ForMultiStream` variants (2/5/7/9) share these paths.
        match ctx.command_id {
            // DecodeInterleavedOld / ForMultiStreamOld (no perf, no reset).
            0 | 2 => self.decode_interleaved(ctx, false, false),
            // SetContext / SetContextForMultiStream -- stubbed, as in Ryujinx.
            1 | 3 => ServiceReply::ok(vec![]),
            // *WithPerf (perf, no reset).
            4 | 5 => self.decode_interleaved(ctx, false, true),
            // *WithPerfAndReset / DecodeInterleaved / ForMultiStream (perf + reset).
            6..=9 => self.decode_interleaved(ctx, reset_flag(ctx), true),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// The `hwopus` service: `IHardwareOpusDecoderManager`. Mirrors C#
/// `HardwareOpusDecoderManager`.
pub struct HardwareOpusDecoderManager {
    memory: Arc<dyn AudioMemoryManager>,
    pending: Vec<Box<dyn IpcService>>,
}

impl HardwareOpusDecoderManager {
    /// Creates the manager over the guest-memory accessor the decoders use to read
    /// Opus packets and write PCM.
    #[must_use]
    pub fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            memory,
            pending: Vec::new(),
        }
    }

    /// Opens an `IHardwareOpusDecoder` for the parameter block in the request
    /// (`OpenHardwareOpusDecoder` / `OpenHardwareOpusDecoderEx`). The work-buffer
    /// handle/size are accepted but unused (the HLE decoder keeps state host-side).
    fn open_decoder(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let Some((sample_rate, channel_count)) = read_parameter(ctx.input) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };
        match OpusDecoder::new(sample_rate, channel_count) {
            Ok(decoder) => {
                self.push_decoder(DecoderKind::Single(decoder));
                ServiceReply::ok(vec![])
            }
            Err(error) => ServiceReply::err(codec_result(error)),
        }
    }

    /// Opens a multi-stream decoder (`OpenHardwareOpusDecoderForMultiStream[Ex]`).
    /// The parameter block arrives by pointer buffer, not inline.
    fn open_multistream(&mut self, ctx: &ServiceContext, ex: bool) -> ServiceReply {
        let Some(parameter) = self.read_multistream_parameter(ctx, ex) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };
        match OpusMultiStreamDecoder::new(
            parameter.sample_rate,
            parameter.channel_count,
            parameter.number_of_streams,
            parameter.number_of_stereo_streams,
            &parameter.channel_mapping,
        ) {
            Ok(decoder) => {
                self.push_decoder(DecoderKind::Multi(decoder));
                ServiceReply::ok(vec![])
            }
            Err(error) => ServiceReply::err(codec_result(error)),
        }
    }

    /// Computes the multi-stream decoder work-buffer size
    /// (`GetWorkBufferSizeForMultiStream[Ex]`). The exact DSP-variant size is not
    /// reproduced -- the work buffer is HLE-unused (as noted in Ryujinx).
    fn get_work_buffer_size_multistream(&self, ctx: &ServiceContext, ex: bool) -> ServiceReply {
        let Some(parameter) = self.read_multistream_parameter(ctx, ex) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };
        if !is_valid_multi_channel_count(parameter.channel_count) {
            return ServiceReply::err(rc::INVALID_CHANNEL_COUNT);
        }
        if !is_valid_sample_rate(parameter.sample_rate) {
            return ServiceReply::err(rc::INVALID_SAMPLE_RATE);
        }
        if !is_valid_number_of_streams(
            parameter.number_of_streams,
            parameter.number_of_stereo_streams,
            parameter.channel_count,
        ) {
            return ServiceReply::err(rc::INVALID_SAMPLE_RATE);
        }
        let size = if ex {
            work_buffer_size_multistream_ex(
                parameter.sample_rate,
                parameter.channel_count,
                parameter.number_of_streams,
                parameter.number_of_stereo_streams,
                parameter.large_frame_size,
            )
        } else {
            work_buffer_size_multistream(
                parameter.sample_rate,
                parameter.channel_count,
                parameter.number_of_streams,
                parameter.number_of_stereo_streams,
            )
        };
        ServiceReply::ok(size.to_le_bytes().to_vec())
    }

    /// Reads the multi-stream parameter block from the request's pointer/in buffer.
    fn read_multistream_parameter(
        &self,
        ctx: &ServiceContext,
        ex: bool,
    ) -> Option<MultiStreamParameter> {
        let size = MultiStreamParameter::size(ex);
        if let Some(data) = ctx.request.send_data.first().filter(|d| d.len() >= size) {
            return MultiStreamParameter::from_bytes(&data[..size], ex);
        }
        let (addr, _) = ctx.request.in_buffer(0)?;
        let mut block = vec![0u8; size];
        self.memory.read(addr, &mut block);
        MultiStreamParameter::from_bytes(&block, ex)
    }

    /// Appends a decoder sub-object to be handed back to the guest.
    fn push_decoder(&mut self, decoder: DecoderKind) {
        self.pending.push(Box::new(HardwareOpusDecoder::new(
            decoder,
            Arc::clone(&self.memory),
        )));
    }

    /// Computes the decoder work-buffer size for the parameter block. `ex` reads
    /// the large-frame flag at offset 8 (`GetWorkBufferSize[Ex]`).
    fn get_work_buffer_size(ctx: &ServiceContext, ex: bool) -> ServiceReply {
        let Some((sample_rate, channel_count)) = read_parameter(ctx.input) else {
            return ServiceReply::err(rc::INVALID_LENGTH);
        };
        if !is_valid_channel_count(channel_count) {
            return ServiceReply::err(rc::INVALID_CHANNEL_COUNT);
        }
        if !is_valid_sample_rate(sample_rate) {
            return ServiceReply::err(rc::INVALID_SAMPLE_RATE);
        }
        let size = if ex {
            let large_frame = ctx.input.get(8).is_some_and(|&byte| byte & 1 != 0);
            work_buffer_size_ex(sample_rate, channel_count, large_frame)
        } else {
            work_buffer_size(sample_rate, channel_count)
        };
        ServiceReply::ok(size.to_le_bytes().to_vec())
    }
}

impl IpcService for HardwareOpusDecoderManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let reply = match ctx.command_id {
            // OpenHardwareOpusDecoder / OpenHardwareOpusDecoderEx.
            0 | 4 => self.open_decoder(ctx),
            // GetWorkBufferSize.
            1 => Self::get_work_buffer_size(ctx, false),
            // OpenHardwareOpusDecoderForMultiStream.
            2 => self.open_multistream(ctx, false),
            // GetWorkBufferSizeForMultiStream.
            3 => self.get_work_buffer_size_multistream(ctx, false),
            // GetWorkBufferSizeEx / GetWorkBufferSizeExEx (single-stream).
            5 | 8 => Self::get_work_buffer_size(ctx, true),
            // OpenHardwareOpusDecoderForMultiStreamEx (the 0x118 flagged block).
            6 => self.open_multistream(ctx, true),
            // GetWorkBufferSizeForMultiStreamEx / *ExEx.
            7 | 9 => self.get_work_buffer_size_multistream(ctx, true),
            // Switch 2 / HOS 16+ sub-session factory: returns a
            // `HardwareOpusDecoderManagerV2` session over the same memory accessor.
            100 => {
                self.pending
                    .push(Box::new(HardwareOpusDecoderManagerV2::new(Arc::clone(
                        &self.memory,
                    ))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        };
        if reply.result != 0 {
            tracing::warn!(
                cmd = ctx.command_id,
                result = format_args!("{:#x}", reply.result),
                input_len = ctx.input.len(),
                input = ?&ctx.input[..ctx.input.len().min(32)],
                send_lens = ?ctx.request.send_data.iter().map(Vec::len).collect::<Vec<_>>(),
                in_buf0 = ?ctx.request.in_buffer(0),
                "hwopus manager command returned error"
            );
        }
        reply
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Switch 2 (`hwopus::100`) hardware Opus decoder manager V2 sub-interface.
///
/// Accepts the newer unified `0x120`-byte parameter descriptor (cmd `0`),
/// single-u32 channel/stream work-buffer query (cmd `1`), and async batch
/// session creation (cmd `10`/`11`).
pub struct HardwareOpusDecoderManagerV2 {
    memory: Arc<dyn AudioMemoryManager>,
    pending: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl HardwareOpusDecoderManagerV2 {
    fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            memory,
            pending: Vec::new(),
            pending_events: Vec::new(),
        }
    }

    fn work_buffer_size_v2(&self, ctx: &ServiceContext) -> ServiceReply {
        // Unified V2 descriptor: `[mode: u64, sample_rate: u32, channels: u32, ...]`
        // (via pointer/in-buffer or inline). Return a generous 64 KiB aligned
        // work-buffer size so all single- and multi-stream decoders fit cleanly.
        let mut size = 0x1_0000u32;
        if let Some((addr, len)) = ctx.request.in_buffer(0) {
            if len >= 16 {
                let mut hdr = [0u8; 16];
                self.memory.read(addr, &mut hdr);
                let sr = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
                let ch = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
                if is_valid_sample_rate(sr) && is_valid_channel_count(ch) {
                    size = u32::try_from(work_buffer_size_ex(sr, ch, true))
                        .unwrap_or(0x1_0000)
                        .max(0x1_0000);
                }
            }
        }
        ServiceReply::ok(size.to_le_bytes().to_vec())
    }
}

impl IpcService for HardwareOpusDecoderManagerV2 {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0: GetWorkBufferSize(in buf[0x120], bool) -> u32 size.
            0 => self.work_buffer_size_v2(ctx),
            // 1: GetWorkBufferSizeForAudio(u32 max_channels_or_flags, bool) -> u32 size.
            1 => ServiceReply::ok(0x1_0000u32.to_le_bytes().to_vec()),
            // 2 / 3 / 4: OpenHardwareOpusDecoderV2 -> HardwareOpusDecoder.
            2..=4 => {
                let (sr, ch) = read_parameter(ctx.input)
                    .filter(|&(s, c)| is_valid_sample_rate(s) && is_valid_channel_count(c))
                    .unwrap_or((48_000, 2));
                match OpusDecoder::new(sr, ch) {
                    Ok(decoder) => {
                        self.pending.push(Box::new(HardwareOpusDecoder::new(
                            DecoderKind::Single(decoder),
                            Arc::clone(&self.memory),
                        )));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(codec_result(e)),
                }
            }
            // 10 / 11: OpenHardwareOpusDecoderAsyncSession(config[128/136], 2 tmem copy handles)
            // -> (u32 session_id, copy_handle Event, sub-object HardwareOpusDecoderV2Session).
            10 | 11 => {
                let event = ServiceEvent::new();
                self.pending_events.push(event.clone());
                self.pending
                    .push(Box::new(HardwareOpusDecoderV2Session::new(
                        Arc::clone(&self.memory),
                        event,
                    )));
                ServiceReply::ok(1u32.to_le_bytes().to_vec())
            }
            _ => {
                tracing::warn!(
                    cmd = ctx.command_id,
                    input_len = ctx.input.len(),
                    input = ?&ctx.input[..ctx.input.len().min(32)],
                    "unimplemented hwopus manager V2 command"
                );
                ServiceReply::err(UNKNOWN_COMMAND)
            }
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Switch 2 (`hwopus` V2 cmd `10`/`11`) async hardware Opus decoder session.
pub struct HardwareOpusDecoderV2Session {
    memory: Arc<dyn AudioMemoryManager>,
    completion_event: ServiceEvent,
}

impl HardwareOpusDecoderV2Session {
    fn new(memory: Arc<dyn AudioMemoryManager>, completion_event: ServiceEvent) -> Self {
        Self {
            memory,
            completion_event,
        }
    }
}

impl IpcService for HardwareOpusDecoderV2Session {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let _ = &self.memory;
        match ctx.command_id {
            // 0: InitializeDecoder(u32 slot_id, in buf[0x120] params).
            // 1: FinalizeDecoder(u32 slot_id).
            0 | 1 => ServiceReply::ok(vec![]),
            // 10: SubmitRequests(in buf[N * 16] descriptors).
            10 => {
                self.completion_event.signal();
                ServiceReply::ok(vec![])
            }
            _ => {
                tracing::warn!(
                    cmd = ctx.command_id,
                    input_len = ctx.input.len(),
                    input = ?&ctx.input[..ctx.input.len().min(32)],
                    "unimplemented hwopus V2 session command"
                );
                ServiceReply::err(UNKNOWN_COMMAND)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HardwareOpusDecoderManager;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage, HipcStaticDescriptor};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use ryujinx_audio::codec::{
        OpusPacketHeader, work_buffer_size, work_buffer_size_multistream,
        work_buffer_size_multistream_ex,
    };
    use ryujinx_audio::integration::AudioMemoryManager;
    use std::sync::Arc;

    struct FlatMemory(Mutex<Vec<u8>>);
    impl AudioMemoryManager for FlatMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let start = usize::try_from(address).unwrap();
            data.copy_from_slice(&self.0.lock()[start..start + data.len()]);
        }
        fn write(&self, address: u64, data: &[u8]) {
            let start = usize::try_from(address).unwrap();
            self.0.lock()[start..start + data.len()].copy_from_slice(data);
        }
    }

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn buf(address: u64, size: u64) -> HipcBufferDescriptor {
        HipcBufferDescriptor {
            address,
            size,
            mode: 0,
        }
    }

    fn parameter(sample_rate: u32, channels: u32) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&sample_rate.to_le_bytes());
        p.extend_from_slice(&channels.to_le_bytes());
        p
    }

    fn out_result(reply: &[u8]) -> u32 {
        CmifOutHeader::parse(&HipcMessage::parse(reply).unwrap().raw_data)
            .unwrap()
            .result
    }

    fn out_u32_at(reply: &[u8], index: usize) -> u32 {
        let raw = HipcMessage::parse(reply).unwrap().raw_data;
        let start = 16 + index * 4;
        u32::from_le_bytes(raw[start..start + 4].try_into().unwrap())
    }

    /// E2E: a guest opens `hwopus`, sizes the work buffer, opens a decoder, and
    /// decodes a real Opus packet to PCM -- all over the full sm -> service ->
    /// sub-object IPC path.
    /// E2E: a guest opens a multi-stream decoder (parameter via pointer buffer),
    /// sizes its work buffer, and decodes a real multi-stream Opus packet.
    #[test]
    fn guest_decodes_a_multistream_opus_packet_over_ipc() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let mut server = ServerManager::new();
        server.register_service(
            "hwopus",
            Box::new(HardwareOpusDecoderManager::new(Arc::clone(&memory))),
        );
        let get = req(1, &service_name("hwopus").to_le_bytes());
        let hwopus = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // Param: 48 kHz, 2 channels, 1 stream, 1 coupled, mapping [0, 1].
        let mut param = vec![0u8; 0x110];
        param[0..4].copy_from_slice(&48000u32.to_le_bytes());
        param[4..8].copy_from_slice(&2u32.to_le_bytes());
        param[8..12].copy_from_slice(&1u32.to_le_bytes());
        param[12..16].copy_from_slice(&1u32.to_le_bytes());
        param[17] = 1; // channel mapping [0, 1]
        memory.write(0x2000, &param);

        let with_param = |cmd: u32| {
            HipcMessage {
                kind: 4,
                raw_data: cmif::build_request(cmd, &[]),
                send_statics: vec![HipcStaticDescriptor {
                    address: 0x2000,
                    size: 0x110,
                    index: 0,
                }],
                ..HipcMessage::default()
            }
            .encode()
        };

        // GetWorkBufferSizeForMultiStream -> the faithful size.
        let reply = server.process(hwopus, &with_param(3)).unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(
            out_u32_at(&reply, 0),
            u32::try_from(work_buffer_size_multistream(48000, 2, 1, 1)).unwrap()
        );

        // OpenHardwareOpusDecoderForMultiStream -> a decoder sub-object.
        let reply = server.process(hwopus, &with_param(2)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let decoder = HipcMessage::parse(&reply).unwrap().move_handles[0];

        // Encode and frame a real multi-stream packet (one stereo stream).
        let mapping = [0u8, 1u8];
        let mut encoder =
            opus::MSEncoder::new(48000, 1, 1, &mapping, opus::Application::Audio).unwrap();
        let pcm_in = vec![0i16; 960 * 2];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm_in, &mut packet).unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes());
        framed.extend_from_slice(&packet[..n]);
        memory.write(0x1000, &framed);

        // DecodeInterleavedForMultiStreamOld.
        let decode = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(2, &[]),
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0x4000, 960 * 2 * 2)],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(decoder, &decode).unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(out_u32_at(&reply, 1), 960); // samples
    }

    /// The `Ex` multi-stream path parses the 0x118 parameter (flags at 16,
    /// channel mapping at 24) and opens a working decoder.
    #[test]
    fn multistream_ex_open_and_size() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let mut server = ServerManager::new();
        server.register_service(
            "hwopus",
            Box::new(HardwareOpusDecoderManager::new(Arc::clone(&memory))),
        );
        let get = req(1, &service_name("hwopus").to_le_bytes());
        let hwopus = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // Ex param (0x118): 48 kHz, 2 ch, 1 stream, 1 coupled, LargeFrameSize flag,
        // mapping [0, 1] at offset 24.
        let mut param = vec![0u8; 0x118];
        param[0..4].copy_from_slice(&48000u32.to_le_bytes());
        param[4..8].copy_from_slice(&2u32.to_le_bytes());
        param[8..12].copy_from_slice(&1u32.to_le_bytes());
        param[12..16].copy_from_slice(&1u32.to_le_bytes());
        param[16..20].copy_from_slice(&1u32.to_le_bytes()); // flags: LargeFrameSize
        param[25] = 1; // channel mapping [0, 1] at offset 24
        memory.write(0x2000, &param);

        let with_param = |cmd: u32| {
            HipcMessage {
                kind: 4,
                raw_data: cmif::build_request(cmd, &[]),
                send_statics: vec![HipcStaticDescriptor {
                    address: 0x2000,
                    size: 0x118,
                    index: 0,
                }],
                ..HipcMessage::default()
            }
            .encode()
        };

        // GetWorkBufferSizeForMultiStreamEx -> the large-frame size.
        let reply = server.process(hwopus, &with_param(7)).unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(
            out_u32_at(&reply, 0),
            u32::try_from(work_buffer_size_multistream_ex(48000, 2, 1, 1, true)).unwrap()
        );

        // OpenHardwareOpusDecoderForMultiStreamEx -> a working decoder sub-object.
        let reply = server.process(hwopus, &with_param(6)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let decoder = HipcMessage::parse(&reply).unwrap().move_handles[0];

        let mapping = [0u8, 1u8];
        let mut encoder =
            opus::MSEncoder::new(48000, 1, 1, &mapping, opus::Application::Audio).unwrap();
        let pcm_in = vec![0i16; 960 * 2];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm_in, &mut packet).unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes());
        framed.extend_from_slice(&packet[..n]);
        memory.write(0x1000, &framed);

        let decode = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(2, &[]), // ForMultiStreamOld
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0x4000, 960 * 2 * 2)],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(decoder, &decode).unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(out_u32_at(&reply, 1), 960);
    }

    #[test]
    fn guest_decodes_an_opus_packet_over_ipc() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let mut server = ServerManager::new();
        server.register_service(
            "hwopus",
            Box::new(HardwareOpusDecoderManager::new(Arc::clone(&memory))),
        );

        let get = req(1, &service_name("hwopus").to_le_bytes());
        let hwopus = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // GetWorkBufferSize(48 kHz, stereo) -> the faithful size.
        let reply = server
            .process(hwopus, &req(1, &parameter(48000, 2)))
            .unwrap();
        assert_eq!(out_result(&reply), 0);
        assert_eq!(
            out_u32_at(&reply, 0),
            u32::try_from(work_buffer_size(48000, 2)).unwrap()
        );

        // A bad sample rate is rejected.
        let reply = server
            .process(hwopus, &req(1, &parameter(44100, 2)))
            .unwrap();
        assert_ne!(out_result(&reply), 0);

        // OpenHardwareOpusDecoder(48 kHz, stereo) -> a decoder sub-object.
        let mut open_args = parameter(48000, 2);
        open_args.extend_from_slice(&0x4000u32.to_le_bytes()); // workBufferSize (ignored)
        let reply = server.process(hwopus, &req(0, &open_args)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let decoder = HipcMessage::parse(&reply).unwrap().move_handles[0];

        // Encode a 960-sample stereo frame and frame it with the hwopus header.
        let mut encoder =
            opus::Encoder::new(48000, opus::Channels::Stereo, opus::Application::Audio).unwrap();
        let pcm_in = vec![0i16; 960 * 2];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm_in, &mut packet).unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes());
        framed.extend_from_slice(&packet[..n]);

        memory.write(0x1000, &framed);
        let decode = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(0, &[]), // DecodeInterleavedOld
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0x4000, 960 * 2 * 2)],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(decoder, &decode).unwrap();
        assert_eq!(out_result(&reply), 0);
        // Reply: [consumed: u32][samples: u32].
        assert_eq!(
            usize::try_from(out_u32_at(&reply, 0)).unwrap(),
            OpusPacketHeader::SIZE + n
        );
        assert_eq!(out_u32_at(&reply, 1), 960);

        // DecodeInterleaved (cmd 8, with perf): CMIF sorts out args by ascending
        // alignment -> [consumed: u32 @ 0][samples: u32 @ 4][timeTaken: u64 @ 8].
        let decode_perf = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(8, &[0]), // reset = false
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0x4000, 960 * 2 * 2)],
            ..HipcMessage::default()
        }
        .encode();
        let reply_perf = server.process(decoder, &decode_perf).unwrap();
        assert_eq!(out_result(&reply_perf), 0);
        assert_eq!(
            usize::try_from(out_u32_at(&reply_perf, 0)).unwrap(),
            OpusPacketHeader::SIZE + n
        );
        assert_eq!(out_u32_at(&reply_perf, 1), 960);
        assert_eq!(out_u32_at(&reply_perf, 2), 0);
        assert_eq!(out_u32_at(&reply_perf, 3), 0);
    }
}
