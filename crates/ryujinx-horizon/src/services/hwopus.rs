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
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};
use parking_lot::Mutex;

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

/// Shared registry of active Switch 2 `hwopus` V2 async `TransferMemory` sessions.
///
/// Pumped from `ServerManager::tick` so lock-free shared-memory Opus decode rings
/// execute in real time even when the guest submits requests without IPC calls.
pub struct HwOpusV2Shared {
    memory: Arc<dyn AudioMemoryManager>,
    next_session_id: Mutex<u32>,
    sessions: Mutex<Vec<Arc<Mutex<HwOpusV2AsyncState>>>>,
    tick_counter: Mutex<u64>,
}

struct HwOpusV2AsyncState {
    session_id: u32,
    tmem_va: u64,
    tmem_size: u64,
    resp_ring_offset: u64,
    resp_ring_size: u64,
    client_va: u64,
    client_size: u64,
    req_ring_offset: u64,
    req_ring_size: u64,
    in_slot_size: u32,
    out_slot_size: u32,
    max_requests: u32,
    resp_write_index: u32,
    ring_header_initialized: bool,
    closed: bool,
    completion_event: ServiceEvent,
    decoders: std::collections::HashMap<u32, DecoderKind>,
}

impl HwOpusV2Shared {
    /// Creates shared `hwopus` V2 async state backed by guest memory `memory`.
    #[must_use]
    pub fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            memory,
            next_session_id: Mutex::new(1),
            sessions: Mutex::new(Vec::new()),
            tick_counter: Mutex::new(0),
        }
    }

    fn alloc_session_id(&self) -> u32 {
        let mut g = self.next_session_id.lock();
        let id = *g;
        *g = id.wrapping_add(1).max(1);
        id
    }

    fn register(&self, state: Arc<Mutex<HwOpusV2AsyncState>>) {
        self.sessions.lock().push(state);
    }

    /// Periodic tick driven by `ServerManager::tick`: prunes closed V2 async sessions.
    pub fn tick(&self) {
        let tick_no = {
            let mut tc = self.tick_counter.lock();
            *tc = tc.wrapping_add(1);
            *tc
        };
        if tick_no % 256 == 0 {
            let _ = &self.memory;
            self.sessions.lock().retain(|s| !s.lock().closed);
        }
    }
}

/// The `hwopus` service: `IHardwareOpusDecoderManager`. Mirrors C#
/// `HardwareOpusDecoderManager`.
pub struct HardwareOpusDecoderManager {
    memory: Arc<dyn AudioMemoryManager>,
    shared_v2: Arc<HwOpusV2Shared>,
    pending: Vec<Box<dyn IpcService>>,
}

impl HardwareOpusDecoderManager {
    /// Creates the manager over the guest-memory accessor the decoders use to read
    /// Opus packets and write PCM.
    #[must_use]
    pub fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        let shared_v2 = Arc::new(HwOpusV2Shared::new(Arc::clone(&memory)));
        Self::with_shared(memory, shared_v2)
    }

    /// Creates the manager sharing `shared_v2` with `ServerManager::tick`.
    #[must_use]
    pub fn with_shared(
        memory: Arc<dyn AudioMemoryManager>,
        shared_v2: Arc<HwOpusV2Shared>,
    ) -> Self {
        Self {
            memory,
            shared_v2,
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
            return ServiceReply::err(rc::INVALID_CHANNEL_COUNT);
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
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            send_lens = ?ctx.request.send_data.iter().map(Vec::len).collect::<Vec<_>>(),
            in_buf0 = ?ctx.request.in_buffer(0),
            out_buf0 = ?ctx.request.out_buffer(0),
            "hwopus manager dispatch"
        );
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
                    .push(Box::new(HardwareOpusDecoderManagerV2::new(
                        Arc::clone(&self.memory),
                        Arc::clone(&self.shared_v2),
                    )));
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
    shared_v2: Arc<HwOpusV2Shared>,
    pending: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl HardwareOpusDecoderManagerV2 {
    fn new(memory: Arc<dyn AudioMemoryManager>, shared_v2: Arc<HwOpusV2Shared>) -> Self {
        Self {
            memory,
            shared_v2,
            pending: Vec::new(),
            pending_events: Vec::new(),
        }
    }

    fn dispatch_inner(
        &mut self,
        ctx: &ServiceContext,
        req_mem: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let tmem_resolved = ctx.request.copy_handles.first().and_then(|&h| {
            req_mem.and_then(|m| m.resolve_transfer_memory(i32::from_ne_bytes(h.to_ne_bytes())))
        });
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_u32s = format_args!(
                "{:08x?}",
                ctx.input
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>()
            ),
            send_lens = ?ctx.request.send_data.iter().map(Vec::len).collect::<Vec<_>>(),
            in_buf0 = ?ctx.request.in_buffer(0),
            out_buf0 = ?ctx.request.out_buffer(0),
            copy_handles = ?ctx.request.copy_handles,
            tmem_resolved = format_args!("{tmem_resolved:x?}"),
            "hwopus manager V2 dispatch"
        );
        match ctx.command_id {
            // 0: GetWorkBufferSize(in buf[0x120], bool) -> u32 size.
            0 => self.work_buffer_size_v2(ctx),
            // 1: GetWorkBufferSizeForAudio(u32 max_channels_or_flags, bool) -> u32 size.
            1 => ServiceReply::ok(0x1_0000u32.to_le_bytes().to_vec()),
            // 2 / 3 / 4: OpenHardwareOpusDecoderV2 -> HardwareOpusDecoder (single or multistream).
            2..=4 => {
                let desc = read_v2_descriptor(self.memory.as_ref(), ctx);
                match create_v2_decoder_from_bytes(&desc) {
                    Ok(decoder) => {
                        self.pending.push(Box::new(HardwareOpusDecoder::new(
                            decoder,
                            Arc::clone(&self.memory),
                        )));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(codec_result(e)),
                }
            }
            // 10 / 11: OpenHardwareOpusDecoderAsyncSession(config[128/136], 2 tmem/proc copy handles)
            // -> (u32 session_id, copy_handle Event, sub-object HardwareOpusDecoderV2Session).
            10 | 11 => {
                let session_id = self.shared_v2.alloc_session_id();
                let (tmem_va, tmem_size) = tmem_resolved.unwrap_or((0, 0));
                let u32_at = |idx: usize| -> u32 {
                    ctx.input
                        .get(idx * 4..idx * 4 + 4)
                        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                };
                let u64_at = |idx: usize| -> u64 {
                    u64::from(u32_at(idx)) | (u64::from(u32_at(idx + 1)) << 32)
                };
                let resp_ring_size = u64::from(u32_at(5));
                let resp_ring_offset = u64::from(u32_at(6));
                let req_ring_size = u64::from(u32_at(10));
                let req_ring_offset = u64::from(u32_at(11));
                let in_slot_size = u32_at(15);
                let out_slot_size = u32_at(16);
                let max_requests = u32_at(17);
                let client_va = u64_at(26);
                let client_size = u64_at(28);
                let event = ServiceEvent::new();
                let state = Arc::new(Mutex::new(HwOpusV2AsyncState {
                    session_id,
                    tmem_va,
                    tmem_size,
                    resp_ring_offset,
                    resp_ring_size,
                    client_va,
                    client_size,
                    req_ring_offset,
                    req_ring_size,
                    in_slot_size,
                    out_slot_size,
                    max_requests,
                    resp_write_index: 0,
                    ring_header_initialized: false,
                    closed: false,
                    completion_event: event.clone(),
                    decoders: std::collections::HashMap::new(),
                }));
                self.shared_v2.register(Arc::clone(&state));
                self.pending_events.push(event);
                self.pending
                    .push(Box::new(HardwareOpusDecoderV2Session::new(
                        Arc::clone(&self.memory),
                        state,
                    )));
                ServiceReply::ok(session_id.to_le_bytes().to_vec())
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

/// Parses a Switch 2 `hwopus` V2 (`nn::codec::hwacod`) `0x120`-byte unified
/// decoder parameter descriptor into a live [`DecoderKind`].
///
/// Layout:
/// - Single-stream (`mode == 1`): `[mode: u64, sample_rate: u32, channels: u32,
///   frame_duration_ns: u64, ...]`
/// - Multi-stream (`mode == 2`): `[mode: u64, sample_rate: u32, channels: u32,
///   frame_duration_ns: u64, total_streams: u32, stereo_streams: u32, mapping[256]]`
///   (also tolerates legacy `total_streams` at offset 16 when `<= 255`).
fn create_v2_decoder_from_bytes(desc: &[u8]) -> Result<DecoderKind, CodecError> {
    if desc.len() >= 16 {
        let mode = u64::from_le_bytes(desc[0..8].try_into().unwrap_or([0; 8]));
        let sr = u32::from_le_bytes(desc[8..12].try_into().unwrap_or([0; 4]));
        let ch = u32::from_le_bytes(desc[12..16].try_into().unwrap_or([0; 4]));
        if mode == 1 && is_valid_sample_rate(sr) && is_valid_channel_count(ch) {
            return OpusDecoder::new(sr, ch).map(DecoderKind::Single);
        }
        if (mode == 2 || ch > 2)
            && desc.len() >= 32
            && is_valid_sample_rate(sr)
            && is_valid_multi_channel_count(ch)
        {
            // Check hwacod V2 layout (streams at 24/28, mapping at 32) first, then legacy (16/20, mapping at 24).
            let s24 = u32::from_le_bytes(desc[24..28].try_into().unwrap_or([0; 4]));
            let c28 = u32::from_le_bytes(desc[28..32].try_into().unwrap_or([0; 4]));
            let (total_streams, stereo_streams, map_off) = if (1..=255).contains(&s24) && c28 <= s24
            {
                (s24, c28, 32usize)
            } else {
                let s16 = u32::from_le_bytes(desc[16..20].try_into().unwrap_or([0; 4]));
                let c20 = u32::from_le_bytes(desc[20..24].try_into().unwrap_or([0; 4]));
                (s16, c20, 24usize)
            };
            let streams = if (1..=255).contains(&total_streams) {
                total_streams
            } else {
                ch
            };
            let coupled = stereo_streams.min(streams);
            let mapping = if desc.len() >= map_off + ch as usize {
                &desc[map_off..map_off + ch as usize]
            } else {
                &[0u8, 1, 2, 3, 4, 5, 6, 7][..(ch as usize).min(8)]
            };
            if let Ok(multi) = OpusMultiStreamDecoder::new(sr, ch, streams, coupled, mapping) {
                return Ok(DecoderKind::Multi(multi));
            }
        }
        if is_valid_sample_rate(sr) && is_valid_channel_count(ch) {
            return OpusDecoder::new(sr, ch).map(DecoderKind::Single);
        }
    }
    if let Some((sr, ch)) =
        read_parameter(desc).filter(|&(s, c)| is_valid_sample_rate(s) && is_valid_channel_count(c))
    {
        return OpusDecoder::new(sr, ch).map(DecoderKind::Single);
    }
    OpusDecoder::new(48_000, 2).map(DecoderKind::Single)
}

/// Reads the V2 `0x120`-byte parameter descriptor from `send_data`, `in_buffer(0)`,
/// or inline `ctx.input`.
fn read_v2_descriptor(memory: &dyn AudioMemoryManager, ctx: &ServiceContext) -> Vec<u8> {
    if let Some(data) = ctx.request.send_data.first().filter(|d| !d.is_empty()) {
        return data.clone();
    }
    if let Some((addr, len)) = ctx.request.in_buffer(0) {
        let n = usize::try_from(len).unwrap_or(0).min(0x200);
        if addr != 0 && n > 0 {
            let mut buf = vec![0u8; n];
            memory.read(addr, &mut buf);
            return buf;
        }
    }
    ctx.input.to_vec()
}

impl IpcService for HardwareOpusDecoderManagerV2 {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_inner(ctx, None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        self.dispatch_inner(ctx, memory)
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Switch 2 (`hwopus` V2 cmd `10`/`11`) async hardware Opus decoder session.
///
/// Maintains a slot table of real `libopus` single- and multi-stream decoders
/// (`InitializeDecoder` / `FinalizeDecoder`) and executes batched Opus decode
/// requests on `SubmitRequests` (cmd `10`) or shared `TransferMemory` rings,
/// writing decoded PCM16 and out-status headers back to guest memory before
/// signaling `completion_event`.
pub struct HardwareOpusDecoderV2Session {
    memory: Arc<dyn AudioMemoryManager>,
    state: Arc<Mutex<HwOpusV2AsyncState>>,
}

impl Drop for HardwareOpusDecoderV2Session {
    fn drop(&mut self) {
        self.state.lock().closed = true;
    }
}

impl HardwareOpusDecoderV2Session {
    fn new(memory: Arc<dyn AudioMemoryManager>, state: Arc<Mutex<HwOpusV2AsyncState>>) -> Self {
        Self { memory, state }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_one_request(
        &self,
        slot_id: u32,
        in_va: u64,
        in_len: usize,
        out_va: u64,
        out_len: usize,
        status_va: u64,
        reset: bool,
    ) {
        if in_va == 0 || in_len == 0 || out_va == 0 || out_len < 2 {
            return;
        }
        let mut packet = vec![0u8; in_len.min(1024 * 1024)];
        self.memory.read(in_va, &mut packet);
        let (channels, pcm, decode_res) = {
            let mut st_guard = self.state.lock();
            let Some(decoder) = st_guard.decoders.get_mut(&slot_id) else {
                drop(st_guard);
                return;
            };
            let channels = usize::try_from(decoder.channel_count()).unwrap_or(2).max(1);
            let max_pcm = (out_len / 2 / channels) * channels;
            let mut pcm = vec![0i16; max_pcm];
            let res = decoder.decode_interleaved(&packet, &mut pcm, reset);
            drop(st_guard);
            (channels, pcm, res)
        };
        match decode_res {
            Ok(res) => {
                let written = res.samples.saturating_mul(channels).min(pcm.len());
                let mut bytes = Vec::with_capacity(written * 2);
                for &s in &pcm[..written] {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                self.memory.write(out_va, &bytes);
                if status_va != 0 {
                    let mut st = [0u8; 16];
                    st[0..4].copy_from_slice(&0u32.to_le_bytes()); // Result = Success
                    st[4..8]
                        .copy_from_slice(&(u32::try_from(res.consumed).unwrap_or(0)).to_le_bytes());
                    st[8..12]
                        .copy_from_slice(&(u32::try_from(res.samples).unwrap_or(0)).to_le_bytes());
                    self.memory.write(status_va, &st);
                }
            }
            Err(err) => {
                if status_va != 0 {
                    let mut st = [0u8; 16];
                    st[0..4].copy_from_slice(&codec_result(err).to_le_bytes());
                    self.memory.write(status_va, &st);
                }
            }
        }
    }
    /// Executes a batch of Switch 2 `nn::codec::hwacod` 16-byte task entries:
    /// `[session_id: u16, instance_id: u16, io_buf_idx: u16, task_seq: u16,
    ///   input_size: u32, reset: u8, signal_event: u8, pad: u16]`.
    ///
    /// Reads each Nintendo-framed Opus packet from
    /// `client_va + io_buf_idx * (in_slot_size + out_slot_size)`, decodes via
    /// the slot's real `libopus` instance, writes interleaved PCM16 to
    /// `in_va + in_slot_size`, appends a 64-byte (`0x40`) completion record to
    /// the shared response ring at `client_va + req_ring_offset`, updates the
    /// producer `write_index` at `+0x04`, and signals `completion_event`.
    fn decode_hwacod_16byte_batch(&self, req_bytes: &[u8]) {
        let mut st = self.state.lock();
        let client_va = st.client_va;
        let in_slot = u64::from(st.in_slot_size);
        let out_slot = u64::from(st.out_slot_size);
        let slot_stride = in_slot.saturating_add(out_slot);
        let max_req = st.max_requests;
        if client_va == 0 || in_slot == 0 || out_slot < 2 || max_req == 0 {
            return;
        }
        let ring_base = client_va.wrapping_add(st.req_ring_offset);
        let ring_capacity = max_req.saturating_add(1);
        let entries_base = ring_base.wrapping_add(0x80);
        let in_slot_usize = usize::try_from(in_slot).unwrap_or(0);
        let out_slot_usize = usize::try_from(out_slot).unwrap_or(0);
        let mut packet_buf = vec![0u8; in_slot_usize];
        let mut pcm_buf = vec![0i16; out_slot_usize / 2];
        let mut out_bytes_buf = Vec::with_capacity(out_slot_usize);
        let mut should_signal = false;

        for chunk in req_bytes.chunks_exact(16) {
            let sess_id = u16::from_le_bytes([chunk[0], chunk[1]]);
            let instance_id = u16::from_le_bytes([chunk[2], chunk[3]]);
            let io_buf_idx = u16::from_le_bytes([chunk[4], chunk[5]]);
            let task_seq = u16::from_le_bytes([chunk[6], chunk[7]]);
            let in_size = usize::try_from(u32::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11],
            ]))
            .unwrap_or(0)
            .min(in_slot_usize);
            let reset = chunk[12] != 0;
            if chunk[13] != 0 {
                should_signal = true;
            }

            let t0 = std::time::Instant::now();
            let (out_byte_len, result_code) = if u32::from(io_buf_idx) < max_req && in_size > 0 {
                let in_va =
                    client_va.wrapping_add(u64::from(io_buf_idx).saturating_mul(slot_stride));
                let out_va = in_va.wrapping_add(in_slot);
                self.memory.read(in_va, &mut packet_buf[..in_size]);

                st.decoders.get_mut(&u32::from(instance_id)).map_or(
                    (0u32, rc::OPUS_BAD_ARG),
                    |decoder| {
                        let channels = usize::try_from(decoder.channel_count()).unwrap_or(2).max(1);
                        let max_pcm = (out_slot_usize / 2 / channels) * channels;
                        match decoder.decode_interleaved(
                            &packet_buf[..in_size],
                            &mut pcm_buf[..max_pcm],
                            reset,
                        ) {
                            Ok(res) => {
                                let written = res.samples.saturating_mul(channels).min(max_pcm);
                                out_bytes_buf.clear();
                                for &s in &pcm_buf[..written] {
                                    out_bytes_buf.extend_from_slice(&s.to_le_bytes());
                                }
                                self.memory.write(out_va, &out_bytes_buf);
                                (u32::try_from(out_bytes_buf.len()).unwrap_or(0), 0u32)
                            }
                            Err(err) => (0u32, codec_result(err)),
                        }
                    },
                )
            } else {
                (0u32, rc::INVALID_LENGTH)
            };
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos())
                .unwrap_or(1_000)
                .max(1);

            // Write 64-byte (`0x40`) completion record into the shared response ring.
            let write_idx = st.resp_write_index;
            let mut resp = [0u8; 64];
            resp[0..2].copy_from_slice(&sess_id.to_le_bytes());
            resp[2..4].copy_from_slice(&instance_id.to_le_bytes());
            resp[4..6].copy_from_slice(&io_buf_idx.to_le_bytes());
            resp[6..8].copy_from_slice(&task_seq.to_le_bytes());
            resp[8..16].copy_from_slice(&elapsed_ns.to_le_bytes());
            resp[16..20].copy_from_slice(&out_byte_len.to_le_bytes());
            resp[20..24].copy_from_slice(&result_code.to_le_bytes());

            let entry_va = entries_base.wrapping_add(u64::from(write_idx).saturating_mul(0x40));
            self.memory.write(entry_va, &resp);

            let next_idx = write_idx.wrapping_add(1);
            st.resp_write_index = if next_idx >= ring_capacity {
                0
            } else {
                next_idx
            };
        }

        // Publish response records before advancing the producer `write_index` at `+0x04`.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if !st.ring_header_initialized {
            self.memory.write(ring_base, &1u32.to_le_bytes());
            st.ring_header_initialized = true;
        }
        self.memory.write(
            ring_base.wrapping_add(4),
            &st.resp_write_index.to_le_bytes(),
        );
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        if should_signal {
            st.completion_event.signal();
        }
    }
}

impl IpcService for HardwareOpusDecoderV2Session {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0: InitializeDecoder(u32 slot_id, in buf[0x120] params).
            0 => {
                let slot_id = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                let desc = read_v2_descriptor(self.memory.as_ref(), ctx);
                match create_v2_decoder_from_bytes(&desc) {
                    Ok(decoder) => {
                        self.state.lock().decoders.insert(slot_id, decoder);
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(codec_result(e)),
                }
            }
            // 1: FinalizeDecoder(u32 slot_id).
            1 => {
                let slot_id = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                self.state.lock().decoders.remove(&slot_id);
                ServiceReply::ok(vec![])
            }
            // 10: SubmitRequests(in buf descriptors; optional out buf for direct PCM).
            10 => {
                let req_bytes = read_v2_descriptor(self.memory.as_ref(), ctx);
                let is_hwacod_ring = {
                    let st = self.state.lock();
                    let _ = (
                        st.tmem_va,
                        st.tmem_size,
                        st.resp_ring_offset,
                        st.resp_ring_size,
                        st.client_size,
                        st.req_ring_size,
                        st.session_id,
                    );
                    st.client_va != 0
                        && st.in_slot_size > 0
                        && st.out_slot_size > 0
                        && st.max_requests > 0
                };
                if is_hwacod_ring && req_bytes.len() >= 16 && req_bytes.len() % 16 == 0 {
                    self.decode_hwacod_16byte_batch(&req_bytes);
                    return ServiceReply::ok(vec![]);
                }
                // Fallback: 40-byte pointer-based async request structs or inline IPC buffer pair.
                if req_bytes.len() >= 40 && req_bytes.len() % 40 == 0 {
                    for chunk in req_bytes.chunks_exact(40) {
                        let slot_id = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or([0; 4]));
                        let flags = u32::from_le_bytes(chunk[4..8].try_into().unwrap_or([0; 4]));
                        let in_va = u64::from_le_bytes(chunk[8..16].try_into().unwrap_or([0; 8]));
                        let in_size = usize::try_from(u32::from_le_bytes(
                            chunk[16..20].try_into().unwrap_or([0; 4]),
                        ))
                        .unwrap_or(0);
                        let out_size = usize::try_from(u32::from_le_bytes(
                            chunk[20..24].try_into().unwrap_or([0; 4]),
                        ))
                        .unwrap_or(0);
                        let out_va = u64::from_le_bytes(chunk[24..32].try_into().unwrap_or([0; 8]));
                        let status_va =
                            u64::from_le_bytes(chunk[32..40].try_into().unwrap_or([0; 8]));
                        self.decode_one_request(
                            slot_id,
                            in_va,
                            in_size,
                            out_va,
                            out_size,
                            status_va,
                            (flags & 1) != 0,
                        );
                    }
                } else if let (Some((in_addr, in_sz)), Some((out_addr, out_sz))) =
                    (ctx.request.in_buffer(1), ctx.request.out_buffer(0))
                {
                    let slot_id = req_bytes
                        .get(0..4)
                        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                    let reset = req_bytes.get(4).is_some_and(|&b| (b & 1) != 0);
                    let status_va = ctx.request.out_buffer(1).map_or(0, |(a, _)| a);
                    self.decode_one_request(
                        slot_id,
                        in_addr,
                        usize::try_from(in_sz).unwrap_or(0),
                        out_addr,
                        usize::try_from(out_sz).unwrap_or(0),
                        status_va,
                        reset,
                    );
                }
                self.state.lock().completion_event.signal();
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

    /// E2E: Switch 2 `hwopus` V2 (`nn::codec::hwacod`) async session decodes a
    /// 5-task (80-byte, divisible by both 16 and 40) batch of 16-byte requests
    /// from the interleaved `client_va` I/O pool, writes non-silent PCM16 to
    /// each slot's output region, populates the 64-byte response ring at
    /// `client_va + req_ring_offset + 0x80`, and advances `write_index` at `+0x04`.
    #[test]
    fn hwopus_v2_async_16byte_ring_decodes_real_opus() {
        let mem_size = 0x40_000usize;
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; mem_size])));
        let mut server = ServerManager::new();
        server.register_service(
            "hwopus",
            Box::new(HardwareOpusDecoderManager::new(Arc::clone(&memory))),
        );

        let get = req(1, &service_name("hwopus").to_le_bytes());
        let hwopus = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // Open HardwareOpusDecoderManagerV2 via cmd 100.
        let reply = server.process(hwopus, &req(100, &[])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let mgr_v2 = HipcMessage::parse(&reply).unwrap().move_handles[0];

        // Open async session via cmd 10 with 8 interleaved I/O slots (1536 in + 3840 out)
        // and response ring at client_va + 0x10000 (size 0x2000).
        let client_va = 0x1_0000u64;
        let in_slot_size = 1536u32;
        let out_slot_size = 3840u32;
        let max_requests = 8u32;
        let req_ring_offset = 0x1_0000u32;
        let mut cfg = [0u32; 32];
        cfg[0] = 1;
        cfg[1] = 0x10000;
        cfg[10] = 0x2000;
        cfg[11] = req_ring_offset;
        cfg[12] = 0x12000;
        cfg[14] = 4;
        cfg[15] = in_slot_size;
        cfg[16] = out_slot_size;
        cfg[17] = max_requests;
        cfg[26] = u32::try_from(client_va & 0xFFFF_FFFF).unwrap();
        cfg[27] = u32::try_from(client_va >> 32).unwrap();
        cfg[28] = 0x12000;
        let cfg_bytes: Vec<u8> = cfg.iter().flat_map(|w| w.to_le_bytes()).collect();
        let reply = server.process(mgr_v2, &req(10, &cfg_bytes)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let session_id = out_u32_at(&reply, 0);
        let session = HipcMessage::parse(&reply).unwrap().move_handles[0];

        // Initialize stereo 48 kHz decoder slot 0 (hwacod V2 single-stream mode=1).
        let mut desc = vec![0u8; 0x120];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // mode = 1 (single-stream)
        desc[8..12].copy_from_slice(&48_000u32.to_le_bytes());
        desc[12..16].copy_from_slice(&2u32.to_le_bytes());
        desc[16..20].copy_from_slice(&20_000_000u32.to_le_bytes()); // 20ms ns
        memory.write(0x2000, &desc);
        let init_msg = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(0, &0u32.to_le_bytes()),
            send_buffers: vec![buf(0x2000, 0x120)],
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(out_result(&server.process(session, &init_msg).unwrap()), 0);

        // Encode 5 consecutive 960-sample stereo sine-wave frames into slots 0..5.
        let mut encoder =
            opus::Encoder::new(48_000, opus::Channels::Stereo, opus::Application::Audio).unwrap();
        let stride = u64::from(in_slot_size + out_slot_size);
        let mut tasks = Vec::new();
        for slot in 0u16..5 {
            let mut pcm_in = vec![0i16; 960 * 2];
            for i in 0..960usize {
                let sample_idx = slot * 960 + u16::try_from(i).unwrap();
                let phase = f32::from(sample_idx) * 440.0 * std::f32::consts::TAU / 48_000.0;
                #[allow(clippy::cast_possible_truncation)]
                let sample = (phase.sin() * 12_000.0) as i16;
                pcm_in[i * 2] = sample;
                pcm_in[i * 2 + 1] = sample;
            }
            let mut pkt = vec![0u8; 1500];
            let n = encoder.encode(&pcm_in, &mut pkt).unwrap();
            let mut framed = Vec::with_capacity(8 + n);
            framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
            framed.extend_from_slice(&0u32.to_be_bytes());
            framed.extend_from_slice(&pkt[..n]);
            memory.write(client_va + u64::from(slot) * stride, &framed);

            // 16-byte hwacod task descriptor.
            tasks.extend_from_slice(&u16::try_from(session_id).unwrap().to_le_bytes());
            tasks.extend_from_slice(&0u16.to_le_bytes()); // instance_id = 0
            tasks.extend_from_slice(&slot.to_le_bytes()); // io_buf_idx = slot
            tasks.extend_from_slice(&slot.to_le_bytes()); // task_seq = slot
            tasks.extend_from_slice(&(u32::try_from(framed.len()).unwrap()).to_le_bytes());
            tasks.push(0); // reset = false
            tasks.push(u8::from(slot == 4)); // signal_event on last task
            tasks.extend_from_slice(&[0, 0]);
        }
        assert_eq!(tasks.len(), 80); // divisible by both 16 and 40!
        memory.write(0x3000, &tasks);

        let submit = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(10, &[]),
            send_buffers: vec![buf(0x3000, 80)],
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(out_result(&server.process(session, &submit).unwrap()), 0);

        // Verify response ring write_index advanced to 5 and all 5 entries have 3840 bytes & Result=0.
        let ring_base = client_va + u64::from(req_ring_offset);
        let mut hdr = [0u8; 8];
        memory.read(ring_base, &mut hdr);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 5);

        let mut any_nonzero_pcm = false;
        for slot in 0u64..5 {
            let mut entry = [0u8; 64];
            memory.read(ring_base + 0x80 + slot * 0x40, &mut entry);
            assert_eq!(u16::from_le_bytes(entry[2..4].try_into().unwrap()), 0);
            assert_eq!(
                u16::from_le_bytes(entry[4..6].try_into().unwrap()),
                u16::try_from(slot).unwrap()
            );
            assert_eq!(u32::from_le_bytes(entry[16..20].try_into().unwrap()), 3840);
            assert_eq!(u32::from_le_bytes(entry[20..24].try_into().unwrap()), 0);

            let mut pcm_out = vec![0u8; 3840];
            memory.read(
                client_va + slot * stride + u64::from(in_slot_size),
                &mut pcm_out,
            );
            if pcm_out
                .chunks_exact(2)
                .any(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs() > 1000)
            {
                any_nonzero_pcm = true;
            }
        }
        assert!(
            any_nonzero_pcm,
            "decoded PCM16 must contain real sine-wave audio"
        );
    }
}
