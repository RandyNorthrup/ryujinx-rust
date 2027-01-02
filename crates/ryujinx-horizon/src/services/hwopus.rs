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

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use byteorder::{ByteOrder, LittleEndian};
use parking_lot::Mutex;
use ryujinx_audio::codec::{
    CodecError, DecodeResult, OpusDecoder, OpusMultiStreamDecoder, is_valid_channel_count,
    is_valid_multi_channel_count, is_valid_number_of_streams, is_valid_sample_rate,
    work_buffer_size, work_buffer_size_ex, work_buffer_size_multistream,
    work_buffer_size_multistream_ex,
};
use ryujinx_audio::integration::AudioMemoryManager;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// Maximum channel-mapping entries in a multi-stream parameter block.
const CHANNEL_MAPPING_SIZE: usize = 0x100;
/// Offset of the channel mapping in the base parameter (`...Internal`, 0x110).
const MULTISTREAM_MAPPING_OFFSET: usize = 16;
/// Offset of the channel mapping in the `Ex` parameter (`...InternalEx`, 0x118),
/// where a flags + reserved field precedes it.
const MULTISTREAM_MAPPING_OFFSET_EX: usize = 24;

/// Converts interleaved PCM16 samples into little-endian bytes inside a
/// persistent reusable scratch buffer (zero heap allocations after warmup).
///
/// Uses [`ByteOrder::write_i16_into`] (`LittleEndian`), which lowers to a bulk
/// copy on little-endian hosts without sample-by-sample pushing or `unsafe` code.
fn write_pcm_le<'a>(out_bytes_buf: &'a mut Vec<u8>, pcm: &[i16]) -> &'a [u8] {
    let byte_len = pcm.len().saturating_mul(2);
    if out_bytes_buf.len() < byte_len {
        out_bytes_buf.resize(byte_len, 0);
    }
    let dst = &mut out_bytes_buf[..byte_len];
    LittleEndian::write_i16_into(pcm, dst);
    dst
}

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
    packet_buf: Vec<u8>,
    pcm_buf: Vec<i16>,
    out_bytes_buf: Vec<u8>,
}

impl HardwareOpusDecoder {
    const fn new(decoder: DecoderKind, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            decoder,
            memory,
            packet_buf: Vec::new(),
            pcm_buf: Vec::new(),
            out_bytes_buf: Vec::new(),
        }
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
        let input: &[u8] =
            if let Some(data) = ctx.request.send_data.first().filter(|d| !d.is_empty()) {
                data.as_slice()
            } else {
                if self.packet_buf.len() < input_len {
                    self.packet_buf.resize(input_len, 0);
                }
                self.memory.read(in_addr, &mut self.packet_buf[..input_len]);
                &self.packet_buf[..input_len]
            };
        let pcm_len = output_len / 2;
        if self.pcm_buf.len() < pcm_len {
            self.pcm_buf.resize(pcm_len, 0);
        }

        match self
            .decoder
            .decode_interleaved(input, &mut self.pcm_buf[..pcm_len], reset)
        {
            Ok(result) => {
                let channels = usize::try_from(self.decoder.channel_count()).unwrap_or(0);
                let written = result.samples.saturating_mul(channels).min(pcm_len);
                let bytes = write_pcm_le(&mut self.out_bytes_buf, &self.pcm_buf[..written]);
                if out_addr != 0 {
                    self.memory.write(out_addr, bytes);
                }

                let consumed = u32::try_from(result.consumed).unwrap_or(0);
                let samples = u32::try_from(result.samples).unwrap_or(0);
                ServiceReply {
                    recv_data: if out_addr == 0 {
                        bytes.to_vec()
                    } else {
                        Vec::new()
                    },
                    ..decode_reply(consumed, samples, with_perf)
                }
            }
            Err(error) => ServiceReply::err(codec_result(error)),
        }
    }
}

/// Builds the `DecodeInterleaved` reply inline without heap allocation.
///
/// CMIF stable-sorts output arguments by ascending alignment
/// (`RawDataOffsetCalculator.CalculateCmif`), so
/// `(out int consumed, out long timeTaken, out int samples)` packs as
/// `[consumed: u32 @ 0][samples: u32 @ 4][timeTaken: u64 @ 8]` (16 bytes),
/// whereas the non-perf form is `[consumed: u32 @ 0][samples: u32 @ 4]` (8 bytes).
fn decode_reply(consumed: u32, samples: u32, with_perf: bool) -> ServiceReply {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&consumed.to_le_bytes());
    out[4..8].copy_from_slice(&samples.to_le_bytes());
    // out[8..16] = timeTaken (0).
    let len = if with_perf { 16 } else { 8 };
    ServiceReply::ok_inline(&out[..len])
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
            1 | 3 => ServiceReply::ok_empty(),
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
/// Pumped from `ServerManager::tick` to prune closed sessions without contending
/// on per-session decoder worker state.
pub struct HwOpusV2Shared {
    memory: Arc<dyn AudioMemoryManager>,
    next_session_id: AtomicU32,
    sessions: Mutex<Vec<Arc<AtomicBool>>>,
    tick_counter: AtomicU64,
}

struct HwOpusV2AsyncState {
    client_va: u64,
    req_ring_offset: u64,
    in_slot_size: u32,
    out_slot_size: u32,
    max_requests: u32,
    resp_write_index: u32,
    ring_header_initialized: bool,
    completion_event: ServiceEvent,
    decoders: HashMap<u32, DecoderKind>,
    failures: DecodeFailureLog,
}

/// Logs the first failed decode of each V2 decoder slot. A guest keeps
/// submitting to a broken stream every few milliseconds, so the rest stay quiet.
#[derive(Default)]
struct DecodeFailureLog(HashSet<u32>);

impl DecodeFailureLog {
    /// The number of slots tracked before going quiet.
    const CAPACITY: usize = 64;

    /// Logs the failure unless the slot already had one, and returns whether it
    /// did.
    fn report(
        &mut self,
        slot_id: u32,
        in_size: usize,
        out_size: usize,
        error: impl Display,
    ) -> bool {
        let first = self.0.len() < Self::CAPACITY && self.0.insert(slot_id);
        if first {
            tracing::warn!(
                slot_id,
                in_size,
                out_size,
                "hwopus V2 decode failed, further failures of this decoder are not logged: {error}"
            );
        }
        first
    }

    /// Lets a slot report again, once it holds a new decoder.
    fn reset(&mut self, slot_id: u32) {
        self.0.remove(&slot_id);
    }
}

impl HwOpusV2Shared {
    /// Creates shared `hwopus` V2 async state backed by guest memory `memory`.
    #[must_use]
    pub fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            memory,
            next_session_id: AtomicU32::new(1),
            sessions: Mutex::new(Vec::new()),
            tick_counter: AtomicU64::new(0),
        }
    }

    fn alloc_session_id(&self) -> u32 {
        self.next_session_id.fetch_add(1, Ordering::Relaxed).max(1)
    }

    fn register(&self, closed: Arc<AtomicBool>) {
        self.sessions.lock().push(closed);
    }

    /// Periodic tick driven by `ServerManager::tick`: prunes closed V2 async sessions.
    pub fn tick(&self) {
        let tick_no = self
            .tick_counter
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        if tick_no % 256 == 0 {
            let _ = &self.memory;
            self.sessions
                .lock()
                .retain(|closed| !closed.load(Ordering::Acquire));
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
            1 => ServiceReply::ok_u32(0x1_0000),
            // 2 / 3 / 4: OpenHardwareOpusDecoderV2 -> HardwareOpusDecoder (single or multistream).
            2..=4 => {
                let desc = read_v2_descriptor(self.memory.as_ref(), ctx, 0x200);
                match open_v2_decoder(&desc, None) {
                    Ok(decoder) => {
                        self.pending.push(Box::new(HardwareOpusDecoder::new(
                            decoder,
                            Arc::clone(&self.memory),
                        )));
                        ServiceReply::ok_empty()
                    }
                    Err(e) => ServiceReply::err(codec_result(e)),
                }
            }
            // 10 / 11: OpenHardwareOpusDecoderAsyncSession(config[128/136], 2 tmem/proc copy handles)
            // -> (u32 session_id, copy_handle Event, sub-object HardwareOpusDecoderV2Session).
            10 | 11 => {
                let session_id = self.shared_v2.alloc_session_id();
                let u32_at = |idx: usize| -> u32 {
                    ctx.input
                        .get(idx * 4..idx * 4 + 4)
                        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                };
                let u64_at = |idx: usize| -> u64 {
                    u64::from(u32_at(idx)) | (u64::from(u32_at(idx + 1)) << 32)
                };
                let req_ring_offset = u64::from(u32_at(11));
                let in_slot_size = u32_at(15);
                let out_slot_size = u32_at(16);
                let max_requests = u32_at(17);
                let client_va = u64_at(26);
                let is_hwacod_ring =
                    client_va != 0 && in_slot_size > 0 && out_slot_size >= 2 && max_requests > 0;
                let event = ServiceEvent::new();
                let closed = Arc::new(AtomicBool::new(false));
                let state = HwOpusV2AsyncState {
                    client_va,
                    req_ring_offset,
                    in_slot_size,
                    out_slot_size,
                    max_requests,
                    resp_write_index: 0,
                    ring_header_initialized: false,
                    completion_event: event.clone(),
                    decoders: HashMap::new(),
                    failures: DecodeFailureLog::default(),
                };
                self.shared_v2.register(Arc::clone(&closed));
                self.pending_events.push(event);
                self.pending
                    .push(Box::new(HardwareOpusDecoderV2Session::new(
                        Arc::clone(&self.memory),
                        state,
                        closed,
                        is_hwacod_ring,
                    )));
                ServiceReply::ok_u32(session_id)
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

/// Why a V2 decoder does not match what its descriptor asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
enum DescriptorProblem {
    /// The multi-stream decoder could not be opened.
    #[error("the multi-stream decoder could not be opened ({0}), using a single stream")]
    MultiStream(CodecError),
    /// The descriptor holds no usable sample rate and channel count.
    #[error("the descriptor is unreadable, assuming 48 kHz stereo")]
    Unreadable,
}

/// Opens the decoder a V2 descriptor asks for, logging one that cannot be opened
/// or had to be guessed. `slot_id` is the session slot it is meant for, if any.
fn open_v2_decoder(desc: &[u8], slot_id: Option<u32>) -> Result<DecoderKind, CodecError> {
    let warn = |problem: &dyn Display| {
        tracing::warn!(
            ?slot_id,
            desc_len = desc.len(),
            desc = format_args!("{:02x?}", &desc[..desc.len().min(32)]),
            "hwopus V2 decoder: {problem}"
        );
    };
    match create_v2_decoder_from_bytes(desc) {
        Ok((decoder, problem)) => {
            if let Some(problem) = problem {
                warn(&problem);
            }
            Ok(decoder)
        }
        Err(err) => {
            warn(&err);
            Err(err)
        }
    }
}

/// Parses a Switch 2 `hwopus` V2 (`nn::codec::hwacod`) `0x120`-byte unified
/// decoder parameter descriptor into a live [`DecoderKind`], and what was wrong
/// with the descriptor if the decoder is only a best guess.
///
/// Layout:
/// - Single-stream (`mode == 1`): `[mode: u64, sample_rate: u32, channels: u32,
///   frame_duration_ns: u64, ...]`
/// - Multi-stream (`mode == 2`): `[mode: u64, sample_rate: u32, channels: u32,
///   frame_duration_ns: u64, total_streams: u32, stereo_streams: u32, mapping[256]]`
///   (also tolerates legacy `total_streams` at offset 16 when `<= 255`).
fn create_v2_decoder_from_bytes(
    desc: &[u8],
) -> Result<(DecoderKind, Option<DescriptorProblem>), CodecError> {
    let single = |sr, ch, problem| {
        OpusDecoder::new(sr, ch).map(|decoder| (DecoderKind::Single(decoder), problem))
    };
    let mut problem = None;
    if desc.len() >= 16 {
        let mode = u64::from_le_bytes(desc[0..8].try_into().unwrap_or([0; 8]));
        let sr = u32::from_le_bytes(desc[8..12].try_into().unwrap_or([0; 4]));
        let ch = u32::from_le_bytes(desc[12..16].try_into().unwrap_or([0; 4]));
        if mode == 1 && is_valid_sample_rate(sr) && is_valid_channel_count(ch) {
            return single(sr, ch, None);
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
            match OpusMultiStreamDecoder::new(sr, ch, streams, coupled, mapping) {
                Ok(multi) => return Ok((DecoderKind::Multi(multi), None)),
                Err(err) => problem = Some(DescriptorProblem::MultiStream(err)),
            }
        }
        if is_valid_sample_rate(sr) && is_valid_channel_count(ch) {
            return single(sr, ch, problem);
        }
    }
    if let Some((sr, ch)) =
        read_parameter(desc).filter(|&(s, c)| is_valid_sample_rate(s) && is_valid_channel_count(c))
    {
        return single(sr, ch, problem);
    }
    single(48_000, 2, problem.or(Some(DescriptorProblem::Unreadable)))
}

/// Reads a V2 parameter descriptor or request buffer from `send_data` (zero-copy
/// borrow), `in_buffer(0)` (capped at `max_len`), or inline `ctx.input`.
fn read_v2_descriptor<'a>(
    memory: &dyn AudioMemoryManager,
    ctx: &ServiceContext<'a>,
    max_len: usize,
) -> Cow<'a, [u8]> {
    if let Some(data) = ctx.request.send_data.first().filter(|d| !d.is_empty()) {
        return Cow::Borrowed(data.as_slice());
    }
    if let Some((addr, len)) = ctx.request.in_buffer(0) {
        let n = usize::try_from(len).unwrap_or(0).min(max_len);
        if addr != 0 && n > 0 {
            let mut buf = vec![0u8; n];
            memory.read(addr, &mut buf);
            return Cow::Owned(buf);
        }
    }
    Cow::Borrowed(ctx.input)
}

/// Reported when a request names a slot that was never initialized, or was
/// already finalized.
const NO_DECODER: &str = "the slot has no decoder";

/// Persistent reusable scratch buffers owned by [`HardwareOpusDecoderV2Session`],
/// eliminating per-batch packet/PCM/LE-byte heap allocations on hot `SubmitRequests`.
struct HwOpusV2Scratch {
    packet_buf: Vec<u8>,
    pcm_buf: Vec<i16>,
    out_bytes: Vec<u8>,
}

impl HwOpusV2Scratch {
    const fn new() -> Self {
        Self {
            packet_buf: Vec::new(),
            pcm_buf: Vec::new(),
            out_bytes: Vec::new(),
        }
    }
}

/// Decodes one `hwacod` slot packet into PCM16 and writes little-endian PCM
/// bytes back to `out_va` using persistent scratch buffers.
#[allow(clippy::too_many_arguments)]
fn decode_hwacod_slot(
    memory: &dyn AudioMemoryManager,
    decoders: &mut HashMap<u32, DecoderKind>,
    failures: &mut DecodeFailureLog,
    scratch: &mut HwOpusV2Scratch,
    in_va: u64,
    out_va: u64,
    instance_id: u16,
    in_size: usize,
    pcm_cap: usize,
    reset: bool,
) -> (u32, u32) {
    let slot_id = u32::from(instance_id);
    memory.read(in_va, &mut scratch.packet_buf[..in_size]);
    let Some(decoder) = decoders.get_mut(&slot_id) else {
        failures.report(slot_id, in_size, pcm_cap * 2, NO_DECODER);
        return (0, rc::OPUS_BAD_ARG);
    };
    let channels = usize::try_from(decoder.channel_count()).unwrap_or(2).max(1);
    let max_pcm = (pcm_cap / channels) * channels;
    match decoder.decode_interleaved(
        &scratch.packet_buf[..in_size],
        &mut scratch.pcm_buf[..max_pcm],
        reset,
    ) {
        Ok(res) => {
            let written = res.samples.saturating_mul(channels).min(max_pcm);
            let out_bytes = write_pcm_le(&mut scratch.out_bytes, &scratch.pcm_buf[..written]);
            memory.write(out_va, out_bytes);
            (u32::try_from(out_bytes.len()).unwrap_or(0), 0)
        }
        Err(err) => {
            failures.report(slot_id, in_size, pcm_cap * 2, err);
            (0, codec_result(err))
        }
    }
}

/// Executes a batch of Switch 2 `nn::codec::hwacod` 16-byte task entries:
/// `[session_id: u16, instance_id: u16, io_buf_idx: u16, task_seq: u16,
///   input_size: u32, reset: u8, signal_event: u8, pad: u16]`.
///
/// Runs synchronously inline inside `SubmitRequests` using persistent scratch
/// buffers (zero per-batch heap allocations, zero race between guest
/// `svcResetSignal` and completion signaling). Reads each Nintendo-framed Opus
/// packet from `client_va + io_buf_idx * (in_slot_size + out_slot_size)`,
/// decodes via the slot's real `libopus` instance, writes interleaved PCM16 to
/// `in_va + in_slot_size`, appends a 64-byte (`0x40`) completion record to the
/// shared response ring at `client_va + req_ring_offset`, publishes with
/// `Ordering::Release` before updating the producer `write_index` at `+0x04`,
/// and signals `completion_event`.
fn decode_hwacod_16byte_batch(
    memory: &dyn AudioMemoryManager,
    st: &mut HwOpusV2AsyncState,
    scratch: &mut HwOpusV2Scratch,
    req_bytes: &[u8],
) {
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
    if scratch.packet_buf.len() < in_slot_usize {
        scratch.packet_buf.resize(in_slot_usize, 0);
    }
    let pcm_cap = out_slot_usize / 2;
    if scratch.pcm_buf.len() < pcm_cap {
        scratch.pcm_buf.resize(pcm_cap, 0);
    }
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
            let in_va = client_va.wrapping_add(u64::from(io_buf_idx).saturating_mul(slot_stride));
            let out_va = in_va.wrapping_add(in_slot);
            decode_hwacod_slot(
                memory,
                &mut st.decoders,
                &mut st.failures,
                scratch,
                in_va,
                out_va,
                instance_id,
                in_size,
                pcm_cap,
                reset,
            )
        } else {
            st.failures.report(
                u32::from(instance_id),
                in_size,
                out_slot_usize,
                format_args!(
                    "the input is empty or I/O buffer {io_buf_idx} is not below {max_req}"
                ),
            );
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
        memory.write(entry_va, &resp);

        let next_idx = write_idx.wrapping_add(1);
        st.resp_write_index = if next_idx >= ring_capacity {
            0
        } else {
            next_idx
        };
    }

    // Publish response records before advancing the producer `write_index` at `+0x04`.
    fence(Ordering::Release);
    if !st.ring_header_initialized {
        memory.write(ring_base, &1u32.to_le_bytes());
        st.ring_header_initialized = true;
    }
    memory.write(
        ring_base.wrapping_add(4),
        &st.resp_write_index.to_le_bytes(),
    );
    fence(Ordering::Release);

    if should_signal {
        st.completion_event.signal();
    }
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

/// Switch 2 (`hwopus` V2 cmd `10`/`11`) hardware Opus decoder session.
///
/// Maintains a slot table of real `libopus` single- and multi-stream decoders
/// (`InitializeDecoder` / `FinalizeDecoder`) and executes batched Opus decode
/// requests synchronously inline on `SubmitRequests` (cmd `10`) using
/// persistent reusable scratch buffers, writing decoded PCM16 and out-status
/// headers back to guest memory with `Ordering::Release` before signaling
/// `completion_event`.
pub struct HardwareOpusDecoderV2Session {
    memory: Arc<dyn AudioMemoryManager>,
    state: HwOpusV2AsyncState,
    closed: Arc<AtomicBool>,
    is_hwacod_ring: bool,
    scratch: HwOpusV2Scratch,
}

impl Drop for HardwareOpusDecoderV2Session {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

impl HardwareOpusDecoderV2Session {
    const fn new(
        memory: Arc<dyn AudioMemoryManager>,
        state: HwOpusV2AsyncState,
        closed: Arc<AtomicBool>,
        is_hwacod_ring: bool,
    ) -> Self {
        Self {
            memory,
            state,
            closed,
            is_hwacod_ring,
            scratch: HwOpusV2Scratch::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_one_request(
        &mut self,
        slot_id: u32,
        in_va: u64,
        in_len: usize,
        out_va: u64,
        out_len: usize,
        status_va: u64,
        reset: bool,
    ) {
        if in_va == 0 || in_len == 0 || out_va == 0 || out_len < 2 {
            let error = "the input or output buffer is missing or empty";
            self.state.failures.report(slot_id, in_len, out_len, error);
            return;
        }
        let read_len = in_len.min(1024 * 1024);
        if self.scratch.packet_buf.len() < read_len {
            self.scratch.packet_buf.resize(read_len, 0);
        }
        self.memory
            .read(in_va, &mut self.scratch.packet_buf[..read_len]);
        let Some(decoder) = self.state.decoders.get_mut(&slot_id) else {
            self.state
                .failures
                .report(slot_id, in_len, out_len, NO_DECODER);
            return;
        };
        let channels = usize::try_from(decoder.channel_count()).unwrap_or(2).max(1);
        let max_pcm = (out_len / 2 / channels) * channels;
        if self.scratch.pcm_buf.len() < max_pcm {
            self.scratch.pcm_buf.resize(max_pcm, 0);
        }
        let decode_res = decoder.decode_interleaved(
            &self.scratch.packet_buf[..read_len],
            &mut self.scratch.pcm_buf[..max_pcm],
            reset,
        );
        match decode_res {
            Ok(res) => {
                let written = res.samples.saturating_mul(channels).min(max_pcm);
                let bytes = write_pcm_le(
                    &mut self.scratch.out_bytes,
                    &self.scratch.pcm_buf[..written],
                );
                self.memory.write(out_va, bytes);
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
                self.state.failures.report(slot_id, in_len, out_len, err);
                if status_va != 0 {
                    let mut st = [0u8; 16];
                    st[0..4].copy_from_slice(&codec_result(err).to_le_bytes());
                    self.memory.write(status_va, &st);
                }
            }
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
                let desc = read_v2_descriptor(self.memory.as_ref(), ctx, 0x200);
                match open_v2_decoder(&desc, Some(slot_id)) {
                    Ok(decoder) => {
                        self.state.decoders.insert(slot_id, decoder);
                        self.state.failures.reset(slot_id);
                        ServiceReply::ok_empty()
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
                self.state.decoders.remove(&slot_id);
                ServiceReply::ok_empty()
            }
            // 10: SubmitRequests(in buf descriptors; optional out buf for direct PCM).
            10 => {
                let req_bytes = read_v2_descriptor(self.memory.as_ref(), ctx, 64 * 1024);
                if self.is_hwacod_ring && req_bytes.len() >= 16 && req_bytes.len() % 16 == 0 {
                    decode_hwacod_16byte_batch(
                        self.memory.as_ref(),
                        &mut self.state,
                        &mut self.scratch,
                        &req_bytes,
                    );
                    return ServiceReply::ok_empty();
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
                self.state.completion_event.signal();
                ServiceReply::ok_empty()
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
    use super::{
        DecodeFailureLog, DecoderKind, DescriptorProblem, HardwareOpusDecoderManager,
        HardwareOpusDecoderV2Session, HwOpusV2AsyncState, NO_DECODER, codec_result,
        create_v2_decoder_from_bytes, rc,
    };
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::event::ServiceEvent;
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage, HipcStaticDescriptor};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use crate::sf::service::{IpcService, ServiceContext};
    use parking_lot::Mutex;
    use ryujinx_audio::codec::{
        CodecError, OpusPacketHeader, work_buffer_size, work_buffer_size_multistream,
        work_buffer_size_multistream_ex,
    };
    use ryujinx_audio::integration::AudioMemoryManager;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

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

    struct V2AsyncFixture {
        memory: Arc<dyn AudioMemoryManager>,
        server: ServerManager,
        session: u32,
        completion_event: u32,
        submit: Vec<u8>,
    }

    fn setup_v2_async_session() -> V2AsyncFixture {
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

        let reply = server.process(hwopus, &req(100, &[])).unwrap();
        assert_eq!(out_result(&reply), 0);
        let mgr_v2 = HipcMessage::parse(&reply).unwrap().move_handles[0];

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
        let open_msg = HipcMessage::parse(&reply).unwrap();
        let session = open_msg.move_handles[0];
        let completion_event = open_msg.copy_handles[0];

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
        V2AsyncFixture {
            memory,
            server,
            session,
            completion_event,
            submit,
        }
    }

    /// E2E: Switch 2 `hwopus` V2 (`nn::codec::hwacod`) session decodes a 5-task
    /// (80-byte, divisible by both 16 and 40) batch of 16-byte requests
    /// synchronously inline inside `SubmitRequests`, initializes `ring_base + 0`
    /// to `1`, advances `write_index` at `+0x04` to `5`, writes non-silent PCM16
    /// to each slot's output region, populates the 64-byte response ring at
    /// `client_va + req_ring_offset + 0x80`, and signals `completion_event`
    /// before returning.
    #[test]
    fn hwopus_v2_sync_16byte_ring_decodes_real_opus() {
        let client_va = 0x1_0000u64;
        let in_slot_size = 1536u32;
        let out_slot_size = 3840u32;
        let req_ring_offset = 0x1_0000u32;
        let stride = u64::from(in_slot_size + out_slot_size);
        let mut fx = setup_v2_async_session();

        assert_eq!(
            out_result(&fx.server.process(fx.session, &fx.submit).unwrap()),
            0
        );

        // Synchronous inline decode must signal `completion_event` and publish
        // both header words before `SubmitRequests` returns.
        assert_eq!(fx.server.event_is_signaled(fx.completion_event), Some(true));

        let ring_base = client_va + u64::from(req_ring_offset);
        let mut hdr = [0u8; 8];
        fx.memory.read(ring_base, &mut hdr);
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 5);

        let mut any_nonzero_pcm = false;
        for slot in 0u64..5 {
            let mut entry = [0u8; 64];
            fx.memory.read(ring_base + 0x80 + slot * 0x40, &mut entry);
            assert_eq!(u16::from_le_bytes(entry[2..4].try_into().unwrap()), 0);
            assert_eq!(
                u16::from_le_bytes(entry[4..6].try_into().unwrap()),
                u16::try_from(slot).unwrap()
            );
            assert_eq!(
                u16::from_le_bytes(entry[6..8].try_into().unwrap()),
                u16::try_from(slot).unwrap()
            );
            assert!(u64::from_le_bytes(entry[8..16].try_into().unwrap()) >= 1);
            assert_eq!(u32::from_le_bytes(entry[16..20].try_into().unwrap()), 3840);
            assert_eq!(u32::from_le_bytes(entry[20..24].try_into().unwrap()), 0);

            let mut pcm_out = vec![0u8; 3840];
            fx.memory.read(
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

    /// Repeated synchronous inline batches reuse persistent scratch buffers
    /// cleanly, wrap `resp_write_index` modulo `max_requests + 1`, preserve
    /// `ring_base + 0 == 1`, and observe `FinalizeDecoder` immediately in order.
    #[test]
    fn hwopus_v2_sync_repeated_batches_wrap_ring_and_respect_finalize() {
        let ring_base = 0x2_0000u64;
        let mut fx = setup_v2_async_session();

        // Batch 1: 5 tasks -> write_index = 5 (ring_capacity = max_requests + 1 = 9).
        assert_eq!(
            out_result(&fx.server.process(fx.session, &fx.submit).unwrap()),
            0
        );
        assert_eq!(fx.server.event_is_signaled(fx.completion_event), Some(true));
        let mut hdr = [0u8; 8];
        fx.memory.read(ring_base, &mut hdr);
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 5);

        // Batch 2: 5 more tasks reusing scratch buffers -> wraps (5 + 5) % 9 = 1.
        assert_eq!(
            out_result(&fx.server.process(fx.session, &fx.submit).unwrap()),
            0
        );
        fx.memory.read(ring_base, &mut hdr);
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 1);
        for ring_idx in [5u64, 6, 7, 8, 0] {
            let mut entry = [0u8; 64];
            fx.memory
                .read(ring_base + 0x80 + ring_idx * 0x40, &mut entry);
            assert_eq!(u32::from_le_bytes(entry[16..20].try_into().unwrap()), 3840);
            assert_eq!(u32::from_le_bytes(entry[20..24].try_into().unwrap()), 0);
        }

        // FinalizeDecoder removes slot 0 synchronously; a subsequent submit
        // records OPUS_BAD_ARG (nonzero result, 0 bytes) without panicking.
        let finalize_msg = req(1, &0u32.to_le_bytes());
        assert_eq!(
            out_result(&fx.server.process(fx.session, &finalize_msg).unwrap()),
            0
        );
        assert_eq!(
            out_result(&fx.server.process(fx.session, &fx.submit).unwrap()),
            0
        );
        fx.memory.read(ring_base, &mut hdr);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 6);
        for ring_idx in 1u64..6 {
            let mut entry = [0u8; 64];
            fx.memory
                .read(ring_base + 0x80 + ring_idx * 0x40, &mut entry);
            assert_eq!(u32::from_le_bytes(entry[16..20].try_into().unwrap()), 0);
            assert_ne!(u32::from_le_bytes(entry[20..24].try_into().unwrap()), 0);
        }
    }

    /// A V2 descriptor: `[mode: u64, sample_rate, channels, frame_ns: u64,
    /// total_streams, stereo_streams, mapping]`.
    fn v2_descriptor(mode: u32, sample_rate: u32, channels: u32, streams: u32) -> Vec<u8> {
        let words = [mode, 0, sample_rate, channels, 20_000_000, 0, streams, 0];
        let mut desc: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        desc.resize(0x120, 0);
        desc
    }

    /// A V2 session with one I/O ring of two slots, outside any server so its
    /// state can be inspected.
    fn v2_session(is_hwacod_ring: bool) -> HardwareOpusDecoderV2Session {
        HardwareOpusDecoderV2Session::new(
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1_0000]))),
            HwOpusV2AsyncState {
                client_va: 0x1000,
                req_ring_offset: 0x4000,
                in_slot_size: 0x600,
                out_slot_size: 0xF00,
                max_requests: 2,
                resp_write_index: 0,
                ring_header_initialized: false,
                completion_event: ServiceEvent::new(),
                decoders: HashMap::new(),
                failures: DecodeFailureLog::default(),
            },
            Arc::new(AtomicBool::new(false)),
            is_hwacod_ring,
        )
    }

    /// A framed packet whose Opus payload claims to hold zero frames.
    const MALFORMED_PACKET: [u8; 10] = [0, 0, 0, 2, 0, 0, 0, 0, 0x03, 0];

    fn send(session: &mut HardwareOpusDecoderV2Session, command_id: u32, slot: u32, data: &[u8]) {
        let reply = session.dispatch(&ServiceContext {
            command_id,
            input: &slot.to_le_bytes(),
            request: &HipcMessage {
                send_data: vec![data.to_vec()],
                ..HipcMessage::default()
            },
        });
        assert_eq!(reply.result, 0, "command {command_id}");
    }

    #[test]
    fn a_failing_v2_decoder_is_reported_once_until_it_is_replaced() {
        let mut log = DecodeFailureLog::default();
        assert!(log.report(3, 100, 3840, CodecError::InvalidPacket));
        assert!(!log.report(3, 100, 3840, CodecError::InvalidPacket));
        assert!(!log.report(3, 0, 0, NO_DECODER), "one report per decoder");
        assert!(log.report(4, 100, 3840, NO_DECODER), "slots are separate");
        log.reset(3);
        assert!(log.report(3, 100, 3840, CodecError::InvalidPacket));

        let reported = (100..10_000)
            .filter(|&slot| log.report(slot, 0, 0, NO_DECODER))
            .count();
        assert_eq!(reported, DecodeFailureLog::CAPACITY - 2);
    }

    #[test]
    fn hwacod_ring_failures_are_reported_and_keep_their_results() {
        let mut session = v2_session(true);
        send(&mut session, 0, 0, &v2_descriptor(1, 48_000, 2, 0));
        send(&mut session, 0, 1, &v2_descriptor(1, 48_000, 2, 0));
        assert!(session.state.failures.0.is_empty());

        // `[session, instance, io_buf, seq, in_size: u32, reset, signal, pad]`.
        let task = |instance: u8, io_buf: u8, in_size: u8| {
            let mut task = [0u8; 16];
            (task[2], task[4], task[8]) = (instance, io_buf, in_size);
            task
        };
        session.memory.write(0x1000, &MALFORMED_PACKET);
        // A bad packet, an uninitialized slot, an I/O buffer past the ring.
        let tasks = [task(0, 0, 10), task(7, 0, 10), task(1, 2, 10)].concat();
        for _ in 0..2 {
            session.state.resp_write_index = 0;
            send(&mut session, 10, 0, &tasks);
            for (index, want) in [
                codec_result(CodecError::InvalidPacket),
                rc::OPUS_BAD_ARG,
                rc::INVALID_LENGTH,
            ]
            .into_iter()
            .enumerate()
            {
                let mut result = [0u8; 4];
                let entry = 0x5000 + 0x80 + index as u64 * 0x40;
                session.memory.read(entry + 20, &mut result);
                assert_eq!(u32::from_le_bytes(result), want, "task {index}");
            }
            let mut reported: Vec<u32> = session.state.failures.0.iter().copied().collect();
            reported.sort_unstable();
            assert_eq!(reported, [0, 1, 7]);
        }

        // A replaced decoder gets to report again; the others stay quiet.
        send(&mut session, 0, 0, &v2_descriptor(1, 48_000, 2, 0));
        assert!(!session.state.failures.0.contains(&0));
        assert!(session.state.failures.0.contains(&1));
    }

    #[test]
    fn pointer_request_failures_are_reported() {
        let mut session = v2_session(false);
        send(&mut session, 0, 0, &v2_descriptor(1, 48_000, 2, 0));
        send(&mut session, 0, 1, &v2_descriptor(1, 48_000, 2, 0));

        // `[slot, flags, in_va: u64, in_size, out_size, out_va: u64, status_va: u64]`.
        let request = |slot: u32, in_va: u32| -> Vec<u8> {
            [slot, 0, in_va, 0, 10, 3840, 0x2000, 0, 0x3000, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect()
        };
        session.memory.write(0x1000, &MALFORMED_PACKET);
        send(&mut session, 10, 0, &request(0, 0x1000));
        let mut result = [0u8; 4];
        session.memory.read(0x3000, &mut result);
        assert_eq!(
            u32::from_le_bytes(result),
            codec_result(CodecError::InvalidPacket)
        );
        send(&mut session, 10, 0, &request(1, 0));
        send(&mut session, 10, 0, &request(7, 0x1000));
        let mut reported: Vec<u32> = session.state.failures.0.iter().copied().collect();
        reported.sort_unstable();
        assert_eq!(reported, [0, 1, 7]);
    }

    #[test]
    fn a_guessed_v2_decoder_says_what_was_wrong_with_the_descriptor() {
        let open = |desc: &[u8]| create_v2_decoder_from_bytes(desc).expect("decoder");

        let (decoder, problem) = open(&v2_descriptor(1, 48_000, 1, 0));
        assert_eq!((decoder.channel_count(), problem), (1, None));
        // The legacy `[sample_rate, channels]` block is a known layout.
        let (decoder, problem) = open(&parameter(24_000, 1));
        assert_eq!((decoder.channel_count(), problem), (1, None));
        let (decoder, problem) = open(&v2_descriptor(2, 48_000, 2, 2));
        assert!(matches!(decoder, DecoderKind::Multi(_)));
        assert_eq!(problem, None);

        for unreadable in [&[][..], &[0xFF; 0x120], &v2_descriptor(1, 12_345, 2, 0)] {
            let (decoder, problem) = open(unreadable);
            assert_eq!(decoder.channel_count(), 2);
            assert_eq!(problem, Some(DescriptorProblem::Unreadable));
        }

        // One stream cannot carry the two channels this mapping asks for.
        let mut desc = v2_descriptor(2, 48_000, 2, 1);
        desc[33] = 9;
        let (decoder, problem) = open(&desc);
        assert!(matches!(decoder, DecoderKind::Single(_)));
        assert!(matches!(problem, Some(DescriptorProblem::MultiStream(_))));
    }

    #[test]
    fn decode_interleaved_avoids_double_copy_for_c_and_b_descriptors_and_falls_back_when_zero_addr()
    {
        use super::{DecoderKind, HardwareOpusDecoder};
        use crate::sf::hipc::HipcRecvListDescriptor;
        use crate::sf::service::{IpcService, ServiceContext};
        use ryujinx_audio::codec::OpusDecoder;

        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));

        let mut encoder =
            opus::Encoder::new(48_000, opus::Channels::Stereo, opus::Application::Audio).unwrap();
        let pcm_in: Vec<i16> = (0..960 * 2)
            .map(|i| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let sample = (((i as f32) * 0.05).sin() * 10_000.0) as i16;
                sample
            })
            .collect();
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm_in, &mut packet).unwrap();
        let mut framed = Vec::with_capacity(8 + n);
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes());
        framed.extend_from_slice(&packet[..n]);
        memory.write(0x1000, &framed);

        let out_size = 960 * 2 * 2u64;
        let out_len = usize::try_from(out_size).unwrap();

        // 1. Auto-select C recv-list descriptor (`recv_buffers` empty, `out_addr != 0`):
        //    must write PCM directly to `memory` and return empty `recv_data`.
        let mut dec_c = HardwareOpusDecoder::new(
            DecoderKind::Single(OpusDecoder::new(48_000, 2).unwrap()),
            Arc::clone(&memory),
        );
        let msg_c = HipcMessage {
            kind: 4,
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x4000,
                size: out_size,
            }],
            ..HipcMessage::default()
        };
        let reply_c = dec_c.dispatch(&ServiceContext {
            command_id: 8,
            input: &[0],
            request: &msg_c,
        });
        assert_eq!(reply_c.result, 0);
        assert!(
            reply_c.recv_data.is_empty(),
            "C-descriptor decode must not allocate duplicate recv_data when out_addr != 0"
        );
        let mut mem_c = vec![0u8; out_len];
        memory.read(0x4000, &mut mem_c);
        assert!(mem_c.iter().any(|&b| b != 0));

        // 2. B recv-buffer descriptor (`out_addr != 0`): also writes directly and
        //    leaves `recv_data` empty.
        let mut dec_b = HardwareOpusDecoder::new(
            DecoderKind::Single(OpusDecoder::new(48_000, 2).unwrap()),
            Arc::clone(&memory),
        );
        let msg_b = HipcMessage {
            kind: 4,
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0x6000, out_size)],
            ..HipcMessage::default()
        };
        let reply_b = dec_b.dispatch(&ServiceContext {
            command_id: 8,
            input: &[0],
            request: &msg_b,
        });
        assert_eq!(reply_b.result, 0);
        assert_eq!(reply_b.recv_data, [] as [u8; 0]);
        let mut mem_b = vec![0u8; out_len];
        memory.read(0x6000, &mut mem_b);
        assert_eq!(mem_b, mem_c);

        // 3. `out_addr == 0`: skips direct memory write and returns PCM in `recv_data`.
        let mut dec_zero = HardwareOpusDecoder::new(
            DecoderKind::Single(OpusDecoder::new(48_000, 2).unwrap()),
            Arc::clone(&memory),
        );
        let msg_zero = HipcMessage {
            kind: 4,
            send_buffers: vec![buf(0x1000, u64::try_from(framed.len()).unwrap())],
            recv_buffers: vec![buf(0, out_size)],
            ..HipcMessage::default()
        };
        let reply_zero = dec_zero.dispatch(&ServiceContext {
            command_id: 8,
            input: &[0],
            request: &msg_zero,
        });
        assert_eq!(reply_zero.result, 0);
        assert_eq!(reply_zero.recv_data, mem_c);
    }
}
