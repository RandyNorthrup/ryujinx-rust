// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Opus decode primitive and hwopus stream framing. Port of the decode path
//! of C# `HardwareOpusDecoder` (which uses Concentus); here libopus backs it.

use super::CodecError;

/// The 8-byte big-endian header prefixing each Opus packet in an hwopus stream.
///
/// Mirrors C# `HardwareOpusDecoder.OpusPacketHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusPacketHeader {
    /// Length in bytes of the Opus packet following the header.
    pub length: u32,
    /// The decoder's range-coder final state (used for conformance checks).
    pub final_range: u32,
}

impl OpusPacketHeader {
    /// Wire size of the header.
    pub const SIZE: usize = 8;

    /// Parses the header from the start of `data`, or `None` if it is too short.
    #[must_use]
    pub const fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            length: u32::from_be_bytes([data[0], data[1], data[2], data[3]]),
            final_range: u32::from_be_bytes([data[4], data[5], data[6], data[7]]),
        })
    }
}

/// The outcome of decoding one interleaved Opus packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeResult {
    /// Input bytes consumed (the header plus the Opus packet).
    pub consumed: usize,
    /// PCM frames decoded per channel.
    pub samples: usize,
}

/// Whether `sample_rate` is a valid Opus rate (the hwopus check).
#[must_use]
pub const fn is_valid_sample_rate(sample_rate: u32) -> bool {
    matches!(sample_rate, 48000 | 24000 | 16000 | 12000 | 8000)
}

/// Whether `channel_count` is a supported Opus channel count (1 or 2).
#[must_use]
pub const fn is_valid_channel_count(channel_count: u32) -> bool {
    matches!(channel_count, 1 | 2)
}

/// Whether `channel_count` is a valid multi-stream channel count (1..=255).
#[must_use]
pub const fn is_valid_multi_channel_count(channel_count: u32) -> bool {
    channel_count >= 1 && channel_count <= 255
}

/// Whether the multi-stream stream layout is valid (`IsValidNumberOfStreams`).
///
/// Requires at least one stream, no more coupled (stereo) streams than streams,
/// and the streams plus coupled streams fitting within the channel count.
#[must_use]
pub const fn is_valid_number_of_streams(streams: u32, stereo_streams: u32, channels: u32) -> bool {
    streams > 0
        && stereo_streams <= streams
        && (streams as u64) + (stereo_streams as u64) <= channels as u64
}

/// The libopus allocation size for `channels` (`GetOpusDecoderAllocSize`).
const fn opus_decoder_alloc_size(channels: i32) -> i32 {
    channels * 0x800 + 0x4800
}

/// The CELT decoder size for `channels` (`GetCeltDecoderSize`).
const fn celt_decoder_size(channels: i32) -> i32 {
    const DECODE_BUFFER_SIZE: i32 = 0x2030;
    const OVERLAP: i32 = 120;
    const EBANDS_COUNT: i32 = 21;
    (DECODE_BUFFER_SIZE + OVERLAP * 4) * channels + EBANDS_COUNT * 16 + 0x54
}

/// The full Opus decoder size for `channels` (`GetOpusDecoderSize`).
const fn opus_decoder_size(channels: i32) -> i32 {
    const SILK_DECODER_SIZE: i32 = 0x2160;
    if channels < 1 || channels > 2 {
        return 0;
    }
    (opus_decoder_alloc_size(channels) | 0x50) + SILK_DECODER_SIZE + celt_decoder_size(channels)
}

/// Rounds `value` up to a multiple of `align` (a power of two).
const fn align_up(value: i32, align: i32) -> i32 {
    (value + (align - 1)) & !(align - 1)
}

/// The work-buffer size a guest must allocate for a single-stream decoder, faithful
/// to `HardwareOpusDecoderManager.GetWorkBufferSize`.
#[must_use]
pub fn work_buffer_size(sample_rate: u32, channel_count: u32) -> i32 {
    work_buffer_size_inner(sample_rate, channel_count, 1920)
}

/// The work-buffer size for the `Ex` open path, where the large-frame flag widens
/// the per-channel 48 kHz frame from 1920 to 5760 samples
/// (`GetWorkBufferSizeExImpl`).
#[must_use]
pub fn work_buffer_size_ex(sample_rate: u32, channel_count: u32, large_frame_size: bool) -> i32 {
    let frame = if large_frame_size { 5760 } else { 1920 };
    work_buffer_size_inner(sample_rate, channel_count, frame)
}

fn work_buffer_size_inner(sample_rate: u32, channel_count: u32, frame_size_mono_48khz: i32) -> i32 {
    if !is_valid_channel_count(channel_count) || !is_valid_sample_rate(sample_rate) {
        return 0;
    }
    let channels = i32::try_from(channel_count).unwrap_or(0);
    let decoder_size = opus_decoder_size(channels);
    let sample_rate_ratio = 48000u32
        .checked_div(sample_rate)
        .and_then(|r| i32::try_from(r).ok())
        .unwrap_or(0);
    let frame_size = (channels * frame_size_mono_48khz)
        .checked_div(sample_rate_ratio)
        .map_or(0, |v| align_up(v, 64));
    decoder_size + 1536 + frame_size
}

/// Rounds `value` up to a multiple of 4 (`Align4`).
const fn align4(value: i32) -> i32 {
    align_up(value, 4)
}

/// The libopus multi-stream decoder size (`GetOpusMultistreamDecoderSize`).
const fn opus_multistream_decoder_size(streams: i32, coupled: i32) -> i32 {
    if streams < 1 || coupled > streams || coupled < 0 {
        return 0;
    }
    let coupled_size = opus_decoder_size(2);
    let mono_size = opus_decoder_size(1);
    align4(mono_size - opus_decoder_alloc_size(1)) * (streams - coupled)
        + align4(coupled_size - opus_decoder_alloc_size(2)) * coupled
        + 0xb920
}

/// The work-buffer size for a multi-stream decoder, faithful to
/// `HardwareOpusDecoderManager.GetWorkBufferSizeForMultiStream`.
#[must_use]
pub fn work_buffer_size_multistream(
    sample_rate: u32,
    channel_count: u32,
    number_of_streams: u32,
    number_of_stereo_streams: u32,
) -> i32 {
    work_buffer_size_multistream_inner(
        sample_rate,
        channel_count,
        number_of_streams,
        number_of_stereo_streams,
        1920,
    )
}

/// The work-buffer size for the `Ex` multi-stream open path, where the
/// large-frame flag widens the per-channel 48 kHz frame to 5760 samples
/// (`GetWorkBufferSizeForMultiStreamExImpl`).
#[must_use]
pub fn work_buffer_size_multistream_ex(
    sample_rate: u32,
    channel_count: u32,
    number_of_streams: u32,
    number_of_stereo_streams: u32,
    large_frame_size: bool,
) -> i32 {
    let frame = if large_frame_size { 5760 } else { 1920 };
    work_buffer_size_multistream_inner(
        sample_rate,
        channel_count,
        number_of_streams,
        number_of_stereo_streams,
        frame,
    )
}

fn work_buffer_size_multistream_inner(
    sample_rate: u32,
    channel_count: u32,
    number_of_streams: u32,
    number_of_stereo_streams: u32,
    frame_size_mono_48khz: i32,
) -> i32 {
    if !is_valid_multi_channel_count(channel_count)
        || !is_valid_sample_rate(sample_rate)
        || !is_valid_number_of_streams(number_of_streams, number_of_stereo_streams, channel_count)
    {
        return 0;
    }
    let channels = i32::try_from(channel_count).unwrap_or(0);
    let streams = i32::try_from(number_of_streams).unwrap_or(0);
    let coupled = i32::try_from(number_of_stereo_streams).unwrap_or(0);
    let decoder_size = opus_multistream_decoder_size(streams, coupled);
    let stream_size = align_up(streams * 1500, 64);
    let sample_rate_ratio = 48000u32
        .checked_div(sample_rate)
        .and_then(|r| i32::try_from(r).ok())
        .unwrap_or(0);
    let frame_size = (channels * frame_size_mono_48khz)
        .checked_div(sample_rate_ratio)
        .map_or(0, |v| align_up(v, 64));
    decoder_size + stream_size + frame_size
}

/// A single-stream Opus decoder (libopus via the `opus` crate when `codec-opus`
/// is enabled), framing each packet with an [`OpusPacketHeader`].
pub struct OpusDecoder {
    sample_rate: u32,
    channel_count: u32,
    inner: opus::Decoder,
}

impl OpusDecoder {
    /// Creates a decoder for `sample_rate`/`channel_count`, validating both.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidSampleRate`] / [`CodecError::InvalidChannelCount`]
    /// for unsupported parameters, or maps a libopus error if the decoder cannot be
    /// constructed.
    pub fn new(sample_rate: u32, channel_count: u32) -> Result<Self, CodecError> {
        if !is_valid_sample_rate(sample_rate) {
            return Err(CodecError::InvalidSampleRate);
        }
        if !is_valid_channel_count(channel_count) {
            return Err(CodecError::InvalidChannelCount);
        }
        let channels = if channel_count == 1 {
            opus::Channels::Mono
        } else {
            opus::Channels::Stereo
        };
        let inner = opus::Decoder::new(sample_rate, channels).map_err(|e| map_opus_error(&e))?;
        Ok(Self {
            sample_rate,
            channel_count,
            inner,
        })
    }

    /// The decoder's channel count.
    #[must_use]
    pub const fn channel_count(&self) -> u32 {
        self.channel_count
    }

    /// The decoder's sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Resets the decoder's internal state.
    ///
    /// # Errors
    ///
    /// Maps any libopus error.
    pub fn reset(&mut self) -> Result<(), CodecError> {
        self.inner.reset_state().map_err(|e| map_opus_error(&e))?;
        Ok(())
    }

    /// Decodes one framed packet (header + Opus data) from `input` into `output`
    /// (interleaved `i16`), optionally resetting the decoder first.
    ///
    /// Mirrors `HardwareOpusDecoder.DecodeInterleaved`: it validates the header,
    /// checks the declared length and that the output can hold the packet's
    /// samples, then decodes.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidLength`] for a truncated input/output, or a
    /// mapped libopus error.
    pub fn decode_interleaved(
        &mut self,
        input: &[u8],
        output: &mut [i16],
        reset: bool,
    ) -> Result<DecodeResult, CodecError> {
        if reset {
            self.reset()?;
        }
        let sample_rate = self.sample_rate;
        let channels = usize::try_from(self.channel_count).unwrap_or(0);
        let inner = &mut self.inner;
        decode_framed(input, output, sample_rate, channels, |data, out| {
            inner
                .decode(data, out, false)
                .map_err(|e| map_opus_error(&e))
        })
    }
}

/// A multi-stream Opus decoder (libopus `OpusMSDecoder`).
///
/// Decodes packets that carry several Opus streams mapped onto more than two
/// channels, framing each packet with the same [`OpusPacketHeader`] as the
/// single-stream decoder.
pub struct OpusMultiStreamDecoder {
    sample_rate: u32,
    channel_count: u32,
    inner: opus::MSDecoder,
}

impl OpusMultiStreamDecoder {
    /// Creates a multi-stream decoder. `channel_mapping` maps each of the
    /// `channel_count` output channels onto a decoded stream channel.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidSampleRate`] / [`CodecError::InvalidChannelCount`]
    /// for unsupported parameters, or a mapped libopus error.
    pub fn new(
        sample_rate: u32,
        channel_count: u32,
        number_of_streams: u32,
        number_of_stereo_streams: u32,
        channel_mapping: &[u8],
    ) -> Result<Self, CodecError> {
        if !is_valid_sample_rate(sample_rate) {
            return Err(CodecError::InvalidSampleRate);
        }
        if !is_valid_multi_channel_count(channel_count) {
            return Err(CodecError::InvalidChannelCount);
        }
        if !is_valid_number_of_streams(number_of_streams, number_of_stereo_streams, channel_count) {
            return Err(CodecError::InvalidChannelCount);
        }
        let channels = usize::try_from(channel_count).unwrap_or(0);
        let mapping = channel_mapping
            .get(..channels)
            .ok_or(CodecError::InvalidChannelCount)?;
        let streams =
            u8::try_from(number_of_streams).map_err(|_| CodecError::InvalidChannelCount)?;
        let coupled =
            u8::try_from(number_of_stereo_streams).map_err(|_| CodecError::InvalidChannelCount)?;
        let inner = opus::MSDecoder::new(sample_rate, streams, coupled, mapping)
            .map_err(|e| map_opus_error(&e))?;
        Ok(Self {
            sample_rate,
            channel_count,
            inner,
        })
    }

    /// The decoder's channel count.
    #[must_use]
    pub const fn channel_count(&self) -> u32 {
        self.channel_count
    }

    /// Resets the decoder's internal state.
    ///
    /// # Errors
    ///
    /// Maps any libopus error.
    pub fn reset(&mut self) -> Result<(), CodecError> {
        self.inner.reset_state().map_err(|e| map_opus_error(&e))?;
        Ok(())
    }

    /// Decodes one framed multi-stream packet into `output` (interleaved `i16`).
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidLength`] for a truncated input/output, or a
    /// mapped libopus error.
    pub fn decode_interleaved(
        &mut self,
        input: &[u8],
        output: &mut [i16],
        reset: bool,
    ) -> Result<DecodeResult, CodecError> {
        if reset {
            self.reset()?;
        }
        let sample_rate = self.sample_rate;
        let channels = usize::try_from(self.channel_count).unwrap_or(0);
        let inner = &mut self.inner;
        decode_framed(input, output, sample_rate, channels, |data, out| {
            inner
                .decode(data, out, false)
                .map_err(|e| map_opus_error(&e))
        })
    }
}

/// Parses one packet's [`OpusPacketHeader`], validates the declared length and
/// the output capacity for the packet's sample count, then decodes it via
/// `decode`. Shared by the single- and multi-stream decoders.
fn decode_framed<F>(
    input: &[u8],
    output: &mut [i16],
    sample_rate: u32,
    channel_count: usize,
    mut decode: F,
) -> Result<DecodeResult, CodecError>
where
    F: FnMut(&[u8], &mut [i16]) -> Result<usize, CodecError>,
{
    let header = OpusPacketHeader::from_bytes(input).ok_or(CodecError::InvalidLength)?;
    let length = usize::try_from(header.length).unwrap_or(0);
    let total = OpusPacketHeader::SIZE + length;
    if total > input.len() {
        return Err(CodecError::InvalidLength);
    }
    let opus_data = &input[OpusPacketHeader::SIZE..total];
    // Handle empty / DTX packets cleanly instead of failing `get_nb_samples` with `InvalidPacket`.
    if opus_data.is_empty() {
        return Ok(DecodeResult {
            consumed: total,
            samples: 0,
        });
    }
    let num_samples =
        opus::packet::get_nb_samples(opus_data, sample_rate).map_err(|e| map_opus_error(&e))?;
    let needed = num_samples
        .checked_mul(channel_count)
        .ok_or(CodecError::InvalidLength)?;
    if needed > output.len() {
        return Err(CodecError::InvalidLength);
    }
    // libopus requires the output buffer length to be an exact multiple of `channel_count`.
    let aligned_len = output
        .len()
        .checked_div(channel_count)
        .map_or(output.len(), |frames| frames * channel_count);
    let samples = decode(opus_data, &mut output[..aligned_len])?;
    Ok(DecodeResult {
        consumed: total,
        samples,
    })
}

/// Maps a libopus error to the closest [`CodecError`].
fn map_opus_error(error: &opus::Error) -> CodecError {
    match error.code() {
        opus::ErrorCode::BadArg => CodecError::BadArgument,
        opus::ErrorCode::InvalidPacket => CodecError::InvalidPacket,
        _ => CodecError::InvalidLength,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        OpusDecoder, OpusMultiStreamDecoder, OpusPacketHeader, is_valid_channel_count,
        is_valid_multi_channel_count, is_valid_number_of_streams, is_valid_sample_rate,
        work_buffer_size, work_buffer_size_multistream,
    };

    #[test]
    fn packet_header_parses_big_endian() {
        let bytes = [0x00, 0x00, 0x00, 0x10, 0x12, 0x34, 0x56, 0x78];
        let header = OpusPacketHeader::from_bytes(&bytes).unwrap();
        assert_eq!(header.length, 0x10);
        assert_eq!(header.final_range, 0x1234_5678);
        assert!(OpusPacketHeader::from_bytes(&bytes[..7]).is_none());
    }

    #[test]
    fn parameter_validation_matches_opus() {
        assert!(is_valid_sample_rate(48000));
        assert!(is_valid_sample_rate(8000));
        assert!(!is_valid_sample_rate(44100));
        assert!(is_valid_channel_count(1));
        assert!(is_valid_channel_count(2));
        assert!(!is_valid_channel_count(0));
        assert!(!is_valid_channel_count(3));
    }

    #[test]
    fn work_buffer_size_is_faithful_and_zero_for_bad_params() {
        // Faithful to GetWorkBufferSize: opusDecoderSize + 1536 + frameSize.
        // Stereo @ 48 kHz: ratio = 1, frameSize = align_up(2*1920/1, 64) = 3840.
        // opusDecoderSize(2) = (0x5800 | 0x50) + 0x2160 + ((0x2030+480)*2 + 21*16 + 0x54).
        let celt2 = (0x2030 + 480) * 2 + 21 * 16 + 0x54;
        let opus2 = (0x5800 | 0x50) + 0x2160 + celt2;
        assert_eq!(work_buffer_size(48000, 2), opus2 + 1536 + 3840);
        assert_eq!(work_buffer_size(44100, 2), 0); // bad rate
        assert_eq!(work_buffer_size(48000, 3), 0); // bad channels
    }

    #[test]
    fn round_trips_an_encoded_packet() {
        // Encode 960 stereo samples (a 20 ms @ 48 kHz frame), frame them with the
        // hwopus header, then decode and check the sample count round-trips.
        let mut encoder =
            opus::Encoder::new(48000, opus::Channels::Stereo, opus::Application::Audio).unwrap();
        let pcm = vec![0i16; 960 * 2];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm, &mut packet).unwrap();
        packet.truncate(n);

        let mut framed = Vec::new();
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes()); // final_range (unused on decode)
        framed.extend_from_slice(&packet);

        let mut decoder = OpusDecoder::new(48000, 2).unwrap();
        let mut output = vec![0i16; 960 * 2];
        let result = decoder
            .decode_interleaved(&framed, &mut output, false)
            .unwrap();
        assert_eq!(result.consumed, OpusPacketHeader::SIZE + n);
        assert_eq!(result.samples, 960);
    }

    #[test]
    fn multistream_validation_and_work_buffer() {
        assert!(is_valid_multi_channel_count(6));
        assert!(!is_valid_multi_channel_count(0));
        // 4 streams, 2 stereo -> 6 channels: valid.
        assert!(is_valid_number_of_streams(4, 2, 6));
        // More coupled than streams: invalid.
        assert!(!is_valid_number_of_streams(2, 3, 6));
        // streams + stereo exceeds channels: invalid.
        assert!(!is_valid_number_of_streams(5, 4, 6));
        assert!(work_buffer_size_multistream(48000, 6, 4, 2) > 0);
        assert_eq!(work_buffer_size_multistream(44100, 6, 4, 2), 0); // bad rate
    }

    #[test]
    fn round_trips_a_multistream_packet() {
        // One stereo stream mapped onto two channels (the simplest multistream
        // layout): encode 960 samples, frame them, decode, check the count.
        let mapping = [0u8, 1u8];
        let mut encoder = opus::MSEncoder::new(48000, 1, 1, &mapping, opus::Application::Audio)
            .expect("ms encoder");
        let pcm = vec![0i16; 960 * 2];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&pcm, &mut packet).unwrap();

        let mut framed = Vec::new();
        framed.extend_from_slice(&u32::try_from(n).unwrap().to_be_bytes());
        framed.extend_from_slice(&0u32.to_be_bytes());
        framed.extend_from_slice(&packet[..n]);

        let mut decoder =
            OpusMultiStreamDecoder::new(48000, 2, 1, 1, &mapping).expect("ms decoder");
        let mut output = vec![0i16; 960 * 2];
        let result = decoder
            .decode_interleaved(&framed, &mut output, false)
            .unwrap();
        assert_eq!(result.consumed, OpusPacketHeader::SIZE + n);
        assert_eq!(result.samples, 960);
    }
}
