// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio codecs backing the `hwopus` hardware-codec service.
//!
//! The Switch exposes a hardware Opus decoder; this module provides the decode
//! primitive (an [`OpusDecoder`] over libopus), the per-packet header the
//! hardware stream uses, and the faithful work-buffer-size computation. The IPC
//! surface lives in `ryujinx-horizon`'s `hwopus` service.
//!
//! This module is compiled only with the `codec-opus` feature (libopus via the
//! `opus` crate); `ryujinx-horizon` enables it so the running emulator always has
//! real Opus decode.

mod opus_decoder;

pub use opus_decoder::{
    DecodeResult, OpusDecoder, OpusMultiStreamDecoder, OpusPacketHeader, is_valid_channel_count,
    is_valid_multi_channel_count, is_valid_number_of_streams, is_valid_sample_rate,
    work_buffer_size, work_buffer_size_ex, work_buffer_size_multistream,
    work_buffer_size_multistream_ex,
};

use thiserror::Error;

/// A codec failure, mapped by the `hwopus` service to the Switch codec results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CodecError {
    /// The input was shorter than the packet header or declared length.
    #[error("the input is shorter than required")]
    InvalidLength,
    /// The requested sample rate is not a valid Opus rate.
    #[error("the sample rate is not supported")]
    InvalidSampleRate,
    /// The requested channel count is not 1 or 2.
    #[error("the channel count is not supported")]
    InvalidChannelCount,
    /// The Opus packet was malformed.
    #[error("the Opus packet is malformed")]
    InvalidPacket,
    /// An invalid argument was supplied to the decoder.
    #[error("an invalid argument was supplied to the decoder")]
    BadArgument,
}
