// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Extension traits for binary I/O and streams.
//!
//! Corresponds to C# `Ryujinx.Common.Extensions`.

mod binary_reader_ext;
mod stream_ext;

pub use binary_reader_ext::BinaryReaderExt;
pub use stream_ext::StreamWriteExt;
