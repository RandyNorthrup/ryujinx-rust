// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decoder operating modes.

/// Controls how far the decoder decodes from a given entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecoderMode {
    /// Decode across basic block boundaries (follow branches).
    MultipleBlocks,
    /// Decode a single basic block (stop at branches).
    SingleBlock,
    /// Decode exactly one instruction.
    SingleInstruction,
}
