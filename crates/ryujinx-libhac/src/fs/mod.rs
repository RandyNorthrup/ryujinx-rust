// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Switch container file systems: PFS0/HFS0 partitions and `RomFS`.

mod partition;

pub use partition::{PartitionEntry, PartitionFileSystem};

/// Errors from parsing container file systems.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum FsError {
    /// The data ended before a required structure could be read.
    #[error("container data is truncated")]
    Truncated,
    /// The container's magic number was not recognised.
    #[error("unrecognised container magic")]
    BadMagic,
    /// A file/entry name was not valid UTF-8 or ran past the string table.
    #[error("invalid entry name in container")]
    BadName,
}

/// Reads a little-endian `u16` at `off`, or `None` if out of bounds.
pub(crate) fn read_u16(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

/// Reads a little-endian `u32` at `off`, or `None` if out of bounds.
pub(crate) fn read_u32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Reads a little-endian `u64` at `off`, or `None` if out of bounds.
pub(crate) fn read_u64(data: &[u8], off: usize) -> Option<u64> {
    let b = data.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}
