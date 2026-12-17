// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CMIF (Command Message Interface Format) request/response headers.
//!
//! CMIF is the payload carried in the *raw data* of a HIPC `Request` packet
//! (see [`super::hipc`]). A request begins with a 16-byte in-header magic
//! `SFCI`, a version, the 32-bit command id, and a token; a response begins
//! with `SFCO`, a version, the 32-bit `Result`, and a token. Input/output
//! arguments follow, 16-byte aligned.
//!
//! Mirrors C# `Ryujinx.Horizon.Sm`/`Sf` CMIF handling.

use byteorder::{ByteOrder, LittleEndian};

/// `SFCI` -- CMIF request (in) header magic.
pub const CMIF_IN_MAGIC: u32 = 0x4943_4653;
/// `SFCO` -- CMIF response (out) header magic.
pub const CMIF_OUT_MAGIC: u32 = 0x4F43_4653;
/// Size of a CMIF in/out header in bytes.
pub const CMIF_HEADER_SIZE: usize = 16;
/// Domain-aware payloads start their CMIF header 16 bytes in; alignment unit.
pub const CMIF_ALIGN: usize = 16;

/// Errors decoding a CMIF header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CmifError {
    /// Raw data too short to contain a CMIF header.
    #[error("CMIF payload too short")]
    TooShort,
    /// The header magic did not match `SFCI`/`SFCO`.
    #[error("invalid CMIF magic: {0:#010x}")]
    BadMagic(u32),
}

/// A decoded CMIF request header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifInHeader {
    /// Interface version.
    pub version: u32,
    /// Command id being invoked.
    pub command_id: u32,
    /// Caller-chosen token (domain/echo).
    pub token: u32,
}

impl CmifInHeader {
    /// Parse the 16-byte in-header from the start of `raw`.
    ///
    /// # Errors
    ///
    /// Returns [`CmifError`] if `raw` is too short or the magic is not `SFCI`.
    pub fn parse(raw: &[u8]) -> Result<Self, CmifError> {
        if raw.len() < CMIF_HEADER_SIZE {
            return Err(CmifError::TooShort);
        }
        let magic = LittleEndian::read_u32(&raw[0..4]);
        if magic != CMIF_IN_MAGIC {
            return Err(CmifError::BadMagic(magic));
        }
        Ok(Self {
            version: LittleEndian::read_u32(&raw[4..8]),
            command_id: LittleEndian::read_u32(&raw[8..12]),
            token: LittleEndian::read_u32(&raw[12..16]),
        })
    }

    /// Write the 16-byte in-header to the start of `out` (which must be >= 16).
    ///
    /// # Panics
    ///
    /// Panics if `out` is shorter than [`CMIF_HEADER_SIZE`].
    pub fn write(&self, out: &mut [u8]) {
        assert!(out.len() >= CMIF_HEADER_SIZE);
        LittleEndian::write_u32(&mut out[0..4], CMIF_IN_MAGIC);
        LittleEndian::write_u32(&mut out[4..8], self.version);
        LittleEndian::write_u32(&mut out[8..12], self.command_id);
        LittleEndian::write_u32(&mut out[12..16], self.token);
    }
}

/// A decoded CMIF response header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifOutHeader {
    /// Interface version.
    pub version: u32,
    /// Result code of the call (0 = success).
    pub result: u32,
    /// Echoed token.
    pub token: u32,
}

impl CmifOutHeader {
    /// Parse the 16-byte out-header from the start of `raw`.
    ///
    /// # Errors
    ///
    /// Returns [`CmifError`] if `raw` is too short or the magic is not `SFCO`.
    pub fn parse(raw: &[u8]) -> Result<Self, CmifError> {
        if raw.len() < CMIF_HEADER_SIZE {
            return Err(CmifError::TooShort);
        }
        let magic = LittleEndian::read_u32(&raw[0..4]);
        if magic != CMIF_OUT_MAGIC {
            return Err(CmifError::BadMagic(magic));
        }
        Ok(Self {
            version: LittleEndian::read_u32(&raw[4..8]),
            result: LittleEndian::read_u32(&raw[8..12]),
            token: LittleEndian::read_u32(&raw[12..16]),
        })
    }

    /// Write the 16-byte out-header to the start of `out` (which must be >= 16).
    ///
    /// # Panics
    ///
    /// Panics if `out` is shorter than [`CMIF_HEADER_SIZE`].
    pub fn write(&self, out: &mut [u8]) {
        assert!(out.len() >= CMIF_HEADER_SIZE);
        LittleEndian::write_u32(&mut out[0..4], CMIF_OUT_MAGIC);
        LittleEndian::write_u32(&mut out[4..8], self.version);
        LittleEndian::write_u32(&mut out[8..12], self.result);
        LittleEndian::write_u32(&mut out[12..16], self.token);
    }
}

/// Build a CMIF request payload: the in-header followed by `args` bytes.
#[must_use]
pub fn build_request(command_id: u32, args: &[u8]) -> Vec<u8> {
    let mut raw = vec![0u8; CMIF_HEADER_SIZE + args.len()];
    CmifInHeader {
        version: 0,
        command_id,
        token: 0,
    }
    .write(&mut raw);
    raw[CMIF_HEADER_SIZE..].copy_from_slice(args);
    raw
}

/// Build a CMIF response payload: the out-header followed by `args` bytes.
#[must_use]
pub fn build_response(result: u32, args: &[u8]) -> Vec<u8> {
    let mut raw = vec![0u8; CMIF_HEADER_SIZE + args.len()];
    CmifOutHeader {
        version: 0,
        result,
        token: 0,
    }
    .write(&mut raw);
    raw[CMIF_HEADER_SIZE..].copy_from_slice(args);
    raw
}

#[cfg(test)]
mod tests {
    use super::{CmifError, CmifInHeader, CmifOutHeader, build_request, build_response};

    #[test]
    fn in_header_round_trips() {
        let h = CmifInHeader {
            version: 1,
            command_id: 0x2A,
            token: 0xBEEF,
        };
        let mut buf = [0u8; 16];
        h.write(&mut buf);
        assert_eq!(CmifInHeader::parse(&buf).unwrap(), h);
        // Magic is 'SFCI'.
        assert_eq!(&buf[0..4], b"SFCI");
    }

    #[test]
    fn out_header_round_trips() {
        let h = CmifOutHeader {
            version: 0,
            result: 0,
            token: 7,
        };
        let mut buf = [0u8; 16];
        h.write(&mut buf);
        assert_eq!(CmifOutHeader::parse(&buf).unwrap(), h);
        assert_eq!(&buf[0..4], b"SFCO");
    }

    #[test]
    fn rejects_bad_magic_and_short() {
        assert_eq!(CmifInHeader::parse(&[0u8; 4]), Err(CmifError::TooShort));
        let bad = [0xFFu8; 16];
        assert!(matches!(
            CmifInHeader::parse(&bad),
            Err(CmifError::BadMagic(_))
        ));
    }

    #[test]
    fn build_request_carries_command_and_args() {
        let raw = build_request(0x10, &[1, 2, 3, 4]);
        let h = CmifInHeader::parse(&raw).unwrap();
        assert_eq!(h.command_id, 0x10);
        assert_eq!(&raw[16..], &[1, 2, 3, 4]);
    }

    #[test]
    fn build_response_carries_result_and_args() {
        let raw = build_response(0, &[9, 9]);
        let h = CmifOutHeader::parse(&raw).unwrap();
        assert_eq!(h.result, 0);
        assert_eq!(&raw[16..], &[9, 9]);
    }
}
