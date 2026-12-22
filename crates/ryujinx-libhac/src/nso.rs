// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NSO (Nintendo Shared Object) parsing.
//!
//! NSO is the main Switch executable format: the `main`, `rtld`, `sdk`, and
//! `subsdk*` files in a program's exefs. It has a 0x100-byte header followed by
//! three segments -- `.text`, `.rodata`, `.data` -- each optionally LZ4-block
//! compressed, plus a `.bss` size. Each segment carries a load (memory) offset
//! and a SHA-256 of its decompressed contents. Corresponds to C#
//! `LibHac.Loader.NsoReader` / Ryujinx `NxStaticObject`.

use crate::crypto::sha256;
use crate::fs::read_u32;

const MAGIC: &[u8; 4] = b"NSO0";
const HEADER_SIZE: usize = 0x100;

/// Errors from parsing an NSO.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NsoError {
    /// The data ended before a required structure could be read.
    #[error("NSO data is truncated")]
    Truncated,
    /// The magic at offset 0 was not `NSO0`.
    #[error("not an NSO (bad magic)")]
    BadMagic,
    /// A compressed segment failed to decompress, or decompressed to the wrong
    /// size.
    #[error("NSO segment decompression failed")]
    Decompress,
}

/// One loaded NSO segment (decompressed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NsoSegment {
    /// Offset of this segment within the loaded image.
    pub memory_offset: u32,
    /// Decompressed segment bytes.
    pub data: Vec<u8>,
    /// SHA-256 of the decompressed segment, as stored in the header.
    pub hash: [u8; 32],
}

/// A parsed NSO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nso {
    /// Build/module id.
    pub module_id: [u8; 32],
    /// Header flags (compression + hash-check bits).
    pub flags: u32,
    /// `.text` segment (executable code).
    pub text: NsoSegment,
    /// `.rodata` segment (read-only data).
    pub rodata: NsoSegment,
    /// `.data` segment (writable data).
    pub data: NsoSegment,
    /// `.bss` (zero-initialised) size in bytes.
    pub bss_size: u32,
}

/// Reads one segment header (`file_off`, `mem_off`, `decompressed_size`) at
/// `seg_off`, its compressed size at `comp_off`, its hash at `hash_off`, and
/// returns the decompressed segment.
fn read_segment(
    data: &[u8],
    seg_off: usize,
    comp_off: usize,
    hash_off: usize,
    compressed: bool,
    use_zbic: bool,
) -> Result<NsoSegment, NsoError> {
    let file_off = read_u32(data, seg_off).ok_or(NsoError::Truncated)? as usize;
    let memory_offset = read_u32(data, seg_off + 0x04).ok_or(NsoError::Truncated)?;
    let decompressed_size = read_u32(data, seg_off + 0x08).ok_or(NsoError::Truncated)? as usize;
    let compressed_size = read_u32(data, comp_off).ok_or(NsoError::Truncated)? as usize;

    let end = file_off
        .checked_add(compressed_size)
        .ok_or(NsoError::Truncated)?;
    let raw = data.get(file_off..end).ok_or(NsoError::Truncated)?;

    let decompressed = if compressed {
        let out = if use_zbic || crate::zbic::is_zbic(raw) {
            crate::zbic::decompress_zbic(raw, decompressed_size)
                .map_err(|_| NsoError::Decompress)?
        } else {
            lz4_flex::block::decompress(raw, decompressed_size).map_err(|_| NsoError::Decompress)?
        };
        if out.len() != decompressed_size {
            return Err(NsoError::Decompress);
        }
        out
    } else {
        raw.to_vec()
    };

    let hash = data
        .get(hash_off..hash_off + 0x20)
        .and_then(|s| s.try_into().ok())
        .ok_or(NsoError::Truncated)?;

    Ok(NsoSegment {
        memory_offset,
        data: decompressed,
        hash,
    })
}

impl Nso {
    /// Parses an NSO from the start of `data`, decompressing its segments.
    ///
    /// Supports both Switch 1 LZ4-block segments and Switch 2 / HOS 22.0.0+
    /// `ZBIC`-compressed segments (`flags & 0x80`).
    ///
    /// # Errors
    ///
    /// Returns an [`NsoError`] if the magic is wrong, the data is truncated, or
    /// a compressed segment fails to decompress.
    pub fn read(data: &[u8]) -> Result<Self, NsoError> {
        if data.len() < HEADER_SIZE {
            return Err(NsoError::Truncated);
        }
        if &data[0..4] != MAGIC {
            return Err(NsoError::BadMagic);
        }
        let flags = read_u32(data, 0x0C).ok_or(NsoError::Truncated)?;
        let use_zbic = flags & 0x80 != 0;

        let text = read_segment(data, 0x10, 0x60, 0xA0, flags & 0x1 != 0, use_zbic)?;
        let rodata = read_segment(data, 0x20, 0x64, 0xC0, flags & 0x2 != 0, use_zbic)?;
        let segdata = read_segment(data, 0x30, 0x68, 0xE0, flags & 0x4 != 0, use_zbic)?;

        let bss_size = read_u32(data, 0x3C).ok_or(NsoError::Truncated)?;
        let module_id = data
            .get(0x40..0x60)
            .and_then(|s| s.try_into().ok())
            .ok_or(NsoError::Truncated)?;

        Ok(Self {
            module_id,
            flags,
            text,
            rodata,
            data: segdata,
            bss_size,
        })
    }

    /// Lays the segments out at their memory offsets, followed by zeroed `.bss`,
    /// producing the loadable image.
    #[must_use]
    pub fn image(&self) -> Vec<u8> {
        let data_end = self.data.memory_offset as usize + self.data.data.len();
        let total = data_end + self.bss_size as usize;
        let mut image = vec![0u8; total];
        for seg in [&self.text, &self.rodata, &self.data] {
            let start = seg.memory_offset as usize;
            if let Some(dst) = image.get_mut(start..start + seg.data.len()) {
                dst.copy_from_slice(&seg.data);
            }
        }
        image
    }

    /// Verifies each segment whose hash-check flag is set against the SHA-256
    /// stored in the header. Returns `true` if all checked segments match.
    #[must_use]
    pub fn verify_hashes(&self) -> bool {
        let checks = [
            (self.flags & 0x08 != 0, &self.text),
            (self.flags & 0x10 != 0, &self.rodata),
            (self.flags & 0x20 != 0, &self.data),
        ];
        checks
            .iter()
            .filter(|(enabled, _)| *enabled)
            .all(|(_, seg)| sha256(&seg.data) == seg.hash)
    }
}

#[cfg(test)]
mod tests {
    use super::{Nso, NsoError};
    use crate::crypto::sha256;

    fn put(buf: &mut [u8], off: usize, bytes: &[u8]) {
        buf[off..off + bytes.len()].copy_from_slice(bytes);
    }

    /// Builds an NSO with a compressed `.text` and uncompressed `.rodata`/`.data`,
    /// with hash-check enabled for all three.
    #[allow(clippy::cast_possible_truncation)]
    fn build_nso() -> Vec<u8> {
        let text = b"executable code goes here, repeated repeated repeated".to_vec();
        let rodata = b"readonly".to_vec();
        let data = b"writable".to_vec();
        let text_comp = lz4_flex::block::compress(&text);

        let mut header = vec![0u8; 0x100];
        put(&mut header, 0x00, b"NSO0");
        put(
            &mut header,
            0x0C,
            &(0x01u32 | 0x08 | 0x10 | 0x20).to_le_bytes(),
        ); // text compressed; all hash-checked

        let text_file = 0x100u32;
        let rodata_file = text_file + text_comp.len() as u32;
        let data_file = rodata_file + rodata.len() as u32;

        // .text segment header @0x10, compressed size @0x60, hash @0xA0
        put(&mut header, 0x10, &text_file.to_le_bytes());
        put(&mut header, 0x14, &0u32.to_le_bytes()); // mem off
        put(&mut header, 0x18, &(text.len() as u32).to_le_bytes()); // decompressed
        put(&mut header, 0x60, &(text_comp.len() as u32).to_le_bytes());
        put(&mut header, 0xA0, &sha256(&text));

        // .rodata @0x20, comp size @0x64, hash @0xC0
        put(&mut header, 0x20, &rodata_file.to_le_bytes());
        put(&mut header, 0x24, &0x1000u32.to_le_bytes());
        put(&mut header, 0x28, &(rodata.len() as u32).to_le_bytes());
        put(&mut header, 0x64, &(rodata.len() as u32).to_le_bytes());
        put(&mut header, 0xC0, &sha256(&rodata));

        // .data @0x30, comp size @0x68, hash @0xE0
        put(&mut header, 0x30, &data_file.to_le_bytes());
        put(&mut header, 0x34, &0x2000u32.to_le_bytes());
        put(&mut header, 0x38, &(data.len() as u32).to_le_bytes());
        put(&mut header, 0x68, &(data.len() as u32).to_le_bytes());
        put(&mut header, 0xE0, &sha256(&data));

        put(&mut header, 0x3C, &0x100u32.to_le_bytes()); // bss

        let mut out = header;
        out.extend_from_slice(&text_comp);
        out.extend_from_slice(&rodata);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn parses_and_decompresses_segments() {
        let nso = Nso::read(&build_nso()).unwrap();
        assert_eq!(
            nso.text.data,
            b"executable code goes here, repeated repeated repeated"
        );
        assert_eq!(nso.rodata.data, b"readonly");
        assert_eq!(nso.data.data, b"writable");
        assert_eq!(nso.bss_size, 0x100);
        assert!(nso.verify_hashes());
    }

    #[test]
    fn image_places_segments_at_offsets() {
        let nso = Nso::read(&build_nso()).unwrap();
        let image = nso.image();
        // data segment at 0x2000, then bss 0x100.
        assert_eq!(image.len(), 0x2000 + "writable".len() + 0x100);
        assert_eq!(&image[0x1000..0x1000 + 8], b"readonly");
        assert_eq!(&image[0x2000..0x2000 + 8], b"writable");
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bad = vec![0u8; 0x100];
        bad[0..4].copy_from_slice(b"XXXX");
        assert_eq!(Nso::read(&bad).unwrap_err(), NsoError::BadMagic);
        assert_eq!(Nso::read(&[0u8; 0x10]).unwrap_err(), NsoError::Truncated);
    }
}
