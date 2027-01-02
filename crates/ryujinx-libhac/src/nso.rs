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

/// Largest memory image an executable may describe (2 GiB). Retail modules stay
/// far below it; header fields alone can ask for more than 8 GiB.
pub const MAX_IMAGE_SIZE: usize = 0x8000_0000;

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
    /// The segments and `.bss` span more than [`MAX_IMAGE_SIZE`].
    #[error("NSO image is too large")]
    ImageTooLarge,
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

/// Size of an image holding `.text`, `.rodata` and `.data`, each given as
/// `(memory_offset, size)`, with `.bss` directly after `.data`. Headers may
/// place the segments in any order.
pub(crate) fn image_extent(
    text: (u32, usize),
    rodata: (u32, usize),
    data: (u32, usize),
    bss_size: u32,
) -> usize {
    let end = |(offset, size): (u32, usize)| (offset as usize).saturating_add(size);
    end(text)
        .max(end(rodata))
        .max(end(data).saturating_add(bss_size as usize))
}

/// Reads the `(memory_offset, size)` the segment header at `seg_off` describes,
/// without decompressing it.
fn segment_extent(
    data: &[u8],
    seg_off: usize,
    comp_off: usize,
    compressed: bool,
) -> Result<(u32, usize), NsoError> {
    let memory_offset = read_u32(data, seg_off + 0x04).ok_or(NsoError::Truncated)?;
    let size_off = if compressed { seg_off + 0x08 } else { comp_off };
    let size = read_u32(data, size_off).ok_or(NsoError::Truncated)? as usize;
    Ok((memory_offset, size))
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
        if use_zbic || crate::zbic::is_zbic(raw) {
            crate::zbic::decompress_zbic(raw, decompressed_size)
                .map_err(|_| NsoError::Decompress)?
        } else {
            crate::zbic::decompress_lz4_block(raw, decompressed_size).ok_or(NsoError::Decompress)?
        }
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
    /// Returns an [`NsoError`] if the magic is wrong, the data is truncated, a
    /// compressed segment fails to decompress, or the image would exceed
    /// [`MAX_IMAGE_SIZE`].
    pub fn read(data: &[u8]) -> Result<Self, NsoError> {
        if data.len() < HEADER_SIZE {
            return Err(NsoError::Truncated);
        }
        if &data[0..4] != MAGIC {
            return Err(NsoError::BadMagic);
        }
        let flags = read_u32(data, 0x0C).ok_or(NsoError::Truncated)?;
        let use_zbic = flags & 0x80 != 0;
        let bss_size = read_u32(data, 0x3C).ok_or(NsoError::Truncated)?;

        // Checked before decompressing, since these sizes drive allocations.
        let image_size = image_extent(
            segment_extent(data, 0x10, 0x60, flags & 0x1 != 0)?,
            segment_extent(data, 0x20, 0x64, flags & 0x2 != 0)?,
            segment_extent(data, 0x30, 0x68, flags & 0x4 != 0)?,
            bss_size,
        );
        if image_size > MAX_IMAGE_SIZE {
            return Err(NsoError::ImageTooLarge);
        }

        let text = read_segment(data, 0x10, 0x60, 0xA0, flags & 0x1 != 0, use_zbic)?;
        let rodata = read_segment(data, 0x20, 0x64, 0xC0, flags & 0x2 != 0, use_zbic)?;
        let segdata = read_segment(data, 0x30, 0x68, 0xE0, flags & 0x4 != 0, use_zbic)?;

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

    /// Size in bytes of [`Self::image`]: the furthest segment end, including
    /// `.bss`. At most [`MAX_IMAGE_SIZE`] for an NSO from [`Self::read`].
    #[must_use]
    pub fn image_size(&self) -> usize {
        let extent = |seg: &NsoSegment| (seg.memory_offset, seg.data.len());
        image_extent(
            extent(&self.text),
            extent(&self.rodata),
            extent(&self.data),
            self.bss_size,
        )
    }

    /// Lays the segments out at their memory offsets, followed by zeroed `.bss`,
    /// producing the loadable image.
    #[must_use]
    pub fn image(&self) -> Vec<u8> {
        let mut image = vec![0u8; self.image_size()];
        for seg in [&self.text, &self.rodata, &self.data] {
            let start = seg.memory_offset as usize;
            image[start..start + seg.data.len()].copy_from_slice(&seg.data);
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
    use super::{MAX_IMAGE_SIZE, Nso, NsoError};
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
    fn image_keeps_segments_placed_after_data() {
        let mut raw = build_nso();
        put(&mut raw, 0x14, &0x5000u32.to_le_bytes()); // .text after .data + .bss
        let nso = Nso::read(&raw).unwrap();
        let image = nso.image();
        assert_eq!(image.len(), 0x5000 + nso.text.data.len());
        assert_eq!(image.len(), nso.image_size());
        assert_eq!(&image[0x5000..], nso.text.data.as_slice());
        assert_eq!(&image[0x1000..0x1008], b"readonly");
        assert_eq!(&image[0x2000..0x2008], b"writable");
    }

    #[test]
    fn rejects_images_over_the_size_limit() {
        // .text/.rodata/.data memory offsets, .text decompressed size, .bss.
        for field in [0x14, 0x24, 0x34, 0x18, 0x3C] {
            for value in [0x8000_0001u32, u32::MAX] {
                let mut raw = build_nso();
                put(&mut raw, field, &value.to_le_bytes());
                assert_eq!(Nso::read(&raw).unwrap_err(), NsoError::ImageTooLarge);
            }
        }

        // The limit itself is allowed.
        let mut raw = build_nso();
        let bss = MAX_IMAGE_SIZE - 0x2000 - "writable".len();
        put(&mut raw, 0x3C, &u32::try_from(bss).unwrap().to_le_bytes());
        assert_eq!(Nso::read(&raw).unwrap().image_size(), MAX_IMAGE_SIZE);
    }

    #[test]
    fn rejects_segment_that_cannot_expand_to_its_declared_size() {
        let mut raw = build_nso();
        put(&mut raw, 0x18, &0x7000_0000u32.to_le_bytes());
        assert_eq!(Nso::read(&raw).unwrap_err(), NsoError::Decompress);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bad = vec![0u8; 0x100];
        bad[0..4].copy_from_slice(b"XXXX");
        assert_eq!(Nso::read(&bad).unwrap_err(), NsoError::BadMagic);
        assert_eq!(Nso::read(&[0u8; 0x10]).unwrap_err(), NsoError::Truncated);
    }
}
