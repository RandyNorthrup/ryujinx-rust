// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NRO parsing.
//!
//! NRO is the relocatable homebrew executable format loaded by `ldr:ro`. Unlike
//! NSO its `.text`/`.rodata`/`.data` segments are stored uncompressed and
//! contiguously after a 0x80-byte header; an optional `ASET` asset blob (icon,
//! NACP, `RomFS`) may follow the NRO image. Corresponds to C#
//! `Ryujinx.HLE.Loaders.Executables.NroExecutable`.

use crate::fs::{read_u32, read_u64};
use crate::nso::{MAX_IMAGE_SIZE, image_extent};

const MAGIC: &[u8; 4] = b"NRO0";
const ASET_MAGIC: &[u8; 4] = b"ASET";
const HEADER_SIZE: usize = 0x80;

/// Optional trailing `ASET` asset blob slices (homebrew icon, NACP, `RomFS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NroAssets<'a> {
    /// JPEG icon bytes, if present.
    pub icon: Option<&'a [u8]>,
    /// `control.nacp` bytes, if present.
    pub nacp: Option<&'a [u8]>,
    /// Embedded `RomFS` image bytes, if present.
    pub romfs: Option<&'a [u8]>,
}

/// Errors from parsing an NRO.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NroError {
    /// The data ended before a required structure could be read.
    #[error("NRO data is truncated")]
    Truncated,
    /// The magic at offset 0x10 was not `NRO0`.
    #[error("not an NRO (bad magic)")]
    BadMagic,
    /// The segments and `.bss` span more than [`MAX_IMAGE_SIZE`].
    #[error("NRO image is too large")]
    ImageTooLarge,
}

/// One NRO segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroSegment {
    /// Offset of this segment within the loaded image (equal to its file
    /// offset, since NRO segments are uncompressed and contiguous).
    pub memory_offset: u32,
    /// Segment bytes.
    pub data: Vec<u8>,
}

/// A parsed NRO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nro {
    /// Build/module id.
    pub module_id: [u8; 32],
    /// Total NRO image size (header + segments), excluding any trailing asset.
    pub size: u32,
    /// `.text` segment.
    pub text: NroSegment,
    /// `.rodata` segment.
    pub rodata: NroSegment,
    /// `.data` segment.
    pub data: NroSegment,
    /// `.bss` size in bytes.
    pub bss_size: u32,
}

/// Reads one `(file_offset, size)` segment header at `seg_off` and copies the
/// segment bytes from `data`.
fn read_segment(data: &[u8], seg_off: usize) -> Result<NroSegment, NroError> {
    let file_offset = read_u32(data, seg_off).ok_or(NroError::Truncated)?;
    let size = read_u32(data, seg_off + 4).ok_or(NroError::Truncated)? as usize;
    let start = file_offset as usize;
    let end = start.checked_add(size).ok_or(NroError::Truncated)?;
    let bytes = data.get(start..end).ok_or(NroError::Truncated)?.to_vec();
    Ok(NroSegment {
        memory_offset: file_offset,
        data: bytes,
    })
}

impl Nro {
    /// Parses an NRO from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns an [`NroError`] if the magic is wrong, the data is truncated, or
    /// the image would exceed [`MAX_IMAGE_SIZE`].
    pub fn read(data: &[u8]) -> Result<Self, NroError> {
        if data.len() < HEADER_SIZE {
            return Err(NroError::Truncated);
        }
        if &data[0x10..0x14] != MAGIC {
            return Err(NroError::BadMagic);
        }
        let size = read_u32(data, 0x18).ok_or(NroError::Truncated)?;

        let text = read_segment(data, 0x20)?;
        let rodata = read_segment(data, 0x28)?;
        let segdata = read_segment(data, 0x30)?;
        let bss_size = read_u32(data, 0x38).ok_or(NroError::Truncated)?;
        let module_id = data
            .get(0x40..0x60)
            .and_then(|s| s.try_into().ok())
            .ok_or(NroError::Truncated)?;

        let nro = Self {
            module_id,
            size,
            text,
            rodata,
            data: segdata,
            bss_size,
        };
        if nro.image_size() > MAX_IMAGE_SIZE {
            return Err(NroError::ImageTooLarge);
        }
        Ok(nro)
    }

    /// Size in bytes of [`Self::image`]: the furthest segment end, including
    /// `.bss`. At most [`MAX_IMAGE_SIZE`] for an NRO from [`Self::read`].
    #[must_use]
    pub fn image_size(&self) -> usize {
        let extent = |seg: &NroSegment| (seg.memory_offset, seg.data.len());
        image_extent(
            extent(&self.text),
            extent(&self.rodata),
            extent(&self.data),
            self.bss_size,
        )
    }

    /// Lays the segments out at their memory offsets followed by zeroed `.bss`,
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

    /// Parses the optional trailing `ASET` asset blob (icon, NACP, `RomFS`)
    /// immediately following the NRO image in `data`.
    #[must_use]
    pub fn assets<'a>(&self, data: &'a [u8]) -> Option<NroAssets<'a>> {
        let base = self.size as usize;
        let blob = data.get(base..)?;
        if blob.len() < 0x38 || &blob[0..4] != ASET_MAGIC {
            return None;
        }
        let slice_at = |off_pos: usize, sz_pos: usize| -> Option<&'a [u8]> {
            let off = usize::try_from(read_u64(blob, off_pos)?).ok()?;
            let sz = usize::try_from(read_u64(blob, sz_pos)?).ok()?;
            if sz == 0 {
                return None;
            }
            blob.get(off..off.checked_add(sz)?)
        };
        Some(NroAssets {
            icon: slice_at(0x08, 0x10),
            nacp: slice_at(0x18, 0x20),
            romfs: slice_at(0x28, 0x30),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Nro, NroError};

    #[allow(clippy::cast_possible_truncation)]
    fn build_nro() -> Vec<u8> {
        let text = b"text-segment".to_vec();
        let rodata = b"rodata".to_vec();
        let data = b"data!".to_vec();

        let text_off = 0x80u32;
        let rodata_off = text_off + text.len() as u32;
        let data_off = rodata_off + rodata.len() as u32;
        let total = data_off as usize + data.len();

        let mut buf = vec![0u8; 0x80];
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        buf[0x18..0x1C].copy_from_slice(&(total as u32).to_le_bytes());
        buf[0x20..0x24].copy_from_slice(&text_off.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&(text.len() as u32).to_le_bytes());
        buf[0x28..0x2C].copy_from_slice(&rodata_off.to_le_bytes());
        buf[0x2C..0x30].copy_from_slice(&(rodata.len() as u32).to_le_bytes());
        buf[0x30..0x34].copy_from_slice(&data_off.to_le_bytes());
        buf[0x34..0x38].copy_from_slice(&(data.len() as u32).to_le_bytes());
        buf[0x38..0x3C].copy_from_slice(&0x200u32.to_le_bytes()); // bss
        buf[0x40..0x60].copy_from_slice(&[0x5A; 0x20]); // module id

        buf.extend_from_slice(&text);
        buf.extend_from_slice(&rodata);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn parses_segments() {
        let nro = Nro::read(&build_nro()).unwrap();
        assert_eq!(nro.text.data, b"text-segment");
        assert_eq!(nro.rodata.data, b"rodata");
        assert_eq!(nro.data.data, b"data!");
        assert_eq!(nro.bss_size, 0x200);
        assert_eq!(nro.module_id, [0x5A; 0x20]);
    }

    #[test]
    fn image_lays_out_contiguously() {
        let nro = Nro::read(&build_nro()).unwrap();
        let image = nro.image();
        // Segments load at their file offsets (text at 0x80), past the header.
        assert_eq!(&image[0x80..0x80 + 12], b"text-segment");
        assert_eq!(&image[0x80 + 12..0x80 + 18], b"rodata");
        assert_eq!(image.len(), 0x80 + 12 + 6 + 5 + 0x200);
    }

    #[test]
    fn image_keeps_segments_placed_after_data() {
        // Swap the .text and .data headers, leaving .data first in the image.
        let mut raw = build_nro();
        let (text, data) = (raw[0x20..0x28].to_vec(), raw[0x30..0x38].to_vec());
        raw[0x20..0x28].copy_from_slice(&data);
        raw[0x30..0x38].copy_from_slice(&text);
        raw[0x38..0x3C].copy_from_slice(&0u32.to_le_bytes());

        let nro = Nro::read(&raw).unwrap();
        let image = nro.image();
        assert_eq!(image.len(), nro.image_size());
        assert_eq!(&image[0x80..], b"text-segmentrodatadata!");
    }

    #[test]
    fn rejects_images_over_the_size_limit() {
        for bss in [0x8000_0000u32, u32::MAX] {
            let mut raw = build_nro();
            raw[0x38..0x3C].copy_from_slice(&bss.to_le_bytes());
            assert_eq!(Nro::read(&raw).unwrap_err(), NroError::ImageTooLarge);
        }
        // Segments are stored uncompressed, so their sizes are bounded by the file.
        let mut raw = build_nro();
        raw[0x20..0x24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(Nro::read(&raw).unwrap_err(), NroError::Truncated);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bad = build_nro();
        bad[0x10] = b'X';
        assert_eq!(Nro::read(&bad).unwrap_err(), NroError::BadMagic);
        assert_eq!(Nro::read(&[0u8; 0x20]).unwrap_err(), NroError::Truncated);
    }
}
