// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! KIP (Kernel Initial Process) parsing.
//!
//! KIPs are the built-in sysmodules (FS, Loader, SM, …) shipped inside the
//! kernel's INI1 package. A KIP1 has a 0x100-byte header (name, program id,
//! flags, six segment headers, kernel capabilities) followed by `.text`,
//! `.rodata`, and `.data` segments, each optionally compressed with Nintendo's
//! "BLZ" backwards LZ. The BLZ decompressor is a faithful port of hactool's
//! `kip1_blz_uncompress`. Corresponds to C# `LibHac.Loader.KipReader`.

use crate::fs::{read_u32, read_u64};

const MAGIC: &[u8; 4] = b"KIP1";
const HEADER_SIZE: usize = 0x100;
const SECTION_HEADER_OFFSET: usize = 0x20;
const SECTION_HEADER_SIZE: usize = 0x10;
const CAPABILITIES_OFFSET: usize = 0x80;
const CAPABILITY_COUNT: usize = 0x20;

/// Errors from parsing a KIP.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum KipError {
    /// The data ended before a required structure could be read.
    #[error("KIP data is truncated")]
    Truncated,
    /// The magic at offset 0 was not `KIP1`.
    #[error("not a KIP (bad magic)")]
    BadMagic,
    /// A BLZ-compressed segment failed to decompress.
    #[error("KIP segment BLZ decompression failed")]
    Decompress,
}

/// One decompressed KIP segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KipSegment {
    /// Offset of this segment within the loaded image.
    pub memory_offset: u32,
    /// Decompressed segment bytes.
    pub data: Vec<u8>,
}

/// A parsed KIP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kip {
    /// Module name (e.g. `FS`).
    pub name: String,
    /// Program id (title id).
    pub program_id: u64,
    /// Version.
    pub version: u32,
    /// Main-thread priority.
    pub main_thread_priority: u8,
    /// Default core id.
    pub default_core: u8,
    /// Raw flags byte.
    pub flags: u8,
    /// `true` if the process runs 64-bit code.
    pub is_64bit: bool,
    /// `.text` segment.
    pub text: KipSegment,
    /// `.rodata` segment.
    pub rodata: KipSegment,
    /// `.data` segment.
    pub data: KipSegment,
    /// `.bss` size in bytes.
    pub bss_size: u32,
    /// Kernel-capability descriptors (32 entries).
    pub kernel_capabilities: Vec<u32>,
}

/// A KIP section header: `(out_offset, decompressed_size, compressed_size)`.
struct SectionHeader {
    out_offset: u32,
    decompressed_size: u32,
    compressed_size: u32,
}

fn read_section_header(data: &[u8], index: usize) -> Result<SectionHeader, KipError> {
    let base = SECTION_HEADER_OFFSET + index * SECTION_HEADER_SIZE;
    Ok(SectionHeader {
        out_offset: read_u32(data, base).ok_or(KipError::Truncated)?,
        decompressed_size: read_u32(data, base + 4).ok_or(KipError::Truncated)?,
        compressed_size: read_u32(data, base + 8).ok_or(KipError::Truncated)?,
    })
}

impl Kip {
    /// Parses a KIP from the start of `data`, decompressing BLZ segments.
    ///
    /// # Errors
    ///
    /// Returns a [`KipError`] if the magic is wrong, the data is truncated, or a
    /// segment fails to decompress.
    pub fn read(data: &[u8]) -> Result<Self, KipError> {
        if data.len() < HEADER_SIZE {
            return Err(KipError::Truncated);
        }
        if &data[0..4] != MAGIC {
            return Err(KipError::BadMagic);
        }

        let name_bytes = &data[0x04..0x10];
        let name_end = name_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_bytes.len());
        let name = String::from_utf8_lossy(&name_bytes[..name_end]).into_owned();

        let program_id = read_u64(data, 0x10).ok_or(KipError::Truncated)?;
        let version = read_u32(data, 0x18).ok_or(KipError::Truncated)?;
        let main_thread_priority = data[0x1C];
        let default_core = data[0x1D];
        let flags = data[0x1F];

        let sections: [SectionHeader; 4] = [
            read_section_header(data, 0)?,
            read_section_header(data, 1)?,
            read_section_header(data, 2)?,
            read_section_header(data, 3)?,
        ];

        let mut kernel_capabilities = Vec::with_capacity(CAPABILITY_COUNT);
        for i in 0..CAPABILITY_COUNT {
            kernel_capabilities
                .push(read_u32(data, CAPABILITIES_OFFSET + i * 4).ok_or(KipError::Truncated)?);
        }

        // Segments follow the header, packed by compressed size.
        let mut file_off = HEADER_SIZE;
        let mut segments = Vec::with_capacity(3);
        for (i, section) in sections.iter().take(3).enumerate() {
            let comp = section.compressed_size as usize;
            let out = section.decompressed_size as usize;
            let end = file_off.checked_add(comp).ok_or(KipError::Truncated)?;
            let raw = data.get(file_off..end).ok_or(KipError::Truncated)?;
            let decompressed = if flags & (1 << i) != 0 {
                blz_decompress(raw, out)?
            } else {
                raw.to_vec()
            };
            segments.push(KipSegment {
                memory_offset: section.out_offset,
                data: decompressed,
            });
            file_off = end;
        }

        let mut segments = segments.into_iter();
        let text = segments.next().ok_or(KipError::Truncated)?;
        let rodata = segments.next().ok_or(KipError::Truncated)?;
        let data_seg = segments.next().ok_or(KipError::Truncated)?;

        Ok(Self {
            name,
            program_id,
            version,
            main_thread_priority,
            default_core,
            flags,
            is_64bit: flags & 0x08 != 0,
            text,
            rodata,
            data: data_seg,
            bss_size: sections[3].decompressed_size,
            kernel_capabilities,
        })
    }
}

/// Decompresses a BLZ-compressed segment into a buffer of `decompressed_size`.
///
/// Faithful port of hactool `kip1_blz_uncompress`: the compressed bytes are
/// placed at the front of the output buffer and expanded in place, reading
/// control/back-reference bytes from the end of the compressed region and
/// writing decompressed bytes from the end of the output region. A footer in the
/// last 12 bytes gives the compressed-region size, header size, and additional
/// (expansion) size.
fn blz_decompress(compressed: &[u8], decompressed_size: usize) -> Result<Vec<u8>, KipError> {
    let comp_size = compressed.len();
    if comp_size > decompressed_size {
        return Err(KipError::Decompress);
    }
    let mut dest = vec![0u8; decompressed_size];
    dest.get_mut(..comp_size)
        .ok_or(KipError::Decompress)?
        .copy_from_slice(compressed);
    if comp_size < 12 {
        // No BLZ footer; the data is effectively stored verbatim.
        return Ok(dest);
    }

    let cmp_and_hdr_size = read_u32(&dest, comp_size - 12).ok_or(KipError::Decompress)? as usize;
    let header_size = read_u32(&dest, comp_size - 8).ok_or(KipError::Decompress)? as usize;
    let addl_size = read_u32(&dest, comp_size - 4).ok_or(KipError::Decompress)? as usize;

    let cmp_start = comp_size
        .checked_sub(cmp_and_hdr_size)
        .ok_or(KipError::Decompress)?;
    let mut cmp_ofs = cmp_and_hdr_size
        .checked_sub(header_size)
        .ok_or(KipError::Decompress)?;
    let mut out_ofs = cmp_and_hdr_size
        .checked_add(addl_size)
        .ok_or(KipError::Decompress)?;
    if cmp_start.checked_add(out_ofs).ok_or(KipError::Decompress)? > decompressed_size {
        return Err(KipError::Decompress);
    }

    let at = |dest: &[u8], idx: usize| -> Result<u8, KipError> {
        cmp_start
            .checked_add(idx)
            .and_then(|i| dest.get(i).copied())
            .ok_or(KipError::Decompress)
    };

    while out_ofs > 0 {
        cmp_ofs = cmp_ofs.checked_sub(1).ok_or(KipError::Decompress)?;
        let mut control = at(&dest, cmp_ofs)?;
        for _ in 0..8 {
            if control & 0x80 != 0 {
                cmp_ofs = cmp_ofs.checked_sub(2).ok_or(KipError::Decompress)?;
                let lo = u16::from(at(&dest, cmp_ofs)?);
                let hi = u16::from(at(&dest, cmp_ofs + 1)?);
                let seg_val = (hi << 8) | lo;
                let mut seg_size = ((seg_val >> 12) & 0xF) as usize + 3;
                let seg_ofs = (seg_val & 0x0FFF) as usize + 3;
                if out_ofs < seg_size {
                    seg_size = out_ofs;
                }
                out_ofs -= seg_size;
                for j in 0..seg_size {
                    let byte = at(&dest, out_ofs + j + seg_ofs)?;
                    let dest_idx = cmp_start
                        .checked_add(out_ofs + j)
                        .ok_or(KipError::Decompress)?;
                    *dest.get_mut(dest_idx).ok_or(KipError::Decompress)? = byte;
                }
            } else {
                out_ofs = out_ofs.checked_sub(1).ok_or(KipError::Decompress)?;
                cmp_ofs = cmp_ofs.checked_sub(1).ok_or(KipError::Decompress)?;
                let byte = at(&dest, cmp_ofs)?;
                let dest_idx = cmp_start.checked_add(out_ofs).ok_or(KipError::Decompress)?;
                *dest.get_mut(dest_idx).ok_or(KipError::Decompress)? = byte;
            }
            control <<= 1;
            if out_ofs == 0 {
                break;
            }
        }
    }
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::{Kip, KipError};

    #[allow(clippy::cast_possible_truncation)]
    fn build_uncompressed_kip() -> Vec<u8> {
        let text = b"text".to_vec();
        let rodata = b"rodata!!".to_vec();
        let data = b"data".to_vec();

        let mut buf = vec![0u8; 0x100];
        buf[0x00..0x04].copy_from_slice(b"KIP1");
        buf[0x04..0x06].copy_from_slice(b"FS");
        buf[0x10..0x18].copy_from_slice(&0x0100_0000_0000_0000u64.to_le_bytes());
        buf[0x1C] = 30; // priority
        buf[0x1D] = 3; // core
        buf[0x1F] = 0x08; // 64-bit, no compression

        // Section headers: text(0), ro(1), data(2), bss(3).
        let put_sec = |buf: &mut [u8], i: usize, out_off: u32, out_size: u32, comp: u32| {
            let b = 0x20 + i * 0x10;
            buf[b..b + 4].copy_from_slice(&out_off.to_le_bytes());
            buf[b + 4..b + 8].copy_from_slice(&out_size.to_le_bytes());
            buf[b + 8..b + 12].copy_from_slice(&comp.to_le_bytes());
        };
        put_sec(&mut buf, 0, 0, text.len() as u32, text.len() as u32);
        put_sec(
            &mut buf,
            1,
            0x1000,
            rodata.len() as u32,
            rodata.len() as u32,
        );
        put_sec(&mut buf, 2, 0x2000, data.len() as u32, data.len() as u32);
        put_sec(&mut buf, 3, 0x3000, 0x4000, 0); // bss

        buf.extend_from_slice(&text);
        buf.extend_from_slice(&rodata);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn parses_uncompressed_kip() {
        let kip = Kip::read(&build_uncompressed_kip()).unwrap();
        assert_eq!(kip.name, "FS");
        assert_eq!(kip.program_id, 0x0100_0000_0000_0000);
        assert!(kip.is_64bit);
        assert_eq!(kip.text.data, b"text");
        assert_eq!(kip.rodata.data, b"rodata!!");
        assert_eq!(kip.data.data, b"data");
        assert_eq!(kip.bss_size, 0x4000);
        assert_eq!(kip.kernel_capabilities.len(), 0x20);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut bad = build_uncompressed_kip();
        bad[0] = b'X';
        assert_eq!(Kip::read(&bad).unwrap_err(), KipError::BadMagic);
        assert_eq!(Kip::read(&[0u8; 0x40]).unwrap_err(), KipError::Truncated);
    }
}
