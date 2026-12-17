// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Minimal ELF64 parsing.
//!
//! Switch homebrew is built as little-endian `AArch64` ELF64 before conversion
//! to NRO/NSO; this parser reads the ELF header and program (segment) headers,
//! which is what a loader needs to map `PT_LOAD` segments. Only 64-bit
//! little-endian ELF is supported (covers `AArch64` and the host's own binaries).

use crate::fs::{read_u16, read_u32, read_u64};

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELF_HEADER_SIZE: usize = 0x40;
const PROGRAM_HEADER_SIZE: usize = 0x38;

/// `PT_LOAD`: a segment to be loaded into memory.
pub const PT_LOAD: u32 = 1;
/// `EM_AARCH64`: the ARM 64-bit machine type used by Switch executables.
pub const EM_AARCH64: u16 = 0xB7;

/// Errors from parsing an ELF.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ElfError {
    /// The data ended before a required structure could be read.
    #[error("ELF data is truncated")]
    Truncated,
    /// The magic at offset 0 was not `\x7fELF`.
    #[error("not an ELF (bad magic)")]
    BadMagic,
    /// The ELF is not 64-bit little-endian.
    #[error("unsupported ELF (only 64-bit little-endian is supported)")]
    Unsupported,
}

/// One ELF program header (segment).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramHeader {
    /// Segment type (e.g. [`PT_LOAD`]).
    pub p_type: u32,
    /// Segment flags (read/write/execute).
    pub flags: u32,
    /// Offset of the segment in the file.
    pub offset: u64,
    /// Virtual address the segment loads at.
    pub virtual_addr: u64,
    /// Size of the segment in the file.
    pub file_size: u64,
    /// Size of the segment in memory (>= `file_size`; the rest is zero).
    pub mem_size: u64,
}

/// A parsed ELF64 header plus its program headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Elf {
    /// Object file type (`e_type`).
    pub e_type: u16,
    /// Target machine (`e_machine`, e.g. [`EM_AARCH64`]).
    pub machine: u16,
    /// Entry-point virtual address.
    pub entry: u64,
    /// Program headers (segments).
    pub segments: Vec<ProgramHeader>,
}

impl Elf {
    /// Parses an ELF64 little-endian file from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns [`ElfError::BadMagic`] if the magic is wrong, [`ElfError::Unsupported`]
    /// if it is not 64-bit little-endian, or [`ElfError::Truncated`] if a field is
    /// out of bounds.
    pub fn read(data: &[u8]) -> Result<Self, ElfError> {
        if data.len() < ELF_HEADER_SIZE {
            return Err(ElfError::Truncated);
        }
        if &data[0..4] != ELF_MAGIC {
            return Err(ElfError::BadMagic);
        }
        // e_ident[EI_CLASS] == 2 (64-bit), e_ident[EI_DATA] == 1 (little-endian).
        if data[4] != 2 || data[5] != 1 {
            return Err(ElfError::Unsupported);
        }

        let e_type = read_u16(data, 0x10).ok_or(ElfError::Truncated)?;
        let machine = read_u16(data, 0x12).ok_or(ElfError::Truncated)?;
        let entry = read_u64(data, 0x18).ok_or(ElfError::Truncated)?;
        let phoff = usize::try_from(read_u64(data, 0x20).ok_or(ElfError::Truncated)?)
            .map_err(|_| ElfError::Truncated)?;
        let phentsize = read_u16(data, 0x36).ok_or(ElfError::Truncated)? as usize;
        let phnum = read_u16(data, 0x38).ok_or(ElfError::Truncated)? as usize;

        if phnum != 0 && phentsize < PROGRAM_HEADER_SIZE {
            return Err(ElfError::Unsupported);
        }

        let mut segments = Vec::with_capacity(phnum);
        for i in 0..phnum {
            let base = phoff
                .checked_add(i.checked_mul(phentsize).ok_or(ElfError::Truncated)?)
                .ok_or(ElfError::Truncated)?;
            segments.push(ProgramHeader {
                p_type: read_u32(data, base).ok_or(ElfError::Truncated)?,
                flags: read_u32(data, base + 0x04).ok_or(ElfError::Truncated)?,
                offset: read_u64(data, base + 0x08).ok_or(ElfError::Truncated)?,
                virtual_addr: read_u64(data, base + 0x10).ok_or(ElfError::Truncated)?,
                file_size: read_u64(data, base + 0x20).ok_or(ElfError::Truncated)?,
                mem_size: read_u64(data, base + 0x28).ok_or(ElfError::Truncated)?,
            });
        }

        Ok(Self {
            e_type,
            machine,
            entry,
            segments,
        })
    }

    /// Iterates the loadable (`PT_LOAD`) segments.
    pub fn load_segments(&self) -> impl Iterator<Item = &ProgramHeader> {
        self.segments.iter().filter(|s| s.p_type == PT_LOAD)
    }
}

#[cfg(test)]
mod tests {
    use super::{EM_AARCH64, Elf, ElfError, PT_LOAD};

    #[allow(clippy::cast_possible_truncation)]
    fn build_elf() -> Vec<u8> {
        let phoff = 0x40u64;
        let phnum = 2u16;
        let phentsize = 0x38u16;
        let mut buf = vec![0u8; phoff as usize + phnum as usize * phentsize as usize];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // 64-bit
        buf[5] = 1; // little-endian
        buf[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        buf[0x12..0x14].copy_from_slice(&EM_AARCH64.to_le_bytes());
        buf[0x18..0x20].copy_from_slice(&0x8000_0000u64.to_le_bytes()); // entry
        buf[0x20..0x28].copy_from_slice(&phoff.to_le_bytes());
        buf[0x36..0x38].copy_from_slice(&phentsize.to_le_bytes());
        buf[0x38..0x3A].copy_from_slice(&phnum.to_le_bytes());

        // PH 0: PT_LOAD
        let p0 = phoff as usize;
        buf[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[p0 + 4..p0 + 8].copy_from_slice(&5u32.to_le_bytes()); // R+X
        buf[p0 + 0x20..p0 + 0x28].copy_from_slice(&0x1000u64.to_le_bytes()); // filesz
        buf[p0 + 0x28..p0 + 0x30].copy_from_slice(&0x1000u64.to_le_bytes()); // memsz
        // PH 1: PT_NULL (ignored by load_segments)
        buf
    }

    #[test]
    fn parses_header_and_segments() {
        let elf = Elf::read(&build_elf()).unwrap();
        assert_eq!(elf.machine, EM_AARCH64);
        assert_eq!(elf.entry, 0x8000_0000);
        assert_eq!(elf.segments.len(), 2);
        let loads: Vec<_> = elf.load_segments().collect();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].file_size, 0x1000);
    }

    #[test]
    fn rejects_bad_magic_and_32bit() {
        let mut bad = build_elf();
        bad[0] = 0;
        assert_eq!(Elf::read(&bad).unwrap_err(), ElfError::BadMagic);
        let mut elf32 = build_elf();
        elf32[4] = 1; // 32-bit
        assert_eq!(Elf::read(&elf32).unwrap_err(), ElfError::Unsupported);
    }
}
