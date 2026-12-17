// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! PFS0 and HFS0 partition file systems.
//!
//! Both are flat archives: a header, a fixed-size entry table, a string table
//! of NUL-terminated names, and then file data. PFS0 (used inside NCAs and NSPs)
//! has 0x18-byte entries; HFS0 (gamecard partitions) has 0x40-byte entries that
//! additionally carry a SHA-256 hash. Corresponds to C#
//! `LibHac.FsSystem.PartitionFileSystem`.

use super::{FsError, read_u32, read_u64};

const PFS0_MAGIC: &[u8; 4] = b"PFS0";
const HFS0_MAGIC: &[u8; 4] = b"HFS0";
const PFS0_ENTRY_SIZE: usize = 0x18;
const HFS0_ENTRY_SIZE: usize = 0x40;
const HEADER_SIZE: usize = 0x10;

/// A single file entry within a partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionEntry {
    /// The file name.
    pub name: String,
    /// Byte offset of the file's data, relative to the start of the data
    /// region (not the start of the partition).
    pub offset: u64,
    /// File size in bytes.
    pub size: u64,
}

/// A parsed PFS0/HFS0 partition header. File data is read from the backing
/// byte slice on demand, so the parser itself copies only the entry metadata.
#[derive(Debug, Clone)]
pub struct PartitionFileSystem {
    entries: Vec<PartitionEntry>,
    data_start: usize,
}

fn read_cstr(table: &[u8], off: usize) -> Option<String> {
    let bytes = table.get(off..)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..end].to_vec()).ok()
}

impl PartitionFileSystem {
    /// Parses the partition header at the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError::BadMagic`] for an unknown magic, [`FsError::Truncated`]
    /// if the header/entry/string tables extend past `data`, or
    /// [`FsError::BadName`] for an invalid entry name.
    pub fn read(data: &[u8]) -> Result<Self, FsError> {
        let magic = data.get(0..4).ok_or(FsError::Truncated)?;
        let entry_size = if magic == PFS0_MAGIC {
            PFS0_ENTRY_SIZE
        } else if magic == HFS0_MAGIC {
            HFS0_ENTRY_SIZE
        } else {
            return Err(FsError::BadMagic);
        };

        let count = read_u32(data, 4).ok_or(FsError::Truncated)? as usize;
        let string_table_size = read_u32(data, 8).ok_or(FsError::Truncated)? as usize;

        let entries_start = HEADER_SIZE;
        let string_table_start = entries_start
            .checked_add(count.checked_mul(entry_size).ok_or(FsError::Truncated)?)
            .ok_or(FsError::Truncated)?;
        let data_start = string_table_start
            .checked_add(string_table_size)
            .ok_or(FsError::Truncated)?;

        if data.len() < data_start {
            return Err(FsError::Truncated);
        }
        let string_table = &data[string_table_start..data_start];

        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let base = entries_start + i * entry_size;
            let offset = read_u64(data, base).ok_or(FsError::Truncated)?;
            let size = read_u64(data, base + 8).ok_or(FsError::Truncated)?;
            let name_offset = read_u32(data, base + 0x10).ok_or(FsError::Truncated)? as usize;
            let name = read_cstr(string_table, name_offset).ok_or(FsError::BadName)?;
            entries.push(PartitionEntry { name, offset, size });
        }

        Ok(Self {
            entries,
            data_start,
        })
    }

    /// The file entries, in partition order.
    #[must_use]
    pub fn entries(&self) -> &[PartitionEntry] {
        &self.entries
    }

    /// Byte offset, within this partition, at which file data begins (i.e. past
    /// the header, entry table, and string table). Used to compute absolute
    /// offsets when a partition is nested inside another container (e.g. the
    /// HFS0 partitions of an XCI).
    #[must_use]
    pub const fn data_start(&self) -> usize {
        self.data_start
    }

    /// Returns the data of the file at `index` from the backing slice `data`,
    /// or `None` if the index or the file's range is out of bounds.
    #[must_use]
    pub fn file_data<'a>(&self, data: &'a [u8], index: usize) -> Option<&'a [u8]> {
        let entry = self.entries.get(index)?;
        let start = self
            .data_start
            .checked_add(usize::try_from(entry.offset).ok()?)?;
        let end = start.checked_add(usize::try_from(entry.size).ok()?)?;
        data.get(start..end)
    }

    /// Returns the data of the file named `name`, or `None` if absent or out of
    /// bounds.
    #[must_use]
    pub fn open<'a>(&self, data: &'a [u8], name: &str) -> Option<&'a [u8]> {
        let index = self.entries.iter().position(|e| e.name == name)?;
        self.file_data(data, index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal PFS0 from `(name, data)` files.
    fn build_pfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
        let count = files.len();
        // String table: NUL-terminated names.
        let mut string_table = Vec::new();
        let mut name_offsets = Vec::new();
        for (name, _) in files {
            name_offsets.push(u32::try_from(string_table.len()).unwrap());
            string_table.extend_from_slice(name.as_bytes());
            string_table.push(0);
        }
        // Pad string table to 4 bytes (Switch alignment; not required by parser).
        while string_table.len() % 4 != 0 {
            string_table.push(0);
        }

        let mut out = Vec::new();
        out.extend_from_slice(PFS0_MAGIC);
        out.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(string_table.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved

        let mut offset: u64 = 0;
        for ((_, data), name_off) in files.iter().zip(&name_offsets) {
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // reserved
            offset += data.len() as u64;
        }
        out.extend_from_slice(&string_table);
        for (_, data) in files {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn parses_pfs0_and_reads_files() {
        let raw = build_pfs0(&[("main", b"hello"), ("rodata.bin", b"world!!")]);
        let pfs = PartitionFileSystem::read(&raw).unwrap();

        assert_eq!(pfs.entries().len(), 2);
        assert_eq!(pfs.entries()[0].name, "main");
        assert_eq!(pfs.entries()[1].name, "rodata.bin");
        assert_eq!(pfs.open(&raw, "main"), Some(&b"hello"[..]));
        assert_eq!(pfs.open(&raw, "rodata.bin"), Some(&b"world!!"[..]));
        assert_eq!(pfs.open(&raw, "missing"), None);
        assert_eq!(pfs.file_data(&raw, 5), None);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert_eq!(
            PartitionFileSystem::read(b"XXXX0000").unwrap_err(),
            FsError::BadMagic,
        );
        let raw = build_pfs0(&[("a", b"data")]);
        // Cut off inside the entry table / string table.
        assert_eq!(
            PartitionFileSystem::read(&raw[..0x14]).unwrap_err(),
            FsError::Truncated,
        );
    }
}
