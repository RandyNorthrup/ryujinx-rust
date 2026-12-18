// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! XCI (gamecard image): a gamecard header at `0x100` pointing to a root HFS0
//! partition, whose `secure` sub-partition (another HFS0) holds the title's
//! NCAs. Corresponds to C# `LibHac.Tools.Fs.Xci`.

use std::path::Path;

use crate::fs::{FsError, PartitionEntry, PartitionFileSystem, read_u64};

/// Errors from parsing an XCI.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum XciError {
    /// The gamecard header magic at `0x100` was not `HEAD`.
    #[error("not an XCI (bad gamecard magic)")]
    BadMagic,
    /// The data ended before a required structure could be read.
    #[error("XCI data is truncated")]
    Truncated,
    /// The root partition has no `secure` entry.
    #[error("XCI has no secure partition")]
    NoSecurePartition,
    /// A nested partition (root or secure HFS0) failed to parse.
    #[error(transparent)]
    Fs(#[from] FsError),
}

/// A parsed XCI: the `secure` HFS0 partition that contains the NCAs.
#[derive(Debug, Clone)]
pub struct Xci {
    secure: PartitionFileSystem,
    secure_base: usize,
}

impl Xci {
    /// Parses an XCI from `data`, locating its `secure` partition.
    ///
    /// # Errors
    ///
    /// Returns an [`XciError`] if the magic is wrong, the data is truncated, or
    /// the secure partition is missing/malformed.
    pub fn read(data: &[u8]) -> Result<Self, XciError> {
        let magic = data.get(0x100..0x104).ok_or(XciError::Truncated)?;
        if magic != b"HEAD" {
            return Err(XciError::BadMagic);
        }

        // Gamecard header field +0x30 (file offset 0x130): root HFS0 offset.
        let root_off = usize::try_from(read_u64(data, 0x130).ok_or(XciError::Truncated)?)
            .map_err(|_| XciError::Truncated)?;
        let root = PartitionFileSystem::read(data.get(root_off..).ok_or(XciError::Truncated)?)?;

        let secure_entry = root
            .entries()
            .iter()
            .find(|e| e.name == "secure")
            .ok_or(XciError::NoSecurePartition)?;

        let secure_base = root_off
            .checked_add(root.data_start())
            .and_then(|x| x.checked_add(usize::try_from(secure_entry.offset).ok()?))
            .ok_or(XciError::Truncated)?;

        let secure =
            PartitionFileSystem::read(data.get(secure_base..).ok_or(XciError::Truncated)?)?;

        Ok(Self {
            secure,
            secure_base,
        })
    }

    /// The entries of the secure partition.
    #[must_use]
    pub fn entries(&self) -> &[PartitionEntry] {
        self.secure.entries()
    }

    /// Returns the bytes of a named file from the secure partition.
    #[must_use]
    pub fn open<'a>(&self, data: &'a [u8], name: &str) -> Option<&'a [u8]> {
        self.secure.open(data.get(self.secure_base..)?, name)
    }

    /// Iterates the `.nca` entries in the secure partition.
    pub fn nca_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure
            .entries()
            .iter()
            .filter(|e| Path::new(&e.name).extension() == Some("nca".as_ref()))
    }

    /// Iterates the `.ncz` (Zstd-compressed NCA) entries in the secure partition
    /// of an XCZ gamecard image.
    pub fn ncz_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure
            .entries()
            .iter()
            .filter(|e| Path::new(&e.name).extension() == Some("ncz".as_ref()))
    }

    /// Iterates both `.nca` and `.ncz` content entries in the secure partition
    /// (supports both standard `.xci` and compressed `.xcz` images).
    pub fn content_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure.entries().iter().filter(|e| {
            matches!(
                Path::new(&e.name).extension().and_then(|s| s.to_str()),
                Some("nca" | "ncz")
            )
        })
    }

    /// Returns `true` if the secure partition contains any `.ncz` entries (`.xcz`).
    #[must_use]
    pub fn is_xcz(&self) -> bool {
        self.ncz_entries().next().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::Xci;

    /// Builds a minimal HFS0 (0x40-byte entries, zeroed hashes) from files.
    fn build_hfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut string_table = Vec::new();
        let mut name_offsets = Vec::new();
        for (name, _) in files {
            name_offsets.push(u32::try_from(string_table.len()).unwrap());
            string_table.extend_from_slice(name.as_bytes());
            string_table.push(0);
        }
        while string_table.len() % 4 != 0 {
            string_table.push(0);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"HFS0");
        out.extend_from_slice(&u32::try_from(files.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(string_table.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut offset: u64 = 0;
        for ((_, data), name_off) in files.iter().zip(&name_offsets) {
            out.extend_from_slice(&offset.to_le_bytes()); // data offset
            out.extend_from_slice(&(data.len() as u64).to_le_bytes()); // size
            out.extend_from_slice(&name_off.to_le_bytes()); // name offset
            out.extend_from_slice(&0u32.to_le_bytes()); // hashed region size
            out.extend_from_slice(&[0u8; 8]); // reserved
            out.extend_from_slice(&[0u8; 0x20]); // hash
            offset += data.len() as u64;
        }
        out.extend_from_slice(&string_table);
        for (_, data) in files {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn parses_nested_secure_partition() {
        // secure HFS0 with one NCA, embedded in a root HFS0 at file offset 0xf000.
        let secure = build_hfs0(&[("game.nca", b"NCAHEADER...")]);
        let root = build_hfs0(&[("secure", &secure)]);

        let root_off = 0xf000usize;
        let mut xci = vec![0u8; root_off];
        xci[0x100..0x104].copy_from_slice(b"HEAD");
        xci[0x130..0x138].copy_from_slice(&(root_off as u64).to_le_bytes());
        xci.extend_from_slice(&root);

        let parsed = Xci::read(&xci).unwrap();
        let ncas: Vec<_> = parsed.nca_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(ncas, vec!["game.nca"]);
        assert_eq!(parsed.open(&xci, "game.nca"), Some(&b"NCAHEADER..."[..]));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut data = vec![0u8; 0x200];
        data[0x100..0x104].copy_from_slice(b"XXXX");
        assert_eq!(Xci::read(&data).unwrap_err(), super::XciError::BadMagic);
    }

    /// Real-asset validation: loads an XCI named by `$RYUJINX_TEST_XCI`,
    /// finds its secure partition, and parses each NCA header. Skipped when the
    /// env vars are unset.
    #[test]
    fn real_xci_parses() {
        let (Ok(xci_path), Ok(keys)) = (
            std::env::var("RYUJINX_TEST_XCI"),
            std::env::var("RYUJINX_TEST_KEYS"),
        ) else {
            return;
        };

        let mut ks = crate::keys::KeySet::new();
        ks.load_keys(&std::fs::read_to_string(format!("{keys}/prod.keys")).unwrap())
            .unwrap();
        if let Ok(titles) = std::fs::read_to_string(format!("{keys}/title.keys")) {
            ks.load_title_keys(&titles).unwrap();
        }

        let data = std::fs::read(&xci_path).unwrap();
        let xci = Xci::read(&data).unwrap();

        let mut headers_ok = 0u32;
        let mut no_key = 0u32;
        for entry in xci.nca_entries() {
            let nca_data = xci.open(&data, &entry.name).unwrap();
            match crate::nca::Nca::read(nca_data, &ks) {
                Ok(_) => headers_ok += 1,
                Err(
                    crate::nca::NcaError::MissingTitleKey | crate::nca::NcaError::MissingKeyAreaKey,
                ) => no_key += 1,
                Err(e) => panic!("unexpected NCA error in XCI entry {}: {e}", entry.name),
            }
        }
        println!(
            "XCI secure: {} NCAs, {headers_ok} parsed, {no_key} without a key",
            xci.nca_entries().count(),
        );
        assert!(
            xci.nca_entries().count() > 0,
            "XCI secure partition had no NCAs"
        );
    }
}
