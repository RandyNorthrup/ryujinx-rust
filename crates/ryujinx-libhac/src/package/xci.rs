// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! XCI (gamecard image): a gamecard header at `0x100` pointing to a root HFS0
//! partition, whose `secure` sub-partition (another HFS0) holds the title's
//! NCAs. Corresponds to C# `LibHac.Tools.Fs.Xci`.

use super::nsp::{has_extension, open_entry};
use crate::fs::{FsError, PartitionEntry, PartitionFileSystem, read_u64};

const HEADER_MAGIC: &[u8; 4] = b"HEAD";
const HEADER_OFFSET: usize = 0x100;
/// Size of the key area some dumping tools keep in front of the gamecard header.
const KEY_AREA_SIZE: usize = 0x1000;

/// Errors from parsing an XCI.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum XciError {
    /// No `HEAD` gamecard header magic at `0x100`, or at `0x1100` behind a key
    /// area.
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
    /// Parses an XCI from `data`, locating its `secure` partition. Dumps with
    /// and without the leading `0x1000`-byte key area are accepted.
    ///
    /// # Errors
    ///
    /// Returns an [`XciError`] if the magic is wrong, the data is truncated, or
    /// the secure partition is missing/malformed.
    pub fn read(data: &[u8]) -> Result<Self, XciError> {
        let has_header = |base: usize| {
            data.get(base + HEADER_OFFSET..)
                .is_some_and(|header| header.starts_with(HEADER_MAGIC))
        };
        let base = if has_header(0) {
            0
        } else if has_header(KEY_AREA_SIZE) {
            KEY_AREA_SIZE
        } else if data.len() < HEADER_OFFSET + HEADER_MAGIC.len() {
            return Err(XciError::Truncated);
        } else {
            return Err(XciError::BadMagic);
        };

        // Gamecard header field +0x30: root HFS0 offset, which does not count
        // the key area.
        let root_off = read_u64(data, base + HEADER_OFFSET + 0x30)
            .and_then(|off| usize::try_from(off).ok())
            .and_then(|off| off.checked_add(base))
            .ok_or(XciError::Truncated)?;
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
        open_entry(&self.secure, data.get(self.secure_base..)?, name)
    }

    /// Iterates the `.nca` entries in the secure partition.
    pub fn nca_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "nca"))
    }

    /// Iterates the `.ncz` (Zstd-compressed NCA) entries in the secure partition
    /// of an XCZ gamecard image.
    pub fn ncz_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "ncz"))
    }

    /// Iterates both `.nca` and `.ncz` content entries in the secure partition
    /// (supports both standard `.xci` and compressed `.xcz` images).
    pub fn content_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.secure
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "nca") || has_extension(&e.name, "ncz"))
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
    fn parses_key_area_prefixed_dump_with_uppercase_extensions() {
        let secure = build_hfs0(&[("GAME.NCA", b"NCAHEADER..."), ("DLC.NCZ", b"NCZ")]);
        let root = build_hfs0(&[("secure", &secure)]);

        // The header's root offset excludes the 0x1000-byte key area.
        let root_off = 0xf000usize;
        let mut xci = vec![0u8; 0x1000 + root_off];
        xci[0x1100..0x1104].copy_from_slice(b"HEAD");
        xci[0x1130..0x1138].copy_from_slice(&(root_off as u64).to_le_bytes());
        xci.extend_from_slice(&root);

        let parsed = Xci::read(&xci).unwrap();
        let ncas: Vec<_> = parsed.nca_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(ncas, vec!["GAME.NCA"]);
        let content: Vec<_> = parsed.content_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(content, vec!["GAME.NCA", "DLC.NCZ"]);
        assert!(parsed.is_xcz());
        assert_eq!(parsed.open(&xci, "game.nca"), Some(&b"NCAHEADER..."[..]));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut data = vec![0u8; 0x200];
        data[0x100..0x104].copy_from_slice(b"XXXX");
        assert_eq!(Xci::read(&data).unwrap_err(), super::XciError::BadMagic);
        assert_eq!(
            Xci::read(&data[..0x103]).unwrap_err(),
            super::XciError::Truncated
        );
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
