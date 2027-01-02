// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NSP (Nintendo Submission Package): a PFS0 partition containing the title's
//! NCAs, its ticket(s), and content metadata. Corresponds to C#
//! `LibHac.Tools.Fs.Nsp` (a thin partition wrapper).

use std::path::Path;

use crate::fs::{FsError, PartitionEntry, PartitionFileSystem};

/// Returns `true` if `name` has the extension `ext`, ignoring ASCII case
/// (dumping tools disagree on `.nca` versus `.NCA`).
pub(super) fn has_extension(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Opens the file `name` in `pfs`, preferring an exact match over one that
/// differs in ASCII case.
pub(super) fn open_entry<'a>(
    pfs: &PartitionFileSystem,
    data: &'a [u8],
    name: &str,
) -> Option<&'a [u8]> {
    pfs.open(data, name).or_else(|| {
        let index = pfs
            .entries()
            .iter()
            .position(|e| e.name.eq_ignore_ascii_case(name))?;
        pfs.file_data(data, index)
    })
}

/// A parsed NSP (just the outer PFS0 header; contents are read on demand).
#[derive(Debug, Clone)]
pub struct Nsp {
    pfs: PartitionFileSystem,
}

impl Nsp {
    /// Parses the NSP's outer PFS0 header from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns an [`FsError`] if the PFS0 header is malformed.
    pub fn read(data: &[u8]) -> Result<Self, FsError> {
        Ok(Self {
            pfs: PartitionFileSystem::read(data)?,
        })
    }

    /// All entries in the package.
    #[must_use]
    pub fn entries(&self) -> &[PartitionEntry] {
        self.pfs.entries()
    }

    /// Returns the bytes of the named file from the backing slice.
    #[must_use]
    pub fn open<'a>(&self, data: &'a [u8], name: &str) -> Option<&'a [u8]> {
        open_entry(&self.pfs, data, name)
    }

    /// Iterates the `.nca` entries (content archives) in the package.
    pub fn nca_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "nca"))
    }

    /// Iterates the `.tik` (ticket) entries in the package.
    pub fn ticket_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "tik"))
    }
}

#[cfg(test)]
mod tests {
    use super::Nsp;
    use std::path::Path;

    // Reuse the PFS0 builder shape: a small synthetic NSP.
    fn build_pfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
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
        out.extend_from_slice(b"PFS0");
        out.extend_from_slice(&u32::try_from(files.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(string_table.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut offset: u64 = 0;
        for ((_, data), name_off) in files.iter().zip(&name_offsets) {
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            offset += data.len() as u64;
        }
        out.extend_from_slice(&string_table);
        for (_, data) in files {
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn enumerates_ncas_and_tickets() {
        let raw = build_pfs0(&[
            ("0001.nca", b"a"),
            ("0001.cnmt.nca", b"b"),
            ("0001.tik", b"c"),
            ("0001.cert", b"d"),
        ]);
        let nsp = Nsp::read(&raw).unwrap();
        let ncas: Vec<_> = nsp.nca_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(ncas, vec!["0001.nca", "0001.cnmt.nca"]);
        let tiks: Vec<_> = nsp.ticket_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(tiks, vec!["0001.tik"]);
        assert_eq!(nsp.open(&raw, "0001.tik"), Some(&b"c"[..]));
    }

    #[test]
    fn matches_extensions_and_names_case_insensitively() {
        let raw = build_pfs0(&[
            ("ABCD.NCA", b"a"),
            ("ABCD.Cnmt.Nca", b"b"),
            ("ABCD.TIK", b"c"),
            ("abcd.cnmt.nca.bak", b"d"),
            ("mixed.nca", b"exact"),
            ("MIXED.NCA", b"other"),
        ]);
        let nsp = Nsp::read(&raw).unwrap();
        let ncas: Vec<_> = nsp.nca_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(
            ncas,
            vec!["ABCD.NCA", "ABCD.Cnmt.Nca", "mixed.nca", "MIXED.NCA"]
        );
        let tiks: Vec<_> = nsp.ticket_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(tiks, vec!["ABCD.TIK"]);
        // CNMT-derived names are lowercase.
        assert_eq!(nsp.open(&raw, "abcd.nca"), Some(&b"a"[..]));
        assert_eq!(nsp.open(&raw, "abcd.cnmt.nca"), Some(&b"b"[..]));
        // An exact match wins over one that differs in case.
        assert_eq!(nsp.open(&raw, "MIXED.NCA"), Some(&b"other"[..]));
        assert_eq!(nsp.open(&raw, "missing.nca"), None);
    }

    /// Real-asset validation: loads an NSP named by `$RYUJINX_TEST_NSP`,
    /// enumerates its NCAs, and parses each NCA header with the real key set.
    /// Skipped when the env vars are unset.
    #[test]
    fn real_nsp_parses() {
        let (Ok(nsp_path), Ok(keys)) = (
            std::env::var("RYUJINX_TEST_NSP"),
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

        let data = std::fs::read(&nsp_path).unwrap();

        let nsp = Nsp::read(&data).unwrap();

        // Import title keys from the package's embedded tickets, as a real
        // loader would, so title-key-encrypted NCAs resolve without an external
        // title.keys entry.
        for entry in nsp.ticket_entries() {
            if let Some(tik) = nsp.open(&data, &entry.name) {
                if let Ok(ticket) = crate::ticket::Ticket::read(tik) {
                    if let Some(key) = ticket.common_title_key() {
                        ks.add_title_key(ticket.rights_id, key);
                    }
                }
            }
        }

        let mut headers_ok = 0u32;
        let mut no_key = 0u32;
        for entry in nsp.nca_entries() {
            let nca_data = nsp.open(&data, &entry.name).unwrap();
            match crate::nca::Nca::read(nca_data, &ks) {
                Ok(_) => headers_ok += 1,
                Err(
                    crate::nca::NcaError::MissingTitleKey | crate::nca::NcaError::MissingKeyAreaKey,
                ) => {
                    no_key += 1;
                }
                Err(e) => panic!("unexpected NCA error in NSP entry {}: {e}", entry.name),
            }
        }
        println!(
            "NSP {}: {} NCAs, {headers_ok} parsed, {no_key} without a key",
            Path::new(&nsp_path).file_name().unwrap().to_string_lossy(),
            nsp.nca_entries().count(),
        );
        assert!(nsp.nca_entries().count() > 0, "NSP contained no NCAs");
    }
}
