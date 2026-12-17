// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A read-only [`IFileSystem`] backed by a `RomFS` image (via libhac).

use std::collections::BTreeMap;

use ryujinx_libhac::romfs::RomFs;

use super::{DirectoryEntry, DirectoryEntryType, FsError, IFile, IFileSystem, MemoryFile};

/// Strip a leading `/` so paths match the VFS's mount-relative form.
fn normalize(path: &str) -> String {
    path.trim_start_matches('/').to_owned()
}

/// A read-only filesystem holding `RomFS` file contents keyed by mount-relative
/// path (no leading `/`).
pub struct RomFsFileSystem {
    files: BTreeMap<String, Vec<u8>>,
}

impl RomFsFileSystem {
    /// Build directly from a list of `(path, contents)` (synthetic / tests).
    ///
    /// # Errors
    ///
    /// Currently infallible, but returns [`FsError`] for API symmetry.
    #[allow(clippy::unnecessary_wraps)] // mirrors the fallible `from_romfs`
    pub fn from_files(files: &[(&str, &[u8])]) -> Result<Self, FsError> {
        let mut map = BTreeMap::new();
        for (path, data) in files {
            map.insert(normalize(path), (*data).to_vec());
        }
        Ok(Self { files: map })
    }

    /// Parse a `RomFS` image and load its files.
    ///
    /// # Errors
    ///
    /// Returns [`FsError::Io`] if the image cannot be parsed, or
    /// [`FsError::OutOfBounds`] if a file extent lies outside the image.
    pub fn from_romfs(data: &[u8]) -> Result<Self, FsError> {
        let romfs = RomFs::read(data).map_err(|e| FsError::Io(format!("{e:?}")))?;
        let mut map = BTreeMap::new();
        for f in romfs.files() {
            let start = usize::try_from(f.offset).map_err(|_| FsError::OutOfBounds)?;
            let end = start
                .checked_add(usize::try_from(f.size).map_err(|_| FsError::OutOfBounds)?)
                .ok_or(FsError::OutOfBounds)?;
            let bytes = data.get(start..end).ok_or(FsError::OutOfBounds)?;
            map.insert(normalize(&f.path), bytes.to_vec());
        }
        Ok(Self { files: map })
    }

    /// Prefix (with trailing slash) for listing under directory `path`.
    fn dir_prefix(path: &str) -> String {
        let p = normalize(path);
        if p.is_empty() {
            String::new()
        } else {
            format!("{p}/")
        }
    }
}

impl IFileSystem for RomFsFileSystem {
    fn open_file(&self, path: &str) -> Result<Box<dyn IFile>, FsError> {
        self.files
            .get(&normalize(path))
            .map(|d| Box::new(MemoryFile::new(d.clone())) as Box<dyn IFile>)
            .ok_or(FsError::NotFound)
    }

    fn entry_type(&self, path: &str) -> Result<DirectoryEntryType, FsError> {
        let p = normalize(path);
        if self.files.contains_key(&p) {
            Ok(DirectoryEntryType::File)
        } else if p.is_empty() || self.files.keys().any(|k| k.starts_with(&format!("{p}/"))) {
            Ok(DirectoryEntryType::Directory)
        } else {
            Err(FsError::NotFound)
        }
    }

    fn list(&self, path: &str) -> Result<Vec<DirectoryEntry>, FsError> {
        if self.entry_type(path)? != DirectoryEntryType::Directory {
            return Err(FsError::NotFound);
        }
        let prefix = Self::dir_prefix(path);
        let mut entries: BTreeMap<String, DirectoryEntry> = BTreeMap::new();
        for (key, data) in &self.files {
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            if rest.is_empty() {
                continue;
            }
            if let Some((dir, _)) = rest.split_once('/') {
                entries
                    .entry(dir.to_owned())
                    .or_insert_with(|| DirectoryEntry {
                        name: dir.to_owned(),
                        kind: DirectoryEntryType::Directory,
                        size: 0,
                    });
            } else {
                entries.insert(
                    rest.to_owned(),
                    DirectoryEntry {
                        name: rest.to_owned(),
                        kind: DirectoryEntryType::File,
                        size: data.len() as u64,
                    },
                );
            }
        }
        Ok(entries.into_values().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::RomFsFileSystem;
    use crate::fs::{DirectoryEntryType, IFileSystem};

    fn fs() -> RomFsFileSystem {
        RomFsFileSystem::from_files(&[
            ("control.nacp", b"nacp"),
            ("data/a.bin", &[1, 2, 3]),
            ("data/b.bin", &[4, 5]),
        ])
        .unwrap()
    }

    #[test]
    fn opens_and_reads_a_file() {
        let fs = fs();
        let f = fs.open_file("control.nacp").unwrap();
        let mut buf = [0u8; 4];
        f.read(0, &mut buf).unwrap();
        assert_eq!(&buf, b"nacp");
        assert!(fs.open_file("missing").is_err());
    }

    #[test]
    fn entry_types_distinguish_files_and_directories() {
        let fs = fs();
        assert_eq!(
            fs.entry_type("control.nacp").unwrap(),
            DirectoryEntryType::File
        );
        assert_eq!(
            fs.entry_type("data").unwrap(),
            DirectoryEntryType::Directory
        );
        assert_eq!(fs.entry_type("").unwrap(), DirectoryEntryType::Directory);
        assert!(fs.entry_type("nope").is_err());
    }

    #[test]
    fn lists_directory_children() {
        let fs = fs();
        let root: Vec<_> = fs
            .list("")
            .unwrap()
            .into_iter()
            .map(|e| (e.name, e.kind))
            .collect();
        assert!(root.contains(&("control.nacp".to_owned(), DirectoryEntryType::File)));
        assert!(root.contains(&("data".to_owned(), DirectoryEntryType::Directory)));

        let data: Vec<_> = fs
            .list("data")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(data, vec!["a.bin", "b.bin"]);
    }
}
