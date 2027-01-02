// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A read/write [`IFileSystem`] backed by a host directory (SD card, save data).
//!
//! Uses positioned reads/writes (`FileExt::read_at`/`write_at`) so an open file
//! needs no cursor state and stays safe (no `mmap`, no `unsafe`).

#[cfg(unix)]
use std::os::unix::fs::FileExt as _;
#[cfg(windows)]
use std::os::windows::fs::FileExt as _;
use std::path::{Component, Path, PathBuf};

use super::{DirectoryEntry, DirectoryEntryType, FsError, IFile, IFileSystem};

fn io_err(e: &std::io::Error) -> FsError {
    if e.kind() == std::io::ErrorKind::NotFound {
        FsError::NotFound
    } else {
        FsError::Io(e.to_string())
    }
}

/// A filesystem rooted at a host directory.
pub struct LocalFileSystem {
    root: PathBuf,
}

impl LocalFileSystem {
    /// Create a filesystem rooted at host directory `root` (created if absent).
    ///
    /// # Errors
    ///
    /// Returns [`FsError::Io`] if the root cannot be created.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, FsError> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(|e| io_err(&e))?;
        Ok(Self { root })
    }

    /// Resolve a mount-relative path to a host path under the root. Only plain
    /// names separated by `/` are accepted: besides `..`, a Windows host also
    /// gives `\` and `:` (drives, alternate data streams) a meaning.
    fn host_path(&self, path: &str) -> Result<PathBuf, FsError> {
        let rel = path.trim_start_matches('/');
        let all_plain_names = Path::new(rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
        if !all_plain_names || rel.contains(['\\', ':', '\0']) {
            return Err(FsError::InvalidPath);
        }
        Ok(self.root.join(rel))
    }
}

/// A host-file-backed [`IFile`] using positioned I/O.
struct HostFile {
    file: std::fs::File,
}

impl IFile for HostFile {
    fn size(&self) -> u64 {
        self.file.metadata().map_or(0, |m| m.len())
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        #[cfg(unix)]
        {
            self.file.read_at(buf, offset).map_err(|e| io_err(&e))
        }
        #[cfg(windows)]
        {
            self.file.seek_read(buf, offset).map_err(|e| io_err(&e))
        }
    }

    fn write(&mut self, offset: u64, data: &[u8]) -> Result<(), FsError> {
        #[cfg(unix)]
        {
            self.file.write_all_at(data, offset).map_err(|e| io_err(&e))
        }
        #[cfg(windows)]
        {
            let mut pos = offset;
            let mut remaining = data;
            while !remaining.is_empty() {
                let written = self
                    .file
                    .seek_write(remaining, pos)
                    .map_err(|e| io_err(&e))?;
                if written == 0 {
                    return Err(FsError::Io("short write to host file".to_owned()));
                }
                pos = pos.saturating_add(written as u64);
                remaining = &remaining[written..];
            }
            Ok(())
        }
    }

    fn flush(&mut self) -> Result<(), FsError> {
        self.file.sync_all().map_err(|e| io_err(&e))
    }
}

impl IFileSystem for LocalFileSystem {
    fn open_file(&self, path: &str) -> Result<Box<dyn IFile>, FsError> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(self.host_path(path)?)
            .map_err(|e| io_err(&e))?;
        Ok(Box::new(HostFile { file }))
    }

    fn entry_type(&self, path: &str) -> Result<DirectoryEntryType, FsError> {
        let meta = std::fs::metadata(self.host_path(path)?).map_err(|e| io_err(&e))?;
        Ok(if meta.is_dir() {
            DirectoryEntryType::Directory
        } else {
            DirectoryEntryType::File
        })
    }

    fn list(&self, path: &str) -> Result<Vec<DirectoryEntry>, FsError> {
        let dir = self.host_path(path)?;
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(|e| io_err(&e))? {
            let entry = entry.map_err(|e| io_err(&e))?;
            let meta = entry.metadata().map_err(|e| io_err(&e))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            entries.push(if meta.is_dir() {
                DirectoryEntry {
                    name,
                    kind: DirectoryEntryType::Directory,
                    size: 0,
                }
            } else {
                DirectoryEntry {
                    name,
                    kind: DirectoryEntryType::File,
                    size: meta.len(),
                }
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }

    /// Fails with [`FsError::Io`] if the file exists, keeping its contents.
    fn create_file(&self, path: &str, size: u64) -> Result<(), FsError> {
        let host = self.host_path(path)?;
        if let Some(parent) = Path::new(&host).parent() {
            std::fs::create_dir_all(parent).map_err(|e| io_err(&e))?;
        }
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&host)
            .map_err(|e| io_err(&e))?;
        file.set_len(size).map_err(|e| io_err(&e))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::LocalFileSystem;
    use crate::fs::{DirectoryEntryType, FsError, IFileSystem};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A unique temp directory for one test (cleaned up on drop).
    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "ryujinx-fs-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn create_write_read_round_trip() {
        let dir = TempDir::new();
        let fs = LocalFileSystem::new(&dir.0).unwrap();

        fs.create_file("save/data.bin", 16).unwrap();
        {
            let mut f = fs.open_file("save/data.bin").unwrap();
            assert_eq!(f.size(), 16);
            f.write(4, &[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
            f.flush().unwrap();
        }
        let f = fs.open_file("save/data.bin").unwrap();
        let mut buf = [0u8; 4];
        f.read(4, &mut buf).unwrap();
        assert_eq!(buf, [0xAA, 0xBB, 0xCC, 0xDD]);

        assert_eq!(
            fs.entry_type("save").unwrap(),
            DirectoryEntryType::Directory
        );
        let listing: Vec<_> = fs
            .list("save")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(listing, vec!["data.bin"]);
    }

    #[test]
    fn rejects_parent_traversal() {
        let dir = TempDir::new();
        let fs = LocalFileSystem::new(&dir.0).unwrap();
        assert!(fs.open_file("../escape").is_err());
    }

    #[test]
    fn rejects_paths_that_are_not_plain_names() {
        let dir = TempDir::new();
        let fs = LocalFileSystem::new(dir.0.join("root")).unwrap();
        for path in [
            r"..\..\x",
            r"a\..\..\x",
            r"\x",
            "C:/x",
            "/C:/x",
            "C:x",
            r"\\server\share\x",
            "file.txt:stream",
            "nul\0byte",
            "a/../b",
            "a/..",
            "..",
            "/../x",
        ] {
            assert_eq!(
                fs.create_file(path, 1),
                Err(FsError::InvalidPath),
                "{path:?}"
            );
            assert_eq!(
                fs.open_file(path).err(),
                Some(FsError::InvalidPath),
                "{path:?}"
            );
            assert_eq!(fs.list(path), Err(FsError::InvalidPath), "{path:?}");
            assert_eq!(fs.entry_type(path), Err(FsError::InvalidPath), "{path:?}");
        }
        // Nothing was created beside or inside the root.
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
        assert_eq!(fs.list("/"), Ok(Vec::new()));
        assert_eq!(fs.list(""), Ok(Vec::new()));
        assert_eq!(fs.entry_type("/"), Ok(DirectoryEntryType::Directory));
    }

    #[test]
    fn create_file_keeps_an_existing_file() {
        let dir = TempDir::new();
        let fs = LocalFileSystem::new(&dir.0).unwrap();
        fs.create_file("/save.bin", 4).unwrap();
        let mut file = fs.open_file("/save.bin").unwrap();
        file.write(0, b"data").unwrap();

        assert!(matches!(
            fs.create_file("/save.bin", 0),
            Err(FsError::Io(_))
        ));
        let mut buf = [0u8; 4];
        assert_eq!(file.read(0, &mut buf), Ok(4));
        assert_eq!(&buf, b"data");
    }
}
