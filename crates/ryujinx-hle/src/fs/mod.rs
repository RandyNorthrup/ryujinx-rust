// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The file-system service layer (`fs`).
//!
//! Provides the `IFileSystem`/`IFile` abstractions, a `RomFS`-backed read-only
//! filesystem (over libhac), a host-directory-backed read/write filesystem (for
//! the SD card and save data), and the [`VirtualFileSystem`] mount table.
//! Mirrors C# `Ryujinx.HLE.FileSystem` + `LibHac.Fs` interfaces.

mod local_fs;
mod romfs_fs;

pub use local_fs::LocalFileSystem;
pub use romfs_fs::RomFsFileSystem;

use std::collections::BTreeMap;

/// File-system error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FsError {
    /// The path does not exist.
    #[error("path not found")]
    NotFound,
    /// The path was malformed (e.g. empty or not absolute where required).
    #[error("invalid path")]
    InvalidPath,
    /// A write was attempted on a read-only filesystem.
    #[error("read-only filesystem")]
    ReadOnly,
    /// A read/write fell outside the file.
    #[error("out of bounds access")]
    OutOfBounds,
    /// No filesystem is mounted at the path's mount point.
    #[error("no filesystem mounted at {0:?}")]
    NotMounted(String),
    /// An underlying host I/O error.
    #[error("host io error: {0}")]
    Io(String),
}

/// Kind of a directory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectoryEntryType {
    /// A regular file.
    File,
    /// A directory.
    Directory,
}

/// A directory entry returned by [`IFileSystem::list`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectoryEntry {
    /// Entry name (not the full path).
    pub name: String,
    /// File or directory.
    pub kind: DirectoryEntryType,
    /// File size in bytes (0 for directories).
    pub size: u64,
}

/// An open file: random-access read (and, for writable filesystems, write).
pub trait IFile: Send {
    /// File size in bytes.
    fn size(&self) -> u64;

    /// Read into `buf` starting at byte `offset`; returns the number of bytes
    /// read (which may be short at end-of-file).
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] on an out-of-bounds offset or host I/O failure.
    fn read(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError>;

    /// Write `data` at byte `offset`, extending the file if needed.
    ///
    /// # Errors
    ///
    /// Returns [`FsError::ReadOnly`] by default; writable files override this.
    fn write(&mut self, _offset: u64, _data: &[u8]) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    /// Flush buffered writes to backing storage.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] on a host I/O failure.
    fn flush(&mut self) -> Result<(), FsError> {
        Ok(())
    }
}

/// A mounted filesystem: open/enumerate entries, and (where writable) create.
pub trait IFileSystem: Send {
    /// Open the file at `path` (relative to this filesystem's root).
    ///
    /// # Errors
    ///
    /// Returns [`FsError::NotFound`] if the file does not exist.
    fn open_file(&self, path: &str) -> Result<Box<dyn IFile>, FsError>;

    /// The type of the entry at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError::NotFound`] if nothing exists at `path`.
    fn entry_type(&self, path: &str) -> Result<DirectoryEntryType, FsError>;

    /// List the entries directly under directory `path`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] if `path` is not a directory.
    fn list(&self, path: &str) -> Result<Vec<DirectoryEntry>, FsError>;

    /// Create (or truncate) a file at `path` of `size` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FsError::ReadOnly`] by default; writable filesystems override.
    fn create_file(&self, _path: &str, _size: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
}

/// An in-memory read-only file (a slice of bytes), used by read-only
/// filesystems such as `RomFS`.
pub struct MemoryFile {
    data: Vec<u8>,
}

impl MemoryFile {
    /// Wrap `data` as a read-only file.
    #[must_use]
    pub const fn new(data: Vec<u8>) -> Self {
        Self { data }
    }
}

impl IFile for MemoryFile {
    fn size(&self) -> u64 {
        self.data.len() as u64
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let start = usize::try_from(offset).map_err(|_| FsError::OutOfBounds)?;
        if start > self.data.len() {
            return Err(FsError::OutOfBounds);
        }
        let n = buf.len().min(self.data.len() - start);
        buf[..n].copy_from_slice(&self.data[start..start + n]);
        Ok(n)
    }
}

/// Normalize a mount path `name:/rest` into `(mount, rest)`. Switch paths use a
/// `mount:` prefix (e.g. `rom:/foo`, `sdmc:/bar`).
fn split_mount(path: &str) -> Option<(&str, &str)> {
    let (mount, rest) = path.split_once(":/")?;
    Some((mount, rest))
}

/// A table of mounted filesystems keyed by mount name (e.g. `rom`, `sdmc`,
/// `save`). Routes a `mount:/path` to the filesystem mounted under `mount`.
#[derive(Default)]
pub struct VirtualFileSystem {
    mounts: BTreeMap<String, Box<dyn IFileSystem>>,
}

impl VirtualFileSystem {
    /// Create an empty VFS.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount `fs` under `name` (the prefix used in `name:/...` paths).
    pub fn mount(&mut self, name: &str, fs: Box<dyn IFileSystem>) {
        self.mounts.insert(name.to_owned(), fs);
    }

    /// Unmount the filesystem at `name`, returning `true` if one was mounted.
    pub fn unmount(&mut self, name: &str) -> bool {
        self.mounts.remove(name).is_some()
    }

    /// `true` if a filesystem is mounted under `name`.
    #[must_use]
    pub fn is_mounted(&self, name: &str) -> bool {
        self.mounts.contains_key(name)
    }

    fn resolve<'s, 'p>(&'s self, path: &'p str) -> Result<(&'s dyn IFileSystem, &'p str), FsError> {
        let (mount, rest) = split_mount(path).ok_or(FsError::InvalidPath)?;
        let fs = self
            .mounts
            .get(mount)
            .ok_or_else(|| FsError::NotMounted(mount.to_owned()))?;
        Ok((fs.as_ref(), rest))
    }

    /// Open the file at a `mount:/path`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] if the mount is unknown or the file is not found.
    pub fn open_file(&self, path: &str) -> Result<Box<dyn IFile>, FsError> {
        let (fs, rest) = self.resolve(path)?;
        fs.open_file(rest)
    }

    /// Type of the entry at a `mount:/path`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] if the mount is unknown or nothing exists at `path`.
    pub fn entry_type(&self, path: &str) -> Result<DirectoryEntryType, FsError> {
        let (fs, rest) = self.resolve(path)?;
        fs.entry_type(rest)
    }

    /// List entries under a `mount:/path` directory.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] if the mount is unknown or `path` is not a directory.
    pub fn list(&self, path: &str) -> Result<Vec<DirectoryEntry>, FsError> {
        let (fs, rest) = self.resolve(path)?;
        fs.list(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::{IFile, MemoryFile, VirtualFileSystem, split_mount};

    #[test]
    fn memory_file_reads_slices() {
        let f = MemoryFile::new(vec![10, 20, 30, 40, 50]);
        assert_eq!(f.size(), 5);
        let mut buf = [0u8; 3];
        assert_eq!(f.read(1, &mut buf).unwrap(), 3);
        assert_eq!(buf, [20, 30, 40]);
        // Short read at EOF.
        let mut buf2 = [0u8; 8];
        assert_eq!(f.read(3, &mut buf2).unwrap(), 2);
        assert_eq!(&buf2[..2], &[40, 50]);
    }

    #[test]
    fn split_mount_parses_prefix() {
        assert_eq!(split_mount("rom:/a/b.txt"), Some(("rom", "a/b.txt")));
        assert_eq!(split_mount("sdmc:/"), Some(("sdmc", "")));
        assert_eq!(split_mount("noprefix"), None);
    }

    #[test]
    fn vfs_routes_to_mount_and_reports_unmounted() {
        let mut vfs = VirtualFileSystem::new();
        assert!(!vfs.is_mounted("rom"));
        vfs.mount(
            "rom",
            Box::new(super::RomFsFileSystem::from_files(&[("hello.txt", b"hi")]).unwrap()),
        );
        assert!(vfs.is_mounted("rom"));

        let f = vfs.open_file("rom:/hello.txt").unwrap();
        let mut buf = [0u8; 2];
        f.read(0, &mut buf).unwrap();
        assert_eq!(&buf, b"hi");

        assert!(vfs.open_file("save:/x").is_err()); // not mounted
    }
}
