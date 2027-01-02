// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `RomFS` parsing.
//!
//! A `RomFS` is the read-only file system stored in the IVFC data level of an
//! NCA's `RomFS` section. It is a flat image: a 0x50-byte header pointing at four
//! tables (directory/file hash tables and directory/file metadata tables) plus a
//! file-data region. Directory and file metadata entries are variable-length
//! (a fixed part followed by a 4-byte-aligned name) and reference each other by
//! byte offset into their table. Corresponds to C# `LibHac.FsSystem.RomFsFileSystem`.

use std::collections::HashMap;

use crate::fs::{read_u32, read_u64};

const HEADER_SIZE: usize = 0x50;
const DIR_ENTRY_FIXED: usize = 0x18;
const FILE_ENTRY_FIXED: usize = 0x20;
/// Sentinel meaning "no entry" in the metadata tables.
const NONE: u32 = 0xFFFF_FFFF;
/// Deepest directory nesting path reconstruction follows.
const MAX_PATH_DEPTH: usize = 4096;

/// Errors from parsing a `RomFS`.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RomFsError {
    /// The data ended before a required structure could be read.
    #[error("RomFS data is truncated")]
    Truncated,
    /// A metadata entry referenced an offset that does not resolve.
    #[error("RomFS metadata is inconsistent")]
    BadMetadata,
}

/// A file within a `RomFS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsFile {
    /// Absolute path within the `RomFS` (e.g. `/control.nacp`).
    pub path: String,
    /// Byte offset of the file data, relative to the start of the `RomFS` image.
    pub offset: u64,
    /// File size in bytes.
    pub size: u64,
}

/// A parsed `RomFS` directory tree.
#[derive(Debug, Clone)]
pub struct RomFs {
    files: Vec<RomFsFile>,
}

/// A directory's parent offset and name, used to reconstruct paths.
struct Dir {
    parent: u32,
    name: String,
}

const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Reads an entry name. Names are not guaranteed to be UTF-8, and one odd name
/// must not make the rest of the image unreadable.
fn read_name(table: &[u8], name_off: usize, name_size: usize) -> Result<String, RomFsError> {
    let bytes = table
        .get(
            name_off
                ..name_off
                    .checked_add(name_size)
                    .ok_or(RomFsError::Truncated)?,
        )
        .ok_or(RomFsError::Truncated)?;
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

impl RomFs {
    /// Parses a `RomFS` image from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns [`RomFsError::Truncated`] if the header or a table is out of
    /// bounds, or [`RomFsError::BadMetadata`] for inconsistent entries.
    pub fn read(data: &[u8]) -> Result<Self, RomFsError> {
        let dir_table = table_slice(data, 0x18, 0x20)?;
        let file_table = table_slice(data, 0x38, 0x40)?;
        let data_region = read_u64(data, 0x48).ok_or(RomFsError::Truncated)?;

        let dirs = parse_dirs(dir_table)?;
        let files = parse_files(file_table, &dirs, data_region)?;
        Ok(Self { files })
    }

    /// All files in the `RomFS`, in metadata-table order.
    #[must_use]
    pub fn files(&self) -> &[RomFsFile] {
        &self.files
    }

    /// Returns the bytes of the file at `path` from the `RomFS` image `data`.
    #[must_use]
    pub fn open<'a>(&self, data: &'a [u8], path: &str) -> Option<&'a [u8]> {
        let file = self.files.iter().find(|f| f.path == path)?;
        let start = usize::try_from(file.offset).ok()?;
        let end = start.checked_add(usize::try_from(file.size).ok()?)?;
        data.get(start..end)
    }

    /// Synthesizes a valid flat root-directory `RomFS` image (with Nintendo
    /// directory/file hash tables) from `(file_name, bytes)` entries.
    ///
    /// Leading `/` characters on `file_name` are stripped. Duplicate names are
    /// ignored (first entry wins).
    #[must_use]
    pub fn build_flat(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut unique: Vec<(&[u8], &[u8])> = Vec::with_capacity(entries.len());
        for &(raw_name, bytes) in entries {
            let name = raw_name.trim_start_matches('/');
            if name.is_empty() || name.contains('/') {
                continue;
            }
            let nb = name.as_bytes();
            if unique.iter().any(|(existing, _)| *existing == nb) {
                continue;
            }
            unique.push((nb, bytes));
        }

        let dir_bucket_count = romfs_hash_table_size(1);
        let file_bucket_count = romfs_hash_table_size(unique.len());

        let mut dir_hash = vec![NONE; dir_bucket_count];
        let root_hash = (romfs_calc_hash(0, &[]) as usize) % dir_bucket_count;
        dir_hash[root_hash] = 0;

        let mut file_meta_offs = Vec::with_capacity(unique.len());
        let mut file_data_offs = Vec::with_capacity(unique.len());
        let mut file_table_len = 0u32;
        let mut data_cursor = 0u64;
        for &(name, bytes) in &unique {
            file_meta_offs.push(file_table_len);
            file_data_offs.push(data_cursor);
            let entry_sz = u32::try_from(FILE_ENTRY_FIXED + align4(name.len())).unwrap_or(0);
            file_table_len = file_table_len.saturating_add(entry_sz);
            data_cursor = data_cursor.saturating_add((bytes.len() as u64 + 15) & !15);
        }

        let mut file_hash = vec![NONE; file_bucket_count];
        let mut hash_next = vec![NONE; unique.len()];
        for (idx, &(name, _)) in unique.iter().enumerate() {
            let h = (romfs_calc_hash(0, name) as usize) % file_bucket_count;
            hash_next[idx] = file_hash[h];
            file_hash[h] = file_meta_offs[idx];
        }

        let dir_hash_off = HEADER_SIZE as u64;
        let dir_hash_size = (dir_bucket_count as u64) * 4;
        let dir_meta_off = dir_hash_off + dir_hash_size;
        let dir_meta_size = DIR_ENTRY_FIXED as u64;
        let file_hash_off = dir_meta_off + dir_meta_size;
        let file_hash_size = (file_bucket_count as u64) * 4;
        let file_meta_off = file_hash_off + file_hash_size;
        let file_meta_size = u64::from(file_table_len);
        let data_off = (file_meta_off + file_meta_size + 15) & !15;
        let total_size = usize::try_from(data_off.saturating_add(data_cursor)).unwrap_or(0);

        let mut out = Vec::with_capacity(total_size);
        out.extend_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
        out.extend_from_slice(&dir_hash_off.to_le_bytes());
        out.extend_from_slice(&dir_hash_size.to_le_bytes());
        out.extend_from_slice(&dir_meta_off.to_le_bytes());
        out.extend_from_slice(&dir_meta_size.to_le_bytes());
        out.extend_from_slice(&file_hash_off.to_le_bytes());
        out.extend_from_slice(&file_hash_size.to_le_bytes());
        out.extend_from_slice(&file_meta_off.to_le_bytes());
        out.extend_from_slice(&file_meta_size.to_le_bytes());
        out.extend_from_slice(&data_off.to_le_bytes());

        for b in &dir_hash {
            out.extend_from_slice(&b.to_le_bytes());
        }
        // Root directory entry at offset 0.
        let first_file_off = file_meta_offs.first().copied().unwrap_or(NONE);
        out.extend_from_slice(&0u32.to_le_bytes()); // parent
        out.extend_from_slice(&NONE.to_le_bytes()); // sibling
        out.extend_from_slice(&NONE.to_le_bytes()); // first_child_dir
        out.extend_from_slice(&first_file_off.to_le_bytes()); // first_child_file
        out.extend_from_slice(&NONE.to_le_bytes()); // hash_next
        out.extend_from_slice(&0u32.to_le_bytes()); // name_len

        for b in &file_hash {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for (idx, &(name, bytes)) in unique.iter().enumerate() {
            let sibling_off = file_meta_offs.get(idx + 1).copied().unwrap_or(NONE);
            out.extend_from_slice(&0u32.to_le_bytes()); // parent = root
            out.extend_from_slice(&sibling_off.to_le_bytes());
            out.extend_from_slice(&file_data_offs[idx].to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&hash_next[idx].to_le_bytes());
            let name_len = u32::try_from(name.len()).unwrap_or(0);
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        let data_off_usize = usize::try_from(data_off).unwrap_or(out.len());
        if out.len() < data_off_usize {
            out.resize(data_off_usize, 0);
        }
        for &(_, bytes) in &unique {
            out.extend_from_slice(bytes);
            while out.len() % 16 != 0 {
                out.push(0);
            }
        }
        out
    }
}

fn romfs_calc_hash(parent: u32, name: &[u8]) -> u32 {
    let mut hash = parent ^ 0x075b_cd15;
    for &b in name {
        hash = hash.rotate_right(5) ^ u32::from(b);
    }
    hash
}

const fn romfs_hash_table_size(count: usize) -> usize {
    if count < 3 {
        3
    } else if count < 19 {
        count | 1
    } else {
        let mut n = count | 1;
        while n % 2 == 0
            || n % 3 == 0
            || n % 5 == 0
            || n % 7 == 0
            || n % 11 == 0
            || n % 13 == 0
            || n % 17 == 0
        {
            n += 2;
        }
        n
    }
}

/// Slices a `(offset, size)` table whose 64-bit offset/size live at the given
/// header field offsets, validating bounds.
fn table_slice(data: &[u8], offset_field: usize, size_field: usize) -> Result<&[u8], RomFsError> {
    if data.len() < HEADER_SIZE {
        return Err(RomFsError::Truncated);
    }
    let offset = usize::try_from(read_u64(data, offset_field).ok_or(RomFsError::Truncated)?)
        .map_err(|_| RomFsError::Truncated)?;
    let size = usize::try_from(read_u64(data, size_field).ok_or(RomFsError::Truncated)?)
        .map_err(|_| RomFsError::Truncated)?;
    let end = offset.checked_add(size).ok_or(RomFsError::Truncated)?;
    data.get(offset..end).ok_or(RomFsError::Truncated)
}

/// Walks the directory metadata table sequentially, recording each directory's
/// parent and name keyed by its byte offset.
fn parse_dirs(table: &[u8]) -> Result<HashMap<u32, Dir>, RomFsError> {
    let mut dirs = HashMap::new();
    let mut off = 0usize;
    while off + DIR_ENTRY_FIXED <= table.len() {
        let parent = read_u32(table, off).ok_or(RomFsError::Truncated)?;
        let name_size = read_u32(table, off + 0x14).ok_or(RomFsError::Truncated)? as usize;
        let name = read_name(table, off + DIR_ENTRY_FIXED, name_size)?;
        let key = u32::try_from(off).map_err(|_| RomFsError::BadMetadata)?;
        dirs.insert(key, Dir { parent, name });
        off += DIR_ENTRY_FIXED + align4(name_size);
    }
    Ok(dirs)
}

/// Walks the file metadata table sequentially, reconstructing each file's full
/// path from the directory map.
fn parse_files(
    table: &[u8],
    dirs: &HashMap<u32, Dir>,
    data_region: u64,
) -> Result<Vec<RomFsFile>, RomFsError> {
    let mut files = Vec::new();
    let mut off = 0usize;
    while off + FILE_ENTRY_FIXED <= table.len() {
        let parent = read_u32(table, off).ok_or(RomFsError::Truncated)?;
        let file_data_off = read_u64(table, off + 0x08).ok_or(RomFsError::Truncated)?;
        let size = read_u64(table, off + 0x10).ok_or(RomFsError::Truncated)?;
        let name_size = read_u32(table, off + 0x1C).ok_or(RomFsError::Truncated)? as usize;
        let name = read_name(table, off + FILE_ENTRY_FIXED, name_size)?;

        let path = build_path(dirs, parent, &name)?;
        let offset = data_region
            .checked_add(file_data_off)
            .ok_or(RomFsError::BadMetadata)?;
        files.push(RomFsFile { path, offset, size });
        off += FILE_ENTRY_FIXED + align4(name_size);
    }
    Ok(files)
}

/// Reconstructs a file's absolute path by walking parent directories up to the
/// root (offset 0, which has an empty name). A walk longer than the number of
/// directories has revisited one, so parent cycles are an error.
fn build_path(
    dirs: &HashMap<u32, Dir>,
    parent: u32,
    file_name: &str,
) -> Result<String, RomFsError> {
    let mut parts: Vec<&str> = Vec::new();
    let mut cur = parent;
    for _ in 0..=dirs.len().min(MAX_PATH_DEPTH) {
        if cur == 0 || cur == NONE {
            let mut path = String::from("/");
            for part in parts.iter().rev() {
                path.push_str(part);
                path.push('/');
            }
            path.push_str(file_name);
            return Ok(path);
        }
        let dir = dirs.get(&cur).ok_or(RomFsError::BadMetadata)?;
        parts.push(&dir.name);
        cur = dir.parent;
    }
    Err(RomFsError::BadMetadata)
}

#[cfg(test)]
mod tests {
    use super::{RomFs, RomFsError};

    /// Builds a minimal `RomFS`: root with `a.txt`, and a subdir `sub` with
    /// `b.bin`. Layout: header (0x50), dir table, file table, then file data.
    #[allow(clippy::cast_possible_truncation)]
    fn build_romfs() -> Vec<u8> {
        // --- directory metadata table ---
        // Root dir @0: parent 0, name "" (size 0).
        // "sub" dir @0x18: parent 0, name "sub".
        let mut dirs = Vec::new();
        // root
        dirs.extend_from_slice(&0u32.to_le_bytes()); // parent
        dirs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // sibling
        dirs.extend_from_slice(&0x18u32.to_le_bytes()); // first child dir = "sub"
        dirs.extend_from_slice(&0u32.to_le_bytes()); // first child file = a.txt @0
        dirs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // hash sibling
        dirs.extend_from_slice(&0u32.to_le_bytes()); // name size 0
        // "sub" @0x18
        let sub_name = b"sub";
        dirs.extend_from_slice(&0u32.to_le_bytes()); // parent = root
        dirs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        dirs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        dirs.extend_from_slice(&0x20u32.to_le_bytes()); // first child file = b.bin
        dirs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        dirs.extend_from_slice(&(sub_name.len() as u32).to_le_bytes());
        dirs.extend_from_slice(sub_name);
        dirs.push(0); // pad "sub" (3) -> 4

        // --- file data ---
        let a_data = b"hello";
        let b_data = b"world!!";
        let mut filedata = Vec::new();
        let a_off = filedata.len() as u64;
        filedata.extend_from_slice(a_data);
        let b_off = filedata.len() as u64;
        filedata.extend_from_slice(b_data);

        // --- file metadata table ---
        // a.txt @0: parent root(0)
        // b.bin @0x20: parent sub(0x18)
        let mut filetab = Vec::new();
        let a_name = b"a.txt";
        filetab.extend_from_slice(&0u32.to_le_bytes()); // parent root
        filetab.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // sibling
        filetab.extend_from_slice(&a_off.to_le_bytes()); // data offset
        filetab.extend_from_slice(&(a_data.len() as u64).to_le_bytes()); // size
        filetab.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // hash sibling
        filetab.extend_from_slice(&(a_name.len() as u32).to_le_bytes());
        filetab.extend_from_slice(a_name);
        filetab.push(0); // pad "a.txt" (5) -> 8
        filetab.push(0);
        filetab.push(0);
        let b_name = b"b.bin";
        filetab.extend_from_slice(&0x18u32.to_le_bytes()); // parent sub
        filetab.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        filetab.extend_from_slice(&b_off.to_le_bytes());
        filetab.extend_from_slice(&(b_data.len() as u64).to_le_bytes());
        filetab.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        filetab.extend_from_slice(&(b_name.len() as u32).to_le_bytes());
        filetab.extend_from_slice(b_name);
        filetab.push(0);
        filetab.push(0);
        filetab.push(0);

        // --- assemble: header, dir hash (empty), dir table, file hash (empty),
        // file table, data ---
        let header_size = 0x50u64;
        let dir_meta_off = header_size;
        let dir_meta_size = dirs.len() as u64;
        let file_meta_off = dir_meta_off + dir_meta_size;
        let file_meta_size = filetab.len() as u64;
        let data_off = file_meta_off + file_meta_size;

        let mut out = vec![0u8; 0x50];
        out[0x00..0x08].copy_from_slice(&header_size.to_le_bytes());
        // dir/file hash tables: empty, point at 0/0.
        out[0x18..0x20].copy_from_slice(&dir_meta_off.to_le_bytes());
        out[0x20..0x28].copy_from_slice(&dir_meta_size.to_le_bytes());
        out[0x38..0x40].copy_from_slice(&file_meta_off.to_le_bytes());
        out[0x40..0x48].copy_from_slice(&file_meta_size.to_le_bytes());
        out[0x48..0x50].copy_from_slice(&data_off.to_le_bytes());
        out.extend_from_slice(&dirs);
        out.extend_from_slice(&filetab);
        out.extend_from_slice(&filedata);
        out
    }

    #[test]
    fn parses_tree_and_reads_files() {
        let image = build_romfs();
        let romfs = RomFs::read(&image).unwrap();

        let mut paths: Vec<_> = romfs.files().iter().map(|f| f.path.clone()).collect();
        paths.sort();
        assert_eq!(paths, vec!["/a.txt".to_owned(), "/sub/b.bin".to_owned()]);

        assert_eq!(romfs.open(&image, "/a.txt"), Some(&b"hello"[..]));
        assert_eq!(romfs.open(&image, "/sub/b.bin"), Some(&b"world!!"[..]));
        assert_eq!(romfs.open(&image, "/missing"), None);
    }

    #[test]
    fn rejects_truncated_header() {
        assert_eq!(
            RomFs::read(&[0u8; 0x10]).unwrap_err(),
            RomFsError::Truncated,
        );
    }

    #[test]
    fn rejects_directory_parent_cycles() {
        // "sub" (directory offset 0x18) as its own parent.
        let mut image = build_romfs();
        let sub = 0x50 + 0x18;
        image[sub..sub + 4].copy_from_slice(&0x18u32.to_le_bytes());
        assert_eq!(RomFs::read(&image).unwrap_err(), RomFsError::BadMetadata);

        // Two directories that are each other's parent: append "two" (offset
        // 0x34, parent "sub") to the directory table and point "sub" at it.
        let mut image = build_romfs();
        let dir_end = 0x50 + 0x18 + 0x1C;
        let mut two = image[sub..dir_end].to_vec();
        two[0..4].copy_from_slice(&0x18u32.to_le_bytes());
        two[0x18..0x1B].copy_from_slice(b"two");
        image.splice(dir_end..dir_end, two);
        image[0x20..0x28].copy_from_slice(&(0x34u64 + 0x1C).to_le_bytes());
        for field in [0x38, 0x48] {
            let moved = u64::from_le_bytes(image[field..field + 8].try_into().unwrap()) + 0x1C;
            image[field..field + 8].copy_from_slice(&moved.to_le_bytes());
        }
        // Still a valid tree while "sub" hangs off the root.
        let romfs = RomFs::read(&image).unwrap();
        assert_eq!(romfs.open(&image, "/sub/b.bin"), Some(&b"world!!"[..]));
        image[sub..sub + 4].copy_from_slice(&0x34u32.to_le_bytes());
        assert_eq!(RomFs::read(&image).unwrap_err(), RomFsError::BadMetadata);
    }

    #[test]
    fn keeps_files_with_non_utf8_names() {
        let mut image = build_romfs();
        let name = image
            .windows(5)
            .position(|window| window == b"a.txt")
            .unwrap();
        image[name] = 0x82; // Shift-JIS lead byte
        let romfs = RomFs::read(&image).unwrap();
        assert_eq!(romfs.open(&image, "/\u{fffd}.txt"), Some(&b"hello"[..]));
        assert_eq!(romfs.open(&image, "/sub/b.bin"), Some(&b"world!!"[..]));
    }

    #[test]
    fn builds_flat_romfs_round_trip() {
        let img = RomFs::build_flat(&[
            ("/ShapeHigh.dat", b"shape-high"),
            ("OunceTextureLowSRGB.dat", b"tex-low-srgb"),
            ("/ShapeHigh.dat", b"duplicate-ignored"),
        ]);
        let parsed = RomFs::read(&img).expect("parse built RomFS");
        assert_eq!(parsed.files().len(), 2);
        assert_eq!(
            parsed.open(&img, "/ShapeHigh.dat"),
            Some(&b"shape-high"[..])
        );
        assert_eq!(
            parsed.open(&img, "/OunceTextureLowSRGB.dat"),
            Some(&b"tex-low-srgb"[..])
        );
    }
}
