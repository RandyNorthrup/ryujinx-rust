// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! File-system utility functions.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.FileSystemUtils`.

use std::path::Path;

/// Copy a directory and all its contents to a new location.
///
/// # Errors
///
/// Returns an error if the source does not exist or any I/O operation fails.
pub fn copy_directory(source: &Path, destination: &Path, recursive: bool) -> std::io::Result<()> {
    if !source.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("source directory not found: {}", source.display()),
        ));
    }

    std::fs::create_dir_all(destination)?;

    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let dest_path = destination.join(entry.file_name());

        if file_type.is_dir() {
            if recursive {
                copy_directory(&entry.path(), &dest_path, true)?;
            }
        } else {
            std::fs::copy(entry.path(), dest_path)?;
        }
    }

    Ok(())
}

/// Move a directory and all its contents to a new location.
///
/// This copies the directory tree then removes the source.
///
/// # Errors
///
/// Returns an error if copying or removal fails.
pub fn move_directory(source: &Path, destination: &Path) -> std::io::Result<()> {
    copy_directory(source, destination, true)?;
    std::fs::remove_dir_all(source)?;
    Ok(())
}

/// Replace characters that are invalid in file names with underscores.
#[must_use]
pub fn sanitize_file_name(file_name: &str) -> String {
    // Characters invalid on Windows and/or POSIX
    const INVALID: &[char] = &['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

    file_name
        .chars()
        .map(|c| {
            if c.is_control() || INVALID.contains(&c) {
                '_'
            } else {
                c
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn copy_directory_creates_files() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        let dst = tmp.path().join("dst");

        fs::create_dir_all(src.join("sub")).unwrap();
        fs::write(src.join("a.txt"), b"hello").unwrap();
        fs::write(src.join("sub").join("b.txt"), b"world").unwrap();

        copy_directory(&src, &dst, true).unwrap();

        assert!(dst.join("a.txt").exists());
        assert!(dst.join("sub").join("b.txt").exists());
        assert_eq!(fs::read_to_string(dst.join("a.txt")).unwrap(), "hello");
    }

    #[test]
    fn copy_directory_non_recursive() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        let dst = tmp.path().join("dst");

        fs::create_dir_all(src.join("sub")).unwrap();
        fs::write(src.join("a.txt"), b"hello").unwrap();
        fs::write(src.join("sub").join("b.txt"), b"world").unwrap();

        copy_directory(&src, &dst, false).unwrap();

        assert!(dst.join("a.txt").exists());
        assert!(!dst.join("sub").exists());
    }

    #[test]
    fn move_directory_removes_source() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        let dst = tmp.path().join("dst");

        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("file.txt"), b"data").unwrap();

        move_directory(&src, &dst).unwrap();

        assert!(!src.exists());
        assert!(dst.join("file.txt").exists());
    }

    #[test]
    fn copy_directory_missing_source() {
        let tmp = tempfile::tempdir().unwrap();
        let result = copy_directory(&tmp.path().join("nope"), &tmp.path().join("dst"), true);
        assert!(result.is_err());
    }

    #[test]
    fn sanitize_replaces_invalid_chars() {
        assert_eq!(sanitize_file_name("file<name>.txt"), "file_name_.txt");
        assert_eq!(sanitize_file_name("a:b|c?d*e"), "a_b_c_d_e");
        assert_eq!(sanitize_file_name("normal.txt"), "normal.txt");
        assert_eq!(sanitize_file_name("path/to\\file"), "path_to_file");
    }

    #[test]
    fn sanitize_replaces_control_chars() {
        assert_eq!(sanitize_file_name("a\x00b\x1fc"), "a_b_c");
    }
}
