// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common disk cache utility functions.

use std::fs::{File, OpenOptions};
use std::path::Path;

use crate::shader::disk_cache::{CompressionAlgorithm, DiskCacheLoadError, DiskCacheLoadResult};

/// Opens a file for read or write.
///
/// # Errors
///
/// Returns [`DiskCacheLoadError`] with [`DiskCacheLoadResult::NoAccess`] if the
/// file cannot be opened.
pub fn open_file(
    base_path: &Path,
    file_name: &str,
    writable: bool,
) -> Result<File, DiskCacheLoadError> {
    let full_path = base_path.join(file_name);

    let result = if writable {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&full_path)
    } else {
        File::open(&full_path)
    };

    result.map_err(|_| DiskCacheLoadError::from_result(DiskCacheLoadResult::NoAccess))
}

/// Gets the compression algorithm used when writing the disk cache.
#[must_use]
pub const fn get_compression_algorithm() -> CompressionAlgorithm {
    CompressionAlgorithm::Brotli
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compression_algorithm_is_brotli() {
        assert_eq!(get_compression_algorithm(), CompressionAlgorithm::Brotli);
    }

    #[test]
    fn open_file_write_creates() {
        let dir = std::env::temp_dir().join("ryujinx_test_disk_cache_common");
        let _ = std::fs::create_dir_all(&dir);
        let f = open_file(&dir, "test_write.bin", true);
        assert!(f.is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_file_read_missing_errors() {
        let dir = std::env::temp_dir().join("ryujinx_test_disk_cache_common_missing");
        let _ = std::fs::create_dir_all(&dir);
        let f = open_file(&dir, "nonexistent.bin", false);
        assert!(f.is_err());
        let err = f.unwrap_err();
        assert_eq!(err.result, DiskCacheLoadResult::NoAccess);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
