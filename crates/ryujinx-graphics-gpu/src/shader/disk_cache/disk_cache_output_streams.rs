// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Output file streams for the disk shader cache.

use std::fs::File;

/// Container for the four output file streams used by the disk shader cache.
///
/// Holds shared (guest) and host table-of-contents + data streams.
#[derive(Debug)]
pub struct DiskCacheOutputStreams {
    /// Shared table of contents (TOC) file.
    pub toc_file: File,
    /// Shared data file.
    pub data_file: File,
    /// Host table of contents (TOC) file.
    pub host_toc_file: File,
    /// Host data file.
    pub host_data_file: File,
}

impl DiskCacheOutputStreams {
    /// Creates a new output stream container.
    #[must_use]
    pub const fn new(
        toc_file: File,
        data_file: File,
        host_toc_file: File,
        host_data_file: File,
    ) -> Self {
        Self {
            toc_file,
            data_file,
            host_toc_file,
            host_data_file,
        }
    }
}
