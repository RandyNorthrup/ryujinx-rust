// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Downloadable content (DLC) metadata.

use serde::{Deserialize, Serialize};

/// A single DLC NCA file reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadableContentNca {
    /// Full path to the NCA file.
    pub full_path: String,
    /// Title ID of this DLC.
    pub title_id: u64,
    /// Whether this DLC is enabled.
    pub enabled: bool,
}

/// Container for DLC NCA references.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadableContentContainer {
    /// Path to the container file.
    pub container_path: String,
    /// NCA entries within this container.
    pub downloadable_content_nca_list: Vec<DownloadableContentNca>,
}
