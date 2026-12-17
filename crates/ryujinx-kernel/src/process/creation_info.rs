// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Process creation parameters. Mirrors C# `ProcessCreationInfo`.

/// The information needed to create a process, derived from its NPDM/program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessCreationInfo {
    /// Process name.
    pub name: String,
    /// Process category/version.
    pub version: u32,
    /// Title id.
    pub title_id: u64,
    /// Base address of the program code.
    pub code_address: u64,
    /// Number of pages of program code.
    pub code_pages_count: u64,
    /// Creation flags (`ProcessCreationFlags`: address-space type, ASLR, …).
    pub flags: u32,
    /// System-resource heap size in pages.
    pub system_resource_pages_count: u32,
}

impl ProcessCreationInfo {
    /// Creates process-creation info.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        title_id: u64,
        code_address: u64,
        code_pages_count: u64,
        flags: u32,
    ) -> Self {
        Self {
            name: name.into(),
            version: 0,
            title_id,
            code_address,
            code_pages_count,
            flags,
            system_resource_pages_count: 0,
        }
    }
}
