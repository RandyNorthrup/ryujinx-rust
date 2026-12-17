// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Content management (`ncm`) and location resolution (`lr`).
//!
//! A [`ContentManager`] records, per title, the storage path of each content
//! type (program/control/meta/...) -- the HLE analogue of registering NCAs from
//! a CNMT -- and resolves a `(title_id, content_type)` to its path (the role of
//! the `lr` location resolver).
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Ncm` + `ContentManager`.

use std::collections::HashMap;

/// NCA content type (matches the libhac/Horizon content-type ordering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContentType {
    /// CNMT metadata.
    Meta,
    /// Executable program (the main NCA).
    Program,
    /// Generic data.
    Data,
    /// Control (icon + `NACP`).
    Control,
    /// HTML manual.
    HtmlDocument,
    /// Legal information.
    LegalInformation,
}

/// Where a piece of content lives and what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentEntry {
    /// Owning title id.
    pub title_id: u64,
    /// What kind of content this is.
    pub content_type: ContentType,
    /// Storage path (e.g. a `mount:/...` path to the NCA).
    pub path: String,
}

/// Registers content per title and resolves `(title, type)` to a path.
#[derive(Debug, Default)]
pub struct ContentManager {
    entries: HashMap<(u64, ContentType), String>,
}

impl ContentManager {
    /// Create an empty content manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `path` as the content of `content_type` for `title_id`,
    /// replacing any prior registration (the role of `ncm` registration).
    pub fn register(&mut self, title_id: u64, content_type: ContentType, path: impl Into<String>) {
        self.entries.insert((title_id, content_type), path.into());
    }

    /// Resolve the path for `(title_id, content_type)` (the role of `lr`).
    #[must_use]
    pub fn resolve(&self, title_id: u64, content_type: ContentType) -> Option<&str> {
        self.entries
            .get(&(title_id, content_type))
            .map(String::as_str)
    }

    /// `true` if any content is registered for `title_id`.
    #[must_use]
    pub fn has_title(&self, title_id: u64) -> bool {
        self.entries.keys().any(|(tid, _)| *tid == title_id)
    }

    /// All content entries for `title_id`.
    #[must_use]
    pub fn entries_for(&self, title_id: u64) -> Vec<ContentEntry> {
        let mut out: Vec<ContentEntry> = self
            .entries
            .iter()
            .filter(|((tid, _), _)| *tid == title_id)
            .map(|((tid, ty), path)| ContentEntry {
                title_id: *tid,
                content_type: *ty,
                path: path.clone(),
            })
            .collect();
        out.sort_by_key(|e| format!("{:?}", e.content_type));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{ContentManager, ContentType};

    #[test]
    fn register_and_resolve_content() {
        let mut cm = ContentManager::new();
        let title = 0x0100_0000_0000_8000;
        cm.register(title, ContentType::Program, "nand:/program.nca");
        cm.register(title, ContentType::Control, "nand:/control.nca");

        assert_eq!(
            cm.resolve(title, ContentType::Program),
            Some("nand:/program.nca")
        );
        assert_eq!(
            cm.resolve(title, ContentType::Control),
            Some("nand:/control.nca")
        );
        assert_eq!(cm.resolve(title, ContentType::Data), None);
        assert_eq!(cm.resolve(0xDEAD, ContentType::Program), None);
        assert!(cm.has_title(title));
        assert!(!cm.has_title(0xDEAD));
        assert_eq!(cm.entries_for(title).len(), 2);
    }

    #[test]
    fn register_replaces_prior_path() {
        let mut cm = ContentManager::new();
        cm.register(1, ContentType::Program, "old");
        cm.register(1, ContentType::Program, "new");
        assert_eq!(cm.resolve(1, ContentType::Program), Some("new"));
        assert_eq!(cm.entries_for(1).len(), 1);
    }
}
