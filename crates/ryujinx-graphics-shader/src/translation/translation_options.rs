// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Translation options (target API, language, flags).

use super::target::{TargetApi, TargetLanguage, TranslationFlags};

/// Immutable options that control shader translation.
#[derive(Debug, Clone, Copy)]
pub struct TranslationOptions {
    /// Output shader language.
    pub target_language: TargetLanguage,
    /// Backend graphics API.
    pub target_api: TargetApi,
    /// Translation flags.
    pub flags: TranslationFlags,
}

impl Default for TranslationOptions {
    fn default() -> Self {
        Self {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::NONE,
        }
    }
}
