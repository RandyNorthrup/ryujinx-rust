// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Runtime localization manager backed by compile-time validated keys from
//! [`ryujinx_locale_macros::define_locales!`] and all 20 upstream Ryujinx
//! translations in `assets/locales/`.

#![deny(unsafe_code)]

use std::collections::HashMap;

use serde::Deserialize;

ryujinx_locale_macros::define_locales!("assets/locales");

const ROOT_JSON: &str = include_str!("../assets/locales/Root.json");
const RENDERDOC_JSON: &str = include_str!("../assets/locales/RenderDoc.json");

#[derive(Deserialize)]
struct LocaleFile {
    #[serde(rename = "Locales")]
    locales: Vec<LocaleEntry>,
}

#[derive(Deserialize)]
struct LocaleEntry {
    #[serde(rename = "ID")]
    id: String,
    #[serde(rename = "Translations")]
    translations: HashMap<String, Option<String>>,
}

/// Manages localized UI strings for a selected language code (e.g. `"en_US"`,
/// `"ja_JP"`, `"fr_FR"`) with automatic fallback to `en_US`.
#[derive(Debug, Clone)]
pub struct LocaleManager {
    language_code: String,
    strings: HashMap<LocaleKey, String>,
}

impl LocaleManager {
    /// Loads translations for `language_code` across `Root.json` and
    /// `RenderDoc.json`, falling back to `en_US` for missing or blank entries.
    #[must_use]
    pub fn load(language_code: &str) -> Self {
        let code = if SUPPORTED_LOCALES.contains(&language_code) {
            language_code.to_owned()
        } else {
            "en_US".to_owned()
        };
        let mut strings = HashMap::with_capacity(LocaleKey::COUNT);
        Self::load_bundle(ROOT_JSON, None, &code, &mut strings);
        Self::load_bundle(RENDERDOC_JSON, Some("RenderDoc"), &code, &mut strings);
        Self {
            language_code: code,
            strings,
        }
    }

    fn load_bundle(
        json: &str,
        prefix: Option<&str>,
        language_code: &str,
        out: &mut HashMap<LocaleKey, String>,
    ) {
        let Ok(file) = serde_json::from_str::<LocaleFile>(json) else {
            return;
        };
        for entry in file.locales {
            let full_id = match prefix {
                Some(p) => format!("{p}_{}", entry.id),
                None => entry.id,
            };
            let Some(key) = LocaleKey::from_id(&full_id) else {
                continue;
            };
            let translated = entry
                .translations
                .get(language_code)
                .and_then(|opt| opt.as_deref())
                .filter(|s| !s.is_empty())
                .map_or_else(|| key.default_en_us().to_owned(), str::to_owned);
            out.insert(key, translated);
        }
    }

    /// Returns the active BCP-47/underscore language code (e.g. `"en_US"`).
    #[must_use]
    pub fn language_code(&self) -> &str {
        &self.language_code
    }

    /// Returns `true` for right-to-left locales (`ar_SA`, `he_IL`).
    #[must_use]
    pub fn is_rtl(&self) -> bool {
        matches!(self.language_code.as_str(), "ar_SA" | "he_IL")
    }

    /// Looks up the localized string for `key` (falling back to `en_US`).
    #[must_use]
    pub fn get(&self, key: LocaleKey) -> &str {
        self.strings
            .get(&key)
            .map_or_else(|| key.default_en_us(), String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::{LocaleKey, LocaleManager, SUPPORTED_LOCALES};

    #[test]
    fn loads_all_20_upstream_locales_with_fallback_and_rtl() {
        assert_eq!(
            SUPPORTED_LOCALES.len(),
            20,
            "expected all 20 Ryujinx locales"
        );
        const {
            assert!(LocaleKey::COUNT > 400);
        }

        let en = LocaleManager::load("en_US");
        assert!(!en.is_rtl());
        assert_eq!(en.get(LocaleKey::MenuBarActionsOpenMiiEditor), "Mii Editor");
        assert_eq!(
            en.get(LocaleKey::RenderDoc_MenuBarActions_StartCapture),
            "Start RenderDoc Frame Capture"
        );

        let fr = LocaleManager::load("fr_FR");
        assert_eq!(
            fr.get(LocaleKey::MenuBarActionsOpenMiiEditor),
            "Éditeur de Mii"
        );

        let ar = LocaleManager::load("ar_SA");
        assert!(ar.is_rtl());
        // Empty ar_SA entry falls back cleanly to en_US.
        assert_eq!(ar.get(LocaleKey::MenuBarActionsOpenMiiEditor), "Mii Editor");
    }
}
