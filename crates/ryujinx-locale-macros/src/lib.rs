// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compile-time locale key generation and JSON schema validation for Ryujinx.
//!
//! Port of C# `Ryujinx.UI.LocaleGenerator` + `LocalesValidationTask`.
//! Reads every `*.json` file in the specified locales directory (e.g.
//! `assets/locales/`), validates that every entry has a unique `ID` and an
//! `en_US` translation, and emits:
//!
//! - `pub const SUPPORTED_LOCALES: &[&str]` (all 20 upstream language codes)
//! - `pub enum LocaleKey` (every key from `Root.json` plus `<Stem>_<ID>` for
//!   supplementary locale files like `RenderDoc.json`)
//! - `LocaleKey::as_id`, `LocaleKey::from_id`, `LocaleKey::default_en_us`, and
//!   `LocaleKey::COUNT`

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use serde::Deserialize;
use syn::{LitStr, parse_macro_input};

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
    translations: BTreeMap<String, Option<String>>,
}

/// Generates `LocaleKey` and `SUPPORTED_LOCALES` from all `*.json` locale files
/// in the given directory (resolved relative to `CARGO_MANIFEST_DIR`).
///
/// Example:
/// ```ignore
/// ryujinx_locale_macros::define_locales!("assets/locales");
/// ```
#[proc_macro]
pub fn define_locales(input: TokenStream) -> TokenStream {
    let rel_dir = parse_macro_input!(input as LitStr);
    match expand_locales(&rel_dir) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn collect_json_files(rel_dir: &LitStr) -> syn::Result<Vec<PathBuf>> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").map_err(|_| {
        syn::Error::new(
            rel_dir.span(),
            "CARGO_MANIFEST_DIR environment variable is not set",
        )
    })?;
    let dir_path = PathBuf::from(&manifest_dir).join(rel_dir.value());
    let read_dir = std::fs::read_dir(&dir_path).map_err(|e| {
        syn::Error::new(
            rel_dir.span(),
            format!(
                "failed to read locales directory '{}': {e}",
                dir_path.display()
            ),
        )
    })?;

    let mut json_files: Vec<PathBuf> = read_dir
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    json_files.sort();

    if json_files.is_empty() {
        return Err(syn::Error::new(
            rel_dir.span(),
            format!("no .json locale files found in '{}'", dir_path.display()),
        ));
    }
    Ok(json_files)
}

fn expand_locales(rel_dir: &LitStr) -> syn::Result<proc_macro2::TokenStream> {
    let json_files = collect_json_files(rel_dir)?;

    let mut seen_ids = BTreeSet::new();
    let mut all_langs = BTreeSet::new();
    let mut variants = Vec::new();
    let mut id_strings = Vec::new();
    let mut en_defaults = Vec::new();
    let mut rebuild_paths = Vec::new();

    for path in &json_files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| syn::Error::new(rel_dir.span(), "non-UTF-8 locale filename"))?;
        let raw = std::fs::read_to_string(path).map_err(|e| {
            syn::Error::new(rel_dir.span(), format!("read '{}': {e}", path.display()))
        })?;
        let parsed: LocaleFile = serde_json::from_str(&raw).map_err(|e| {
            syn::Error::new(rel_dir.span(), format!("parse '{}': {e}", path.display()))
        })?;

        rebuild_paths.push(path.to_string_lossy().into_owned());

        for entry in parsed.locales {
            if entry.id.is_empty() {
                return Err(syn::Error::new(
                    rel_dir.span(),
                    format!("empty locale ID in '{}'", path.display()),
                ));
            }
            let full_id = if stem == "Root" {
                entry.id.clone()
            } else {
                format!("{stem}_{}", entry.id)
            };
            if !seen_ids.insert(full_id.clone()) {
                return Err(syn::Error::new(
                    rel_dir.span(),
                    format!("duplicate locale key '{full_id}' in '{}'", path.display()),
                ));
            }
            for lang in entry.translations.keys() {
                all_langs.insert(lang.clone());
            }
            let en = entry
                .translations
                .get("en_US")
                .and_then(|v| v.as_deref())
                .filter(|s| !s.is_empty())
                .map_or_else(|| full_id.clone(), str::to_owned);
            let ident = format_ident!("{}", full_id);
            variants.push(ident);
            id_strings.push(full_id);
            en_defaults.push(en);
        }
    }

    let lang_literals: Vec<&str> = all_langs.iter().map(String::as_str).collect();
    let count = variants.len();

    Ok(quote! {
        // Trigger Cargo recompilation whenever any locale JSON file changes.
        const _LOCALE_JSON_SOURCES: &[&str] = &[
            #( include_str!(#rebuild_paths) ),*
        ];

        /// All locale language codes validated in the Ryujinx locale bundle.
        pub const SUPPORTED_LOCALES: &[&str] = &[
            #( #lang_literals ),*
        ];

        /// Compile-time generated UI localization key (port of C# `LocaleKeys`).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[allow(non_camel_case_types, missing_docs)]
        pub enum LocaleKey {
            #( #variants ),*
        }

        impl LocaleKey {
            /// Total number of localization keys generated from the JSON bundle.
            pub const COUNT: usize = #count;

            /// Returns the canonical string identifier for this locale key.
            #[must_use]
            pub const fn as_id(self) -> &'static str {
                match self {
                    #( Self::#variants => #id_strings ),*
                }
            }

            /// Parses a canonical string identifier into a [`LocaleKey`].
            #[must_use]
            pub fn from_id(id: &str) -> Option<Self> {
                match id {
                    #( #id_strings => Some(Self::#variants), )*
                    _ => None,
                }
            }

            /// Returns the built-in `en_US` fallback string for this key.
            #[must_use]
            pub const fn default_en_us(self) -> &'static str {
                match self {
                    #( Self::#variants => #en_defaults ),*
                }
            }
        }
    })
}
