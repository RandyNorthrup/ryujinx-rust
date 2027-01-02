// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Built-in application update checker and cryptographically verified in-place
//! self-updater for `SwitchEmu` (supporting both Stable releases and opt-in
//! Nightly pre-releases).
//!
//! Security and reliability guarantees:
//! - Strict HTTPS host allowlist ([`validate_release_url`]) covering GitHub
//!   Releases and the self-hosted `SwitchEmu` Forgejo mirror (`git.switchemu.dev`).
//! - Automatic GitHub -> Forgejo fallback on network, HTTP, or parse failures.
//! - Mandatory `SHA256SUMS.txt` verification before any archive extraction or
//!   file replacement; tampered or unverified downloads are aborted and cleaned
//!   up immediately.
//! - Pure-Rust, `#![deny(unsafe_code)]` `.zip` and `.tar.gz` archive extractors
//!   that reject path traversal (`..`), absolute paths, drive prefixes,
//!   symlinks, hardlinks, and special device entries.
//! - Two-phase atomic in-place file replacement with full rollback on error,
//!   startup cleanup of backed-up `.old` binaries, and zero modification to user
//!   data directories (`Config.json`, saves, `bis/`, mods, keys, firmware).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Primary GitHub Releases API endpoint for the latest stable `SwitchEmu` release.
pub const GITHUB_LATEST_RELEASE_API_URL: &str =
    "https://api.github.com/repos/RandyNorthrup/switchemu/releases/latest";

/// Fallback self-hosted Forgejo API endpoint (GitHub-compatible JSON schema).
pub const FORGEJO_LATEST_RELEASE_API_URL: &str =
    "https://git.switchemu.dev/api/v1/repos/RandyNorthrup/switchemu/releases/latest";

/// Primary GitHub Releases list API endpoint for opt-in Nightly discovery.
pub const GITHUB_RELEASES_LIST_API_URL: &str =
    "https://api.github.com/repos/RandyNorthrup/switchemu/releases?per_page=20";

/// Fallback self-hosted Forgejo Releases list API endpoint for opt-in Nightly discovery.
pub const FORGEJO_RELEASES_LIST_API_URL: &str =
    "https://git.switchemu.dev/api/v1/repos/RandyNorthrup/switchemu/releases?limit=20";

/// Canonical web page listing all `SwitchEmu` releases.
pub const RELEASES_PAGE_URL: &str = "https://github.com/RandyNorthrup/switchemu/releases";

/// Required release checksum manifest asset filename.
pub const SHA256SUMS_ASSET_NAME: &str = "SHA256SUMS.txt";

/// Strict HTTPS hostname allowlist permitted for release discovery and asset downloads.
pub const ALLOWED_RELEASE_HOSTS: &[&str] = &[
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "git.switchemu.dev",
];

/// Manifest filename inside the install directory listing backed-up `.old` files
/// created by the self-updater so they can be removed cleanly on next startup.
const CLEANUP_MANIFEST_NAME: &str = ".switchemu-update-cleanup.json";

/// Temporary staging directory created inside the install directory during an update.
const STAGING_DIR_NAME: &str = ".switchemu-update-staging";

/// Maximum permitted archive or extracted byte total (512 MiB zip-bomb safeguard).
const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum permitted number of extracted files in a single release archive.
const MAX_EXTRACTED_FILES: usize = 512;

/// Maximum permitted metadata block size (PAX / GNU `LongName`) in a TAR archive.
const MAX_TAR_METADATA_BYTES: u64 = 64 * 1024;

/// Streaming buffer size (64 KiB) for SHA-256 hashing and extraction.
const IO_CHUNK_BYTES: usize = 64 * 1024;

/// How often startup cleanup retries, over all files together, while the previous
/// process still holds on to its `.old` files.
const CLEANUP_RETRIES: u32 = 10;

/// Pause before each startup cleanup retry.
const CLEANUP_RETRY_DELAY: Duration = Duration::from_millis(50);

/// Validates that `url` is a clean `https://` URL pointing strictly to an
/// allowlisted `SwitchEmu` release host (GitHub or `git.switchemu.dev`), with
/// no whitespace, control characters, backslashes, or userinfo (`@`).
///
/// # Errors
///
/// Returns an error if `url` violates scheme, character, authority, or host
/// allowlist checks.
pub fn validate_release_url(url: &str) -> Result<()> {
    if url.is_empty() {
        bail!("release URL must not be empty");
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("release URL must not contain whitespace or control characters");
    }
    if url.contains('\\') {
        bail!("release URL must not contain backslashes");
    }
    let Some(rest) = url.strip_prefix("https://") else {
        bail!("release URL must start with https:// (got '{url}')");
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        bail!("release URL is missing a hostname");
    }
    if authority.contains('@') {
        bail!("release URL must not contain userinfo ('@')");
    }
    if authority.contains(':') {
        bail!("release URL must not override the HTTPS port or include credentials");
    }
    let host_lower = authority.to_ascii_lowercase();
    if !ALLOWED_RELEASE_HOSTS.iter().any(|&h| h == host_lower) {
        bail!("release URL host '{authority}' is not in the SwitchEmu release allowlist");
    }
    Ok(())
}

/// A single `SemVer` 2.0.0 pre-release dot-separated identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreReleaseIdent {
    /// Pure numeric identifier compared numerically (e.g., `2 < 10`).
    Numeric(u64),
    /// Alphanumeric identifier compared lexically in ASCII order.
    AlphaNumeric(String),
}

impl Ord for PreReleaseIdent {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Numeric(a), Self::Numeric(b)) => a.cmp(b),
            // SemVer 2.0.0 §11.4.3: numeric identifiers always have lower precedence.
            (Self::Numeric(_), Self::AlphaNumeric(_)) => std::cmp::Ordering::Less,
            (Self::AlphaNumeric(_), Self::Numeric(_)) => std::cmp::Ordering::Greater,
            (Self::AlphaNumeric(a), Self::AlphaNumeric(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreReleaseIdent {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for PreReleaseIdent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Numeric(n) => write!(f, "{n}"),
            Self::AlphaNumeric(s) => f.write_str(s),
        }
    }
}

/// Semantic version (`SemVer` 2.0.0) used to compare running and published
/// `SwitchEmu` releases.
///
/// Build metadata (`+...`) is accepted during parsing and ignored for
/// comparison and equality per `SemVer` 2.0.0 §10.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppVersion {
    /// Major version component.
    pub major: u64,
    /// Minor version component.
    pub minor: u64,
    /// Patch version component.
    pub patch: u64,
    /// Optional dot-separated pre-release identifiers (empty for stable releases).
    pub pre_release: Vec<PreReleaseIdent>,
}

impl AppVersion {
    /// Creates a stable release version (`major.minor.patch`).
    #[must_use]
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self {
            major,
            minor,
            patch,
            pre_release: Vec::new(),
        }
    }

    /// Returns `true` if this version carries pre-release identifiers.
    #[must_use]
    pub fn is_prerelease(&self) -> bool {
        !self.pre_release.is_empty()
    }

    /// Parses a version string such as `"v0.6.0"`, `"0.6.0"`, `"0.6.0-rc.1"`,
    /// or `"0.6.0+build.42"`.
    ///
    /// # Errors
    ///
    /// Returns an error if the string is not a valid `SemVer` 2.0.0 triple.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let without_v = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);
        if without_v.is_empty() {
            bail!("empty version string");
        }

        let (without_build, build_meta) = match without_v.split_once('+') {
            Some((left, right)) => (left, Some(right)),
            None => (without_v, None),
        };
        if let Some(meta) = build_meta {
            if meta.is_empty() {
                bail!("empty build metadata in version '{raw}'");
            }
            for seg in meta.split('.') {
                if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                    bail!("invalid build metadata segment '{seg}' in version '{raw}'");
                }
            }
        }

        let (core, pre_str) = match without_build.split_once('-') {
            Some((left, right)) => (left, Some(right)),
            None => (without_build, None),
        };

        let mut parts = core.split('.');
        let major_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing major version in '{raw}'"))?;
        let minor_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing minor version in '{raw}'"))?;
        let patch_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing patch version in '{raw}'"))?;
        if parts.next().is_some() {
            bail!("too many dot-separated components in version '{raw}'");
        }

        let major = parse_semver_numeric(major_s, raw)?;
        let minor = parse_semver_numeric(minor_s, raw)?;
        let patch = parse_semver_numeric(patch_s, raw)?;

        let mut pre_release = Vec::new();
        if let Some(pre) = pre_str {
            if pre.is_empty() {
                bail!("empty pre-release section in version '{raw}'");
            }
            for seg in pre.split('.') {
                if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                    bail!("invalid pre-release identifier '{seg}' in version '{raw}'");
                }
                if seg.bytes().all(|b| b.is_ascii_digit()) {
                    let n = parse_semver_numeric(seg, raw)?;
                    pre_release.push(PreReleaseIdent::Numeric(n));
                } else {
                    pre_release.push(PreReleaseIdent::AlphaNumeric(seg.to_owned()));
                }
            }
        }

        Ok(Self {
            major,
            minor,
            patch,
            pre_release,
        })
    }
}

fn parse_semver_numeric(seg: &str, full_raw: &str) -> Result<u64> {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
        bail!("non-numeric version segment '{seg}' in '{full_raw}'");
    }
    if seg.len() > 1 && seg.starts_with('0') {
        bail!("leading zero in numeric segment '{seg}' in '{full_raw}'");
    }
    seg.parse::<u64>()
        .with_context(|| format!("numeric overflow in version '{full_raw}'"))
}

impl FromStr for AppVersion {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl Ord for AppVersion {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(
                || match (self.pre_release.is_empty(), other.pre_release.is_empty()) {
                    (true, true) => std::cmp::Ordering::Equal,
                    // Stable release always sorts strictly above a matching pre-release.
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    (false, false) => self.pre_release.cmp(&other.pre_release),
                },
            )
    }
}

impl PartialOrd for AppVersion {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for AppVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre_release.is_empty() {
            f.write_str("-")?;
            for (idx, ident) in self.pre_release.iter().enumerate() {
                if idx > 0 {
                    f.write_str(".")?;
                }
                write!(f, "{ident}")?;
            }
        }
        Ok(())
    }
}

/// Returns the compiled `SwitchEmu` application version from `CARGO_PKG_VERSION`.
#[must_use]
pub fn current_version() -> AppVersion {
    AppVersion::parse(env!("CARGO_PKG_VERSION")).unwrap_or_else(|_| AppVersion::new(0, 0, 0))
}

/// Release channel used when checking for and installing `SwitchEmu` updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateChannel {
    /// Official tagged stable releases (`vX.Y.Z`, default).
    #[default]
    Stable,
    /// Opt-in automated pre-release nightly builds from `main` (`nightly-YYYY-MM-DD-<shortsha>`).
    Nightly,
}

impl UpdateChannel {
    /// All selectable update channels in UI display order.
    pub const ALL: &'static [Self] = &[Self::Stable, Self::Nightly];

    /// Returns the lowercase machine-readable channel name (`"stable"` or `"nightly"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Nightly => "nightly",
        }
    }

    /// Returns a compact display label (`"Stable"` or `"Nightly"`).
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Stable => "Stable",
            Self::Nightly => "Nightly",
        }
    }

    /// Returns the opposite update channel.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Stable => Self::Nightly,
            Self::Nightly => Self::Stable,
        }
    }
}

impl fmt::Display for UpdateChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stable => f.write_str("Stable (Recommended)"),
            Self::Nightly => f.write_str("Nightly (Pre-Release)"),
        }
    }
}

impl FromStr for UpdateChannel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stable" => Ok(Self::Stable),
            "nightly" => Ok(Self::Nightly),
            other => bail!("unknown update channel '{other}' (expected 'stable' or 'nightly')"),
        }
    }
}

/// Parsed immutable nightly release tag (`nightly-YYYY-MM-DD-<shortsha>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NightlyTag {
    /// Raw tag string as published (e.g., `"nightly-2027-01-01-434a0b297"`).
    pub raw: String,
    /// UTC build year (`YYYY`).
    pub year: u16,
    /// UTC build month (`1..=12`).
    pub month: u8,
    /// UTC build day of month (`1..=31`).
    pub day: u8,
    /// Lowercase abbreviated or full Git commit SHA (`7..=40` ASCII hex characters).
    pub short_sha: String,
}

impl NightlyTag {
    /// Parses a dated nightly tag in the form `nightly-YYYY-MM-DD-<shortsha>`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tag does not match the expected 4-segment format,
    /// contains an invalid date component, or has a SHA outside `7..=40` ASCII
    /// hexadecimal characters.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let Some(rest) = trimmed.strip_prefix("nightly-") else {
            bail!("nightly tag '{raw}' must start with 'nightly-'");
        };

        let mut parts = rest.split('-');
        let year_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing year in nightly tag '{raw}'"))?;
        let month_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing month in nightly tag '{raw}'"))?;
        let day_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing day in nightly tag '{raw}'"))?;
        let sha_s = parts
            .next()
            .ok_or_else(|| anyhow!("missing commit SHA in nightly tag '{raw}'"))?;
        if parts.next().is_some() {
            bail!("unexpected extra segments in nightly tag '{raw}'");
        }

        if year_s.len() != 4 || !year_s.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid year '{year_s}' in nightly tag '{raw}'");
        }
        if month_s.len() != 2 || !month_s.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid month '{month_s}' in nightly tag '{raw}'");
        }
        if day_s.len() != 2 || !day_s.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid day '{day_s}' in nightly tag '{raw}'");
        }

        let year = year_s
            .parse::<u16>()
            .with_context(|| format!("parse year in nightly tag '{raw}'"))?;
        let month = month_s
            .parse::<u8>()
            .with_context(|| format!("parse month in nightly tag '{raw}'"))?;
        let day = day_s
            .parse::<u8>()
            .with_context(|| format!("parse day in nightly tag '{raw}'"))?;

        if !(1..=12).contains(&month) {
            bail!("month {month} out of range 1..=12 in nightly tag '{raw}'");
        }
        if !(1..=31).contains(&day) {
            bail!("day {day} out of range 1..=31 in nightly tag '{raw}'");
        }

        if !(7..=40).contains(&sha_s.len()) || !sha_s.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("invalid commit SHA '{sha_s}' in nightly tag '{raw}'");
        }

        Ok(Self {
            raw: trimmed.to_owned(),
            year,
            month,
            day,
            short_sha: sha_s.to_ascii_lowercase(),
        })
    }

    /// Returns `(year, month, day)` for deterministic chronological comparison.
    #[must_use]
    pub const fn date_tuple(&self) -> (u16, u8, u8) {
        (self.year, self.month, self.day)
    }

    /// Returns `true` when `sha` is a valid `>= 7` ASCII hex commit hash matching
    /// this tag's commit (exact match or prefix match in either direction).
    #[must_use]
    pub fn matches_commit(&self, sha: &str) -> bool {
        let normalized = sha.trim().to_ascii_lowercase();
        if normalized.len() < 7 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }
        self.short_sha == normalized
            || normalized.starts_with(&self.short_sha)
            || self.short_sha.starts_with(&normalized)
    }

    /// Converts this nightly tag into a valid `SemVer` 2.0.0 pre-release
    /// [`AppVersion`] (`<base>-nightly.<YYYYMMDD>.g<shortsha>`).
    #[must_use]
    pub fn to_app_version(&self, base: &AppVersion) -> AppVersion {
        let yyyymmdd =
            u64::from(self.year) * 10_000 + u64::from(self.month) * 100 + u64::from(self.day);
        AppVersion {
            major: base.major,
            minor: base.minor,
            patch: base.patch,
            pre_release: vec![
                PreReleaseIdent::AlphaNumeric("nightly".to_owned()),
                PreReleaseIdent::Numeric(yyyymmdd),
                PreReleaseIdent::AlphaNumeric(format!("g{}", self.short_sha)),
            ],
        }
    }
}

impl FromStr for NightlyTag {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Embedded compile-time identity of the currently running `SwitchEmu` binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurrentBuildInfo {
    /// Base semantic version (`CARGO_PKG_VERSION`).
    pub version: AppVersion,
    /// Build channel embedded at compile time (`Stable` unless built by Nightly CI).
    pub channel: UpdateChannel,
    /// Exact nightly release tag embedded at compile time (e.g., `"nightly-2027-01-01-434a0b297"`).
    pub nightly_tag: Option<String>,
    /// Lowercase Git commit SHA embedded at compile time, if available.
    pub git_sha: Option<String>,
}

impl CurrentBuildInfo {
    /// Constructs build identity metadata for a stable build.
    #[allow(dead_code)]
    #[must_use]
    pub const fn stable(version: AppVersion) -> Self {
        Self {
            version,
            channel: UpdateChannel::Stable,
            nightly_tag: None,
            git_sha: None,
        }
    }

    /// Constructs build identity metadata for a nightly pre-release build.
    #[allow(dead_code)]
    #[must_use]
    pub fn nightly(
        version: AppVersion,
        nightly_tag: impl Into<String>,
        git_sha: Option<String>,
    ) -> Self {
        let raw_tag = nightly_tag.into();
        let trimmed_tag = raw_tag.trim();
        let tag = (!trimmed_tag.is_empty()).then(|| trimmed_tag.to_owned());
        let sha = git_sha
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        Self {
            version,
            channel: UpdateChannel::Nightly,
            nightly_tag: tag,
            git_sha: sha,
        }
    }

    /// Returns `true` when this binary was built on the Nightly pre-release channel.
    #[must_use]
    pub const fn is_nightly(&self) -> bool {
        matches!(self.channel, UpdateChannel::Nightly)
    }

    /// Returns a concise user-facing build label (`nightly-YYYY-MM-DD-<shortsha>`
    /// when built from a nightly tag, otherwise `vX.Y.Z`).
    #[must_use]
    pub fn display_label(&self) -> String {
        if let Some(ref tag) = self.nightly_tag {
            return tag.clone();
        }
        if self.is_nightly() {
            if let Some(ref sha) = self.git_sha {
                return format!("v{}-nightly ({sha})", self.version);
            }
        }
        format!("v{}", self.version)
    }
}

/// Returns the compile-time build identity embedded by `build.rs`.
#[must_use]
pub fn current_build_info() -> CurrentBuildInfo {
    let version = current_version();
    let nightly_tag = option_env!("SWITCHEMU_NIGHTLY_TAG")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let git_sha = option_env!("SWITCHEMU_GIT_SHA")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let channel = option_env!("SWITCHEMU_BUILD_CHANNEL")
        .and_then(|raw| raw.parse::<UpdateChannel>().ok())
        .unwrap_or_else(|| {
            if nightly_tag.is_some() {
                UpdateChannel::Nightly
            } else {
                UpdateChannel::Stable
            }
        });
    CurrentBuildInfo {
        version,
        channel,
        nightly_tag,
        git_sha,
    }
}

/// Returns the expected official release archive filename for a given `(os, arch)` pair.
#[must_use]
pub fn platform_asset_name_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") => Some("switchemu-windows-x86_64.zip"),
        ("linux", "x86_64") => Some("switchemu-linux-x86_64.tar.gz"),
        ("macos", "aarch64") => Some("switchemu-macos-arm64.tar.gz"),
        ("macos", "x86_64") => Some("switchemu-macos-x86_64.tar.gz"),
        _ => None,
    }
}

/// Returns the expected official release archive filename for the current host platform.
#[must_use]
pub fn expected_platform_asset_name() -> Option<&'static str> {
    platform_asset_name_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// Returns the primary `SwitchEmu` executable filename for the current host OS.
#[must_use]
pub const fn current_primary_exe_name() -> &'static str {
    #[cfg(windows)]
    {
        "switchemu.exe"
    }
    #[cfg(not(windows))]
    {
        "switchemu"
    }
}

/// Pluggable HTTPS transport used for release discovery and asset download.
pub trait UpdateTransport {
    /// Performs an HTTPS GET request to an allowlisted URL and returns the UTF-8 body.
    ///
    /// # Errors
    ///
    /// Returns an error if URL validation fails, the request fails, or the
    /// response is not valid UTF-8.
    fn get_text(&self, url: &str) -> Result<String>;

    /// Streams an HTTPS GET response from an allowlisted URL directly to `dest`
    /// and returns the total number of bytes written.
    ///
    /// # Errors
    ///
    /// Returns an error if URL validation, file creation, or transfer fails.
    fn download_to_file(&self, url: &str, dest: &Path) -> Result<u64>;
}

/// Production HTTPS transport backed by the host's native `curl` executable
/// with zero shell interpolation and strict TLS / protocol-redirect flags.
#[derive(Debug, Default, Clone, Copy)]
pub struct CurlTransport;

impl CurlTransport {
    /// Arguments for a release API request, up to the URL.
    fn text_curl_args() -> Vec<String> {
        let mut args = Self::base_curl_args("30");
        args.push("-H".to_owned());
        args.push("Accept: application/vnd.github+json".to_owned());
        args
    }

    /// Arguments for a file download, up to the destination. These are not API
    /// responses, so unlike [`Self::text_curl_args`] they do not ask for JSON.
    fn download_curl_args() -> Vec<String> {
        Self::base_curl_args("300")
    }

    fn base_curl_args(max_time_secs: &str) -> Vec<String> {
        let user_agent = format!("User-Agent: SwitchEmu/{}", env!("CARGO_PKG_VERSION"));
        vec![
            "--proto".to_owned(),
            "=https".to_owned(),
            "--proto-redir".to_owned(),
            "=https".to_owned(),
            "--tlsv1.2".to_owned(),
            "--location".to_owned(),
            "--max-redirs".to_owned(),
            "5".to_owned(),
            "--fail".to_owned(),
            "--silent".to_owned(),
            "--show-error".to_owned(),
            "--connect-timeout".to_owned(),
            "15".to_owned(),
            "--max-time".to_owned(),
            max_time_secs.to_owned(),
            "-H".to_owned(),
            user_agent,
        ]
    }
}

impl UpdateTransport for CurlTransport {
    fn get_text(&self, url: &str) -> Result<String> {
        validate_release_url(url)?;
        let mut args = Self::text_curl_args();
        args.push("--".to_owned());
        args.push(url.to_owned());

        let output = Command::new("curl")
            .args(&args)
            .output()
            .with_context(|| format!("launch curl for {url}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "HTTPS GET failed for {url} ({}): {}",
                output.status,
                stderr.trim()
            );
        }
        String::from_utf8(output.stdout)
            .with_context(|| format!("non-UTF-8 HTTP response from {url}"))
    }

    fn download_to_file(&self, url: &str, dest: &Path) -> Result<u64> {
        validate_release_url(url)?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create download directory {}", parent.display()))?;
        }
        let args = Self::download_curl_args();
        let output = Command::new("curl")
            .args(&args)
            .arg("-o")
            .arg(dest)
            .arg("--")
            .arg(url)
            .output()
            .with_context(|| format!("launch curl to download {url}"))?;
        if !output.status.success() {
            let _ = fs::remove_file(dest);
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "HTTPS download failed for {url} ({}): {}",
                output.status,
                stderr.trim()
            );
        }
        let meta = fs::metadata(dest)
            .with_context(|| format!("inspect downloaded file {}", dest.display()))?;
        Ok(meta.len())
    }
}

/// Downloadable release artifact metadata from GitHub or Forgejo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseAsset {
    /// Asset filename (e.g., `switchemu-windows-x86_64.zip`).
    pub name: String,
    /// Validated `https://` download URL on an allowlisted host.
    pub download_url: String,
    /// Declared size in bytes.
    pub size: u64,
}

/// Whether the running `SwitchEmu` installation directory can be updated in-place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallWritability {
    /// The install directory passed a create-and-delete write probe.
    Writable,
    /// In-place replacement cannot proceed (e.g., `Program Files`, `/usr/bin`,
    /// Flatpak, `AppImage`, or read-only volume).
    ReadOnly {
        /// Directory that failed the writability probe.
        dir: PathBuf,
        /// Human-readable explanation and manual-update guidance.
        reason: String,
    },
}

impl InstallWritability {
    /// Returns `true` when in-place updates can write into the install directory.
    #[must_use]
    pub const fn is_writable(&self) -> bool {
        matches!(self, Self::Writable)
    }
}

/// Metadata for an available `SwitchEmu` release update (Stable or Nightly).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseUpdateInfo {
    /// Currently running application base version.
    pub current: AppVersion,
    /// Latest available semantic version (prerelease `SemVer` for Nightly).
    pub latest: AppVersion,
    /// Raw release tag (e.g., `"v0.6.0"` or `"nightly-2027-01-01-434a0b297"`).
    pub tag_name: String,
    /// Release title / headline.
    pub title: String,
    /// Markdown release notes body.
    pub release_notes: String,
    /// Validated `https://` release web page URL.
    pub html_url: String,
    /// Publication timestamp string from the API.
    pub published_at: String,
    /// Which release endpoint served this metadata (`"GitHub"` or `"Forgejo Mirror"`).
    pub source_label: String,
    /// Matched release archive asset for the host OS/architecture, if published.
    pub asset: Option<ReleaseAsset>,
    /// Required `SHA256SUMS.txt` checksum manifest asset, if published.
    pub checksums_asset: Option<ReleaseAsset>,
    /// Install directory writability status.
    pub writability: InstallWritability,
    /// Update channel that produced this candidate (`Stable` or `Nightly`).
    pub channel: UpdateChannel,
    /// User-facing label of the currently running build (`"v0.5.0"` or `"nightly-..."`).
    pub current_label: String,
}

impl ReleaseUpdateInfo {
    /// Returns `true` when this update comes from the opt-in Nightly pre-release channel.
    #[must_use]
    pub const fn is_nightly(&self) -> bool {
        matches!(self.channel, UpdateChannel::Nightly)
    }

    /// Returns the user-facing target build label (`tag_name` for Nightly, `vX.Y.Z` for Stable).
    #[must_use]
    pub fn target_label(&self) -> String {
        if self.is_nightly() {
            self.tag_name.clone()
        } else {
            format!("v{}", self.latest)
        }
    }

    /// Returns `true` only when a matching platform archive, a `SHA256SUMS.txt`
    /// manifest, and a writable install directory are all present.
    #[must_use]
    pub const fn can_self_update(&self) -> bool {
        self.asset.is_some() && self.checksums_asset.is_some() && self.writability.is_writable()
    }

    /// Returns a concise human-readable reason why in-place self-update is
    /// disabled, or `None` when [`Self::can_self_update`] is `true`.
    #[must_use]
    pub fn self_update_block_reason(&self) -> Option<String> {
        if let InstallWritability::ReadOnly { ref reason, .. } = self.writability {
            return Some(reason.clone());
        }
        if self.asset.is_none() {
            return Some(format!(
                "No pre-built release archive found for {}/{} — download manually from the release page.",
                std::env::consts::OS,
                std::env::consts::ARCH
            ));
        }
        if self.checksums_asset.is_none() {
            return Some(format!(
                "Release is missing {SHA256SUMS_ASSET_NAME}; automatic update refused for safety."
            ));
        }
        None
    }
}

/// Outcome of querying the release endpoints for updates.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum UpdateCheckOutcome {
    /// Running build is already up to date for the queried release channel.
    UpToDate {
        /// Currently running base version.
        current: AppVersion,
        /// Latest version seen on the server (or `current` if no qualifying release exists).
        latest: AppVersion,
        /// Release channel that was queried.
        channel: UpdateChannel,
        /// Raw release tag seen on the server (e.g., `"v0.5.0"` or `"nightly-2027-01-01-434a0b297"`).
        latest_tag: Option<String>,
    },
    /// A newer release is available on the queried channel.
    UpdateAvailable(ReleaseUpdateInfo),
}

/// Live stage notifications emitted during [`download_and_apply_update_with_transport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateStage {
    /// Fetching `SHA256SUMS.txt` from the release endpoint.
    DownloadingChecksums,
    /// Streaming the platform archive to the staging folder.
    DownloadingArchive {
        /// Filename being downloaded.
        asset_name: String,
    },
    /// Computing and comparing the SHA-256 digest of the downloaded archive.
    VerifyingSha256 {
        /// Filename being verified.
        asset_name: String,
    },
    /// Extracting the verified `.zip` or `.tar.gz` archive into staging.
    ExtractingArchive {
        /// Filename being extracted.
        asset_name: String,
    },
    /// Atomically swapping old binaries/DLLs with the newly extracted release files.
    ApplyingFiles,
}

impl fmt::Display for UpdateStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DownloadingChecksums => write!(f, "Fetching {SHA256SUMS_ASSET_NAME}..."),
            Self::DownloadingArchive { asset_name } => write!(f, "Downloading {asset_name}..."),
            Self::VerifyingSha256 { asset_name } => {
                write!(f, "Verifying SHA-256 of {asset_name}...")
            }
            Self::ExtractingArchive { asset_name } => write!(f, "Extracting {asset_name}..."),
            Self::ApplyingFiles => f.write_str("Applying verified update in-place..."),
        }
    }
}

/// Result summary returned after a verified in-place update completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedUpdate {
    /// Version that was running before the swap.
    pub previous_version: AppVersion,
    /// Version that was installed.
    pub new_version: AppVersion,
    /// Raw release tag that was installed (e.g., `"v0.6.0"` or `"nightly-2027-01-01-434a0b297"`).
    pub new_tag: String,
    /// Update channel of the installed release.
    pub channel: UpdateChannel,
    /// Path to the newly installed primary executable.
    pub primary_exe: PathBuf,
    /// Filenames installed into the install directory.
    pub files_installed: Vec<String>,
    /// Filenames the replaced files were backed up as. Unix has already removed them.
    pub backup_files: Vec<String>,
    /// Verified lowercase 64-hex SHA-256 digest of the installed release archive.
    pub verified_sha256: String,
}

impl AppliedUpdate {
    /// Returns the user-facing label for the installed build (`new_tag` for
    /// Nightly, `vX.Y.Z` for Stable).
    #[must_use]
    pub fn target_label(&self) -> String {
        if matches!(self.channel, UpdateChannel::Nightly) && !self.new_tag.is_empty() {
            self.new_tag.clone()
        } else {
            format!("v{}", self.new_version)
        }
    }
}

#[derive(Debug, Deserialize)]
struct ReleaseApiAsset {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    browser_download_url: Option<String>,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Deserialize)]
struct ReleaseApiPayload {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<ReleaseApiAsset>,
}

/// Probes whether `install_dir` permits creating and deleting files (required
/// for atomic in-place self-updates).
#[must_use]
pub fn probe_install_writability(install_dir: &Path) -> InstallWritability {
    if !install_dir.is_dir() {
        return InstallWritability::ReadOnly {
            dir: install_dir.to_path_buf(),
            reason: format!(
                "Install directory '{}' does not exist or is not accessible.",
                install_dir.display()
            ),
        };
    }

    let probe_name = format!(".switchemu-write-probe-{}", std::process::id());
    let probe_path = install_dir.join(probe_name);

    let write_res = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&probe_path);

    match write_res {
        Ok(file) => {
            drop(file);
            if let Err(err) = fs::remove_file(&probe_path) {
                return InstallWritability::ReadOnly {
                    dir: install_dir.to_path_buf(),
                    reason: format!(
                        "Install directory '{}' is not cleanly writable ({err}). Move SwitchEmu to a user-writable folder or download manually.",
                        install_dir.display()
                    ),
                };
            }
            InstallWritability::Writable
        }
        Err(err) => InstallWritability::ReadOnly {
            dir: install_dir.to_path_buf(),
            reason: format!(
                "Install directory '{}' is read-only ({err}). Download the release manually or move SwitchEmu to a user-writable folder.",
                install_dir.display()
            ),
        },
    }
}

/// Probes writability for the currently running executable's directory,
/// additionally detecting immutable sandboxed Linux packaging (Flatpak / `AppImage`).
#[must_use]
pub fn probe_current_install_writability() -> InstallWritability {
    #[cfg(target_os = "linux")]
    {
        if Path::new("/.flatpak-info").exists() {
            return InstallWritability::ReadOnly {
                dir: PathBuf::from("/app"),
                reason: "Running inside a Flatpak sandbox — update SwitchEmu via your Flatpak package manager or download manually.".to_owned(),
            };
        }
        if std::env::var_os("APPIMAGE").is_some() {
            return InstallWritability::ReadOnly {
                dir: std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(Path::to_path_buf))
                    .unwrap_or_else(|| PathBuf::from(".")),
                reason:
                    "Running from an immutable AppImage — download the updated release from GitHub."
                        .to_owned(),
            };
        }
    }

    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .map_or_else(
            || InstallWritability::ReadOnly {
                dir: PathBuf::from("."),
                reason: "Could not determine the SwitchEmu installation directory.".to_owned(),
            },
            |dir| probe_install_writability(&dir),
        )
}

/// Queries GitHub Releases (falling back automatically to the self-hosted
/// Forgejo mirror on `git.switchemu.dev`) on the [`UpdateChannel::Stable`]
/// channel using the default [`CurlTransport`].
///
/// # Errors
///
/// Returns an error if both GitHub and the Forgejo mirror fail to respond with
/// valid release metadata.
#[allow(dead_code)]
pub fn check_for_updates() -> Result<UpdateCheckOutcome> {
    check_for_updates_for_channel(UpdateChannel::Stable)
}

/// Queries GitHub Releases (falling back automatically to the self-hosted
/// Forgejo mirror on `git.switchemu.dev`) for the specified [`UpdateChannel`]
/// using the default [`CurlTransport`].
///
/// # Errors
///
/// Returns an error if both GitHub and the Forgejo mirror fail to respond with
/// valid release metadata.
pub fn check_for_updates_for_channel(channel: UpdateChannel) -> Result<UpdateCheckOutcome> {
    let running = current_build_info();
    let writability = probe_current_install_writability();
    check_for_updates_for_channel_with_transport(
        &CurlTransport,
        &running,
        channel,
        expected_platform_asset_name(),
        writability,
    )
}

/// Checks for a newer stable release using a caller-supplied [`UpdateTransport`].
///
/// Queries GitHub first and falls back to `git.switchemu.dev` on network, HTTP,
/// or JSON parse failures. Draft and pre-release entries are skipped cleanly.
///
/// # Errors
///
/// Returns an error only if both GitHub and Forgejo fail with transport or
/// parse errors.
#[allow(dead_code)]
pub fn check_for_updates_with_transport<T: UpdateTransport>(
    transport: &T,
    current: &AppVersion,
    platform_asset_name: Option<&str>,
    writability: InstallWritability,
) -> Result<UpdateCheckOutcome> {
    let running = CurrentBuildInfo::stable(current.clone());
    check_for_updates_for_channel_with_transport(
        transport,
        &running,
        UpdateChannel::Stable,
        platform_asset_name,
        writability,
    )
}

/// Checks for an update on `channel` (`Stable` or opt-in `Nightly`) using a
/// caller-supplied [`UpdateTransport`].
///
/// Queries GitHub first and automatically falls back to the self-hosted Forgejo
/// mirror on `git.switchemu.dev` on network, HTTP, or JSON parse failures.
///
/// # Errors
///
/// Returns an error only if both GitHub and Forgejo fail with transport or
/// parse errors.
pub fn check_for_updates_for_channel_with_transport<T: UpdateTransport>(
    transport: &T,
    running: &CurrentBuildInfo,
    channel: UpdateChannel,
    platform_asset_name: Option<&str>,
    writability: InstallWritability,
) -> Result<UpdateCheckOutcome> {
    tracing::debug!(channel = channel.as_str(), "checking for SwitchEmu updates");
    match channel {
        UpdateChannel::Stable => check_stable_updates_with_transport(
            transport,
            running,
            platform_asset_name,
            writability,
        ),
        UpdateChannel::Nightly => check_nightly_updates_with_transport(
            transport,
            running,
            platform_asset_name,
            writability,
        ),
    }
}

fn check_stable_updates_with_transport<T: UpdateTransport>(
    transport: &T,
    running: &CurrentBuildInfo,
    platform_asset_name: Option<&str>,
    writability: InstallWritability,
) -> Result<UpdateCheckOutcome> {
    let endpoints = [
        (GITHUB_LATEST_RELEASE_API_URL, "GitHub"),
        (FORGEJO_LATEST_RELEASE_API_URL, "Forgejo Mirror"),
    ];

    let mut errors: Vec<String> = Vec::new();
    let mut saw_skipped_release = false;

    for (url, source_label) in endpoints {
        match fetch_and_parse_release(transport, url) {
            Ok(payload) => {
                if payload.draft || payload.prerelease {
                    tracing::info!(
                        source = source_label,
                        tag = %payload.tag_name,
                        draft = payload.draft,
                        prerelease = payload.prerelease,
                        "skipping draft/prerelease update candidate"
                    );
                    saw_skipped_release = true;
                    continue;
                }
                let latest = match AppVersion::parse(&payload.tag_name) {
                    Ok(v) => v,
                    Err(err) => {
                        let msg = format!(
                            "{source_label}: invalid release tag '{}': {err}",
                            payload.tag_name
                        );
                        tracing::warn!("{msg}");
                        errors.push(msg);
                        continue;
                    }
                };
                if latest.is_prerelease() {
                    tracing::info!(
                        source = source_label,
                        tag = %payload.tag_name,
                        "skipping SemVer prerelease tag"
                    );
                    saw_skipped_release = true;
                    continue;
                }
                let is_up_to_date = if running.is_nightly() {
                    latest < running.version
                } else {
                    latest <= running.version
                };
                if is_up_to_date {
                    return Ok(UpdateCheckOutcome::UpToDate {
                        current: running.version.clone(),
                        latest,
                        channel: UpdateChannel::Stable,
                        latest_tag: Some(payload.tag_name),
                    });
                }

                let info = build_release_update_info(
                    payload,
                    running,
                    latest,
                    UpdateChannel::Stable,
                    source_label,
                    platform_asset_name,
                    writability,
                );
                return Ok(UpdateCheckOutcome::UpdateAvailable(info));
            }
            Err(err) => {
                let msg = format!("{source_label} ({url}): {err}");
                tracing::warn!("update check endpoint failed, trying fallback if available: {msg}");
                errors.push(msg);
            }
        }
    }

    if saw_skipped_release {
        return Ok(UpdateCheckOutcome::UpToDate {
            current: running.version.clone(),
            latest: running.version.clone(),
            channel: UpdateChannel::Stable,
            latest_tag: None,
        });
    }

    bail!("all update endpoints failed: {}", errors.join(" | "))
}

fn check_nightly_updates_with_transport<T: UpdateTransport>(
    transport: &T,
    running: &CurrentBuildInfo,
    platform_asset_name: Option<&str>,
    writability: InstallWritability,
) -> Result<UpdateCheckOutcome> {
    let endpoints = [
        (GITHUB_RELEASES_LIST_API_URL, "GitHub"),
        (FORGEJO_RELEASES_LIST_API_URL, "Forgejo Mirror"),
    ];

    let mut errors: Vec<String> = Vec::new();
    let mut saw_no_nightly = false;

    for (url, source_label) in endpoints {
        match fetch_and_parse_release_list(transport, url) {
            Ok(payloads) => {
                let Some((_, candidate, parsed_tag)) = select_newest_nightly(payloads) else {
                    tracing::info!(
                        source = source_label,
                        "no published nightly pre-release found in release list"
                    );
                    saw_no_nightly = true;
                    continue;
                };

                let latest = parsed_tag.as_ref().map_or_else(
                    || AppVersion {
                        major: running.version.major,
                        minor: running.version.minor,
                        patch: running.version.patch,
                        pre_release: vec![PreReleaseIdent::AlphaNumeric("nightly".to_owned())],
                    },
                    |tag| tag.to_app_version(&running.version),
                );

                if !is_nightly_update_newer(running, &candidate.tag_name, parsed_tag.as_ref()) {
                    return Ok(UpdateCheckOutcome::UpToDate {
                        current: running.version.clone(),
                        latest,
                        channel: UpdateChannel::Nightly,
                        latest_tag: Some(candidate.tag_name),
                    });
                }

                let info = build_release_update_info(
                    candidate,
                    running,
                    latest,
                    UpdateChannel::Nightly,
                    source_label,
                    platform_asset_name,
                    writability,
                );
                return Ok(UpdateCheckOutcome::UpdateAvailable(info));
            }
            Err(err) => {
                let msg = format!("{source_label} ({url}): {err}");
                tracing::warn!(
                    "nightly update endpoint failed, trying fallback if available: {msg}"
                );
                errors.push(msg);
            }
        }
    }

    if saw_no_nightly {
        return Ok(UpdateCheckOutcome::UpToDate {
            current: running.version.clone(),
            latest: running.version.clone(),
            channel: UpdateChannel::Nightly,
            latest_tag: running.nightly_tag.clone(),
        });
    }

    bail!("all update endpoints failed: {}", errors.join(" | "))
}

fn select_newest_nightly(
    payloads: Vec<ReleaseApiPayload>,
) -> Option<(usize, ReleaseApiPayload, Option<NightlyTag>)> {
    let mut best: Option<(usize, ReleaseApiPayload, Option<NightlyTag>)> = None;
    for (idx, payload) in payloads.into_iter().enumerate() {
        if payload.draft {
            continue;
        }
        let parsed_tag = NightlyTag::parse(&payload.tag_name).ok();
        let is_nightly_candidate = parsed_tag.is_some()
            || (payload.prerelease && payload.tag_name.starts_with("nightly-"));
        if !is_nightly_candidate {
            continue;
        }
        let replace = match &best {
            None => true,
            Some((best_idx, best_payload, best_parsed)) => {
                let cand_key = (
                    parsed_tag.is_some(),
                    parsed_tag.as_ref().map(NightlyTag::date_tuple),
                    payload.published_at.as_deref().unwrap_or(""),
                    std::cmp::Reverse(idx),
                );
                let best_key = (
                    best_parsed.is_some(),
                    best_parsed.as_ref().map(NightlyTag::date_tuple),
                    best_payload.published_at.as_deref().unwrap_or(""),
                    std::cmp::Reverse(*best_idx),
                );
                cand_key > best_key
            }
        };
        if replace {
            best = Some((idx, payload, parsed_tag));
        }
    }
    best
}

fn is_nightly_update_newer(
    running: &CurrentBuildInfo,
    candidate_tag: &str,
    candidate_parsed: Option<&NightlyTag>,
) -> bool {
    // Switching from Stable to opt-in Nightly always offers the latest nightly build.
    if !running.is_nightly() && running.nightly_tag.is_none() {
        return true;
    }

    // Exact tag match (case-insensitive) -> already running this nightly.
    if let Some(ref run_tag) = running.nightly_tag {
        if run_tag.trim().eq_ignore_ascii_case(candidate_tag.trim()) {
            return false;
        }
    }

    let running_parsed = running
        .nightly_tag
        .as_deref()
        .and_then(|tag| NightlyTag::parse(tag).ok());

    if let Some(cand) = candidate_parsed {
        // Same commit SHA (from embedded `SWITCHEMU_GIT_SHA` or nightly tag) ->
        // prevent redundant reinstall on forced rebuilds of the same commit.
        if let Some(ref run_sha) = running.git_sha {
            if cand.matches_commit(run_sha) {
                return false;
            }
        }
        if let Some(ref run_parsed) = running_parsed {
            if cand.matches_commit(&run_parsed.short_sha) {
                return false;
            }
            // Never downgrade to an older UTC nightly date.
            if cand.date_tuple() < run_parsed.date_tuple() {
                return false;
            }
        }
    }

    true
}

fn build_release_update_info(
    payload: ReleaseApiPayload,
    running: &CurrentBuildInfo,
    latest: AppVersion,
    channel: UpdateChannel,
    source_label: &str,
    platform_asset_name: Option<&str>,
    writability: InstallWritability,
) -> ReleaseUpdateInfo {
    let mut matched_asset: Option<ReleaseAsset> = None;
    let mut checksums_asset: Option<ReleaseAsset> = None;

    for raw_asset in payload.assets {
        let name = raw_asset.name.unwrap_or_default();
        let download_url = raw_asset.browser_download_url.unwrap_or_default();
        if name.is_empty() || download_url.is_empty() {
            continue;
        }
        if let Err(err) = validate_release_url(&download_url) {
            tracing::warn!(
                asset = %name,
                url = %download_url,
                "ignoring release asset with non-allowlisted URL: {err}"
            );
            continue;
        }
        let asset = ReleaseAsset {
            name: name.clone(),
            download_url,
            size: raw_asset.size,
        };
        if name == SHA256SUMS_ASSET_NAME {
            checksums_asset = Some(asset);
        } else if platform_asset_name.is_some_and(|expected| name == expected) {
            matched_asset = Some(asset);
        }
    }

    let html_url = payload
        .html_url
        .filter(|u| validate_release_url(u).is_ok())
        .unwrap_or_else(|| RELEASES_PAGE_URL.to_owned());

    let default_title = match channel {
        UpdateChannel::Stable => format!("SwitchEmu v{latest}"),
        UpdateChannel::Nightly => format!("SwitchEmu {}", payload.tag_name),
    };
    let title = payload
        .name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_title);

    ReleaseUpdateInfo {
        current: running.version.clone(),
        latest,
        tag_name: payload.tag_name,
        title,
        release_notes: payload.body.unwrap_or_default(),
        html_url,
        published_at: payload.published_at.unwrap_or_default(),
        source_label: source_label.to_owned(),
        asset: matched_asset,
        checksums_asset,
        writability,
        channel,
        current_label: running.display_label(),
    }
}

fn fetch_and_parse_release<T: UpdateTransport>(
    transport: &T,
    url: &str,
) -> Result<ReleaseApiPayload> {
    let raw = transport.get_text(url)?;
    serde_json::from_str(&raw).with_context(|| format!("parse release JSON from {url}"))
}

fn fetch_and_parse_release_list<T: UpdateTransport>(
    transport: &T,
    url: &str,
) -> Result<Vec<ReleaseApiPayload>> {
    let raw = transport.get_text(url)?;
    serde_json::from_str(&raw).with_context(|| format!("parse releases list JSON from {url}"))
}

/// Parses a `SHA256SUMS.txt` manifest (GNU `sha256sum` or `PowerShell`
/// `Get-FileHash` format) into a `filename -> lowercase_64_hex_sha256` map.
///
/// Blank lines, `#` comments, and malformed or non-64-hex hashes are ignored.
#[must_use]
pub fn parse_sha256sums(contents: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(ws_idx) = line.find(char::is_whitespace) else {
            continue;
        };
        let hash = &line[..ws_idx];
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let rest = line[ws_idx..].trim_start();
        let file_part = rest.strip_prefix('*').unwrap_or(rest);
        let file_part = file_part.strip_prefix("./").unwrap_or(file_part).trim();
        if file_part.is_empty() || file_part.contains(['/', '\\', '\0']) {
            continue;
        }
        map.insert(file_part.to_owned(), hash.to_ascii_lowercase());
    }
    map
}

/// Streams `path` in 64 KiB chunks and returns its lowercase 64-character SHA-256 hex digest.
///
/// # Errors
///
/// Returns an error if opening or reading `path` fails.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_CHUNK_BYTES];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {} for SHA-256", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Verifies `path` against `expected_hex`, returning the verified lowercase digest.
///
/// # Errors
///
/// Returns an error if `expected_hex` is malformed, reading fails, or the
/// computed SHA-256 digest does not match bit-for-bit.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid expected SHA-256 digest '{expected_hex}'");
    }
    let actual = sha256_file_hex(path)?;
    let diff = actual
        .as_bytes()
        .iter()
        .zip(expected.as_bytes().iter())
        .fold(0u8, |acc, (a, b)| acc | (a ^ b));
    if diff != 0 {
        bail!(
            "SHA-256 checksum mismatch for {}: expected {expected}, computed {actual}",
            path.display()
        );
    }
    Ok(actual)
}

/// Validates that a release archive entry path is safe and relative (no `..`,
/// no absolute roots, no Windows drive prefixes, no NUL bytes, and no internal
/// `.switchemu-update*` filenames).
fn sanitize_archive_entry_path(raw: &str) -> Result<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        bail!("archive entry has an empty or NUL-containing path");
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        bail!("archive entry '{raw}' uses a disallowed absolute path");
    }
    // Reject Windows drive-letter prefixes such as `C:` even when running on Unix.
    if normalized.len() >= 2
        && normalized.as_bytes()[0].is_ascii_alphabetic()
        && normalized.as_bytes()[1] == b':'
    {
        bail!("archive entry '{raw}' uses a disallowed drive prefix");
    }

    let mut clean = PathBuf::new();
    for segment in normalized.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            bail!("archive entry '{raw}' attempts path traversal ('..')");
        }
        if segment.starts_with(".switchemu-update") {
            bail!("archive entry '{raw}' targets a reserved updater control file");
        }
        clean.push(segment);
    }

    if clean.as_os_str().is_empty() {
        bail!("archive entry '{raw}' resolves to an empty path");
    }
    Ok(clean)
}

/// Extracts a `.zip` release archive into `dest_dir` safely, rejecting
/// Zip-Slip path traversal, absolute paths, drive prefixes, symlinks, and
/// oversized archives.
///
/// # Errors
///
/// Returns an error if the ZIP archive is corrupt, violates security checks,
/// exceeds extraction caps, or fails file I/O.
pub fn extract_zip_archive(archive_path: &Path, dest_dir: &Path) -> Result<Vec<PathBuf>> {
    let file = File::open(archive_path)
        .with_context(|| format!("open ZIP archive {}", archive_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("parse ZIP archive {}", archive_path.display()))?;
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("create extraction dir {}", dest_dir.display()))?;

    let mut extracted = Vec::new();
    let mut total_bytes: u64 = 0;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .with_context(|| format!("read ZIP entry #{idx}"))?;
        let raw_name = entry
            .name()
            .map_or_else(|_| format!("#{idx}"), std::borrow::Cow::into_owned);

        if entry.is_symlink() {
            bail!("ZIP archive contains disallowed symlink entry '{raw_name}'");
        }

        let Some(enclosed) = entry.enclosed_name() else {
            bail!("ZIP archive contains unsafe path traversal entry '{raw_name}'");
        };

        // Re-validate normalized string components against drive prefixes and reserved files.
        let rel = sanitize_archive_entry_path(&enclosed.to_string_lossy())?;

        if entry.is_dir() {
            continue;
        }

        if extracted.len() >= MAX_EXTRACTED_FILES {
            bail!("ZIP archive exceeds maximum allowed file count ({MAX_EXTRACTED_FILES})");
        }

        let out_path = dest_dir.join(&rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create dir {}", parent.display()))?;
        }

        let remaining_budget = MAX_ARCHIVE_BYTES.saturating_sub(total_bytes);
        let mut out_file = File::create(&out_path)
            .with_context(|| format!("create extracted file {}", out_path.display()))?;
        let copied = copy_bounded(&mut entry, &mut out_file, remaining_budget)
            .with_context(|| format!("extract ZIP entry '{raw_name}'"))?;
        total_bytes = total_bytes.saturating_add(copied);

        #[cfg(unix)]
        {
            if let Some(mode) = entry.unix_mode() {
                apply_unix_exec_bit(&out_path, mode)?;
            }
        }

        extracted.push(out_path);
    }

    Ok(extracted)
}

/// Streaming read+seek adapter that exposes an RFC 1952 `.gz` file's raw
/// DEFLATE payload as a minimal single-entry ZIP container so `zip`'s built-in
/// `flate2` DEFLATE decoder and `Crc32Reader` decompress and CRC-verify the
/// stream with zero extra RAM copy and zero extra crate dependencies.
struct SyntheticGzipZipReader {
    file: File,
    data_start: u64,
    data_len: u64,
    prefix: [u8; 31],
    suffix: [u8; 69],
    pos: u64,
    expected_isize: u32,
}

impl SyntheticGzipZipReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("open gzip archive {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("stat gzip archive {}", path.display()))?
            .len();
        if file_len < 18 {
            bail!(
                "gzip archive {} is truncated ({file_len} bytes)",
                path.display()
            );
        }

        let mut hdr = [0u8; 10];
        file.read_exact(&mut hdr).context("read gzip header")?;
        if hdr[0] != 0x1F || hdr[1] != 0x8B {
            bail!("invalid gzip magic bytes in {}", path.display());
        }
        if hdr[2] != 8 {
            bail!("unsupported gzip compression method {}", hdr[2]);
        }
        let flg = hdr[3];
        if (flg & 0xE0) != 0 {
            bail!("unsupported reserved gzip header flags 0x{flg:02x}");
        }

        // RFC 1952 §2.3.1 optional header fields.
        if (flg & 0x04) != 0 {
            let mut xlen_buf = [0u8; 2];
            file.read_exact(&mut xlen_buf)
                .context("read gzip FEXTRA length")?;
            let xlen = u64::from(u16::from_le_bytes(xlen_buf));
            file.seek(SeekFrom::Current(
                i64::try_from(xlen).context("gzip FEXTRA overflow")?,
            ))
            .context("skip gzip FEXTRA payload")?;
        }
        if (flg & 0x08) != 0 {
            skip_nul_terminated(&mut file, 4096).context("skip gzip FNAME")?;
        }
        if (flg & 0x10) != 0 {
            skip_nul_terminated(&mut file, 65_536).context("skip gzip FCOMMENT")?;
        }
        if (flg & 0x02) != 0 {
            let mut hcrc = [0u8; 2];
            file.read_exact(&mut hcrc).context("read gzip FHCRC")?;
        }

        let data_start = file.stream_position().context("query gzip payload start")?;
        let trailer_start = file_len
            .checked_sub(8)
            .ok_or_else(|| anyhow!("gzip file too short for trailer"))?;
        if data_start >= trailer_start {
            bail!(
                "gzip archive {} contains an empty compressed stream",
                path.display()
            );
        }
        let data_len = trailer_start - data_start;
        if data_len > MAX_ARCHIVE_BYTES {
            bail!("gzip compressed payload exceeds safety cap ({MAX_ARCHIVE_BYTES} bytes)");
        }
        let comp_u32 = u32::try_from(data_len).context("gzip payload exceeds 4 GiB")?;

        file.seek(SeekFrom::Start(trailer_start))
            .context("seek to gzip trailer")?;
        let mut trailer = [0u8; 8];
        file.read_exact(&mut trailer).context("read gzip trailer")?;
        let expected_crc32 = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let expected_isize = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);

        // Build synthetic 31-byte Local File Header (entry name = "t").
        let mut prefix = [0u8; 31];
        prefix[0..4].copy_from_slice(&0x0403_4b50_u32.to_le_bytes());
        prefix[4..6].copy_from_slice(&20_u16.to_le_bytes());
        prefix[8..10].copy_from_slice(&8_u16.to_le_bytes()); // DEFLATE
        prefix[14..18].copy_from_slice(&expected_crc32.to_le_bytes());
        prefix[18..22].copy_from_slice(&comp_u32.to_le_bytes());
        prefix[22..26].copy_from_slice(&expected_isize.to_le_bytes());
        prefix[26..28].copy_from_slice(&1_u16.to_le_bytes());
        prefix[30] = b't';

        // Build synthetic 47-byte Central Directory Header + 22-byte EOCD.
        let cd_offset = 31_u32
            .checked_add(comp_u32)
            .ok_or_else(|| anyhow!("synthetic ZIP offset overflow"))?;
        let mut suffix = [0u8; 69];
        // Central Directory Header (0..47)
        suffix[0..4].copy_from_slice(&0x0201_4b50_u32.to_le_bytes());
        suffix[4..6].copy_from_slice(&20_u16.to_le_bytes());
        suffix[6..8].copy_from_slice(&20_u16.to_le_bytes());
        suffix[10..12].copy_from_slice(&8_u16.to_le_bytes()); // DEFLATE
        suffix[16..20].copy_from_slice(&expected_crc32.to_le_bytes());
        suffix[20..24].copy_from_slice(&comp_u32.to_le_bytes());
        suffix[24..28].copy_from_slice(&expected_isize.to_le_bytes());
        suffix[28..30].copy_from_slice(&1_u16.to_le_bytes());
        suffix[46] = b't';
        // End of Central Directory Record (47..69)
        suffix[47..51].copy_from_slice(&0x0605_4b50_u32.to_le_bytes());
        suffix[55..57].copy_from_slice(&1_u16.to_le_bytes());
        suffix[57..59].copy_from_slice(&1_u16.to_le_bytes());
        suffix[59..63].copy_from_slice(&47_u32.to_le_bytes());
        suffix[63..67].copy_from_slice(&cd_offset.to_le_bytes());

        Ok(Self {
            file,
            data_start,
            data_len,
            prefix,
            suffix,
            pos: 0,
            expected_isize,
        })
    }

    const fn total_len(&self) -> u64 {
        (self.prefix.len() as u64) + self.data_len + (self.suffix.len() as u64)
    }
}

fn skip_nul_terminated<R: Read>(reader: &mut R, max_len: usize) -> Result<()> {
    let mut byte = [0u8; 1];
    for _ in 0..max_len {
        reader.read_exact(&mut byte)?;
        if byte[0] == 0 {
            return Ok(());
        }
    }
    bail!("unterminated gzip header string (exceeded {max_len} bytes)")
}

impl Read for SyntheticGzipZipReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let prefix_len = self.prefix.len() as u64;
        let data_end = prefix_len + self.data_len;
        let total = self.total_len();

        if self.pos >= total {
            return Ok(0);
        }

        if self.pos < prefix_len {
            let start = usize::try_from(self.pos).unwrap_or(self.prefix.len());
            let avail = &self.prefix[start..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }

        if self.pos < data_end {
            let rel = self.pos - prefix_len;
            let remain = usize::try_from(data_end - self.pos).unwrap_or(usize::MAX);
            let to_read = buf.len().min(remain);
            self.file.seek(SeekFrom::Start(self.data_start + rel))?;
            let n = self.file.read(&mut buf[..to_read])?;
            self.pos += n as u64;
            return Ok(n);
        }

        let start = usize::try_from(self.pos - data_end).unwrap_or(self.suffix.len());
        let avail = &self.suffix[start..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for SyntheticGzipZipReader {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let total = self.total_len();
        let next: i128 = match style {
            SeekFrom::Start(off) => i128::from(off),
            SeekFrom::End(delta) => i128::from(total) + i128::from(delta),
            SeekFrom::Current(delta) => i128::from(self.pos) + i128::from(delta),
        };
        if next < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot seek before start of gzip stream",
            ));
        }
        self.pos = u64::try_from(next)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "seek position overflow"))?;
        Ok(self.pos)
    }
}

/// Counting wrapper enforcing an upper bound on decompressed TAR stream size.
struct BoundedCountingReader<R> {
    inner: R,
    bytes_read: u64,
    limit: u64,
}

impl<R> BoundedCountingReader<R> {
    const fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            limit,
        }
    }
}

impl<R: Read> Read for BoundedCountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        if self.bytes_read > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "decompressed archive exceeded safety limit ({} bytes)",
                    self.limit
                ),
            ));
        }
        Ok(n)
    }
}

/// Extracts a `.tar.gz` release archive into `dest_dir` using a pure-Rust
/// streaming gzip + POSIX/USTAR/GNU-longname/PAX tar reader.
///
/// Validates gzip CRC-32 and `ISIZE`, TAR 512-byte header checksums, rejects
/// path traversal (`..`), absolute paths, symlinks, hardlinks, and special
/// devices, extracts regular files only, and restores executable permission
/// bits on Unix.
///
/// # Errors
///
/// Returns an error if gzip decompression, CRC verification, TAR header
/// validation, security checks, or file I/O fail.
pub fn extract_tar_gz_archive(archive_path: &Path, dest_dir: &Path) -> Result<Vec<PathBuf>> {
    let reader = SyntheticGzipZipReader::open(archive_path)?;
    let expected_isize = reader.expected_isize;
    let mut zip_wrapper = zip::ZipArchive::new(reader)
        .with_context(|| format!("initialize gzip stream for {}", archive_path.display()))?;
    let gz_entry = zip_wrapper
        .by_index(0)
        .with_context(|| format!("open gzip stream for {}", archive_path.display()))?;

    let mut stream = BoundedCountingReader::new(gz_entry, MAX_ARCHIVE_BYTES);
    let extracted = extract_tar_stream(&mut stream, dest_dir)?;

    // Drain any trailing TAR zero blocks so zip's Crc32Reader reaches EOF and
    // validates the RFC 1952 CRC-32 checksum.
    let mut sink = [0u8; 4096];
    loop {
        let n = stream
            .read(&mut sink)
            .context("verify gzip CRC-32 trailer")?;
        if n == 0 {
            break;
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    let actual_isize = stream.bytes_read as u32;
    if actual_isize != expected_isize {
        bail!(
            "gzip uncompressed size mismatch: trailer ISIZE={expected_isize}, actual={actual_isize}"
        );
    }

    Ok(extracted)
}

/// Extracts regular files from an uncompressed POSIX/USTAR/GNU/PAX TAR stream.
fn extract_tar_stream<R: Read>(reader: &mut R, dest_dir: &Path) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("create extraction dir {}", dest_dir.display()))?;

    let mut extracted = Vec::new();
    let mut total_file_bytes: u64 = 0;
    let mut pending_gnu_longname: Option<String> = None;
    let mut pending_pax_path: Option<String> = None;
    let mut pending_pax_size: Option<u64> = None;
    let mut header = [0u8; 512];

    loop {
        if !read_tar_block(reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            // End-of-archive zero block (typically followed by a second zero block).
            break;
        }

        validate_tar_header_checksum(&header)?;

        let mode = parse_tar_octal(&header[100..108]).unwrap_or(0o644);
        let header_size = parse_tar_size(&header[124..136])?;
        let typeflag = header[156];
        let header_path = parse_tar_header_path(&header)?;

        match typeflag {
            // GNU LongName ('L'): payload holds the full path for the next entry.
            b'L' => {
                let data = read_tar_metadata_payload(reader, header_size, "GNU LongName")?;
                let trimmed = trim_trailing_nuls(&data);
                let name = String::from_utf8(trimmed.to_vec())
                    .context("non-UTF-8 GNU LongName in tar archive")?;
                pending_gnu_longname = Some(name);
            }
            // PAX extended header ('x') for the next entry.
            b'x' => {
                let data = read_tar_metadata_payload(reader, header_size, "PAX extended header")?;
                let (pax_path, pax_size) = parse_pax_records(&data)?;
                if pax_path.is_some() {
                    pending_pax_path = pax_path;
                }
                if pax_size.is_some() {
                    pending_pax_size = pax_size;
                }
            }
            // PAX global extended header ('g'): skip payload safely.
            b'g' => {
                let _ = read_tar_metadata_payload(reader, header_size, "PAX global header")?;
            }
            // GNU LongLink ('K'): reject symlink/link metadata explicitly.
            b'K' => {
                bail!("tar archive contains disallowed GNU LongLink entry");
            }
            // Regular file ('0' or legacy '\0').
            b'0' | 0 => {
                let raw_path = pending_pax_path
                    .take()
                    .or_else(|| pending_gnu_longname.take())
                    .unwrap_or(header_path);
                let size = pending_pax_size.take().unwrap_or(header_size);

                let rel = sanitize_archive_entry_path(&raw_path)?;
                if extracted.len() >= MAX_EXTRACTED_FILES {
                    bail!("tar archive exceeds maximum allowed file count ({MAX_EXTRACTED_FILES})");
                }
                if total_file_bytes.saturating_add(size) > MAX_ARCHIVE_BYTES {
                    bail!("tar archive exceeds maximum extracted size ({MAX_ARCHIVE_BYTES} bytes)");
                }

                let out_path = dest_dir.join(&rel);
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("create dir {}", parent.display()))?;
                }
                let mut out_file = File::create(&out_path)
                    .with_context(|| format!("create extracted file {}", out_path.display()))?;
                copy_exact_bytes(reader, &mut out_file, size)
                    .with_context(|| format!("extract tar entry '{raw_path}'"))?;
                skip_tar_padding(reader, size)?;
                total_file_bytes = total_file_bytes.saturating_add(size);

                #[cfg(unix)]
                {
                    #[allow(clippy::cast_possible_truncation)]
                    apply_unix_exec_bit(&out_path, mode as u32)?;
                }
                #[cfg(not(unix))]
                let _ = mode;

                extracted.push(out_path);
            }
            // Directory ('5'): still validate path to catch traversal tricks, then skip.
            b'5' => {
                let raw_path = pending_pax_path
                    .take()
                    .or_else(|| pending_gnu_longname.take())
                    .unwrap_or(header_path);
                let size = pending_pax_size.take().unwrap_or(header_size);
                // Allow a bare "." directory entry, but reject traversal / absolute dirs.
                let trimmed = raw_path.trim_end_matches('/');
                if !trimmed.is_empty() && trimmed != "." {
                    let _ = sanitize_archive_entry_path(trimmed)?;
                }
                skip_tar_data_and_padding(reader, size)?;
            }
            // Hard link ('1') or Symbolic link ('2'): strictly rejected.
            b'1' | b'2' => {
                let raw_path = pending_pax_path
                    .take()
                    .or_else(|| pending_gnu_longname.take())
                    .unwrap_or(header_path);
                bail!("tar archive contains disallowed symlink/hardlink entry '{raw_path}'");
            }
            // Character device ('3'), block device ('4'), FIFO ('6'), or unknown type.
            other => {
                let raw_path = pending_pax_path
                    .take()
                    .or_else(|| pending_gnu_longname.take())
                    .unwrap_or(header_path);
                bail!(
                    "tar archive contains disallowed special entry type 0x{other:02x} ('{raw_path}')"
                );
            }
        }
    }

    Ok(extracted)
}

fn read_tar_block<R: Read>(reader: &mut R, block: &mut [u8; 512]) -> Result<bool> {
    let mut filled = 0usize;
    while filled < 512 {
        let n = reader
            .read(&mut block[filled..])
            .context("read 512-byte tar header block")?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            bail!("truncated tar header block ({filled}/512 bytes)");
        }
        filled += n;
    }
    Ok(true)
}

fn validate_tar_header_checksum(header: &[u8; 512]) -> Result<()> {
    let stored = parse_tar_octal(&header[148..156]).context("parse tar header checksum")?;
    let mut unsigned_sum: u64 = 0;
    let mut signed_sum: i64 = 0;
    for (idx, &byte) in header.iter().enumerate() {
        let effective = if (148..156).contains(&idx) {
            b' '
        } else {
            byte
        };
        unsigned_sum += u64::from(effective);
        signed_sum += i64::from(i8::from_ne_bytes([effective]));
    }
    let signed_matches = u64::try_from(signed_sum).is_ok_and(|v| v == stored);
    if unsigned_sum != stored && !signed_matches {
        bail!("tar header checksum mismatch: stored={stored}, computed={unsigned_sum}");
    }
    Ok(())
}

fn parse_tar_octal(field: &[u8]) -> Result<u64> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end])
        .context("non-UTF-8 tar octal field")?
        .trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).with_context(|| format!("invalid tar octal field '{s}'"))
}

fn parse_tar_size(field: &[u8]) -> Result<u64> {
    if field.first().is_some_and(|&b| (b & 0x80) != 0) {
        // GNU base-256 big-endian integer encoding.
        let mut val: u64 = u64::from(field[0] & 0x7F);
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .ok_or_else(|| anyhow!("tar base-256 size overflow"))?
                | u64::from(b);
        }
        return Ok(val);
    }
    parse_tar_octal(field)
}

fn parse_tar_header_path(header: &[u8; 512]) -> Result<String> {
    let name = cstr_utf8(&header[0..100]).context("decode tar entry name")?;
    let is_ustar = &header[257..263] == b"ustar\0" || &header[257..263] == b"ustar ";
    if is_ustar {
        let prefix = cstr_utf8(&header[345..500]).context("decode tar USTAR prefix")?;
        if !prefix.is_empty() {
            return Ok(format!("{prefix}/{name}"));
        }
    }
    Ok(name)
}

fn cstr_utf8(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end])
        .map(str::to_owned)
        .context("invalid UTF-8 string in tar header")
}

fn trim_trailing_nuls(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == 0 {
        end -= 1;
    }
    &bytes[..end]
}

fn read_tar_metadata_payload<R: Read>(reader: &mut R, size: u64, label: &str) -> Result<Vec<u8>> {
    if size > MAX_TAR_METADATA_BYTES {
        bail!("{label} exceeds safety limit ({size} > {MAX_TAR_METADATA_BYTES} bytes)");
    }
    let len = usize::try_from(size).context("tar metadata length overflow")?;
    let mut data = vec![0u8; len];
    reader
        .read_exact(&mut data)
        .with_context(|| format!("read {label} payload ({len} bytes)"))?;
    skip_tar_padding(reader, size)?;
    Ok(data)
}

fn parse_pax_records(data: &[u8]) -> Result<(Option<String>, Option<u64>)> {
    let mut path_override = None;
    let mut size_override = None;
    let mut cursor = 0usize;

    while cursor < data.len() {
        let rest = &data[cursor..];
        let Some(space_rel) = rest.iter().position(|&b| b == b' ') else {
            bail!("malformed PAX header record (missing length delimiter)");
        };
        let len_str = std::str::from_utf8(&rest[..space_rel]).context("non-UTF-8 PAX length")?;
        let rec_len: usize = len_str
            .parse()
            .with_context(|| format!("invalid PAX record length '{len_str}'"))?;
        if rec_len <= space_rel + 1 || cursor.saturating_add(rec_len) > data.len() {
            bail!("out-of-bounds PAX record length {rec_len}");
        }
        let record_body = &rest[space_rel + 1..rec_len];
        let trimmed = record_body.strip_suffix(b"\n").unwrap_or(record_body);
        if let Some(eq_pos) = trimmed.iter().position(|&b| b == b'=') {
            let key = &trimmed[..eq_pos];
            let val = &trimmed[eq_pos + 1..];
            if key == b"path" {
                let p = String::from_utf8(val.to_vec()).context("non-UTF-8 PAX path")?;
                path_override = Some(p);
            } else if key == b"size" {
                let s = std::str::from_utf8(val).context("non-UTF-8 PAX size")?;
                let parsed = s
                    .parse::<u64>()
                    .with_context(|| format!("invalid PAX size '{s}'"))?;
                size_override = Some(parsed);
            }
        }
        cursor += rec_len;
    }

    Ok((path_override, size_override))
}

fn copy_bounded<R: Read, W: Write>(reader: &mut R, writer: &mut W, max_bytes: u64) -> Result<u64> {
    let mut buf = vec![0u8; IO_CHUNK_BYTES];
    let mut copied: u64 = 0;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        copied = copied.saturating_add(n as u64);
        if copied > max_bytes {
            bail!("extracted archive content exceeded safety cap ({MAX_ARCHIVE_BYTES} bytes)");
        }
        writer.write_all(&buf[..n])?;
    }
    Ok(copied)
}

fn copy_exact_bytes<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    mut remaining: u64,
) -> Result<()> {
    let mut buf = vec![0u8; IO_CHUNK_BYTES];
    while remaining > 0 {
        let to_read = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        let n = reader.read(&mut buf[..to_read])?;
        if n == 0 {
            bail!("unexpected EOF while reading tar entry ({remaining} bytes remaining)");
        }
        writer.write_all(&buf[..n])?;
        remaining -= n as u64;
    }
    Ok(())
}

fn skip_tar_padding<R: Read>(reader: &mut R, data_size: u64) -> Result<()> {
    let rem = data_size % 512;
    if rem == 0 {
        return Ok(());
    }
    let pad = usize::try_from(512 - rem).unwrap_or(0);
    let mut discard = [0u8; 512];
    reader
        .read_exact(&mut discard[..pad])
        .context("skip tar 512-byte block padding")?;
    Ok(())
}

fn skip_tar_data_and_padding<R: Read>(reader: &mut R, data_size: u64) -> Result<()> {
    let mut remaining = data_size;
    let mut discard = [0u8; 4096];
    while remaining > 0 {
        let to_read = usize::try_from(remaining.min(discard.len() as u64)).unwrap_or(discard.len());
        let n = reader.read(&mut discard[..to_read])?;
        if n == 0 {
            bail!("unexpected EOF skipping tar payload");
        }
        remaining -= n as u64;
    }
    skip_tar_padding(reader, data_size)
}

#[cfg(unix)]
fn apply_unix_exec_bit(path: &Path, mode: u32) -> Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    if (mode & 0o111) != 0 {
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(path, perms)
            .with_context(|| format!("set executable permissions on {}", path.display()))?;
    }
    Ok(())
}

fn is_safe_single_component_name(name: &str) -> bool {
    if name.is_empty() || name.contains(['/', '\\', '\0']) {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// Removes leftover `.old` backup files recorded in `.switchemu-update-cleanup.json`
/// and any leftover `.switchemu-update-staging/` directory inside `exe_dir`.
///
/// Only single-component `.old` filenames listed in the manifest are touched;
/// user files and traversal entries are never modified. Files the previous process
/// has not let go of yet are retried briefly, then left for the next startup.
/// Returns the number of `.old` backup files deleted.
pub fn cleanup_previous_update_artifacts(exe_dir: &Path) -> usize {
    cleanup_update_artifacts_with(exe_dir, |path| fs::remove_file(path), std::thread::sleep)
}

/// Whether removing a file failed because it is still in use. Windows reports that as
/// access denied for running executables, and otherwise as a sharing (`32`) or lock
/// (`33`) violation.
fn is_file_in_use_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || (cfg!(windows) && matches!(err.raw_os_error(), Some(32 | 33)))
}

fn cleanup_update_artifacts_with(
    exe_dir: &Path,
    mut remove: impl FnMut(&Path) -> io::Result<()>,
    mut sleep: impl FnMut(Duration),
) -> usize {
    let staging_dir = exe_dir.join(STAGING_DIR_NAME);
    if staging_dir.is_dir() {
        let _ = fs::remove_dir_all(&staging_dir);
    }

    let manifest_path = exe_dir.join(CLEANUP_MANIFEST_NAME);
    if !manifest_path.is_file() {
        return 0;
    }

    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return 0;
    };
    let Ok(entries) = serde_json::from_str::<Vec<String>>(&raw) else {
        let _ = fs::remove_file(&manifest_path);
        return 0;
    };

    let mut removed = 0usize;
    let mut remaining: Vec<String> = Vec::new();
    let mut retries_left = CLEANUP_RETRIES;

    for entry in entries {
        if !Path::new(&entry)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("old"))
            || !is_safe_single_component_name(&entry)
        {
            tracing::warn!(entry = %entry, "ignoring unsafe entry in update cleanup manifest");
            continue;
        }
        let target = exe_dir.join(&entry);
        if target.symlink_metadata().is_ok() {
            let mut result = remove(&target);
            while retries_left > 0 && result.as_ref().is_err_and(is_file_in_use_error) {
                retries_left -= 1;
                sleep(CLEANUP_RETRY_DELAY);
                result = remove(&target);
            }
            match result {
                Ok(()) => removed += 1,
                Err(err) => {
                    tracing::debug!(
                        path = %target.display(),
                        "deferring removal of locked update backup: {err}"
                    );
                    remaining.push(entry);
                }
            }
        }
    }

    if remaining.is_empty() {
        let _ = fs::remove_file(&manifest_path);
    } else {
        write_cleanup_manifest(exe_dir, &remaining);
    }

    removed
}

fn write_cleanup_manifest(install_dir: &Path, backup_files: &[String]) {
    if let Ok(json) = serde_json::to_string_pretty(backup_files) {
        let _ = fs::write(install_dir.join(CLEANUP_MANIFEST_NAME), json);
    }
}

/// Removes `backup_files` right after an update, and leaves a cleanup manifest for the
/// next startup only if any could not be.
fn discard_backups(
    install_dir: &Path,
    backup_files: &[String],
    remove: impl Fn(&Path) -> io::Result<()>,
) {
    let remaining: Vec<String> = backup_files
        .iter()
        .filter(|name| remove(&install_dir.join(name)).is_err())
        .cloned()
        .collect();
    if !remaining.is_empty() {
        write_cleanup_manifest(install_dir, &remaining);
    }
}

/// Best-effort startup cleanup wrapper for the currently running executable's directory.
pub fn cleanup_previous_update_artifacts_for_current_exe() {
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        let removed = cleanup_previous_update_artifacts(&dir);
        if removed > 0 {
            tracing::info!(
                count = removed,
                dir = %dir.display(),
                "cleaned up previous SwitchEmu update backup file(s)"
            );
        }
    }
}

/// Atomically replaces files in `install_dir` with verified files from
/// `extracted_dir` using two-phase rename + full rollback on failure.
///
/// - Verifies `primary_exe_name` exists and is non-empty inside `extracted_dir`
///   (supporting either flat layout or a single wrapper folder).
/// - Phase A renames colliding existing files in `install_dir` to `<name>.old`.
/// - Phase B moves newly extracted files into `install_dir`.
/// - If any rename in Phase A or Phase B fails, removes any newly placed files
///   and restores every `.old` backup before returning the error.
/// - Writes `.switchemu-update-cleanup.json` listing the `.old` filenames for
///   next-startup cleanup. Unix unlinks `.old` files immediately instead, and only
///   lists those it could not.
///
/// # Errors
///
/// Returns an error if `primary_exe_name` is missing/empty or if any filesystem
/// rename fails (after rolling back all partial changes).
pub fn apply_extracted_update(
    install_dir: &Path,
    extracted_dir: &Path,
    primary_exe_name: &str,
) -> Result<AppliedUpdate> {
    if !install_dir.is_dir() {
        bail!(
            "install directory '{}' does not exist or is not a directory",
            install_dir.display()
        );
    }

    let source_dir = resolve_extracted_root(extracted_dir, primary_exe_name)?;
    let staged_exe = source_dir.join(primary_exe_name);
    let exe_meta = fs::metadata(&staged_exe).with_context(|| {
        format!(
            "extracted release is missing primary binary '{primary_exe_name}' in {}",
            source_dir.display()
        )
    })?;
    if !exe_meta.is_file() || exe_meta.len() == 0 {
        bail!(
            "extracted primary binary '{}' is empty or not a regular file",
            staged_exe.display()
        );
    }

    let mut file_names: Vec<String> = Vec::new();
    for entry in fs::read_dir(&source_dir)
        .with_context(|| format!("read extracted directory {}", source_dir.display()))?
    {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_safe_single_component_name(&name) || name.starts_with(".switchemu-update") {
            bail!("refusing to install unsafe extracted filename '{name}'");
        }
        if file_type.is_symlink() {
            bail!("refusing to install extracted symlink '{name}'");
        }
        if file_type.is_file() {
            file_names.push(name);
        }
    }
    file_names.sort();

    if !file_names.iter().any(|n| n == primary_exe_name) {
        bail!("extracted release does not contain '{primary_exe_name}'");
    }

    let mut backed_up: Vec<(PathBuf, PathBuf, String)> = Vec::new();
    let mut placed: Vec<PathBuf> = Vec::new();

    // Phase A: Rename pre-existing regular files to `<name>.old`.
    for name in &file_names {
        let live_path = install_dir.join(name);
        let live_meta = live_path.symlink_metadata();
        if let Ok(meta) = live_meta {
            if meta.is_file() {
                let old_name = format!("{name}.old");
                let old_path = install_dir.join(&old_name);
                if old_path.symlink_metadata().is_ok() {
                    let _ = fs::remove_file(&old_path);
                }
                if let Err(err) = fs::rename(&live_path, &old_path) {
                    rollback_swap(&placed, &backed_up);
                    return Err(err).with_context(|| {
                        format!(
                            "back up existing '{}' to '{}'",
                            live_path.display(),
                            old_path.display()
                        )
                    });
                }
                backed_up.push((live_path, old_path, old_name));
            }
        }
    }

    // Phase B: Move verified extracted files into `install_dir`.
    for name in &file_names {
        let src_path = source_dir.join(name);
        let dst_path = install_dir.join(name);
        if let Err(err) = fs::rename(&src_path, &dst_path) {
            rollback_swap(&placed, &backed_up);
            return Err(err).with_context(|| {
                format!(
                    "install updated file '{}' -> '{}' (rolled back cleanly)",
                    src_path.display(),
                    dst_path.display()
                )
            });
        }
        placed.push(dst_path);
    }

    // Phase C: Unlink `.old` files (Unix), or list them for the next startup.
    let backup_files: Vec<String> = backed_up.iter().map(|(_, _, n)| n.clone()).collect();
    if cfg!(unix) {
        discard_backups(install_dir, &backup_files, |path| fs::remove_file(path));
    } else if !backup_files.is_empty() {
        write_cleanup_manifest(install_dir, &backup_files);
    }

    let cur = current_version();
    Ok(AppliedUpdate {
        previous_version: cur.clone(),
        new_version: cur,
        new_tag: String::new(),
        channel: UpdateChannel::Stable,
        primary_exe: install_dir.join(primary_exe_name),
        files_installed: file_names,
        backup_files,
        verified_sha256: String::new(),
    })
}

fn resolve_extracted_root(extracted_dir: &Path, primary_exe_name: &str) -> Result<PathBuf> {
    if extracted_dir.join(primary_exe_name).is_file() {
        return Ok(extracted_dir.to_path_buf());
    }
    let mut subdirs = Vec::new();
    for entry in fs::read_dir(extracted_dir)
        .with_context(|| format!("inspect extracted dir {}", extracted_dir.display()))?
    {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            subdirs.push(entry.path());
        }
    }
    if subdirs.len() == 1 && subdirs[0].join(primary_exe_name).is_file() {
        return Ok(subdirs.remove(0));
    }
    bail!("extracted archive does not contain primary executable '{primary_exe_name}'")
}

fn rollback_swap(placed: &[PathBuf], backed_up: &[(PathBuf, PathBuf, String)]) {
    for path in placed.iter().rev() {
        let _ = fs::remove_file(path);
    }
    for (live_path, old_path, _) in backed_up.iter().rev() {
        if let Err(err) = fs::rename(old_path, live_path) {
            tracing::error!(
                from = %old_path.display(),
                to = %live_path.display(),
                "rollback failed to restore backup file: {err}"
            );
        }
    }
}

/// RAII guard that removes the temporary `.switchemu-update-staging` directory
/// on drop regardless of success or error.
struct StagingDirGuard(PathBuf);

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

/// Downloads, cryptographically verifies (SHA-256), extracts, and atomically
/// applies an update using a caller-supplied [`UpdateTransport`].
///
/// Refuses to install unless both the platform archive asset and
/// `SHA256SUMS.txt` are present, the archive filename is listed in
/// `SHA256SUMS.txt`, and the computed SHA-256 matches bit-for-bit.
///
/// # Errors
///
/// Returns an error if verification fails, the install directory is read-only,
/// extraction rejects an unsafe archive, or the atomic swap fails.
pub fn download_and_apply_update_with_transport<T, F>(
    info: &ReleaseUpdateInfo,
    install_dir: &Path,
    primary_exe_name: &str,
    transport: &T,
    mut on_stage: F,
) -> Result<AppliedUpdate>
where
    T: UpdateTransport,
    F: FnMut(UpdateStage),
{
    let Some(ref asset) = info.asset else {
        bail!(
            "release {} has no matching asset for this platform",
            info.tag_name
        );
    };
    let Some(ref checksums_asset) = info.checksums_asset else {
        bail!(
            "refusing unverified update for {}: release is missing {SHA256SUMS_ASSET_NAME}",
            info.tag_name
        );
    };

    validate_release_url(&asset.download_url)?;
    validate_release_url(&checksums_asset.download_url)?;

    if !is_safe_single_component_name(&asset.name) {
        bail!(
            "refusing release asset with unsafe filename '{}'",
            asset.name
        );
    }

    if let InstallWritability::ReadOnly { reason, .. } = probe_install_writability(install_dir) {
        bail!("{reason}");
    }

    let staging_dir = install_dir.join(STAGING_DIR_NAME);
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir)
            .with_context(|| format!("clear stale staging dir {}", staging_dir.display()))?;
    }
    fs::create_dir_all(&staging_dir)
        .with_context(|| format!("create staging dir {}", staging_dir.display()))?;
    let _staging_guard = StagingDirGuard(staging_dir.clone());

    on_stage(UpdateStage::DownloadingChecksums);
    let sums_text = transport
        .get_text(&checksums_asset.download_url)
        .context("download SHA256SUMS.txt")?;
    let sums = parse_sha256sums(&sums_text);
    let Some(expected_sha) = sums.get(&asset.name) else {
        bail!(
            "{SHA256SUMS_ASSET_NAME} does not list an entry for '{}'; refusing unverified update",
            asset.name
        );
    };

    on_stage(UpdateStage::DownloadingArchive {
        asset_name: asset.name.clone(),
    });
    let archive_path = staging_dir.join(&asset.name);
    let downloaded_bytes = transport
        .download_to_file(&asset.download_url, &archive_path)
        .with_context(|| format!("download release archive '{}'", asset.name))?;
    if downloaded_bytes == 0 {
        bail!("downloaded release archive '{}' is empty", asset.name);
    }
    if downloaded_bytes > MAX_ARCHIVE_BYTES {
        bail!(
            "downloaded release archive '{}' exceeds safety cap ({MAX_ARCHIVE_BYTES} bytes)",
            asset.name
        );
    }

    on_stage(UpdateStage::VerifyingSha256 {
        asset_name: asset.name.clone(),
    });
    let verified_sha256 = verify_file_sha256(&archive_path, expected_sha)?;

    on_stage(UpdateStage::ExtractingArchive {
        asset_name: asset.name.clone(),
    });
    let extracted_dir = staging_dir.join("extracted");
    let lower_name = asset.name.to_ascii_lowercase();
    let asset_ext = Path::new(&asset.name).extension();
    if asset_ext.is_some_and(|ext| ext.eq_ignore_ascii_case("zip")) {
        let _ = extract_zip_archive(&archive_path, &extracted_dir)?;
    } else if lower_name.ends_with(".tar.gz")
        || asset_ext.is_some_and(|ext| ext.eq_ignore_ascii_case("tgz"))
    {
        let _ = extract_tar_gz_archive(&archive_path, &extracted_dir)?;
    } else {
        bail!("unsupported release archive format '{}'", asset.name);
    }

    on_stage(UpdateStage::ApplyingFiles);
    let mut applied = apply_extracted_update(install_dir, &extracted_dir, primary_exe_name)?;
    applied.previous_version = info.current.clone();
    applied.new_version = info.latest.clone();
    applied.new_tag.clone_from(&info.tag_name);
    applied.channel = info.channel;
    applied.verified_sha256 = verified_sha256;

    Ok(applied)
}

/// Downloads, verifies, and applies an update to the currently running
/// `SwitchEmu` installation directory using [`CurlTransport`].
///
/// # Errors
///
/// Returns an error if the current executable directory cannot be resolved or
/// if verification, extraction, or atomic replacement fails.
pub fn download_and_apply_update<F>(info: &ReleaseUpdateInfo, on_stage: F) -> Result<AppliedUpdate>
where
    F: FnMut(UpdateStage),
{
    let exe_path = std::env::current_exe().context("locate running switchemu binary")?;
    let install_dir = exe_path
        .parent()
        .ok_or_else(|| anyhow!("running binary has no parent install directory"))?;
    download_and_apply_update_with_transport(
        info,
        install_dir,
        current_primary_exe_name(),
        &CurlTransport,
        on_stage,
    )
}

/// Spawns the newly installed `SwitchEmu` binary detached from the current
/// process, forwarding any active data-directory or UI-mode flags (such as
/// `--portable`, `--root-data-dir <dir>`, or `--big-picture`).
///
/// # Errors
///
/// Returns an error if the target executable does not exist or fails to spawn.
pub fn relaunch_updated_binary(exe_path: &Path, forward_args: &[String]) -> Result<()> {
    if !exe_path.is_file() {
        bail!("cannot relaunch missing binary '{}'", exe_path.display());
    }
    let mut cmd = Command::new(exe_path);
    cmd.args(forward_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }

    cmd.spawn()
        .with_context(|| format!("relaunch updated binary '{}'", exe_path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io::{self, Cursor, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        AppVersion, CLEANUP_MANIFEST_NAME, CLEANUP_RETRIES, CurlTransport, CurrentBuildInfo,
        FORGEJO_LATEST_RELEASE_API_URL, FORGEJO_RELEASES_LIST_API_URL,
        GITHUB_LATEST_RELEASE_API_URL, GITHUB_RELEASES_LIST_API_URL, InstallWritability,
        NightlyTag, ReleaseAsset, ReleaseUpdateInfo, SHA256SUMS_ASSET_NAME, STAGING_DIR_NAME,
        UpdateChannel, UpdateCheckOutcome, UpdateTransport, apply_extracted_update,
        check_for_updates_for_channel_with_transport, check_for_updates_with_transport,
        cleanup_previous_update_artifacts, cleanup_update_artifacts_with, current_build_info,
        discard_backups, download_and_apply_update_with_transport, extract_tar_gz_archive,
        extract_zip_archive, parse_sha256sums, platform_asset_name_for, probe_install_writability,
        sha256_file_hex, validate_release_url,
    };
    use crate::config::EmulatorConfig;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "switchemu_updater_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Default)]
    struct MockTransport {
        text_responses: BTreeMap<String, Result<String, String>>,
        binary_responses: BTreeMap<String, Vec<u8>>,
    }

    impl UpdateTransport for MockTransport {
        fn get_text(&self, url: &str) -> anyhow::Result<String> {
            validate_release_url(url)?;
            match self.text_responses.get(url) {
                Some(Ok(body)) => Ok(body.clone()),
                Some(Err(err)) => anyhow::bail!("{err}"),
                None => anyhow::bail!("mock 404 for {url}"),
            }
        }

        fn download_to_file(&self, url: &str, dest: &Path) -> anyhow::Result<u64> {
            validate_release_url(url)?;
            let Some(bytes) = self.binary_responses.get(url) else {
                anyhow::bail!("mock binary 404 for {url}");
            };
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(dest, bytes)?;
            Ok(bytes.len() as u64)
        }
    }

    fn build_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in entries {
                zw.start_file(*name, opts).expect("start zip entry");
                zw.write_all(data).expect("write zip entry");
            }
            zw.finish().expect("finish zip");
        }
        cursor.into_inner()
    }

    /// Builds a valid POSIX/USTAR tar byte stream for testing (supporting
    /// regular files, symlinks, and arbitrary paths including Tar-Slip paths).
    fn build_tar_bytes(entries: &[(&str, u8, u32, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, typeflag, mode, data) in entries {
            let mut hdr = [0u8; 512];
            let name_bytes = name.as_bytes();
            let copy_len = name_bytes.len().min(100);
            hdr[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
            hdr[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
            hdr[108..116].copy_from_slice(b"0000000\0");
            hdr[116..124].copy_from_slice(b"0000000\0");
            hdr[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
            hdr[136..148].copy_from_slice(b"00000000000\0");
            hdr[148..156].copy_from_slice(b"        ");
            hdr[156] = typeflag;
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");

            let chksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
            hdr[148..156].copy_from_slice(format!("{chksum:06o}\0 ").as_bytes());

            out.extend_from_slice(&hdr);
            out.extend_from_slice(data);
            let rem = data.len() % 512;
            if rem != 0 {
                out.resize(out.len() + (512 - rem), 0);
            }
        }
        // Two 512-byte zero EOF blocks.
        out.resize(out.len() + 1024, 0);
        out
    }

    /// Wraps raw bytes in a standard RFC 1952 `.gz` stream by reusing `zip`'s
    /// compiled-in DEFLATE compressor and extracting the raw DEFLATE stream +
    /// IEEE CRC-32 from the in-memory ZIP local entry.
    fn compress_gzip_rfc1952(raw: &[u8], include_optional_headers: bool) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            zw.start_file("p", opts).expect("start deflate");
            zw.write_all(raw).expect("write raw payload");
            zw.finish().expect("finish deflate");
        }
        let zip_buf = cursor.into_inner();
        let crc32 = u32::from_le_bytes([zip_buf[14], zip_buf[15], zip_buf[16], zip_buf[17]]);
        let comp_len =
            u32::from_le_bytes([zip_buf[18], zip_buf[19], zip_buf[20], zip_buf[21]]) as usize;
        let name_len = u16::from_le_bytes([zip_buf[26], zip_buf[27]]) as usize;
        let extra_len = u16::from_le_bytes([zip_buf[28], zip_buf[29]]) as usize;
        let payload_start = 30 + name_len + extra_len;
        let deflate_bytes = &zip_buf[payload_start..payload_start + comp_len];

        let mut gz = Vec::with_capacity(32 + deflate_bytes.len());
        let flg = if include_optional_headers {
            0x04 | 0x08 | 0x10 | 0x02
        } else {
            0x00
        };
        gz.extend_from_slice(&[0x1F, 0x8B, 0x08, flg, 0, 0, 0, 0, 0, 3]);
        if include_optional_headers {
            // FEXTRA (4 bytes)
            gz.extend_from_slice(&4_u16.to_le_bytes());
            gz.extend_from_slice(b"ABCD");
            // FNAME
            gz.extend_from_slice(b"release.tar\0");
            // FCOMMENT
            gz.extend_from_slice(b"SwitchEmu test\0");
            // FHCRC (2 bytes)
            gz.extend_from_slice(&0_u16.to_le_bytes());
        }
        gz.extend_from_slice(deflate_bytes);
        gz.extend_from_slice(&crc32.to_le_bytes());
        #[allow(clippy::cast_possible_truncation)]
        gz.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        gz
    }

    fn sha256_bytes_hex(bytes: &[u8]) -> String {
        let dir = TempTestDir::new("sha_helper");
        let p = dir.path().join("blob.bin");
        fs::write(&p, bytes).expect("write blob");
        sha256_file_hex(&p).expect("hash blob")
    }

    #[test]
    fn semver_parsing_and_ordering() {
        let v050 = AppVersion::parse("0.5.0").unwrap();
        let v060 = AppVersion::parse("v0.6.0").unwrap();
        let v060_upper = AppVersion::parse("V0.6.0+build.99").unwrap();
        let rc1 = AppVersion::parse("0.6.0-rc.1").unwrap();
        let rc2 = AppVersion::parse("0.6.0-rc.2").unwrap();
        let rc10 = AppVersion::parse("0.6.0-rc.10").unwrap();
        let alpha = AppVersion::parse("0.6.0-alpha").unwrap();
        let alpha1 = AppVersion::parse("0.6.0-alpha.1").unwrap();

        assert!(v060 > v050);
        assert_eq!(v060, v060_upper);
        assert!(rc1 < v060);
        assert!(rc2 < rc10);
        assert!(alpha < alpha1);
        assert!(alpha1 < rc1);
        assert!(rc1.is_prerelease());
        assert!(!v060.is_prerelease());
        assert_eq!(rc10.to_string(), "0.6.0-rc.10");

        for invalid in [
            "",
            "v",
            "0.5",
            "0.5.0.1",
            "a.b.c",
            "01.2.3",
            "0.5.0-",
            "0.5.0-rc..1",
            "0.5.0+",
            "+1.2.3",
        ] {
            assert!(
                AppVersion::parse(invalid).is_err(),
                "expected invalid semver '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn url_validator_enforces_https_and_allowlist() {
        for good in [
            GITHUB_LATEST_RELEASE_API_URL,
            FORGEJO_LATEST_RELEASE_API_URL,
            GITHUB_RELEASES_LIST_API_URL,
            FORGEJO_RELEASES_LIST_API_URL,
            "https://github.com/RandyNorthrup/switchemu/releases/download/v0.6.0/switchemu-windows-x86_64.zip",
            "https://objects.githubusercontent.com/github-production-release-asset/123",
            "https://release-assets.githubusercontent.com/github-production-release-asset/456",
            "https://git.switchemu.dev/RandyNorthrup/switchemu/releases/download/v0.6.0/SHA256SUMS.txt",
        ] {
            assert!(
                validate_release_url(good).is_ok(),
                "expected allowlisted URL '{good}' to pass"
            );
        }

        for bad in [
            "",
            "http://api.github.com/repos/RandyNorthrup/switchemu/releases/latest",
            "https://evil.example.com/switchemu.zip",
            "https://api.github.com.evil.com/releases/latest",
            "https://user@api.github.com/repos/RandyNorthrup/switchemu/releases/latest",
            "https://api.github.com@evil.com/payload.zip",
            "https://api.github.com:8443/repos/RandyNorthrup/switchemu/releases/latest",
            "https://api.github.com/repos/RandyNorthrup/switchemu/releases/latest\n--evil",
            "https://api.github.com/with space",
            "https://api.github.com\\@evil.com/x",
        ] {
            assert!(
                validate_release_url(bad).is_err(),
                "expected untrusted URL '{bad}' to be rejected"
            );
        }
    }

    #[test]
    fn parse_sha256sums_handles_formats_and_rejects_malformed() {
        let windows_hash = "A".repeat(64);
        let linux_hash = "0123456789abcdef".repeat(4);
        let input = format!(
            "# SwitchEmu checksums\r\n\
             \r\n\
             {windows_hash}  switchemu-windows-x86_64.zip\r\n\
             {linux_hash} *./switchemu-linux-x86_64.tar.gz\n\
             deadbeef  too-short.zip\n\
             {}  nonhex.zip\n\
             {windows_hash}  ../traversal.zip\n",
            "g".repeat(64)
        );
        let map = parse_sha256sums(&input);
        assert_eq!(map.len(), 2);
        assert_eq!(
            map.get("switchemu-windows-x86_64.zip").map(String::as_str),
            Some("a".repeat(64).as_str())
        );
        assert_eq!(
            map.get("switchemu-linux-x86_64.tar.gz").map(String::as_str),
            Some(linux_hash.as_str())
        );
        assert_eq!(
            platform_asset_name_for("windows", "x86_64"),
            Some("switchemu-windows-x86_64.zip")
        );
        assert_eq!(
            platform_asset_name_for("linux", "x86_64"),
            Some("switchemu-linux-x86_64.tar.gz")
        );
        assert_eq!(
            platform_asset_name_for("macos", "aarch64"),
            Some("switchemu-macos-arm64.tar.gz")
        );
        assert_eq!(
            platform_asset_name_for("macos", "x86_64"),
            Some("switchemu-macos-x86_64.tar.gz")
        );
    }

    #[test]
    fn check_for_updates_github_uptodate_fallback_and_skip_prerelease() {
        let sample_release = |tag: &str, host: &str, draft: bool, pre: bool| {
            format!(
                r#"{{
                    "tag_name": "{tag}",
                    "name": "SwitchEmu {tag}",
                    "body": "Release notes for {tag}",
                    "html_url": "https://{host}/RandyNorthrup/switchemu/releases/tag/{tag}",
                    "published_at": "2026-12-26T00:00:00Z",
                    "draft": {draft},
                    "prerelease": {pre},
                    "assets": [
                        {{
                            "name": "switchemu-windows-x86_64.zip",
                            "browser_download_url": "https://{host}/RandyNorthrup/switchemu/releases/download/{tag}/switchemu-windows-x86_64.zip",
                            "size": 12345
                        }},
                        {{
                            "name": "SHA256SUMS.txt",
                            "browser_download_url": "https://{host}/RandyNorthrup/switchemu/releases/download/{tag}/SHA256SUMS.txt",
                            "size": 256
                        }}
                    ]
                }}"#
            )
        };

        let cur = AppVersion::new(0, 5, 0);

        // 1. GitHub newer release -> UpdateAvailable
        let mut t1 = MockTransport::default();
        t1.text_responses.insert(
            GITHUB_LATEST_RELEASE_API_URL.to_owned(),
            Ok(sample_release("v0.6.0", "github.com", false, false)),
        );
        let out1 = check_for_updates_with_transport(
            &t1,
            &cur,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("github check");
        match out1 {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.latest, AppVersion::new(0, 6, 0));
                assert_eq!(info.source_label, "GitHub");
                assert!(info.can_self_update());
                assert_eq!(
                    info.asset.as_ref().map(|a| a.name.as_str()),
                    Some("switchemu-windows-x86_64.zip")
                );
                assert_eq!(
                    info.checksums_asset.as_ref().map(|a| a.name.as_str()),
                    Some(SHA256SUMS_ASSET_NAME)
                );
            }
            UpdateCheckOutcome::UpToDate { .. } => panic!("expected UpdateAvailable"),
        }

        // 2. GitHub already up to date -> UpToDate
        let mut t2 = MockTransport::default();
        t2.text_responses.insert(
            GITHUB_LATEST_RELEASE_API_URL.to_owned(),
            Ok(sample_release("v0.5.0", "github.com", false, false)),
        );
        let out2 = check_for_updates_with_transport(
            &t2,
            &cur,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("up to date check");
        assert!(matches!(out2, UpdateCheckOutcome::UpToDate { .. }));

        // 3. GitHub fails -> automatic fallback to Forgejo succeeds
        let mut t3 = MockTransport::default();
        t3.text_responses.insert(
            GITHUB_LATEST_RELEASE_API_URL.to_owned(),
            Err("connection reset".to_owned()),
        );
        t3.text_responses.insert(
            FORGEJO_LATEST_RELEASE_API_URL.to_owned(),
            Ok(sample_release("v0.6.1", "git.switchemu.dev", false, false)),
        );
        let out3 = check_for_updates_with_transport(
            &t3,
            &cur,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("forgejo fallback");
        match out3 {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.latest, AppVersion::new(0, 6, 1));
                assert_eq!(info.source_label, "Forgejo Mirror");
                assert!(info.can_self_update());
            }
            UpdateCheckOutcome::UpToDate { .. } => panic!("expected Forgejo UpdateAvailable"),
        }

        // 4. Draft and prerelease skipped cleanly
        let mut t4 = MockTransport::default();
        t4.text_responses.insert(
            GITHUB_LATEST_RELEASE_API_URL.to_owned(),
            Ok(sample_release("v0.7.0-rc.1", "github.com", false, true)),
        );
        t4.text_responses.insert(
            FORGEJO_LATEST_RELEASE_API_URL.to_owned(),
            Ok(sample_release("v0.7.0", "git.switchemu.dev", true, false)),
        );
        let out4 = check_for_updates_with_transport(
            &t4,
            &cur,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("skip draft/prerelease");
        assert!(matches!(out4, UpdateCheckOutcome::UpToDate { .. }));
    }

    #[test]
    fn end_to_end_verified_zip_and_tar_gz_updates_and_cleanup() {
        // --- Part A: ZIP end-to-end ---
        let install_zip = TempTestDir::new("e2e_zip");
        fs::write(install_zip.path().join("switchemu.exe"), b"OLD_EXE_V050").unwrap();
        fs::write(install_zip.path().join("avcodec-62.dll"), b"OLD_DLL").unwrap();
        fs::write(install_zip.path().join("user_notes.txt"), b"KEEP_ME").unwrap();

        let zip_bytes = build_zip_bytes(&[
            ("switchemu.exe", b"NEW_EXE_V060_VERIFIED"),
            ("avcodec-62.dll", b"NEW_DLL_V060"),
            ("LICENSE", b"MIT License"),
        ]);
        let zip_sha = sha256_bytes_hex(&zip_bytes);

        let asset_url = "https://github.com/RandyNorthrup/switchemu/releases/download/v0.6.0/switchemu-windows-x86_64.zip";
        let sums_url =
            "https://github.com/RandyNorthrup/switchemu/releases/download/v0.6.0/SHA256SUMS.txt";

        let mut transport = MockTransport::default();
        transport.text_responses.insert(
            sums_url.to_owned(),
            Ok(format!("{zip_sha}  switchemu-windows-x86_64.zip\n")),
        );
        transport
            .binary_responses
            .insert(asset_url.to_owned(), zip_bytes);

        let info = ReleaseUpdateInfo {
            current: AppVersion::new(0, 5, 0),
            latest: AppVersion::new(0, 6, 0),
            tag_name: "v0.6.0".to_owned(),
            title: "SwitchEmu v0.6.0".to_owned(),
            release_notes: String::new(),
            html_url: "https://github.com/RandyNorthrup/switchemu/releases/tag/v0.6.0".to_owned(),
            published_at: "2026-12-26T00:00:00Z".to_owned(),
            source_label: "GitHub".to_owned(),
            asset: Some(ReleaseAsset {
                name: "switchemu-windows-x86_64.zip".to_owned(),
                download_url: asset_url.to_owned(),
                size: 0,
            }),
            checksums_asset: Some(ReleaseAsset {
                name: SHA256SUMS_ASSET_NAME.to_owned(),
                download_url: sums_url.to_owned(),
                size: 0,
            }),
            writability: InstallWritability::Writable,
            channel: UpdateChannel::Stable,
            current_label: "v0.5.0".to_owned(),
        };

        let mut stages = Vec::new();
        let applied = download_and_apply_update_with_transport(
            &info,
            install_zip.path(),
            "switchemu.exe",
            &transport,
            |s| stages.push(s),
        )
        .expect("zip self-update succeeds");

        assert_eq!(stages.len(), 5);
        assert_eq!(applied.verified_sha256, zip_sha);
        assert_eq!(
            fs::read(install_zip.path().join("switchemu.exe")).unwrap(),
            b"NEW_EXE_V060_VERIFIED"
        );
        assert_eq!(
            fs::read(install_zip.path().join("avcodec-62.dll")).unwrap(),
            b"NEW_DLL_V060"
        );
        assert_eq!(
            fs::read(install_zip.path().join("LICENSE")).unwrap(),
            b"MIT License"
        );
        assert!(!install_zip.path().join(STAGING_DIR_NAME).exists());
        // Windows leaves the backups to the next startup. Unix has nothing left to do.
        for leftover in [
            CLEANUP_MANIFEST_NAME,
            "switchemu.exe.old",
            "avcodec-62.dll.old",
        ] {
            assert_eq!(
                install_zip.path().join(leftover).exists(),
                cfg!(windows),
                "{leftover}"
            );
        }

        // Startup cleanup removes ONLY `.old` backups and manifest while leaving user files untouched.
        let _ = cleanup_previous_update_artifacts(install_zip.path());
        assert!(!install_zip.path().join("switchemu.exe.old").exists());
        assert!(!install_zip.path().join("avcodec-62.dll.old").exists());
        assert!(!install_zip.path().join(CLEANUP_MANIFEST_NAME).exists());
        assert_eq!(
            fs::read(install_zip.path().join("user_notes.txt")).unwrap(),
            b"KEEP_ME"
        );

        // --- Part B: TAR.GZ end-to-end (including optional gzip headers) ---
        let install_tar = TempTestDir::new("e2e_targz");
        fs::write(install_tar.path().join("switchemu"), b"OLD_LINUX_BIN").unwrap();
        fs::write(install_tar.path().join("portable_data.txt"), b"KEEP_USER").unwrap();

        let tar_raw = build_tar_bytes(&[
            ("./switchemu", b'0', 0o755, b"NEW_LINUX_BIN_V060"),
            ("./switchemu-shader-tools", b'0', 0o755, b"NEW_SHADER_TOOLS"),
        ]);
        let targz_bytes = compress_gzip_rfc1952(&tar_raw, true);
        let targz_sha = sha256_bytes_hex(&targz_bytes);

        let tar_asset_url = "https://git.switchemu.dev/RandyNorthrup/switchemu/releases/download/v0.6.0/switchemu-linux-x86_64.tar.gz";
        let tar_sums_url = "https://git.switchemu.dev/RandyNorthrup/switchemu/releases/download/v0.6.0/SHA256SUMS.txt";

        let mut t_tar = MockTransport::default();
        t_tar.text_responses.insert(
            tar_sums_url.to_owned(),
            Ok(format!("{targz_sha}  switchemu-linux-x86_64.tar.gz\n")),
        );
        t_tar
            .binary_responses
            .insert(tar_asset_url.to_owned(), targz_bytes);

        let info_tar = ReleaseUpdateInfo {
            asset: Some(ReleaseAsset {
                name: "switchemu-linux-x86_64.tar.gz".to_owned(),
                download_url: tar_asset_url.to_owned(),
                size: 0,
            }),
            checksums_asset: Some(ReleaseAsset {
                name: SHA256SUMS_ASSET_NAME.to_owned(),
                download_url: tar_sums_url.to_owned(),
                size: 0,
            }),
            source_label: "Forgejo Mirror".to_owned(),
            ..info
        };

        let applied_tar = download_and_apply_update_with_transport(
            &info_tar,
            install_tar.path(),
            "switchemu",
            &t_tar,
            |_| {},
        )
        .expect("tar.gz self-update succeeds");
        assert_eq!(applied_tar.verified_sha256, targz_sha);
        assert_eq!(
            fs::read(install_tar.path().join("switchemu")).unwrap(),
            b"NEW_LINUX_BIN_V060"
        );
        assert_eq!(
            fs::read(install_tar.path().join("switchemu-shader-tools")).unwrap(),
            b"NEW_SHADER_TOOLS"
        );
        let _ = cleanup_previous_update_artifacts(install_tar.path());
        assert_eq!(
            fs::read(install_tar.path().join("portable_data.txt")).unwrap(),
            b"KEEP_USER"
        );
    }

    #[test]
    fn tampered_archive_and_missing_checksum_are_refused() {
        let dir = TempTestDir::new("tampered");
        fs::write(dir.path().join("switchemu.exe"), b"LIVE_ORIGINAL").unwrap();

        let mut zip_bytes = build_zip_bytes(&[("switchemu.exe", b"TAMPERED_BIN")]);
        let legit_sha = sha256_bytes_hex(&zip_bytes);
        // Flip one byte in the archive after hashing.
        let last = zip_bytes.len() - 1;
        zip_bytes[last] ^= 0xFF;

        let asset_url = "https://github.com/RandyNorthrup/switchemu/releases/download/v0.6.0/switchemu-windows-x86_64.zip";
        let sums_url =
            "https://github.com/RandyNorthrup/switchemu/releases/download/v0.6.0/SHA256SUMS.txt";

        let mut transport = MockTransport::default();
        transport.text_responses.insert(
            sums_url.to_owned(),
            Ok(format!("{legit_sha}  switchemu-windows-x86_64.zip\n")),
        );
        transport
            .binary_responses
            .insert(asset_url.to_owned(), zip_bytes.clone());

        let info = ReleaseUpdateInfo {
            current: AppVersion::new(0, 5, 0),
            latest: AppVersion::new(0, 6, 0),
            tag_name: "v0.6.0".to_owned(),
            title: "v0.6.0".to_owned(),
            release_notes: String::new(),
            html_url: "https://github.com/RandyNorthrup/switchemu/releases/tag/v0.6.0".to_owned(),
            published_at: String::new(),
            source_label: "GitHub".to_owned(),
            asset: Some(ReleaseAsset {
                name: "switchemu-windows-x86_64.zip".to_owned(),
                download_url: asset_url.to_owned(),
                size: 0,
            }),
            checksums_asset: Some(ReleaseAsset {
                name: SHA256SUMS_ASSET_NAME.to_owned(),
                download_url: sums_url.to_owned(),
                size: 0,
            }),
            writability: InstallWritability::Writable,
            channel: UpdateChannel::Stable,
            current_label: "v0.5.0".to_owned(),
        };

        let err = download_and_apply_update_with_transport(
            &info,
            dir.path(),
            "switchemu.exe",
            &transport,
            |_| {},
        )
        .expect_err("tampered download must fail SHA-256 verification");
        assert!(
            err.to_string().contains("SHA-256 checksum mismatch"),
            "unexpected error: {err}"
        );
        assert_eq!(
            fs::read(dir.path().join("switchemu.exe")).unwrap(),
            b"LIVE_ORIGINAL"
        );
        assert!(!dir.path().join(STAGING_DIR_NAME).exists());

        // Missing entry in SHA256SUMS.txt must also be refused.
        transport.text_responses.insert(
            sums_url.to_owned(),
            Ok(format!("{legit_sha}  other-file.tar.gz\n")),
        );
        let err_missing = download_and_apply_update_with_transport(
            &info,
            dir.path(),
            "switchemu.exe",
            &transport,
            |_| {},
        )
        .expect_err("missing checksum entry must be refused");
        assert!(
            err_missing.to_string().contains("does not list an entry"),
            "unexpected error: {err_missing}"
        );
        assert_eq!(
            fs::read(dir.path().join("switchemu.exe")).unwrap(),
            b"LIVE_ORIGINAL"
        );
    }

    #[test]
    fn zip_slip_and_tar_slip_and_symlinks_are_strictly_rejected() {
        let dir = TempTestDir::new("slip");

        // 1. Zip-Slip (`../evil.txt`)
        let zip_path = dir.path().join("evil.zip");
        fs::write(&zip_path, build_zip_bytes(&[("../evil.txt", b"pwned")])).unwrap();
        assert!(extract_zip_archive(&zip_path, &dir.path().join("out_zip")).is_err());
        assert!(!dir.path().join("evil.txt").exists());

        // 2. Tar-Slip (`../evil.txt`)
        let tar1 = compress_gzip_rfc1952(
            &build_tar_bytes(&[("../evil.txt", b'0', 0o644, b"x")]),
            false,
        );
        let tar1_path = dir.path().join("slip1.tar.gz");
        fs::write(&tar1_path, tar1).unwrap();
        assert!(extract_tar_gz_archive(&tar1_path, &dir.path().join("out_tar1")).is_err());

        // 3. Tar absolute path (`/etc/evil`)
        let tar2 =
            compress_gzip_rfc1952(&build_tar_bytes(&[("/etc/evil", b'0', 0o644, b"x")]), false);
        let tar2_path = dir.path().join("slip2.tar.gz");
        fs::write(&tar2_path, tar2).unwrap();
        assert!(extract_tar_gz_archive(&tar2_path, &dir.path().join("out_tar2")).is_err());

        // 4. Tar symlink (`b'2'`)
        let tar3 = compress_gzip_rfc1952(&build_tar_bytes(&[("link", b'2', 0o777, b"")]), false);
        let tar3_path = dir.path().join("symlink.tar.gz");
        fs::write(&tar3_path, tar3).unwrap();
        assert!(extract_tar_gz_archive(&tar3_path, &dir.path().join("out_tar3")).is_err());

        // 5. Tar GNU LongName ('L') & PAX ('x') path overrides work cleanly for safe paths
        let pax_rec = "24 path=./pax_binary_ok\n";
        let tar4 = compress_gzip_rfc1952(
            &build_tar_bytes(&[
                ("LongLink", b'L', 0o644, b"./gnu_long_file.bin\0"),
                ("ignored_short", b'0', 0o755, b"GNU_LONG_OK"),
                ("PaxHeader", b'x', 0o644, pax_rec.as_bytes()),
                ("ignored_pax", b'0', 0o755, b"PAX_OK"),
            ]),
            false,
        );
        let tar4_path = dir.path().join("extended.tar.gz");
        fs::write(&tar4_path, tar4).unwrap();
        let out_ext = dir.path().join("out_ext");
        extract_tar_gz_archive(&tar4_path, &out_ext).expect("extract GNU+PAX tar");
        assert_eq!(
            fs::read(out_ext.join("gnu_long_file.bin")).unwrap(),
            b"GNU_LONG_OK"
        );
        assert_eq!(fs::read(out_ext.join("pax_binary_ok")).unwrap(), b"PAX_OK");

        // 6. Corrupted TAR header checksum must be rejected
        let mut bad_tar = build_tar_bytes(&[("good.bin", b'0', 0o644, b"hi")]);
        bad_tar[0] = b'X'; // corrupt name byte without recomputing checksum
        let bad_tar_gz = compress_gzip_rfc1952(&bad_tar, false);
        let bad_tar_path = dir.path().join("bad_chksum.tar.gz");
        fs::write(&bad_tar_path, bad_tar_gz).unwrap();
        assert!(extract_tar_gz_archive(&bad_tar_path, &dir.path().join("out_bad")).is_err());
    }

    #[test]
    fn atomic_rollback_restores_original_binary_on_phase_b_failure() {
        let dir = TempTestDir::new("rollback");
        let install_dir = dir.path().join("install");
        let extracted_dir = dir.path().join("extracted");
        fs::create_dir_all(&install_dir).unwrap();
        fs::create_dir_all(&extracted_dir).unwrap();

        // Live installation has original binary + a non-empty directory colliding with `z_conflict.dll`.
        fs::write(install_dir.join("switchemu.exe"), b"ORIGINAL_SAFE_BIN").unwrap();
        fs::create_dir_all(install_dir.join("z_conflict.dll")).unwrap();
        fs::write(install_dir.join("z_conflict.dll/blocker"), b"x").unwrap();

        // Extracted release has `a_new.dll`, updated `switchemu.exe`, and `z_conflict.dll` (file).
        fs::write(extracted_dir.join("a_new.dll"), b"NEW_DLL").unwrap();
        fs::write(extracted_dir.join("switchemu.exe"), b"NEW_BIN").unwrap();
        fs::write(extracted_dir.join("z_conflict.dll"), b"CONFLICTING_FILE").unwrap();

        let err = apply_extracted_update(&install_dir, &extracted_dir, "switchemu.exe")
            .expect_err("Phase B must fail on directory collision");
        assert!(err.to_string().contains("rolled back cleanly"));

        // Verify rollback restored the original binary and removed newly placed files & `.old`.
        assert_eq!(
            fs::read(install_dir.join("switchemu.exe")).unwrap(),
            b"ORIGINAL_SAFE_BIN"
        );
        assert!(!install_dir.join("a_new.dll").exists());
        assert!(!install_dir.join("switchemu.exe.old").exists());
    }

    #[test]
    fn only_api_requests_ask_for_github_json() {
        let accepts = |args: &[String]| args.iter().any(|a| a.starts_with("Accept:"));
        let download = CurlTransport::download_curl_args();
        assert!(!accepts(&download), "{download:?}");
        let text = CurlTransport::text_curl_args();
        assert!(accepts(&text), "{text:?}");

        // Both keep the rest, with a value for every header flag.
        for args in [download, text] {
            assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
            assert!(args.windows(2).any(|w| w == ["--proto-redir", "=https"]));
            assert!(args.iter().any(|a| a.starts_with("User-Agent: SwitchEmu/")));
            for flag in args.windows(2).filter(|w| w[0] == "-H") {
                assert!(flag[1].contains(": "), "{args:?}");
            }
        }
    }

    /// A directory with two `.old` files and a manifest listing them.
    fn dir_with_backups(label: &str) -> TempTestDir {
        let dir = TempTestDir::new(label);
        for name in ["a.old", "b.old"] {
            fs::write(dir.path().join(name), b"old").unwrap();
        }
        fs::write(
            dir.path().join(CLEANUP_MANIFEST_NAME),
            r#"["a.old", "b.old"]"#,
        )
        .unwrap();
        dir
    }

    fn manifest_entries(dir: &TempTestDir) -> Vec<String> {
        let raw = fs::read_to_string(dir.path().join(CLEANUP_MANIFEST_NAME)).unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    #[test]
    fn cleanup_waits_for_the_previous_process_to_release_its_files() {
        let dir = dir_with_backups("cleanup_retry");
        let mut denials = 3;
        let mut sleeps = 0;
        let removed = cleanup_update_artifacts_with(
            dir.path(),
            |path| {
                if denials > 0 {
                    denials -= 1;
                    return Err(io::ErrorKind::PermissionDenied.into());
                }
                fs::remove_file(path)
            },
            |_| sleeps += 1,
        );
        assert_eq!((removed, sleeps), (2, 3));
        assert!(!dir.path().join("a.old").exists());
        assert!(!dir.path().join("b.old").exists());
        assert!(!dir.path().join(CLEANUP_MANIFEST_NAME).exists());
    }

    #[test]
    fn cleanup_gives_up_on_files_that_stay_locked() {
        let dir = dir_with_backups("cleanup_locked");
        let mut waited = std::time::Duration::ZERO;
        let mut attempts = 0;
        let removed = cleanup_update_artifacts_with(
            dir.path(),
            |_| {
                attempts += 1;
                Err(io::ErrorKind::PermissionDenied.into())
            },
            |delay| waited += delay,
        );
        // The files share the retries, so that startup is not held up for each of them.
        assert_eq!((removed, attempts), (0, CLEANUP_RETRIES + 2));
        assert!(
            waited <= std::time::Duration::from_millis(500),
            "{waited:?}"
        );
        assert_eq!(manifest_entries(&dir), ["a.old", "b.old"]);

        // Other errors do not go away by waiting.
        let removed = cleanup_update_artifacts_with(
            dir.path(),
            |path| {
                if path.ends_with("a.old") {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                fs::remove_file(path)
            },
            |_| panic!("not worth a retry"),
        );
        assert_eq!(removed, 1);
        assert_eq!(manifest_entries(&dir), ["a.old"]);

        // The next startup gets to them.
        assert_eq!(cleanup_previous_update_artifacts(dir.path()), 1);
        assert!(!dir.path().join(CLEANUP_MANIFEST_NAME).exists());
    }

    #[test]
    fn manifest_only_lists_backups_that_could_not_be_removed() {
        let backups = ["a.old".to_owned(), "b.old".to_owned()];

        let dir = dir_with_backups("discard_clean");
        fs::remove_file(dir.path().join(CLEANUP_MANIFEST_NAME)).unwrap();
        discard_backups(dir.path(), &backups, |path| fs::remove_file(path));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        let dir = dir_with_backups("discard_partly");
        fs::remove_file(dir.path().join(CLEANUP_MANIFEST_NAME)).unwrap();
        discard_backups(dir.path(), &backups, |path| {
            if path.ends_with("b.old") {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            fs::remove_file(path)
        });
        assert!(!dir.path().join("a.old").exists());
        assert_eq!(manifest_entries(&dir), ["b.old"]);
    }

    #[test]
    fn writability_probe_and_cleanup_safety_and_config_serde_defaults() {
        let dir = TempTestDir::new("probe_cleanup");
        assert!(probe_install_writability(dir.path()).is_writable());

        let missing = dir.path().join("does_not_exist_dir");
        assert!(!probe_install_writability(&missing).is_writable());

        // Cleanup must ignore traversal/non-.old entries and delete only listed `.old` files.
        fs::write(dir.path().join("switchemu.exe.old"), b"old").unwrap();
        fs::write(dir.path().join("keep.txt"), b"keep").unwrap();
        fs::write(
            dir.path().join(CLEANUP_MANIFEST_NAME),
            r#"["switchemu.exe.old", "../outside.old", "keep.txt"]"#,
        )
        .unwrap();
        let removed = cleanup_previous_update_artifacts(dir.path());
        assert_eq!(removed, 1);
        assert!(!dir.path().join("switchemu.exe.old").exists());
        assert!(dir.path().join("keep.txt").is_file());
        assert!(!dir.path().join(CLEANUP_MANIFEST_NAME).exists());

        // Config serde backward compatibility: missing fields default cleanly.
        let legacy_cfg: EmulatorConfig =
            serde_json::from_str(r#"{"version": 58}"#).expect("parse legacy config");
        assert!(legacy_cfg.check_updates_on_startup);
        assert_eq!(legacy_cfg.update_channel, UpdateChannel::Stable);

        let disabled_cfg: EmulatorConfig = serde_json::from_str(
            r#"{"version": 58, "check_updates_on_startup": false, "update_channel": "nightly"}"#,
        )
        .expect("parse explicit false and nightly");
        assert!(!disabled_cfg.check_updates_on_startup);
        assert_eq!(disabled_cfg.update_channel, UpdateChannel::Nightly);
    }

    #[test]
    fn update_channel_defaults_parsing_and_serde() {
        assert_eq!(UpdateChannel::default(), UpdateChannel::Stable);
        assert_eq!(UpdateChannel::Stable.as_str(), "stable");
        assert_eq!(UpdateChannel::Nightly.as_str(), "nightly");
        assert_eq!(UpdateChannel::Stable.short_label(), "Stable");
        assert_eq!(UpdateChannel::Nightly.short_label(), "Nightly");
        assert_eq!(UpdateChannel::Stable.toggled(), UpdateChannel::Nightly);
        assert_eq!(UpdateChannel::Nightly.toggled(), UpdateChannel::Stable);
        assert_eq!(UpdateChannel::Stable.to_string(), "Stable (Recommended)");
        assert_eq!(UpdateChannel::Nightly.to_string(), "Nightly (Pre-Release)");

        assert_eq!(
            "stable".parse::<UpdateChannel>().expect("parse stable"),
            UpdateChannel::Stable
        );
        assert_eq!(
            "  NIGHTLY "
                .parse::<UpdateChannel>()
                .expect("parse nightly"),
            UpdateChannel::Nightly
        );
        assert!("beta".parse::<UpdateChannel>().is_err());

        assert_eq!(
            serde_json::to_string(&UpdateChannel::Stable).unwrap(),
            "\"stable\""
        );
        assert_eq!(
            serde_json::to_string(&UpdateChannel::Nightly).unwrap(),
            "\"nightly\""
        );
        assert_eq!(
            serde_json::from_str::<UpdateChannel>("\"stable\"").unwrap(),
            UpdateChannel::Stable
        );
        assert_eq!(
            serde_json::from_str::<UpdateChannel>("\"nightly\"").unwrap(),
            UpdateChannel::Nightly
        );
        assert!(serde_json::from_str::<UpdateChannel>("\"beta\"").is_err());

        let build = current_build_info();
        assert_ne!(build.display_label(), "");
    }

    #[test]
    fn nightly_tag_parsing_ordering_and_commit_matching() {
        let t1 = NightlyTag::parse("nightly-2026-12-31-ABCDEF1").expect("parse 7-char uppercase");
        assert_eq!(t1.year, 2026);
        assert_eq!(t1.month, 12);
        assert_eq!(t1.day, 31);
        assert_eq!(t1.short_sha, "abcdef1");
        assert_eq!(t1.date_tuple(), (2026, 12, 31));

        let t2 = NightlyTag::parse("nightly-2027-01-01-434a0b297").expect("parse 9-char");
        let full_sha = "434a0b297deadbeef0123456789abcdef0123456";
        let t3 = NightlyTag::parse(&format!("nightly-2027-01-02-{full_sha}")).expect("parse 40");
        assert!(t1.date_tuple() < t2.date_tuple());
        assert!(t2.date_tuple() < t3.date_tuple());

        // Commit matching: exact, prefix, full SHA, case-insensitive, and strict rejection.
        assert!(t2.matches_commit("434a0b297"));
        assert!(t2.matches_commit("434A0B297"));
        assert!(t2.matches_commit("434a0b2"));
        assert!(t2.matches_commit(full_sha));
        assert!(t3.matches_commit("434a0b297"));
        assert!(!t2.matches_commit("434a0b")); // < 7 chars
        assert!(!t2.matches_commit("434a0b298")); // mismatch
        assert!(!t2.matches_commit("434a0b29z")); // non-hex

        // Conversion to valid SemVer 2.0.0 prerelease.
        let semver = t2.to_app_version(&AppVersion::new(0, 5, 0));
        assert!(semver.is_prerelease());
        assert_eq!(semver.to_string(), "0.5.0-nightly.20270101.g434a0b297");
        assert_eq!(AppVersion::parse(&semver.to_string()).unwrap(), semver);

        for invalid in [
            "v0.5.0",
            "nightly-2027-13-01-434a0b297",
            "nightly-2027-00-01-434a0b297",
            "nightly-2027-01-00-434a0b297",
            "nightly-2027-01-32-434a0b297",
            "nightly-2027-1-01-434a0b297",
            "nightly-2027-01-1-434a0b297",
            "nightly-2027-01-01-434a0b",
            "nightly-2027-01-01-434a0b29g",
            "nightly-2027-01-01-434a0b297-extra",
            "nightly-latest",
        ] {
            assert!(
                NightlyTag::parse(invalid).is_err(),
                "expected invalid nightly tag '{invalid}' to be rejected"
            );
        }
    }

    fn sample_nightly_release_json(
        tag: &str,
        host: &str,
        draft: bool,
        pre: bool,
        published: &str,
        asset_host: &str,
    ) -> String {
        format!(
            r#"{{
                "tag_name": "{tag}",
                "name": "SwitchEmu {tag}",
                "body": "Automated nightly notes for {tag}",
                "html_url": "https://{host}/RandyNorthrup/switchemu/releases/tag/{tag}",
                "published_at": "{published}",
                "draft": {draft},
                "prerelease": {pre},
                "assets": [
                    {{
                        "name": "switchemu-windows-x86_64.zip",
                        "browser_download_url": "https://{asset_host}/RandyNorthrup/switchemu/releases/download/{tag}/switchemu-windows-x86_64.zip",
                        "size": 45678
                    }},
                    {{
                        "name": "SHA256SUMS.txt",
                        "browser_download_url": "https://{host}/RandyNorthrup/switchemu/releases/download/{tag}/SHA256SUMS.txt",
                        "size": 256
                    }}
                ]
            }}"#
        )
    }

    #[test]
    fn nightly_update_discovery_and_version_comparison() {
        // Out-of-order list with newer draft, stable, RC, older nightly, and two same-day nightlies.
        let github_list = format!(
            "[{}]",
            [
                sample_nightly_release_json(
                    "nightly-2027-01-05-fffffffff",
                    "github.com",
                    true,
                    true,
                    "2027-01-05T05:00:00Z",
                    "github.com",
                ),
                sample_nightly_release_json(
                    "v0.6.0",
                    "github.com",
                    false,
                    false,
                    "2027-01-02T00:00:00Z",
                    "github.com",
                ),
                sample_nightly_release_json(
                    "v0.6.0-rc.1",
                    "github.com",
                    false,
                    true,
                    "2027-01-02T01:00:00Z",
                    "github.com",
                ),
                sample_nightly_release_json(
                    "nightly-2026-12-30-111111111",
                    "github.com",
                    false,
                    true,
                    "2026-12-30T05:00:00Z",
                    "github.com",
                ),
                sample_nightly_release_json(
                    "nightly-2027-01-01-222222222",
                    "github.com",
                    false,
                    true,
                    "2027-01-01T10:00:00Z",
                    "github.com",
                ),
                sample_nightly_release_json(
                    "nightly-2027-01-01-434a0b297",
                    "github.com",
                    false,
                    true,
                    "2027-01-01T18:00:00Z",
                    "github.com",
                ),
            ]
            .join(",")
        );

        let mut gh = MockTransport::default();
        gh.text_responses
            .insert(GITHUB_RELEASES_LIST_API_URL.to_owned(), Ok(github_list));

        // 1. Stable -> Nightly opt-in always offers latest non-draft nightly.
        let running_stable = CurrentBuildInfo::stable(AppVersion::new(0, 5, 0));
        let out_opt_in = check_for_updates_for_channel_with_transport(
            &gh,
            &running_stable,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("stable opt-in nightly check");
        match out_opt_in {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.channel, UpdateChannel::Nightly);
                assert!(info.is_nightly());
                assert_eq!(info.tag_name, "nightly-2027-01-01-434a0b297");
                assert_eq!(info.target_label(), "nightly-2027-01-01-434a0b297");
                assert_eq!(info.current_label, "v0.5.0");
                assert_eq!(info.source_label, "GitHub");
                assert!(info.can_self_update());
            }
            UpdateCheckOutcome::UpToDate { .. } => panic!("expected Nightly UpdateAvailable"),
        }

        // 2. Exact nightly tag match -> UpToDate.
        let running_exact = CurrentBuildInfo::nightly(
            AppVersion::new(0, 5, 0),
            "nightly-2027-01-01-434a0b297",
            Some("434a0b297".to_owned()),
        );
        let out_exact = check_for_updates_for_channel_with_transport(
            &gh,
            &running_exact,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("exact nightly tag check");
        assert!(matches!(
            out_exact,
            UpdateCheckOutcome::UpToDate {
                channel: UpdateChannel::Nightly,
                latest_tag: Some(ref tag),
                ..
            } if tag == "nightly-2027-01-01-434a0b297"
        ));

        // 3. Different date with same commit SHA (forced rebuild) -> UpToDate.
        let running_same_sha = CurrentBuildInfo::nightly(
            AppVersion::new(0, 5, 0),
            "nightly-2026-12-31-aaaaaaaaa",
            Some("434a0b297deadbeef".to_owned()),
        );
        let out_same_sha = check_for_updates_for_channel_with_transport(
            &gh,
            &running_same_sha,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("same commit SHA check");
        assert!(matches!(out_same_sha, UpdateCheckOutcome::UpToDate { .. }));

        // 4. Older nightly -> UpdateAvailable; same-day older commit -> UpdateAvailable.
        for old_tag in [
            "nightly-2026-12-30-111111111",
            "nightly-2027-01-01-222222222",
        ] {
            let running_old = CurrentBuildInfo::nightly(AppVersion::new(0, 5, 0), old_tag, None);
            let out_old = check_for_updates_for_channel_with_transport(
                &gh,
                &running_old,
                UpdateChannel::Nightly,
                Some("switchemu-windows-x86_64.zip"),
                InstallWritability::Writable,
            )
            .expect("older nightly check");
            assert!(
                matches!(out_old, UpdateCheckOutcome::UpdateAvailable(_)),
                "expected UpdateAvailable for running {old_tag}"
            );
        }

        // 5. Newer nightly than server -> UpToDate (prevent downgrade).
        let running_newer = CurrentBuildInfo::nightly(
            AppVersion::new(0, 5, 0),
            "nightly-2027-01-03-999999999",
            Some("999999999".to_owned()),
        );
        let out_newer = check_for_updates_for_channel_with_transport(
            &gh,
            &running_newer,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("newer nightly check");
        assert!(matches!(out_newer, UpdateCheckOutcome::UpToDate { .. }));
    }

    #[test]
    fn nightly_update_forgejo_fallback_and_host_allowlist() {
        let running_stable = CurrentBuildInfo::stable(AppVersion::new(0, 5, 0));

        // 1. GitHub failure -> automatic Forgejo mirror fallback (`?limit=20`).
        let mut fallback = MockTransport::default();
        fallback.text_responses.insert(
            GITHUB_RELEASES_LIST_API_URL.to_owned(),
            Err("GitHub rate limited".to_owned()),
        );
        fallback.text_responses.insert(
            FORGEJO_RELEASES_LIST_API_URL.to_owned(),
            Ok(format!(
                "[{}]",
                sample_nightly_release_json(
                    "nightly-2027-01-02-deadbeef9",
                    "git.switchemu.dev",
                    false,
                    true,
                    "2027-01-02T05:00:00Z",
                    "git.switchemu.dev",
                )
            )),
        );
        let out_fb = check_for_updates_for_channel_with_transport(
            &fallback,
            &running_stable,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("forgejo nightly fallback");
        match out_fb {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.source_label, "Forgejo Mirror");
                assert_eq!(info.channel, UpdateChannel::Nightly);
                assert_eq!(info.tag_name, "nightly-2027-01-02-deadbeef9");
                assert!(info.can_self_update());
            }
            UpdateCheckOutcome::UpToDate { .. } => panic!("expected Forgejo nightly update"),
        }

        // 2. Non-allowlisted asset host is dropped strictly on Nightly too.
        let mut evil_host = MockTransport::default();
        evil_host.text_responses.insert(
            GITHUB_RELEASES_LIST_API_URL.to_owned(),
            Ok(format!(
                "[{}]",
                sample_nightly_release_json(
                    "nightly-2027-01-02-badhost01",
                    "github.com",
                    false,
                    true,
                    "2027-01-02T05:00:00Z",
                    "evil.example.com",
                )
            )),
        );
        let out_evil = check_for_updates_for_channel_with_transport(
            &evil_host,
            &running_stable,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("evil host filtered");
        match out_evil {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert!(info.asset.is_none());
                assert!(!info.can_self_update());
            }
            UpdateCheckOutcome::UpToDate { .. } => panic!("expected UpdateAvailable"),
        }
    }

    #[test]
    fn nightly_update_missing_sha256sums_is_refused() {
        let dir = TempTestDir::new("nightly_no_sha");
        fs::write(dir.path().join("switchemu.exe"), b"LIVE_STABLE_BIN").unwrap();

        let payload = r#"[{
            "tag_name": "nightly-2027-01-02-abcdef123",
            "name": "SwitchEmu Nightly (2027-01-02 · abcdef123)",
            "body": "Nightly without checksums",
            "html_url": "https://github.com/RandyNorthrup/switchemu/releases/tag/nightly-2027-01-02-abcdef123",
            "published_at": "2027-01-02T05:00:00Z",
            "draft": false,
            "prerelease": true,
            "assets": [{
                "name": "switchemu-windows-x86_64.zip",
                "browser_download_url": "https://github.com/RandyNorthrup/switchemu/releases/download/nightly-2027-01-02-abcdef123/switchemu-windows-x86_64.zip",
                "size": 1024
            }]
        }]"#;

        let mut transport = MockTransport::default();
        transport.text_responses.insert(
            GITHUB_RELEASES_LIST_API_URL.to_owned(),
            Ok(payload.to_owned()),
        );

        let running = CurrentBuildInfo::stable(AppVersion::new(0, 5, 0));
        let out = check_for_updates_for_channel_with_transport(
            &transport,
            &running,
            UpdateChannel::Nightly,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("nightly check");

        let UpdateCheckOutcome::UpdateAvailable(info) = out else {
            panic!("expected UpdateAvailable");
        };
        assert!(info.asset.is_some());
        assert!(info.checksums_asset.is_none());
        assert!(!info.can_self_update());
        let reason = info
            .self_update_block_reason()
            .expect("block reason must be present");
        assert!(
            reason.contains(SHA256SUMS_ASSET_NAME),
            "unexpected block reason: {reason}"
        );

        let err = download_and_apply_update_with_transport(
            &info,
            dir.path(),
            "switchemu.exe",
            &transport,
            |_| {},
        )
        .expect_err("nightly missing SHA256SUMS.txt must be refused");
        assert!(
            err.to_string().contains("refusing unverified update"),
            "unexpected error: {err}"
        );
        assert_eq!(
            fs::read(dir.path().join("switchemu.exe")).unwrap(),
            b"LIVE_STABLE_BIN"
        );
    }

    #[test]
    fn nightly_end_to_end_verified_apply_sets_channel_and_tag_metadata() {
        let dir = TempTestDir::new("nightly_e2e_zip");
        fs::write(dir.path().join("switchemu.exe"), b"OLD_STABLE_EXE").unwrap();

        let tag = "nightly-2027-01-02-deadbeef9";
        let zip_bytes = build_zip_bytes(&[("switchemu.exe", b"NEW_NIGHTLY_EXE")]);
        let zip_sha = sha256_bytes_hex(&zip_bytes);

        let asset_url = format!(
            "https://github.com/RandyNorthrup/switchemu/releases/download/{tag}/switchemu-windows-x86_64.zip"
        );
        let sums_url = format!(
            "https://github.com/RandyNorthrup/switchemu/releases/download/{tag}/SHA256SUMS.txt"
        );
        let list_payload = format!(
            r#"[{{
                "tag_name": "{tag}",
                "name": "SwitchEmu Nightly (2027-01-02 · deadbeef9)",
                "body": "Nightly pre-release",
                "html_url": "https://github.com/RandyNorthrup/switchemu/releases/tag/{tag}",
                "published_at": "2027-01-02T05:00:00Z",
                "draft": false,
                "prerelease": true,
                "assets": [
                    {{
                        "name": "switchemu-windows-x86_64.zip",
                        "browser_download_url": "{asset_url}",
                        "size": {}
                    }},
                    {{
                        "name": "SHA256SUMS.txt",
                        "browser_download_url": "{sums_url}",
                        "size": 128
                    }}
                ]
            }}]"#,
            zip_bytes.len()
        );

        let mut transport = MockTransport::default();
        transport
            .text_responses
            .insert(GITHUB_RELEASES_LIST_API_URL.to_owned(), Ok(list_payload));
        transport.text_responses.insert(
            sums_url,
            Ok(format!("{zip_sha}  switchemu-windows-x86_64.zip\n")),
        );
        transport.binary_responses.insert(asset_url, zip_bytes);

        let running = CurrentBuildInfo::stable(AppVersion::new(0, 5, 0));
        let UpdateCheckOutcome::UpdateAvailable(info) =
            check_for_updates_for_channel_with_transport(
                &transport,
                &running,
                UpdateChannel::Nightly,
                Some("switchemu-windows-x86_64.zip"),
                InstallWritability::Writable,
            )
            .expect("nightly check")
        else {
            panic!("expected Nightly UpdateAvailable");
        };

        let applied = download_and_apply_update_with_transport(
            &info,
            dir.path(),
            "switchemu.exe",
            &transport,
            |_| {},
        )
        .expect("verified nightly self-update succeeds");
        assert_eq!(applied.channel, UpdateChannel::Nightly);
        assert_eq!(applied.new_tag, tag);
        assert_eq!(applied.target_label(), tag);
        assert_eq!(applied.verified_sha256, zip_sha);
        assert_eq!(
            fs::read(dir.path().join("switchemu.exe")).unwrap(),
            b"NEW_NIGHTLY_EXE"
        );
    }

    #[test]
    fn stable_channel_offers_same_base_release_to_replace_nightly_build() {
        let stable_v060 = sample_nightly_release_json(
            "v0.6.0",
            "github.com",
            false,
            false,
            "2027-01-05T00:00:00Z",
            "github.com",
        );

        let mut transport = MockTransport::default();
        transport
            .text_responses
            .insert(GITHUB_LATEST_RELEASE_API_URL.to_owned(), Ok(stable_v060));

        // 1. Running Nightly on base 0.6.0 -> final Stable v0.6.0 must be offered.
        let running_nightly_060 = CurrentBuildInfo::nightly(
            AppVersion::new(0, 6, 0),
            "nightly-2027-01-01-434a0b297",
            Some("434a0b297".to_owned()),
        );
        let out_nightly = check_for_updates_for_channel_with_transport(
            &transport,
            &running_nightly_060,
            UpdateChannel::Stable,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("nightly->stable same-base check");
        match out_nightly {
            UpdateCheckOutcome::UpdateAvailable(info) => {
                assert_eq!(info.channel, UpdateChannel::Stable);
                assert!(!info.is_nightly());
                assert_eq!(info.latest, AppVersion::new(0, 6, 0));
                assert_eq!(info.tag_name, "v0.6.0");
                assert_eq!(info.target_label(), "v0.6.0");
                assert_eq!(info.current_label, "nightly-2027-01-01-434a0b297");
                assert!(info.can_self_update());
            }
            UpdateCheckOutcome::UpToDate { .. } => {
                panic!("expected final v0.6.0 to replace same-base 0.6.0 nightly")
            }
        }

        // 2. Running Stable 0.6.0 -> v0.6.0 still reports UpToDate.
        let running_stable_060 = CurrentBuildInfo::stable(AppVersion::new(0, 6, 0));
        let out_stable = check_for_updates_for_channel_with_transport(
            &transport,
            &running_stable_060,
            UpdateChannel::Stable,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("stable same-version check");
        assert!(matches!(
            out_stable,
            UpdateCheckOutcome::UpToDate {
                channel: UpdateChannel::Stable,
                latest_tag: Some(ref tag),
                ..
            } if tag == "v0.6.0"
        ));

        // 3. Running Nightly on newer base 0.7.0 -> older Stable v0.6.0 still reports UpToDate.
        let running_nightly_070 = CurrentBuildInfo::nightly(
            AppVersion::new(0, 7, 0),
            "nightly-2027-02-01-abcdef123",
            Some("abcdef123".to_owned()),
        );
        let out_older = check_for_updates_for_channel_with_transport(
            &transport,
            &running_nightly_070,
            UpdateChannel::Stable,
            Some("switchemu-windows-x86_64.zip"),
            InstallWritability::Writable,
        )
        .expect("nightly->older-stable check");
        assert!(matches!(out_older, UpdateCheckOutcome::UpToDate { .. }));
    }
}
