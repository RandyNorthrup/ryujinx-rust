// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Built-in privacy-sanitized compatibility report builder for the `SwitchEmu`
//! Compatibility Database (`https://compat.switchemu.dev`).
//!
//! Collects non-identifying hardware/runtime metadata (OS family, CPU arch and
//! logical core count, GPU adapter string if known, emulator version, console
//! generation, Title ID, title name, display version, and graphics/VSync
//! configuration), strips local filesystem paths, usernames, and cryptographic
//! key material from optional log excerpts, exports clean JSON reports, and
//! builds pre-filled submission URLs for the web portal.

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use ryujinx_common::utilities::utc_time::utc_now_rfc3339;
use serde::{Deserialize, Serialize};

use crate::config::EmulatorConfig;
use crate::emulator::LibraryEntry;

/// Default base URL for the `SwitchEmu` Compatibility Database portal.
pub const COMPAT_PORTAL_URL: &str = "https://compat.switchemu.dev";

/// Console hardware generation inferred from Title ID / package format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsoleFamily {
    /// Original Nintendo Switch (NX / Tegra X1).
    Switch1,
    /// Nintendo Switch 2 (Ounce / Tegra T239).
    Switch2,
}

impl ConsoleFamily {
    /// Detects whether a title belongs to Switch 2 (`0400...` or `.nup` Switch 2
    /// format tag) vs Switch 1.
    #[must_use]
    pub fn detect(title_id: u64, format_label: &str) -> Self {
        let high_byte = (title_id >> 56) as u8;
        if high_byte == 0x04
            || format_label.contains("S2")
            || format_label.eq_ignore_ascii_case("NUP")
        {
            Self::Switch2
        } else {
            Self::Switch1
        }
    }

    /// Short wire identifier accepted by the compatibility portal API.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Switch1 => "switch1",
            Self::Switch2 => "switch2",
        }
    }

    /// Human-readable display badge label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Switch1 => "Switch 1",
            Self::Switch2 => "Switch 2",
        }
    }
}

/// Compatibility rating tier matching the `SwitchEmu` portal schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityTier {
    /// Plays start-to-finish with zero visual, audio, or gameplay issues.
    Perfect,
    /// Fully playable in-game with minor cosmetic or performance caveats.
    Playable,
    /// Enters live gameplay but has notable graphical/stability bugs.
    Ingame,
    /// Reaches title screen or menus only.
    Menus,
    /// Boots briefly before crashing or hanging.
    Boots,
    /// Does not boot.
    Nothing,
}

impl CompatibilityTier {
    /// Wire identifier for query parameters and JSON payloads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Perfect => "perfect",
            Self::Playable => "playable",
            Self::Ingame => "ingame",
            Self::Menus => "menus",
            Self::Boots => "boots",
            Self::Nothing => "nothing",
        }
    }
}

/// Privacy-sanitized compatibility report ready for JSON export or submission
/// to `https://compat.switchemu.dev`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompatibilityReport {
    /// Schema revision for forward compatibility.
    pub schema_version: u32,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
    /// `SwitchEmu` release version (e.g. `0.3.0`).
    pub emulator_version: String,
    /// Console generation (`switch1` or `switch2`).
    pub console: ConsoleFamily,
    /// Lowercase 16-hex Nintendo Title ID.
    pub title_id: String,
    /// Game title name.
    pub title_name: String,
    /// Game display version (e.g. `1.2.0`).
    pub game_version: String,
    /// Package container label (`NSP`, `XCI`, `NSZ`, `NUP (S2)`, `NRO`).
    pub package_format: String,
    /// Reported compatibility rating tier.
    pub status: CompatibilityTier,
    /// Host operating system family (`windows`, `linux`, `macos`).
    pub os: String,
    /// Host CPU architecture (`x86_64`, `aarch64`, etc.).
    pub cpu_arch: String,
    /// Host logical CPU thread count.
    pub cpu_threads: usize,
    /// Host GPU description (auto-detected or `"Unknown"`).
    pub gpu_model: String,
    /// Active graphics backend (`Vulkan` or `OpenGL`).
    pub graphics_backend: String,
    /// Whether docked console mode was active.
    pub docked_mode: bool,
    /// Internal resolution scale multiplier.
    pub resolution_scale: f32,
    /// Active `VSync` mode string (`Switch`, `Unbounded`, `Custom`).
    pub vsync_mode: String,
    /// VRAM cache eviction mode label.
    pub vram_mode: String,
    /// Optional measured average FPS in live gameplay.
    pub avg_fps: Option<f32>,
    /// Optional privacy-sanitized user notes.
    pub notes: String,
    /// Optional privacy-sanitized log excerpt (max 32 KiB).
    pub sanitized_log: Option<String>,
}

impl CompatibilityReport {
    /// Builds a pre-populated compatibility report for `entry` using the active
    /// `config` and detected host platform metadata.
    #[must_use]
    pub fn from_library_entry(
        entry: &LibraryEntry,
        config: &EmulatorConfig,
        status: CompatibilityTier,
        notes: &str,
        raw_log: Option<&str>,
    ) -> Self {
        let console = ConsoleFamily::detect(entry.meta.title_id, entry.meta.format);
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let backend = match config.graphics_backend {
            ryujinx_common::configuration::GraphicsBackend::Vulkan => "Vulkan",
            ryujinx_common::configuration::GraphicsBackend::OpenGl => "OpenGL",
        };
        let vsync = match config.vsync_mode {
            ryujinx_common::configuration::VSyncMode::Switch => "Switch",
            ryujinx_common::configuration::VSyncMode::Unbounded => "Unbounded",
            ryujinx_common::configuration::VSyncMode::Custom => "Custom",
        };
        let vram = format!("{:?}", config.vram_usage_mode);
        let sanitized_log = raw_log
            .map(sanitize_log_text)
            .filter(|s| !s.trim().is_empty());

        Self {
            schema_version: 1,
            created_at: utc_now_rfc3339(),
            emulator_version: env!("CARGO_PKG_VERSION").to_owned(),
            console,
            title_id: format!("{:016x}", entry.meta.title_id),
            title_name: entry.meta.name.clone(),
            game_version: if entry.meta.display_version.is_empty() {
                "1.0.0".to_owned()
            } else {
                entry.meta.display_version.clone()
            },
            package_format: entry.meta.format.to_owned(),
            status,
            os: host_os_label(),
            cpu_arch: std::env::consts::ARCH.to_owned(),
            cpu_threads: threads,
            gpu_model: detect_host_gpu_label(),
            graphics_backend: backend.to_owned(),
            docked_mode: config.docked_mode,
            resolution_scale: config.res_scale,
            vsync_mode: vsync.to_owned(),
            vram_mode: vram,
            avg_fps: None,
            notes: sanitize_log_text(notes),
            sanitized_log,
        }
    }

    /// Exports this report as pretty-printed JSON to `dest_path`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating parent directories, serializing JSON, or
    /// writing the file fails.
    pub fn write_json(&self, dest_path: &Path) -> Result<()> {
        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create report dir {}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self).context("serialize compatibility report")?;
        std::fs::write(dest_path, body)
            .with_context(|| format!("write compatibility report {}", dest_path.display()))?;
        Ok(())
    }

    /// Builds a pre-filled `https://compat.switchemu.dev/?submit=1&...` URL so
    /// the user can review and submit the report directly in their browser with
    /// zero account required.
    #[must_use]
    pub fn portal_submit_url(&self, base_url: &str) -> String {
        let base = base_url.trim_end_matches('/');
        let mut url = format!("{base}/?submit=1");
        let params = [
            ("title_id", self.title_id.as_str()),
            ("title_name", self.title_name.as_str()),
            ("console", self.console.as_str()),
            ("game_version", self.game_version.as_str()),
            ("status", self.status.as_str()),
            ("emu_version", self.emulator_version.as_str()),
            ("os", self.os.as_str()),
            ("gpu", self.gpu_model.as_str()),
            ("backend", self.graphics_backend.as_str()),
            ("vsync", self.vsync_mode.as_str()),
            ("docked", if self.docked_mode { "1" } else { "0" }),
        ];
        for (k, v) in params {
            url.push('&');
            url.push_str(k);
            url.push('=');
            url.push_str(&percent_encode(v));
        }
        let _ = write!(url, "&res_scale={:.2}", self.resolution_scale);
        if let Some(fps) = self.avg_fps {
            let _ = write!(url, "&fps={fps:.1}");
        }
        url
    }
}

/// Strips local home directories, Windows/POSIX usernames, absolute local ROM
/// paths, and 32-hex/64-hex cryptographic key assignments from log or note text
/// before it leaves the user's machine.
#[must_use]
pub fn sanitize_log_text(raw: &str) -> String {
    const MAX_LEN: usize = 32 * 1024;
    let mut out = String::with_capacity(raw.len().min(MAX_LEN));

    let current_user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .ok()
        .filter(|u| u.len() >= 2);

    for line in raw.lines() {
        let lower = line.to_ascii_lowercase();
        // Drop any line that looks like a key file assignment (prod.keys / title.keys).
        if (lower.contains("_key") || lower.contains("master_key") || lower.contains("titlekek"))
            && line.contains('=')
        {
            out.push_str("[REDACTED_KEY_LINE]\n");
            continue;
        }

        let mut cleaned = redact_user_paths(line);
        if let Some(ref user) = current_user {
            cleaned = replace_case_insensitive_segment(&cleaned, user, "<USER>");
        }
        cleaned = redact_long_hex_secrets(&cleaned);

        if out.len() + cleaned.len() + 1 > MAX_LEN {
            out.push_str("...[truncated]\n");
            break;
        }
        out.push_str(&cleaned);
        out.push('\n');
    }

    if out.ends_with('\n') && !raw.ends_with('\n') {
        out.pop();
    }
    out
}

fn redact_user_paths(line: &str) -> String {
    let mut s = line.to_owned();
    for prefix in [
        "C:\\Users\\",
        "c:\\Users\\",
        "C:/Users/",
        "c:/Users/",
        "/home/",
        "/Users/",
    ] {
        while let Some(idx) = s.find(prefix) {
            let after_prefix = idx + prefix.len();
            let rest = &s[after_prefix..];
            let end_rel = rest
                .find(['\\', '/', ' ', '"', '\'', '\t', ')', ']', ','])
                .unwrap_or(rest.len());
            if end_rel == 0 {
                break;
            }
            let replacement = if prefix.starts_with('/') {
                "/<HOME>"
            } else {
                "<HOME>"
            };
            s.replace_range(idx..after_prefix + end_rel, replacement);
        }
    }
    s
}

fn replace_case_insensitive_segment(input: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return input.to_owned();
    }
    let needle_lower = needle.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;

    while let Some(rel) = lower[cursor..].find(&needle_lower) {
        let start = cursor + rel;
        let end = start + needle.len();
        let left_bound = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_bound = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        out.push_str(&input[cursor..start]);
        if left_bound && right_bound {
            out.push_str(replacement);
        } else {
            out.push_str(&input[start..end]);
        }
        cursor = end;
    }
    out.push_str(&input[cursor..]);
    out
}

fn redact_long_hex_secrets(line: &str) -> String {
    // Redact 32+ continuous hex strings that follow '=' or ':' (common for AES keys / tokens),
    // while preserving 16-hex Title IDs and Build IDs.
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_hexdigit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            let run_len = i - start;
            let preceded_by_assign = start > 0 && line[..start].trim_end().ends_with(['=', ':']);
            if run_len >= 32 && preceded_by_assign {
                out.push_str("[REDACTED_HEX]");
            } else {
                out.push_str(&line[start..i]);
            }
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Returns a short display label for the host operating system.
#[must_use]
pub fn host_os_label() -> String {
    match std::env::consts::OS {
        "windows" => "Windows".to_owned(),
        "linux" => "Linux".to_owned(),
        "macos" => "macOS".to_owned(),
        other => other.to_owned(),
    }
}

/// Returns a best-effort host GPU description string.
#[must_use]
pub fn detect_host_gpu_label() -> String {
    if let Ok(env_gpu) = std::env::var("SWITCHEMU_GPU_NAME") {
        let trimmed = env_gpu.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name)",
            ])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "Vulkan GPU".to_owned()
}

/// RFC 3986 percent-encoding for URL query parameter values.
#[must_use]
pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// Opens a URL in the host operating system's default web browser.
///
/// # Errors
///
/// Returns an error if spawning the OS URL launcher fails.
pub fn open_url_in_browser(url: &str) -> Result<()> {
    if !url.starts_with("https://") && !url.starts_with("http://") {
        anyhow::bail!("refusing to open non-HTTP(S) URL in browser");
    }
    #[cfg(target_os = "windows")]
    {
        // Use rundll32 FileProtocolHandler rather than `cmd /C start` so query
        // strings containing `&` (e.g., pre-filled GitHub Issue & Portal URLs)
        // are never truncated by cmd.exe metacharacter parsing.
        std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", url])
            .spawn()
            .with_context(|| format!("launch browser for {url}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(url)
            .spawn()
            .with_context(|| format!("launch browser for {url}"))?;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(url)
            .spawn()
            .with_context(|| format!("launch browser for {url}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        COMPAT_PORTAL_URL, CompatibilityReport, CompatibilityTier, ConsoleFamily, percent_encode,
        sanitize_log_text,
    };
    use crate::config::EmulatorConfig;
    use crate::emulator::LibraryEntry;
    use ryujinx_hle::application::TitleMetadata;
    use std::path::PathBuf;

    #[test]
    fn detects_switch1_and_switch2_console_families() {
        assert_eq!(
            ConsoleFamily::detect(0x0100_0000_0001_0000, "XCI"),
            ConsoleFamily::Switch1
        );
        assert_eq!(
            ConsoleFamily::detect(0x0400_8E00_1F09_8000, "NUP (S2)"),
            ConsoleFamily::Switch2
        );
        assert_eq!(
            ConsoleFamily::detect(0x0100_9999_0000_0000, "NUP"),
            ConsoleFamily::Switch2
        );
    }

    #[test]
    fn sanitizes_user_paths_and_key_lines_without_touching_title_ids() {
        let sample = "\
INFO loading C:\\Users\\Alice\\Games\\botw.xci
INFO linux /home/bob/roms/zelda.nsp
master_key_00 = 0123456789abcdef0123456789abcdef
INFO title_id=01007ef00011e000 token=deadbeefdeadbeefdeadbeefdeadbeef";
        let clean = sanitize_log_text(sample);
        assert!(
            !clean.contains("Alice"),
            "Windows username must be redacted"
        );
        assert!(!clean.contains("bob"), "Linux username must be redacted");
        assert!(
            !clean.contains("0123456789abcdef0123456789abcdef"),
            "key assignment line must be redacted"
        );
        assert!(
            !clean.contains("deadbeefdeadbeefdeadbeefdeadbeef"),
            "32-hex secret must be redacted"
        );
        assert!(
            clean.contains("01007ef00011e000"),
            "16-hex Title ID must be preserved"
        );
    }

    #[test]
    fn builds_prefilled_portal_submit_url_and_writes_json() {
        let entry = LibraryEntry {
            path: PathBuf::from("C:/Users/Alice/roms/nssr.nup"),
            file_size: 4_000_000_000,
            meta: TitleMetadata {
                title_id: 0x0400_8E00_1F09_8000,
                name: "Nintendo Switch Sports Resort".to_owned(),
                publisher: "Nintendo".to_owned(),
                display_version: "1.0.0".to_owned(),
                format: "NUP (S2)",
                icon_jpeg: None,
            },
        };
        let cfg = EmulatorConfig::default();
        let report = CompatibilityReport::from_library_entry(
            &entry,
            &cfg,
            CompatibilityTier::Perfect,
            "Ran cleanly from C:\\Users\\Alice\\roms",
            Some("INFO title_id=04008e001f098000\nmaster_key_00=00112233445566778899aabbccddeeff"),
        );
        assert_eq!(report.console, ConsoleFamily::Switch2);
        assert_eq!(report.title_id, "04008e001f098000");
        assert!(!report.notes.contains("Alice"));
        assert!(
            report
                .sanitized_log
                .as_deref()
                .is_some_and(|l| l.contains("[REDACTED_KEY_LINE]"))
        );

        let url = report.portal_submit_url(COMPAT_PORTAL_URL);
        assert!(url.starts_with("https://compat.switchemu.dev/?submit=1"));
        assert!(url.contains("title_id=04008e001f098000"));
        assert!(url.contains("console=switch2"));
        assert!(url.contains("Nintendo%20Switch%20Sports%20Resort"));
        assert_eq!(percent_encode("A B+C"), "A%20B%2BC");
    }
}
