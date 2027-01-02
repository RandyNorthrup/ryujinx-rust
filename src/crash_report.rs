// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Privacy-sanitized crash dump capture, diagnostic app dump bundler, direct
//! edge upload (`https://compat.switchemu.dev/api/dumps`), and pre-filled
//! GitHub Issue / Discord Community links.
//!
//! Every exported `.zip` bundle and uploaded JSON payload runs through
//! [`crate::compat_report::sanitize_log_text`] and explicitly redacts local
//! paths, usernames, cryptographic keys, ROM filenames, and save data before
//! anything leaves the user's machine.

#![deny(unsafe_code)]

use std::backtrace::Backtrace;
use std::collections::VecDeque;
use std::fmt::{self, Write as _};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use parking_lot::Mutex;
use ryujinx_common::utilities::utc_time::{utc_now_compact_stamp, utc_now_hms, utc_now_rfc3339};
use serde::{Deserialize, Serialize};
use tracing::field::{Field, Visit};
use tracing_subscriber::Layer;
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

use crate::compat_report::{
    COMPAT_PORTAL_URL, ConsoleFamily, detect_host_gpu_label, host_os_label, percent_encode,
    sanitize_log_text,
};
use crate::config::EmulatorConfig;
use crate::emulator::LibraryEntry;

/// Permanent never-expiring invite link for the official `SwitchEmu` Discord community.
pub const DISCORD_INVITE_URL: &str = "https://discord.gg/UJwzDaa5aY";

/// Primary GitHub repository URL.
pub const GITHUB_REPO_URL: &str = "https://github.com/RandyNorthrup/switchemu";

/// Primary GitHub Issues tracker URL.
pub const GITHUB_ISSUES_URL: &str = "https://github.com/RandyNorthrup/switchemu/issues";

/// Documentation Wiki homepage URL.
pub const WIKI_URL: &str = "https://github.com/RandyNorthrup/switchemu/wiki";

/// Self-hosted Forgejo mirror URL.
pub const WEBSITE_URL: &str = "https://switchemu.dev";

/// Edge endpoint that stores privacy-sanitized crash & diagnostic dumps (30-day TTL).
pub const DIAGNOSTIC_DUMP_API_URL: &str = "https://compat.switchemu.dev/api/dumps";

/// Maximum recent log lines kept in the in-memory diagnostic ring buffer.
const LOG_RING_CAPACITY: usize = 300;

/// Maximum sanitized log excerpt embedded in uploaded diagnostic JSON (64 KiB).
const MAX_UPLOAD_LOG_CHARS: usize = 64 * 1024;

/// Active emulation session metadata attached to panic crash dumps automatically.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActiveSessionContext {
    /// Active lowercase 16-hex Title ID, if a game is running.
    pub title_id: Option<String>,
    /// Active game title name, if known.
    pub title_name: Option<String>,
    /// Console generation (`switch1` / `switch2`), if known.
    pub console: Option<String>,
    /// Active graphics backend (`Vulkan` / `OpenGL` / `Null`).
    pub graphics_backend: Option<String>,
}

static SESSION_CTX: OnceLock<Mutex<ActiveSessionContext>> = OnceLock::new();
static LOG_RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
static LATEST_LOG_PATH: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

fn session_ctx_lock() -> &'static Mutex<ActiveSessionContext> {
    SESSION_CTX.get_or_init(|| Mutex::new(ActiveSessionContext::default()))
}

fn log_ring_lock() -> &'static Mutex<VecDeque<String>> {
    LOG_RING.get_or_init(|| Mutex::new(VecDeque::with_capacity(LOG_RING_CAPACITY)))
}

fn latest_log_path_lock() -> &'static Mutex<Option<PathBuf>> {
    LATEST_LOG_PATH.get_or_init(|| Mutex::new(None))
}

/// Updates the active emulation session metadata so any panic dump captures
/// which game and graphics backend were active at the moment of the crash.
pub fn set_active_session_context(
    title_id: Option<u64>,
    title_name: Option<&str>,
    console: Option<ConsoleFamily>,
    graphics_backend: Option<&str>,
) {
    let mut guard = session_ctx_lock().lock();
    guard.title_id = title_id.map(|id| format!("{id:016x}"));
    guard.title_name = title_name.map(str::to_owned);
    guard.console = console.map(|c| c.as_str().to_owned());
    guard.graphics_backend = graphics_backend.map(str::to_owned);
}

/// The log file of the session that was started last.
#[must_use]
pub fn latest_log_path(data_dir: &Path) -> PathBuf {
    data_dir.join("logs").join("latest.log")
}

/// Configures the rotating log file path (`<data-dir>/logs/latest.log`) so
/// tracing events recorded by [`RingLogLayer`] persist across restarts and
/// crashes.
pub fn configure_log_file(data_dir: &Path) {
    let log_dir = data_dir.join("logs");
    if std::fs::create_dir_all(&log_dir).is_ok() {
        let log_path = latest_log_path(data_dir);
        // Rotate previous session log to `previous.log` so crash analysis keeps both.
        if log_path.exists() {
            let _ = std::fs::copy(&log_path, log_dir.join("previous.log"));
        }
        let header = format!(
            "=== SwitchEmu v{} session started {} ({} {}) ===\n",
            env!("CARGO_PKG_VERSION"),
            utc_now_rfc3339(),
            host_os_label(),
            std::env::consts::ARCH,
        );
        let _ = std::fs::write(&log_path, header);
        *latest_log_path_lock().lock() = Some(log_path);
    }
}

/// Appends a single log line to the in-memory ring buffer and rotating log file.
pub fn record_log_line(line: &str) {
    let sanitized = sanitize_log_text(line);
    {
        let mut ring = log_ring_lock().lock();
        if ring.len() >= LOG_RING_CAPACITY {
            let _ = ring.pop_front();
        }
        ring.push_back(sanitized.clone());
    }
    let log_path = latest_log_path_lock().lock().clone();
    if let Some(path) = log_path {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{sanitized}");
        }
    }
}

/// Returns a snapshot of the most recent privacy-sanitized log lines recorded
/// in the current process (or falls back to `<data-dir>/logs/latest.log` and
/// `previous.log` if the in-memory buffer is sparse).
#[must_use]
pub fn collect_recent_sanitized_log(data_dir: &Path) -> String {
    let mut combined = String::new();
    let ring_lines: Vec<String> = log_ring_lock().lock().iter().cloned().collect();
    if !ring_lines.is_empty() {
        combined.push_str("=== In-Memory Session Log ===\n");
        for line in &ring_lines {
            combined.push_str(line);
            combined.push('\n');
        }
    }

    for fname in ["latest.log", "previous.log"] {
        let path = data_dir.join("logs").join(fname);
        if let Ok(raw) = std::fs::read_to_string(&path) {
            let tail = tail_chars(&raw, 16 * 1024);
            if !tail.trim().is_empty() {
                let _ = writeln!(combined, "\n=== {fname} (tail) ===");
                combined.push_str(&sanitize_log_text(tail));
                combined.push('\n');
            }
        }
    }

    if combined.len() > MAX_UPLOAD_LOG_CHARS {
        let mut truncated = tail_chars(&combined, MAX_UPLOAD_LOG_CHARS - 32).to_owned();
        truncated.insert_str(0, "...[earlier lines truncated]\n");
        truncated
    } else {
        combined
    }
}

fn tail_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Lightweight `tracing` layer that mirrors log events into [`record_log_line`]
/// so crash dumps and on-demand diagnostic bundles always carry recent logs.
#[derive(Debug, Default, Clone, Copy)]
pub struct RingLogLayer;

struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            if !self.message.is_empty() {
                self.message.push(' ');
            }
            let _ = write!(self.message, "{}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            if !self.message.is_empty() {
                self.message.push(' ');
            }
            let _ = write!(self.message, "{}={value}", field.name());
        }
    }
}

impl<S> Layer<S> for RingLogLayer
where
    S: tracing::Subscriber,
{
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let meta = event.metadata();
        let mut visitor = MessageVisitor {
            message: String::new(),
        };
        event.record(&mut visitor);
        let line = format!(
            "[{}] {} {}: {}",
            utc_now_hms(),
            meta.level(),
            meta.target(),
            visitor.message
        );
        record_log_line(&line);
    }
}

/// Captured structured crash dump written automatically by [`install_panic_hook`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrashDumpRecord {
    /// Schema version.
    pub schema_version: u32,
    /// UTC ISO-8601 timestamp when the crash occurred.
    pub created_at: String,
    /// `SwitchEmu` release version.
    pub emulator_version: String,
    /// Host OS family.
    pub os: String,
    /// Host CPU architecture.
    pub cpu_arch: String,
    /// Sanitized panic message.
    pub panic_message: String,
    /// Source file/line location of the panic, if available.
    pub panic_location: String,
    /// Sanitized Rust backtrace captured at the panic site.
    pub backtrace: String,
    /// Active game/backend session context at crash time.
    pub session: ActiveSessionContext,
    /// Last sanitized log lines prior to the panic.
    pub recent_log: String,
}

/// Returns `<data-dir>/crash_dumps`.
#[must_use]
pub fn crash_dumps_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("crash_dumps")
}

/// Installs a global panic hook that writes a privacy-sanitized JSON crash dump
/// to `<data-dir>/crash_dumps/` and marks it pending so the next launch offers
/// one-click crash upload and bug filing.
pub fn install_panic_hook(data_dir: &Path) {
    let dumps_dir = crash_dumps_dir(data_dir);
    let data_dir_owned = data_dir.to_path_buf();
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-string panic payload".to_owned());
        let loc = info.location().map_or_else(
            || "unknown location".to_owned(),
            |l| format!("{}:{}:{}", l.file(), l.line(), l.column()),
        );
        let bt = Backtrace::force_capture().to_string();
        let session = session_ctx_lock().lock().clone();
        let recent_log = collect_recent_sanitized_log(&data_dir_owned);

        let record = CrashDumpRecord {
            schema_version: 1,
            created_at: utc_now_rfc3339(),
            emulator_version: env!("CARGO_PKG_VERSION").to_owned(),
            os: host_os_label(),
            cpu_arch: std::env::consts::ARCH.to_owned(),
            panic_message: sanitize_log_text(&msg),
            panic_location: sanitize_log_text(&loc),
            backtrace: sanitize_log_text(&bt),
            session,
            recent_log,
        };

        if std::fs::create_dir_all(&dumps_dir).is_ok() {
            let stamp = utc_now_compact_stamp();
            let file_name = format!("crash_{stamp}.json");
            let crash_path = dumps_dir.join(&file_name);
            if let Ok(json) = serde_json::to_string_pretty(&record) {
                if std::fs::write(&crash_path, json).is_ok() {
                    let _ = std::fs::write(dumps_dir.join("pending_crash.txt"), &file_name);
                    eprintln!(
                        "\n[SwitchEmu] Captured privacy-sanitized crash dump: {}",
                        crash_path.display()
                    );
                    eprintln!(
                        "[SwitchEmu] Restart SwitchEmu (Support tab) or run `--upload-dump` to submit it."
                    );
                }
            }
        }

        prev_hook(info);
    }));
}

/// Loads the pending unacknowledged crash dump written by a previous panic, if any.
#[must_use]
pub fn load_pending_crash_dump(data_dir: &Path) -> Option<(PathBuf, CrashDumpRecord)> {
    let dir = crash_dumps_dir(data_dir);
    let marker = dir.join("pending_crash.txt");
    let file_name = std::fs::read_to_string(&marker).ok()?;
    let trimmed = file_name.trim();
    if trimmed.is_empty() || trimmed.contains(['/', '\\']) {
        return None;
    }
    let crash_path = dir.join(trimmed);
    let raw = std::fs::read_to_string(&crash_path).ok()?;
    let record: CrashDumpRecord = serde_json::from_str(&raw).ok()?;
    Some((crash_path, record))
}

/// Clears the pending crash banner marker after the user submits or dismisses it.
pub fn clear_pending_crash_marker(data_dir: &Path) {
    let _ = std::fs::remove_file(crash_dumps_dir(data_dir).join("pending_crash.txt"));
}

/// Lists saved crash/diagnostic dump files in `<data-dir>/crash_dumps/` newest first.
#[must_use]
pub fn list_local_dumps(data_dir: &Path) -> Vec<PathBuf> {
    let dir = crash_dumps_dir(data_dir);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("json")
                })
        })
        .collect();
    files.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
    files.truncate(20);
    files
}

/// Category of an in-app bug report or diagnostic dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticDumpKind {
    /// General bug or gameplay regression report.
    BugReport,
    /// Hard crash, hang, or panic dump.
    CrashDump,
    /// Performance stutter or visual rendering glitch.
    PerformanceGlitch,
    /// Feature request or enhancement suggestion.
    FeatureRequest,
}

impl DiagnosticDumpKind {
    /// All selectable issue/dump categories in UI order.
    pub const ALL: &'static [Self] = &[
        Self::BugReport,
        Self::CrashDump,
        Self::PerformanceGlitch,
        Self::FeatureRequest,
    ];

    /// GitHub Issue Form template filename for this category.
    #[must_use]
    pub const fn github_template(self) -> &'static str {
        match self {
            Self::BugReport | Self::PerformanceGlitch => "bug_report.yml",
            Self::CrashDump => "crash_dump.yml",
            Self::FeatureRequest => "feature_request.yml",
        }
    }
}

impl fmt::Display for DiagnosticDumpKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BugReport => f.write_str("Bug Report"),
            Self::CrashDump => f.write_str("Crash Dump / Hang"),
            Self::PerformanceGlitch => f.write_str("Performance / Visual Glitch"),
            Self::FeatureRequest => f.write_str("Feature Request"),
        }
    }
}

/// Privacy-sanitized diagnostic bundle suitable for `.zip` export or direct
/// upload to `https://compat.switchemu.dev/api/dumps`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticDumpBundle {
    /// Schema revision.
    pub schema_version: u32,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
    /// Report / dump category.
    pub kind: DiagnosticDumpKind,
    /// `SwitchEmu` release version.
    pub emulator_version: String,
    /// Console family (`switch1`, `switch2`, or `unknown`).
    pub console: String,
    /// Optional 16-hex Title ID.
    pub title_id: String,
    /// Optional affected game title name.
    pub title_name: String,
    /// Optional game display version.
    pub game_version: String,
    /// Host OS family.
    pub os: String,
    /// Host CPU architecture.
    pub cpu_arch: String,
    /// Host logical CPU thread count.
    pub cpu_threads: usize,
    /// Detected host GPU description.
    pub gpu_model: String,
    /// Active graphics backend (`Vulkan` / `OpenGL`).
    pub graphics_backend: String,
    /// User-provided summary / steps to reproduce (sanitized).
    pub summary: String,
    /// Optional panic message & backtrace from a captured crash dump.
    pub panic_info: Option<String>,
    /// Optional privacy-sanitized `Config.json` snapshot (zero local paths/keys).
    pub sanitized_config: Option<String>,
    /// Optional privacy-sanitized recent log tail.
    pub sanitized_log: Option<String>,
}

/// Server receipt returned by `POST https://compat.switchemu.dev/api/dumps`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadedDumpReceipt {
    /// Whether the upload succeeded.
    pub ok: bool,
    /// Short shareable reference ID (e.g., `DUMP-20261222-A1B2C3`).
    pub dump_id: String,
    /// Direct web viewer URL on `compat.switchemu.dev`.
    pub view_url: String,
    /// Automatic expiration timestamp (30-day TTL).
    pub expires_at: String,
}

impl DiagnosticDumpBundle {
    /// Builds a privacy-sanitized diagnostic bundle from current config,
    /// optional selected title, optional captured crash record, and logs.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        kind: DiagnosticDumpKind,
        config: &EmulatorConfig,
        data_dir: &Path,
        entry: Option<&LibraryEntry>,
        summary: &str,
        include_config_and_logs: bool,
        crash: Option<&CrashDumpRecord>,
    ) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let backend = match config.graphics_backend {
            ryujinx_common::configuration::GraphicsBackend::Vulkan => "Vulkan",
            ryujinx_common::configuration::GraphicsBackend::OpenGl => "OpenGL",
        };

        let (console, title_id, title_name, game_version) = entry.map_or_else(
            || {
                crash.map_or_else(
                    || {
                        (
                            "unknown".to_owned(),
                            String::new(),
                            String::new(),
                            String::new(),
                        )
                    },
                    |c| {
                        (
                            c.session
                                .console
                                .clone()
                                .unwrap_or_else(|| "unknown".to_owned()),
                            c.session.title_id.clone().unwrap_or_default(),
                            c.session.title_name.clone().unwrap_or_default(),
                            String::new(),
                        )
                    },
                )
            },
            |e| {
                let fam = ConsoleFamily::detect(e.meta.title_id, e.meta.format);
                (
                    fam.as_str().to_owned(),
                    format!("{:016x}", e.meta.title_id),
                    e.meta.name.clone(),
                    e.meta.display_version.clone(),
                )
            },
        );

        let panic_info = crash.map(|c| {
            format!(
                "Crash Timestamp: {}\nLocation: {}\nMessage: {}\n\nBacktrace:\n{}",
                c.created_at, c.panic_location, c.panic_message, c.backtrace
            )
        });

        let sanitized_config = if include_config_and_logs {
            Some(sanitize_config_json(config))
        } else {
            None
        };

        let sanitized_log = if include_config_and_logs {
            let mut log_body = collect_recent_sanitized_log(data_dir);
            if let Some(c) = crash {
                if !c.recent_log.trim().is_empty() {
                    let _ = writeln!(log_body, "\n=== Crash Session Log ===\n{}", c.recent_log);
                }
            }
            let cleaned = sanitize_log_text(&log_body);
            if cleaned.trim().is_empty() {
                None
            } else {
                Some(cleaned)
            }
        } else {
            None
        };

        Self {
            schema_version: 1,
            created_at: utc_now_rfc3339(),
            kind,
            emulator_version: env!("CARGO_PKG_VERSION").to_owned(),
            console,
            title_id,
            title_name,
            game_version,
            os: host_os_label(),
            cpu_arch: std::env::consts::ARCH.to_owned(),
            cpu_threads: threads,
            gpu_model: detect_host_gpu_label(),
            graphics_backend: backend.to_owned(),
            summary: sanitize_log_text(summary),
            panic_info,
            sanitized_config,
            sanitized_log,
        }
    }

    /// Formats a clean human-readable environment block for GitHub Issue Forms.
    #[must_use]
    pub fn environment_markdown(&self) -> String {
        format!(
            "- SwitchEmu Version: v{}\n- OS: {} ({}, {} threads)\n- GPU: {}\n- Graphics Backend: {}\n- Console Generation: {}",
            self.emulator_version,
            self.os,
            self.cpu_arch,
            self.cpu_threads,
            self.gpu_model,
            self.graphics_backend,
            self.console,
        )
    }

    /// Builds a pre-filled GitHub Issue Form URL targeting the appropriate
    /// template (`bug_report.yml`, `crash_dump.yml`, or `feature_request.yml`).
    #[must_use]
    pub fn github_issue_url(&self, uploaded: Option<&UploadedDumpReceipt>) -> String {
        let template = self.kind.github_template();
        let mut url = format!("{GITHUB_REPO_URL}/issues/new?template={template}");

        let title_subject = if self.title_name.is_empty() {
            format!("[{}] ", self.kind)
        } else if self.title_id.is_empty() {
            format!("[{}] {}", self.kind, self.title_name)
        } else {
            format!("[{}] {} ({})", self.kind, self.title_name, self.title_id)
        };
        let _ = write!(url, "&title={}", percent_encode(&title_subject));

        let title_info = if self.title_name.is_empty() {
            "SwitchEmu Application / Launcher".to_owned()
        } else if self.title_id.is_empty() {
            self.title_name.clone()
        } else {
            format!("{} ({})", self.title_name, self.title_id)
        };
        let _ = write!(url, "&title_info={}", percent_encode(&title_info));

        if let Some(receipt) = uploaded {
            let dump_ref = format!("{} ({})", receipt.dump_id, receipt.view_url);
            let _ = write!(url, "&dump_id={}", percent_encode(&dump_ref));
        }

        let env_block = self.environment_markdown();
        let _ = write!(url, "&environment={}", percent_encode(&env_block));

        if !self.summary.trim().is_empty() {
            let trimmed: String = self.summary.chars().take(1000).collect();
            let field = if self.kind == DiagnosticDumpKind::FeatureRequest {
                "problem"
            } else {
                "description"
            };
            let _ = write!(url, "&{field}={}", percent_encode(&trimmed));
        }

        if let Some(ref panic_text) = self.panic_info {
            let snippet: String = panic_text.chars().take(900).collect();
            let field = if self.kind == DiagnosticDumpKind::CrashDump {
                "backtrace"
            } else {
                "logs"
            };
            let _ = write!(url, "&{field}={}", percent_encode(&snippet));
        }

        url
    }

    /// Exports this diagnostic bundle to a self-contained privacy-sanitized `.zip`
    /// archive under `<data-dir>/crash_dumps/` (or an explicit `dest_path`).
    ///
    /// # Errors
    ///
    /// Returns an error if creating directories, encoding JSON, or writing the
    /// `.zip` archive fails.
    pub fn export_zip(&self, data_dir: &Path, explicit_path: Option<&Path>) -> Result<PathBuf> {
        let dest = if let Some(p) = explicit_path {
            p.to_path_buf()
        } else {
            let dir = crash_dumps_dir(data_dir);
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("create crash_dumps dir {}", dir.display()))?;
            let stamp = utc_now_compact_stamp();
            dir.join(format!("switchemu_dump_{stamp}.zip"))
        };

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }

        let file = std::fs::File::create(&dest)
            .with_context(|| format!("create dump zip {}", dest.display()))?;
        let mut archive = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        let bundle_json = serde_json::to_string_pretty(self).context("serialize dump bundle")?;
        archive
            .start_file("diagnostic_bundle.json", opts)
            .context("start diagnostic_bundle.json")?;
        archive
            .write_all(bundle_json.as_bytes())
            .context("write diagnostic_bundle.json")?;

        let summary_txt = format!(
            "SwitchEmu Diagnostic Dump Bundle\n\
             ================================\n\
             Created: {}\n\
             Category: {}\n\
             {}\n\
             Title: {} ({})\n\n\
             Summary:\n{}\n\n\
             Submit online: {COMPAT_PORTAL_URL}\n\
             File issue:    {GITHUB_ISSUES_URL}\n\
             Discord:       {DISCORD_INVITE_URL}\n",
            self.created_at,
            self.kind,
            self.environment_markdown(),
            if self.title_name.is_empty() {
                "N/A"
            } else {
                &self.title_name
            },
            if self.title_id.is_empty() {
                "N/A"
            } else {
                &self.title_id
            },
            if self.summary.trim().is_empty() {
                "(none provided)"
            } else {
                self.summary.trim()
            },
        );
        archive
            .start_file("summary.txt", opts)
            .context("start summary.txt")?;
        archive
            .write_all(summary_txt.as_bytes())
            .context("write summary.txt")?;

        if let Some(ref cfg_json) = self.sanitized_config {
            archive
                .start_file("sanitized_config.json", opts)
                .context("start sanitized_config.json")?;
            archive
                .write_all(cfg_json.as_bytes())
                .context("write sanitized_config.json")?;
        }

        if let Some(ref log_text) = self.sanitized_log {
            archive
                .start_file("recent_log.txt", opts)
                .context("start recent_log.txt")?;
            archive
                .write_all(log_text.as_bytes())
                .context("write recent_log.txt")?;
        }

        if let Some(ref panic_text) = self.panic_info {
            archive
                .start_file("crash_backtrace.txt", opts)
                .context("start crash_backtrace.txt")?;
            archive
                .write_all(panic_text.as_bytes())
                .context("write crash_backtrace.txt")?;
        }

        archive.finish().context("finalize dump zip")?;
        Ok(dest)
    }

    /// Uploads this privacy-sanitized diagnostic bundle directly to
    /// `https://compat.switchemu.dev/api/dumps` and returns the shareable
    /// `DUMP-...` receipt.
    ///
    /// Uses the host's native `curl` binary over HTTPS (`stdin` JSON body, no
    /// shell interpolation) so TLS verification uses the OS certificate store
    /// with zero extra crate dependencies.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization, HTTPS transport, or server response
    /// parsing fails.
    pub fn upload_to_portal(&self, api_url: &str) -> Result<UploadedDumpReceipt> {
        if !api_url.starts_with("https://") {
            bail!("diagnostic dump endpoint must use https://");
        }
        let body = serde_json::to_vec(self).context("serialize diagnostic dump for upload")?;
        let user_agent = format!("SwitchEmu/{}", env!("CARGO_PKG_VERSION"));

        let mut child = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--fail-with-body",
                "--max-time",
                "20",
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "-H",
                &format!("User-Agent: {user_agent}"),
                "--data-binary",
                "@-",
                api_url,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("launch curl for diagnostic dump upload (export .zip locally instead)")?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(&body)
                .context("write diagnostic JSON payload to curl stdin")?;
        }

        let output = child
            .wait_with_output()
            .context("wait for diagnostic upload response")?;
        if !output.status.success() {
            let err_body = String::from_utf8_lossy(&output.stderr);
            let out_body = String::from_utf8_lossy(&output.stdout);
            bail!(
                "dump upload failed ({}): {} {}",
                output.status,
                err_body.trim(),
                out_body.trim()
            );
        }

        let receipt: UploadedDumpReceipt =
            serde_json::from_slice(&output.stdout).context("parse diagnostic upload receipt")?;
        if !receipt.ok || receipt.dump_id.is_empty() {
            bail!("server rejected diagnostic dump upload");
        }
        Ok(receipt)
    }
}

/// Serializes `config` into pretty JSON with all user-specific local paths,
/// game directories, key/firmware locations, profile names, and LDN passphrases
/// redacted so zero PII or filesystem layout leaves the machine.
#[must_use]
pub fn sanitize_config_json(config: &EmulatorConfig) -> String {
    let mut sanitized = config.clone();
    sanitized.game_dirs = sanitized
        .game_dirs
        .iter()
        .enumerate()
        .map(|(i, _)| PathBuf::from(format!("<REDACTED_GAME_DIR_{i}>")))
        .collect();
    sanitized.keys_dir = sanitized
        .keys_dir
        .as_ref()
        .map(|_| PathBuf::from("<REDACTED_KEYS_DIR>"));
    sanitized.firmware_dir = sanitized
        .firmware_dir
        .as_ref()
        .map(|_| PathBuf::from("<REDACTED_FIRMWARE_DIR>"));
    sanitized.selected_amiibo = sanitized
        .selected_amiibo
        .as_ref()
        .map(|_| PathBuf::from("<REDACTED_AMIIBO_PATH>"));
    "<REDACTED_PROFILE>".clone_into(&mut sanitized.active_profile);
    if !sanitized.ldn_passphrase.is_empty() {
        "<REDACTED_PASSPHRASE>".clone_into(&mut sanitized.ldn_passphrase);
    }
    for val in sanitized.title_updates.values_mut() {
        *val = PathBuf::from("<REDACTED_UPDATE_NSP>");
    }
    for dlcs in sanitized.title_dlc.values_mut() {
        for p in dlcs.iter_mut() {
            *p = PathBuf::from("<REDACTED_DLC_NSP>");
        }
    }

    let raw = serde_json::to_string_pretty(&sanitized).unwrap_or_else(|_| "{}".to_owned());
    sanitize_log_text(&raw)
}

#[cfg(test)]
mod tests {
    use super::{
        CrashDumpRecord, DISCORD_INVITE_URL, DiagnosticDumpBundle, DiagnosticDumpKind,
        UploadedDumpReceipt, sanitize_config_json,
    };
    use crate::config::EmulatorConfig;
    use std::path::PathBuf;

    #[test]
    fn sanitize_config_strips_all_local_paths_and_secrets() {
        let mut cfg = EmulatorConfig::default();
        cfg.game_dirs.push(PathBuf::from("C:\\Users\\Alice\\Games"));
        cfg.keys_dir = Some(PathBuf::from("C:\\Users\\Alice\\secret\\prod.keys"));
        cfg.firmware_dir = Some(PathBuf::from("D:\\Private\\FW"));
        cfg.active_profile = "AliceSecretName".to_owned();
        cfg.ldn_passphrase = "MyPrivatePassphrase".to_owned();
        cfg.title_updates.insert(
            "01007ef00011e000".to_owned(),
            PathBuf::from("C:\\Users\\Alice\\botw_upd.nsp"),
        );

        let json = sanitize_config_json(&cfg);
        assert!(!json.contains("Alice"));
        assert!(!json.contains("MyPrivatePassphrase"));
        assert!(!json.contains("prod.keys"));
        assert!(json.contains("<REDACTED_KEYS_DIR>"));
        assert!(json.contains("<REDACTED_PASSPHRASE>"));
        assert!(json.contains("01007ef00011e000"));
    }

    #[test]
    fn builds_prefilled_github_issue_url_and_exports_zip() {
        let tmp = std::env::temp_dir().join(format!("switchemu_diag_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir tmp");

        let cfg = EmulatorConfig::default();
        let crash = CrashDumpRecord {
            schema_version: 1,
            created_at: "2026-12-22T12:00:00Z".to_owned(),
            emulator_version: "0.3.0".to_owned(),
            os: "Windows".to_owned(),
            cpu_arch: "x86_64".to_owned(),
            panic_message: "index out of bounds at C:\\Users\\Bob\\code".to_owned(),
            panic_location: "src/test.rs:42:5".to_owned(),
            backtrace: "0: test_frame".to_owned(),
            session: super::ActiveSessionContext {
                title_id: Some("0400486024dec000".to_owned()),
                title_name: Some("The Legend of Zelda: Ocarina of Time (Switch 2)".to_owned()),
                console: Some("switch2".to_owned()),
                graphics_backend: Some("Vulkan".to_owned()),
            },
            recent_log: "INFO boot ok".to_owned(),
        };

        let bundle = DiagnosticDumpBundle::build(
            DiagnosticDumpKind::CrashDump,
            &cfg,
            &tmp,
            None,
            "Crashed in C:\\Users\\Bob\\roms when loading temple",
            true,
            Some(&crash),
        );
        assert_eq!(bundle.console, "switch2");
        assert_eq!(bundle.title_id, "0400486024dec000");
        assert!(!bundle.summary.contains("Bob"));

        let receipt = UploadedDumpReceipt {
            ok: true,
            dump_id: "DUMP-20261222-ABC123".to_owned(),
            view_url: "https://compat.switchemu.dev/?dump=DUMP-20261222-ABC123".to_owned(),
            expires_at: "2027-01-21 12:00:00".to_owned(),
        };
        let url = bundle.github_issue_url(Some(&receipt));
        assert!(url.contains("template=crash_dump.yml"));
        assert!(url.contains("dump_id=DUMP-20261222-ABC123"));
        assert!(url.contains("0400486024dec000"));
        assert!(DISCORD_INVITE_URL.starts_with("https://discord.gg/"));

        let zip_path = bundle.export_zip(&tmp, None).expect("export zip");
        assert!(zip_path.exists());
        let file = std::fs::File::open(&zip_path).expect("open zip");
        let mut archive = zip::ZipArchive::new(file).expect("read zip");
        assert!(archive.by_name("diagnostic_bundle.json").is_ok());
        assert!(archive.by_name("summary.txt").is_ok());
        assert!(archive.by_name("sanitized_config.json").is_ok());
        assert!(archive.by_name("crash_backtrace.txt").is_ok());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
