// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Offline Vulkan shader pre-compilation, portable guest shader archive
//! export/import (`.zip`), and GPU driver / `SwitchEmu` version stale-cache
//! detection.
//!
//! Nintendo Switch guest shaders cannot be extracted statically from ROMs — they
//! are discovered during gameplay or imported from a portable `SwitchEmu` shader
//! archive (`guest.toc`, `guest.data`, `shared.toc`, `shared.data`, `manifest.json`).
//! Once captured or imported, this module compiles every shader offline on a
//! single headless Vulkan device without booting Horizon OS or opening a window,
//! warming both host SPIR-V (`vulkan_<vendor>.{toc,data}`) and sharded driver
//! pipeline caches (`vulkan_pso.00.bin`..`vulkan_pso.31.bin`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use parking_lot::Mutex;
use ryujinx_common::configuration::DirtyHacks;
use ryujinx_common::utilities::utc_time::utc_now_compact_stamp;
use ryujinx_graphics_gal::{BackendRenderer as _, Capabilities};
use ryujinx_graphics_gpu::GraphicsConfig;
use ryujinx_graphics_gpu::gpu_context::GpuContext;
use ryujinx_graphics_gpu::shader::disk_cache::{
    CODEGEN_VERSION, DiskCacheHostStorage, FILE_FORMAT_VERSION_PACKED, host_codegen_caps,
    is_compatible_shared_version, validate_portable_cache_bodies,
};
use ryujinx_graphics_gpu::shader::{ShaderCache, ShaderCacheState};
use ryujinx_graphics_vulkan::{
    PrewarmDrainOutcome, VulkanRenderer, parse_vk_pipeline_cache_header,
    prune_stale_pipeline_caches,
};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::config::EmulatorConfig;
use crate::emulator::{LibraryEntry, quick_rom_title_id, scan_game_library};

/// Current schema version for `manifest.json` inside portable shader `.zip` archives.
pub const PORTABLE_MANIFEST_VERSION: u32 = 1;

/// Current schema version for `<shader_dir>/vulkan_precompile.json`.
pub const PRECOMPILE_SIDECAR_VERSION: u32 = 1;

/// Filename of the per-title driver/version fingerprint sidecar JSON.
pub const PRECOMPILE_SIDECAR_FILE: &str = "vulkan_precompile.json";

/// Honest user-facing guidance shown when one or more library titles have no
/// captured guest shaders yet.
pub const NO_CACHE_EXPLANATION: &str = "Nintendo Switch guest shaders are discovered during gameplay or imported from a portable SwitchEmu shader archive (.zip). Once captured or imported, SwitchEmu can pre-compile them offline in one click and rebuild them automatically after GPU driver updates.";

/// Number of sharded driver pipeline cache files (`vulkan_pso.00.bin`..`vulkan_pso.31.bin`).
const PSO_SHARD_COUNT: usize = 32;

/// Strict portable guest shader files included in `.zip` exports (never driver blobs).
const PORTABLE_DATA_FILES: &[&str] = &["guest.toc", "guest.data", "shared.toc", "shared.data"];

/// Strict allowlist of top-level entries accepted during `.zip` import.
const PORTABLE_ALLOWLIST: &[&str] = &[
    "guest.toc",
    "guest.data",
    "shared.toc",
    "shared.data",
    "manifest.json",
];

/// Maximum number of entries allowed inside an imported portable shader `.zip`.
const MAX_PORTABLE_ZIP_ENTRIES: usize = 16;

/// Maximum uncompressed byte length of `manifest.json`.
const MAX_PORTABLE_MANIFEST_BYTES: u64 = 64 * 1024;

/// Maximum total uncompressed bytes extracted from a portable shader `.zip` (1 GiB).
const MAX_PORTABLE_CACHE_BYTES: u64 = 1024 * 1024 * 1024;

/// Streaming copy buffer size (64 KiB) to avoid loading large shader caches into RAM.
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Returns `true` when `title_id` belongs to Switch 2 (`Ounce` / Ampere `GA10B`).
#[must_use]
pub const fn is_switch2_ampere_title(title_id: u64) -> bool {
    title_id >= 0x0400_0000_0000_0000
}

/// Host Vulkan GPU, driver, and shader-translator fingerprint used for
/// stale-cache detection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostShaderEnvironment {
    /// PCI vendor ID of the active Vulkan physical device.
    pub vendor_id: u32,
    /// PCI device ID of the active Vulkan physical device.
    pub device_id: u32,
    /// Driver-reported version from `VkPhysicalDeviceProperties::driverVersion`.
    pub driver_version: u32,
    /// Driver-defined pipeline cache UUID (`VkPhysicalDeviceProperties::pipelineCacheUUID`).
    pub pipeline_cache_uuid: [u8; 16],
    /// Human-readable Vulkan GPU device name.
    pub device_name: String,
    /// Whether `VK_EXT_graphics_pipeline_library` is active on this GPU.
    pub gpl_supported: bool,
    /// Host SPIR-V cache filename stem (e.g. `vulkan_nvidia`).
    pub host_file_stem: String,
    /// Packed host shader codegen capability bits.
    pub host_codegen_caps: u32,
    /// Active `SwitchEmu` shader translator codegen version.
    pub codegen_version: u32,
    /// Active `SwitchEmu` shader cache binary format version.
    pub shader_cache_format_version: u32,
    /// Active `SwitchEmu` release version (`CARGO_PKG_VERSION`).
    pub switchemu_version: String,
}

impl HostShaderEnvironment {
    /// Builds a host environment snapshot from an initialized [`VulkanRenderer`].
    #[must_use]
    pub fn from_renderer(renderer: &VulkanRenderer, caps: &Capabilities) -> Self {
        let fp = renderer.driver_fingerprint();
        Self {
            vendor_id: fp.vendor_id,
            device_id: fp.device_id,
            driver_version: fp.driver_version,
            pipeline_cache_uuid: fp.pipeline_cache_uuid,
            device_name: fp.device_name,
            gpl_supported: fp.gpl_supported,
            host_file_stem: DiskCacheHostStorage::get_host_file_name(caps),
            host_codegen_caps: host_codegen_caps(caps),
            codegen_version: CODEGEN_VERSION,
            shader_cache_format_version: FILE_FORMAT_VERSION_PACKED,
            switchemu_version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    /// Probes the local Vulkan GPU environment headlessly without opening a window.
    ///
    /// # Errors
    ///
    /// Returns an error if no Vulkan loader or compatible physical device is available.
    pub fn probe_vulkan() -> Result<Self> {
        let renderer = VulkanRenderer::new()
            .context("initialize headless Vulkan device to inspect GPU shader cache state")?;
        let caps = renderer.get_capabilities();
        Ok(Self::from_renderer(&renderer, &caps))
    }
}

/// Sidecar metadata atomically persisted to `<shader_dir>/vulkan_precompile.json`
/// after offline pre-compilation succeeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecompileSidecar {
    /// Sidecar schema version ([`PRECOMPILE_SIDECAR_VERSION`]).
    pub schema_version: u32,
    /// PCI vendor ID of the GPU that built the host cache.
    pub vendor_id: u32,
    /// PCI device ID of the GPU that built the host cache.
    pub device_id: u32,
    /// Vulkan driver version that built the host cache.
    pub driver_version: u32,
    /// Vulkan driver pipeline cache UUID that built the host cache.
    pub pipeline_cache_uuid: [u8; 16],
    /// Whether GPL was active when the host cache was built.
    pub gpl_supported: bool,
    /// Host SPIR-V cache filename stem (`vulkan_<vendor>`).
    pub host_file_stem: String,
    /// Packed host shader codegen capability bits.
    pub host_codegen_caps: u32,
    /// Shader translator codegen version.
    pub codegen_version: u32,
    /// Shader cache binary format version (`FILE_FORMAT_VERSION_PACKED`).
    #[serde(default = "default_format_version")]
    pub shader_cache_format_version: u32,
    /// `shared.toc` timestamp at the time pre-compilation completed.
    pub shared_timestamp: u64,
    /// Number of programs in `shared.toc` when pre-compilation completed.
    pub shared_program_count: usize,
    /// `SwitchEmu` version that wrote this sidecar.
    pub switchemu_version: String,
    /// Whether the pre-compile pass finished cleanly with zero load and driver compile errors.
    ///
    /// Written as `false` before warming starts and upgraded to `true` only after full
    /// zero-error completion so interrupted or partially failed passes resume cleanly.
    #[serde(default)]
    pub complete: bool,
}

/// Returns `true` only when an offline pre-compile pass finished cleanly with zero
/// cancellation, zero disk-cache shader load errors, and zero GPU driver compile failures.
#[must_use]
pub const fn can_certify_precompile_complete(
    drained_ok: bool,
    cancelled: bool,
    load_errors: i32,
    driver_failed: u32,
) -> bool {
    drained_ok && !cancelled && load_errors == 0 && driver_failed == 0
}

const fn default_format_version() -> u32 {
    FILE_FORMAT_VERSION_PACKED
}

/// Why a title's local Vulkan shader cache needs offline compilation or rebuilding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaleReason {
    /// Portable guest shaders exist, but local host SPIR-V is missing or incomplete.
    MissingHostSpirv,
    /// `SwitchEmu`'s shader translator codegen or cache format version changed.
    CodegenUpdated,
    /// Host GPU shader codegen capability flags changed.
    HostCapsChanged,
    /// GPU hardware or Vulkan driver version / pipeline cache UUID changed.
    DriverChanged,
    /// `SwitchEmu` version changed since the last offline pre-compile.
    EmulatorUpdated,
    /// Host SPIR-V exists, but driver pipeline cache shards have not been warmed yet.
    MissingPipelineCache,
    /// Previous offline pre-compile was cancelled or had compile errors; resume warming.
    IncompletePrecompile,
    /// User explicitly requested a forced full rebuild.
    Forced,
}

impl StaleReason {
    /// Human-readable status explanation for CLI tables and GUI Properties.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MissingHostSpirv => "Portable shaders ready — needs GPU compile",
            Self::CodegenUpdated => "Shader translator updated — rebuild recommended",
            Self::HostCapsChanged => "GPU capabilities changed — rebuild recommended",
            Self::DriverChanged => "Driver changed — rebuild recommended",
            Self::EmulatorUpdated => "SwitchEmu updated — rebuild recommended",
            Self::MissingPipelineCache => "Driver pipelines not yet warmed",
            Self::IncompletePrecompile => {
                "Previous pre-compile interrupted or incomplete — resume recommended"
            }
            Self::Forced => "Forced full rebuild",
        }
    }

    /// Compact badge label for library rows and summary pills.
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::DriverChanged => "DRIVER CHANGED",
            Self::CodegenUpdated | Self::EmulatorUpdated | Self::HostCapsChanged => {
                "REBUILD SHADERS"
            }
            Self::MissingHostSpirv | Self::MissingPipelineCache => "WARM SHADERS",
            Self::IncompletePrecompile => "RESUME WARM",
            Self::Forced => "REBUILD",
        }
    }
}

/// Classification of a single title's on-disk shader cache against the current GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheClassification {
    /// No captured or imported guest shaders exist for this title yet.
    NoCache,
    /// Host SPIR-V and driver pipeline caches match the active GPU & `SwitchEmu` version.
    UpToDate {
        /// Number of shader programs indexed in `shared.toc`.
        program_count: usize,
        /// Total size in bytes of files inside the title's shader cache directory.
        total_bytes: u64,
    },
    /// Portable guest shaders exist and should be compiled or rebuilt for this GPU.
    NeedsCompile {
        /// Number of shader programs indexed in `shared.toc`.
        program_count: usize,
        /// Total size in bytes of files inside the title's shader cache directory.
        total_bytes: u64,
        /// Specific reason compilation or rebuild is recommended.
        reason: StaleReason,
    },
}

/// A title targeted for shader cache inspection or offline pre-compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompileTarget {
    /// 64-bit Nintendo Switch / Switch 2 Title ID.
    pub title_id: u64,
    /// Display title name (or fallback hex label when outside library folders).
    pub title_name: String,
    /// Optional ROM path if discovered in the library or passed explicitly.
    pub rom_path: Option<PathBuf>,
}

/// Live progress update emitted while pre-compiling a batch of titles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompileProgress {
    /// 1-based index of the title currently being processed.
    pub game_idx: usize,
    /// Total number of titles in this batch.
    pub total_games: usize,
    /// Title ID of the game currently being processed.
    pub title_id: u64,
    /// Display name of the game currently being processed.
    pub title_name: String,
    /// Number of shaders processed/compiled in the current stage.
    pub compiled: usize,
    /// Total shaders expected for the current title.
    pub total_shaders: usize,
    /// Human-readable current stage label.
    pub stage_label: String,
}

/// Result of offline pre-compilation for a single title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TitlePrecompileOutcome {
    /// Title shaders were compiled and driver pipeline caches persisted.
    Compiled {
        /// Number of shader programs compiled or warmed.
        shaders_compiled: usize,
        /// Number of shaders reported as failed by the disk cache loader.
        errors: i32,
        /// Wall-clock milliseconds spent on this title.
        elapsed_ms: u64,
    },
    /// Title cache was already up to date for the current GPU and driver.
    UpToDate {
        /// Number of cached shader programs.
        shaders: usize,
    },
    /// Title had no captured or imported guest shaders yet.
    NoCache,
    /// Pre-compilation was cancelled before completion (partial progress saved).
    Cancelled {
        /// Number of shaders completed prior to cancellation.
        shaders_done: usize,
        /// Total shaders expected for this title.
        total_shaders: usize,
    },
    /// Pre-compilation encountered an error for this title.
    Failed {
        /// Human-readable error message.
        error: String,
    },
}

/// Aggregate summary returned when a pre-compile batch completes or cancels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompileBatchSummary {
    /// Count of titles freshly compiled or rebuilt.
    pub compiled: usize,
    /// Count of titles skipped because their cache was already up to date.
    pub up_to_date: usize,
    /// Count of titles with no captured or imported guest shaders yet.
    pub no_cache: usize,
    /// Count of titles interrupted by user cancellation.
    pub cancelled: usize,
    /// Count of titles that failed to compile.
    pub failed: usize,
    /// Total shaders compiled across all titles in the batch.
    pub total_shaders_compiled: usize,
    /// Total elapsed wall-clock milliseconds for the batch.
    pub elapsed_ms: u64,
    /// Per-title breakdown in processing order.
    pub per_title: Vec<(u64, String, TitlePrecompileOutcome)>,
}

/// Manifest JSON embedded in exported portable `SwitchEmu` shader `.zip` archives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableShaderCacheManifest {
    /// Portable manifest schema version ([`PORTABLE_MANIFEST_VERSION`]).
    pub manifest_version: u32,
    /// Canonical lowercase 16-hex Title ID.
    pub title_id: String,
    /// Optional human-readable title name.
    pub title_name: Option<String>,
    /// Binary format version from `shared.toc`.
    pub format_version: u32,
    /// Shader translator codegen version from `shared.toc`.
    pub codegen_version: u32,
    /// Number of portable shader programs in `shared.toc`.
    pub program_count: usize,
    /// `SwitchEmu` version that exported this archive.
    pub switchemu_version: String,
    /// UTC export timestamp (`YYYYMMDD_HHMMSS`).
    pub exported_at_utc: String,
}

/// Result returned after exporting a portable shader cache `.zip`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableExportReport {
    /// Output `.zip` file path written on disk.
    pub dest_path: PathBuf,
    /// Title ID exported.
    pub title_id: u64,
    /// Number of portable shader programs archived.
    pub program_count: usize,
    /// Final compressed `.zip` size in bytes.
    pub bytes_written: u64,
    /// Manifest metadata embedded inside the archive.
    pub manifest: PortableShaderCacheManifest,
}

/// Result returned after validating and atomically installing an imported
/// portable shader cache `.zip`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableImportReport {
    /// Title ID whose shader cache was installed.
    pub title_id: u64,
    /// Number of portable shader programs validated in `shared.toc`.
    pub program_count: usize,
    /// Total uncompressed bytes extracted from the `.zip`.
    pub bytes_imported: u64,
    /// Validated manifest metadata from the archive.
    pub manifest: PortableShaderCacheManifest,
}

/// Sums the byte lengths of regular files directly inside `dir`.
#[must_use]
pub fn shader_dir_total_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Returns `(program_count, total_bytes)` if a title has a valid portable guest
/// shader cache on disk, without requiring a probed Vulkan GPU environment.
#[must_use]
pub fn inspect_title_portable_stats(data_dir: &Path, title_id: u64) -> Option<(usize, u64)> {
    let shader_dir = EmulatorConfig::title_shader_cache_dir(data_dir, title_id);
    let summary = DiskCacheHostStorage::inspect_headers_for_host_stem(&shader_dir, None);
    if summary.has_guest_files
        && summary.has_shared_files
        && summary.guest_magic_valid
        && summary.shared_magic_valid
        && summary.shared_program_count > 0
    {
        Some((
            summary.shared_program_count,
            shader_dir_total_bytes(&shader_dir),
        ))
    } else {
        None
    }
}

/// Discovers all pre-compile targets across the configured game library plus any
/// standalone cached titles found under `<data_dir>/games/<tid>/cache/shader`.
#[must_use]
pub fn discover_precompile_targets(
    data_dir: &Path,
    game_dirs: &[PathBuf],
    keys_dir: Option<&Path>,
    existing_library: Option<&[LibraryEntry]>,
) -> Vec<PrecompileTarget> {
    let mut by_tid: BTreeMap<u64, PrecompileTarget> = BTreeMap::new();

    let library: std::borrow::Cow<'_, [LibraryEntry]> = existing_library.map_or_else(
        || std::borrow::Cow::Owned(scan_game_library(game_dirs, keys_dir)),
        std::borrow::Cow::Borrowed,
    );

    for entry in library.iter() {
        if entry.meta.title_id == 0 {
            continue;
        }
        by_tid
            .entry(entry.meta.title_id)
            .or_insert_with(|| PrecompileTarget {
                title_id: entry.meta.title_id,
                title_name: entry.meta.name.clone(),
                rom_path: Some(entry.path.clone()),
            });
    }

    // Also include titles cached via `Open ROM...` outside configured `game_dirs`.
    let games_root = data_dir.join("games");
    if let Ok(entries) = fs::read_dir(&games_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.len() != 16 {
                continue;
            }
            let Ok(tid) = u64::from_str_radix(&name, 16) else {
                continue;
            };
            if by_tid.contains_key(&tid) {
                continue;
            }
            let shared_toc =
                EmulatorConfig::title_shader_cache_dir(data_dir, tid).join("shared.toc");
            if shared_toc.is_file() {
                by_tid.insert(
                    tid,
                    PrecompileTarget {
                        title_id: tid,
                        title_name: format!("Title {tid:016x}"),
                        rom_path: None,
                    },
                );
            }
        }
    }

    let mut targets: Vec<PrecompileTarget> = by_tid.into_values().collect();
    targets.sort_by(|a, b| {
        a.title_name
            .to_ascii_lowercase()
            .cmp(&b.title_name.to_ascii_lowercase())
            .then_with(|| a.title_id.cmp(&b.title_id))
    });
    targets
}

/// Resolves a single CLI target specification (either a 16-hex Title ID with
/// optional `0x` prefix or an existing Switch ROM file path).
///
/// # Errors
///
/// Returns an error if `spec` is neither a valid 16-hex Title ID nor a readable ROM.
pub fn resolve_single_target(
    spec: &str,
    config: &EmulatorConfig,
    data_dir: &Path,
    cli_keys: Option<&Path>,
) -> Result<PrecompileTarget> {
    let trimmed = spec.trim();
    let hex_part = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex_part.len() == 16 {
        if let Ok(title_id) = u64::from_str_radix(hex_part, 16) {
            let keys_dir = config.resolve_keys_dir(data_dir, cli_keys);
            let library = scan_game_library(&config.game_dirs, keys_dir.as_deref());
            if let Some(found) = library.into_iter().find(|e| e.meta.title_id == title_id) {
                return Ok(PrecompileTarget {
                    title_id,
                    title_name: found.meta.name,
                    rom_path: Some(found.path),
                });
            }
            return Ok(PrecompileTarget {
                title_id,
                title_name: format!("{title_id:016x}"),
                rom_path: None,
            });
        }
    }

    let path = Path::new(trimmed);
    if path.is_file() {
        let keys_dir = config.resolve_keys_dir(data_dir, cli_keys);
        let title_id = quick_rom_title_id(path, keys_dir.as_deref())
            .with_context(|| format!("read Title ID from ROM {}", path.display()))?;
        let title_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map_or_else(|| format!("{title_id:016x}"), str::to_owned);
        return Ok(PrecompileTarget {
            title_id,
            title_name,
            rom_path: Some(path.to_path_buf()),
        });
    }

    bail!(
        "target '{spec}' must be a 16-hex Title ID (e.g. 01006a800016e000) or an existing Switch ROM file path"
    )
}

/// Collects present non-empty Vulkan driver pipeline cache shard paths in `shader_dir`.
fn existing_pso_files(shader_dir: &Path) -> Vec<PathBuf> {
    let mut shards = Vec::new();
    for idx in 0..PSO_SHARD_COUNT {
        let p = shader_dir.join(format!("vulkan_pso.{idx:02}.bin"));
        if fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() > 0) {
            shards.push(p);
        }
    }
    let base = shader_dir.join("vulkan_pso.base.bin");
    if fs::metadata(&base).is_ok_and(|m| m.is_file() && m.len() > 0) {
        shards.push(base);
    }
    if shards.is_empty() {
        let legacy = shader_dir.join("vulkan_pso.bin");
        if fs::metadata(&legacy).is_ok_and(|m| m.is_file() && m.len() > 0) {
            shards.push(legacy);
        }
    }
    shards
}

/// Reads and validates the first 32 bytes (`VkPipelineCacheHeaderVersionOne`) of a PSO file.
fn pso_file_matches_env(path: &Path, env: &HostShaderEnvironment) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut raw = [0u8; 32];
    if file.read_exact(&mut raw).is_err() {
        return false;
    }
    parse_vk_pipeline_cache_header(&raw).is_some_and(|hdr| {
        hdr.vendor_id == env.vendor_id
            && hdr.device_id == env.device_id
            && hdr.pipeline_cache_uuid == env.pipeline_cache_uuid
    })
}

/// Reads `<shader_dir>/vulkan_precompile.json` if present and valid JSON.
fn read_sidecar(shader_dir: &Path) -> Option<PrecompileSidecar> {
    let raw = fs::read(shader_dir.join(PRECOMPILE_SIDECAR_FILE)).ok()?;
    serde_json::from_slice(&raw).ok()
}

/// Atomically writes `<shader_dir>/vulkan_precompile.json`.
fn write_sidecar(shader_dir: &Path, sidecar: &PrecompileSidecar) -> Result<()> {
    fs::create_dir_all(shader_dir)?;
    let path = shader_dir.join(PRECOMPILE_SIDECAR_FILE);
    let tmp = shader_dir.join(format!(
        "{PRECOMPILE_SIDECAR_FILE}.{}.tmp",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(sidecar).context("serialize precompile sidecar JSON")?;
    fs::write(&tmp, bytes).with_context(|| format!("write temp sidecar {}", tmp.display()))?;
    if let Err(err) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("install sidecar {}", path.display()));
    }
    Ok(())
}

/// Inspects a title's on-disk shader cache purely via TOC/PSO headers and
/// sidecar metadata (zero decompression, zero GPU work) and classifies whether
/// it is missing, up to date, or stale for `env`.
#[must_use]
pub fn classify_title_cache(
    data_dir: &Path,
    title_id: u64,
    env: &HostShaderEnvironment,
    force: bool,
) -> CacheClassification {
    let shader_dir = EmulatorConfig::title_shader_cache_dir(data_dir, title_id);
    let summary =
        DiskCacheHostStorage::inspect_headers_for_host_stem(&shader_dir, Some(&env.host_file_stem));
    if !summary.has_guest_files
        || !summary.has_shared_files
        || !summary.guest_magic_valid
        || !summary.shared_magic_valid
        || summary.shared_program_count == 0
    {
        return CacheClassification::NoCache;
    }

    let program_count = summary.shared_program_count;
    let total_bytes = shader_dir_total_bytes(&shader_dir);

    if force {
        return CacheClassification::NeedsCompile {
            program_count,
            total_bytes,
            reason: StaleReason::Forced,
        };
    }

    if summary.shared_format_version != env.shader_cache_format_version
        || summary.shared_codegen_version != env.codegen_version
    {
        return CacheClassification::NeedsCompile {
            program_count,
            total_bytes,
            reason: StaleReason::CodegenUpdated,
        };
    }

    let expected_format = env.shader_cache_format_version;
    let host_header_valid = summary.host_files_present
        && summary.host_magic_valid
        && summary.host_format_version == expected_format;
    if !host_header_valid
        || summary.host_timestamp < summary.shared_timestamp
        || summary.host_entry_count < program_count
    {
        return CacheClassification::NeedsCompile {
            program_count,
            total_bytes,
            reason: StaleReason::MissingHostSpirv,
        };
    }

    if summary.host_codegen_caps != env.host_codegen_caps {
        return CacheClassification::NeedsCompile {
            program_count,
            total_bytes,
            reason: StaleReason::HostCapsChanged,
        };
    }

    // Validate binary Vulkan pipeline cache headers directly so stale caches
    // created during gameplay (before any sidecar existed) are caught accurately.
    let pso_files = existing_pso_files(&shader_dir);
    for pso in &pso_files {
        if !pso_file_matches_env(pso, env) {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::DriverChanged,
            };
        }
    }

    let sidecar = read_sidecar(&shader_dir);
    if let Some(ref sc) = sidecar {
        if sc.vendor_id != env.vendor_id
            || sc.device_id != env.device_id
            || sc.driver_version != env.driver_version
            || sc.pipeline_cache_uuid != env.pipeline_cache_uuid
        {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::DriverChanged,
            };
        }
        if sc.codegen_version != env.codegen_version
            || sc.shader_cache_format_version != env.shader_cache_format_version
        {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::CodegenUpdated,
            };
        }
        if sc.host_codegen_caps != env.host_codegen_caps || sc.host_file_stem != env.host_file_stem
        {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::HostCapsChanged,
            };
        }
        if !sc.switchemu_version.is_empty() && sc.switchemu_version != env.switchemu_version {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::EmulatorUpdated,
            };
        }
        if !sc.complete {
            return CacheClassification::NeedsCompile {
                program_count,
                total_bytes,
                reason: StaleReason::IncompletePrecompile,
            };
        }
    }

    if pso_files.is_empty() {
        let non_gpl_sidecar_matches = sidecar.as_ref().is_some_and(|sc| {
            sc.complete
                && sc.shared_program_count == program_count
                && sc.shared_timestamp == summary.shared_timestamp
        });
        if non_gpl_sidecar_matches {
            return CacheClassification::UpToDate {
                program_count,
                total_bytes,
            };
        }
        return CacheClassification::NeedsCompile {
            program_count,
            total_bytes,
            reason: StaleReason::MissingPipelineCache,
        };
    }

    CacheClassification::UpToDate {
        program_count,
        total_bytes,
    }
}

/// Removes ONLY stale local host SPIR-V / driver PSO outputs before rebuilding,
/// strictly preserving portable guest files (`guest.{toc,data}`, `shared.{toc,data}`).
fn clean_stale_local_outputs(shader_dir: &Path, env: &HostShaderEnvironment, reason: StaleReason) {
    let remove_host_spirv = matches!(
        reason,
        StaleReason::Forced | StaleReason::CodegenUpdated | StaleReason::HostCapsChanged
    );
    let remove_pso_shards = matches!(reason, StaleReason::Forced | StaleReason::DriverChanged);

    if remove_host_spirv {
        let _ = fs::remove_file(shader_dir.join(format!("{}.toc", env.host_file_stem)));
        let _ = fs::remove_file(shader_dir.join(format!("{}.data", env.host_file_stem)));
    }
    if remove_pso_shards {
        for idx in 0..PSO_SHARD_COUNT {
            let _ = fs::remove_file(shader_dir.join(format!("vulkan_pso.{idx:02}.bin")));
        }
        let _ = fs::remove_file(shader_dir.join("vulkan_pso.base.bin"));
        let _ = fs::remove_file(shader_dir.join("vulkan_pso.bin"));
        let _ = fs::remove_file(shader_dir.join("vulkan_pso.ver"));
    }
    if !matches!(reason, StaleReason::IncompletePrecompile) {
        let _ = fs::remove_file(shader_dir.join(PRECOMPILE_SIDECAR_FILE));
    }
}

/// Pre-compiles Vulkan host SPIR-V and driver PSO caches offline for `targets`
/// on a single shared headless [`VulkanRenderer`], emitting live progress and
/// supporting clean cancellation between and during titles.
///
/// # Errors
///
/// Returns an error if the headless Vulkan device cannot be initialized.
#[allow(clippy::too_many_lines)]
pub fn precompile_titles<F>(
    data_dir: &Path,
    global_config: &EmulatorConfig,
    targets: &[PrecompileTarget],
    force: bool,
    cancel: &Arc<AtomicBool>,
    on_progress: F,
) -> Result<PrecompileBatchSummary>
where
    F: FnMut(PrecompileProgress) + Send + 'static,
{
    let batch_start = Instant::now();
    let total_games = targets.len();
    let mut summary = PrecompileBatchSummary {
        compiled: 0,
        up_to_date: 0,
        no_cache: 0,
        cancelled: 0,
        failed: 0,
        total_shaders_compiled: 0,
        elapsed_ms: 0,
        per_title: Vec::with_capacity(total_games),
    };

    if total_games == 0 || cancel.load(Ordering::Acquire) {
        if cancel.load(Ordering::Acquire) {
            for target in targets {
                summary.cancelled += 1;
                summary.per_title.push((
                    target.title_id,
                    target.title_name.clone(),
                    TitlePrecompileOutcome::Cancelled {
                        shaders_done: 0,
                        total_shaders: 0,
                    },
                ));
            }
        }
        summary.elapsed_ms = u64::try_from(batch_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        return Ok(summary);
    }

    let renderer = Arc::new(
        VulkanRenderer::new().context("initialize headless Vulkan renderer for pre-compilation")?,
    );
    let caps = renderer.get_capabilities();
    let env = HostShaderEnvironment::from_renderer(&renderer, &caps);
    let callback = Arc::new(Mutex::new(on_progress));
    let mut device_wedged = false;

    for (idx, target) in targets.iter().enumerate() {
        let game_idx = idx + 1;
        let classification = classify_title_cache(data_dir, target.title_id, &env, force);

        match classification {
            CacheClassification::NoCache => {
                summary.no_cache += 1;
                summary.per_title.push((
                    target.title_id,
                    target.title_name.clone(),
                    TitlePrecompileOutcome::NoCache,
                ));
            }
            CacheClassification::UpToDate { program_count, .. } => {
                summary.up_to_date += 1;
                summary.per_title.push((
                    target.title_id,
                    target.title_name.clone(),
                    TitlePrecompileOutcome::UpToDate {
                        shaders: program_count,
                    },
                ));
            }
            CacheClassification::NeedsCompile {
                program_count,
                reason,
                ..
            } => {
                if device_wedged || cancel.load(Ordering::Acquire) {
                    summary.cancelled += 1;
                    summary.per_title.push((
                        target.title_id,
                        target.title_name.clone(),
                        TitlePrecompileOutcome::Cancelled {
                            shaders_done: 0,
                            total_shaders: program_count,
                        },
                    ));
                    continue;
                }

                let title_start = Instant::now();
                let shader_dir = EmulatorConfig::title_shader_cache_dir(data_dir, target.title_id);
                let eff = global_config.effective_for_title(data_dir, target.title_id);

                renderer.set_skip_draw_while_compiling(false);
                renderer.set_async_pipeline_compile(
                    renderer.graphics_pipeline_library_supported()
                        || eff.enable_async_shader_compile,
                );

                clean_stale_local_outputs(&shader_dir, &env, reason);

                // Persist an explicit `complete: false` marker BEFORE warming starts so
                // cancellation or partial driver failures never look `UpToDate` later.
                let initial_hdr = DiskCacheHostStorage::inspect_headers_for_host_stem(
                    &shader_dir,
                    Some(&env.host_file_stem),
                );
                let in_progress_sidecar = PrecompileSidecar {
                    schema_version: PRECOMPILE_SIDECAR_VERSION,
                    vendor_id: env.vendor_id,
                    device_id: env.device_id,
                    driver_version: env.driver_version,
                    pipeline_cache_uuid: env.pipeline_cache_uuid,
                    gpl_supported: env.gpl_supported,
                    host_file_stem: env.host_file_stem.clone(),
                    host_codegen_caps: env.host_codegen_caps,
                    codegen_version: env.codegen_version,
                    shader_cache_format_version: env.shader_cache_format_version,
                    shared_timestamp: initial_hdr.shared_timestamp,
                    shared_program_count: initial_hdr.shared_program_count.max(program_count),
                    switchemu_version: env.switchemu_version.clone(),
                    complete: false,
                };
                if let Err(err) = write_sidecar(&shader_dir, &in_progress_sidecar) {
                    summary.failed += 1;
                    summary.per_title.push((
                        target.title_id,
                        target.title_name.clone(),
                        TitlePrecompileOutcome::Failed {
                            error: format!(
                                "failed to write in-progress precompile marker: {err:#}"
                            ),
                        },
                    ));
                    continue;
                }

                let pso_path = shader_dir.join("vulkan_pso.bin");
                prune_stale_pipeline_caches(&pso_path, CODEGEN_VERSION);
                renderer.set_pipeline_cache_path(pso_path);

                let gpu_cfg = GraphicsConfig {
                    enable_shader_cache: true,
                    enable_async_shader_compile: renderer.graphics_pipeline_library_supported()
                        || eff.enable_async_shader_compile,
                    skip_draw_while_compiling: false,
                    enable_texture_recompression: eff.enable_texture_recompression,
                    enable_macro_hle: eff.enable_macro_hle,
                    vram_usage_mode: eff.vram_usage_mode.to_gpu(),
                    aspect_ratio: eff.aspect_ratio,
                    cache_dir: Some(data_dir.to_path_buf()),
                    title_id: Some(format!("{:016x}", target.title_id)),
                    enable_spirv_compilation_on_vulkan: true,
                    ..GraphicsConfig::default()
                };

                let gpu_ctx = Arc::new(GpuContext::from_shared_renderer(
                    Arc::clone(&renderer),
                    gpu_cfg,
                    DirtyHacks::default(),
                ));
                gpu_ctx.set_gpu_thread();
                gpu_ctx.set_ampere_mode(is_switch2_ampere_title(target.title_id));

                let mut shader_cache =
                    ShaderCache::new(Arc::clone(&gpu_ctx), Arc::clone(&renderer));
                {
                    let cb = Arc::clone(&callback);
                    let title_id = target.title_id;
                    let title_name = target.title_name.clone();
                    shader_cache.set_state_change_callback(Arc::new(
                        move |state, current, total| {
                            let stage_label = match state {
                                ShaderCacheState::Start => "Loading portable shader cache...",
                                ShaderCacheState::Loading => "Translating & validating SPIR-V...",
                                ShaderCacheState::Packaging => "Writing host SPIR-V cache...",
                                ShaderCacheState::Loaded => "Warming GPU driver pipelines...",
                            };
                            let compiled = usize::try_from(current).unwrap_or(0);
                            let total_shaders =
                                usize::try_from(total).unwrap_or(0).max(program_count);
                            (cb.lock())(PrecompileProgress {
                                game_idx,
                                total_games,
                                title_id,
                                title_name: title_name.clone(),
                                compiled,
                                total_shaders,
                                stage_label: stage_label.to_owned(),
                            });
                        },
                    ));
                }

                (callback.lock())(PrecompileProgress {
                    game_idx,
                    total_games,
                    title_id: target.title_id,
                    title_name: target.title_name.clone(),
                    compiled: 0,
                    total_shaders: program_count,
                    stage_label: format!("Preparing ({})...", reason.label()),
                });

                shader_cache.initialize(Arc::clone(cancel));
                shader_cache.wait_background_prewarm_enqueue(cancel);

                // Keep `shader_cache` alive while draining compute & graphics prewarmers
                // so `VulkanProgram::drop` does not evict queued pipelines prematurely.
                let mut last_done = 0usize;
                let drain_outcome = renderer.drain_prewarm(cancel, |p| {
                    let done = p.compute_done + p.graphics_done;
                    last_done = done;
                    let total = (done + p.compute_pending + p.graphics_pending).max(program_count);
                    (callback.lock())(PrecompileProgress {
                        game_idx,
                        total_games,
                        title_id: target.title_id,
                        title_name: target.title_name.clone(),
                        compiled: done,
                        total_shaders: total,
                        stage_label: format!(
                            "Warming GPU pipelines (compute: {}/{}, graphics: {}/{})",
                            p.compute_done,
                            p.compute_done + p.compute_pending,
                            p.graphics_done,
                            p.graphics_done + p.graphics_pending,
                        ),
                    });
                });

                let (drained_ok, stop_timed_out, final_progress) = match drain_outcome {
                    PrewarmDrainOutcome::Completed(p) => (true, false, p),
                    PrewarmDrainOutcome::CancelledClean(p) => (false, false, p),
                    PrewarmDrainOutcome::CancelledTimedOut(p) => (false, true, p),
                };

                (callback.lock())(PrecompileProgress {
                    game_idx,
                    total_games,
                    title_id: target.title_id,
                    title_name: target.title_name.clone(),
                    compiled: if drained_ok { program_count } else { last_done },
                    total_shaders: program_count,
                    stage_label: "Saving GPU driver pipeline cache...".to_owned(),
                });

                // Persist even partial progress on cancel so resuming later is much faster;
                // bound the shard wait if a worker timed out inside a slow driver compile.
                if stop_timed_out {
                    renderer.save_pipeline_cache_bounded(Duration::from_secs(1));
                } else {
                    renderer.save_pipeline_cache_all();
                }
                let load_errors = shader_cache.last_load_error_count();

                // Drop per-title shader cache & GPU context before resetting the shared device.
                drop(shader_cache);
                drop(gpu_ctx);
                if stop_timed_out {
                    // Never acquire `Shard::in_use` write locks while a worker is still stuck
                    // inside the driver; abandon reusing this headless device cleanly.
                    device_wedged = true;
                } else if !renderer.reset_for_next_title() {
                    device_wedged = true;
                }

                let was_cancelled = cancel.load(Ordering::Acquire);
                if !drained_ok || was_cancelled {
                    summary.cancelled += 1;
                    summary.per_title.push((
                        target.title_id,
                        target.title_name.clone(),
                        TitlePrecompileOutcome::Cancelled {
                            shaders_done: last_done,
                            total_shaders: program_count,
                        },
                    ));
                    continue;
                }

                if !can_certify_precompile_complete(
                    drained_ok,
                    was_cancelled,
                    load_errors,
                    final_progress.failed,
                ) {
                    summary.failed += 1;
                    summary.per_title.push((
                        target.title_id,
                        target.title_name.clone(),
                        TitlePrecompileOutcome::Failed {
                            error: format!(
                                "pre-compilation incomplete: {load_errors} shader load error(s), {} GPU driver compile failure(s)",
                                final_progress.failed
                            ),
                        },
                    ));
                    continue;
                }

                let refreshed = DiskCacheHostStorage::inspect_headers_for_host_stem(
                    &shader_dir,
                    Some(&env.host_file_stem),
                );
                let sidecar = PrecompileSidecar {
                    schema_version: PRECOMPILE_SIDECAR_VERSION,
                    vendor_id: env.vendor_id,
                    device_id: env.device_id,
                    driver_version: env.driver_version,
                    pipeline_cache_uuid: env.pipeline_cache_uuid,
                    gpl_supported: env.gpl_supported,
                    host_file_stem: env.host_file_stem.clone(),
                    host_codegen_caps: env.host_codegen_caps,
                    codegen_version: env.codegen_version,
                    shader_cache_format_version: env.shader_cache_format_version,
                    shared_timestamp: refreshed.shared_timestamp,
                    shared_program_count: refreshed.shared_program_count.max(program_count),
                    switchemu_version: env.switchemu_version.clone(),
                    complete: true,
                };
                if let Err(err) = write_sidecar(&shader_dir, &sidecar) {
                    summary.failed += 1;
                    summary.per_title.push((
                        target.title_id,
                        target.title_name.clone(),
                        TitlePrecompileOutcome::Failed {
                            error: format!("failed to write precompile metadata: {err:#}"),
                        },
                    ));
                    continue;
                }

                let elapsed_ms =
                    u64::try_from(title_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                let shaders_compiled = refreshed.shared_program_count.max(program_count);
                summary.compiled += 1;
                summary.total_shaders_compiled = summary
                    .total_shaders_compiled
                    .saturating_add(shaders_compiled);
                summary.per_title.push((
                    target.title_id,
                    target.title_name.clone(),
                    TitlePrecompileOutcome::Compiled {
                        shaders_compiled,
                        errors: load_errors,
                        elapsed_ms,
                    },
                ));
            }
        }
    }

    summary.elapsed_ms = u64::try_from(batch_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(summary)
}

// ===========================================================================
// Part 2 — Portable Shader Cache Export / Import (.zip)
// ===========================================================================

/// Exports a title's portable guest shader cache (`guest.{toc,data}`,
/// `shared.{toc,data}`, and `manifest.json`) to `dest_zip` atomically.
///
/// Strictly excludes GPU/driver-specific binary blobs (`vulkan_*`, `opengl_*`,
/// `vulkan_pso*`), saves, and keys.
///
/// # Errors
///
/// Returns an error if the title has no valid portable guest shader cache or if
/// archive creation / atomic rename fails.
pub fn export_portable_shader_cache(
    data_dir: &Path,
    title_id: u64,
    title_name: Option<&str>,
    dest_zip: &Path,
) -> Result<PortableExportReport> {
    let shader_dir = EmulatorConfig::title_shader_cache_dir(data_dir, title_id);
    let summary = DiskCacheHostStorage::inspect_headers_for_host_stem(&shader_dir, None);
    if !summary.has_guest_files
        || !summary.has_shared_files
        || !summary.guest_magic_valid
        || !summary.shared_magic_valid
        || summary.shared_program_count == 0
    {
        bail!(
            "no portable shader cache found for {title_id:016x} — play the game first or import a SwitchEmu portable shader archive"
        );
    }

    if let Some(parent) = dest_zip.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create export directory {}", parent.display()))?;
        }
    }

    let manifest = PortableShaderCacheManifest {
        manifest_version: PORTABLE_MANIFEST_VERSION,
        title_id: format!("{title_id:016x}"),
        title_name: title_name.map(str::to_owned),
        format_version: summary.shared_format_version,
        codegen_version: summary.shared_codegen_version,
        program_count: summary.shared_program_count,
        switchemu_version: env!("CARGO_PKG_VERSION").to_owned(),
        exported_at_utc: utc_now_compact_stamp(),
    };
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest).context("serialize portable shader manifest")?;

    let tmp_name = format!(
        "{}.{}.tmp",
        dest_zip
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("shader_cache.zip"),
        std::process::id()
    );
    let tmp_dest = dest_zip.with_file_name(tmp_name);

    let write_result = (|| -> Result<()> {
        let out_file = File::create(&tmp_dest)
            .with_context(|| format!("create temporary export archive {}", tmp_dest.display()))?;
        let mut zip = ZipWriter::new(out_file);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        zip.start_file("manifest.json", opts)
            .context("start manifest.json in ZIP")?;
        zip.write_all(&manifest_bytes)
            .context("write manifest.json to ZIP")?;

        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        for &filename in PORTABLE_DATA_FILES {
            let src_path = shader_dir.join(filename);
            let mut src = File::open(&src_path)
                .with_context(|| format!("open portable cache file {}", src_path.display()))?;
            zip.start_file(filename, opts)
                .with_context(|| format!("start '{filename}' in ZIP"))?;
            stream_copy(&mut src, &mut zip, &mut buf)
                .with_context(|| format!("stream '{filename}' into ZIP"))?;
        }
        zip.finish().context("finalize portable shader cache ZIP")?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_dest);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_dest, dest_zip) {
        let _ = fs::remove_file(&tmp_dest);
        return Err(err).with_context(|| format!("install export archive {}", dest_zip.display()));
    }

    let bytes_written = fs::metadata(dest_zip).map_or(0, |m| m.len());
    Ok(PortableExportReport {
        dest_path: dest_zip.to_path_buf(),
        title_id,
        program_count: summary.shared_program_count,
        bytes_written,
        manifest,
    })
}

/// Validates and atomically installs a portable `SwitchEmu` shader cache `.zip`
/// for `title_id`, replacing any existing cache and clearing stale local host
/// SPIR-V / driver PSO files so the local GPU warms fresh pipelines.
///
/// Rejects Zip-Slip path traversal, absolute paths, drive prefixes, nested
/// paths, symlinks, non-allowlisted files, duplicate entries, oversized
/// payloads (zip bombs), mismatched Title IDs, and corrupt TOC headers without
/// modifying the existing cache on failure.
///
/// # Errors
///
/// Returns an error if the archive fails security/integrity validation or I/O.
pub fn import_portable_shader_cache(
    data_dir: &Path,
    title_id: u64,
    src_zip: &Path,
) -> Result<PortableImportReport> {
    import_portable_shader_cache_with_cap(data_dir, title_id, src_zip, MAX_PORTABLE_CACHE_BYTES)
}

/// RAII drop guard that cleans up a temporary staging directory on error exits.
struct TempDirGuard(Option<PathBuf>);

impl TempDirGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(ref path) = self.0 {
            let _ = fs::remove_dir_all(path);
        }
    }
}

/// Validates that a ZIP entry name is strictly a safe top-level allowlisted filename.
fn validate_portable_entry_name(raw_name: &str, enclosed: Option<&Path>) -> Result<&'static str> {
    if raw_name.is_empty() || raw_name.contains('\0') {
        bail!("portable shader archive contains an empty or NUL-containing entry name");
    }
    if raw_name.starts_with('/') || raw_name.starts_with('\\') {
        bail!("portable shader archive entry '{raw_name}' uses a disallowed absolute path");
    }
    if raw_name.len() >= 2
        && raw_name.as_bytes()[0].is_ascii_alphabetic()
        && raw_name.as_bytes()[1] == b':'
    {
        bail!("portable shader archive entry '{raw_name}' uses a disallowed drive prefix");
    }
    if raw_name.contains("..") || raw_name.contains('/') || raw_name.contains('\\') {
        bail!(
            "portable shader archive entry '{raw_name}' must be a top-level filename without path separators or traversal"
        );
    }
    let Some(enclosed_path) = enclosed else {
        bail!("portable shader archive entry '{raw_name}' failed enclosed path validation");
    };
    if enclosed_path != Path::new(raw_name) {
        bail!("portable shader archive entry '{raw_name}' resolved to an unexpected path");
    }
    PORTABLE_ALLOWLIST
        .iter()
        .copied()
        .find(|&allowed| allowed == raw_name)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "portable shader archive contains disallowed file '{raw_name}' (only SwitchEmu portable guest shader files and manifest.json are allowed)"
            )
        })
}

fn import_portable_shader_cache_with_cap(
    data_dir: &Path,
    title_id: u64,
    src_zip: &Path,
    max_total_bytes: u64,
) -> Result<PortableImportReport> {
    let file = File::open(src_zip)
        .with_context(|| format!("open portable shader cache archive {}", src_zip.display()))?;
    let mut archive = ZipArchive::new(file)
        .with_context(|| format!("parse portable shader cache ZIP {}", src_zip.display()))?;

    if archive.has_duplicate_names() {
        bail!("portable shader archive contains duplicate entry names in its central directory");
    }

    if archive.len() > MAX_PORTABLE_ZIP_ENTRIES {
        bail!(
            "portable shader archive contains {} entries (maximum allowed is {MAX_PORTABLE_ZIP_ENTRIES})",
            archive.len()
        );
    }

    let cache_parent = data_dir.join(format!("games/{title_id:016x}/cache"));
    fs::create_dir_all(&cache_parent)
        .with_context(|| format!("create cache directory {}", cache_parent.display()))?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let stage_dir = cache_parent.join(format!(
        ".shader_import_stage_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&stage_dir)
        .with_context(|| format!("create staging dir {}", stage_dir.display()))?;
    let mut stage_guard = TempDirGuard(Some(stage_dir.clone()));

    let mut seen: HashSet<&'static str> = HashSet::with_capacity(PORTABLE_ALLOWLIST.len());
    let mut total_bytes = 0u64;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .with_context(|| format!("read ZIP entry #{idx}"))?;
        let raw_name = entry
            .name()
            .map_or_else(|_| format!("#{idx}"), std::borrow::Cow::into_owned);

        if entry.is_symlink() {
            bail!("portable shader archive contains disallowed symlink entry '{raw_name}'");
        }
        if entry.is_dir() {
            bail!("portable shader archive contains disallowed directory entry '{raw_name}'");
        }

        let enclosed = entry.enclosed_name();
        let canonical = validate_portable_entry_name(&raw_name, enclosed.as_deref())?;
        if !seen.insert(canonical) {
            bail!("portable shader archive contains duplicate entry '{canonical}'");
        }

        let remaining = max_total_bytes.saturating_sub(total_bytes);
        let entry_cap = if canonical == "manifest.json" {
            remaining.min(MAX_PORTABLE_MANIFEST_BYTES)
        } else {
            remaining
        };
        if entry.size() > entry_cap {
            bail!(
                "portable shader archive entry '{canonical}' exceeds safety size cap ({entry_cap} bytes)"
            );
        }

        let out_path = stage_dir.join(canonical);
        let mut out_file = File::create(&out_path)
            .with_context(|| format!("create staged file {}", out_path.display()))?;
        let written = copy_bounded(&mut entry, &mut out_file, entry_cap, max_total_bytes)?;
        total_bytes = total_bytes.saturating_add(written);
    }

    for &required in PORTABLE_ALLOWLIST {
        if !seen.contains(required) {
            bail!("portable shader archive is missing required file '{required}'");
        }
    }

    let manifest_raw = fs::read(stage_dir.join("manifest.json"))
        .context("read staged portable shader manifest.json")?;
    let manifest: PortableShaderCacheManifest =
        serde_json::from_slice(&manifest_raw).context("parse portable shader manifest.json")?;
    if manifest.manifest_version != PORTABLE_MANIFEST_VERSION {
        bail!(
            "unsupported portable shader manifest version {} (expected {PORTABLE_MANIFEST_VERSION})",
            manifest.manifest_version
        );
    }
    let expected_tid = format!("{title_id:016x}");
    if !manifest.title_id.eq_ignore_ascii_case(&expected_tid) {
        bail!(
            "portable shader archive is for Title ID '{}' (expected '{expected_tid}')",
            manifest.title_id
        );
    }
    if !is_compatible_shared_version(manifest.format_version) {
        bail!(
            "portable shader archive format version {:#x} is incompatible with this version of SwitchEmu",
            manifest.format_version
        );
    }

    let staged_summary = DiskCacheHostStorage::inspect_headers_for_host_stem(&stage_dir, None);
    if !staged_summary.has_guest_files
        || !staged_summary.has_shared_files
        || !staged_summary.guest_magic_valid
        || !staged_summary.shared_magic_valid
        || staged_summary.shared_program_count == 0
        || !is_compatible_shared_version(staged_summary.shared_format_version)
    {
        bail!("portable shader archive contains corrupt or incompatible TOC headers");
    }

    // Strictly validate every guest & shared TOC entry and decompressed body
    // (offsets, allocation caps, compression streams, bools, enum discriminants)
    // BEFORE touching the live cache directory.
    let validated_programs = validate_portable_cache_bodies(&stage_dir).map_err(|err| {
        anyhow::anyhow!(
            "portable shader archive failed strict body validation before install: {err:?}"
        )
    })?;
    if validated_programs != staged_summary.shared_program_count {
        bail!(
            "portable shader archive entry count mismatch after body validation ({validated_programs} vs {})",
            staged_summary.shared_program_count
        );
    }

    // Keep the live shader cache directory clean (only canonical cache files).
    let _ = fs::remove_file(stage_dir.join("manifest.json"));

    let live_dir = EmulatorConfig::title_shader_cache_dir(data_dir, title_id);
    let backup_dir = cache_parent.join(format!(
        ".shader_import_bak_{}_{}",
        std::process::id(),
        nanos
    ));
    let had_live = live_dir.exists();
    if had_live {
        fs::rename(&live_dir, &backup_dir).with_context(|| {
            format!(
                "move existing shader cache {} aside before atomic swap",
                live_dir.display()
            )
        })?;
    }

    if let Err(err) = fs::rename(&stage_dir, &live_dir) {
        if had_live {
            let _ = fs::rename(&backup_dir, &live_dir);
        }
        return Err(err).with_context(|| {
            format!(
                "atomically install imported shader cache into {}",
                live_dir.display()
            )
        });
    }

    // Swap succeeded — disarm staging cleanup guard and remove backup (including stale host files).
    stage_guard.disarm();
    if had_live {
        let _ = fs::remove_dir_all(&backup_dir);
    }

    Ok(PortableImportReport {
        title_id,
        program_count: staged_summary.shared_program_count,
        bytes_imported: total_bytes,
        manifest,
    })
}

fn stream_copy<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    buf: &mut [u8],
) -> io::Result<u64> {
    let mut total = 0u64;
    loop {
        let n = reader.read(buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        total = total.saturating_add(n as u64);
    }
    Ok(total)
}

fn copy_bounded<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    max_entry_bytes: u64,
    total_cap_bytes: u64,
) -> Result<u64> {
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut copied = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        copied = copied.saturating_add(n as u64);
        if copied > max_entry_bytes {
            bail!("extracted portable shader cache exceeded safety cap ({total_cap_bytes} bytes)");
        }
        writer.write_all(&buf[..n])?;
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_hle::application::TitleMetadata;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "switchemu_precompile_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    fn sample_env() -> HostShaderEnvironment {
        HostShaderEnvironment {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 0x8a00_0000,
            pipeline_cache_uuid: [
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
                0xff, 0x01,
            ],
            device_name: "NVIDIA GeForce RTX 4090".to_owned(),
            gpl_supported: true,
            host_file_stem: "vulkan_nvidia".to_owned(),
            host_codegen_caps: 0x07,
            codegen_version: CODEGEN_VERSION,
            shader_cache_format_version: FILE_FORMAT_VERSION_PACKED,
            switchemu_version: "0.5.0".to_owned(),
        }
    }

    fn write_toc(
        path: &Path,
        magic: [u8; 4],
        format_version: u32,
        codegen_version: u32,
        timestamp: u64,
        entry_bytes: usize,
    ) {
        let mut buf = Vec::with_capacity(32 + entry_bytes);
        buf.extend_from_slice(&magic);
        buf.extend_from_slice(&format_version.to_le_bytes());
        buf.extend_from_slice(&codegen_version.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&timestamp.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.resize(32 + entry_bytes, 0xAB);
        fs::write(path, buf).expect("write toc");
    }

    fn write_pso_header(path: &Path, env: &HostShaderEnvironment) {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(&32u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&env.vendor_id.to_le_bytes());
        buf.extend_from_slice(&env.device_id.to_le_bytes());
        buf.extend_from_slice(&env.pipeline_cache_uuid);
        buf.extend_from_slice(&[0x42; 32]);
        fs::write(path, buf).expect("write pso");
    }

    fn seed_portable_cache(data_dir: &Path, tid: u64, programs: usize, timestamp: u64) -> PathBuf {
        use ryujinx_graphics_gpu::shader::disk_cache::{BinarySerializer, CompressionAlgorithm};
        use ryujinx_graphics_gpu::shader::{GpuChannelComputeState, ShaderSpecializationState};

        let shader_dir = EmulatorConfig::title_shader_cache_dir(data_dir, tid);
        fs::create_dir_all(&shader_dir).expect("create shader dir");

        // Build 1 genuine guest shader entry: 4-byte CB1 + CompressionAlgorithm::None + 8-byte code.
        let mut guest_data = Vec::new();
        guest_data.extend_from_slice(&[1u8, 2, 3, 4]);
        guest_data.push(CompressionAlgorithm::None as u8);
        guest_data.extend_from_slice(&[0x10u8; 8]);
        fs::write(shader_dir.join("guest.data"), &guest_data).expect("guest.data");

        let mut guest_toc = Vec::with_capacity(48);
        guest_toc.extend_from_slice(b"TOCG");
        guest_toc.extend_from_slice(&0x0001_0001u32.to_le_bytes());
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        guest_toc.extend_from_slice(&1u32.to_le_bytes());
        guest_toc.extend_from_slice(&0u64.to_le_bytes());
        guest_toc.extend_from_slice(&0u64.to_le_bytes());
        // Entry 0: offset=0, code_size=8, cb1_data_size=4, hash=0
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        guest_toc.extend_from_slice(&8u32.to_le_bytes());
        guest_toc.extend_from_slice(&4u32.to_le_bytes());
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        fs::write(shader_dir.join("guest.toc"), &guest_toc).expect("guest.toc");

        // Build 1 genuine compressed compute program section and point all `programs` TOC entries to it.
        let mut raw_section = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut raw_section);
            w.write_pod(&0u32).unwrap(); // stages_bit_mask = 0 => compute
            w.write_pod(&0i32).unwrap(); // guest_code_index = 0
            let spec = ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
            spec.write(&mut w).unwrap();
        }
        let mut shared_data = Vec::with_capacity(1 + raw_section.len());
        shared_data.push(CompressionAlgorithm::None as u8);
        shared_data.extend_from_slice(&raw_section);
        fs::write(shader_dir.join("shared.data"), &shared_data).expect("shared.data");

        let mut shared_toc = Vec::with_capacity(32 + programs * 8);
        shared_toc.extend_from_slice(b"TOCS");
        shared_toc.extend_from_slice(&FILE_FORMAT_VERSION_PACKED.to_le_bytes());
        shared_toc.extend_from_slice(&CODEGEN_VERSION.to_le_bytes());
        shared_toc.extend_from_slice(&0u32.to_le_bytes());
        shared_toc.extend_from_slice(&timestamp.to_le_bytes());
        shared_toc.extend_from_slice(&0u64.to_le_bytes());
        for _ in 0..programs {
            shared_toc.extend_from_slice(&0u64.to_le_bytes());
        }
        fs::write(shader_dir.join("shared.toc"), &shared_toc).expect("shared.toc");
        shader_dir
    }

    fn seed_matching_host_and_pso(
        shader_dir: &Path,
        env: &HostShaderEnvironment,
        programs: usize,
        timestamp: u64,
    ) {
        write_toc(
            &shader_dir.join(format!("{}.toc", env.host_file_stem)),
            *b"TOCH",
            env.shader_cache_format_version,
            env.host_codegen_caps,
            timestamp,
            programs * 16,
        );
        fs::write(
            shader_dir.join(format!("{}.data", env.host_file_stem)),
            b"HOST_SPIRV_DATA",
        )
        .expect("host.data");
        write_pso_header(&shader_dir.join("vulkan_pso.00.bin"), env);
    }

    #[test]
    fn classify_no_cache_for_empty_or_missing_dir() {
        let dir = unique_temp_dir("no_cache");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        assert_eq!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NoCache
        );

        let shader_dir = EmulatorConfig::title_shader_cache_dir(&dir, tid);
        fs::create_dir_all(&shader_dir).unwrap();
        assert_eq!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NoCache
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_needs_compile_missing_host_after_portable_import() {
        let dir = unique_temp_dir("missing_host");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        seed_portable_cache(&dir, tid, 42, 5000);

        match classify_title_cache(&dir, tid, &env, false) {
            CacheClassification::NeedsCompile {
                program_count,
                reason,
                ..
            } => {
                assert_eq!(program_count, 42);
                assert_eq!(reason, StaleReason::MissingHostSpirv);
            }
            other => panic!("expected MissingHostSpirv, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_needs_compile_on_codegen_version_mismatch() {
        let dir = unique_temp_dir("codegen_mismatch");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 10, 5000);
        write_toc(
            &shader_dir.join("shared.toc"),
            *b"TOCS",
            FILE_FORMAT_VERSION_PACKED,
            CODEGEN_VERSION - 1,
            5000,
            10 * 8,
        );
        seed_matching_host_and_pso(&shader_dir, &env, 10, 5000);

        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                reason: StaleReason::CodegenUpdated,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_needs_compile_on_host_caps_mismatch() {
        let dir = unique_temp_dir("caps_mismatch");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 10, 5000);
        let mut old_env = env.clone();
        old_env.host_codegen_caps ^= 0x02;
        seed_matching_host_and_pso(&shader_dir, &old_env, 10, 5000);

        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                reason: StaleReason::HostCapsChanged,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_needs_compile_on_driver_uuid_change_in_pso_shard_header() {
        let dir = unique_temp_dir("driver_uuid");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 10, 5000);
        seed_matching_host_and_pso(&shader_dir, &env, 10, 5000);

        let mut new_driver_env = env;
        new_driver_env.pipeline_cache_uuid[0] ^= 0xff;
        assert!(matches!(
            classify_title_cache(&dir, tid, &new_driver_env, false),
            CacheClassification::NeedsCompile {
                reason: StaleReason::DriverChanged,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_needs_compile_on_switchemu_version_change_in_sidecar() {
        let dir = unique_temp_dir("emu_version");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 10, 5000);
        seed_matching_host_and_pso(&shader_dir, &env, 10, 5000);
        let sidecar = PrecompileSidecar {
            schema_version: PRECOMPILE_SIDECAR_VERSION,
            vendor_id: env.vendor_id,
            device_id: env.device_id,
            driver_version: env.driver_version,
            pipeline_cache_uuid: env.pipeline_cache_uuid,
            gpl_supported: env.gpl_supported,
            host_file_stem: env.host_file_stem.clone(),
            host_codegen_caps: env.host_codegen_caps,
            codegen_version: env.codegen_version,
            shader_cache_format_version: env.shader_cache_format_version,
            shared_timestamp: 5000,
            shared_program_count: 10,
            switchemu_version: "0.4.9".to_owned(),
            complete: true,
        };
        write_sidecar(&shader_dir, &sidecar).unwrap();

        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                reason: StaleReason::EmulatorUpdated,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_up_to_date_when_host_spirv_and_pso_uuid_match() {
        let dir = unique_temp_dir("up_to_date");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 15, 5000);
        seed_matching_host_and_pso(&shader_dir, &env, 15, 5000);

        match classify_title_cache(&dir, tid, &env, false) {
            CacheClassification::UpToDate {
                program_count,
                total_bytes,
            } => {
                assert_eq!(program_count, 15);
                assert!(total_bytes > 0);
            }
            other => panic!("expected UpToDate, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_up_to_date_on_non_gpl_gpu_via_sidecar_metadata() {
        let dir = unique_temp_dir("non_gpl");
        let mut env = sample_env();
        env.gpl_supported = false;
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 8, 7777);
        write_toc(
            &shader_dir.join(format!("{}.toc", env.host_file_stem)),
            *b"TOCH",
            env.shader_cache_format_version,
            env.host_codegen_caps,
            7777,
            8 * 16,
        );
        fs::write(
            shader_dir.join(format!("{}.data", env.host_file_stem)),
            b"HOST_SPIRV_DATA",
        )
        .unwrap();

        // Without sidecar or PSO shards, it reports MissingPipelineCache.
        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                reason: StaleReason::MissingPipelineCache,
                ..
            }
        ));

        // With matching sidecar metadata, non-GPL GPUs never re-compile in a loop.
        let sidecar = PrecompileSidecar {
            schema_version: PRECOMPILE_SIDECAR_VERSION,
            vendor_id: env.vendor_id,
            device_id: env.device_id,
            driver_version: env.driver_version,
            pipeline_cache_uuid: env.pipeline_cache_uuid,
            gpl_supported: false,
            host_file_stem: env.host_file_stem.clone(),
            host_codegen_caps: env.host_codegen_caps,
            codegen_version: env.codegen_version,
            shader_cache_format_version: env.shader_cache_format_version,
            shared_timestamp: 7777,
            shared_program_count: 8,
            switchemu_version: env.switchemu_version.clone(),
            complete: true,
        };
        write_sidecar(&shader_dir, &sidecar).unwrap();
        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::UpToDate {
                program_count: 8,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_force_overrides_up_to_date() {
        let dir = unique_temp_dir("force");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 5, 5000);
        seed_matching_host_and_pso(&shader_dir, &env, 5, 5000);

        assert!(matches!(
            classify_title_cache(&dir, tid, &env, true),
            CacheClassification::NeedsCompile {
                program_count: 5,
                reason: StaleReason::Forced,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch2_title_ids_enable_ampere_mode() {
        assert!(!is_switch2_ampere_title(0x0100_6a80_0016_e000));
        assert!(!is_switch2_ampere_title(0x03ff_ffff_ffff_ffff));
        assert!(is_switch2_ampere_title(0x0400_0000_0000_0000));
        assert!(is_switch2_ampere_title(0x0400_8e00_1f09_8000));
    }

    #[test]
    fn export_zip_contains_strict_portable_allowlist_only() {
        let dir = unique_temp_dir("export_allowlist");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 12, 9000);
        seed_matching_host_and_pso(&shader_dir, &env, 12, 9000);
        fs::write(shader_dir.join("opengl_nvidia.data"), b"SECRET_DRIVER_BLOB").unwrap();
        fs::write(shader_dir.join("vulkan_precompile.json"), b"{}").unwrap();

        let out_zip = dir.join("export.zip");
        let rep = export_portable_shader_cache(&dir, tid, Some("Super Mario Odyssey"), &out_zip)
            .expect("export zip");
        assert_eq!(rep.program_count, 12);
        assert_eq!(rep.manifest.title_id, "01006a800016e000");
        assert_eq!(
            rep.manifest.title_name.as_deref(),
            Some("Super Mario Odyssey")
        );

        let mut archive = ZipArchive::new(File::open(&out_zip).unwrap()).unwrap();
        let mut names: Vec<String> = (0..archive.len())
            .map(|i| archive.by_index(i).unwrap().name().unwrap().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "guest.data",
                "guest.toc",
                "manifest.json",
                "shared.data",
                "shared.toc"
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_zip_round_trip_atomically_replaces_cache_and_clears_stale_host_files() {
        let src_dir = unique_temp_dir("roundtrip_src");
        let dst_dir = unique_temp_dir("roundtrip_dst");
        let env = sample_env();
        let tid = 0x0400_8e00_1f09_8000;

        seed_portable_cache(&src_dir, tid, 25, 12_345);
        let zip_path = src_dir.join("portable.zip");
        export_portable_shader_cache(&src_dir, tid, Some("Switch 2 Title"), &zip_path)
            .expect("export");

        // Pre-populate destination with an older cache + stale host SPIR-V & PSO files.
        let dst_shader_dir = seed_portable_cache(&dst_dir, tid, 3, 100);
        seed_matching_host_and_pso(&dst_shader_dir, &env, 3, 100);
        assert!(dst_shader_dir.join("vulkan_nvidia.data").is_file());
        assert!(dst_shader_dir.join("vulkan_pso.00.bin").is_file());

        let rep = import_portable_shader_cache(&dst_dir, tid, &zip_path).expect("import");
        assert_eq!(rep.title_id, tid);
        assert_eq!(rep.program_count, 25);
        assert!(rep.bytes_imported > 0);

        // Stale host SPIR-V and PSO files were atomically wiped on swap; guest/shared replaced.
        assert!(!dst_shader_dir.join("vulkan_nvidia.data").exists());
        assert!(!dst_shader_dir.join("vulkan_pso.00.bin").exists());
        assert!(!dst_shader_dir.join("manifest.json").exists());
        let inspected = DiskCacheHostStorage::inspect_headers_for_host_stem(&dst_shader_dir, None);
        assert_eq!(inspected.shared_program_count, 25);
        assert_eq!(inspected.shared_timestamp, 12_345);
        assert!(matches!(
            classify_title_cache(&dst_dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                program_count: 25,
                reason: StaleReason::MissingHostSpirv,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&dst_dir);
    }

    fn build_custom_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let mut zip = ZipWriter::new(File::create(path).unwrap());
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for &(name, data) in entries {
            zip.start_file(name, opts).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
    }

    fn valid_manifest_bytes(tid: u64) -> Vec<u8> {
        serde_json::to_vec(&PortableShaderCacheManifest {
            manifest_version: PORTABLE_MANIFEST_VERSION,
            title_id: format!("{tid:016x}"),
            title_name: Some("Test".to_owned()),
            format_version: FILE_FORMAT_VERSION_PACKED,
            codegen_version: CODEGEN_VERSION,
            program_count: 2,
            switchemu_version: "0.5.0".to_owned(),
            exported_at_utc: "20260101_000000".to_owned(),
        })
        .unwrap()
    }

    fn valid_toc_bytes(magic: [u8; 4], fmt: u32, codegen: u32, trailing: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(32 + trailing);
        buf.extend_from_slice(&magic);
        buf.extend_from_slice(&fmt.to_le_bytes());
        buf.extend_from_slice(&codegen.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1000u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.resize(32 + trailing, 0);
        buf
    }

    #[test]
    fn import_zip_rejects_zip_slip_absolute_paths_and_drive_prefixes() {
        let dir = unique_temp_dir("zip_slip");
        let tid = 0x0100_0000_0001_0000;
        for bad_name in [
            "../evil.txt",
            "sub/guest.toc",
            "/etc/passwd",
            "\\Windows\\System32\\evil.dll",
            "C:guest.toc",
            "C:\\evil.bin",
        ] {
            let z = dir.join("bad.zip");
            build_custom_zip(&z, &[(bad_name, b"nope")]);
            let err = import_portable_shader_cache(&dir, tid, &z)
                .expect_err(&format!("must reject {bad_name}"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("path")
                    || msg.contains("absolute")
                    || msg.contains("drive")
                    || msg.contains("traversal")
                    || msg.contains("disallowed"),
                "unexpected error for {bad_name}: {msg}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_zip_rejects_symlinks_extra_files_and_duplicate_entries() {
        let dir = unique_temp_dir("extra_and_symlink");
        let tid = 0x0100_0000_0001_0000;
        let manifest = valid_manifest_bytes(tid);
        let guest_toc = valid_toc_bytes(*b"TOCG", 0x0001_0001, 0, 16);
        let shared_toc = valid_toc_bytes(*b"TOCS", FILE_FORMAT_VERSION_PACKED, CODEGEN_VERSION, 16);

        // 1. Extra disallowed file (e.g. driver PSO binary or executable).
        let extra_zip = dir.join("extra.zip");
        build_custom_zip(
            &extra_zip,
            &[
                ("manifest.json", &manifest),
                ("guest.toc", &guest_toc),
                ("guest.data", b"g"),
                ("shared.toc", &shared_toc),
                ("shared.data", b"s"),
                ("vulkan_pso.00.bin", b"driver_blob"),
            ],
        );
        let err = import_portable_shader_cache(&dir, tid, &extra_zip).unwrap_err();
        assert!(format!("{err:#}").contains("disallowed file"));

        // 2. Duplicate entry (crafted by renaming a second 9-byte filename in the ZIP headers).
        let dup_zip = dir.join("dup.zip");
        build_custom_zip(
            &dup_zip,
            &[
                ("manifest.json", &manifest),
                ("guest.toc", &guest_toc),
                ("guest.to2", &guest_toc),
                ("guest.data", b"g"),
                ("shared.toc", &shared_toc),
                ("shared.data", b"s"),
            ],
        );
        let mut raw_zip = fs::read(&dup_zip).unwrap();
        let needle = b"guest.to2";
        let replacement = b"guest.toc";
        let mut pos = 0usize;
        let mut patched = 0usize;
        while pos + needle.len() <= raw_zip.len() {
            if &raw_zip[pos..pos + needle.len()] == needle {
                raw_zip[pos..pos + needle.len()].copy_from_slice(replacement);
                patched += 1;
                pos += needle.len();
            } else {
                pos += 1;
            }
        }
        assert!(patched >= 2, "expected local and central headers patched");
        fs::write(&dup_zip, raw_zip).unwrap();
        let err = import_portable_shader_cache(&dir, tid, &dup_zip).unwrap_err();
        assert!(
            format!("{err:#}")
                .to_ascii_lowercase()
                .contains("duplicate")
        );

        // 3. Symlink entry.
        let sym_zip = dir.join("sym.zip");
        {
            let mut zip = ZipWriter::new(File::create(&sym_zip).unwrap());
            zip.add_symlink("guest.toc", "/etc/passwd", SimpleFileOptions::default())
                .unwrap();
            zip.finish().unwrap();
        }
        let err = import_portable_shader_cache(&dir, tid, &sym_zip).unwrap_err();
        assert!(format!("{err:#}").contains("symlink"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_zip_rejects_zip_bomb_exceeding_byte_budget() {
        let dir = unique_temp_dir("zip_bomb");
        let tid = 0x0100_0000_0001_0000;
        let manifest = valid_manifest_bytes(tid);
        let guest_toc = valid_toc_bytes(*b"TOCG", 0x0001_0001, 0, 16);
        let shared_toc = valid_toc_bytes(*b"TOCS", FILE_FORMAT_VERSION_PACKED, CODEGEN_VERSION, 16);
        let big_payload = vec![0u8; 64 * 1024];

        let bomb_zip = dir.join("bomb.zip");
        build_custom_zip(
            &bomb_zip,
            &[
                ("manifest.json", &manifest),
                ("guest.toc", &guest_toc),
                ("guest.data", &big_payload),
                ("shared.toc", &shared_toc),
                ("shared.data", b"s"),
            ],
        );
        let err = import_portable_shader_cache_with_cap(&dir, tid, &bomb_zip, 4096).unwrap_err();
        assert!(format!("{err:#}").contains("safety"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_zip_rejects_mismatched_title_id_and_preserves_existing_cache() {
        let dir = unique_temp_dir("tid_mismatch");
        let tid = 0x0100_0000_0001_0000;
        let other_tid = 0x0100_0000_0002_0000;
        let existing_dir = seed_portable_cache(&dir, tid, 7, 555);

        let wrong_zip = dir.join("wrong_tid.zip");
        build_custom_zip(
            &wrong_zip,
            &[
                ("manifest.json", &valid_manifest_bytes(other_tid)),
                ("guest.toc", &valid_toc_bytes(*b"TOCG", 0x0001_0001, 0, 16)),
                ("guest.data", b"g"),
                (
                    "shared.toc",
                    &valid_toc_bytes(*b"TOCS", FILE_FORMAT_VERSION_PACKED, CODEGEN_VERSION, 16),
                ),
                ("shared.data", b"s"),
            ],
        );
        let err = import_portable_shader_cache(&dir, tid, &wrong_zip).unwrap_err();
        assert!(format!("{err:#}").contains("Title ID"));

        // Original live cache must remain untouched.
        let preserved = DiskCacheHostStorage::inspect_headers_for_host_stem(&existing_dir, None);
        assert_eq!(preserved.shared_program_count, 7);
        assert_eq!(preserved.shared_timestamp, 555);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_zip_rejects_corrupt_toc_magic_and_preserves_existing_cache() {
        let dir = unique_temp_dir("corrupt_toc");
        let tid = 0x0100_0000_0001_0000;
        let existing_dir = seed_portable_cache(&dir, tid, 9, 888);

        let bad_zip = dir.join("corrupt.zip");
        build_custom_zip(
            &bad_zip,
            &[
                ("manifest.json", &valid_manifest_bytes(tid)),
                ("guest.toc", &valid_toc_bytes(*b"NOPE", 0x0001_0001, 0, 16)),
                ("guest.data", b"g"),
                (
                    "shared.toc",
                    &valid_toc_bytes(*b"TOCS", FILE_FORMAT_VERSION_PACKED, CODEGEN_VERSION, 16),
                ),
                ("shared.data", b"s"),
            ],
        );
        let err = import_portable_shader_cache(&dir, tid, &bad_zip).unwrap_err();
        assert!(format!("{err:#}").contains("corrupt"));

        let preserved = DiskCacheHostStorage::inspect_headers_for_host_stem(&existing_dir, None);
        assert_eq!(preserved.shared_program_count, 9);
        assert_eq!(preserved.shared_timestamp, 888);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discover_targets_dedups_library_and_includes_standalone_cached_titles() {
        let dir = unique_temp_dir("discover_targets");
        let tid_lib = 0x0100_6a80_0016_e000;
        let tid_standalone = 0x0400_8e00_1f09_8000;
        seed_portable_cache(&dir, tid_standalone, 4, 1000);

        let sample_entry = LibraryEntry {
            path: PathBuf::from("games/smo.nsp"),
            file_size: 1024,
            meta: TitleMetadata {
                title_id: tid_lib,
                name: "Super Mario Odyssey".to_owned(),
                publisher: "Nintendo".to_owned(),
                display_version: "1.3.0".to_owned(),
                format: "NSP",
                icon_jpeg: None,
            },
        };
        // Duplicate entry in library slice should be deduplicated cleanly.
        let lib = vec![sample_entry.clone(), sample_entry];

        let targets = discover_precompile_targets(&dir, &[], None, Some(&lib));
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].title_id, tid_lib);
        assert_eq!(targets[0].title_name, "Super Mario Odyssey");
        assert_eq!(targets[1].title_id, tid_standalone);
        assert_eq!(
            targets[1].title_name,
            format!("Title {tid_standalone:016x}")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_incomplete_sidecar_returns_needs_compile_even_with_matching_pso_headers() {
        let dir = unique_temp_dir("incomplete_sidecar");
        let env = sample_env();
        let tid = 0x0100_6a80_0016_e000;
        let shader_dir = seed_portable_cache(&dir, tid, 15, 5000);
        // Simulate a mid-warm cancellation: host SPIR-V & partial driver PSO headers match,
        // but `vulkan_precompile.json` still records `complete: false`.
        seed_matching_host_and_pso(&shader_dir, &env, 15, 5000);
        let incomplete_sidecar = PrecompileSidecar {
            schema_version: PRECOMPILE_SIDECAR_VERSION,
            vendor_id: env.vendor_id,
            device_id: env.device_id,
            driver_version: env.driver_version,
            pipeline_cache_uuid: env.pipeline_cache_uuid,
            gpl_supported: env.gpl_supported,
            host_file_stem: env.host_file_stem.clone(),
            host_codegen_caps: env.host_codegen_caps,
            codegen_version: env.codegen_version,
            shader_cache_format_version: env.shader_cache_format_version,
            shared_timestamp: 5000,
            shared_program_count: 15,
            switchemu_version: env.switchemu_version.clone(),
            complete: false,
        };
        write_sidecar(&shader_dir, &incomplete_sidecar).unwrap();

        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::NeedsCompile {
                program_count: 15,
                reason: StaleReason::IncompletePrecompile,
                ..
            }
        ));

        // Upgrading to `complete: true` certifies it as UpToDate.
        let mut complete_sidecar = incomplete_sidecar;
        complete_sidecar.complete = true;
        write_sidecar(&shader_dir, &complete_sidecar).unwrap();
        assert!(matches!(
            classify_title_cache(&dir, tid, &env, false),
            CacheClassification::UpToDate {
                program_count: 15,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn certification_guard_blocks_completion_on_driver_failures_or_load_errors() {
        assert!(can_certify_precompile_complete(true, false, 0, 0));
        assert!(!can_certify_precompile_complete(false, false, 0, 0));
        assert!(!can_certify_precompile_complete(true, true, 0, 0));
        assert!(!can_certify_precompile_complete(true, false, 1, 0));
        assert!(!can_certify_precompile_complete(true, false, 0, 1));
    }

    #[test]
    fn import_zip_rejects_malformed_shared_bool_enum_and_huge_guest_alloc_preserving_live_cache() {
        use ryujinx_graphics_gpu::shader::GpuChannelComputeState;

        let src_dir = unique_temp_dir("malformed_body_src");
        let dst_dir = unique_temp_dir("malformed_body_dst");
        let tid = 0x0100_0000_0001_0000;

        // Seed an existing healthy live cache in destination that must remain untouched.
        let live_dir = seed_portable_cache(&dst_dir, tid, 6, 4242);

        // Seed a valid portable source directory, then craft adversarial copies.
        let valid_src = seed_portable_cache(&src_dir, tid, 2, 9999);
        let manifest = valid_manifest_bytes(tid);
        let valid_guest_toc = fs::read(valid_src.join("guest.toc")).unwrap();
        let valid_guest_data = fs::read(valid_src.join("guest.data")).unwrap();
        let valid_shared_toc = fs::read(valid_src.join("shared.toc")).unwrap();
        let valid_shared_data = fs::read(valid_src.join("shared.data")).unwrap();

        // 1. Adversarial `shared.data` with invalid `bool` byte (0x02) inside COMS struct.
        let mut bad_bool_shared = valid_shared_data.clone();
        // Offset: 1 (algo) + 4 (mask) + 4 (guest idx) + 4 (queried) + 1 (compute)
        // + 4 (COMS magic) + 4 (size) = 22.
        let coms_payload = 22;
        bad_bool_shared[coms_payload
            + core::mem::offset_of!(GpuChannelComputeState, has_unaligned_storage_buffer)] = 2;
        let bad_bool_zip = src_dir.join("bad_bool.zip");
        build_custom_zip(
            &bad_bool_zip,
            &[
                ("manifest.json", &manifest),
                ("guest.toc", &valid_guest_toc),
                ("guest.data", &valid_guest_data),
                ("shared.toc", &valid_shared_toc),
                ("shared.data", &bad_bool_shared),
            ],
        );
        let err = import_portable_shader_cache(&dst_dir, tid, &bad_bool_zip).unwrap_err();
        assert!(format!("{err:#}").contains("body validation"));

        // 2. Adversarial `guest.toc` requesting a 4 GiB `code_size` allocation.
        let mut huge_guest_toc = valid_guest_toc;
        huge_guest_toc[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
        let huge_alloc_zip = src_dir.join("huge_alloc.zip");
        build_custom_zip(
            &huge_alloc_zip,
            &[
                ("manifest.json", &manifest),
                ("guest.toc", &huge_guest_toc),
                ("guest.data", &valid_guest_data),
                ("shared.toc", &valid_shared_toc),
                ("shared.data", &valid_shared_data),
            ],
        );
        let err = import_portable_shader_cache(&dst_dir, tid, &huge_alloc_zip).unwrap_err();
        assert!(format!("{err:#}").contains("body validation"));

        // Existing live cache must remain intact after both rejections.
        let preserved = DiskCacheHostStorage::inspect_headers_for_host_stem(&live_dir, None);
        assert_eq!(preserved.shared_program_count, 6);
        assert_eq!(preserved.shared_timestamp, 4242);

        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&dst_dir);
    }
}
