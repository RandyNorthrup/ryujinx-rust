// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Emulation session lifecycle and game library scanning.
//!
//! Bridges the desktop/CLI frontend (`src/`) to `ryujinx-hle` (`Firmware`,
//! multi-format ROM loaders, `GpuExecutor`, `SysmoduleExecutor`) and
//! `ryujinx-horizon` (`ServiceHost`, `HidState`, `VsyncCompositor`).

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use ryujinx_audio::integration::HardwareDeviceDriver;
use ryujinx_graphics_gal::Window as GalWindow;
use ryujinx_graphics_vulkan::{VulkanRenderer, VulkanWindow};
use ryujinx_hle::application::{
    ApplicationImage, BktrRomFsStorage, NcaRomFsStorage, NczRomFsStorage, NupRomFsStorage,
    SliceRomFsStorage, TitleMetadata, apply_ips_mod_patches, load_application_from_nro,
    load_application_from_nso, load_application_from_nsp_at_index,
    load_application_from_nsz_at_index, load_application_from_nup,
    load_application_from_xci_at_index, load_application_with_update_at_index, load_dlc_from_nsp,
    scan_package_metadata,
};
use ryujinx_hle::audio::{GuestAudioMemory, audio_driver_with_options};
use ryujinx_hle::cheats::{
    CheatEngineHandle, CheatMemoryRegions, CheatReloadSource, discover_title_cheats,
};
use ryujinx_hle::debugger::{DebugTarget, GdbServer, LiveProcessDebugTarget};
use ryujinx_hle::exec::{ExitReason, SysmoduleExecutor};
use ryujinx_hle::firmware::{Firmware, FirmwareBootBundle, load_firmware_assets, load_key_set};
use ryujinx_hle::gpu_executor::{
    GpuExecutorHandle, GraphicsConfig, start_with_backend_and_config, start_with_prepared_vulkan,
};
use ryujinx_hle::patches::apply_pchtxt_mod_patches;
use ryujinx_horizon::boot::{ApplicationSaveSizes, BootConfig, ServiceHost};
use ryujinx_horizon::services::am::{
    SharedApplet, SharedUserChannelPersistence, UserChannelPersistence,
};
use ryujinx_horizon::services::amiibo::{AmiiboTag, SharedAmiiboBridge};
use ryujinx_horizon::services::display::{CompositorControl, SharedDisplay, VsyncCompositor};
use ryujinx_horizon::services::dmnt::{CheatEntry, CheatProcessMetadata};
use ryujinx_horizon::services::fs_proxy::{DataStorage, SystemDataStorageLoader};
use ryujinx_horizon::services::gpu_backend::GpuChannelBackend;
use ryujinx_horizon::services::hid::service::HidState;
use ryujinx_input::backends::gilrs::GilrsGamepadDriver;
use ryujinx_libhac::keys::KeySet;
use sha2::{Digest as _, Sha256};

use crate::config::{
    EmulatorConfig, VramUsageModeConfig, sanitize_dram_size_gib, sanitize_res_scale,
};
use crate::discord::DiscordRpcGuard;
use crate::test_harness::{
    AudioMetrics, AudioMetricsSnapshot, HarnessOutcome, InputSampler, MetricsAudioDriver,
    SharedInputRecorder, TestHarnessConfig, TestRunReport, compute_in_game_stats, spawn_monitor,
    write_frametime_csv, write_report_json,
};

/// Scripted/timed headless harness sessions must be hermetic so live host
/// gamepads, DSU servers, or keyboard focus cannot inject stray Start/Plus or
/// stick events mid-benchmark. Live human controller recording
/// (`--record-input-script`) must NEVER enable hermetic input!
const fn should_use_hermetic_input(harness: &TestHarnessConfig, exec_cap_ms: Option<u64>) -> bool {
    harness.record_input_script.is_none()
        && (harness.input_script.is_some() || exec_cap_ms.is_some())
}

/// Supported Switch / Switch 2 ROM and homebrew file extensions.
pub const ROM_EXTENSIONS: &[&str] = &["nsp", "xci", "nsz", "nup", "nro", "nso"];

/// One discovered game entry in the library.
#[derive(Debug, Clone)]
pub struct LibraryEntry {
    /// Absolute or resolved filesystem path of the ROM.
    pub path: PathBuf,
    /// File size in bytes.
    pub file_size: u64,
    /// Parsed title metadata (name, publisher, version, title ID, icon).
    pub meta: TitleMetadata,
}

/// Result of verifying a Switch / Switch 2 ROM package's container structure,
/// magic bytes, metadata, optional `.nup` TOC SHA-256, and full-file SHA-256.
#[derive(Debug, Clone)]
pub struct RomIntegrityReport {
    /// Verified ROM file path.
    pub path: PathBuf,
    /// File size on disk in bytes.
    pub file_size: u64,
    /// Detected container format label (`NSP`, `XCI`, `NSZ`, `NUP (S2)`, `NRO`, `NSO`).
    pub format: String,
    /// Whether the container header / magic structure passed validation.
    pub magic_valid: bool,
    /// For `.nup` containers: whether the TOC SHA-256 matches the superblock (`None` for other formats).
    pub toc_hash_valid: Option<bool>,
    /// Number of sub-packages inside `.nup` containers (`None` for non-NUP files).
    pub nup_package_count: Option<usize>,
    /// Extracted title metadata (Title ID, name, display version), if parseable with available keys.
    pub metadata: Option<TitleMetadata>,
    /// Lowercase hex SHA-256 digest of the entire file on disk.
    pub sha256_hex: String,
    /// Non-fatal diagnostics or failure reasons explaining any integrity issue.
    pub issues: Vec<String>,
}

impl RomIntegrityReport {
    /// Returns `true` when the file is non-empty, header magic matches, `.nup`
    /// TOC hash (if applicable) passes, and zero structural issues were found.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.file_size > 0
            && self.magic_valid
            && self.toc_hash_valid != Some(false)
            && self.issues.is_empty()
    }
}

/// Verifies a Switch or Switch 2 ROM/homebrew package (`NSP`, `XCI`, `NSZ`,
/// `NUP`, `NRO`, `NSO`) without decrypting multi-GB payloads, computing a
/// streaming SHA-256 digest and validating container structure and `.nup` TOC
/// integrity.
///
/// # Errors
///
/// Returns an error if the file cannot be opened or read from disk.
pub fn verify_rom_package(path: &Path, keys_dir: Option<&Path>) -> Result<RomIntegrityReport> {
    let file_meta =
        std::fs::metadata(path).with_context(|| format!("stat ROM {}", path.display()))?;
    let file_size = file_meta.len();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let mut issues = Vec::new();
    if file_size == 0 {
        issues.push("ROM file is empty (0 bytes)".to_owned());
    }

    // Stream full file through SHA-256 using a bounded 64 KiB buffer so even
    // 32 GiB dumps verify with constant host RAM.
    let mut reader =
        std::fs::File::open(path).with_context(|| format!("open ROM {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read ROM {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut sha256_hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(sha256_hex, "{byte:02x}");
    }

    let mapped = map_rom_file(path)?;
    let bytes: &[u8] = (*mapped).as_ref();

    let mut format = ext.to_ascii_uppercase();
    let mut magic_valid = false;
    let mut toc_hash_valid = None;
    let mut nup_package_count = None;

    if bytes.len() >= 4 {
        match ext.as_str() {
            "nsp" | "nsz" => {
                magic_valid = &bytes[0..4] == b"PFS0";
                if !magic_valid {
                    issues.push(format!(
                        "expected PFS0 magic at offset 0 for .{ext}, found {:02x?}",
                        &bytes[0..4]
                    ));
                }
            }
            "xci" => {
                let has_head = bytes.get(0x100..0x104) == Some(b"HEAD");
                let has_hfs0 = &bytes[0..4] == b"HFS0"
                    || bytes.get(0xF000..0xF004) == Some(b"HFS0")
                    || bytes.get(0x10000..0x10004) == Some(b"HFS0");
                magic_valid = has_head || has_hfs0;
                if !magic_valid {
                    issues.push("missing XCI HEAD (0x100) / HFS0 partition header".to_owned());
                }
            }
            "nup" => {
                "NUP (S2)".clone_into(&mut format);
                magic_valid = &bytes[0..4] == ryujinx_libhac::package::NUP_MAGIC;
                if magic_valid {
                    match ryujinx_libhac::package::Nup::read(bytes) {
                        Ok(nup) => {
                            let declared = nup.superblock().file_size;
                            if declared > file_size {
                                issues.push(format!(
                                    "truncated NUP container: declared {declared} bytes > on-disk {file_size} bytes"
                                ));
                            }
                            let toc_ok = nup.verify_toc_hash(bytes);
                            toc_hash_valid = Some(toc_ok);
                            if !toc_ok {
                                issues.push(
                                    "NUP TOC SHA-256 mismatch (corrupted container)".to_owned(),
                                );
                            }
                            nup_package_count = Some(nup.packages().len());
                        }
                        Err(err) => {
                            issues.push(format!("failed to parse NUP TOC: {err}"));
                        }
                    }
                } else {
                    issues.push(format!(
                        "expected NUP\\x01 magic at offset 0, found {:02x?}",
                        &bytes[0..4]
                    ));
                }
            }
            "nro" => {
                magic_valid = bytes.get(0x10..0x14) == Some(b"NRO0");
                if !magic_valid {
                    issues.push("missing NRO0 magic at offset 0x10".to_owned());
                }
            }
            "nso" => {
                magic_valid = &bytes[0..4] == b"NSO0";
                if !magic_valid {
                    issues.push("missing NSO0 magic at offset 0x0".to_owned());
                }
            }
            _ => {
                issues.push(format!("unrecognized ROM extension '.{ext}'"));
            }
        }
    } else if file_size > 0 {
        issues.push("ROM file is smaller than 4-byte container header".to_owned());
    }

    let mut keys = keys_dir
        .and_then(|d| load_key_set(d).ok())
        .unwrap_or_default();
    let metadata = if file_size > 0 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scan_package_metadata(path, bytes, &mut keys)
        }))
        .unwrap_or(None)
    } else {
        None
    };

    if let Some(ref meta) = metadata {
        meta.format.clone_into(&mut format);
    }

    Ok(RomIntegrityReport {
        path: path.to_path_buf(),
        file_size,
        format,
        magic_valid,
        toc_hash_valid,
        nup_package_count,
        metadata,
        sha256_hex,
        issues,
    })
}

/// Quickly extracts the Title ID from a Switch or Switch 2 ROM package via
/// memory-mapped header/CNMT/NACP inspection without hashing multi-GB payloads.
///
/// # Errors
///
/// Returns an error if the ROM cannot be opened or contains no valid metadata.
pub fn quick_rom_title_id(path: &Path, keys_dir: Option<&Path>) -> Result<u64> {
    let mapped = map_rom_file(path)?;
    let bytes: &[u8] = (*mapped).as_ref();
    let mut keys = keys_dir
        .and_then(|d| load_key_set(d).ok())
        .unwrap_or_default();
    let meta = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scan_package_metadata(path, bytes, &mut keys)
    }))
    .unwrap_or(None)
    .with_context(|| format!("extract Title ID metadata from {}", path.display()))?;
    Ok(meta.title_id)
}

/// Memory-mapped or heap-owned read-only ROM backing buffer.
#[allow(unsafe_code)]
fn map_rom_file(path: &Path) -> Result<Arc<dyn AsRef<[u8]> + Send + Sync>> {
    let file = std::fs::File::open(path).with_context(|| format!("open ROM {}", path.display()))?;
    let meta = file.metadata()?;
    if meta.len() == 0 {
        return Ok(Arc::new(Vec::<u8>::new()));
    }
    // SAFETY: The ROM file is opened read-only and never mutated while mapped.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mmap ROM {}", path.display()))?;
    Ok(Arc::new(mmap))
}

/// Scans `dirs` (non-recursively + one level deep) for Switch ROMs and extracts
/// lightweight metadata (CNMT + Control NACP + JPEG icon) without decrypting
/// multi-GB `ExeFS`/`RomFS` sections.
#[must_use]
pub fn scan_game_library(dirs: &[PathBuf], keys_dir: Option<&Path>) -> Vec<LibraryEntry> {
    let mut keys = keys_dir
        .and_then(|d| load_key_set(d).ok())
        .unwrap_or_default();

    let mut candidates = Vec::new();
    for dir in dirs {
        collect_rom_files(dir, 3, &mut candidates);
    }
    candidates.sort();
    candidates.dedup();

    let mut entries = Vec::new();
    for path in candidates {
        let Ok(file_meta) = std::fs::metadata(&path) else {
            continue;
        };
        let Ok(mapped) = map_rom_file(&path) else {
            continue;
        };
        let bytes: &[u8] = (*mapped).as_ref();
        // Isolate malformed/corrupted ROMs and Super-XCIs so a single bad dump
        // can never crash library scanning or the desktop GUI.
        let scan_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scan_package_metadata(&path, bytes, &mut keys)
        }));
        match scan_res {
            Ok(Some(meta)) => {
                entries.push(LibraryEntry {
                    path,
                    file_size: file_meta.len(),
                    meta,
                });
            }
            Ok(None) => {}
            Err(_) => {
                tracing::warn!(
                    path = %path.display(),
                    "skipping corrupted or malformed ROM that panicked during metadata scan"
                );
            }
        }
    }
    entries.sort_by_key(|e| e.meta.name.to_lowercase());
    entries
}

fn collect_rom_files(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth > 0 {
                collect_rom_files(&path, depth - 1, out);
            }
            continue;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ROM_EXTENSIONS.iter().any(|&r| ext.eq_ignore_ascii_case(r)))
        {
            out.push(path);
        }
    }
}

/// Explicit CLI overrides applied on top of both global `Config.json` and
/// per-game `games/<tid>/Config.json` profiles.
#[derive(Debug, Clone, Default)]
pub struct CliOverrides {
    /// Explicit `--backend` override.
    pub backend: Option<String>,
    /// Explicit `--audio-backend` override.
    pub audio_backend: Option<String>,
    /// Explicit `--docked` / `--handheld` override.
    pub docked: Option<bool>,
    /// Explicit `--vsync-mode` override.
    pub vsync_mode: Option<ryujinx_common::configuration::VSyncMode>,
    /// Explicit `--custom-refresh-rate` override.
    pub custom_refresh_rate: Option<u32>,
    /// Explicit `--resolution-scale` override (`0.5..=8.0`).
    pub resolution_scale: Option<f32>,
    /// Explicit `--native-4k` override (auto-targets `3840x2160` without overscaling native 4K).
    pub target_4k: Option<bool>,
    /// Explicit `--auto-tune` override (hardware profile + dynamic resolution scaling).
    pub auto_performance_tune: Option<bool>,
    /// Explicit `--auto-target-fps` override (`30`..=`240` Hz).
    pub auto_target_fps: Option<u32>,
    /// Explicit `--show-hud` override.
    pub show_hud: Option<bool>,
    /// Explicit `--no-async-shaders` override (`Some(false)`).
    pub async_shaders: Option<bool>,
    /// Explicit `--async-skip-draw` override.
    pub skip_draw_while_compiling: Option<bool>,
    /// Explicit `--texture-recompression` override.
    pub texture_recompression: Option<bool>,
    /// Explicit `--vram-mode` override.
    pub vram_usage_mode: Option<VramUsageModeConfig>,
    /// Explicit `--aspect-ratio` override.
    pub aspect_ratio: Option<ryujinx_common::configuration::AspectRatio>,
    /// Explicit `--dram-size` override (`4`, `6`, `8`, `12` GiB).
    pub dram_size_gib: Option<u32>,
    /// Explicit `--rtc-offset` override in signed seconds.
    pub rtc_offset_secs: Option<i64>,
    /// Explicit `--no-audio-stretch` override (`Some(false)`).
    pub audio_time_stretching: Option<bool>,
    /// Explicit `--audio-device` override.
    pub audio_output_device: Option<String>,
    /// Explicit `--gdb-port` override (enables GDB stub on the specified port).
    pub gdb_port: Option<u16>,
    /// Explicit `--amiibo` path override.
    pub amiibo_path: Option<PathBuf>,
    /// Explicit `--enable-cheats` flag enabling all discovered cheats for the title.
    pub enable_all_cheats: bool,
}

/// Options controlling a single emulation launch.
#[derive(Debug, Clone)]
pub struct LaunchOptions {
    /// Target ROM file path.
    pub rom_path: PathBuf,
    /// Optional update NSP to layer via BKTR.
    pub update_path: Option<PathBuf>,
    /// Optional explicit DLC NSPs to mount in addition to configured per-title DLCs.
    pub dlc_paths: Vec<PathBuf>,
    /// Start fullscreen (windowed mode only).
    pub fullscreen: bool,
    /// Optional execution time cap in milliseconds (headless runs).
    pub exec_cap_ms: Option<u64>,
    /// Optional firmware directory override.
    pub firmware_dir: Option<PathBuf>,
    /// Optional keys directory override.
    pub keys_dir: Option<PathBuf>,
    /// Automated testing harness configuration (scripted inputs, multi-screenshots, reports).
    pub harness: TestHarnessConfig,
    /// Explicit CLI overrides taking precedence over per-game config profiles.
    pub cli_overrides: CliOverrides,
}

impl LaunchOptions {
    /// Resolves the effective configuration, graphics backend, and audio backend
    /// for `title_id` using strict precedence:
    /// `Global Config.json` < `Per-Game games/<tid>/Config.json` < `Explicit CLI Flags`.
    #[must_use]
    pub fn resolve_effective_config(
        &self,
        global: &EmulatorConfig,
        data_dir: &Path,
        title_id: u64,
    ) -> (EmulatorConfig, String, String) {
        let mut effective = global.effective_for_title(data_dir, title_id);
        if let Some(d) = self.cli_overrides.docked {
            effective.docked_mode = d;
        }
        if let Some(v) = self.cli_overrides.vsync_mode {
            effective.vsync_mode = v;
        }
        if let Some(hz) = self.cli_overrides.custom_refresh_rate {
            effective.custom_vsync_interval = hz.clamp(1, 1000);
        }
        if let Some(scale) = self.cli_overrides.resolution_scale {
            effective.res_scale = sanitize_res_scale(scale);
        }
        if let Some(t4k) = self.cli_overrides.target_4k {
            effective.target_4k = t4k;
        }
        if let Some(auto_tune) = self.cli_overrides.auto_performance_tune {
            effective.auto_performance_tune = auto_tune;
        }
        if let Some(fps) = self.cli_overrides.auto_target_fps {
            effective.auto_target_fps = crate::config::sanitize_auto_target_fps(fps);
        }
        if let Some(hud) = self.cli_overrides.show_hud {
            effective.show_hud = hud;
        }
        if let Some(async_sh) = self.cli_overrides.async_shaders {
            effective.enable_async_shader_compile = async_sh;
        }
        if let Some(skip) = self.cli_overrides.skip_draw_while_compiling {
            effective.skip_draw_while_compiling = skip;
        }
        if let Some(recomp) = self.cli_overrides.texture_recompression {
            effective.enable_texture_recompression = recomp;
        }
        if let Some(vram) = self.cli_overrides.vram_usage_mode {
            effective.vram_usage_mode = vram;
        }
        if let Some(aspect) = self.cli_overrides.aspect_ratio {
            effective.aspect_ratio = aspect;
        }
        if let Some(dram) = self.cli_overrides.dram_size_gib {
            effective.dram_size_gib = sanitize_dram_size_gib(dram);
        }
        if let Some(rtc) = self.cli_overrides.rtc_offset_secs {
            effective.match_system_time = false;
            effective.custom_rtc_offset_secs = rtc;
        }
        if let Some(stretch) = self.cli_overrides.audio_time_stretching {
            effective.audio_time_stretching = stretch;
        }
        if let Some(ref dev) = self.cli_overrides.audio_output_device {
            effective.audio_output_device.clone_from(dev);
        }
        if let Some(port) = self.cli_overrides.gdb_port {
            effective.enable_gdb_stub = true;
            effective.gdb_port = port;
        }
        if let Some(ref amiibo) = self.cli_overrides.amiibo_path {
            effective.selected_amiibo = Some(amiibo.clone());
        }
        let backend = self.cli_overrides.backend.clone().unwrap_or_else(|| {
            match effective.graphics_backend {
                ryujinx_common::configuration::GraphicsBackend::Vulkan => "vulkan".to_owned(),
                ryujinx_common::configuration::GraphicsBackend::OpenGl => "opengl".to_owned(),
            }
        });
        let audio_backend = self
            .cli_overrides
            .audio_backend
            .clone()
            .unwrap_or_else(|| effective.audio_backend.clone());
        (effective, backend, audio_backend)
    }
}

/// Outcome of a finished emulation run.
#[derive(Debug)]
pub struct RunReport {
    /// Booted application title ID.
    pub title_id: u64,
    /// Display name (from NACP or filename).
    pub title_name: String,
    /// Stop reason reported by the CPU executor.
    pub exit_reason: ExitReason,
    /// Total frames presented to the GPU window.
    pub presented_frames: u64,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Audio metrics captured during the run.
    pub audio: AudioMetricsSnapshot,
    /// Automated harness outcome (screenshots + scripted input ticks).
    pub harness: HarnessOutcome,
    /// Per-frame microsecond presentation timestamps across the session.
    pub frame_timestamps_us: Vec<u64>,
}

/// A live booted emulation session ready to run on a background thread while
/// a `winit` window drives presentation and input (or run synchronously headless).
pub struct PreparedSession {
    /// Booted application title ID.
    pub title_id: u64,
    /// Human-readable title name.
    pub title_name: String,
    /// Display version string from NACP (may be empty).
    pub display_version: String,
    /// `true` for Nintendo Switch 2 titles.
    pub is_switch2: bool,
    /// Embedded NACP JPEG cover icon extracted from the ROM (if present).
    pub icon_jpeg: Option<Vec<u8>>,
    /// Active graphics backend label (`"Vulkan"`, `"OpenGL"`, `"Null"`).
    pub backend_name: String,
    /// Initial docked vs handheld console mode.
    pub docked: bool,
    /// Active internal resolution scale multiplier (`0.5..=8.0`).
    pub res_scale: f32,
    /// Initial master audio volume (`0.0..=1.0`).
    pub audio_volume: f32,
    /// Shared live `VSync` / Turbo / Pause compositor control block.
    pub compositor_control: Arc<CompositorControl>,
    /// Shared cooperative pause flag (`F5`) bound to the CPU executor.
    pub pause: Arc<std::sync::atomic::AtomicBool>,
    /// Shared HID state handle for live keyboard/mouse/touch input forwarding.
    pub hid_state: Arc<Mutex<HidState>>,
    /// Shared display manager for live docked/handheld mode toggling.
    pub displays: SharedDisplay,
    /// Shared virtual Amiibo / NFC tag bridge (`F6` quick scan / remove).
    pub amiibo: SharedAmiiboBridge,
    /// Pre-selected Amiibo tag for quick `F6` toggling.
    pub default_amiibo: AmiiboTag,
    /// Shared applet state machine for live `OperationModeChanged` notifications.
    pub applet: SharedApplet,
    /// Live host audio driver for runtime volume/mute control.
    pub audio_driver: Arc<dyn HardwareDeviceDriver>,
    /// Shared audio submission telemetry counters.
    pub audio_metrics: Arc<AudioMetrics>,
    /// Live GPU executor handle (for frame stats + shutdown).
    pub gpu: Arc<dyn GpuExecutorHandle>,
    /// Shared Vulkan presentation window handle (if running on Vulkan).
    pub vulkan_window: Option<Arc<VulkanWindow>>,
    /// Cooperative stop flag shared with the CPU executor (`SysmoduleExecutor::stop_handle`).
    pub stop: Arc<std::sync::atomic::AtomicBool>,
    /// Persistent user-channel + sub-program relaunch state (`ExecuteProgram`).
    pub user_channel: SharedUserChannelPersistence,
    /// Signal asking the test harness monitor to capture a final screenshot before shutdown.
    pub final_shot_req: Arc<std::sync::atomic::AtomicBool>,
    /// Live Atmosphère cheat engine handle (supports mid-game `F2` hot-reload).
    pub cheats: Option<Arc<CheatEngineHandle>>,
    /// Lock-light shared live controller input recorder handle.
    pub input_recorder: SharedInputRecorder,
    harness: TestHarnessConfig,
    exec: SysmoduleExecutor,
    host: ServiceHost,
    _vsync: VsyncCompositor,
    _gdb: Option<GdbServer>,
    _discord: DiscordRpcGuard,
    _rom_backing: Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>,
}

impl PreparedSession {
    /// Prepares keys, firmware, ROM (with optional BKTR update), GPU executor,
    /// Horizon `ServiceHost`, audio, input, and `RomFS` storage.
    ///
    /// # Errors
    ///
    /// Returns an error if keys/firmware/ROM loading fails.
    #[allow(clippy::too_many_lines)]
    pub fn prepare(opts: &LaunchOptions, config: &EmulatorConfig, data_dir: &Path) -> Result<Self> {
        let user_channel = Arc::new(std::sync::Mutex::new(UserChannelPersistence::new()));
        Self::prepare_with_program_index(opts, config, data_dir, 0, user_channel)
    }

    /// Prepares a session for sub-program `program_index` (CNMT `id_offset`)
    /// sharing `user_channel` across `ExecuteProgram` relaunches.
    ///
    /// # Errors
    ///
    /// Returns an error if keys/firmware/ROM loading fails.
    #[allow(clippy::too_many_lines)]
    pub fn prepare_with_program_index(
        opts: &LaunchOptions,
        config: &EmulatorConfig,
        data_dir: &Path,
        program_index: u8,
        user_channel: SharedUserChannelPersistence,
    ) -> Result<Self> {
        // Overlap expensive Vulkan driver/device bring-up and gamepad enumeration
        // with keys, firmware, ROM decryption, and guest memory/exec setup so
        // cold & warm boot latency is bounded by `max(vk, rom+exec)` rather than
        // their sequential sum.
        let preinit_vulkan = match opts.cli_overrides.backend.as_deref() {
            Some(b)
                if b.eq_ignore_ascii_case("null")
                    || b.eq_ignore_ascii_case("opengl")
                    || b.eq_ignore_ascii_case("gl") =>
            {
                false
            }
            Some(_) => true,
            None => matches!(
                config.graphics_backend,
                ryujinx_common::configuration::GraphicsBackend::Vulkan
            ),
        };
        let vk_preinit = preinit_vulkan
            .then(|| {
                std::thread::Builder::new()
                    .name("vk-preinit".to_owned())
                    .spawn(|| {
                        VulkanRenderer::new_present_capable().or_else(|_| VulkanRenderer::new())
                    })
                    .ok()
            })
            .flatten();
        let hermetic_input = should_use_hermetic_input(&opts.harness, opts.exec_cap_ms);
        let gilrs_preinit = (!hermetic_input)
            .then(|| {
                std::thread::Builder::new()
                    .name("gilrs-preinit".to_owned())
                    .spawn(GilrsGamepadDriver::new)
                    .ok()
            })
            .flatten();

        let keys_dir = config.resolve_keys_dir(data_dir, opts.keys_dir.as_deref());
        let mut keys = match &keys_dir {
            Some(dir) => {
                load_key_set(dir).with_context(|| format!("load keys from {}", dir.display()))?
            }
            None => KeySet::new(),
        };

        let fw_dir = config.resolve_firmware_dir(data_dir, opts.firmware_dir.as_deref());
        let fw_cache_path = data_dir.join("system").join("fw_boot_cache.bin");
        let keys_for_fw = keys.clone();
        // Overlap single-pass / cached firmware loading with ROM parsing & ExeFS
        // decryption so boot latency is bounded by `max(fw, rom)` instead of their sum.
        let (fw_res, rom_res) = std::thread::scope(|s| {
            let fw_handle = s.spawn(|| -> Result<Option<FirmwareBootBundle>> {
                match &fw_dir {
                    Some(dir) if keys_dir.is_some() => Ok(Some(
                        load_firmware_assets(dir, &keys_for_fw, Some(&fw_cache_path))
                            .with_context(|| format!("load firmware from {}", dir.display()))?,
                    )),
                    _ => Ok(None),
                }
            });
            let rom = load_rom_and_storage(
                &opts.rom_path,
                opts.update_path.as_deref(),
                config,
                &mut keys,
                program_index,
            );
            let fw_joined = fw_handle
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("firmware loader thread panicked")));
            (fw_joined, rom)
        });
        let mut fw_bundle = fw_res?;
        let fw = fw_bundle.as_ref().map(|b| b.firmware.clone());
        let (mut app, mut rom_backing, romfs_storage) = rom_res?;

        let title_id = app.title_id;
        let tid_hex = format!("{title_id:016x}");
        let base_tid_hex = format!("{:016x}", title_id & !0xF);
        let (effective_cfg, effective_backend, effective_audio_backend) =
            opts.resolve_effective_config(config, data_dir, title_id);
        let config = &effective_cfg;

        // Apply enabled Atmosphere/Ryujinx ExeFS IPS/IPS32 and IPSwitch `.pchtxt` mod patches.
        let mod_dirs: Vec<PathBuf> = config
            .enabled_mods
            .get(&tid_hex)
            .or_else(|| config.enabled_mods.get(&base_tid_hex))
            .map_or_else(Vec::new, |mod_names| {
                let mods_root = EmulatorConfig::title_mods_dir(data_dir, title_id & !0xF);
                mod_names
                    .iter()
                    .map(|name| mods_root.join(name))
                    .filter(|p| p.is_dir())
                    .collect()
            });
        if !mod_dirs.is_empty() {
            let patched_ips = apply_ips_mod_patches(&mut app.program, &mod_dirs);
            if patched_ips > 0 {
                tracing::info!(title_id = %tid_hex, records = patched_ips, "applied ExeFS IPS mod patches");
            }
        }
        let global_exefs_patches = data_dir.join("mods/exefs_patches");
        let patched_pchtxt = apply_pchtxt_mod_patches(
            &mut app.program,
            &mod_dirs,
            global_exefs_patches
                .is_dir()
                .then_some(global_exefs_patches.as_path()),
        );
        if patched_pchtxt > 0 {
            tracing::info!(title_id = %tid_hex, records = patched_pchtxt, "applied ExeFS .pchtxt mod patches");
        }

        let title_name = app
            .control
            .as_ref()
            .and_then(|n| n.first_named_title())
            .map_or_else(
                || {
                    opts.rom_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("SwitchEmu")
                        .to_owned()
                },
                |t| t.name.clone(),
            );
        let rom_ext = opts
            .rom_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        let console_family = crate::compat_report::ConsoleFamily::detect(title_id, rom_ext);
        let is_switch2 = matches!(console_family, crate::compat_report::ConsoleFamily::Switch2);
        crate::crash_report::set_active_session_context(
            Some(title_id),
            Some(&title_name),
            Some(console_family),
            Some(&effective_backend),
        );

        let dram_gib = sanitize_dram_size_gib(config.dram_size_gib);
        let rtc_offset_secs = if config.match_system_time {
            0
        } else {
            config.custom_rtc_offset_secs
        };
        let display_version = app
            .control
            .as_ref()
            .map_or_else(String::new, |n| n.display_version().to_owned());
        let icon_jpeg = rom_backing.first().and_then(|mapped| {
            let bytes: &[u8] = (**mapped).as_ref();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut icon_keys = keys.clone();
                scan_package_metadata(&opts.rom_path, bytes, &mut icon_keys)
                    .and_then(|m| m.icon_jpeg)
            }))
            .ok()
            .flatten()
        });
        tracing::info!(
            title_id = format_args!("{title_id:016x}"),
            program_index,
            title = %title_name,
            version = %display_version,
            docked = config.docked_mode,
            res_scale = config.res_scale,
            aspect_ratio = ?config.aspect_ratio,
            vsync = ?config.vsync_mode,
            vram_mode = ?config.vram_usage_mode,
            dram_gib,
            rtc_offset_secs,
            per_game_profile = EmulatorConfig::has_game_override(data_dir, title_id),
            enable_all_cheats = opts.cli_overrides.enable_all_cheats,
            exec_cap_ms = ?opts.exec_cap_ms,
            "preparing emulation session"
        );

        let mut exec = SysmoduleExecutor::load_with_dram_gib(&app.program, dram_gib);
        let stop = exec.stop_handle();
        let pause = exec.pause_handle();
        if let Ok(mut uc) = user_channel.lock() {
            uc.set_restart_trigger(Some(Arc::clone(&stop)));
        }
        if config.enable_ptc && title_id != 0 {
            let pptc_path = data_dir
                .join("games")
                .join(format!("{title_id:016x}"))
                .join("cache")
                .join("cpu")
                .join("pptc.bin");
            exec.set_pptc_cache_path(Some(pptc_path));
        }
        let view = exec.space().memory_view();
        let res_scale = if config.target_4k && opts.cli_overrides.resolution_scale.is_none() {
            if is_switch2 {
                1.0
            } else if config.docked_mode {
                2.0
            } else {
                3.0
            }
        } else {
            sanitize_res_scale(config.res_scale)
        };
        let gfx_config = GraphicsConfig {
            res_scale,
            target_4k: config.target_4k && opts.cli_overrides.resolution_scale.is_none(),
            auto_performance_tune: config.auto_performance_tune,
            auto_target_fps: effective_auto_target_fps(
                config,
                opts.cli_overrides.auto_target_fps.is_some(),
            ),
            max_anisotropy: config.max_anisotropy,
            enable_texture_recompression: config.enable_texture_recompression,
            enable_macro_hle: config.enable_macro_hle,
            title_id: (title_id != 0).then(|| format!("{title_id:016x}")),
            cache_dir: Some(data_dir.to_path_buf()),
            enable_shader_cache: config.enable_shader_cache,
            enable_async_shader_compile: config.enable_async_shader_compile,
            skip_draw_while_compiling: config.skip_draw_while_compiling,
            vram_usage_mode: config.vram_usage_mode.to_gpu(),
            aspect_ratio: config.aspect_ratio,
            enable_spirv_compilation_on_vulkan: !effective_backend.eq_ignore_ascii_case("opengl"),
            ..GraphicsConfig::default()
        };
        let use_prepared_vulkan = !effective_backend.eq_ignore_ascii_case("null")
            && !effective_backend.eq_ignore_ascii_case("opengl")
            && !effective_backend.eq_ignore_ascii_case("gl");
        let (gpu, vulkan_window) = if use_prepared_vulkan {
            if let Some(handle) = vk_preinit {
                match handle.join() {
                    Ok(vk_res) => start_with_prepared_vulkan(vk_res, view.clone(), gfx_config),
                    Err(_) => {
                        start_with_backend_and_config(&effective_backend, view.clone(), gfx_config)
                    }
                }
            } else {
                start_with_backend_and_config(&effective_backend, view.clone(), gfx_config)
            }
        } else {
            // Per-game override switched away from Vulkan; discard speculative handle.
            drop(vk_preinit);
            start_with_backend_and_config(&effective_backend, view.clone(), gfx_config)
        };
        // Automatic tuning may start below the configured scale.
        let res_scale = gpu.effective_res_scale();

        if let Some(ref vw) = vulkan_window {
            apply_vulkan_window_settings(vw, config);
            vw.set_hud_enabled(config.show_hud);
            let vsync_label = match config.vsync_mode {
                ryujinx_common::configuration::VSyncMode::Switch => "Switch".to_owned(),
                ryujinx_common::configuration::VSyncMode::Unbounded => "Unbound".to_owned(),
                ryujinx_common::configuration::VSyncMode::Custom => {
                    format!("{}Hz", config.custom_vsync_interval)
                }
            };
            vw.update_hud_metadata(|m| {
                m.res_scale = res_scale;
                m.docked = config.docked_mode;
                m.vsync_label = vsync_label;
                m.turbo = false;
                m.turbo_multiplier = config.turbo_speed_multiplier;
                m.paused = false;
                "VULKAN".clone_into(&mut m.backend_label);
            });
        }

        let raw_audio_driver: Arc<dyn HardwareDeviceDriver> =
            if effective_audio_backend.eq_ignore_ascii_case("dummy") {
                Arc::new(ryujinx_audio::backends::DummyHardwareDeviceDriver::new_paced())
            } else {
                audio_driver_with_options(
                    (!config.audio_output_device.trim().is_empty())
                        .then_some(config.audio_output_device.as_str()),
                    config.audio_time_stretching,
                )
            };
        let (audio_driver, audio_metrics) = MetricsAudioDriver::wrap(raw_audio_driver);
        let audio_volume = config.audio_volume.clamp(0.0, 1.0);
        audio_driver.set_volume(audio_volume);

        let mut boot_config = fw
            .as_ref()
            .map_or_else(BootConfig::default, Firmware::boot_config);
        boot_config.use_host_clock = true;
        boot_config.clock_offset_secs = rtc_offset_secs;
        boot_config.data_root = data_dir.to_path_buf();
        boot_config.app_control = app.application_control();
        boot_config.system_language = Some(config.system_language.clone());
        boot_config.audio_driver = Arc::clone(&audio_driver);
        boot_config.audio_memory = Arc::new(GuestAudioMemory::new(view.clone()));
        if !config.active_profile.trim().is_empty() {
            boot_config.keyboard_default_text = Some(config.active_profile.trim().to_owned());
        }
        if !hermetic_input {
            let gamepad_res = gilrs_preinit.map_or_else(GilrsGamepadDriver::new, |h| {
                h.join().unwrap_or_else(|_| GilrsGamepadDriver::new())
            });
            if let Ok(driver) = gamepad_res {
                boot_config.gamepad_driver = Some(Arc::new(driver));
            }
        }
        boot_config.gpu_syncpoints = Some(gpu.syncpoints());
        boot_config.gpu_backend = Some(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        boot_config.user_channel = Some(Arc::clone(&user_channel));
        boot_config.gsv_video_decoder =
            Some(ryujinx_hle::gsv_video::ffmpeg_gsv_video_decoder_factory());
        boot_config.switch2 = is_switch2;

        let host = ServiceHost::boot(boot_config);
        host.set_docked(config.docked_mode);

        let hid_state = host.hid_state();
        let dsu_client = if !hermetic_input && config.dsu_enabled {
            match ryujinx_input::DsuMotionClient::start(
                &config.dsu_host,
                config.dsu_port,
                config.dsu_slot,
            ) {
                Ok(client) => {
                    tracing::info!(
                        host = %config.dsu_host,
                        port = config.dsu_port,
                        slot = config.dsu_slot,
                        "connected Cemuhook/DSU motion client"
                    );
                    Some(Arc::new(client))
                }
                Err(err) => {
                    tracing::warn!(
                        host = %config.dsu_host,
                        port = config.dsu_port,
                        error = %err,
                        "failed to start Cemuhook/DSU motion client"
                    );
                    None
                }
            }
        } else {
            None
        };
        {
            let mut hid = hid_state.lock();
            hid.keyboard_as_player1 = !hermetic_input && config.keyboard_as_player1;
            hid.stick_deadzone = config.stick_deadzone.clamp(0.0, 0.5);
            hid.gyro_sensitivity = config.gyro_sensitivity.clamp(0.1, 4.0);
            hid.rumble_strength = config.rumble_strength.clamp(0.0, 1.0);
            hid.mouse_panning_sensitivity = config.mouse_panning_sensitivity.clamp(0.1, 4.0);
            hid.dsu_slot = config.dsu_slot & 0x3;
            for (btn, key_name) in &config.keyboard_bindings {
                let _ = hid.keymap.apply_binding(btn, key_name);
            }
            if let Some(client) = dsu_client {
                hid.dsu_client = Some(client);
            }
        }

        // Load per-title Add-On Content (DLC) NSPs for `aoc:u` and `fsp-srv` cmd 202.
        let mut dlc_ids: Vec<u64> = Vec::new();
        let mut dlc_storages: std::collections::HashMap<u64, Arc<dyn DataStorage>> =
            std::collections::HashMap::new();
        let mut all_dlc_paths: Vec<PathBuf> = config
            .title_dlc
            .get(&tid_hex)
            .or_else(|| config.title_dlc.get(&base_tid_hex))
            .cloned()
            .unwrap_or_default();
        for p in &opts.dlc_paths {
            if !all_dlc_paths.contains(p) {
                all_dlc_paths.push(p.clone());
            }
        }
        for dlc_path in &all_dlc_paths {
            if !dlc_path.is_file() {
                continue;
            }
            match map_rom_file(dlc_path).and_then(|mapped| {
                let res = load_dlc_from_nsp((*mapped).as_ref(), &mut keys)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok((mapped, res))
            }) {
                Ok((mapped, (dlc_tid, romfs_loc))) => {
                    dlc_ids.push(dlc_tid);
                    if let Some(loc) = romfs_loc {
                        dlc_storages.insert(
                            dlc_tid,
                            Arc::new(NcaRomFsStorage::new(loc, Arc::clone(&mapped))),
                        );
                    }
                    rom_backing.push(mapped);
                    tracing::info!(
                        dlc_title_id = format_args!("{dlc_tid:016x}"),
                        path = %dlc_path.display(),
                        "mounted DLC package"
                    );
                }
                Err(err) => {
                    tracing::warn!(path = %dlc_path.display(), error = %err, "failed to mount DLC NSP");
                }
            }
        }
        if !dlc_ids.is_empty() {
            host.set_add_on_contents(dlc_ids);
        }

        let fw_loader: Option<SystemDataStorageLoader> = fw_bundle.take().map(|bundle| {
            if let Some(font) = bundle.shared_font {
                tracing::info!("loaded firmware shared fonts");
                host.set_shared_font(font);
            } else {
                tracing::warn!("firmware shared fonts not found");
            }
            if let Some(db) = bundle.time_zone_db {
                let _ = host.set_time_zone_database(
                    db.location_names,
                    db.blobs,
                    &config.system_time_zone,
                );
            }
            bundle.system_data_loader
        });

        if !dlc_storages.is_empty() || fw_loader.is_some() {
            let dlc_map = Arc::new(dlc_storages);
            let combined: SystemDataStorageLoader = Arc::new(move |storage_id, data_id| {
                if let Some(st) = dlc_map.get(&data_id) {
                    return Some(Arc::clone(st));
                }
                fw_loader
                    .as_ref()
                    .and_then(|loader| loader(storage_id, data_id))
            });
            host.set_system_data_loader(combined);
        }

        if let Some(storage) = romfs_storage {
            host.set_program_data_storage(storage);
        }

        let save_sizes = build_save_sizes(app.control.as_ref(), title_id);
        let _ = host.bind_application(title_id, &save_sizes);

        // Always attach Atmosphère Cheat Engine (`dmnt:cht`) for both Switch 1 &
        // Switch 2 titles so live `F2` hot-reload, GUI/Big Picture toggles, and
        // mid-game `.text` patching + JIT invalidation work seamlessly.
        let main_mod = app.program.main_module();
        let main_build_id = main_mod.map_or([0u8; 32], |m| m.build_id);
        let main_bid_hex = main_mod.map(ryujinx_hle::loader::LoadedModule::build_id_short_hex);
        let layout = exec.layout();
        let main_offset = main_mod.map_or(0u64, |m| m.offset as u64);
        let main_size = main_mod.map_or_else(|| app.program.size(), |m| m.size as u64);
        let main_base = layout.code_region_start.saturating_add(main_offset);
        let discovered_cheats = discover_title_cheats(data_dir, title_id, main_bid_hex.as_deref());
        let enabled_names = config
            .enabled_cheats
            .get(&tid_hex)
            .or_else(|| config.enabled_cheats.get(&base_tid_hex));
        let entries: Vec<CheatEntry> = discovered_cheats
            .iter()
            .filter(|c| !c.master)
            .map(|c| {
                let enabled = opts.cli_overrides.enable_all_cheats
                    || enabled_names.is_some_and(|list| list.iter().any(|n| n == &c.name));
                CheatEntry {
                    name: c.name.clone(),
                    enabled,
                }
            })
            .collect();
        let active_count = entries.iter().filter(|e| e.enabled).count();
        let master_count = discovered_cheats.iter().filter(|c| c.master).count();
        if !discovered_cheats.is_empty() {
            tracing::info!(
                title_id = %tid_hex,
                build_id = main_bid_hex.as_deref().unwrap_or(""),
                total_cheats = entries.len(),
                enabled_cheats = active_count,
                master_codes = master_count,
                "attached Atmosphère cheat engine (dmnt:cht)"
            );
        }
        let cheat_mgr = host.cheat_manager();
        cheat_mgr.lock().attach(
            CheatProcessMetadata {
                title_id,
                process_id: exec.pid(),
                build_id: main_build_id,
                main_module_address: main_base,
                main_module_size: main_size,
            },
            entries,
        );
        let regions = CheatMemoryRegions {
            main_base,
            heap_base: layout.heap_region_start,
            alias_base: layout.alias_region_start,
            aslr_base: layout.aslr_region_start,
            code_start: exec.image_base(),
            code_end: exec.image_end(),
        };
        let cheat_handle = Arc::new(CheatEngineHandle::start_with_options(
            discovered_cheats,
            regions,
            exec.space().memory_view(),
            cheat_mgr,
            Arc::clone(&hid_state),
            Some(CheatReloadSource {
                data_dir: data_dir.to_path_buf(),
                title_id,
                build_id_hex: main_bid_hex,
                enable_all: opts.cli_overrides.enable_all_cheats,
            }),
            Some(exec.jit_invalidator_handle()),
        ));
        // Execute master codes + enabled cheats synchronously before guest CPU
        // threads start so `.text` patches apply prior to initial JIT translation.
        cheat_handle.apply_once_sync();
        let cheat_engine = Some(cheat_handle);

        let gdb_server = if config.enable_gdb_stub {
            let target: Arc<dyn DebugTarget> = Arc::new(LiveProcessDebugTarget::new(
                !app.program.is_64bit,
                exec.pid(),
                view,
                Arc::clone(&pause),
            ));
            match GdbServer::start(config.gdb_port, target) {
                Ok(srv) => {
                    eprintln!("[gdb] listening on {}", srv.local_addr());
                    tracing::info!(addr = %srv.local_addr(), "started GDB Remote Serial Protocol debugger stub");
                    Some(srv)
                }
                Err(err) => {
                    tracing::warn!(port = config.gdb_port, error = %err, "failed to start GDB stub");
                    None
                }
            }
        } else {
            None
        };

        let amiibo = host.amiibo();
        let default_amiibo = config
            .selected_amiibo
            .as_deref()
            .and_then(|p| match AmiiboTag::load_from_file(p) {
                Ok(tag) => {
                    tracing::info!(
                        path = %p.display(),
                        name = %tag.nickname,
                        amiibo_id = %tag.amiibo_id_hex(),
                        "loaded selected Amiibo tag"
                    );
                    if opts.cli_overrides.amiibo_path.is_some() {
                        amiibo.lock().scan_tag(tag.clone());
                    }
                    Some(tag)
                }
                Err(err) => {
                    tracing::warn!(path = %p.display(), error = %err, "failed to load selected Amiibo");
                    None
                }
            })
            .unwrap_or_default();

        let displays = host.displays();
        let applet = host.applet();
        let compositor_control = Arc::new(compositor_control_for(config, is_switch2));
        let vsync = VsyncCompositor::start_for_displays_with_control(
            host.displays(),
            Arc::clone(&compositor_control),
        );

        let backend_name = if effective_backend.eq_ignore_ascii_case("null") {
            "Null".to_owned()
        } else if effective_backend.eq_ignore_ascii_case("opengl") && vulkan_window.is_none() {
            "OpenGL".to_owned()
        } else if vulkan_window.is_some() {
            "Vulkan".to_owned()
        } else {
            "Null".to_owned()
        };

        let mut harness = opts.harness.clone();
        if harness.single_screenshot.is_none() {
            harness.single_screenshot = parse_screenshot_env();
        }
        let input_recorder = SharedInputRecorder::new();
        if let Some(ref rec_path) = harness.record_input_script {
            input_recorder.start(rec_path.clone(), title_id, title_name.clone());
            tracing::info!(
                path = %rec_path.display(),
                title_id = %tid_hex,
                "armed live controller input recording"
            );
        }

        let discord = DiscordRpcGuard::start(
            config.enable_discord_rpc,
            title_name.clone(),
            backend_name.clone(),
            res_scale,
            config.docked_mode,
        );

        Ok(Self {
            title_id,
            title_name,
            display_version,
            is_switch2,
            icon_jpeg,
            backend_name,
            docked: config.docked_mode,
            res_scale,
            audio_volume,
            compositor_control,
            pause,
            hid_state,
            displays,
            amiibo,
            default_amiibo,
            applet,
            audio_driver,
            audio_metrics,
            gpu,
            vulkan_window,
            stop,
            user_channel,
            final_shot_req: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cheats: cheat_engine,
            input_recorder,
            harness,
            exec,
            host,
            _vsync: vsync,
            _gdb: gdb_server,
            _discord: discord,
            _rom_backing: rom_backing,
        })
    }

    /// Runs the prepared session to completion (blocking until guest exits or
    /// execution cap expires). `input_sampler` feeds live input to the recorder.
    #[must_use]
    pub fn run_blocking(mut self, input_sampler: InputSampler) -> RunReport {
        let start = std::time::Instant::now();
        self.input_recorder.reset_origin(start);
        let title_id = self.title_id;
        let title_name = self.title_name;
        let gpu = Arc::clone(&self.gpu);
        let audio_metrics = Arc::clone(&self.audio_metrics);
        let input_recorder = self.input_recorder;
        let monitor_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let monitor_handle = spawn_monitor(
            self.harness,
            Arc::clone(&gpu),
            self.vulkan_window.as_ref().map(Arc::clone),
            Arc::clone(&self.hid_state),
            input_sampler.monitor_recorder(&input_recorder),
            Arc::clone(&monitor_done),
            Arc::clone(&self.final_shot_req),
        );

        // Initiate GPU shutdown before `run_threaded` joins guest host threads
        // so any thread blocked inside `svcSendSyncRequest` -> `nvdrv` ->
        // `wait_sync` unblocks immediately on `svcBreak` or external stop.
        // Subsequent `gpu.stop()` calls are idempotent and serialized.
        let on_stop_gpu = Arc::clone(&gpu);
        let on_stop_monitor_done = Arc::clone(&monitor_done);
        self.exec.set_on_stop(Some(Arc::new(move || {
            on_stop_monitor_done.store(true, std::sync::atomic::Ordering::Release);
            on_stop_gpu.stop();
        })));

        let (reason, _space) = self.exec.run_threaded(self.host.into_server());
        monitor_done.store(true, std::sync::atomic::Ordering::Release);
        let harness_outcome = monitor_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        match input_recorder.stop_and_flush() {
            Ok(Some(summary)) => {
                tracing::info!(
                    path = %summary.path.display(),
                    events = summary.event_count,
                    duration_ms = summary.duration_ms,
                    "saved recorded input replay script"
                );
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "failed to save recorded input replay script");
            }
        }
        let presented = gpu.presented_frames();
        let elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        gpu.stop();
        let frame_timestamps_us = gpu.frame_timestamps_us();
        RunReport {
            title_id,
            title_name,
            exit_reason: reason,
            presented_frames: presented,
            elapsed_ms,
            audio: audio_metrics.snapshot(),
            harness: harness_outcome,
            frame_timestamps_us,
        }
    }

    /// Spawns the CPU execution loop on a background worker thread, returning
    /// the join handle so a native window event loop can run on the main thread.
    ///
    /// # Errors
    ///
    /// Returns an error if the OS refuses to spawn the emulation thread.
    pub fn spawn(self, input_sampler: InputSampler) -> Result<std::thread::JoinHandle<RunReport>> {
        std::thread::Builder::new()
            .name("SwitchEmu.Emulation".to_owned())
            .spawn(move || self.run_blocking(input_sampler))
            .context("spawn emulation thread")
    }
}

/// How long a session that was told to stop may take to save its caches and exit.
pub const SESSION_STOP_TIMEOUT: Duration = Duration::from_secs(15);

/// Runs a ROM headlessly (with optional wall-clock timeout via `exec_cap_ms`).
///
/// # Errors
///
/// Returns an error if preparing or running the ROM fails.
#[allow(clippy::too_many_lines)]
pub fn run_headless(
    opts: &LaunchOptions,
    config: &EmulatorConfig,
    data_dir: &Path,
) -> Result<RunReport> {
    let start = std::time::Instant::now();
    let deadline = opts.exec_cap_ms.map(|ms| start + Duration::from_millis(ms));
    let report_json_path = opts.harness.report_json.clone();
    let bench_start_ms = opts.harness.bench_start_ms;
    let bench_start_frame = opts.harness.bench_start_frame;
    let frametime_csv_path = opts.harness.frametime_csv.clone();
    let user_channel = Arc::new(std::sync::Mutex::new(UserChannelPersistence::new()));

    let mut program_index = 0u8;
    let mut total_presented = 0u64;
    let mut total_audio = AudioMetricsSnapshot::default();
    let mut total_screenshots = Vec::new();
    let mut total_input_ticks = 0u64;
    let mut total_peak_ram_mb = 0u64;
    let mut total_timestamps_us = Vec::new();

    let report = loop {
        let mut iter_opts = opts.clone();
        iter_opts.harness.shot_seq_start = u64::try_from(total_screenshots.len()).unwrap_or(0);
        let session = PreparedSession::prepare_with_program_index(
            &iter_opts,
            config,
            data_dir,
            program_index,
            Arc::clone(&user_channel),
        )?;
        let last_title_id = session.title_id;
        let last_title_name = session.title_name.clone();
        let gpu = Arc::clone(&session.gpu);
        let audio_metrics = Arc::clone(&session.audio_metrics);
        let final_shot_req = Arc::clone(&session.final_shot_req);
        let input_recorder = session.input_recorder.clone();
        let has_shot_dir = session.harness.screenshot_dir.is_some();

        let iter_report = if let Some(overall_deadline) = deadline {
            let stop = Arc::clone(&session.stop);
            let handle = session.spawn(InputSampler::Monitor)?;
            while !handle.is_finished() && std::time::Instant::now() < overall_deadline {
                std::thread::sleep(Duration::from_millis(25));
            }
            if handle.is_finished() {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("emulation thread panicked"))?
            } else {
                if has_shot_dir && gpu.presented_frames() > 0 {
                    final_shot_req.store(true, std::sync::atomic::Ordering::Release);
                    let shot_wait = std::time::Instant::now() + Duration::from_millis(750);
                    while !handle.is_finished() && std::time::Instant::now() < shot_wait {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                }
                if let Ok(Some(summary)) = input_recorder.stop_and_flush() {
                    tracing::info!(
                        path = %summary.path.display(),
                        events = summary.event_count,
                        duration_ms = summary.duration_ms,
                        "saved recorded input replay script on timeout"
                    );
                }
                stop.store(true, std::sync::atomic::Ordering::Release);
                let grace = std::time::Instant::now() + SESSION_STOP_TIMEOUT;
                while !handle.is_finished() && std::time::Instant::now() < grace {
                    std::thread::sleep(Duration::from_millis(10));
                }
                if handle.is_finished() {
                    if let Ok(mut rep) = handle.join() {
                        if matches!(rep.exit_reason, ExitReason::Returned) {
                            rep.exit_reason = ExitReason::BudgetExhausted;
                        }
                        rep
                    } else {
                        let presented = gpu.presented_frames();
                        gpu.stop();
                        let frame_timestamps_us = gpu.frame_timestamps_us();
                        RunReport {
                            title_id: last_title_id,
                            title_name: last_title_name.clone(),
                            exit_reason: ExitReason::BudgetExhausted,
                            presented_frames: presented,
                            elapsed_ms: u64::try_from(start.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            audio: audio_metrics.snapshot(),
                            harness: HarnessOutcome::default(),
                            frame_timestamps_us,
                        }
                    }
                } else {
                    let presented = gpu.presented_frames();
                    gpu.stop();
                    // If `Ryujinx.Emulation` was only blocked inside `gpu.stop()`
                    // waiting for `gal-render` shader compilation, give it a brief
                    // moment to return its complete `RunReport` (with screenshots).
                    let post_grace = std::time::Instant::now() + Duration::from_secs(2);
                    while !handle.is_finished() && std::time::Instant::now() < post_grace {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    if handle.is_finished() {
                        if let Ok(mut rep) = handle.join() {
                            if matches!(rep.exit_reason, ExitReason::Returned) {
                                rep.exit_reason = ExitReason::BudgetExhausted;
                            }
                            rep
                        } else {
                            let frame_timestamps_us = gpu.frame_timestamps_us();
                            RunReport {
                                title_id: last_title_id,
                                title_name: last_title_name.clone(),
                                exit_reason: ExitReason::BudgetExhausted,
                                presented_frames: presented,
                                elapsed_ms: u64::try_from(start.elapsed().as_millis())
                                    .unwrap_or(u64::MAX),
                                audio: audio_metrics.snapshot(),
                                harness: HarnessOutcome::default(),
                                frame_timestamps_us,
                            }
                        }
                    } else {
                        let frame_timestamps_us = gpu.frame_timestamps_us();
                        RunReport {
                            title_id: last_title_id,
                            title_name: last_title_name.clone(),
                            exit_reason: ExitReason::BudgetExhausted,
                            presented_frames: presented,
                            elapsed_ms: u64::try_from(start.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            audio: audio_metrics.snapshot(),
                            harness: HarnessOutcome::default(),
                            frame_timestamps_us,
                        }
                    }
                }
            }
        } else {
            session.run_blocking(InputSampler::Monitor)
        };

        total_presented = total_presented.saturating_add(iter_report.presented_frames);
        total_audio.sessions_opened = total_audio
            .sessions_opened
            .saturating_add(iter_report.audio.sessions_opened);
        total_audio.buffers_queued = total_audio
            .buffers_queued
            .saturating_add(iter_report.audio.buffers_queued);
        total_audio.non_silent_buffers = total_audio
            .non_silent_buffers
            .saturating_add(iter_report.audio.non_silent_buffers);
        total_audio.bytes_queued = total_audio
            .bytes_queued
            .saturating_add(iter_report.audio.bytes_queued);
        total_audio.total_samples = total_audio
            .total_samples
            .saturating_add(iter_report.audio.total_samples);
        total_audio.clipped_samples = total_audio
            .clipped_samples
            .saturating_add(iter_report.audio.clipped_samples);
        total_audio.nan_or_inf_samples = total_audio
            .nan_or_inf_samples
            .saturating_add(iter_report.audio.nan_or_inf_samples);
        total_audio.peak_abs = total_audio.peak_abs.max(iter_report.audio.peak_abs);
        total_audio.max_dc_offset = total_audio
            .max_dc_offset
            .max(iter_report.audio.max_dc_offset);
        total_audio.max_gap_ms = total_audio.max_gap_ms.max(iter_report.audio.max_gap_ms);
        total_audio.underrun_gaps = total_audio
            .underrun_gaps
            .saturating_add(iter_report.audio.underrun_gaps);
        if iter_report.audio.sample_rate != 0 {
            total_audio.sample_rate = iter_report.audio.sample_rate;
        }
        if iter_report.audio.channel_count != 0 {
            total_audio.channel_count = iter_report.audio.channel_count;
        }
        if iter_report.audio.non_silent_buffers > 0 || total_audio.rms_db == 0.0 {
            total_audio.rms_db = iter_report.audio.rms_db;
        }
        total_screenshots.extend(iter_report.harness.screenshots);
        total_input_ticks =
            total_input_ticks.saturating_add(iter_report.harness.input_active_ticks);
        total_peak_ram_mb = total_peak_ram_mb.max(iter_report.harness.peak_ram_mb);
        total_timestamps_us.extend(iter_report.frame_timestamps_us);

        let next_program = user_channel
            .lock()
            .ok()
            .and_then(|mut uc| uc.take_pending_restart());
        let time_remaining = deadline.is_none_or(|d| std::time::Instant::now() < d);
        if let Some(next_idx) = next_program.filter(|_| time_remaining) {
            program_index = u8::try_from(next_idx).unwrap_or(0);
            tracing::info!(
                program_index,
                "ExecuteProgram requested relaunch into sub-program"
            );
            continue;
        }
        break RunReport {
            title_id: last_title_id,
            title_name: last_title_name,
            exit_reason: iter_report.exit_reason,
            presented_frames: total_presented,
            elapsed_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            audio: total_audio,
            harness: HarnessOutcome {
                screenshots: total_screenshots,
                input_active_ticks: total_input_ticks,
                peak_ram_mb: total_peak_ram_mb,
            },
            frame_timestamps_us: total_timestamps_us,
        };
    };

    if let Some(ref csv_path) = frametime_csv_path {
        write_frametime_csv(csv_path, &report.frame_timestamps_us)?;
    }

    if let Some(ref json_path) = report_json_path {
        #[allow(clippy::cast_precision_loss)]
        let avg_fps = if report.elapsed_ms > 0 {
            (report.presented_frames as f64) * 1000.0 / (report.elapsed_ms as f64)
        } else {
            0.0
        };
        let in_game_stats = if bench_start_ms.is_some() || bench_start_frame.is_some() {
            compute_in_game_stats(
                &report.frame_timestamps_us,
                bench_start_ms,
                bench_start_frame,
                report.harness.peak_ram_mb,
            )
        } else {
            None
        };
        let json_report = TestRunReport {
            title_id: format!("{:016x}", report.title_id),
            title_name: report.title_name.clone(),
            exit_reason: format!("{:?}", report.exit_reason),
            presented_frames: report.presented_frames,
            elapsed_ms: report.elapsed_ms,
            avg_fps,
            in_game_stats,
            audio: report.audio,
            screenshots: report.harness.screenshots.clone(),
            input_active_ticks: report.harness.input_active_ticks,
        };
        write_report_json(json_path, &json_report)?;
    }

    Ok(report)
}

/// The frame rate Auto-Adjust Performance aims for: `config.auto_target_fps`,
/// whatever the `VSync` mode. A slower Custom refresh rate caps the title below it
/// though, and lowering the resolution cannot change that, so aim for the cap
/// instead unless the target was given `explicit`ly on the command line.
fn effective_auto_target_fps(config: &EmulatorConfig, explicit: bool) -> u32 {
    let target = crate::config::sanitize_auto_target_fps(config.auto_target_fps);
    if explicit || config.vsync_mode != ryujinx_common::configuration::VSyncMode::Custom {
        return target;
    }
    target.min(crate::config::sanitize_auto_target_fps(
        config.custom_vsync_interval,
    ))
}

/// The live `VSync` / Turbo control block for a title, pacing at the default refresh
/// rate of its console: 60 Hz, which `set_native_refresh_hz` can raise live up to
/// the 120 Hz of a Switch 2.
fn compositor_control_for(config: &EmulatorConfig, is_switch2: bool) -> CompositorControl {
    CompositorControl::with_native_refresh_hz(
        config.vsync_mode,
        VsyncCompositor::native_refresh_hz(is_switch2),
        config.custom_vsync_interval,
        config.turbo_speed_multiplier,
    )
}

fn apply_vulkan_window_settings(vw: &VulkanWindow, config: &EmulatorConfig) {
    let gal_vsync = match config.vsync_mode {
        ryujinx_common::configuration::VSyncMode::Switch => ryujinx_graphics_gal::VSyncMode::Switch,
        // Above 60 Hz (e.g. Switch 2's 120 Hz target), bypass host swapchain FIFO
        // so a 60 Hz desktop monitor cannot cap `VsyncCompositor`'s precision pacer.
        ryujinx_common::configuration::VSyncMode::Custom if config.custom_vsync_interval <= 60 => {
            ryujinx_graphics_gal::VSyncMode::Switch
        }
        ryujinx_common::configuration::VSyncMode::Custom
        | ryujinx_common::configuration::VSyncMode::Unbounded => {
            ryujinx_graphics_gal::VSyncMode::Unbounded
        }
    };
    vw.change_vsync_mode(gal_vsync);
    vw.set_anti_aliasing(config.anti_aliasing);
    vw.set_scaling_filter(config.scaling_filter);
    let sharpness =
        f32::from(i16::try_from(config.scaling_filter_level.clamp(0, 100)).unwrap_or(80));
    vw.set_scaling_filter_level(sharpness);
}

fn build_save_sizes(
    nacp: Option<&ryujinx_libhac::nacp::Nacp>,
    title_id: u64,
) -> ApplicationSaveSizes {
    let to_i64 = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    let mut sizes = nacp.map_or_else(ApplicationSaveSizes::default, |n| ApplicationSaveSizes {
        save_data_owner_id: n.save_data_owner_id(),
        user_account_save_data_size: to_i64(n.user_account_save_data_size()),
        user_account_save_data_journal_size: to_i64(n.user_account_save_data_journal_size()),
        device_save_data_size: to_i64(n.device_save_data_size()),
        device_save_data_journal_size: to_i64(n.device_save_data_journal_size()),
        bcat_delivery_cache_storage_size: to_i64(n.bcat_delivery_cache_storage_size()),
        temporary_storage_size: to_i64(n.temporary_storage_size()),
        cache_storage_size: to_i64(n.cache_storage_size()),
        cache_storage_journal_size: to_i64(n.cache_storage_journal_size()),
    });
    // Switch 2 (`0x04...`) packages may omit or extend `control.nacp` fields;
    // ensure temporary, device, and cache storage partitions exist up front.
    if (title_id >> 56) == 0x04 {
        if sizes.user_account_save_data_size == 0 {
            sizes.user_account_save_data_size = 64 * 1024 * 1024;
            sizes.user_account_save_data_journal_size = 32 * 1024 * 1024;
        }
        if sizes.temporary_storage_size == 0 {
            sizes.temporary_storage_size = 64 * 1024 * 1024;
        }
        if sizes.device_save_data_size == 0 {
            sizes.device_save_data_size = 16 * 1024 * 1024;
            sizes.device_save_data_journal_size = 16 * 1024 * 1024;
        }
        if sizes.cache_storage_size == 0 {
            sizes.cache_storage_size = 64 * 1024 * 1024;
            sizes.cache_storage_journal_size = 16 * 1024 * 1024;
        }
    }
    sizes
}

type LoadedRomBundle = (
    ApplicationImage,
    Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>,
    Option<Arc<dyn DataStorage>>,
);

/// Auto-detects ROM format (`.nsp`, `.xci`, `.nsz`, `.nro`, `.nso`), applies
/// any configured or explicit update `.nsp` via BKTR, and constructs the right
/// on-demand [`DataStorage`] for `RomFS`.
fn load_rom_and_storage(
    rom_path: &Path,
    explicit_update: Option<&Path>,
    config: &EmulatorConfig,
    keys: &mut KeySet,
    program_index: u8,
) -> Result<LoadedRomBundle> {
    let ext = rom_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let base_map = map_rom_file(rom_path)?;
    let base_bytes: &[u8] = (*base_map).as_ref();

    // Check configured per-title update if no explicit `--update` was passed.
    let resolved_update: Option<PathBuf> = explicit_update.map(Path::to_path_buf).or_else(|| {
        let meta = scan_package_metadata(rom_path, base_bytes, keys)?;
        let key = format!("{:016x}", meta.title_id);
        config.title_updates.get(&key).cloned()
    });

    if let Some(ref upd_path) = resolved_update {
        if matches!(ext.as_str(), "nsp" | "xci" | "nsz") && upd_path.is_file() {
            let upd_map = map_rom_file(upd_path)?;
            let upd_bytes: &[u8] = (*upd_map).as_ref();
            let app = load_application_with_update_at_index(
                base_bytes,
                ext == "xci",
                upd_bytes,
                keys,
                0,
                program_index,
            )
            .with_context(|| {
                format!(
                    "load {} (program {program_index}) with update {}",
                    rom_path.display(),
                    upd_path.display()
                )
            })?;
            let storage: Option<Arc<dyn DataStorage>> = if let Some(bktr) = app.bktr_romfs.clone() {
                Some(Arc::new(BktrRomFsStorage::new(
                    bktr,
                    Arc::clone(&base_map),
                    Arc::clone(&upd_map),
                )))
            } else if let Some(ncz_loc) = app.ncz_romfs.clone() {
                let pkg_map = if app.romfs_from_update {
                    Arc::clone(&upd_map)
                } else {
                    Arc::clone(&base_map)
                };
                Some(Arc::new(NczRomFsStorage::new(ncz_loc, pkg_map)))
            } else {
                let pkg_map = if app.romfs_from_update {
                    Arc::clone(&upd_map)
                } else {
                    Arc::clone(&base_map)
                };
                app.romfs
                    .clone()
                    .map(|loc| Arc::new(NcaRomFsStorage::new(loc, pkg_map)) as Arc<dyn DataStorage>)
            };
            return Ok((app, vec![base_map, upd_map], storage));
        }
    }

    let sniffed = if base_bytes.get(0x0..0x4) == Some(b"NUP\x01") {
        "nup"
    } else if base_bytes.get(0x100..0x104) == Some(b"HEAD") {
        "xci"
    } else if base_bytes.get(0x10..0x14) == Some(b"NRO0") {
        "nro"
    } else if base_bytes.get(0x0..0x4) == Some(b"NSO0") {
        "nso"
    } else if base_bytes.get(0x0..0x4) == Some(b"PFS0") && ext != "nsz" {
        "nsp"
    } else {
        ext.as_str()
    };

    let app = match sniffed {
        "nup" => load_application_from_nup(base_bytes, 0)?,
        "nsp" => load_application_from_nsp_at_index(base_bytes, keys, 0, program_index).or_else(
            |nsp_err| {
                load_application_from_nsz_at_index(base_bytes, keys, 0, program_index)
                    .map_err(|_| nsp_err)
            },
        )?,
        "xci" => load_application_from_xci_at_index(base_bytes, keys, 0, program_index)?,
        "nsz" => load_application_from_nsz_at_index(base_bytes, keys, 0, program_index)?,
        "nro" => load_application_from_nro(base_bytes, 0)?,
        "nso" => load_application_from_nso(base_bytes, 0)?,
        other => anyhow::bail!("unsupported ROM format '.{other}'"),
    };

    let mut retain_base_map = true;
    let storage: Option<Arc<dyn DataStorage>> = if let Some(bktr) = app.bktr_romfs.clone() {
        // Bundled Patch CNMT inside a revised retail XCI (Rev 1..Rev N) or
        // Super-XCI/Super-NSP layers its BKTR update NCA over the base NCA
        // within the same mapped package.
        Some(Arc::new(BktrRomFsStorage::new(
            bktr,
            Arc::clone(&base_map),
            Arc::clone(&base_map),
        )))
    } else if let Some(loc) = app.romfs.clone() {
        Some(Arc::new(NcaRomFsStorage::new(loc, Arc::clone(&base_map))))
    } else if let Some(loc) = app.ncz_romfs.clone() {
        Some(Arc::new(NczRomFsStorage::new(loc, Arc::clone(&base_map))))
    } else if let Some(loc) = app.nup_romfs.clone() {
        // Serve `.nup` RomFS via positioned file I/O and drop the multi-GB mmap
        // immediately so 15-30 GiB Switch 2 ROMs never bloat process WorkingSet.
        Some(
            NupRomFsStorage::from_path(loc.clone(), rom_path).map_or_else(
                |_| {
                    Arc::new(NupRomFsStorage::new(loc, Arc::clone(&base_map)))
                        as Arc<dyn DataStorage>
                },
                |storage| {
                    retain_base_map = false;
                    Arc::new(storage) as Arc<dyn DataStorage>
                },
            ),
        )
    } else {
        app.slice_romfs.map(|(off, len)| {
            Arc::new(SliceRomFsStorage::new(off, len, Arc::clone(&base_map)))
                as Arc<dyn DataStorage>
        })
    };

    let retained = if retain_base_map {
        vec![base_map]
    } else {
        drop(base_map);
        Vec::new()
    };
    Ok((app, retained, storage))
}

/// Parses `RYUJINX_SCREENSHOT` as either `<path>` (captures frame 1) or
/// `<frame>:<path>` (captures the requested 1-indexed presented frame).
fn parse_screenshot_env() -> Option<(u64, PathBuf)> {
    let raw = std::env::var("RYUJINX_SCREENSHOT").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        if let Ok(frame) = prefix.parse::<u64>() {
            return Some((frame.max(1), PathBuf::from(rest)));
        }
    }
    Some((1, PathBuf::from(trimmed)))
}

/// Writes a captured Vulkan/GAL screenshot frame to `path` as an RGBA8 PNG,
/// applying BGRA->RGBA channel swizzle and `flip_x`/`flip_y` orientation.
///
/// # Errors
///
/// Returns an error if the image dimensions are invalid or PNG encoding fails.
pub fn save_screenshot_png(
    shot: &ryujinx_graphics_gal::ScreenCaptureImageInfo,
    path: &Path,
) -> Result<()> {
    let width = u32::try_from(shot.width).context("screenshot width must be non-negative")?;
    let height = u32::try_from(shot.height).context("screenshot height must be non-negative")?;
    if width == 0 || height == 0 {
        anyhow::bail!("screenshot has empty dimensions {width}x{height}");
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .context("screenshot buffer size overflow")?;
    anyhow::ensure!(
        shot.data.len() >= expected,
        "screenshot buffer truncated: {} < {expected}",
        shot.data.len()
    );
    let mut rgba = shot.data[..expected].to_vec();
    for px in rgba.chunks_exact_mut(4) {
        if shot.is_bgra {
            px.swap(0, 2);
        }
        // Switch NvFlinger display scanout composites onto an opaque screen;
        // force alpha to 255 so alpha-0 cleared backgrounds save as solid black.
        px[3] = 255;
    }
    let mut img = image::RgbaImage::from_raw(width, height, rgba)
        .context("construct RGBA image from screenshot buffer")?;
    if shot.flip_x {
        image::imageops::flip_horizontal_in_place(&mut img);
    }
    if shot.flip_y {
        image::imageops::flip_vertical_in_place(&mut img);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create screenshot dir {}", parent.display()))?;
        }
    }
    img.save(path)
        .with_context(|| format!("write screenshot {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ryujinx_common::configuration::{GraphicsBackend, VSyncMode};

    use super::{
        CliOverrides, LaunchOptions, VsyncCompositor, compositor_control_for,
        effective_auto_target_fps,
    };
    use crate::config::{EmulatorConfig, GameConfigOverride};
    use crate::test_harness::TestHarnessConfig;

    #[test]
    fn custom_vsync_does_not_raise_the_auto_tune_target() {
        let config = |vsync_mode, custom_vsync_interval, auto_target_fps| EmulatorConfig {
            vsync_mode,
            custom_vsync_interval,
            auto_target_fps,
            ..EmulatorConfig::default()
        };
        for target in [30, 60, 90, 120] {
            assert_eq!(
                effective_auto_target_fps(&config(VSyncMode::Custom, 120, target), false),
                target
            );
        }
        // A title capped at 60 Hz would never reach 120 FPS, however low the resolution.
        let capped = config(VSyncMode::Custom, 60, 120);
        assert_eq!(effective_auto_target_fps(&capped, false), 60);
        assert_eq!(effective_auto_target_fps(&capped, true), 120);
        for vsync_mode in [VSyncMode::Switch, VSyncMode::Unbounded] {
            assert_eq!(
                effective_auto_target_fps(&config(vsync_mode, 60, 120), false),
                120
            );
        }
    }

    #[test]
    fn switch2_titles_default_to_60_hz_and_switch_live_to_120_hz() {
        let config = EmulatorConfig {
            custom_vsync_interval: 90,
            ..EmulatorConfig::default()
        };
        for is_switch2 in [false, true] {
            let control = compositor_control_for(&config, is_switch2);
            assert_eq!(control.vsync_mode(), VSyncMode::Switch);
            assert_eq!(control.native_refresh_hz(), 60);
            assert_eq!(control.custom_vsync_hz(), 90);
            assert_eq!(control.effective_pacing(), (false, 16_666_667));

            control.set_native_refresh_hz(VsyncCompositor::SWITCH2_MAX_REFRESH_HZ);
            assert_eq!(control.native_refresh_hz(), 120);
            assert_eq!(control.effective_pacing(), (false, 8_333_333));
        }
    }

    #[test]
    fn effective_config_precedence_global_per_game_cli() {
        let dir = std::env::temp_dir().join(format!("ryujinx_prec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tid = 0x0100_1234_5678_0000_u64;
        let global = EmulatorConfig::default(); // docked=true, res_scale=1.0, vsync=Switch
        let ov = GameConfigOverride {
            docked_mode: Some(false),
            res_scale: Some(2.0),
            vsync_mode: Some(VSyncMode::Unbounded),
            graphics_backend: Some(GraphicsBackend::OpenGl),
            ..GameConfigOverride::default()
        };
        ov.save(&dir, tid).unwrap();

        let opts = LaunchOptions {
            rom_path: PathBuf::from("game.nsp"),
            update_path: None,
            dlc_paths: Vec::new(),
            fullscreen: false,
            exec_cap_ms: None,
            firmware_dir: None,
            keys_dir: None,
            harness: TestHarnessConfig::default(),
            cli_overrides: CliOverrides {
                resolution_scale: Some(1.5),        // CLI beats per-game 2.0
                backend: Some("vulkan".to_owned()), // CLI beats per-game OpenGL
                ..CliOverrides::default()
            },
        };
        let (eff, backend, audio) = opts.resolve_effective_config(&global, &dir, tid);
        assert!(!eff.docked_mode); // per-game beats global
        assert_eq!(eff.vsync_mode, VSyncMode::Unbounded); // per-game beats global
        assert!((eff.res_scale - 1.5).abs() < 1e-5); // CLI beats per-game
        assert_eq!(backend, "vulkan"); // CLI beats per-game
        assert_eq!(audio, "cpal"); // global inherited

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_rom_package_validates_nso_magic_and_rejects_corrupt_header() {
        let dir = std::env::temp_dir().join(format!("ryujinx_verify_rom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good_nso = dir.join("homebrew.nso");
        let mut nso_bytes = vec![0u8; 0x100];
        nso_bytes[0..4].copy_from_slice(b"NSO0");
        std::fs::write(&good_nso, &nso_bytes).unwrap();
        let ok_rep = super::verify_rom_package(&good_nso, None).expect("verify nso");
        assert!(
            ok_rep.is_valid(),
            "valid NSO header must pass: {:?}",
            ok_rep.issues
        );
        assert_eq!(ok_rep.sha256_hex.len(), 64);

        let bad_nup = dir.join("corrupt.nup");
        std::fs::write(&bad_nup, b"BAD!0123456789abcdef").unwrap();
        let bad_rep = super::verify_rom_package(&bad_nup, None).expect("verify corrupt nup");
        assert!(!bad_rep.is_valid());
        assert!(!bad_rep.magic_valid);
        assert_ne!(bad_rep.issues, [] as [String; 0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_input_script_disables_hermetic_input_even_with_exec_cap() {
        let mut harness = TestHarnessConfig::default();
        assert!(!super::should_use_hermetic_input(&harness, None));
        assert!(super::should_use_hermetic_input(&harness, Some(10_000)));

        harness.record_input_script = Some(PathBuf::from("replay.txt"));
        assert!(!super::should_use_hermetic_input(&harness, None));
        assert!(!super::should_use_hermetic_input(&harness, Some(10_000)));
    }
}
