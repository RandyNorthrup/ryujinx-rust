// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Persistent `SwitchEmu` configuration (`Config.json`) and
//! firmware/key/mod/cheat installation utilities.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ryujinx_common::configuration::{
    AntiAliasing, AppDataManager, AspectRatio, GraphicsBackend, LaunchMode, ScalingFilter,
    VSyncMode,
};
use serde::{Deserialize, Serialize};

pub use crate::updater::UpdateChannel;

/// Minimum supported internal resolution scale (`0.5x` handheld/low-power).
pub const MIN_RES_SCALE: f32 = 0.5;
/// Maximum supported internal resolution scale (`8.0x` 8K+ supersampling).
pub const MAX_RES_SCALE: f32 = 8.0;
/// Preset resolution scale multipliers surfaced in the UI.
pub const RES_SCALE_PRESETS: &[f32] = &[0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
/// Preset custom target refresh rates in Hz (including Switch 2's 120 Hz max).
pub const REFRESH_RATE_PRESETS: &[u32] = &[30, 60, 120, 144, 240];

/// Persistent VRAM texture-cache eviction policy (`Config.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramUsageModeConfig {
    /// Strict eviction for 2-4 GiB GPUs / handhelds (prevents OOM).
    Conservative,
    /// Default balanced eviction budget.
    #[default]
    Balanced,
    /// Relaxed 1.5x budget for 8+ GiB discrete GPUs.
    Aggressive,
    /// High-End / Leak-Guarded 2x budget (max 12 GiB).
    HighEnd,
}

impl VramUsageModeConfig {
    /// Converts to the GPU layer's [`ryujinx_hle::gpu_executor::VramUsageMode`].
    #[must_use]
    pub const fn to_gpu(self) -> ryujinx_hle::gpu_executor::VramUsageMode {
        match self {
            Self::Conservative => ryujinx_hle::gpu_executor::VramUsageMode::Conservative,
            Self::Balanced => ryujinx_hle::gpu_executor::VramUsageMode::Balanced,
            Self::Aggressive => ryujinx_hle::gpu_executor::VramUsageMode::Aggressive,
            Self::HighEnd => ryujinx_hle::gpu_executor::VramUsageMode::HighEnd,
        }
    }

    /// Converts from the GPU layer's [`ryujinx_hle::gpu_executor::VramUsageMode`].
    #[must_use]
    pub const fn from_gpu(mode: ryujinx_hle::gpu_executor::VramUsageMode) -> Self {
        match mode {
            ryujinx_hle::gpu_executor::VramUsageMode::Conservative => Self::Conservative,
            ryujinx_hle::gpu_executor::VramUsageMode::Balanced => Self::Balanced,
            ryujinx_hle::gpu_executor::VramUsageMode::Aggressive => Self::Aggressive,
            ryujinx_hle::gpu_executor::VramUsageMode::HighEnd => Self::HighEnd,
        }
    }
}

/// Supported Switch DRAM sizes (`4`, `6`, `8`, or `12` GiB).
pub const DRAM_SIZE_OPTIONS: &[u32] = &[4, 6, 8, 12];

/// Normalizes a DRAM size in GiB to one of the supported arrangements (`4`, `6`, `8`, `12`).
#[must_use]
pub const fn sanitize_dram_size_gib(gib: u32) -> u32 {
    match gib {
        4 => 4,
        6 => 6,
        12 => 12,
        _ => 8,
    }
}

/// Sanitizes a resolution scale factor into `[MIN_RES_SCALE, MAX_RES_SCALE]`,
/// falling back to `1.0` for non-finite or non-positive values.
#[must_use]
pub fn sanitize_res_scale(scale: f32) -> f32 {
    if !scale.is_finite() || scale <= 0.0 {
        1.0
    } else {
        scale.clamp(MIN_RES_SCALE, MAX_RES_SCALE)
    }
}

/// Default target refresh rate (Hz) for Auto-Adjust Performance tuning.
const fn default_auto_target_fps() -> u32 {
    60
}

/// Sanitizes an Auto-Adjust Performance target refresh rate into `[30, 240]` Hz.
#[must_use]
pub const fn sanitize_auto_target_fps(fps: u32) -> u32 {
    if fps < 30 {
        30
    } else if fps > 240 {
        240
    } else {
        fps
    }
}

/// Persistent top-level configuration serialized to `<data_dir>/Config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct EmulatorConfig {
    /// Configuration schema version.
    pub version: u32,
    /// Directories scanned for Switch ROMs (`.nsp`, `.xci`, `.nsz`, `.nro`, `.nso`).
    pub game_dirs: Vec<PathBuf>,
    /// Optional explicit firmware directory override.
    pub firmware_dir: Option<PathBuf>,
    /// Optional explicit keys directory override.
    pub keys_dir: Option<PathBuf>,
    /// Docked mode (`true` = 1920x1080, `false` = handheld 1280x720).
    pub docked_mode: bool,
    /// Graphics backend (`Vulkan` or `OpenGl`).
    pub graphics_backend: GraphicsBackend,
    /// Presentation `VSync` mode.
    pub vsync_mode: VSyncMode,
    /// Custom refresh rate (Hz) when `vsync_mode == VSyncMode::Custom`.
    #[serde(default = "default_custom_vsync_interval")]
    pub custom_vsync_interval: u32,
    /// Resolution scale multiplier (`0.5`..=`8.0`; `1.0` = native, `2.0` = 2x/4K).
    #[serde(default = "default_res_scale")]
    pub res_scale: f32,
    /// Dynamically target true native 4K (`3840x2160`) output across both Switch 2
    /// and Switch 1 titles (keeps already-4K Switch 2 games at `1.0x` while cleanly
    /// scaling sub-4K titles to `3840x2160`).
    #[serde(default)]
    pub target_4k: bool,
    /// Automatically profile host GPU/VRAM/CPU at startup and dynamically adapt
    /// resolution scale with hysteresis to sustain `auto_target_fps`.
    #[serde(default)]
    pub auto_performance_tune: bool,
    /// Target frame rate in Hz for `auto_performance_tune` (`30`, `60`, `120`, `144`).
    #[serde(default = "default_auto_target_fps")]
    pub auto_target_fps: u32,
    /// Maximum anisotropic filtering (`-1.0` = Auto, `2.0`, `4.0`, `8.0`, `16.0`).
    pub max_anisotropy: f32,
    /// Post-processing anti-aliasing mode.
    pub anti_aliasing: AntiAliasing,
    /// Output scaling filter (`Bilinear`, `Nearest`, `Fsr`, `Area`).
    pub scaling_filter: ScalingFilter,
    /// FSR sharpness level (`0..=100`).
    pub scaling_filter_level: i32,
    /// Display aspect ratio.
    pub aspect_ratio: AspectRatio,
    /// Enable on-disk shader cache.
    pub enable_shader_cache: bool,
    /// Enable background/async shader & pipeline compilation (`VK_EXT_graphics_pipeline_library`).
    #[serde(default = "default_true")]
    pub enable_async_shader_compile: bool,
    /// Optional async skip-draw shader compilation (skips draws whose shaders
    /// are compiling in the background to eliminate first-seen shader stutter).
    #[serde(default)]
    pub skip_draw_while_compiling: bool,
    /// Enable ASTC texture recompression (re-encodes software-decoded ASTC
    /// textures to hardware BC7 for 4x lower VRAM and GPU texture bandwidth).
    #[serde(default = "default_true")]
    pub enable_texture_recompression: bool,
    /// VRAM texture-cache eviction policy (`Conservative`, `Balanced`, `Aggressive`, `HighEnd`).
    #[serde(default)]
    pub vram_usage_mode: VramUsageModeConfig,
    /// Enable high-level emulation of NVN GPU macros (`MacroHLE`).
    pub enable_macro_hle: bool,
    /// Enable Profiled Translation Cache (PTC).
    pub enable_ptc: bool,
    /// Extended Switch DRAM pool size in GiB (`4`, `6`, `8`, or `12`; default `8`).
    #[serde(default = "default_dram_size_gib")]
    pub dram_size_gib: u32,
    /// Match host system time (`true`) or shift Switch RTC by `custom_rtc_offset_secs`.
    #[serde(default = "default_true")]
    pub match_system_time: bool,
    /// Signed custom RTC offset in seconds (applied when `match_system_time` is `false`).
    #[serde(default)]
    pub custom_rtc_offset_secs: i64,
    /// Enable the GDB Remote Serial Protocol debugger stub on launch.
    #[serde(default)]
    pub enable_gdb_stub: bool,
    /// TCP port for the GDB Remote Serial Protocol stub (`127.0.0.1:<port>`, default `5555`).
    #[serde(default = "default_gdb_port")]
    pub gdb_port: u16,
    /// Show the in-window Vulkan performance HUD overlay on launch (`F3` toggles).
    #[serde(default)]
    pub show_hud: bool,
    /// Target speed multiplier when Turbo Mode (`F4`) is toggled (`1.25`..=`4.0`).
    #[serde(default = "default_turbo_multiplier")]
    pub turbo_speed_multiplier: f32,
    /// Audio backend name (`"cpal"` or `"dummy"`).
    pub audio_backend: String,
    /// Preferred host audio output device name (`""` / `"Auto"` = system default).
    #[serde(default)]
    pub audio_output_device: String,
    /// Enable WSOLA adaptive audio time-stretching to prevent crackling on frame dips.
    #[serde(default = "default_true")]
    pub audio_time_stretching: bool,
    /// Master audio volume (`0.0..=1.0`).
    pub audio_volume: f32,
    /// System UI language name (e.g. `"AmericanEnglish"`).
    pub system_language: String,
    /// Desktop UI locale code (e.g. `"en_US"`, `"ja_JP"`, `"fr_FR"`).
    pub language_code: String,
    /// System region name (e.g. `"USA"`).
    pub system_region: String,
    /// IANA timezone name (e.g. `"UTC"`).
    pub system_time_zone: String,
    /// Whether host keyboard keys drive Player 1's Pro Controller.
    pub keyboard_as_player1: bool,
    /// Analog stick inner deadzone (`0.0..=0.5`).
    #[serde(default = "default_stick_deadzone")]
    pub stick_deadzone: f32,
    /// Motion / gyroscope sensitivity scale (`0.1..=4.0`).
    #[serde(default = "default_gyro_sensitivity")]
    pub gyro_sensitivity: f32,
    /// Host controller rumble strength multiplier (`0.0..=1.0`).
    #[serde(default = "default_rumble_strength")]
    pub rumble_strength: f32,
    /// Mouse-to-Stick Panning (`F7`) right-stick sensitivity (`0.1..=4.0`).
    #[serde(default = "default_mouse_panning_sensitivity")]
    pub mouse_panning_sensitivity: f32,
    /// Enable Switch 2 Joy-Con 2 Optical Mouse Mode (`F12` toggles at runtime),
    /// scaling cursor/relative motion to Switch 2 `Nmouse` `1920x1080` coordinates.
    #[serde(default)]
    pub joycon2_mouse_mode: bool,
    /// Enable Cemuhook / DSU UDP motion server client.
    #[serde(default)]
    pub dsu_enabled: bool,
    /// Cemuhook / DSU server hostname or IP address.
    #[serde(default = "default_dsu_host")]
    pub dsu_host: String,
    /// Cemuhook / DSU server UDP port (default `26760`).
    #[serde(default = "default_dsu_port")]
    pub dsu_port: u16,
    /// Cemuhook / DSU controller slot index (`0..=3`).
    #[serde(default)]
    pub dsu_slot: u8,
    /// Enable Discord Rich Presence while running games.
    #[serde(default)]
    pub enable_discord_rpc: bool,
    /// Automatically check GitHub (with Forgejo fallback) for newer `SwitchEmu` releases on startup.
    #[serde(default = "default_true")]
    pub check_updates_on_startup: bool,
    /// Update release channel (`"stable"` default, `"nightly"` opt-in pre-releases).
    #[serde(default)]
    pub update_channel: UpdateChannel,
    /// Dark vs Light desktop theme (`true` = Dark, `false` = Light).
    pub dark_theme: bool,
    /// Library view layout (`true` = Grid cards, `false` = Detailed list).
    pub library_grid_view: bool,
    /// Active Switch user profile display name.
    pub active_profile: String,
    /// Logging verbosity level (`"error"`, `"warn"`, `"info"`, `"debug"`).
    pub log_level: String,
    /// Local Wireless (LDN) passphrase.
    pub ldn_passphrase: String,
    /// Favorited title IDs (lowercase 16-hex strings).
    pub favorites: Vec<String>,
    /// Accumulated playtime per title ID in seconds.
    pub playtime_secs: BTreeMap<String, u64>,
    /// Per-title selected update NSP path, keyed by lowercase 16-hex title ID.
    pub title_updates: BTreeMap<String, PathBuf>,
    /// Per-title enabled mod folder names, keyed by lowercase 16-hex title ID.
    pub enabled_mods: BTreeMap<String, Vec<String>>,
    /// Per-title enabled Atmosphere cheat names, keyed by lowercase 16-hex title ID.
    #[serde(default)]
    pub enabled_cheats: BTreeMap<String, Vec<String>>,
    /// Per-title attached DLC NSP paths, keyed by lowercase 16-hex title ID.
    pub title_dlc: BTreeMap<String, Vec<PathBuf>>,
    /// Pro Controller keyboard bindings (`button_name -> key_name`).
    pub keyboard_bindings: BTreeMap<String, String>,
    /// Pro Controller host gamepad button remappings (`switch_button -> host_button`).
    #[serde(default)]
    pub gamepad_bindings: BTreeMap<String, String>,
    /// Last selected Amiibo `.bin` or virtual Amiibo JSON path for quick `F6` scanning.
    #[serde(default)]
    pub selected_amiibo: Option<PathBuf>,
}

impl Default for EmulatorConfig {
    fn default() -> Self {
        let mut keyboard_bindings = BTreeMap::new();
        for (btn, key) in [
            ("A", "Z"),
            ("B", "X"),
            ("X", "C"),
            ("Y", "V"),
            ("L", "Q"),
            ("R", "E"),
            ("ZL", "1"),
            ("ZR", "3"),
            ("L3", "F"),
            ("R3", "G"),
            ("Plus", "Enter"),
            ("Minus", "Backspace"),
            ("DpadUp", "Up"),
            ("DpadDown", "Down"),
            ("DpadLeft", "Left"),
            ("DpadRight", "Right"),
            ("LeftStickUp", "W"),
            ("LeftStickDown", "S"),
            ("LeftStickLeft", "A"),
            ("LeftStickRight", "D"),
            ("RightStickUp", "I"),
            ("RightStickDown", "K"),
            ("RightStickLeft", "J"),
            ("RightStickRight", "L"),
        ] {
            keyboard_bindings.insert(btn.to_owned(), key.to_owned());
        }

        Self {
            version: 58,
            game_dirs: default_game_dirs(),
            firmware_dir: None,
            keys_dir: None,
            docked_mode: true,
            graphics_backend: GraphicsBackend::Vulkan,
            vsync_mode: VSyncMode::Switch,
            custom_vsync_interval: default_custom_vsync_interval(),
            res_scale: default_res_scale(),
            target_4k: false,
            auto_performance_tune: false,
            auto_target_fps: default_auto_target_fps(),
            max_anisotropy: -1.0,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_filter_level: 80,
            aspect_ratio: AspectRatio::Fixed16x9,
            enable_shader_cache: true,
            enable_async_shader_compile: true,
            skip_draw_while_compiling: false,
            enable_texture_recompression: true,
            vram_usage_mode: VramUsageModeConfig::Balanced,
            enable_macro_hle: true,
            enable_ptc: true,
            dram_size_gib: default_dram_size_gib(),
            match_system_time: true,
            custom_rtc_offset_secs: 0,
            enable_gdb_stub: false,
            gdb_port: default_gdb_port(),
            show_hud: false,
            turbo_speed_multiplier: default_turbo_multiplier(),
            audio_backend: "cpal".to_owned(),
            audio_output_device: String::new(),
            audio_time_stretching: true,
            audio_volume: 1.0,
            system_language: "AmericanEnglish".to_owned(),
            language_code: "en_US".to_owned(),
            system_region: "USA".to_owned(),
            system_time_zone: "UTC".to_owned(),
            keyboard_as_player1: true,
            stick_deadzone: default_stick_deadzone(),
            gyro_sensitivity: default_gyro_sensitivity(),
            rumble_strength: default_rumble_strength(),
            mouse_panning_sensitivity: default_mouse_panning_sensitivity(),
            joycon2_mouse_mode: false,
            dsu_enabled: false,
            dsu_host: default_dsu_host(),
            dsu_port: default_dsu_port(),
            dsu_slot: 0,
            enable_discord_rpc: false,
            check_updates_on_startup: true,
            update_channel: UpdateChannel::Stable,
            dark_theme: true,
            library_grid_view: false,
            active_profile: "Player 1".to_owned(),
            log_level: "info".to_owned(),
            ldn_passphrase: String::new(),
            favorites: Vec::new(),
            playtime_secs: BTreeMap::new(),
            title_updates: BTreeMap::new(),
            enabled_mods: BTreeMap::new(),
            enabled_cheats: BTreeMap::new(),
            title_dlc: BTreeMap::new(),
            keyboard_bindings,
            gamepad_bindings: BTreeMap::new(),
            selected_amiibo: None,
        }
    }
}

const fn default_custom_vsync_interval() -> u32 {
    120
}

const fn default_res_scale() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

const fn default_turbo_multiplier() -> f32 {
    2.0
}

const fn default_stick_deadzone() -> f32 {
    0.15
}

const fn default_gyro_sensitivity() -> f32 {
    1.0
}

fn default_dsu_host() -> String {
    "127.0.0.1".to_owned()
}

const fn default_dsu_port() -> u16 {
    26760
}

const fn default_dram_size_gib() -> u32 {
    8
}

const fn default_gdb_port() -> u16 {
    5555
}

const fn default_rumble_strength() -> f32 {
    1.0
}

const fn default_mouse_panning_sensitivity() -> f32 {
    1.0
}

/// Optional per-game configuration overrides persisted to
/// `<data_dir>/games/<title_id_hex>/Config.json`.
///
/// Any `None` field inherits the global [`EmulatorConfig`] setting.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameConfigOverride {
    /// Override docked vs handheld mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docked_mode: Option<bool>,
    /// Override graphics backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graphics_backend: Option<GraphicsBackend>,
    /// Override `VSync` pacing mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vsync_mode: Option<VSyncMode>,
    /// Override custom refresh rate in Hz.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_vsync_interval: Option<u32>,
    /// Override internal resolution scale (`0.5`..=`8.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub res_scale: Option<f32>,
    /// Override automatic Native 4K (`3840x2160`) target mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_4k: Option<bool>,
    /// Override automatic hardware + dynamic performance tuning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_performance_tune: Option<bool>,
    /// Override maximum anisotropic filtering.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_anisotropy: Option<f32>,
    /// Override post-processing anti-aliasing mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anti_aliasing: Option<AntiAliasing>,
    /// Override output scaling filter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_filter: Option<ScalingFilter>,
    /// Override FSR sharpness level (`0..=100`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaling_filter_level: Option<i32>,
    /// Override display aspect ratio.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<AspectRatio>,
    /// Override disk shader cache enablement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_shader_cache: Option<bool>,
    /// Override async/background shader & pipeline compilation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_async_shader_compile: Option<bool>,
    /// Override optional async skip-draw shader compilation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skip_draw_while_compiling: Option<bool>,
    /// Override ASTC texture recompression.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_texture_recompression: Option<bool>,
    /// Override VRAM usage mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_usage_mode: Option<VramUsageModeConfig>,
    /// Override NVN `MacroHLE`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_macro_hle: Option<bool>,
    /// Override PPTC persistent CPU cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_ptc: Option<bool>,
    /// Override extended DRAM pool size (`4`, `6`, `8`, `12` GiB).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dram_size_gib: Option<u32>,
    /// Override master audio volume (`0.0..=1.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_volume: Option<f32>,
    /// Override Turbo Mode multiplier (`1.25..=4.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turbo_speed_multiplier: Option<f32>,
    /// Override initial HUD overlay visibility.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_hud: Option<bool>,
}

impl GameConfigOverride {
    /// Returns `true` when no field overrides the global configuration.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.docked_mode.is_none()
            && self.graphics_backend.is_none()
            && self.vsync_mode.is_none()
            && self.custom_vsync_interval.is_none()
            && self.res_scale.is_none()
            && self.target_4k.is_none()
            && self.auto_performance_tune.is_none()
            && self.max_anisotropy.is_none()
            && self.anti_aliasing.is_none()
            && self.scaling_filter.is_none()
            && self.scaling_filter_level.is_none()
            && self.aspect_ratio.is_none()
            && self.enable_shader_cache.is_none()
            && self.enable_async_shader_compile.is_none()
            && self.skip_draw_while_compiling.is_none()
            && self.enable_texture_recompression.is_none()
            && self.vram_usage_mode.is_none()
            && self.enable_macro_hle.is_none()
            && self.enable_ptc.is_none()
            && self.dram_size_gib.is_none()
            && self.audio_volume.is_none()
            && self.turbo_speed_multiplier.is_none()
            && self.show_hud.is_none()
    }

    /// Canonical per-game profile file path (`<data_dir>/games/<base_tid>/Config.json`).
    #[must_use]
    pub fn path(data_dir: &Path, title_id: u64) -> PathBuf {
        let base_tid = title_id & !0xF;
        data_dir.join(format!("games/{base_tid:016x}/Config.json"))
    }

    /// Loads a per-game configuration override if present for `title_id` (or its base title ID).
    #[must_use]
    pub fn load(data_dir: &Path, title_id: u64) -> Option<Self> {
        if title_id == 0 {
            return None;
        }
        let exact = data_dir.join(format!("games/{title_id:016x}/Config.json"));
        let base = Self::path(data_dir, title_id);
        let path = if exact.is_file() {
            exact
        } else if base.is_file() {
            base
        } else {
            return None;
        };
        let raw = std::fs::read_to_string(&path).ok()?;
        let mut parsed: Self = serde_json::from_str(&raw).ok()?;
        if let Some(scale) = parsed.res_scale {
            parsed.res_scale = Some(sanitize_res_scale(scale));
        }
        if let Some(hz) = parsed.custom_vsync_interval {
            parsed.custom_vsync_interval = Some(hz.clamp(1, 1000));
        }
        if let Some(vol) = parsed.audio_volume {
            parsed.audio_volume = Some(vol.clamp(0.0, 1.0));
        }
        if let Some(turbo) = parsed.turbo_speed_multiplier {
            parsed.turbo_speed_multiplier = Some(turbo.clamp(1.25, 4.0));
        }
        Some(parsed)
    }

    /// Persists this per-game override (or removes the override file when empty).
    ///
    /// # Errors
    ///
    /// Returns an error if directory creation, serialization, or file I/O fails.
    pub fn save(&self, data_dir: &Path, title_id: u64) -> Result<()> {
        if self.is_empty() {
            return Self::delete(data_dir, title_id);
        }
        let path = Self::path(data_dir, title_id);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, json).with_context(|| format!("write {}", path.display()))?;
        Ok(())
    }

    /// Deletes any saved per-game override for `title_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if removing an existing file fails.
    pub fn delete(data_dir: &Path, title_id: u64) -> Result<()> {
        let exact = data_dir.join(format!("games/{title_id:016x}/Config.json"));
        let base = Self::path(data_dir, title_id);
        for path in [exact, base] {
            if path.is_file() {
                std::fs::remove_file(&path)
                    .with_context(|| format!("remove {}", path.display()))?;
            }
        }
        Ok(())
    }

    /// Applies non-`None` fields on top of `base`, returning the merged [`EmulatorConfig`].
    #[must_use]
    pub fn apply_to(&self, base: &EmulatorConfig) -> EmulatorConfig {
        let mut out = base.clone();
        if let Some(v) = self.docked_mode {
            out.docked_mode = v;
        }
        if let Some(v) = self.graphics_backend {
            out.graphics_backend = v;
        }
        if let Some(v) = self.vsync_mode {
            out.vsync_mode = v;
        }
        if let Some(v) = self.custom_vsync_interval {
            out.custom_vsync_interval = v.clamp(1, 1000);
        }
        if let Some(v) = self.res_scale {
            out.res_scale = sanitize_res_scale(v);
        }
        if let Some(v) = self.target_4k {
            out.target_4k = v;
        }
        if let Some(v) = self.auto_performance_tune {
            out.auto_performance_tune = v;
        }
        if let Some(v) = self.max_anisotropy {
            out.max_anisotropy = v;
        }
        if let Some(v) = self.anti_aliasing {
            out.anti_aliasing = v;
        }
        if let Some(v) = self.scaling_filter {
            out.scaling_filter = v;
        }
        if let Some(v) = self.scaling_filter_level {
            out.scaling_filter_level = v.clamp(0, 100);
        }
        if let Some(v) = self.aspect_ratio {
            out.aspect_ratio = v;
        }
        if let Some(v) = self.enable_shader_cache {
            out.enable_shader_cache = v;
        }
        if let Some(v) = self.enable_async_shader_compile {
            out.enable_async_shader_compile = v;
        }
        if let Some(v) = self.skip_draw_while_compiling {
            out.skip_draw_while_compiling = v;
        }
        if let Some(v) = self.enable_texture_recompression {
            out.enable_texture_recompression = v;
        }
        if let Some(v) = self.vram_usage_mode {
            out.vram_usage_mode = v;
        }
        if let Some(v) = self.enable_macro_hle {
            out.enable_macro_hle = v;
        }
        if let Some(v) = self.enable_ptc {
            out.enable_ptc = v;
        }
        if let Some(v) = self.dram_size_gib {
            out.dram_size_gib = sanitize_dram_size_gib(v);
        }
        if let Some(v) = self.audio_volume {
            out.audio_volume = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.turbo_speed_multiplier {
            out.turbo_speed_multiplier = v.clamp(1.25, 4.0);
        }
        if let Some(v) = self.show_hud {
            out.show_hud = v;
        }
        out
    }
}

/// Discovers sensible default ROM folders if present on the machine.
fn default_game_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let local_temp = PathBuf::from("temp");
    if local_temp.is_dir() {
        dirs.push(local_temp);
    }
    dirs
}

impl EmulatorConfig {
    /// Resolves the `SwitchEmu` base data directory from CLI flags and OS conventions.
    #[must_use]
    pub fn resolve_data_dir(custom: Option<&Path>, portable: bool) -> (PathBuf, LaunchMode) {
        if let Some(dir) = custom {
            return (dir.to_path_buf(), LaunchMode::Custom);
        }
        if portable {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."));
            return (exe_dir.join("portable"), LaunchMode::Portable);
        }
        #[cfg(windows)]
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from))
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("SwitchEmu");
        #[cfg(not(windows))]
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("SwitchEmu");
        (base, LaunchMode::UserProfile)
    }

    /// Initializes the global [`AppDataManager`] and loads `<data_dir>/Config.json`
    /// (creating defaults if missing, and tolerating older schema fields).
    ///
    /// # Errors
    ///
    /// Returns an error if the data directory cannot be created.
    pub fn load_or_create(data_dir: &Path, mode: LaunchMode) -> Result<Self> {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("create data dir {}", data_dir.display()))?;
        let _ = AppDataManager::initialize(data_dir.to_path_buf(), mode);

        let cfg_path = data_dir.join("Config.json");
        if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("read {}", cfg_path.display()))?;
            if let Ok(mut parsed) = serde_json::from_str::<Self>(&raw) {
                // Support legacy custom resolution scale (`res_scale == -1`, `res_scale_custom`).
                if parsed.res_scale <= 0.0 {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(custom) = val
                            .get("res_scale_custom")
                            .and_then(serde_json::Value::as_f64)
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                parsed.res_scale = custom as f32;
                            }
                        }
                    }
                }
                parsed.res_scale = sanitize_res_scale(parsed.res_scale);
                parsed.custom_vsync_interval = parsed.custom_vsync_interval.clamp(1, 1000);
                parsed.turbo_speed_multiplier = parsed.turbo_speed_multiplier.clamp(1.25, 4.0);
                parsed.stick_deadzone = parsed.stick_deadzone.clamp(0.0, 0.5);
                parsed.gyro_sensitivity = parsed.gyro_sensitivity.clamp(0.1, 4.0);
                parsed.rumble_strength = parsed.rumble_strength.clamp(0.0, 1.0);
                parsed.mouse_panning_sensitivity = parsed.mouse_panning_sensitivity.clamp(0.1, 4.0);
                parsed.dram_size_gib = sanitize_dram_size_gib(parsed.dram_size_gib);
                return Ok(parsed);
            }
            // Fall back to tolerant field-by-field migration without overwriting the file.
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                tracing::info!("migrating legacy Config.json fields in-memory");
                return Ok(Self::migrate_from_value(&val));
            }
            tracing::warn!("Config.json is not valid JSON; using defaults without overwriting");
            return Ok(Self::default());
        }
        let cfg = Self::default();
        let _ = cfg.save(data_dir);
        Ok(cfg)
    }

    /// Best-effort field-by-field migration from a legacy `Config.json`
    /// where enum variants or types may differ (`"OpenGL"`, numeric
    /// `vsync_mode`, etc.).
    #[must_use]
    pub fn migrate_from_value(val: &serde_json::Value) -> Self {
        let mut cfg = Self::default();
        if let Some(v) = val.get("version").and_then(serde_json::Value::as_u64) {
            cfg.version = u32::try_from(v).unwrap_or(cfg.version);
        }
        if let Some(arr) = val.get("game_dirs").and_then(serde_json::Value::as_array) {
            let dirs: Vec<PathBuf> = arr
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(PathBuf::from)
                .collect();
            if !dirs.is_empty() {
                cfg.game_dirs = dirs;
            }
        }
        if let Some(b) = val.get("docked_mode").and_then(serde_json::Value::as_bool) {
            cfg.docked_mode = b;
        }
        if let Some(s) = val
            .get("graphics_backend")
            .and_then(serde_json::Value::as_str)
        {
            cfg.graphics_backend = if s.eq_ignore_ascii_case("opengl") {
                GraphicsBackend::OpenGl
            } else {
                GraphicsBackend::Vulkan
            };
        }
        if let Some(s) = val.get("vsync_mode").and_then(serde_json::Value::as_str) {
            cfg.vsync_mode = if s.eq_ignore_ascii_case("unbounded") {
                VSyncMode::Unbounded
            } else if s.eq_ignore_ascii_case("custom") {
                VSyncMode::Custom
            } else {
                VSyncMode::Switch
            };
        } else if let Some(b) = val.get("enable_vsync").and_then(serde_json::Value::as_bool) {
            cfg.vsync_mode = if b {
                VSyncMode::Switch
            } else {
                VSyncMode::Unbounded
            };
        }
        if let Some(n) = val
            .get("custom_vsync_interval")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.custom_vsync_interval = u32::try_from(n).unwrap_or(60).clamp(1, 1000);
        }
        if let Some(v) = val.get("res_scale").and_then(serde_json::Value::as_f64) {
            if v <= 0.0 {
                if let Some(custom) = val
                    .get("res_scale_custom")
                    .and_then(serde_json::Value::as_f64)
                {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        cfg.res_scale = sanitize_res_scale(custom as f32);
                    }
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                {
                    cfg.res_scale = sanitize_res_scale(v as f32);
                }
            }
        }
        if let Some(b) = val
            .get("enable_shader_cache")
            .and_then(serde_json::Value::as_bool)
        {
            cfg.enable_shader_cache = b;
        }
        if let Some(b) = val.get("enable_ptc").and_then(serde_json::Value::as_bool) {
            cfg.enable_ptc = b;
        }
        if let Some(v) = val.get("audio_volume").and_then(serde_json::Value::as_f64) {
            #[allow(clippy::cast_possible_truncation)]
            {
                cfg.audio_volume = (v as f32).clamp(0.0, 1.0);
            }
        }
        if let Some(s) = val.get("language_code").and_then(serde_json::Value::as_str) {
            if !s.is_empty() {
                s.clone_into(&mut cfg.language_code);
            }
        }
        if let Some(s) = val
            .get("system_language")
            .and_then(serde_json::Value::as_str)
        {
            s.clone_into(&mut cfg.system_language);
        }
        if let Some(s) = val.get("system_region").and_then(serde_json::Value::as_str) {
            s.clone_into(&mut cfg.system_region);
        }
        if let Some(s) = val
            .get("system_time_zone")
            .and_then(serde_json::Value::as_str)
        {
            s.clone_into(&mut cfg.system_time_zone);
        }
        if let Some(b) = val
            .get("check_updates_on_startup")
            .and_then(serde_json::Value::as_bool)
        {
            cfg.check_updates_on_startup = b;
        }
        if let Some(s) = val
            .get("update_channel")
            .and_then(serde_json::Value::as_str)
        {
            if let Ok(channel) = s.parse::<UpdateChannel>() {
                cfg.update_channel = channel;
            }
        }
        cfg
    }

    /// Persists this configuration to `<data_dir>/Config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or file write fails.
    pub fn save(&self, data_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(data_dir)?;
        let cfg_path = data_dir.join("Config.json");
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(&cfg_path, json).with_context(|| format!("write {}", cfg_path.display()))?;
        Ok(())
    }

    /// Resolves the active keys directory (`cli_override` -> `config.keys_dir` ->
    /// `<data_dir>/system` -> repo `temp/All keys`).
    #[must_use]
    pub fn resolve_keys_dir(
        &self,
        data_dir: &Path,
        cli_override: Option<&Path>,
    ) -> Option<PathBuf> {
        let candidates = [
            cli_override.map(Path::to_path_buf),
            self.keys_dir.clone(),
            Some(data_dir.join("system")),
            Some(PathBuf::from("temp/All keys")),
        ];
        candidates
            .into_iter()
            .flatten()
            .find(|p| p.join("prod.keys").is_file())
    }

    /// Resolves the active firmware NCA directory (`cli_override` ->
    /// `config.firmware_dir` -> `<data_dir>/bis/system/Contents/registered` ->
    /// repo `temp/Firmware.22.1.0`).
    #[must_use]
    pub fn resolve_firmware_dir(
        &self,
        data_dir: &Path,
        cli_override: Option<&Path>,
    ) -> Option<PathBuf> {
        let candidates = [
            cli_override.map(Path::to_path_buf),
            self.firmware_dir.clone(),
            Some(data_dir.join("bis/system/Contents/registered")),
            Some(PathBuf::from("temp/Firmware.22.1.0")),
        ];
        candidates.into_iter().flatten().find(|p| p.is_dir())
    }

    /// Directory where screenshots are written (`<data_dir>/screenshots`).
    #[must_use]
    pub fn screenshots_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("screenshots")
    }

    /// Directory where per-title mods live (`<data_dir>/mods/contents/<title_id>`).
    #[must_use]
    pub fn title_mods_dir(data_dir: &Path, title_id: u64) -> PathBuf {
        data_dir.join(format!("mods/contents/{title_id:016x}"))
    }

    /// Directory where per-title saves live (`<data_dir>/bis/user/save/<title_id>`).
    #[must_use]
    pub fn title_saves_dir(data_dir: &Path, title_id: u64) -> PathBuf {
        data_dir.join(format!("bis/user/save/{title_id:016x}"))
    }

    /// Directory where per-title Atmosphere cheats live
    /// (`<data_dir>/mods/contents/<base_title_id>/cheats`).
    #[must_use]
    pub fn title_cheats_dir(data_dir: &Path, title_id: u64) -> PathBuf {
        let base_tid = title_id & !0xF;
        data_dir.join(format!("mods/contents/{base_tid:016x}/cheats"))
    }

    /// Directory where a title's on-disk shader cache files live
    /// (`<data_dir>/games/<title_id>/cache/shader`).
    #[must_use]
    pub fn title_shader_cache_dir(data_dir: &Path, title_id: u64) -> PathBuf {
        data_dir.join(format!("games/{title_id:016x}/cache/shader"))
    }

    /// Directory where virtual Amiibo files and persistent app areas live
    /// (`<data_dir>/system/amiibo`).
    #[must_use]
    pub fn amiibo_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("system/amiibo")
    }

    /// Returns `true` if a non-empty per-game override exists for `title_id`.
    #[must_use]
    pub fn has_game_override(data_dir: &Path, title_id: u64) -> bool {
        GameConfigOverride::load(data_dir, title_id).is_some_and(|ov| !ov.is_empty())
    }

    /// Computes the effective configuration for `title_id` by layering any
    /// per-game `<data_dir>/games/<tid>/Config.json` overrides over `self`.
    #[must_use]
    pub fn effective_for_title(&self, data_dir: &Path, title_id: u64) -> Self {
        GameConfigOverride::load(data_dir, title_id)
            .map_or_else(|| self.clone(), |ov| ov.apply_to(self))
    }
}

/// Installs `prod.keys` (and optional `title.keys`) from a file or directory
/// into `<data_dir>/system/`.
///
/// # Errors
///
/// Returns an error if the source path cannot be read or destination write fails.
pub fn install_keys(source: &Path, data_dir: &Path) -> Result<PathBuf> {
    let dest_dir = data_dir.join("system");
    std::fs::create_dir_all(&dest_dir)?;
    if source.is_file() {
        let name = source
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("prod.keys");
        let dest = dest_dir.join(name);
        std::fs::copy(source, &dest)?;
        return Ok(dest_dir);
    }
    let mut copied = 0usize;
    for key_file in ["prod.keys", "title.keys"] {
        let src = source.join(key_file);
        if src.is_file() {
            std::fs::copy(&src, dest_dir.join(key_file))?;
            copied += 1;
        }
    }
    anyhow::ensure!(
        copied > 0,
        "no prod.keys or title.keys found in {}",
        source.display()
    );
    Ok(dest_dir)
}

/// Installs firmware `.nca` files from either an unpacked directory or a `.zip`
/// archive into `<data_dir>/bis/system/Contents/registered/`.
///
/// # Errors
///
/// Returns an error if `source` cannot be read, contains no `.nca` files, or
/// copying fails.
pub fn install_firmware(source: &Path, data_dir: &Path) -> Result<(PathBuf, usize)> {
    let dest_dir = data_dir.join("bis/system/Contents/registered");
    if dest_dir.exists() {
        std::fs::remove_dir_all(&dest_dir)?;
    }
    std::fs::create_dir_all(&dest_dir)?;
    let mut count = 0usize;

    if source.is_file()
        && source
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        let file = std::fs::File::open(source)
            .with_context(|| format!("open firmware zip {}", source.display()))?;
        let mut archive = zip::ZipArchive::new(file)
            .with_context(|| format!("read firmware zip {}", source.display()))?;
        for idx in 0..archive.len() {
            let mut entry = archive.by_index(idx)?;
            if entry.is_dir() {
                continue;
            }
            let Some(enclosed) = entry.enclosed_name() else {
                continue;
            };
            let is_nca = enclosed
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("nca"));
            if !is_nca {
                continue;
            }
            if let Some(name) = enclosed.file_name() {
                let mut out = std::fs::File::create(dest_dir.join(name))?;
                std::io::copy(&mut entry, &mut out)?;
                count += 1;
            }
        }
        anyhow::ensure!(count > 0, "no .nca files found in {}", source.display());
        return Ok((dest_dir, count));
    }

    for entry in std::fs::read_dir(source)
        .with_context(|| format!("read firmware dir {}", source.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("nca"))
        {
            if let Some(name) = path.file_name() {
                std::fs::copy(&path, dest_dir.join(name))?;
                count += 1;
            }
        }
    }
    anyhow::ensure!(count > 0, "no .nca files found in {}", source.display());
    Ok((dest_dir, count))
}

/// Safely extracts a Switch mod `.zip` archive into a title's mods folder
/// (`<data_dir>/mods/contents/<base_tid>/<mod_name>/`), rejecting path
/// traversal (`..`) entries via [`zip::read::ZipFile::enclosed_name`].
///
/// Returns `(installed_mod_name, extracted_file_count)`.
///
/// # Errors
///
/// Returns an error if the archive cannot be opened, is empty, or fails I/O.
pub fn install_mod_zip(zip_path: &Path, data_dir: &Path, title_id: u64) -> Result<(String, usize)> {
    let base_tid = title_id & !0xF;
    let mod_name = zip_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("ImportedMod")
        .to_owned();
    let mods_root = EmulatorConfig::title_mods_dir(data_dir, base_tid);
    let dest_root = mods_root.join(&mod_name);
    std::fs::create_dir_all(&dest_root)?;

    let file = std::fs::File::open(zip_path)
        .with_context(|| format!("open mod zip {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("read mod zip {}", zip_path.display()))?;
    let mut extracted = 0usize;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out_path = dest_root.join(&rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path)?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut out_file = std::fs::File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            extracted += 1;
        }
    }
    anyhow::ensure!(
        extracted > 0,
        "mod archive {} contained no extractable files",
        zip_path.display()
    );
    Ok((mod_name, extracted))
}

/// Summary produced after importing a Switch 1 / Switch 2 cheat & patch `.zip`
/// archive via [`install_cheat_archive_zip`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheatArchiveInstallReport {
    /// Distinct title IDs (16-char lowercase hex) that received cheat files.
    pub titles_touched: Vec<String>,
    /// Number of valid Atmosphère `.txt` cheat files installed.
    pub cheat_files_installed: usize,
    /// Number of valid `IPSwitch` `.pchtxt` `ExeFS` patch files installed.
    pub patch_files_installed: usize,
    /// Number of Switch 2 (`0400...`) titles included in `titles_touched`.
    pub switch2_titles: usize,
    /// Number of Switch 1 (`0100...`) titles included in `titles_touched`.
    pub switch1_titles: usize,
}

fn is_hex_title_id(s: &str) -> bool {
    s.len() == 16 && s.chars().all(|c| c.is_ascii_hexdigit())
}

fn sanitize_path_segment(seg: &str) -> Option<String> {
    let clean: String = seg
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '))
        .collect();
    if clean.is_empty() || clean == "." || clean == ".." || clean.contains("..") {
        return None;
    }
    Some(clean)
}

/// Safely extracts a Switch 1 / Switch 2 cheat & `ExeFS` patch `.zip` archive
/// into `<data_dir>/mods/contents/<tid>/cheats/` and
/// `<data_dir>/mods/exefs_patches/`, rejecting path-traversal entries via
/// [`zip::read::ZipFile::enclosed_name`].
///
/// Supports standard community archive layouts:
/// - `atmosphere/contents/<TID>/cheats/<BID>.txt`
/// - `contents/<TID>/cheats/<BID>.txt`
/// - `mods/contents/<TID>/cheats/<BID>.txt`
/// - `cheats/<TID>/<BID>.txt` or `<TID>/cheats/<BID>.txt` or `<TID>/<BID>.txt`
/// - `(atmosphere|mods)/exefs_patches/<folder>/<file>.pchtxt`
/// - Single-title packs with loose `<BID>.txt` when `fallback_title_id` is `Some`.
///
/// # Errors
///
/// Returns an error if the archive cannot be opened, fails I/O, or contains no
/// valid Atmosphère `.txt` cheats or `.pchtxt` `ExeFS` patches.
pub fn install_cheat_archive_zip(
    zip_path: &Path,
    data_dir: &Path,
    fallback_title_id: Option<u64>,
) -> Result<CheatArchiveInstallReport> {
    let file = std::fs::File::open(zip_path)
        .with_context(|| format!("open cheat archive {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("read cheat archive {}", zip_path.display()))?;
    install_cheat_archive_from_zip(&mut archive, data_dir, fallback_title_id)
        .with_context(|| format!("install cheat archive {}", zip_path.display()))
}

/// Extracts a Switch 1 / Switch 2 cheat & `ExeFS` patch `.zip` archive from raw
/// in-memory bytes (used by the one-click `SwitchEmu` Cheat Archive downloader).
///
/// # Errors
///
/// Returns an error if the bytes are not a valid ZIP archive or contain no
/// valid cheats or patches.
pub fn install_cheat_archive_bytes(
    bytes: &[u8],
    data_dir: &Path,
    fallback_title_id: Option<u64>,
) -> Result<CheatArchiveInstallReport> {
    let cursor = std::io::Cursor::new(bytes);
    let mut archive = zip::ZipArchive::new(cursor).context("parse downloaded cheat archive zip")?;
    install_cheat_archive_from_zip(&mut archive, data_dir, fallback_title_id)
}

/// Official `SwitchEmu` downloadable Switch 2 + Switch 1 cheat & patch archive URL.
pub const CHEAT_ARCHIVE_URL: &str =
    "https://compat.switchemu.dev/downloads/switchemu-cheats-archive.zip";

/// Downloads a Switch 2 / Switch 1 cheat & patch `.zip` archive over HTTPS
/// using the host's native `curl` binary (using the OS certificate store with
/// zero extra crate dependencies) and installs it into `data_dir`.
///
/// # Errors
///
/// Returns an error if `url` is not `https://`, downloading fails, or the
/// downloaded archive contains no valid Atmosphère `.txt` cheats or `.pchtxt`
/// patches.
pub fn download_and_install_cheat_archive(
    url: &str,
    data_dir: &Path,
) -> Result<CheatArchiveInstallReport> {
    anyhow::ensure!(
        url.starts_with("https://"),
        "cheat archive URL must use https://"
    );
    let user_agent = format!("SwitchEmu/{}", env!("CARGO_PKG_VERSION"));
    let output = std::process::Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--max-time",
            "30",
            "-H",
            &format!("User-Agent: {user_agent}"),
            url,
        ])
        .output()
        .context("launch curl to download SwitchEmu Cheat Archive")?;
    anyhow::ensure!(
        output.status.success(),
        "cheat archive download failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    install_cheat_archive_bytes(&output.stdout, data_dir, None)
}

fn install_cheat_archive_from_zip<R: std::io::Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    data_dir: &Path,
    fallback_title_id: Option<u64>,
) -> Result<CheatArchiveInstallReport> {
    use std::collections::BTreeSet;
    use std::io::Read as _;

    let mut report = CheatArchiveInstallReport::default();
    let mut titles: BTreeSet<String> = BTreeSet::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                std::path::Component::Normal(s) => s.to_str().map(str::to_owned),
                _ => None,
            })
            .collect();
        if parts.is_empty() {
            continue;
        }
        let file_name = &parts[parts.len() - 1];
        let ext = Path::new(file_name)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        if ext == "txt" {
            let found_tid = parts
                .iter()
                .rev()
                .skip(1)
                .find(|seg| is_hex_title_id(seg))
                .map(|seg| seg.to_ascii_lowercase())
                .or_else(|| fallback_title_id.map(|t| format!("{t:016x}")));
            let Some(tid_lower) = found_tid else {
                continue;
            };
            let Some(clean_file) = sanitize_path_segment(file_name) else {
                continue;
            };
            let mut body = String::new();
            if entry.read_to_string(&mut body).is_err() {
                continue;
            }
            if ryujinx_hle::cheats::parse_cheat_file(&body).is_empty() {
                continue;
            }
            let out_dir = data_dir.join(format!("mods/contents/{tid_lower}/cheats"));
            std::fs::create_dir_all(&out_dir)?;
            std::fs::write(out_dir.join(clean_file), body)?;
            titles.insert(tid_lower);
            report.cheat_files_installed += 1;
        } else if ext == "pchtxt" {
            let Some(clean_file) = sanitize_path_segment(file_name) else {
                continue;
            };
            let mut body = String::new();
            if entry.read_to_string(&mut body).is_err() {
                continue;
            }
            if ryujinx_hle::patches::parse_pchtxt(&body).is_none() {
                continue;
            }
            let folder = parts
                .len()
                .checked_sub(2)
                .and_then(|idx| sanitize_path_segment(&parts[idx]))
                .unwrap_or_else(|| "switchemu_archive".to_owned());
            let out_dir = data_dir.join("mods/exefs_patches").join(folder);
            std::fs::create_dir_all(&out_dir)?;
            std::fs::write(out_dir.join(clean_file), body)?;
            report.patch_files_installed += 1;
        }
    }

    anyhow::ensure!(
        report.cheat_files_installed > 0 || report.patch_files_installed > 0,
        "cheat archive contained no valid Atmosphère .txt cheat files or .pchtxt ExeFS patches"
    );
    for tid in titles {
        if tid.starts_with("04") {
            report.switch2_titles += 1;
        } else {
            report.switch1_titles += 1;
        }
        report.titles_touched.push(tid);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use ryujinx_common::configuration::{GraphicsBackend, LaunchMode, ScalingFilter, VSyncMode};

    use super::{EmulatorConfig, GameConfigOverride, sanitize_res_scale};

    #[test]
    fn config_json_round_trip_and_legacy_migration() {
        let dir = std::env::temp_dir().join(format!("switchemu_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Simulate a partial legacy Config.json with unknown extra keys.
        let legacy = r#"{
            "version": 58,
            "docked_mode": false,
            "res_scale": 2,
            "audio_volume": 0.75,
            "unknown_legacy_field": "ignored"
        }"#;
        std::fs::write(dir.join("Config.json"), legacy).unwrap();

        let cfg =
            EmulatorConfig::load_or_create(&dir, LaunchMode::Custom).expect("load legacy config");
        assert!(!cfg.docked_mode);
        assert!((cfg.res_scale - 2.0).abs() < 1e-5);
        assert!((cfg.audio_volume - 0.75).abs() < 1e-5);
        assert_eq!(cfg.system_time_zone, "UTC"); // defaulted cleanly
        assert!(cfg.enable_async_shader_compile);

        // Legacy custom scale (`res_scale == -1` + `res_scale_custom`).
        let legacy_custom = r#"{
            "res_scale": -1,
            "res_scale_custom": 1.5
        }"#;
        std::fs::write(dir.join("Config.json"), legacy_custom).unwrap();
        let cfg2 =
            EmulatorConfig::load_or_create(&dir, LaunchMode::Custom).expect("load custom scale");
        assert!((cfg2.res_scale - 1.5).abs() < 1e-5);

        cfg.save(&dir).expect("save config");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_game_config_override_round_trip_and_layering() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_game_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tid = 0x0100_0000_0001_0000_u64;
        let global = EmulatorConfig::default();
        assert!(!EmulatorConfig::has_game_override(&dir, tid));

        let ov = GameConfigOverride {
            docked_mode: Some(false),
            graphics_backend: Some(GraphicsBackend::Vulkan),
            vsync_mode: Some(VSyncMode::Unbounded),
            res_scale: Some(2.5),
            scaling_filter: Some(ScalingFilter::Fsr),
            show_hud: Some(true),
            enable_async_shader_compile: Some(false),
            ..GameConfigOverride::default()
        };
        ov.save(&dir, tid).expect("save game override");
        assert!(EmulatorConfig::has_game_override(&dir, tid));

        let effective = global.effective_for_title(&dir, tid);
        assert!(!effective.docked_mode);
        assert_eq!(effective.vsync_mode, VSyncMode::Unbounded);
        assert!((effective.res_scale - 2.5).abs() < 1e-5);
        assert_eq!(effective.scaling_filter, ScalingFilter::Fsr);
        assert!(effective.show_hud);
        assert!(!effective.enable_async_shader_compile);
        // Unspecified fields inherit global defaults.
        assert!(effective.enable_ptc);
        assert!(effective.enable_shader_cache);

        // Saving an empty override deletes the file cleanly.
        GameConfigOverride::default()
            .save(&dir, tid)
            .expect("delete via empty save");
        assert!(!EmulatorConfig::has_game_override(&dir, tid));
        assert!((sanitize_res_scale(0.1) - 0.5).abs() < 1e-5);
        assert!((sanitize_res_scale(99.0) - 8.0).abs() < 1e-5);
        assert!((sanitize_res_scale(f32::NAN) - 1.0).abs() < 1e-5);
        assert!(
            EmulatorConfig::title_cheats_dir(&dir, tid)
                .to_string_lossy()
                .ends_with("cheats")
        );
        assert!(
            EmulatorConfig::amiibo_dir(&dir)
                .to_string_lossy()
                .ends_with("amiibo")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_mod_zip_extracts_files_and_blocks_path_traversal() {
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("switchemu_mod_zip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("60fps_mod.zip");
        {
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("exefs/1.0.0.pchtxt", opts).unwrap();
            zw.write_all(b"@enabled\n00000000 00000000\n").unwrap();
            zw.start_file("../escape.txt", opts).unwrap();
            zw.write_all(b"evil").unwrap();
            zw.finish().unwrap();
        }
        let tid = 0x0100_1234_5678_0000_u64;
        let (mod_name, count) = super::install_mod_zip(&zip_path, &dir, tid).expect("install mod");
        assert_eq!(mod_name, "60fps_mod");
        assert_eq!(count, 1, "path-traversal entry must be rejected");
        assert!(
            EmulatorConfig::title_mods_dir(&dir, tid)
                .join("60fps_mod/exefs/1.0.0.pchtxt")
                .is_file()
        );
        assert!(
            !EmulatorConfig::title_mods_dir(&dir, tid)
                .join("escape.txt")
                .exists()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_cheat_archive_zip_handles_switch2_switch1_and_pchtxt() {
        let dir = std::env::temp_dir().join(format!("switchemu_cheat_zip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("switchemu_cheats.zip");
        {
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file(
                "atmosphere/contents/0400486024DEC000/cheats/DEFAULT.txt",
                opts,
            )
            .unwrap();
            std::io::Write::write_all(&mut zw, b"[60 FPS Uncap]\n04000000 00000010 D503201F\n")
                .unwrap();
            zw.start_file("cheats/01007EF00011E000/ABCDEF0123456789.txt", opts)
                .unwrap();
            std::io::Write::write_all(&mut zw, b"[Infinite Stamina]\n04000000 00000020 D503201F\n")
                .unwrap();
            zw.start_file("exefs_patches/s2_fps/1.0.0.pchtxt", opts)
                .unwrap();
            std::io::Write::write_all(
                &mut zw,
                b"@nsobid-ABCDEF0123456789\n@enabled\n00000100 1F2003D5\n",
            )
            .unwrap();
            zw.start_file("../../evil.txt", opts).unwrap();
            std::io::Write::write_all(&mut zw, b"[Evil]\n04000000 00000010 00000001\n").unwrap();
            zw.finish().unwrap();
        }
        let rep = super::install_cheat_archive_zip(&zip_path, &dir, None).expect("install");
        assert_eq!(rep.cheat_files_installed, 2);
        assert_eq!(rep.patch_files_installed, 1);
        assert_eq!(rep.switch2_titles, 1);
        assert_eq!(rep.switch1_titles, 1);
        assert!(
            dir.join("mods/contents/0400486024dec000/cheats/DEFAULT.txt")
                .is_file()
        );
        assert!(
            dir.join("mods/contents/01007ef00011e000/cheats/ABCDEF0123456789.txt")
                .is_file()
        );
        assert!(dir.join("mods/exefs_patches/s2_fps/1.0.0.pchtxt").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_channel_config_default_round_trip_and_migration() {
        use super::UpdateChannel;

        let dir =
            std::env::temp_dir().join(format!("switchemu_update_chan_cfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert_eq!(
            EmulatorConfig::default().update_channel,
            UpdateChannel::Stable
        );

        // Legacy Config.json without `update_channel` defaults cleanly to Stable.
        std::fs::write(dir.join("Config.json"), r#"{"version": 58}"#).unwrap();
        let legacy =
            EmulatorConfig::load_or_create(&dir, LaunchMode::Custom).expect("load legacy config");
        assert_eq!(legacy.update_channel, UpdateChannel::Stable);

        // Saving Nightly persists `"update_channel": "nightly"` and round-trips cleanly.
        let nightly_cfg = EmulatorConfig {
            update_channel: UpdateChannel::Nightly,
            ..EmulatorConfig::default()
        };
        nightly_cfg.save(&dir).expect("save nightly config");
        let raw_saved = std::fs::read_to_string(dir.join("Config.json")).expect("read saved");
        assert!(
            raw_saved.contains("\"update_channel\": \"nightly\""),
            "unexpected serialized JSON: {raw_saved}"
        );
        let reloaded =
            EmulatorConfig::load_or_create(&dir, LaunchMode::Custom).expect("reload nightly");
        assert_eq!(reloaded.update_channel, UpdateChannel::Nightly);

        // Migration preserves valid `"nightly"` and falls back to Stable on unknown/missing values.
        let migrated_nightly = EmulatorConfig::migrate_from_value(&serde_json::json!({
            "version": 58,
            "check_updates_on_startup": false,
            "update_channel": "nightly"
        }));
        assert!(!migrated_nightly.check_updates_on_startup);
        assert_eq!(migrated_nightly.update_channel, UpdateChannel::Nightly);

        let migrated_unknown = EmulatorConfig::migrate_from_value(&serde_json::json!({
            "version": 58,
            "update_channel": "canary"
        }));
        assert_eq!(migrated_unknown.update_channel, UpdateChannel::Stable);

        let migrated_missing = EmulatorConfig::migrate_from_value(&serde_json::json!({
            "version": 58
        }));
        assert_eq!(migrated_missing.update_channel, UpdateChannel::Stable);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
