//! Persistent emulator configuration (`Config.json`) with C# Ryujinx
//! compatibility and firmware/key installation utilities.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ryujinx_common::configuration::{
    AntiAliasing, AppDataManager, AspectRatio, GraphicsBackend, LaunchMode, ScalingFilter,
    VSyncMode,
};
use serde::{Deserialize, Serialize};

/// Persistent top-level configuration serialized to `<data_dir>/Config.json`.
///
/// Field names match upstream C# Ryujinx `Config.json` (`snake_case`) so an
/// existing Ryujinx configuration file migrates automatically on load.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct EmulatorConfig {
    /// Configuration schema version (upstream Ryujinx uses 58+).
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
    /// Resolution scale multiplier (`1` = native, `2` = 2x, etc.).
    pub res_scale: i32,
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
    /// Enable high-level emulation of NVN GPU macros (`MacroHLE`).
    pub enable_macro_hle: bool,
    /// Enable Profiled Translation Cache (PTC).
    pub enable_ptc: bool,
    /// Audio backend name (`"cpal"` or `"dummy"`).
    pub audio_backend: String,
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
    /// Per-title attached DLC NSP paths, keyed by lowercase 16-hex title ID.
    pub title_dlc: BTreeMap<String, Vec<PathBuf>>,
    /// Pro Controller keyboard bindings (`button_name -> key_name`).
    pub keyboard_bindings: BTreeMap<String, String>,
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
            res_scale: 1,
            max_anisotropy: -1.0,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_filter_level: 80,
            aspect_ratio: AspectRatio::Fixed16x9,
            enable_shader_cache: true,
            enable_macro_hle: true,
            enable_ptc: true,
            audio_backend: "cpal".to_owned(),
            audio_volume: 1.0,
            system_language: "AmericanEnglish".to_owned(),
            language_code: "en_US".to_owned(),
            system_region: "USA".to_owned(),
            system_time_zone: "UTC".to_owned(),
            keyboard_as_player1: true,
            dark_theme: true,
            library_grid_view: false,
            active_profile: "RyuPlayer".to_owned(),
            log_level: "info".to_owned(),
            ldn_passphrase: String::new(),
            favorites: Vec::new(),
            playtime_secs: BTreeMap::new(),
            title_updates: BTreeMap::new(),
            enabled_mods: BTreeMap::new(),
            title_dlc: BTreeMap::new(),
            keyboard_bindings,
        }
    }
}

const fn default_custom_vsync_interval() -> u32 {
    60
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
    /// Resolves the Ryujinx base data directory from CLI flags and OS conventions.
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
            .join("Ryujinx");
        #[cfg(not(windows))]
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Ryujinx");
        (base, LaunchMode::UserProfile)
    }

    /// Initializes the global [`AppDataManager`] and loads `<data_dir>/Config.json`
    /// (creating defaults if missing, and tolerating unknown legacy C# fields).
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
            if let Ok(parsed) = serde_json::from_str::<Self>(&raw) {
                return Ok(parsed);
            }
            // Fall back to tolerant field-by-field migration from upstream C#
            // Ryujinx `Config.json` without overwriting the user's file.
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                tracing::info!("migrating upstream C# Ryujinx Config.json fields in-memory");
                return Ok(Self::migrate_from_value(&val));
            }
            tracing::warn!("Config.json is not valid JSON; using defaults without overwriting");
            return Ok(Self::default());
        }
        let cfg = Self::default();
        let _ = cfg.save(data_dir);
        Ok(cfg)
    }

    /// Best-effort field-by-field migration from an upstream C# Ryujinx
    /// `Config.json` where enum variants or types may differ (`"OpenGL"`,
    /// `"SDL2"`, numeric `vsync_mode`, etc.).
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
        if let Some(n) = val.get("res_scale").and_then(serde_json::Value::as_i64) {
            cfg.res_scale = i32::try_from(n).unwrap_or(1).clamp(1, 4);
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

#[cfg(test)]
mod tests {
    use super::EmulatorConfig;

    #[test]
    fn config_json_round_trip_and_csharp_migration() {
        let dir = std::env::temp_dir().join(format!("ryujinx_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Simulate a partial C# Ryujinx Config.json with extra legacy keys.
        let legacy = r#"{
            "version": 58,
            "docked_mode": false,
            "res_scale": 2,
            "audio_volume": 0.75,
            "unknown_csharp_field": "ignored"
        }"#;
        std::fs::write(dir.join("Config.json"), legacy).unwrap();

        let cfg =
            EmulatorConfig::load_or_create(&dir, ryujinx_common::configuration::LaunchMode::Custom)
                .expect("load legacy config");
        assert!(!cfg.docked_mode);
        assert_eq!(cfg.res_scale, 2);
        assert!((cfg.audio_volume - 0.75).abs() < 1e-5);
        assert_eq!(cfg.system_time_zone, "UTC"); // defaulted cleanly

        cfg.save(&dir).expect("save config");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
