//! Production desktop graphical user interface built with `iced` 0.14.
//!
//! Provides the full Ryujinx desktop shell:
//! - **Library**: Grid and List views with real decoded Control-NCA / NRO JPEG
//!   icons, search filtering, format & favorites filters, playtime, badges
//!   (`NSP`/`XCI`/`NSZ`/`NRO`, `+Update`, `+DLC`, `+Mod`), and one-click launch.
//! - **Settings**: Tabbed configuration (`General`, `System`, `CPU`, `Graphics`,
//!   `Audio`, `Network`, `Logging`) covering Vulkan/OpenGL backend selection,
//!   `VSync`, resolution scale, anisotropic filtering, aspect ratio, AA, FSR,
//!   shader cache, `MacroHLE`, PPTC, audio volume, locale, and firmware/keys
//!   installers.
//! - **Input**: Player 1--8 selector, live `gilrs` gamepad detection,
//!   keyboard-as-P1 toggle, editable Pro Controller bindings, and defaults reset.
//! - **Content / Properties**: Per-title BKTR update `.nsp`, DLC `.nsp`
//!   packages, Atmosphere/Ryujinx `ExeFS` IPS mod toggles, save/mods directory
//!   launchers, and PPTC/shader cache purge controls.
//! - **Profiles**: Active Switch user profile, system/firmware/keys diagnostics,
//!   and data/screenshot directory shortcuts.

#![deny(unsafe_code)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use iced::widget::{
    button, checkbox, column, container, image, pick_list, row, scrollable, slider, text,
    text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Theme};
use ryujinx_common::configuration::{
    AntiAliasing, AspectRatio, GraphicsBackend, ScalingFilter, VSyncMode,
};
use ryujinx_input::GamepadDriver;
use ryujinx_input::backends::gilrs::GilrsGamepadDriver;

use crate::config::{EmulatorConfig, install_firmware, install_keys};
use crate::emulator::{LibraryEntry, scan_game_library};
use crate::locale::{LocaleKey, LocaleManager, SUPPORTED_LOCALES};

/// Active top-level navigation page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Library,
    Settings,
    Input,
    Content,
    Profiles,
}

/// Sub-tab inside the Settings panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    General,
    System,
    Cpu,
    Graphics,
    Audio,
    Network,
    Logging,
}

impl SettingsTab {
    const ALL: &'static [(Self, &'static str)] = &[
        (Self::General, "General"),
        (Self::System, "System"),
        (Self::Cpu, "CPU"),
        (Self::Graphics, "Graphics"),
        (Self::Audio, "Audio"),
        (Self::Network, "Network"),
        (Self::Logging, "Logging"),
    ];
}

/// Format filter pill in the Library toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatFilter {
    All,
    Nsp,
    Xci,
    Nsz,
    Nro,
}

impl FormatFilter {
    const ALL: &'static [Self] = &[Self::All, Self::Nsp, Self::Xci, Self::Nsz, Self::Nro];

    fn matches(self, fmt_str: &str) -> bool {
        match self {
            Self::All => true,
            Self::Nsp => fmt_str.eq_ignore_ascii_case("NSP"),
            Self::Xci => fmt_str.eq_ignore_ascii_case("XCI"),
            Self::Nsz => fmt_str.eq_ignore_ascii_case("NSZ"),
            Self::Nro => fmt_str.eq_ignore_ascii_case("NRO") || fmt_str.eq_ignore_ascii_case("NSO"),
        }
    }
}

impl fmt::Display for FormatFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("All Formats"),
            Self::Nsp => f.write_str("NSP"),
            Self::Xci => f.write_str("XCI"),
            Self::Nsz => f.write_str("NSZ"),
            Self::Nro => f.write_str("NRO / Homebrew"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiBackend {
    Vulkan,
    OpenGl,
}

impl UiBackend {
    const ALL: &'static [Self] = &[Self::Vulkan, Self::OpenGl];

    const fn from_cfg(v: GraphicsBackend) -> Self {
        match v {
            GraphicsBackend::Vulkan => Self::Vulkan,
            GraphicsBackend::OpenGl => Self::OpenGl,
        }
    }

    const fn to_cfg(self) -> GraphicsBackend {
        match self {
            Self::Vulkan => GraphicsBackend::Vulkan,
            Self::OpenGl => GraphicsBackend::OpenGl,
        }
    }
}

impl fmt::Display for UiBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan => f.write_str("Vulkan"),
            Self::OpenGl => f.write_str("OpenGL"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiVsync {
    Switch,
    Unbounded,
    Custom,
}

impl UiVsync {
    const ALL: &'static [Self] = &[Self::Switch, Self::Unbounded, Self::Custom];

    const fn from_cfg(v: VSyncMode) -> Self {
        match v {
            VSyncMode::Switch => Self::Switch,
            VSyncMode::Unbounded => Self::Unbounded,
            VSyncMode::Custom => Self::Custom,
        }
    }

    const fn to_cfg(self) -> VSyncMode {
        match self {
            Self::Switch => VSyncMode::Switch,
            Self::Unbounded => VSyncMode::Unbounded,
            Self::Custom => VSyncMode::Custom,
        }
    }
}

impl fmt::Display for UiVsync {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Switch => f.write_str("Switch (60 Hz)"),
            Self::Unbounded => f.write_str("Unbounded (Off)"),
            Self::Custom => f.write_str("Custom"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiAnisotropy {
    Auto,
    X2,
    X4,
    X8,
    X16,
}

impl UiAnisotropy {
    const ALL: &'static [Self] = &[Self::Auto, Self::X2, Self::X4, Self::X8, Self::X16];

    fn from_cfg(v: f32) -> Self {
        if v < 0.0 {
            Self::Auto
        } else if v <= 2.5 {
            Self::X2
        } else if v <= 5.0 {
            Self::X4
        } else if v <= 10.0 {
            Self::X8
        } else {
            Self::X16
        }
    }

    const fn to_cfg(self) -> f32 {
        match self {
            Self::Auto => -1.0,
            Self::X2 => 2.0,
            Self::X4 => 4.0,
            Self::X8 => 8.0,
            Self::X16 => 16.0,
        }
    }
}

impl fmt::Display for UiAnisotropy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("Auto"),
            Self::X2 => f.write_str("2x"),
            Self::X4 => f.write_str("4x"),
            Self::X8 => f.write_str("8x"),
            Self::X16 => f.write_str("16x"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiAspect {
    Fixed4x3,
    Fixed16x9,
    Fixed16x10,
    Fixed21x9,
    Stretched,
}

impl UiAspect {
    const ALL: &'static [Self] = &[
        Self::Fixed4x3,
        Self::Fixed16x9,
        Self::Fixed16x10,
        Self::Fixed21x9,
        Self::Stretched,
    ];

    const fn from_cfg(v: AspectRatio) -> Self {
        match v {
            AspectRatio::Fixed4x3 => Self::Fixed4x3,
            AspectRatio::Fixed16x9 => Self::Fixed16x9,
            AspectRatio::Fixed16x10 => Self::Fixed16x10,
            AspectRatio::Fixed21x9 => Self::Fixed21x9,
            AspectRatio::Fixed32x9 | AspectRatio::Stretched => Self::Stretched,
        }
    }

    const fn to_cfg(self) -> AspectRatio {
        match self {
            Self::Fixed4x3 => AspectRatio::Fixed4x3,
            Self::Fixed16x9 => AspectRatio::Fixed16x9,
            Self::Fixed16x10 => AspectRatio::Fixed16x10,
            Self::Fixed21x9 => AspectRatio::Fixed21x9,
            Self::Stretched => AspectRatio::Stretched,
        }
    }
}

impl fmt::Display for UiAspect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed4x3 => f.write_str("4:3"),
            Self::Fixed16x9 => f.write_str("16:9 (Native)"),
            Self::Fixed16x10 => f.write_str("16:10"),
            Self::Fixed21x9 => f.write_str("21:9 Ultrawide"),
            Self::Stretched => f.write_str("Stretch to Fit"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiAa {
    None,
    Fxaa,
    SmaaLow,
    SmaaMedium,
    SmaaHigh,
    SmaaUltra,
}

impl UiAa {
    const ALL: &'static [Self] = &[
        Self::None,
        Self::Fxaa,
        Self::SmaaLow,
        Self::SmaaMedium,
        Self::SmaaHigh,
        Self::SmaaUltra,
    ];

    const fn from_cfg(v: AntiAliasing) -> Self {
        match v {
            AntiAliasing::None => Self::None,
            AntiAliasing::Fxaa => Self::Fxaa,
            AntiAliasing::SmaaLow => Self::SmaaLow,
            AntiAliasing::SmaaMedium => Self::SmaaMedium,
            AntiAliasing::SmaaHigh => Self::SmaaHigh,
            AntiAliasing::SmaaUltra => Self::SmaaUltra,
        }
    }

    const fn to_cfg(self) -> AntiAliasing {
        match self {
            Self::None => AntiAliasing::None,
            Self::Fxaa => AntiAliasing::Fxaa,
            Self::SmaaLow => AntiAliasing::SmaaLow,
            Self::SmaaMedium => AntiAliasing::SmaaMedium,
            Self::SmaaHigh => AntiAliasing::SmaaHigh,
            Self::SmaaUltra => AntiAliasing::SmaaUltra,
        }
    }
}

impl fmt::Display for UiAa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("None"),
            Self::Fxaa => f.write_str("FXAA"),
            Self::SmaaLow => f.write_str("SMAA Low"),
            Self::SmaaMedium => f.write_str("SMAA Medium"),
            Self::SmaaHigh => f.write_str("SMAA High"),
            Self::SmaaUltra => f.write_str("SMAA Ultra"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiScaling {
    Bilinear,
    Nearest,
    Fsr,
    Area,
}

impl UiScaling {
    const ALL: &'static [Self] = &[Self::Bilinear, Self::Nearest, Self::Fsr, Self::Area];

    const fn from_cfg(v: ScalingFilter) -> Self {
        match v {
            ScalingFilter::Bilinear => Self::Bilinear,
            ScalingFilter::Nearest => Self::Nearest,
            ScalingFilter::Fsr => Self::Fsr,
            ScalingFilter::Area => Self::Area,
        }
    }

    const fn to_cfg(self) -> ScalingFilter {
        match self {
            Self::Bilinear => ScalingFilter::Bilinear,
            Self::Nearest => ScalingFilter::Nearest,
            Self::Fsr => ScalingFilter::Fsr,
            Self::Area => ScalingFilter::Area,
        }
    }
}

impl fmt::Display for UiScaling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bilinear => f.write_str("Bilinear"),
            Self::Nearest => f.write_str("Nearest"),
            Self::Fsr => f.write_str("FSR 1.0"),
            Self::Area => f.write_str("Area"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiAudio {
    Cpal,
    Dummy,
}

impl UiAudio {
    const ALL: &'static [Self] = &[Self::Cpal, Self::Dummy];

    fn from_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("dummy") {
            Self::Dummy
        } else {
            Self::Cpal
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Cpal => "cpal",
            Self::Dummy => "dummy",
        }
    }
}

impl fmt::Display for UiAudio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpal => f.write_str("CPAL (Host Audio)"),
            Self::Dummy => f.write_str("Dummy (Silent)"),
        }
    }
}

const LOG_LEVELS: &[&str] = &["error", "warn", "info", "debug"];
const SYSTEM_REGIONS: &[&str] = &["USA", "Europe", "Japan", "Australia", "Taiwan", "China"];
const SYSTEM_LANGUAGES: &[&str] = &[
    "AmericanEnglish",
    "BritishEnglish",
    "Japanese",
    "French",
    "German",
    "LatinAmericanSpanish",
    "Spanish",
    "Italian",
    "Dutch",
    "CanadianFrench",
    "Portuguese",
    "Russian",
    "Korean",
    "TraditionalChinese",
    "SimplifiedChinese",
];
const PLAYER_SLOTS: &[&str] = &[
    "Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6", "Player 7", "Player 8",
    "Handheld",
];

/// Interactive GUI messages.
#[derive(Debug, Clone)]
enum Message {
    SelectTab(Tab),
    SelectSettingsTab(SettingsTab),
    ToggleTheme,
    ToggleLibraryGrid,
    ToggleFavoritesFilter,
    SelectFormatFilter(FormatFilter),
    ToggleFavorite(String),
    SearchChanged(String),
    RefreshLibrary,
    AddGameDir,
    RemoveGameDir(usize),
    OpenSingleRom,
    LaunchRom(PathBuf),
    ManageTitle(usize),
    OpenFolder(PathBuf),
    // Settings
    ToggleDocked(bool),
    SelectBackend(UiBackend),
    SelectVsync(UiVsync),
    SelectAnisotropy(UiAnisotropy),
    SelectAspect(UiAspect),
    SelectAa(UiAa),
    SelectScaling(UiScaling),
    FsrLevelChanged(i32),
    ResScaleChanged(i32),
    ToggleShaderCache(bool),
    ToggleMacroHle(bool),
    TogglePtc(bool),
    SelectAudio(UiAudio),
    VolumeChanged(f32),
    SelectSystemRegion(&'static str),
    SelectSystemLanguage(&'static str),
    TimeZoneChanged(String),
    SelectUiLanguage(&'static str),
    LdnPassphraseChanged(String),
    SelectLogLevel(&'static str),
    ProfileNameChanged(String),
    InstallFirmwareDir,
    InstallFirmwareZip,
    InstallKeysFile,
    PurgeAllPptc,
    SaveConfig,
    ResetDefaults,
    // Input
    SelectPlayerSlot(usize),
    RefreshGamepads,
    ToggleKeyboardP1(bool),
    BindingChanged(String, String),
    ResetKeybindings,
    // Content manager
    PickUpdateNsp(String),
    ClearUpdateNsp(String),
    AddDlcNsp(String),
    RemoveDlcNsp(String, usize),
    ToggleMod(String, String, bool),
    CreateModsFolder(u64),
    PurgeTitlePptc(u64),
    PurgeTitleShaders(u64),
}

struct RyujinxGui {
    data_dir: PathBuf,
    cli_keys: Option<PathBuf>,
    cli_firmware: Option<PathBuf>,
    config: EmulatorConfig,
    locale: LocaleManager,
    tab: Tab,
    settings_tab: SettingsTab,
    format_filter: FormatFilter,
    favorites_only: bool,
    search: String,
    games: Vec<LibraryEntry>,
    icons: Vec<Option<image::Handle>>,
    selected_game: Option<usize>,
    selected_player: usize,
    connected_gamepads: Vec<String>,
    status: String,
}

impl RyujinxGui {
    fn new(
        data_dir: PathBuf,
        mut config: EmulatorConfig,
        extra_rom_dirs: &[PathBuf],
        cli_keys: Option<PathBuf>,
        cli_firmware: Option<PathBuf>,
    ) -> Self {
        for dir in extra_rom_dirs {
            if !config.game_dirs.contains(dir) {
                config.game_dirs.push(dir.clone());
            }
        }
        let locale = LocaleManager::load(&config.language_code);
        let mut gui = Self {
            data_dir,
            cli_keys,
            cli_firmware,
            config,
            locale,
            tab: Tab::Library,
            settings_tab: SettingsTab::Graphics,
            format_filter: FormatFilter::All,
            favorites_only: false,
            search: String::new(),
            games: Vec::new(),
            icons: Vec::new(),
            selected_game: None,
            selected_player: 0,
            connected_gamepads: Vec::new(),
            status: "Ready".to_owned(),
        };
        gui.refresh_library();
        gui.refresh_gamepads();
        gui
    }

    const fn theme(&self) -> Theme {
        if self.config.dark_theme {
            Theme::Dark
        } else {
            Theme::Light
        }
    }

    fn card_style(theme: &Theme) -> container::Style {
        let p = theme.extended_palette();
        container::Style {
            background: Some(Background::Color(p.background.weak.color)),
            border: Border {
                color: p.background.strong.color,
                width: 1.0,
                radius: 8.0.into(),
            },
            ..container::Style::default()
        }
    }

    fn bar_style(theme: &Theme) -> container::Style {
        let p = theme.extended_palette();
        container::Style {
            background: Some(Background::Color(p.background.strong.color)),
            border: Border {
                color: p.background.stronger.color,
                width: 1.0,
                radius: 0.0.into(),
            },
            ..container::Style::default()
        }
    }

    fn badge_style(theme: &Theme) -> container::Style {
        let p = theme.extended_palette();
        container::Style {
            background: Some(Background::Color(p.primary.weak.color)),
            text_color: Some(p.primary.weak.text),
            border: Border {
                color: p.primary.base.color,
                width: 1.0,
                radius: 5.0.into(),
            },
            ..container::Style::default()
        }
    }

    fn ok_badge_style(theme: &Theme) -> container::Style {
        let p = theme.extended_palette();
        container::Style {
            background: Some(Background::Color(p.success.weak.color)),
            text_color: Some(p.success.weak.text),
            border: Border {
                color: p.success.base.color,
                width: 1.0,
                radius: 5.0.into(),
            },
            ..container::Style::default()
        }
    }

    fn warn_badge_style(theme: &Theme) -> container::Style {
        let p = theme.extended_palette();
        container::Style {
            background: Some(Background::Color(p.danger.weak.color)),
            text_color: Some(p.danger.weak.text),
            border: Border {
                color: p.danger.base.color,
                width: 1.0,
                radius: 5.0.into(),
            },
            ..container::Style::default()
        }
    }

    const fn muted_text_color(&self) -> Color {
        if self.config.dark_theme {
            Color::from_rgb(0.68, 0.72, 0.78)
        } else {
            Color::from_rgb(0.35, 0.38, 0.44)
        }
    }

    fn refresh_library(&mut self) {
        let keys_dir = self
            .config
            .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref());
        self.games = scan_game_library(&self.config.game_dirs, keys_dir.as_deref());
        self.icons = self
            .games
            .iter()
            .map(|g| {
                g.meta
                    .icon_jpeg
                    .as_ref()
                    .map(|bytes| image::Handle::from_bytes(bytes.clone()))
            })
            .collect();
        if self.selected_game.is_some_and(|i| i >= self.games.len()) {
            self.selected_game = None;
        }
        self.status = format!(
            "Loaded {} title(s) from {} directory(ies)",
            self.games.len(),
            self.config.game_dirs.len()
        );
    }

    fn refresh_gamepads(&mut self) {
        self.connected_gamepads = GilrsGamepadDriver::new().map_or_else(
            |_| Vec::new(),
            |driver| {
                driver
                    .gamepad_ids()
                    .into_iter()
                    .map(|id| {
                        driver
                            .gamepad(&id)
                            .map_or_else(|| id.clone(), |pad| format!("{} ({id})", pad.name()))
                    })
                    .collect()
            },
        );
    }

    fn spawn_rom_process(&mut self, rom_path: &Path) {
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(err) => {
                self.status = format!("Failed to locate ryujinx binary: {err}");
                return;
            }
        };
        let mut cmd = Command::new(exe);
        cmd.arg(rom_path)
            .arg("--root-data-dir")
            .arg(&self.data_dir)
            .arg("--backend")
            .arg(match self.config.graphics_backend {
                GraphicsBackend::Vulkan => "vulkan",
                GraphicsBackend::OpenGl => "opengl",
            })
            .arg("--audio-backend")
            .arg(&self.config.audio_backend);
        if self.config.docked_mode {
            cmd.arg("--docked");
        } else {
            cmd.arg("--handheld");
        }
        if let Some(ref k) = self.cli_keys {
            cmd.arg("--keys").arg(k);
        }
        if let Some(ref f) = self.cli_firmware {
            cmd.arg("--firmware").arg(f);
        }
        match cmd.spawn() {
            Ok(_) => {
                self.status = format!("Launched {}", rom_path.display());
            }
            Err(err) => {
                self.status = format!("Launch failed: {err}");
            }
        }
    }

    fn open_host_folder(&mut self, path: &Path) {
        let _ = std::fs::create_dir_all(path);
        #[cfg(target_os = "linux")]
        let res = Command::new("xdg-open").arg(path).spawn();
        #[cfg(target_os = "macos")]
        let res = Command::new("open").arg(path).spawn();
        #[cfg(target_os = "windows")]
        let res = Command::new("explorer").arg(path).spawn();
        match res {
            Ok(_) => self.status = format!("Opened {}", path.display()),
            Err(err) => self.status = format!("Folder path: {} ({err})", path.display()),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn update(&mut self, msg: Message) {
        match msg {
            Message::SelectTab(tab) => self.tab = tab,
            Message::SelectSettingsTab(st) => self.settings_tab = st,
            Message::ToggleTheme => {
                self.config.dark_theme = !self.config.dark_theme;
                let _ = self.config.save(&self.data_dir);
            }
            Message::ToggleLibraryGrid => {
                self.config.library_grid_view = !self.config.library_grid_view;
                let _ = self.config.save(&self.data_dir);
            }
            Message::ToggleFavoritesFilter => self.favorites_only = !self.favorites_only,
            Message::SelectFormatFilter(f) => self.format_filter = f,
            Message::ToggleFavorite(tid) => {
                if let Some(pos) = self.config.favorites.iter().position(|t| t == &tid) {
                    self.config.favorites.remove(pos);
                } else {
                    self.config.favorites.push(tid);
                }
                let _ = self.config.save(&self.data_dir);
            }
            Message::SearchChanged(q) => self.search = q,
            Message::RefreshLibrary => self.refresh_library(),
            Message::AddGameDir => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Select Switch Games Directory")
                    .pick_folder()
                {
                    if !self.config.game_dirs.contains(&dir) {
                        self.config.game_dirs.push(dir);
                        let _ = self.config.save(&self.data_dir);
                        self.refresh_library();
                    }
                }
            }
            Message::RemoveGameDir(idx) => {
                if idx < self.config.game_dirs.len() {
                    self.config.game_dirs.remove(idx);
                    let _ = self.config.save(&self.data_dir);
                    self.refresh_library();
                }
            }
            Message::OpenSingleRom => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Open Switch ROM or Homebrew")
                    .add_filter("Switch ROMs", &["nsp", "xci", "nsz", "nro", "nso"])
                    .pick_file()
                {
                    self.spawn_rom_process(&path);
                }
            }
            Message::LaunchRom(path) => {
                let _ = self.config.save(&self.data_dir);
                self.spawn_rom_process(&path);
            }
            Message::ManageTitle(idx) => {
                if idx < self.games.len() {
                    self.selected_game = Some(idx);
                    self.tab = Tab::Content;
                }
            }
            Message::OpenFolder(path) => self.open_host_folder(&path),
            Message::ToggleDocked(v) => {
                self.config.docked_mode = v;
                let _ = self.config.save(&self.data_dir);
            }
            Message::SelectBackend(b) => self.config.graphics_backend = b.to_cfg(),
            Message::SelectVsync(v) => self.config.vsync_mode = v.to_cfg(),
            Message::SelectAnisotropy(a) => self.config.max_anisotropy = a.to_cfg(),
            Message::SelectAspect(a) => self.config.aspect_ratio = a.to_cfg(),
            Message::SelectAa(aa) => self.config.anti_aliasing = aa.to_cfg(),
            Message::SelectScaling(s) => self.config.scaling_filter = s.to_cfg(),
            Message::FsrLevelChanged(v) => self.config.scaling_filter_level = v,
            Message::ResScaleChanged(v) => self.config.res_scale = v,
            Message::ToggleShaderCache(v) => self.config.enable_shader_cache = v,
            Message::ToggleMacroHle(v) => self.config.enable_macro_hle = v,
            Message::TogglePtc(v) => self.config.enable_ptc = v,
            Message::SelectAudio(a) => a.as_str().clone_into(&mut self.config.audio_backend),
            Message::VolumeChanged(v) => self.config.audio_volume = v,
            Message::SelectSystemRegion(r) => r.clone_into(&mut self.config.system_region),
            Message::SelectSystemLanguage(l) => l.clone_into(&mut self.config.system_language),
            Message::TimeZoneChanged(tz) => self.config.system_time_zone = tz,
            Message::SelectUiLanguage(code) => {
                code.clone_into(&mut self.config.language_code);
                self.locale = LocaleManager::load(code);
                self.status = format!("UI language switched to {code}");
            }
            Message::LdnPassphraseChanged(p) => self.config.ldn_passphrase = p,
            Message::SelectLogLevel(lvl) => lvl.clone_into(&mut self.config.log_level),
            Message::ProfileNameChanged(name) => self.config.active_profile = name,
            Message::InstallFirmwareDir => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Select Unpacked Firmware Directory")
                    .pick_folder()
                {
                    match install_firmware(&dir, &self.data_dir) {
                        Ok((dest, n)) => {
                            self.config.firmware_dir = Some(dest);
                            let _ = self.config.save(&self.data_dir);
                            self.status = format!("Installed {n} firmware NCA files");
                        }
                        Err(err) => self.status = format!("Firmware install failed: {err}"),
                    }
                }
            }
            Message::InstallFirmwareZip => {
                if let Some(zip_file) = rfd::FileDialog::new()
                    .set_title("Select Firmware ZIP Archive")
                    .add_filter("ZIP Archive", &["zip"])
                    .pick_file()
                {
                    match install_firmware(&zip_file, &self.data_dir) {
                        Ok((dest, n)) => {
                            self.config.firmware_dir = Some(dest);
                            let _ = self.config.save(&self.data_dir);
                            self.status = format!("Extracted {n} firmware NCA files from ZIP");
                        }
                        Err(err) => self.status = format!("Firmware install failed: {err}"),
                    }
                }
            }
            Message::InstallKeysFile => {
                if let Some(file) = rfd::FileDialog::new()
                    .set_title("Select prod.keys")
                    .add_filter("Switch Keys", &["keys"])
                    .pick_file()
                {
                    match install_keys(&file, &self.data_dir) {
                        Ok(dest) => {
                            self.config.keys_dir = Some(dest);
                            let _ = self.config.save(&self.data_dir);
                            self.refresh_library();
                            "Installed keys and rescanned library".clone_into(&mut self.status);
                        }
                        Err(err) => self.status = format!("Keys install failed: {err}"),
                    }
                }
            }
            Message::PurgeAllPptc => {
                let games_dir = self.data_dir.join("games");
                let mut purged = 0usize;
                if let Ok(entries) = std::fs::read_dir(&games_dir) {
                    for entry in entries.flatten() {
                        let cpu_dir = entry.path().join("cache/cpu");
                        if cpu_dir.is_dir() && std::fs::remove_dir_all(&cpu_dir).is_ok() {
                            purged += 1;
                        }
                    }
                }
                self.status = format!("Purged PPTC cache for {purged} title(s)");
            }
            Message::SaveConfig => match self.config.save(&self.data_dir) {
                Ok(()) => {
                    self.status = format!("Saved {}", self.data_dir.join("Config.json").display());
                }
                Err(err) => self.status = format!("Save failed: {err}"),
            },
            Message::ResetDefaults => {
                let dirs = self.config.game_dirs.clone();
                self.config = EmulatorConfig::default();
                self.config.game_dirs = dirs;
                let _ = self.config.save(&self.data_dir);
                "Reset settings to defaults (game directories preserved)"
                    .clone_into(&mut self.status);
            }
            Message::SelectPlayerSlot(slot) => self.selected_player = slot,
            Message::RefreshGamepads => {
                self.refresh_gamepads();
                self.status = format!("Detected {} controller(s)", self.connected_gamepads.len());
            }
            Message::ToggleKeyboardP1(v) => self.config.keyboard_as_player1 = v,
            Message::BindingChanged(btn, key) => {
                self.config.keyboard_bindings.insert(btn, key);
            }
            Message::ResetKeybindings => {
                self.config.keyboard_bindings = EmulatorConfig::default().keyboard_bindings;
                let _ = self.config.save(&self.data_dir);
                "Reset keyboard bindings to defaults".clone_into(&mut self.status);
            }
            Message::PickUpdateNsp(tid) => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Select Update NSP")
                    .add_filter("Switch Update", &["nsp"])
                    .pick_file()
                {
                    self.config.title_updates.insert(tid, path);
                    let _ = self.config.save(&self.data_dir);
                    "Attached title update NSP".clone_into(&mut self.status);
                }
            }
            Message::ClearUpdateNsp(tid) => {
                self.config.title_updates.remove(&tid);
                let _ = self.config.save(&self.data_dir);
                "Cleared title update".clone_into(&mut self.status);
            }
            Message::AddDlcNsp(tid) => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Select DLC NSP")
                    .add_filter("Switch DLC", &["nsp"])
                    .pick_file()
                {
                    let list = self.config.title_dlc.entry(tid).or_default();
                    if !list.contains(&path) {
                        list.push(path);
                        let _ = self.config.save(&self.data_dir);
                        "Added DLC package".clone_into(&mut self.status);
                    }
                }
            }
            Message::RemoveDlcNsp(tid, idx) => {
                if let Some(list) = self.config.title_dlc.get_mut(&tid) {
                    if idx < list.len() {
                        list.remove(idx);
                        let _ = self.config.save(&self.data_dir);
                        "Removed DLC package".clone_into(&mut self.status);
                    }
                }
            }
            Message::ToggleMod(tid, mod_name, enabled) => {
                let list = self.config.enabled_mods.entry(tid).or_default();
                if enabled {
                    if !list.contains(&mod_name) {
                        list.push(mod_name);
                    }
                } else {
                    list.retain(|m| m != &mod_name);
                }
                let _ = self.config.save(&self.data_dir);
            }
            Message::CreateModsFolder(tid) => {
                let dir = EmulatorConfig::title_mods_dir(&self.data_dir, tid);
                match std::fs::create_dir_all(&dir) {
                    Ok(()) => self.status = format!("Mods directory ready: {}", dir.display()),
                    Err(err) => self.status = format!("Failed to create mods dir: {err}"),
                }
            }
            Message::PurgeTitlePptc(tid) => {
                let dir = self.data_dir.join(format!("games/{tid:016x}/cache/cpu"));
                match std::fs::remove_dir_all(&dir) {
                    Ok(()) => self.status = format!("Purged PPTC cache for {tid:016x}"),
                    Err(_) => self.status = format!("No PPTC cache present for {tid:016x}"),
                }
            }
            Message::PurgeTitleShaders(tid) => {
                let dir = self.data_dir.join(format!("games/{tid:016x}/cache/shader"));
                match std::fs::remove_dir_all(&dir) {
                    Ok(()) => self.status = format!("Purged shader cache for {tid:016x}"),
                    Err(_) => self.status = format!("No shader cache present for {tid:016x}"),
                }
            }
        }
    }

    fn nav_button<'a>(&self, label: String, target: Tab) -> Element<'a, Message> {
        let b = button(text(label).size(14)).on_press(Message::SelectTab(target));
        if self.tab == target {
            b.style(button::primary).into()
        } else {
            b.style(button::secondary).into()
        }
    }

    #[allow(clippy::too_many_lines)]
    fn view(&self) -> Element<'_, Message> {
        let nav = row![
            column![
                text("RYUJINX").size(20),
                text("Rust Edition").size(11).color(self.muted_text_color()),
            ]
            .spacing(1),
            self.nav_button(format!("Library ({})", self.games.len()), Tab::Library),
            self.nav_button(
                self.locale
                    .get(LocaleKey::MenuBarOptionsSettings)
                    .replace('_', ""),
                Tab::Settings
            ),
            self.nav_button("Input".to_owned(), Tab::Input),
            self.nav_button("Content".to_owned(), Tab::Content),
            self.nav_button("Profiles".to_owned(), Tab::Profiles),
            container(row![]).width(Length::Fill),
            button(text("Open ROM...").size(13))
                .style(button::primary)
                .on_press(Message::OpenSingleRom),
            button(
                text(if self.config.docked_mode {
                    "Docked"
                } else {
                    "Handheld"
                })
                .size(13)
            )
            .style(button::secondary)
            .on_press(Message::ToggleDocked(!self.config.docked_mode)),
            button(
                text(if self.config.dark_theme {
                    "Light"
                } else {
                    "Dark"
                })
                .size(13)
            )
            .style(button::secondary)
            .on_press(Message::ToggleTheme),
        ]
        .spacing(8)
        .align_y(Alignment::Center);

        let body: Element<'_, Message> = match self.tab {
            Tab::Library => self.view_library(),
            Tab::Settings => self.view_settings(),
            Tab::Input => self.view_input(),
            Tab::Content => self.view_content(),
            Tab::Profiles => self.view_profiles(),
        };

        let keys_ok = self
            .config
            .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref())
            .is_some();
        let fw_ok = self
            .config
            .resolve_firmware_dir(&self.data_dir, self.cli_firmware.as_deref())
            .is_some();

        let keys_pill =
            container(text(if keys_ok { "Keys: OK" } else { "Keys: Missing" }).size(12))
                .padding([3, 8])
                .style(if keys_ok {
                    Self::ok_badge_style
                } else {
                    Self::warn_badge_style
                });
        let fw_pill = container(text(if fw_ok { "FW: OK" } else { "FW: Missing" }).size(12))
            .padding([3, 8])
            .style(if fw_ok {
                Self::ok_badge_style
            } else {
                Self::warn_badge_style
            });
        let gfx_pill = container(
            text(format!(
                "{} {}x | {}",
                UiBackend::from_cfg(self.config.graphics_backend),
                self.config.res_scale,
                if self.config.docked_mode {
                    "1080p Docked"
                } else {
                    "720p Handheld"
                }
            ))
            .size(12),
        )
        .padding([3, 8])
        .style(Self::badge_style);

        let footer = row![
            text(&self.status).size(13),
            container(row![]).width(Length::Fill),
            text(format!(
                "User: {} | Locale: {}{}",
                self.config.active_profile,
                self.locale.language_code(),
                if self.locale.is_rtl() { " (RTL)" } else { "" }
            ))
            .size(12)
            .color(self.muted_text_color()),
            keys_pill,
            fw_pill,
            gfx_pill,
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        container(
            column![
                container(nav)
                    .padding([10, 14])
                    .width(Length::Fill)
                    .style(Self::bar_style),
                container(body)
                    .padding(14)
                    .width(Length::Fill)
                    .height(Length::Fill),
                container(footer)
                    .padding([8, 14])
                    .width(Length::Fill)
                    .style(Self::bar_style),
            ]
            .spacing(0),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn filtered_indices(&self) -> Vec<usize> {
        let query = self.search.to_ascii_lowercase();
        let mut out: Vec<usize> = self
            .games
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                let tid_hex = format!("{:016x}", entry.meta.title_id);
                if self.favorites_only && !self.config.favorites.contains(&tid_hex) {
                    return false;
                }
                if !self.format_filter.matches(entry.meta.format) {
                    return false;
                }
                if !query.is_empty()
                    && !entry.meta.name.to_ascii_lowercase().contains(&query)
                    && !entry.meta.publisher.to_ascii_lowercase().contains(&query)
                    && !tid_hex.contains(&query)
                {
                    return false;
                }
                true
            })
            .map(|(i, _)| i)
            .collect();

        // Sort favorites first, then alphabetically.
        out.sort_by_key(|&i| {
            let tid_hex = format!("{:016x}", self.games[i].meta.title_id);
            let is_fav = self.config.favorites.contains(&tid_hex);
            (!is_fav, self.games[i].meta.name.to_ascii_lowercase())
        });
        out
    }

    #[allow(clippy::too_many_lines)]
    fn view_library(&self) -> Element<'_, Message> {
        let fav_btn = button(
            text(if self.favorites_only {
                "Favorites: ON"
            } else {
                "Favorites"
            })
            .size(13),
        )
        .style(if self.favorites_only {
            button::primary
        } else {
            button::secondary
        })
        .on_press(Message::ToggleFavoritesFilter);

        let view_btn = button(
            text(if self.config.library_grid_view {
                "View: Grid"
            } else {
                "View: List"
            })
            .size(13),
        )
        .style(button::secondary)
        .on_press(Message::ToggleLibraryGrid);

        let toolbar = row![
            text_input(
                "Search titles by name, publisher, or Title ID...",
                &self.search
            )
            .on_input(Message::SearchChanged)
            .width(Length::Fill),
            pick_list(
                FormatFilter::ALL,
                Some(self.format_filter),
                Message::SelectFormatFilter,
            ),
            fav_btn,
            view_btn,
            button(text("Add Folder").size(13))
                .style(button::secondary)
                .on_press(Message::AddGameDir),
            button(text("Refresh").size(13))
                .style(button::secondary)
                .on_press(Message::RefreshLibrary),
        ]
        .spacing(8)
        .align_y(Alignment::Center);

        let indices = self.filtered_indices();
        let body: Element<'_, Message> = if indices.is_empty() {
            container(
                column![
                    text("No Switch titles match the current filter.").size(17),
                    text("Click 'Add Folder' to point Ryujinx at your ROM directory, or install prod.keys under Settings -> System.")
                        .size(13)
                        .color(self.muted_text_color()),
                ]
                .spacing(6)
                .align_x(Alignment::Center),
            )
            .padding(40)
            .width(Length::Fill)
            .center_x(Length::Fill)
            .style(Self::card_style)
            .into()
        } else if self.config.library_grid_view {
            let mut grid = column![].spacing(12);
            for chunk in indices.chunks(4) {
                let mut r = row![].spacing(12);
                for &idx in chunk {
                    r = r.push(self.view_game_grid_tile(idx));
                }
                for _ in chunk.len()..4 {
                    r = r.push(container(row![]).width(Length::Fill));
                }
                grid = grid.push(r);
            }
            scrollable(grid).height(Length::Fill).into()
        } else {
            let mut list = column![].spacing(8);
            for idx in indices {
                list = list.push(self.view_game_list_row(idx));
            }
            scrollable(list).height(Length::Fill).into()
        };

        column![toolbar, body].spacing(12).into()
    }

    fn view_game_list_row(&self, idx: usize) -> Element<'_, Message> {
        let entry = &self.games[idx];
        let tid_hex = format!("{:016x}", entry.meta.title_id);
        let is_fav = self.config.favorites.contains(&tid_hex);

        let icon_widget: Element<'_, Message> =
            self.icons.get(idx).and_then(Option::as_ref).map_or_else(
                || {
                    container(text(entry.meta.format).size(13))
                        .width(64)
                        .height(64)
                        .center_x(64)
                        .center_y(64)
                        .style(Self::badge_style)
                        .into()
                },
                |handle| image(handle.clone()).width(64).height(64).into(),
            );

        let mut badges = row![
            container(text(entry.meta.format).size(11))
                .padding([2, 6])
                .style(Self::badge_style),
        ]
        .spacing(6);

        if self.config.title_updates.contains_key(&tid_hex) {
            badges = badges.push(
                container(text("UPDATE").size(11))
                    .padding([2, 6])
                    .style(Self::ok_badge_style),
            );
        }
        let dlc_count = self.config.title_dlc.get(&tid_hex).map_or(0, Vec::len);
        if dlc_count > 0 {
            badges = badges.push(
                container(text(format!("DLC x{dlc_count}")).size(11))
                    .padding([2, 6])
                    .style(Self::ok_badge_style),
            );
        }
        let mod_count = self.config.enabled_mods.get(&tid_hex).map_or(0, Vec::len);
        if mod_count > 0 {
            badges = badges.push(
                container(text(format!("MOD x{mod_count}")).size(11))
                    .padding([2, 6])
                    .style(Self::badge_style),
            );
        }

        let publisher = if entry.meta.publisher.is_empty() {
            "Unknown Publisher"
        } else {
            &entry.meta.publisher
        };
        let version = if entry.meta.display_version.is_empty() {
            "0"
        } else {
            &entry.meta.display_version
        };
        let subtitle = format!(
            "{tid_hex}  |  {publisher}  |  v{version}  |  {}",
            format_bytes(entry.file_size),
        );

        let card = row![
            icon_widget,
            column![
                row![text(&entry.meta.name).size(16), badges]
                    .spacing(10)
                    .align_y(Alignment::Center),
                text(subtitle).size(12).color(self.muted_text_color()),
            ]
            .spacing(5)
            .width(Length::Fill),
            button(text(if is_fav { "Fav *" } else { "Fav" }).size(12))
                .style(if is_fav {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::ToggleFavorite(tid_hex)),
            button(text("Properties").size(13))
                .style(button::secondary)
                .on_press(Message::ManageTitle(idx)),
            button(text("Play").size(13))
                .style(button::primary)
                .on_press(Message::LaunchRom(entry.path.clone())),
        ]
        .spacing(12)
        .align_y(Alignment::Center);

        container(card)
            .padding(10)
            .width(Length::Fill)
            .style(Self::card_style)
            .into()
    }

    fn view_game_grid_tile(&self, idx: usize) -> Element<'_, Message> {
        let entry = &self.games[idx];
        let tid_hex = format!("{:016x}", entry.meta.title_id);
        let is_fav = self.config.favorites.contains(&tid_hex);

        let icon_widget: Element<'_, Message> =
            self.icons.get(idx).and_then(Option::as_ref).map_or_else(
                || {
                    container(text(entry.meta.format).size(18))
                        .width(128)
                        .height(128)
                        .center_x(128)
                        .center_y(128)
                        .style(Self::badge_style)
                        .into()
                },
                |handle| image(handle.clone()).width(128).height(128).into(),
            );

        let version = if entry.meta.display_version.is_empty() {
            "0"
        } else {
            &entry.meta.display_version
        };

        let tile = column![
            icon_widget,
            text(&entry.meta.name).size(14),
            text(format!(
                "{} | v{} | {}",
                entry.meta.format,
                version,
                format_bytes(entry.file_size)
            ))
            .size(11)
            .color(self.muted_text_color()),
            row![
                button(text("Play").size(12))
                    .style(button::primary)
                    .on_press(Message::LaunchRom(entry.path.clone())),
                button(text("Props").size(12))
                    .style(button::secondary)
                    .on_press(Message::ManageTitle(idx)),
                button(text(if is_fav { "*" } else { "+" }).size(12))
                    .style(if is_fav {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::ToggleFavorite(tid_hex)),
            ]
            .spacing(6),
        ]
        .spacing(8)
        .align_x(Alignment::Center);

        container(tile)
            .padding(12)
            .width(Length::Fill)
            .style(Self::card_style)
            .into()
    }

    #[allow(clippy::too_many_lines)]
    fn view_settings(&self) -> Element<'_, Message> {
        let mut sub_nav = row![].spacing(6);
        for &(st, label) in SettingsTab::ALL {
            let b = button(text(label).size(13)).on_press(Message::SelectSettingsTab(st));
            sub_nav = sub_nav.push(if self.settings_tab == st {
                b.style(button::primary)
            } else {
                b.style(button::secondary)
            });
        }

        let panel: Element<'_, Message> = match self.settings_tab {
            SettingsTab::General => {
                let mut dirs_col = column![text("Game Directories").size(16)].spacing(6);
                for (i, dir) in self.config.game_dirs.iter().enumerate() {
                    dirs_col = dirs_col.push(
                        row![
                            text(dir.display().to_string()).width(Length::Fill),
                            button(text("Remove").size(12))
                                .style(button::danger)
                                .on_press(Message::RemoveGameDir(i)),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                    );
                }
                dirs_col = dirs_col.push(
                    button(text("Add Game Directory...").size(13))
                        .style(button::secondary)
                        .on_press(Message::AddGameDir),
                );

                column![
                    text("Appearance & UI").size(18),
                    row![
                        text("Theme:").width(160),
                        button(text(if self.config.dark_theme {
                            "Dark (Switch to Light)"
                        } else {
                            "Light (Switch to Dark)"
                        }))
                        .style(button::secondary)
                        .on_press(Message::ToggleTheme),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    row![
                        text("UI Language:").width(160),
                        pick_list(
                            SUPPORTED_LOCALES,
                            SUPPORTED_LOCALES
                                .iter()
                                .copied()
                                .find(|&c| c == self.locale.language_code()),
                            Message::SelectUiLanguage,
                        ),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    dirs_col,
                    row![
                        button(text("Open Data Directory").size(13))
                            .style(button::secondary)
                            .on_press(Message::OpenFolder(self.data_dir.clone())),
                        button(text("Open Screenshots Folder").size(13))
                            .style(button::secondary)
                            .on_press(Message::OpenFolder(EmulatorConfig::screenshots_dir(
                                &self.data_dir
                            ))),
                    ]
                    .spacing(10),
                ]
                .spacing(12)
                .into()
            }
            SettingsTab::System => column![
                text("Console & Horizon OS").size(18),
                checkbox(self.config.docked_mode)
                    .label("Docked Console Mode (1920x1080; uncheck for 1280x720 Handheld)")
                    .on_toggle(Message::ToggleDocked),
                row![
                    text("System Region:").width(160),
                    pick_list(
                        SYSTEM_REGIONS,
                        SYSTEM_REGIONS
                            .iter()
                            .copied()
                            .find(|&r| r == self.config.system_region),
                        Message::SelectSystemRegion,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("System Language:").width(160),
                    pick_list(
                        SYSTEM_LANGUAGES,
                        SYSTEM_LANGUAGES
                            .iter()
                            .copied()
                            .find(|&l| l == self.config.system_language),
                        Message::SelectSystemLanguage,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("Time Zone (IANA):").width(160),
                    text_input("UTC", &self.config.system_time_zone)
                        .on_input(Message::TimeZoneChanged)
                        .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                text("Firmware & Cryptographic Keys").size(18),
                row![
                    button(text("Install Firmware (Folder)").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallFirmwareDir),
                    button(text("Install Firmware (ZIP)").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallFirmwareZip),
                    button(text("Install prod.keys").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallKeysFile),
                ]
                .spacing(10),
            ]
            .spacing(12)
            .into(),
            SettingsTab::Cpu => column![
                text("ARMeilleure AArch64/AArch32 JIT Compiler").size(18),
                checkbox(self.config.enable_ptc)
                    .label("Enable Profiled Persistent Translation Cache (PPTC)")
                    .on_toggle(Message::TogglePtc),
                text("PPTC caches compiled native x86_64 blocks per title under games/<tid>/cache/cpu/pptc.bin for instant warm boots.")
                    .size(12)
                    .color(self.muted_text_color()),
                button(text("Purge All PPTC Caches").size(13))
                    .style(button::danger)
                    .on_press(Message::PurgeAllPptc),
            ]
            .spacing(12)
            .into(),
            SettingsTab::Graphics => column![
                text("GPU Renderer & Presentation").size(18),
                row![
                    text("Graphics Backend:").width(180),
                    pick_list(
                        UiBackend::ALL,
                        Some(UiBackend::from_cfg(self.config.graphics_backend)),
                        Message::SelectBackend,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("VSync Mode:").width(180),
                    pick_list(
                        UiVsync::ALL,
                        Some(UiVsync::from_cfg(self.config.vsync_mode)),
                        Message::SelectVsync,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!("Resolution Scale ({}x):", self.config.res_scale)).width(180),
                    slider(1..=4, self.config.res_scale, Message::ResScaleChanged).width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("Anisotropic Filtering:").width(180),
                    pick_list(
                        UiAnisotropy::ALL,
                        Some(UiAnisotropy::from_cfg(self.config.max_anisotropy)),
                        Message::SelectAnisotropy,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("Aspect Ratio:").width(180),
                    pick_list(
                        UiAspect::ALL,
                        Some(UiAspect::from_cfg(self.config.aspect_ratio)),
                        Message::SelectAspect,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("Anti-Aliasing:").width(180),
                    pick_list(
                        UiAa::ALL,
                        Some(UiAa::from_cfg(self.config.anti_aliasing)),
                        Message::SelectAa,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text("Scaling Filter:").width(180),
                    pick_list(
                        UiScaling::ALL,
                        Some(UiScaling::from_cfg(self.config.scaling_filter)),
                        Message::SelectScaling,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!("FSR Sharpness ({}%):", self.config.scaling_filter_level))
                        .width(180),
                    slider(
                        0..=100,
                        self.config.scaling_filter_level,
                        Message::FsrLevelChanged
                    )
                    .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                checkbox(self.config.enable_shader_cache)
                    .label("Enable Persistent Disk Shader Cache")
                    .on_toggle(Message::ToggleShaderCache),
                checkbox(self.config.enable_macro_hle)
                    .label("Enable NVN GPU Macro High-Level Emulation (MacroHLE)")
                    .on_toggle(Message::ToggleMacroHle),
            ]
            .spacing(10)
            .into(),
            SettingsTab::Audio => column![
                text("Audio Output").size(18),
                row![
                    text("Audio Backend:").width(180),
                    pick_list(
                        UiAudio::ALL,
                        Some(UiAudio::from_str(&self.config.audio_backend)),
                        Message::SelectAudio,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!("Master Volume ({:.0}%):", self.config.audio_volume * 100.0))
                        .width(180),
                    slider(0.0..=1.0, self.config.audio_volume, Message::VolumeChanged)
                        .step(0.05_f32)
                        .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ]
            .spacing(12)
            .into(),
            SettingsTab::Network => column![
                text("Local Wireless (LDN)").size(18),
                row![
                    text("LDN Passphrase:").width(180),
                    text_input("Ryujinx-00000000", &self.config.ldn_passphrase)
                        .on_input(Message::LdnPassphraseChanged)
                        .width(280),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ]
            .spacing(12)
            .into(),
            SettingsTab::Logging => column![
                text("Diagnostics & Tracing").size(18),
                row![
                    text("Log Level:").width(180),
                    pick_list(
                        LOG_LEVELS,
                        LOG_LEVELS
                            .iter()
                            .copied()
                            .find(|&l| l == self.config.log_level),
                        Message::SelectLogLevel,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ]
            .spacing(12)
            .into(),
        };

        let action_bar = row![
            button(text("Save Config.json").size(13))
                .style(button::primary)
                .on_press(Message::SaveConfig),
            button(text("Reset Defaults").size(13))
                .style(button::danger)
                .on_press(Message::ResetDefaults),
        ]
        .spacing(10);

        column![
            sub_nav,
            container(scrollable(panel).height(Length::Fill))
                .padding(16)
                .width(Length::Fill)
                .height(Length::Fill)
                .style(Self::card_style),
            action_bar,
        ]
        .spacing(12)
        .into()
    }

    fn view_input(&self) -> Element<'_, Message> {
        let mut slot_bar = row![].spacing(6);
        for (i, &label) in PLAYER_SLOTS.iter().enumerate() {
            let b = button(text(label).size(12)).on_press(Message::SelectPlayerSlot(i));
            slot_bar = slot_bar.push(if self.selected_player == i {
                b.style(button::primary)
            } else {
                b.style(button::secondary)
            });
        }

        let mut pads_col = column![
            row![
                text("Connected Host Gamepads (gilrs)").size(17),
                button(text("Rescan").size(12))
                    .style(button::secondary)
                    .on_press(Message::RefreshGamepads),
            ]
            .spacing(12)
            .align_y(Alignment::Center),
        ]
        .spacing(6);

        if self.connected_gamepads.is_empty() {
            pads_col = pads_col.push(
                text("No host gamepads detected. Connect a USB/Bluetooth controller or use Keyboard-as-Player-1 below.")
                    .size(13)
                    .color(self.muted_text_color()),
            );
        } else {
            for pad in &self.connected_gamepads {
                pads_col = pads_col.push(text(format!("- {pad}")).size(13));
            }
        }

        let entries: Vec<(&String, &String)> = self.config.keyboard_bindings.iter().collect();
        let mut bindings_grid = column![
            row![
                text(format!(
                    "Pro Controller Keyboard Bindings ({})",
                    PLAYER_SLOTS
                        .get(self.selected_player)
                        .copied()
                        .unwrap_or("Player 1")
                ))
                .size(17),
                button(text("Reset Keybindings").size(12))
                    .style(button::secondary)
                    .on_press(Message::ResetKeybindings),
            ]
            .spacing(12)
            .align_y(Alignment::Center),
        ]
        .spacing(8);

        for pair in entries.chunks(2) {
            let mut r = row![].spacing(24);
            for &(btn, key) in pair {
                let btn_name = btn.clone();
                r = r.push(
                    row![
                        text(btn).width(140),
                        text_input("Key", key)
                            .on_input(move |v| Message::BindingChanged(btn_name.clone(), v))
                            .width(150),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                );
            }
            bindings_grid = bindings_grid.push(r);
        }

        let content = column![
            slot_bar,
            container(pads_col)
                .padding(14)
                .width(Length::Fill)
                .style(Self::card_style),
            container(
                column![
                    checkbox(self.config.keyboard_as_player1)
                        .label("Use Host Keyboard as Player 1 Pro Controller")
                        .on_toggle(Message::ToggleKeyboardP1),
                    bindings_grid,
                ]
                .spacing(12)
            )
            .padding(14)
            .width(Length::Fill)
            .style(Self::card_style),
            button(text("Save Input Settings").size(13))
                .style(button::primary)
                .on_press(Message::SaveConfig),
        ]
        .spacing(12);

        scrollable(content).height(Length::Fill).into()
    }

    #[allow(clippy::too_many_lines)]
    fn view_content(&self) -> Element<'_, Message> {
        let Some(idx) = self.selected_game else {
            return container(
                column![
                    text("Title Properties & Content Manager").size(18),
                    text("Select any title in the Library tab and click 'Properties' to manage BKTR updates, DLC packages, ExeFS IPS mods, saves, and PPTC/shader caches.")
                        .size(13)
                        .color(self.muted_text_color()),
                ]
                .spacing(8),
            )
            .padding(24)
            .width(Length::Fill)
            .style(Self::card_style)
            .into();
        };
        let Some(entry) = self.games.get(idx) else {
            return text("Selected title no longer present.").into();
        };

        let tid = entry.meta.title_id;
        let tid_hex = format!("{tid:016x}");
        let is_fav = self.config.favorites.contains(&tid_hex);

        let icon_widget: Element<'_, Message> =
            self.icons.get(idx).and_then(Option::as_ref).map_or_else(
                || {
                    container(text(entry.meta.format).size(16))
                        .width(88)
                        .height(88)
                        .center_x(88)
                        .center_y(88)
                        .style(Self::badge_style)
                        .into()
                },
                |handle| image(handle.clone()).width(88).height(88).into(),
            );

        let header_card = container(
            row![
                icon_widget,
                column![
                    text(&entry.meta.name).size(20),
                    text(format!(
                        "Title ID: {tid_hex}  |  Format: {}  |  Size: {}",
                        entry.meta.format,
                        format_bytes(entry.file_size)
                    ))
                    .size(13)
                    .color(self.muted_text_color()),
                    text(format!("ROM: {}", entry.path.display()))
                        .size(12)
                        .color(self.muted_text_color()),
                ]
                .spacing(4)
                .width(Length::Fill),
                button(text(if is_fav { "Unfavorite" } else { "Favorite" }).size(13))
                    .style(button::secondary)
                    .on_press(Message::ToggleFavorite(tid_hex.clone())),
                button(text("Launch Title").size(13))
                    .style(button::primary)
                    .on_press(Message::LaunchRom(entry.path.clone())),
            ]
            .spacing(14)
            .align_y(Alignment::Center),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let current_update = self
            .config
            .title_updates
            .get(&tid_hex)
            .map_or_else(|| "None".to_owned(), |p| p.display().to_string());

        let update_card = container(
            column![
                text("Title Update (BKTR NSP)").size(16),
                text(format!("Active update: {current_update}"))
                    .size(13)
                    .color(self.muted_text_color()),
                row![
                    button(text("Select Update NSP...").size(13))
                        .style(button::secondary)
                        .on_press(Message::PickUpdateNsp(tid_hex.clone())),
                    button(text("Clear Update").size(13))
                        .style(button::danger)
                        .on_press(Message::ClearUpdateNsp(tid_hex.clone())),
                ]
                .spacing(10),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let mut dlc_col = column![text("Add-On Content (DLC NSPs)").size(16)].spacing(6);
        if let Some(list) = self.config.title_dlc.get(&tid_hex) {
            if list.is_empty() {
                dlc_col = dlc_col.push(
                    text("No DLC packages attached.")
                        .size(13)
                        .color(self.muted_text_color()),
                );
            } else {
                for (i, path) in list.iter().enumerate() {
                    dlc_col = dlc_col.push(
                        row![
                            text(path.display().to_string())
                                .size(13)
                                .width(Length::Fill),
                            button(text("Remove").size(12))
                                .style(button::danger)
                                .on_press(Message::RemoveDlcNsp(tid_hex.clone(), i)),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                    );
                }
            }
        } else {
            dlc_col = dlc_col.push(
                text("No DLC packages attached.")
                    .size(13)
                    .color(self.muted_text_color()),
            );
        }
        dlc_col = dlc_col.push(
            button(text("Add DLC NSP...").size(13))
                .style(button::secondary)
                .on_press(Message::AddDlcNsp(tid_hex.clone())),
        );
        let dlc_card = container(dlc_col)
            .padding(14)
            .width(Length::Fill)
            .style(Self::card_style);

        let mods_dir = EmulatorConfig::title_mods_dir(&self.data_dir, tid);
        let enabled_mods = self.config.enabled_mods.get(&tid_hex);
        let mut mods_col = column![
            text("Mods (ExeFS IPS / IPS32)").size(16),
            text(mods_dir.display().to_string())
                .size(12)
                .color(self.muted_text_color()),
            row![
                button(text("Ensure Mods Folder").size(13))
                    .style(button::secondary)
                    .on_press(Message::CreateModsFolder(tid)),
                button(text("Open Mods Folder").size(13))
                    .style(button::secondary)
                    .on_press(Message::OpenFolder(mods_dir.clone())),
            ]
            .spacing(8),
        ]
        .spacing(6);

        if let Ok(read_dir) = std::fs::read_dir(&mods_dir) {
            let mut found = 0usize;
            for item in read_dir.flatten() {
                if item.path().is_dir() {
                    found += 1;
                    let name = item.file_name().to_string_lossy().into_owned();
                    let is_on = enabled_mods.is_some_and(|v| v.contains(&name));
                    let tid_c = tid_hex.clone();
                    let mod_c = name.clone();
                    mods_col =
                        mods_col.push(checkbox(is_on).label(name).on_toggle(move |v| {
                            Message::ToggleMod(tid_c.clone(), mod_c.clone(), v)
                        }));
                }
            }
            if found == 0 {
                mods_col = mods_col.push(
                    text("No mod subfolders found inside this directory.")
                        .size(12)
                        .color(self.muted_text_color()),
                );
            }
        }
        let mods_card = container(mods_col)
            .padding(14)
            .width(Length::Fill)
            .style(Self::card_style);

        let saves_dir = EmulatorConfig::title_saves_dir(&self.data_dir, tid);
        let pptc_file = self
            .data_dir
            .join(format!("games/{tid:016x}/cache/cpu/pptc.bin"));
        let pptc_size = std::fs::metadata(&pptc_file).map_or(0, |m| m.len());
        let cache_card = container(
            column![
                text("Saves & Per-Title Caches").size(16),
                text(format!("Save Data: {}", saves_dir.display()))
                    .size(12)
                    .color(self.muted_text_color()),
                text(format!(
                    "PPTC Cache: {}",
                    if pptc_size > 0 {
                        format_bytes(pptc_size)
                    } else {
                        "Not generated yet".to_owned()
                    }
                ))
                .size(12)
                .color(self.muted_text_color()),
                row![
                    button(text("Open Save Folder").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenFolder(saves_dir)),
                    button(text("Purge PPTC Cache").size(13))
                        .style(button::danger)
                        .on_press(Message::PurgeTitlePptc(tid)),
                    button(text("Purge Shader Cache").size(13))
                        .style(button::danger)
                        .on_press(Message::PurgeTitleShaders(tid)),
                ]
                .spacing(10),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let content =
            column![header_card, update_card, dlc_card, mods_card, cache_card].spacing(12);
        scrollable(content).height(Length::Fill).into()
    }

    fn view_profiles(&self) -> Element<'_, Message> {
        let keys_dir = self
            .config
            .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref());
        let fw_dir = self
            .config
            .resolve_firmware_dir(&self.data_dir, self.cli_firmware.as_deref());

        let profile_card = container(
            column![
                text("User Profile").size(18),
                row![
                    text("Active User Name:").width(160),
                    text_input("RyuPlayer", &self.config.active_profile)
                        .on_input(Message::ProfileNameChanged)
                        .width(240),
                    button(text("Save Profile").size(13))
                        .style(button::primary)
                        .on_press(Message::SaveConfig),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        let system_card = container(
            column![
                text("System & Installation Diagnostics").size(18),
                text(format!("Data Root: {}", self.data_dir.display())).size(13),
                text(format!(
                    "Keys Directory: {}",
                    keys_dir
                        .as_ref()
                        .map_or_else(|| "Not installed".to_owned(), |p| p.display().to_string())
                ))
                .size(13),
                text(format!(
                    "Firmware Directory: {}",
                    fw_dir
                        .as_ref()
                        .map_or_else(|| "Not installed".to_owned(), |p| p.display().to_string())
                ))
                .size(13),
                row![
                    button(text("Install Firmware (Folder)").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallFirmwareDir),
                    button(text("Install Firmware (ZIP)").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallFirmwareZip),
                    button(text("Install prod.keys").size(13))
                        .style(button::secondary)
                        .on_press(Message::InstallKeysFile),
                    button(text("Open Data Dir").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenFolder(self.data_dir.clone())),
                ]
                .spacing(8),
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        let about_card = container(
            column![
                text("About Ryujinx (Rust Edition)").size(18),
                text("Native Rust Nintendo Switch emulator -- ARMeilleure AArch64/AArch32 JIT with PPTC, Maxwell GPU + SPIR-V/GLSL shader translator, Vulkan & OpenGL GAL backends, Horizon HOS kernel/services, audio renderer (REV1-15), and native NSP/XCI/NSZ/NRO/BKTR loader.")
                    .size(13)
                    .color(self.muted_text_color()),
            ]
            .spacing(6),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        scrollable(column![profile_card, system_card, about_card].spacing(12))
            .height(Length::Fill)
            .into()
    }
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    #[allow(clippy::cast_precision_loss)]
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{:.1} KiB", b / KIB)
    }
}

/// Launches the `iced` desktop GUI and blocks until the user closes it.
///
/// # Errors
///
/// Returns an error if the `iced` runtime fails to initialize or run.
pub fn run_gui(
    data_dir: PathBuf,
    config: EmulatorConfig,
    extra_rom_dirs: Vec<PathBuf>,
    cli_keys: Option<PathBuf>,
    cli_firmware: Option<PathBuf>,
) -> Result<()> {
    iced::application(
        move || {
            RyujinxGui::new(
                data_dir.clone(),
                config.clone(),
                &extra_rom_dirs,
                cli_keys.clone(),
                cli_firmware.clone(),
            )
        },
        RyujinxGui::update,
        RyujinxGui::view,
    )
    .title("Ryujinx (Rust)")
    .theme(RyujinxGui::theme)
    .window_size((1280.0, 820.0))
    .run()
    .map_err(|err| anyhow::anyhow!("iced GUI error: {err}"))
}
