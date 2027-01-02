// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Production desktop graphical user interface built with `iced` 0.14.
//!
//! Provides the full `SwitchEmu` desktop shell:
//! - **Library**: Grid and List views with real decoded Control-NCA / NRO JPEG
//!   icons, search filtering, format & favorites filters, playtime, badges
//!   (`NSP`/`XCI`/`NSZ`/`NUP`/`NRO`, `+Update`, `+DLC`, `+Mod`), and one-click launch.
//! - **Settings**: Tabbed configuration (`General`, `System`, `CPU`, `Graphics`,
//!   `Audio`, `Network`, `Logging`) covering Vulkan/OpenGL backend selection,
//!   `VSync`, resolution scale, anisotropic filtering, aspect ratio, AA, FSR,
//!   shader cache, `MacroHLE`, PPTC, audio volume, locale, and firmware/keys
//!   installers.
//! - **Input**: Player 1--8 selector, live `gilrs` gamepad detection,
//!   keyboard-as-P1 toggle, editable Pro Controller bindings, and defaults reset.
//! - **Content / Properties**: Per-title BKTR update `.nsp`, DLC `.nsp`
//!   packages, Atmosphère `ExeFS` IPS mod toggles, save/mods directory
//!   launchers, and PPTC/shader cache purge controls.
//! - **Profiles**: Active Switch user profile, system/firmware/keys diagnostics,
//!   and data/screenshot directory shortcuts.

#![deny(unsafe_code)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::Result;
use iced::widget::{
    button, checkbox, column, container, image, pick_list, progress_bar, row, scrollable, slider,
    text, text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Subscription, Task, Theme};
use ryujinx_common::configuration::{
    AntiAliasing, AspectRatio, GraphicsBackend, ScalingFilter, VSyncMode,
};
use ryujinx_common::utilities::utc_time::utc_now_compact_stamp;
use ryujinx_input::GamepadDriver;
use ryujinx_input::backends::gilrs::GilrsGamepadDriver;

use crate::big_picture::{
    BigPictureCommand, BigPictureOverlay, BigPictureState, BigPictureUpdateInfo,
    BigPictureViewProps, DockItem, GamepadNavigator, NavAction, map_iced_key_to_nav,
    view_big_picture,
};
use crate::compat_report::{
    COMPAT_PORTAL_URL, CompatibilityReport, CompatibilityTier, open_url_in_browser,
};
use crate::config::{
    CHEAT_ARCHIVE_URL, DRAM_SIZE_OPTIONS, EmulatorConfig, GameConfigOverride, MAX_RES_SCALE,
    MIN_RES_SCALE, REFRESH_RATE_PRESETS, RES_SCALE_PRESETS, VramUsageModeConfig,
    download_and_install_cheat_archive, install_cheat_archive_zip, install_firmware, install_keys,
    install_mod_zip, sanitize_dram_size_gib, sanitize_res_scale,
};
use crate::crash_report::{
    CrashDumpRecord, DIAGNOSTIC_DUMP_API_URL, DISCORD_INVITE_URL, DiagnosticDumpBundle,
    DiagnosticDumpKind, GITHUB_ISSUES_URL, GITHUB_REPO_URL, UploadedDumpReceipt, WEBSITE_URL,
    WIKI_URL, clear_pending_crash_marker, crash_dumps_dir, latest_log_path, list_local_dumps,
    load_pending_crash_dump,
};
use crate::emulator::{LibraryEntry, scan_game_library, verify_rom_package};
use crate::locale::{LocaleKey, LocaleManager, SUPPORTED_LOCALES};
use crate::save_manager::{
    ExternalEmulatorInstall, backup_title_save_to_zip, delete_title_save,
    detect_external_emulators, find_external_title_save, import_keys_and_firmware,
    import_title_save_from_external, restore_title_save_from_zip, save_backups_dir, save_dir_stats,
    title_save_payload_dir,
};
use crate::shader_precompile::{
    CacheClassification, HostShaderEnvironment, NO_CACHE_EXPLANATION, PrecompileBatchSummary,
    PrecompileProgress, PrecompileTarget, StaleReason, classify_title_cache,
    discover_precompile_targets, export_portable_shader_cache, import_portable_shader_cache,
    inspect_title_portable_stats, precompile_titles,
};
use crate::test_harness::{
    RECORD_CONTROL_ENV, RecordControlCommand, default_replay_filename, replays_dir,
    write_record_control_command,
};
use crate::updater::{
    AppliedUpdate, RELEASES_PAGE_URL, ReleaseUpdateInfo, UpdateChannel, UpdateCheckOutcome,
    check_for_updates_for_channel, current_build_info, download_and_apply_update,
    relaunch_updated_binary,
};

/// Embedded transparent `SwitchEmu` retro "SE" emblem PNG (256x256) used for
/// the desktop window icon, navigation header, empty-library hero, fallback
/// title icon, and About panel.
const BRAND_LOGO_PNG: &[u8] = include_bytes!("../assets/branding/logo-icon.png");

/// Decode the embedded `SwitchEmu` emblem into an `iced` OS window/taskbar icon.
fn load_app_window_icon() -> Option<iced::window::Icon> {
    let img = ::image::load_from_memory(BRAND_LOGO_PNG).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    iced::window::icon::from_rgba(img.into_raw(), w, h).ok()
}

/// Active top-level navigation page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Library,
    Settings,
    Input,
    Content,
    Profiles,
    Support,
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
    Nup,
    Nro,
}

impl FormatFilter {
    const ALL: &'static [Self] = &[
        Self::All,
        Self::Nsp,
        Self::Xci,
        Self::Nsz,
        Self::Nup,
        Self::Nro,
    ];

    fn matches(self, fmt_str: &str) -> bool {
        match self {
            Self::All => true,
            Self::Nsp => fmt_str.eq_ignore_ascii_case("NSP"),
            Self::Xci => fmt_str.eq_ignore_ascii_case("XCI"),
            Self::Nsz => fmt_str.eq_ignore_ascii_case("NSZ"),
            Self::Nup => {
                fmt_str.eq_ignore_ascii_case("NUP") || fmt_str.eq_ignore_ascii_case("NUP (S2)")
            }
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
            Self::Nup => f.write_str("NUP (Switch 2)"),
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
    Fixed32x9,
    Stretched,
}

impl UiAspect {
    const ALL: &'static [Self] = &[
        Self::Fixed4x3,
        Self::Fixed16x9,
        Self::Fixed16x10,
        Self::Fixed21x9,
        Self::Fixed32x9,
        Self::Stretched,
    ];

    const fn from_cfg(v: AspectRatio) -> Self {
        match v {
            AspectRatio::Fixed4x3 => Self::Fixed4x3,
            AspectRatio::Fixed16x9 => Self::Fixed16x9,
            AspectRatio::Fixed16x10 => Self::Fixed16x10,
            AspectRatio::Fixed21x9 => Self::Fixed21x9,
            AspectRatio::Fixed32x9 => Self::Fixed32x9,
            AspectRatio::Stretched => Self::Stretched,
        }
    }

    const fn to_cfg(self) -> AspectRatio {
        match self {
            Self::Fixed4x3 => AspectRatio::Fixed4x3,
            Self::Fixed16x9 => AspectRatio::Fixed16x9,
            Self::Fixed16x10 => AspectRatio::Fixed16x10,
            Self::Fixed21x9 => AspectRatio::Fixed21x9,
            Self::Fixed32x9 => AspectRatio::Fixed32x9,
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
            Self::Fixed32x9 => f.write_str("32:9 Super Ultrawide"),
            Self::Stretched => f.write_str("Stretch to Fit"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiVramMode {
    Conservative,
    Balanced,
    Aggressive,
    HighEnd,
}

impl UiVramMode {
    const ALL: &'static [Self] = &[
        Self::Conservative,
        Self::Balanced,
        Self::Aggressive,
        Self::HighEnd,
    ];

    const fn from_cfg(v: VramUsageModeConfig) -> Self {
        match v {
            VramUsageModeConfig::Conservative => Self::Conservative,
            VramUsageModeConfig::Balanced => Self::Balanced,
            VramUsageModeConfig::Aggressive => Self::Aggressive,
            VramUsageModeConfig::HighEnd => Self::HighEnd,
        }
    }

    const fn to_cfg(self) -> VramUsageModeConfig {
        match self {
            Self::Conservative => VramUsageModeConfig::Conservative,
            Self::Balanced => VramUsageModeConfig::Balanced,
            Self::Aggressive => VramUsageModeConfig::Aggressive,
            Self::HighEnd => VramUsageModeConfig::HighEnd,
        }
    }
}

impl fmt::Display for UiVramMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Conservative => f.write_str("Conservative (Low VRAM / Handheld)"),
            Self::Balanced => f.write_str("Balanced (Default)"),
            Self::Aggressive => f.write_str("Aggressive (8 GiB+ GPU)"),
            Self::HighEnd => f.write_str("High-End (12 GiB+ / Leak-Guarded)"),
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
    ResScaleChanged(f32),
    ToggleTarget4k(bool),
    ToggleAutoPerfTune(bool),
    SelectAutoTargetFps(u32),
    RunHardwareAutoTune,
    CustomVsyncHzChanged(u32),
    ToggleAsyncShaders(bool),
    ToggleSkipDraw(bool),
    ToggleTextureRecompression(bool),
    SelectVramMode(UiVramMode),
    ToggleShowHud(bool),
    ToggleDiscordRpc(bool),
    TurboMultiplierChanged(f32),
    ToggleShaderCache(bool),
    ToggleMacroHle(bool),
    TogglePtc(bool),
    SelectDramSize(u32),
    ToggleMatchSystemTime(bool),
    AdjustRtcOffsetSecs(i64),
    ResetRtcOffset,
    ToggleGdbStub(bool),
    GdbPortChanged(String),
    SelectAudio(UiAudio),
    SelectAudioDevice(String),
    ToggleAudioTimeStretch(bool),
    VolumeChanged(f32),
    SelectSystemRegion(&'static str),
    SelectSystemLanguage(&'static str),
    TimeZoneChanged(String),
    SelectUiLanguage(&'static str),
    LdnPassphraseChanged(String),
    SelectLogLevel(&'static str),
    ProfileNameChanged(String),
    PickAmiiboFile,
    SelectAmiiboPreset(usize),
    ClearSelectedAmiibo,
    InstallFirmwareDir,
    InstallFirmwareZip,
    InstallKeysFile,
    PurgeAllPptc,
    PrecompileAllShaders { force: bool },
    PrecompileStaleShaders,
    PrecompileTitleShaders(u64, bool),
    CancelShaderPrecompile,
    DismissPrecompileSummary,
    DismissStaleShaderBanner,
    ExportTitleShaders(u64),
    ImportTitleShaders(u64),
    PollShaderPrecompile,
    SaveConfig,
    ResetDefaults,
    // Input
    SelectPlayerSlot(usize),
    RefreshGamepads,
    ToggleKeyboardP1(bool),
    DeadzoneChanged(f32),
    GyroSensitivityChanged(f32),
    RumbleStrengthChanged(f32),
    MousePanningSensChanged(f32),
    ToggleDsu(bool),
    DsuHostChanged(String),
    DsuPortChanged(String),
    DsuSlotChanged(u8),
    StartCaptureBinding(String),
    KeyboardCaptured(iced::keyboard::Event),
    BindingChanged(String, String),
    ResetKeybindings,
    // Save manager & cross-emulator sync
    BackupTitleSave(u64),
    RestoreTitleSave(u64),
    DeleteTitleSave(u64),
    ImportExternalSave(usize, u64),
    ImportExternalKeysFw(usize),
    RescanExternalEmulators,
    // Content manager
    PickUpdateNsp(String),
    ClearUpdateNsp(String),
    AddDlcNsp(String),
    RemoveDlcNsp(String, usize),
    ToggleMod(String, String, bool),
    CreateModsFolder(u64),
    InstallModZip(u64, String),
    ToggleCheat(String, String, bool),
    SetAllCheats(String, u64, bool),
    CreateCheatsFolder(u64),
    ImportCheatArchive(Option<u64>),
    DownloadCheatArchive,
    NewCheatNameChanged(String),
    NewCheatBidChanged(String),
    NewCheatCodeChanged(String),
    SaveCustomCheat(u64),
    PurgeTitlePptc(u64),
    PurgeTitleShaders(u64),
    // Per-game custom config overrides
    GameOvDocked(Option<bool>),
    GameOvBackend(Option<UiBackend>),
    GameOvVsync(Option<UiVsync>),
    GameOvResScale(Option<f32>),
    GameOvScaling(Option<UiScaling>),
    GameOvAa(Option<UiAa>),
    GameOvAsyncShaders(Option<bool>),
    GameOvSkipDraw(Option<bool>),
    GameOvTextureRecomp(Option<bool>),
    GameOvVramMode(Option<UiVramMode>),
    GameOvDramSize(Option<u32>),
    GameOvShaderCache(Option<bool>),
    GameOvMacroHle(Option<bool>),
    GameOvPtc(Option<bool>),
    GameOvShowHud(Option<bool>),
    SaveGameOverride(u64),
    ResetGameOverride(u64),
    // Switch 2 Joy-Con 2 mouse, ROM integrity, compatibility portal & Big Picture Mode
    ToggleJoycon2Mouse(bool),
    OpenCompatPortal,
    OpenExternalUrl(&'static str),
    OpenUploadedDumpUrl,
    OpenSupportForTitle(Option<usize>),
    SupportKindSelected(DiagnosticDumpKind),
    SupportTitleSelected(String),
    SupportSummaryChanged(String),
    SupportIncludeLogsToggled(bool),
    SupportIncludeCrashToggled(bool),
    UploadDiagnosticDump,
    ExportDiagnosticDumpZip,
    FileGitHubIssuePrefilled,
    DismissPendingCrash,
    RefreshLocalDumps,
    VerifyTitleRom(usize),
    SubmitCompatReport(usize),
    ExportCompatReport(usize),
    ToggleBigPicture,
    BigPictureNav(NavAction),
    BigPictureClickCard(usize),
    BigPictureClickDock(DockItem),
    BigPictureOverlayRow(usize),
    BigPictureGamepadTick,
    GlobalKeyEvent(iced::keyboard::Event),
    // Human controller input recording & replay
    ToggleInputRecording(Option<u64>),
    PickReplayScript,
    ClearReplayScript,
    PollRunningGame,
    // Application update checker & verified self-updater
    CheckForUpdates,
    InstallAvailableUpdate,
    ToggleUpdateReleaseNotes,
    DismissUpdateBanner,
    OpenUpdateReleasePage,
    ToggleCheckUpdatesOnStartup(bool),
    SelectUpdateChannel(UpdateChannel),
    PollUpdateTasks,
    PollBackgroundTasks,
}

#[derive(Debug, Clone)]
enum GuiUpdateState {
    Idle,
    Checking {
        channel: UpdateChannel,
    },
    UpToDate {
        channel: UpdateChannel,
        latest_label: String,
    },
    Available(Box<ReleaseUpdateInfo>),
    Installing {
        info: Box<ReleaseUpdateInfo>,
        stage: String,
    },
    Restarting {
        new_label: String,
        channel: UpdateChannel,
    },
    Failed {
        info: Option<Box<ReleaseUpdateInfo>>,
        message: String,
    },
}

enum UpdateInstallEvent {
    Stage(String),
    Done(Box<AppliedUpdate>),
    Failed(String),
}

/// What to tell the user about a game process that did not exit cleanly.
fn game_exit_failure(status: std::process::ExitStatus, data_dir: &Path) -> Option<String> {
    if status.success() {
        return None;
    }
    // Windows reports crashes as `NTSTATUS` values, which are only known in hex.
    let code = match status.code() {
        Some(code) if (0..=0xFFFF).contains(&code) => format!("exit code {code}"),
        Some(code) => format!("exit code 0x{code:08X}"),
        None => status.to_string(),
    };
    Some(format!(
        "Game stopped unexpectedly ({code}). Log: {}",
        latest_log_path(data_dir).display()
    ))
}

struct RunningGameProcess {
    child: std::process::Child,
    title_id: Option<u64>,
    control_file: PathBuf,
}

struct StartupProbeResult {
    audio_output_devices: Vec<String>,
    external_emulators: Vec<ExternalEmulatorInstall>,
    shader_env: Option<HostShaderEnvironment>,
}

enum PrecompileEvent {
    Progress(PrecompileProgress),
    Done(PrecompileBatchSummary),
    Failed(String),
}

#[derive(Debug, Clone)]
enum GuiPrecompileState {
    Idle,
    Running {
        progress: PrecompileProgress,
        cancel_requested: bool,
    },
    Finished(PrecompileBatchSummary),
    Failed(String),
}

#[allow(clippy::struct_excessive_bools)]
struct SwitchEmuGui {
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
    brand_logo: image::Handle,
    selected_game: Option<usize>,
    selected_game_override: GameConfigOverride,
    selected_player: usize,
    capturing_binding: Option<String>,
    connected_gamepads: Vec<String>,
    audio_output_devices: Vec<String>,
    external_emulators: Vec<ExternalEmulatorInstall>,
    big_picture_mode: bool,
    big_picture: BigPictureState,
    gamepad_driver: Option<GilrsGamepadDriver>,
    gamepad_nav: GamepadNavigator,
    last_verify_summary: Option<String>,
    // In-app Bug Report, Crash Dump & Community Support state
    pending_crash: Option<(PathBuf, CrashDumpRecord)>,
    support_kind: DiagnosticDumpKind,
    support_title_label: String,
    support_summary: String,
    support_include_logs: bool,
    support_include_crash: bool,
    last_uploaded_dump: Option<UploadedDumpReceipt>,
    last_exported_dump_path: Option<PathBuf>,
    local_dumps: Vec<PathBuf>,
    // Switch 2 & Switch 1 Custom Cheat Builder inputs
    new_cheat_name: String,
    new_cheat_bid: String,
    new_cheat_code: String,
    // Human controller input recording & deterministic replay state
    record_input_path: Option<PathBuf>,
    replay_input_path: Option<PathBuf>,
    running_game: Option<RunningGameProcess>,
    // Built-in update checker & verified self-updater state
    relaunch_args: Vec<String>,
    update_channel_override: Option<UpdateChannel>,
    update_state: GuiUpdateState,
    update_banner_dismissed: bool,
    show_release_notes: bool,
    silent_startup_check: bool,
    update_check_rx: Option<mpsc::Receiver<std::result::Result<UpdateCheckOutcome, String>>>,
    update_install_rx: Option<mpsc::Receiver<UpdateInstallEvent>>,
    library_scanning: bool,
    library_scan_rx: Option<mpsc::Receiver<Vec<LibraryEntry>>>,
    startup_probe_rx: Option<mpsc::Receiver<StartupProbeResult>>,
    // Offline shader pre-compiler & stale driver cache detection state
    shader_env: Option<HostShaderEnvironment>,
    stale_shader_titles: Vec<(PrecompileTarget, StaleReason)>,
    stale_banner_dismissed: bool,
    precompile_state: GuiPrecompileState,
    precompile_cancel: Option<Arc<AtomicBool>>,
    precompile_rx: Option<mpsc::Receiver<PrecompileEvent>>,
    status: String,
}

impl SwitchEmuGui {
    fn new(options: GuiLaunchOptions) -> Self {
        let GuiLaunchOptions {
            data_dir,
            mut config,
            extra_rom_dirs,
            cli_keys,
            cli_firmware,
            start_big_picture,
            relaunch_args,
            update_channel_override,
        } = options;
        for dir in &extra_rom_dirs {
            if !config.game_dirs.contains(dir) {
                config.game_dirs.push(dir.clone());
            }
        }
        let locale = LocaleManager::load(&config.language_code);
        let audio_output_devices = vec!["Auto (System Default)".to_owned()];
        let pending_crash = load_pending_crash_dump(&data_dir);
        let has_crash = pending_crash.is_some();
        let local_dumps = list_local_dumps(&data_dir);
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
            brand_logo: image::Handle::from_bytes(BRAND_LOGO_PNG),
            selected_game: None,
            selected_game_override: GameConfigOverride::default(),
            selected_player: 0,
            capturing_binding: None,
            connected_gamepads: Vec::new(),
            audio_output_devices,
            external_emulators: Vec::new(),
            big_picture_mode: start_big_picture,
            big_picture: BigPictureState::default(),
            gamepad_driver: GilrsGamepadDriver::new().ok(),
            gamepad_nav: GamepadNavigator::default(),
            last_verify_summary: None,
            pending_crash,
            support_kind: if has_crash {
                DiagnosticDumpKind::CrashDump
            } else {
                DiagnosticDumpKind::BugReport
            },
            support_title_label: "General / Application / Launcher".to_owned(),
            support_summary: String::new(),
            support_include_logs: true,
            support_include_crash: has_crash,
            last_uploaded_dump: None,
            last_exported_dump_path: None,
            local_dumps,
            new_cheat_name: String::new(),
            new_cheat_bid: "DEFAULT".to_owned(),
            new_cheat_code: String::new(),
            record_input_path: None,
            replay_input_path: None,
            running_game: None,
            relaunch_args,
            update_channel_override,
            update_state: GuiUpdateState::Idle,
            update_banner_dismissed: false,
            show_release_notes: false,
            silent_startup_check: false,
            update_check_rx: None,
            update_install_rx: None,
            library_scanning: false,
            library_scan_rx: None,
            startup_probe_rx: None,
            shader_env: None,
            stale_shader_titles: Vec::new(),
            stale_banner_dismissed: false,
            precompile_state: GuiPrecompileState::Idle,
            precompile_cancel: None,
            precompile_rx: None,
            status: "Ready".to_owned(),
        };
        gui.refresh_gamepads();
        gui.start_library_scan();
        gui.start_startup_probe();
        if gui.config.check_updates_on_startup {
            gui.start_update_check(true);
        }
        gui
    }

    fn subscription(&self) -> Subscription<Message> {
        if self.capturing_binding.is_some() {
            return iced::keyboard::listen().map(Message::KeyboardCaptured);
        }
        let mut subs = vec![iced::keyboard::listen().map(Message::GlobalKeyEvent)];
        if self.big_picture_mode {
            subs.push(
                iced::time::every(Duration::from_millis(50))
                    .map(|_| Message::BigPictureGamepadTick),
            );
        }
        if self.running_game.is_some() {
            subs.push(
                iced::time::every(Duration::from_millis(500)).map(|_| Message::PollRunningGame),
            );
        }
        if self.update_check_rx.is_some() || self.update_install_rx.is_some() {
            subs.push(
                iced::time::every(Duration::from_millis(150)).map(|_| Message::PollUpdateTasks),
            );
        }
        if self.library_scan_rx.is_some() || self.startup_probe_rx.is_some() {
            subs.push(
                iced::time::every(Duration::from_millis(100)).map(|_| Message::PollBackgroundTasks),
            );
        }
        if self.precompile_rx.is_some() {
            subs.push(
                iced::time::every(Duration::from_millis(100))
                    .map(|_| Message::PollShaderPrecompile),
            );
        }
        Subscription::batch(subs)
    }

    fn start_startup_probe(&mut self) {
        let data_dir = self.data_dir.clone();
        let probe_vulkan = self.config.graphics_backend == GraphicsBackend::Vulkan;
        let (tx, rx) = mpsc::channel();
        if std::thread::Builder::new()
            .name("switchemu-startup-probe".to_owned())
            .spawn(move || {
                let mut audio_output_devices = vec!["Auto (System Default)".to_owned()];
                for dev in
                    ryujinx_audio::backends::cpal::CpalHardwareDeviceDriver::list_output_devices()
                {
                    if !audio_output_devices.contains(&dev) {
                        audio_output_devices.push(dev);
                    }
                }
                let external_emulators = detect_external_emulators(&data_dir);
                let shader_env = if probe_vulkan {
                    HostShaderEnvironment::probe_vulkan().ok()
                } else {
                    None
                };
                let _ = tx.send(StartupProbeResult {
                    audio_output_devices,
                    external_emulators,
                    shader_env,
                });
            })
            .is_ok()
        {
            self.startup_probe_rx = Some(rx);
        }
    }

    fn start_library_scan(&mut self) {
        if self.config.game_dirs.is_empty() {
            self.games.clear();
            self.icons.clear();
            self.selected_game = None;
            self.library_scanning = false;
            self.library_scan_rx = None;
            "Ready — click 'Add Folder' or 'Open ROM...' to get started"
                .clone_into(&mut self.status);
            return;
        }
        let dirs = self.config.game_dirs.clone();
        let keys_dir = self
            .config
            .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref());
        let (tx, rx) = mpsc::channel();
        if std::thread::Builder::new()
            .name("switchemu-library-scan".to_owned())
            .spawn(move || {
                let games = scan_game_library(&dirs, keys_dir.as_deref());
                let _ = tx.send(games);
            })
            .is_ok()
        {
            self.library_scanning = true;
            self.library_scan_rx = Some(rx);
            self.status = format!(
                "Scanning {} game directory(ies)...",
                self.config.game_dirs.len()
            );
        } else {
            let keys_dir = self
                .config
                .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref());
            let games = scan_game_library(&self.config.game_dirs, keys_dir.as_deref());
            self.apply_scanned_games(games);
        }
    }

    fn apply_scanned_games(&mut self, games: Vec<LibraryEntry>) {
        self.library_scanning = false;
        self.games = games;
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
        if self.big_picture_mode {
            self.big_picture.banner = Some(self.status.clone());
        }
        self.refresh_stale_shader_status();
    }

    fn refresh_stale_shader_status(&mut self) {
        let Some(ref env) = self.shader_env else {
            self.stale_shader_titles.clear();
            return;
        };
        let targets = discover_precompile_targets(
            &self.data_dir,
            &self.config.game_dirs,
            None,
            Some(&self.games),
        );
        let mut stale = Vec::new();
        for target in targets {
            if let CacheClassification::NeedsCompile { reason, .. } =
                classify_title_cache(&self.data_dir, target.title_id, env, false)
            {
                stale.push((target, reason));
            }
        }
        self.stale_shader_titles = stale;
    }

    fn shader_cache_mutation_block_reason(&mut self) -> Option<&'static str> {
        self.poll_running_game();
        if self.running_game.is_some() {
            return Some("Close the running game before modifying or importing a shader cache");
        }
        if self.precompile_rx.is_some() {
            return Some(
                "Wait for or cancel the active shader pre-compile before modifying or importing a shader cache",
            );
        }
        None
    }

    fn import_title_shader_cache_from_path(&mut self, tid: u64, src: &Path) -> bool {
        if let Some(reason) = self.shader_cache_mutation_block_reason() {
            reason.clone_into(&mut self.status);
            self.big_picture.banner = Some(reason.to_owned());
            return false;
        }
        let (title_name, rom_path) = self
            .games
            .iter()
            .find(|g| g.meta.title_id == tid)
            .map_or_else(
                || (format!("Title {tid:016x}"), None),
                |g| (g.meta.name.clone(), Some(g.path.clone())),
            );
        match import_portable_shader_cache(&self.data_dir, tid, src) {
            Ok(rep) => {
                self.refresh_stale_shader_status();
                self.status = format!(
                    "Imported {} portable shader(s) ({}) for {title_name} — starting GPU pre-compile...",
                    rep.program_count,
                    format_bytes(rep.bytes_imported)
                );
                if self.config.graphics_backend == GraphicsBackend::Vulkan
                    && self.precompile_rx.is_none()
                    && self.running_game.is_none()
                {
                    self.start_precompile_targets(
                        vec![PrecompileTarget {
                            title_id: tid,
                            title_name,
                            rom_path,
                        }],
                        false,
                    );
                }
                true
            }
            Err(err) => {
                self.status = format!("Shader cache import failed: {err:#}");
                false
            }
        }
    }

    fn start_precompile_targets(&mut self, targets: Vec<PrecompileTarget>, force: bool) {
        if self.precompile_rx.is_some() {
            "Shader pre-compilation is already in progress".clone_into(&mut self.status);
            self.big_picture.banner = Some(self.status.clone());
            return;
        }
        self.poll_running_game();
        if self.running_game.is_some() {
            let msg = "Close the running game before pre-compiling shader caches";
            msg.clone_into(&mut self.status);
            self.big_picture.banner = Some(msg.to_owned());
            return;
        }
        if targets.is_empty() {
            let msg = "No titles discovered to pre-compile";
            msg.clone_into(&mut self.status);
            self.big_picture.banner = Some(msg.to_owned());
            return;
        }

        let initial_progress = PrecompileProgress {
            game_idx: 1,
            total_games: targets.len(),
            title_id: targets[0].title_id,
            title_name: targets[0].title_name.clone(),
            compiled: 0,
            total_shaders: 0,
            stage_label: "Initializing headless Vulkan pre-compiler...".to_owned(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let data_dir = self.data_dir.clone();
        let config = self.config.clone();
        let thread_cancel = Arc::clone(&cancel);

        match std::thread::Builder::new()
            .name("switchemu-shader-precompile".to_owned())
            .spawn(move || {
                let tx_prog = tx.clone();
                let res = precompile_titles(
                    &data_dir,
                    &config,
                    &targets,
                    force,
                    &thread_cancel,
                    move |p| {
                        let _ = tx_prog.send(PrecompileEvent::Progress(p));
                    },
                );
                match res {
                    Ok(summary) => {
                        let _ = tx.send(PrecompileEvent::Done(summary));
                    }
                    Err(err) => {
                        let _ = tx.send(PrecompileEvent::Failed(format!("{err:#}")));
                    }
                }
            }) {
            Ok(_) => {
                self.precompile_state = GuiPrecompileState::Running {
                    progress: initial_progress,
                    cancel_requested: false,
                };
                self.precompile_cancel = Some(cancel);
                self.precompile_rx = Some(rx);
                "Pre-compiling Vulkan shader caches...".clone_into(&mut self.status);
                self.big_picture.banner = Some(self.status.clone());
            }
            Err(err) => {
                let msg = format!("Failed to launch shader pre-compiler thread: {err}");
                self.precompile_state = GuiPrecompileState::Failed(msg.clone());
                self.status.clone_from(&msg);
                self.big_picture.banner = Some(msg);
            }
        }
    }

    fn poll_shader_precompile(&mut self) {
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(ref rx) = self.precompile_rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            self.precompile_rx = None;
            self.precompile_cancel = None;
        }

        for ev in events {
            match ev {
                PrecompileEvent::Progress(progress) => {
                    let cancel_requested = matches!(
                        self.precompile_state,
                        GuiPrecompileState::Running {
                            cancel_requested: true,
                            ..
                        }
                    );
                    let status = format!(
                        "Pre-compiling [{}/{}] {}: {} ({}/{})",
                        progress.game_idx,
                        progress.total_games,
                        progress.title_name,
                        progress.stage_label,
                        progress.compiled,
                        progress.total_shaders,
                    );
                    self.status.clone_from(&status);
                    self.big_picture.banner = Some(status);
                    self.precompile_state = GuiPrecompileState::Running {
                        progress,
                        cancel_requested,
                    };
                }
                PrecompileEvent::Done(summary) => {
                    self.precompile_rx = None;
                    self.precompile_cancel = None;
                    let msg = format!(
                        "Shader pre-compile finished ({:.1}s): {} compiled, {} up to date, {} no cache yet",
                        Duration::from_millis(summary.elapsed_ms).as_secs_f64(),
                        summary.compiled,
                        summary.up_to_date,
                        summary.no_cache,
                    );
                    self.status.clone_from(&msg);
                    self.big_picture.banner = Some(msg);
                    self.precompile_state = GuiPrecompileState::Finished(summary);
                    self.refresh_stale_shader_status();
                }
                PrecompileEvent::Failed(err) => {
                    self.precompile_rx = None;
                    self.precompile_cancel = None;
                    let msg = format!("Shader pre-compile failed: {err}");
                    self.status.clone_from(&msg);
                    self.big_picture.banner = Some(msg);
                    self.precompile_state = GuiPrecompileState::Failed(err);
                }
            }
        }
    }

    fn poll_background_tasks(&mut self) {
        if let Some(ref rx) = self.library_scan_rx {
            match rx.try_recv() {
                Ok(games) => {
                    self.library_scan_rx = None;
                    self.apply_scanned_games(games);
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.library_scan_rx = None;
                    self.library_scanning = false;
                }
            }
        }
        if let Some(ref rx) = self.startup_probe_rx {
            match rx.try_recv() {
                Ok(probe) => {
                    self.startup_probe_rx = None;
                    self.audio_output_devices = probe.audio_output_devices;
                    self.external_emulators = probe.external_emulators;
                    self.shader_env = probe.shader_env;
                    self.refresh_stale_shader_status();
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.startup_probe_rx = None;
                }
            }
        }
    }

    const fn effective_update_channel(&self) -> UpdateChannel {
        match self.update_channel_override {
            Some(channel) => channel,
            None => self.config.update_channel,
        }
    }

    fn set_update_channel(&mut self, channel: UpdateChannel) {
        self.update_channel_override = None;
        self.config.update_channel = channel;
        let _ = self.config.save(&self.data_dir);
        let install_in_flight = matches!(
            self.update_state,
            GuiUpdateState::Installing { .. } | GuiUpdateState::Restarting { .. }
        );
        if !install_in_flight {
            self.update_check_rx = None;
            self.update_state = GuiUpdateState::Idle;
            self.update_banner_dismissed = false;
            self.show_release_notes = false;
        }
        let msg =
            format!("Update channel set to {channel} — click 'Check for Updates' to check now");
        self.big_picture.banner = Some(msg.clone());
        self.status = msg;
    }

    fn start_update_check(&mut self, silent: bool) {
        if self.update_check_rx.is_some() || self.update_install_rx.is_some() {
            return;
        }
        let channel = self.effective_update_channel();
        self.silent_startup_check = silent;
        self.update_state = GuiUpdateState::Checking { channel };
        if !silent {
            self.status = format!("Checking for SwitchEmu updates ({channel})...");
            self.big_picture.banner = Some(self.status.clone());
        }
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("switchemu-update-check".to_owned())
            .spawn(move || {
                let res = check_for_updates_for_channel(channel).map_err(|err| format!("{err:#}"));
                let _ = tx.send(res);
            });
        match spawned {
            Ok(_) => self.update_check_rx = Some(rx),
            Err(err) => {
                if silent {
                    self.update_state = GuiUpdateState::Idle;
                } else {
                    let msg = format!("Failed to start update check thread: {err}");
                    self.update_state = GuiUpdateState::Failed {
                        info: None,
                        message: msg.clone(),
                    };
                    self.status = msg;
                }
            }
        }
    }

    fn start_update_install(&mut self) {
        if self.update_install_rx.is_some() {
            return;
        }
        // Installing replaces the files the game process runs from, then restarts.
        self.poll_running_game();
        if self.running_game.is_some() {
            let msg = "Close the running game before installing the update";
            msg.clone_into(&mut self.status);
            self.big_picture.banner = Some(msg.to_owned());
            return;
        }
        let maybe_info = match &self.update_state {
            GuiUpdateState::Available(info)
            | GuiUpdateState::Failed {
                info: Some(info), ..
            } => Some((**info).clone()),
            _ => None,
        };
        let Some(info) = maybe_info else {
            return;
        };
        if !info.can_self_update() {
            if let Some(reason) = info.self_update_block_reason() {
                self.status.clone_from(&reason);
                self.big_picture.banner = Some(reason);
            }
            return;
        }
        let target_label = info.target_label();
        self.update_banner_dismissed = false;
        self.update_state = GuiUpdateState::Installing {
            info: Box::new(info.clone()),
            stage: "Preparing verified update...".to_owned(),
        };
        self.status = format!("Installing SwitchEmu {target_label}...");
        self.big_picture.banner = Some(self.status.clone());

        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("switchemu-self-update".to_owned())
            .spawn(move || {
                let res = download_and_apply_update(&info, |stage| {
                    let _ = tx.send(UpdateInstallEvent::Stage(stage.to_string()));
                });
                match res {
                    Ok(applied) => {
                        let _ = tx.send(UpdateInstallEvent::Done(Box::new(applied)));
                    }
                    Err(err) => {
                        let _ = tx.send(UpdateInstallEvent::Failed(format!("{err:#}")));
                    }
                }
            });
        match spawned {
            Ok(_) => self.update_install_rx = Some(rx),
            Err(err) => {
                let msg = format!("Failed to start updater thread: {err}");
                self.update_state = GuiUpdateState::Failed {
                    info: None,
                    message: msg.clone(),
                };
                self.status = msg;
            }
        }
    }

    fn poll_update_tasks(&mut self) -> Task<Message> {
        if let Some(ref rx) = self.update_check_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.update_check_rx = None;
                    match res {
                        Ok(UpdateCheckOutcome::UpToDate {
                            latest,
                            channel,
                            latest_tag,
                            ..
                        }) => {
                            let latest_label = latest_tag.unwrap_or_else(|| format!("v{latest}"));
                            self.update_state = GuiUpdateState::UpToDate {
                                channel,
                                latest_label,
                            };
                            if !self.silent_startup_check {
                                let msg = format!(
                                    "SwitchEmu {} is up to date ({channel})",
                                    current_build_info().display_label()
                                );
                                self.big_picture.banner = Some(msg.clone());
                                self.status = msg;
                            }
                        }
                        Ok(UpdateCheckOutcome::UpdateAvailable(info)) => {
                            let msg = if info.is_nightly() {
                                format!(
                                    "Nightly update available: SwitchEmu {} (current: {})",
                                    info.target_label(),
                                    info.current_label
                                )
                            } else {
                                format!(
                                    "Update available: SwitchEmu {} (current: {})",
                                    info.target_label(),
                                    info.current_label
                                )
                            };
                            self.update_banner_dismissed = false;
                            self.show_release_notes = false;
                            self.update_state = GuiUpdateState::Available(Box::new(info));
                            self.big_picture.banner = Some(msg.clone());
                            if !self.silent_startup_check {
                                self.status = msg;
                            }
                        }
                        Err(err) => {
                            if self.silent_startup_check {
                                tracing::debug!("background startup update check failed: {err}");
                                self.update_state = GuiUpdateState::Idle;
                            } else {
                                let msg = format!("Update check failed: {err}");
                                self.update_state = GuiUpdateState::Failed {
                                    info: None,
                                    message: err,
                                };
                                self.big_picture.banner = Some(msg.clone());
                                self.status = msg;
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.update_check_rx = None;
                    if matches!(self.update_state, GuiUpdateState::Checking { .. }) {
                        self.update_state = GuiUpdateState::Idle;
                    }
                }
            }
        }

        let mut drained = Vec::new();
        let mut disconnected = false;
        if let Some(ref rx) = self.update_install_rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => drained.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            self.update_install_rx = None;
        }

        for ev in drained {
            match ev {
                UpdateInstallEvent::Stage(stage) => {
                    if let GuiUpdateState::Installing {
                        stage: ref mut current_stage,
                        ..
                    } = self.update_state
                    {
                        current_stage.clone_from(&stage);
                    }
                    self.big_picture.banner = Some(stage.clone());
                    self.status = stage;
                }
                UpdateInstallEvent::Done(applied) => {
                    self.update_install_rx = None;
                    let _ = self.config.save(&self.data_dir);
                    let mut forward_args = self.relaunch_args.clone();
                    if self.big_picture_mode {
                        forward_args.push("--big-picture".to_owned());
                    }
                    let new_label = applied.target_label();
                    let channel = applied.channel;
                    match relaunch_updated_binary(&applied.primary_exe, &forward_args) {
                        Ok(()) => {
                            self.status =
                                format!("Updated to SwitchEmu {new_label} — restarting...");
                            self.update_state = GuiUpdateState::Restarting { new_label, channel };
                            return iced::exit();
                        }
                        Err(err) => {
                            let msg = format!(
                                "Updated SwitchEmu to {new_label}, but relaunch failed ({err}). Please restart manually."
                            );
                            self.update_state = GuiUpdateState::Failed {
                                info: None,
                                message: msg.clone(),
                            };
                            self.big_picture.banner = Some(msg.clone());
                            self.status = msg;
                        }
                    }
                }
                UpdateInstallEvent::Failed(err) => {
                    self.update_install_rx = None;
                    let prev_info = match &self.update_state {
                        GuiUpdateState::Installing { info, .. } => Some(info.clone()),
                        _ => None,
                    };
                    let msg = format!("Self-update failed: {err}");
                    self.update_state = GuiUpdateState::Failed {
                        info: prev_info,
                        message: err,
                    };
                    self.big_picture.banner = Some(msg.clone());
                    self.status = msg;
                }
            }
        }

        Task::none()
    }

    fn update_status_readout(&self) -> String {
        let cur = current_build_info().display_label();
        let cfg_channel = self.effective_update_channel().short_label();
        match &self.update_state {
            GuiUpdateState::Idle => format!("{cur} [{cfg_channel}] (not checked yet)"),
            GuiUpdateState::Checking { channel } => {
                format!(
                    "{cur} [{}] — Checking for updates...",
                    channel.short_label()
                )
            }
            GuiUpdateState::UpToDate {
                channel,
                latest_label,
            } => {
                format!(
                    "{cur} [{}] — Up to date (latest: {latest_label})",
                    channel.short_label()
                )
            }
            GuiUpdateState::Available(info) => {
                let prefix = if info.is_nightly() {
                    "Nightly pre-release available"
                } else {
                    "Update available"
                };
                format!(
                    "{prefix}: {} (current: {}, via {})",
                    info.target_label(),
                    info.current_label,
                    info.source_label
                )
            }
            GuiUpdateState::Installing { info, stage } => {
                format!("Updating to {}: {stage}", info.target_label())
            }
            GuiUpdateState::Restarting { new_label, channel } => {
                format!(
                    "Updated to {new_label} [{}] — restarting...",
                    channel.short_label()
                )
            }
            GuiUpdateState::Failed { message, .. } => {
                format!("{cur} [{cfg_channel}] — Update error: {message}")
            }
        }
    }

    fn big_picture_update_info(&self) -> BigPictureUpdateInfo {
        let effective = self.effective_update_channel();
        let cfg_channel = effective.short_label();
        match &self.update_state {
            GuiUpdateState::Idle => BigPictureUpdateInfo {
                channel: effective,
                status_indicator: format!("{cfg_channel} • Up to date"),
                action_label: format!("Check for Updates ({cfg_channel})"),
                top_badge: None,
            },
            GuiUpdateState::Checking { channel } => BigPictureUpdateInfo {
                channel: effective,
                status_indicator: format!("Checking {}...", channel.short_label()),
                action_label: format!("Checking for {} Updates...", channel.short_label()),
                top_badge: None,
            },
            GuiUpdateState::UpToDate { channel, .. } => BigPictureUpdateInfo {
                channel: effective,
                status_indicator: format!("{} • Up to date", channel.short_label()),
                action_label: format!("Check for Updates ({} — Up to date)", channel.short_label()),
                top_badge: None,
            },
            GuiUpdateState::Available(info) => {
                let target = info.target_label();
                let badge = if info.is_nightly() {
                    "Nightly Update".to_owned()
                } else {
                    format!("Update {target}")
                };
                let action_label = if info.can_self_update() {
                    format!("Install {target} & Restart")
                } else {
                    format!("Open Release Page ({target} — Manual Install)")
                };
                let status_indicator = if info.is_nightly() {
                    format!("Nightly {target} available!")
                } else {
                    format!("Update {target} available!")
                };
                BigPictureUpdateInfo {
                    channel: effective,
                    status_indicator,
                    action_label,
                    top_badge: Some(badge),
                }
            }
            GuiUpdateState::Installing { info, stage } => BigPictureUpdateInfo {
                channel: effective,
                status_indicator: "Installing...".to_owned(),
                action_label: format!("Installing {}: {stage}", info.target_label()),
                top_badge: Some("Updating...".to_owned()),
            },
            GuiUpdateState::Restarting { new_label, .. } => BigPictureUpdateInfo {
                channel: effective,
                status_indicator: format!("Restarting into {new_label}..."),
                action_label: format!("Restarting into {new_label}..."),
                top_badge: Some("Restarting...".to_owned()),
            },
            GuiUpdateState::Failed { info, .. } => {
                let action_label = info.as_ref().map_or_else(
                    || format!("Check for Updates ({cfg_channel} — Retry)"),
                    |rel| {
                        let target = rel.target_label();
                        if rel.can_self_update() {
                            format!("Retry Install {target} & Restart")
                        } else {
                            format!("Open Release Page ({target})")
                        }
                    },
                );
                BigPictureUpdateInfo {
                    channel: effective,
                    status_indicator: "Update check failed".to_owned(),
                    action_label,
                    top_badge: None,
                }
            }
        }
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
        self.start_library_scan();
    }

    fn refresh_gamepads(&mut self) {
        if self.gamepad_driver.is_none() {
            self.gamepad_driver = GilrsGamepadDriver::new().ok();
        }
        self.connected_gamepads = self
            .gamepad_driver
            .as_ref()
            .map_or_else(Vec::new, |driver| {
                driver
                    .gamepad_ids()
                    .into_iter()
                    .map(|id| {
                        driver
                            .gamepad(&id)
                            .map_or_else(|| id.clone(), |pad| format!("{} ({id})", pad.name()))
                    })
                    .collect()
            });
    }

    fn poll_running_game(&mut self) {
        let exited = match self.running_game.as_mut().map(|g| g.child.try_wait()) {
            None | Some(Ok(None)) => None,
            Some(Ok(Some(status))) => Some(Some(status)),
            Some(Err(_)) => Some(None),
        };
        if let Some(exit_status) = exited {
            if let Some(game) = self.running_game.take() {
                let _ = std::fs::remove_file(&game.control_file);
            }
            if let Some(rec_path) = self.record_input_path.take() {
                if rec_path.is_file() {
                    self.status = format!("Saved input replay to {}", rec_path.display());
                } else {
                    self.status = format!("Input recording ended ({})", rec_path.display());
                }
            }
            if let Some(failure) =
                exit_status.and_then(|status| game_exit_failure(status, &self.data_dir))
            {
                tracing::error!(status = %failure, "the game process failed");
                self.big_picture.banner = Some(failure.clone());
                self.status = failure;
            }
        }
    }

    fn spawn_rom_process(&mut self, rom_path: &Path) {
        self.poll_running_game();
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(err) => {
                self.status = format!("Failed to locate switchemu binary: {err}");
                return;
            }
        };
        let title_id = self
            .games
            .iter()
            .find(|g| g.path == rom_path)
            .map(|g| g.meta.title_id);
        let rep_dir = replays_dir(&self.data_dir);
        let _ = std::fs::create_dir_all(&rep_dir);
        let ctl_path = rep_dir.join(format!(
            ".rec_ctl_{}_{}.txt",
            std::process::id(),
            utc_now_compact_stamp()
        ));
        let _ = std::fs::remove_file(&ctl_path);

        let mut cmd = Command::new(exe);
        cmd.arg(rom_path)
            .arg("--root-data-dir")
            .arg(&self.data_dir)
            .env(RECORD_CONTROL_ENV, &ctl_path);
        if let Some(ref k) = self.cli_keys {
            cmd.arg("--keys").arg(k);
        }
        if let Some(ref f) = self.cli_firmware {
            cmd.arg("--firmware").arg(f);
        }
        if let Some(ref rec_path) = self.record_input_path {
            cmd.arg("--record-input-script").arg(rec_path);
        } else if let Some(ref replay_path) = self.replay_input_path {
            cmd.arg("--input-script")
                .arg(format!("@{}", replay_path.display()));
        }
        match cmd.spawn() {
            Ok(child) => {
                self.running_game = Some(RunningGameProcess {
                    child,
                    title_id,
                    control_file: ctl_path,
                });
                if let Some(ref rec_path) = self.record_input_path {
                    self.status = format!(
                        "Launched {} (recording input -> {})",
                        rom_path.display(),
                        rec_path.display()
                    );
                } else if let Some(ref replay_path) = self.replay_input_path {
                    self.status = format!(
                        "Launched {} (replaying {})",
                        rom_path.display(),
                        replay_path.display()
                    );
                } else {
                    self.status = format!("Launched {}", rom_path.display());
                }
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
    fn update(&mut self, msg: Message) -> Task<Message> {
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
                    .set_title("Open Switch / Switch 2 ROM or Homebrew")
                    .add_filter(
                        "Switch / Switch 2 ROMs",
                        &["nsp", "xci", "nsz", "nup", "nro", "nso"],
                    )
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
                    let tid = self.games[idx].meta.title_id;
                    self.selected_game = Some(idx);
                    self.selected_game_override =
                        GameConfigOverride::load(&self.data_dir, tid).unwrap_or_default();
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
            Message::ResScaleChanged(v) => {
                self.config.res_scale = sanitize_res_scale((v * 4.0).round() / 4.0);
            }
            Message::ToggleTarget4k(v) => {
                self.config.target_4k = v;
                let _ = self.config.save(&self.data_dir);
            }
            Message::ToggleAutoPerfTune(v) => {
                self.config.auto_performance_tune = v;
                let _ = self.config.save(&self.data_dir);
                self.status = format!(
                    "Auto-Adjust Performance ({} Hz): {}",
                    self.config.auto_target_fps,
                    if v { "ON" } else { "OFF" }
                );
            }
            Message::SelectAutoTargetFps(fps) => {
                self.config.auto_target_fps = crate::config::sanitize_auto_target_fps(fps);
                let _ = self.config.save(&self.data_dir);
            }
            Message::RunHardwareAutoTune => {
                let rec = ryujinx_hle::gpu_executor::probe_hardware_auto_tune(
                    self.config.auto_target_fps,
                );
                self.config.vram_usage_mode = VramUsageModeConfig::from_gpu(rec.vram_usage_mode);
                // The scale to rise to: dynamic tuning picks the initial one itself.
                self.config.res_scale = sanitize_res_scale(rec.res_scale_ceiling);
                self.config.target_4k = rec.target_4k;
                self.config.enable_texture_recompression = rec.enable_texture_recompression;
                self.config.enable_async_shader_compile = rec.enable_async_shader_compile;
                self.config.auto_performance_tune = true;
                let _ = self.config.save(&self.data_dir);
                self.status = format!(
                    "Auto-tuned for {} ({} MiB VRAM, {}) -> {:?} VRAM, up to {:.2}x scale, 4K={}, dynamic {} Hz",
                    rec.gpu_name,
                    rec.vram_budget_mib,
                    rec.tier_label,
                    self.config.vram_usage_mode,
                    self.config.res_scale,
                    if self.config.target_4k { "ON" } else { "OFF" },
                    self.config.auto_target_fps,
                );
            }
            Message::CustomVsyncHzChanged(hz) => {
                self.config.custom_vsync_interval = hz.clamp(15, 360);
            }
            Message::ToggleAsyncShaders(v) => self.config.enable_async_shader_compile = v,
            Message::ToggleSkipDraw(v) => self.config.skip_draw_while_compiling = v,
            Message::ToggleTextureRecompression(v) => {
                self.config.enable_texture_recompression = v;
            }
            Message::SelectVramMode(m) => self.config.vram_usage_mode = m.to_cfg(),
            Message::ToggleShowHud(v) => self.config.show_hud = v,
            Message::ToggleDiscordRpc(v) => {
                self.config.enable_discord_rpc = v;
                let _ = self.config.save(&self.data_dir);
            }
            Message::TurboMultiplierChanged(v) => {
                self.config.turbo_speed_multiplier = ((v * 4.0).round() / 4.0).clamp(1.25, 4.0);
            }
            Message::ToggleShaderCache(v) => self.config.enable_shader_cache = v,
            Message::ToggleMacroHle(v) => self.config.enable_macro_hle = v,
            Message::TogglePtc(v) => self.config.enable_ptc = v,
            Message::SelectDramSize(gib) => {
                self.config.dram_size_gib = sanitize_dram_size_gib(gib);
            }
            Message::ToggleMatchSystemTime(v) => self.config.match_system_time = v,
            Message::AdjustRtcOffsetSecs(delta) => {
                self.config.match_system_time = false;
                self.config.custom_rtc_offset_secs =
                    self.config.custom_rtc_offset_secs.saturating_add(delta);
            }
            Message::ResetRtcOffset => {
                self.config.custom_rtc_offset_secs = 0;
                self.config.match_system_time = true;
            }
            Message::ToggleGdbStub(v) => self.config.enable_gdb_stub = v,
            Message::GdbPortChanged(p) => {
                if let Ok(port) = p.trim().parse::<u16>() {
                    self.config.gdb_port = port;
                }
            }
            Message::SelectAudio(a) => a.as_str().clone_into(&mut self.config.audio_backend),
            Message::SelectAudioDevice(dev) => {
                if dev == "Auto (System Default)" {
                    self.config.audio_output_device.clear();
                } else {
                    self.config.audio_output_device = dev;
                }
            }
            Message::ToggleAudioTimeStretch(v) => self.config.audio_time_stretching = v,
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
            Message::PickAmiiboFile => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Select Amiibo (.bin dump or virtual .json)")
                    .add_filter("Amiibo Files", &["bin", "json"])
                    .pick_file()
                {
                    match ryujinx_horizon::services::amiibo::AmiiboTag::load_from_file(&path) {
                        Ok(tag) => {
                            self.status = format!(
                                "Selected Amiibo: {} ({}) -- press F6 in-game to scan",
                                tag.nickname,
                                tag.amiibo_id_hex()
                            );
                            self.config.selected_amiibo = Some(path);
                            let _ = self.config.save(&self.data_dir);
                        }
                        Err(err) => {
                            self.status = format!("Invalid Amiibo file: {err}");
                        }
                    }
                }
            }
            Message::SelectAmiiboPreset(idx) => {
                if let Some(preset) =
                    ryujinx_horizon::services::amiibo::BUILTIN_AMIIBO_PRESETS.get(idx)
                {
                    let tag = ryujinx_horizon::services::amiibo::AmiiboTag::from_preset(preset);
                    let amiibo_dir = EmulatorConfig::amiibo_dir(&self.data_dir);
                    match tag.save_persisted_state(&amiibo_dir) {
                        Ok(()) => {
                            let path = amiibo_dir.join(format!("{}.json", tag.amiibo_id_hex()));
                            self.config.selected_amiibo = Some(path);
                            let _ = self.config.save(&self.data_dir);
                            self.status = format!(
                                "Selected Virtual Amiibo: {} (press F6 in-game to scan)",
                                preset.name
                            );
                        }
                        Err(err) => {
                            self.status = format!("Failed to save virtual Amiibo: {err}");
                        }
                    }
                }
            }
            Message::ClearSelectedAmiibo => {
                self.config.selected_amiibo = None;
                let _ = self.config.save(&self.data_dir);
                "Cleared selected Amiibo (F6 defaults to Link - TotK)".clone_into(&mut self.status);
            }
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
                            "Installed keys — scanning library...".clone_into(&mut self.status);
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
            Message::PrecompileAllShaders { force } => {
                let targets = discover_precompile_targets(
                    &self.data_dir,
                    &self.config.game_dirs,
                    None,
                    Some(&self.games),
                );
                self.start_precompile_targets(targets, force);
            }
            Message::PrecompileStaleShaders => {
                let targets: Vec<PrecompileTarget> = self
                    .stale_shader_titles
                    .iter()
                    .map(|(target, _)| target.clone())
                    .collect();
                self.start_precompile_targets(targets, false);
            }
            Message::PrecompileTitleShaders(tid, force) => {
                let (title_name, rom_path) = self
                    .games
                    .iter()
                    .find(|g| g.meta.title_id == tid)
                    .map_or_else(
                        || (format!("Title {tid:016x}"), None),
                        |g| (g.meta.name.clone(), Some(g.path.clone())),
                    );
                self.start_precompile_targets(
                    vec![PrecompileTarget {
                        title_id: tid,
                        title_name,
                        rom_path,
                    }],
                    force,
                );
            }
            Message::CancelShaderPrecompile => {
                if let Some(ref cancel) = self.precompile_cancel {
                    cancel.store(true, Ordering::Release);
                }
                if let GuiPrecompileState::Running {
                    ref mut cancel_requested,
                    ..
                } = self.precompile_state
                {
                    *cancel_requested = true;
                }
                "Cancelling shader pre-compilation (saving partial progress)..."
                    .clone_into(&mut self.status);
            }
            Message::DismissPrecompileSummary => {
                if !matches!(self.precompile_state, GuiPrecompileState::Running { .. }) {
                    self.precompile_state = GuiPrecompileState::Idle;
                }
            }
            Message::DismissStaleShaderBanner => {
                self.stale_banner_dismissed = true;
            }
            Message::ExportTitleShaders(tid) => {
                let title_name = self
                    .games
                    .iter()
                    .find(|g| g.meta.title_id == tid)
                    .map(|g| g.meta.name.clone());
                if let Some(dest) = rfd::FileDialog::new()
                    .set_title("Export Portable SwitchEmu Shader Cache")
                    .set_file_name(format!("{tid:016x}_shaders.zip"))
                    .add_filter("Portable Shader Cache ZIP", &["zip"])
                    .save_file()
                {
                    match export_portable_shader_cache(
                        &self.data_dir,
                        tid,
                        title_name.as_deref(),
                        &dest,
                    ) {
                        Ok(rep) => {
                            self.status = format!(
                                "Exported {} portable shader(s) ({}) to {}",
                                rep.program_count,
                                format_bytes(rep.bytes_written),
                                rep.dest_path.display()
                            );
                        }
                        Err(err) => {
                            self.status = format!("Shader cache export failed: {err:#}");
                        }
                    }
                }
            }
            Message::ImportTitleShaders(tid) => {
                if let Some(reason) = self.shader_cache_mutation_block_reason() {
                    reason.clone_into(&mut self.status);
                    self.big_picture.banner = Some(reason.to_owned());
                    return Task::none();
                }
                if let Some(src) = rfd::FileDialog::new()
                    .set_title("Import Portable SwitchEmu Shader Cache")
                    .add_filter("Portable Shader Cache ZIP", &["zip"])
                    .pick_file()
                {
                    let _ = self.import_title_shader_cache_from_path(tid, &src);
                }
            }
            Message::PollShaderPrecompile => {
                self.poll_shader_precompile();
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
            Message::DeadzoneChanged(v) => {
                self.config.stick_deadzone = ((v * 100.0).round() / 100.0).clamp(0.0, 0.5);
            }
            Message::GyroSensitivityChanged(v) => {
                self.config.gyro_sensitivity = ((v * 20.0).round() / 20.0).clamp(0.1, 4.0);
            }
            Message::RumbleStrengthChanged(v) => {
                self.config.rumble_strength = ((v * 20.0).round() / 20.0).clamp(0.0, 1.0);
            }
            Message::MousePanningSensChanged(v) => {
                self.config.mouse_panning_sensitivity = ((v * 20.0).round() / 20.0).clamp(0.1, 4.0);
            }
            Message::ToggleDsu(v) => self.config.dsu_enabled = v,
            Message::DsuHostChanged(h) => self.config.dsu_host = h,
            Message::DsuPortChanged(p) => {
                if let Ok(port) = p.trim().parse::<u16>() {
                    self.config.dsu_port = port;
                }
            }
            Message::DsuSlotChanged(slot) => self.config.dsu_slot = slot & 0x3,
            Message::StartCaptureBinding(btn) => {
                self.status = format!("Press any key to bind '{btn}' (Esc to cancel)...");
                self.capturing_binding = Some(btn);
            }
            Message::KeyboardCaptured(ev) => {
                if let iced::keyboard::Event::KeyPressed { key, .. } = ev {
                    if let Some(btn) = self.capturing_binding.take() {
                        if let Some(key_name) = iced_key_to_binding_name(&key) {
                            if key_name == "Escape" {
                                self.status = format!("Cancelled binding for '{btn}'");
                            } else {
                                self.config
                                    .keyboard_bindings
                                    .insert(btn.clone(), key_name.clone());
                                let _ = self.config.save(&self.data_dir);
                                self.status = format!("Bound '{btn}' -> '{key_name}'");
                            }
                        } else {
                            self.status = format!("Unsupported key for '{btn}'; try another key");
                        }
                    }
                }
            }
            Message::BindingChanged(btn, key) => {
                self.config.keyboard_bindings.insert(btn, key);
            }
            Message::ResetKeybindings => {
                self.capturing_binding = None;
                self.config.keyboard_bindings = EmulatorConfig::default().keyboard_bindings;
                let _ = self.config.save(&self.data_dir);
                "Reset keyboard bindings to defaults".clone_into(&mut self.status);
            }
            Message::BackupTitleSave(tid) => {
                match backup_title_save_to_zip(&self.data_dir, tid, None) {
                    Ok((path, count)) => {
                        self.status =
                            format!("Backed up {count} save file(s) to {}", path.display());
                    }
                    Err(err) => self.status = format!("Save backup failed: {err}"),
                }
            }
            Message::RestoreTitleSave(tid) => {
                if let Some(zip_path) = rfd::FileDialog::new()
                    .set_title("Select Save Backup ZIP Archive")
                    .add_filter("ZIP Save Backup", &["zip"])
                    .pick_file()
                {
                    match restore_title_save_from_zip(&self.data_dir, tid, &zip_path) {
                        Ok(count) => {
                            self.status = format!(
                                "Restored {count} save file(s) for {tid:016x} (previous save backed up)"
                            );
                        }
                        Err(err) => self.status = format!("Save restore failed: {err}"),
                    }
                }
            }
            Message::DeleteTitleSave(tid) => match delete_title_save(&self.data_dir, tid) {
                Ok(true) => self.status = format!("Deleted save data for {tid:016x}"),
                Ok(false) => self.status = format!("No save data exists for {tid:016x}"),
                Err(err) => self.status = format!("Delete save failed: {err}"),
            },
            Message::ImportExternalSave(ext_idx, tid) => {
                if let Some(ext) = self.external_emulators.get(ext_idx) {
                    match import_title_save_from_external(ext, &self.data_dir, tid) {
                        Ok(count) => {
                            self.status = format!(
                                "Imported {count} save file(s) from {} for {tid:016x}",
                                ext.kind.label()
                            );
                        }
                        Err(err) => self.status = format!("External save import failed: {err}"),
                    }
                }
            }
            Message::ImportExternalKeysFw(ext_idx) => {
                if let Some(ext) = self.external_emulators.get(ext_idx).cloned() {
                    match import_keys_and_firmware(&ext, &self.data_dir) {
                        Ok((keys_ok, fw_n)) => {
                            if keys_ok {
                                self.config.keys_dir = Some(self.data_dir.join("system"));
                            }
                            if fw_n > 0 {
                                self.config.firmware_dir =
                                    Some(self.data_dir.join("bis/system/Contents/registered"));
                            }
                            let _ = self.config.save(&self.data_dir);
                            self.refresh_library();
                            self.status = format!(
                                "Imported from {}: keys={}, firmware={} NCAs",
                                ext.kind.label(),
                                if keys_ok { "OK" } else { "none" },
                                fw_n
                            );
                        }
                        Err(err) => self.status = format!("Migration failed: {err}"),
                    }
                }
            }
            Message::RescanExternalEmulators => {
                self.external_emulators = detect_external_emulators(&self.data_dir);
                self.status = format!(
                    "Detected {} sibling Switch emulator installation(s)",
                    self.external_emulators.len()
                );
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
            Message::InstallModZip(tid, tid_hex) => {
                if let Some(zip_path) = rfd::FileDialog::new()
                    .set_title("Install Switch Mod (.zip)")
                    .add_filter("ZIP Mod Archive", &["zip"])
                    .pick_file()
                {
                    match install_mod_zip(&zip_path, &self.data_dir, tid) {
                        Ok((mod_name, count)) => {
                            let list = self.config.enabled_mods.entry(tid_hex).or_default();
                            if !list.contains(&mod_name) {
                                list.push(mod_name.clone());
                            }
                            let _ = self.config.save(&self.data_dir);
                            self.status =
                                format!("Installed and enabled mod '{mod_name}' ({count} file(s))");
                        }
                        Err(err) => self.status = format!("Mod install failed: {err}"),
                    }
                }
            }
            Message::ToggleCheat(tid, cheat_name, enabled) => {
                let list = self.config.enabled_cheats.entry(tid).or_default();
                if enabled {
                    if !list.contains(&cheat_name) {
                        list.push(cheat_name);
                    }
                } else {
                    list.retain(|c| c != &cheat_name);
                }
                let _ = self.config.save(&self.data_dir);
            }
            Message::SetAllCheats(tid_hex, tid, enable) => {
                let count = {
                    let list = self.config.enabled_cheats.entry(tid_hex).or_default();
                    list.clear();
                    if enable {
                        for def in
                            ryujinx_hle::cheats::discover_title_cheats(&self.data_dir, tid, None)
                        {
                            if !def.master && !list.contains(&def.name) {
                                list.push(def.name);
                            }
                        }
                    }
                    list.len()
                };
                let _ = self.config.save(&self.data_dir);
                self.status = if enable {
                    format!("Enabled {count} cheat(s) for {tid:016x}")
                } else {
                    format!("Disabled all cheats for {tid:016x}")
                };
            }
            Message::CreateCheatsFolder(tid) => {
                let dir = EmulatorConfig::title_cheats_dir(&self.data_dir, tid);
                match std::fs::create_dir_all(&dir) {
                    Ok(()) => self.status = format!("Cheats directory ready: {}", dir.display()),
                    Err(err) => self.status = format!("Failed to create cheats dir: {err}"),
                }
            }
            Message::ImportCheatArchive(fallback_tid) => {
                if let Some(zip_path) = rfd::FileDialog::new()
                    .set_title("Import Switch 2 / Switch 1 Cheat Archive (.zip)")
                    .add_filter("Cheat Archive ZIP", &["zip"])
                    .pick_file()
                {
                    match install_cheat_archive_zip(&zip_path, &self.data_dir, fallback_tid) {
                        Ok(rep) => {
                            let msg = format!(
                                "Imported {} cheat file(s) ({} Switch 2, {} Switch 1 titles) + {} .pchtxt patch(es)",
                                rep.cheat_files_installed,
                                rep.switch2_titles,
                                rep.switch1_titles,
                                rep.patch_files_installed
                            );
                            self.big_picture.banner = Some(msg.clone());
                            self.status = msg;
                            self.refresh_big_picture_cheats();
                        }
                        Err(err) => {
                            let msg = format!("Cheat archive import failed: {err}");
                            self.big_picture.banner = Some(msg.clone());
                            self.status = msg;
                        }
                    }
                }
            }
            Message::DownloadCheatArchive => {
                match download_and_install_cheat_archive(CHEAT_ARCHIVE_URL, &self.data_dir) {
                    Ok(rep) => {
                        let msg = format!(
                            "Downloaded SwitchEmu Cheat Archive: {} cheat file(s) ({} Switch 2, {} Switch 1 titles) + {} .pchtxt patch(es)",
                            rep.cheat_files_installed,
                            rep.switch2_titles,
                            rep.switch1_titles,
                            rep.patch_files_installed
                        );
                        self.big_picture.banner = Some(msg.clone());
                        self.status = msg;
                        self.refresh_big_picture_cheats();
                    }
                    Err(err) => {
                        let msg = format!("Cheat archive download failed: {err}");
                        self.big_picture.banner = Some(msg.clone());
                        self.status = msg;
                    }
                }
            }
            Message::NewCheatNameChanged(s) => self.new_cheat_name = s,
            Message::NewCheatBidChanged(s) => self.new_cheat_bid = s,
            Message::NewCheatCodeChanged(s) => self.new_cheat_code = s,
            Message::SaveCustomCheat(tid) => {
                match ryujinx_hle::cheats::save_title_cheat_block(
                    &self.data_dir,
                    tid,
                    &self.new_cheat_bid,
                    &self.new_cheat_name,
                    &self.new_cheat_code,
                    false,
                ) {
                    Ok(path) => {
                        let name = self.new_cheat_name.trim().to_owned();
                        let tid_hex = format!("{tid:016x}");
                        let list = self.config.enabled_cheats.entry(tid_hex).or_default();
                        if !list.contains(&name) {
                            list.push(name.clone());
                        }
                        let _ = self.config.save(&self.data_dir);
                        self.new_cheat_name.clear();
                        self.new_cheat_code.clear();
                        self.status =
                            format!("Saved & enabled cheat '{name}' -> {}", path.display());
                        self.refresh_big_picture_cheats();
                    }
                    Err(err) => {
                        self.status = format!("Could not save cheat: {err}");
                    }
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
                if let Some(reason) = self.shader_cache_mutation_block_reason() {
                    reason.clone_into(&mut self.status);
                    self.big_picture.banner = Some(reason.to_owned());
                    return Task::none();
                }
                let dir = EmulatorConfig::title_shader_cache_dir(&self.data_dir, tid);
                match std::fs::remove_dir_all(&dir) {
                    Ok(()) => {
                        self.status = format!("Purged shader cache for {tid:016x}");
                        self.refresh_stale_shader_status();
                    }
                    Err(_) => self.status = format!("No shader cache present for {tid:016x}"),
                }
            }
            Message::GameOvDocked(v) => self.selected_game_override.docked_mode = v,
            Message::GameOvBackend(b) => {
                self.selected_game_override.graphics_backend = b.map(UiBackend::to_cfg);
            }
            Message::GameOvVsync(v) => {
                self.selected_game_override.vsync_mode = v.map(UiVsync::to_cfg);
            }
            Message::GameOvResScale(s) => {
                self.selected_game_override.res_scale = s.map(sanitize_res_scale);
            }
            Message::GameOvScaling(s) => {
                self.selected_game_override.scaling_filter = s.map(UiScaling::to_cfg);
            }
            Message::GameOvAa(aa) => {
                self.selected_game_override.anti_aliasing = aa.map(UiAa::to_cfg);
            }
            Message::GameOvAsyncShaders(v) => {
                self.selected_game_override.enable_async_shader_compile = v;
            }
            Message::GameOvSkipDraw(v) => {
                self.selected_game_override.skip_draw_while_compiling = v;
            }
            Message::GameOvTextureRecomp(v) => {
                self.selected_game_override.enable_texture_recompression = v;
            }
            Message::GameOvVramMode(m) => {
                self.selected_game_override.vram_usage_mode = m.map(UiVramMode::to_cfg);
            }
            Message::GameOvDramSize(d) => {
                self.selected_game_override.dram_size_gib = d.map(sanitize_dram_size_gib);
            }
            Message::GameOvShaderCache(v) => self.selected_game_override.enable_shader_cache = v,
            Message::GameOvMacroHle(v) => self.selected_game_override.enable_macro_hle = v,
            Message::GameOvPtc(v) => self.selected_game_override.enable_ptc = v,
            Message::GameOvShowHud(v) => self.selected_game_override.show_hud = v,
            Message::SaveGameOverride(tid) => {
                match self.selected_game_override.save(&self.data_dir, tid) {
                    Ok(()) => {
                        self.status = if self.selected_game_override.is_empty() {
                            format!("Cleared custom profile for {tid:016x} (using global settings)")
                        } else {
                            format!("Saved custom profile for {tid:016x}")
                        };
                    }
                    Err(err) => self.status = format!("Save per-game profile failed: {err}"),
                }
            }
            Message::ResetGameOverride(tid) => {
                self.selected_game_override = GameConfigOverride::default();
                let _ = GameConfigOverride::delete(&self.data_dir, tid);
                self.status = format!("Reset {tid:016x} to global settings");
            }
            Message::ToggleJoycon2Mouse(v) => {
                self.config.joycon2_mouse_mode = v;
                let _ = self.config.save(&self.data_dir);
                self.status = if v {
                    "Switch 2 Joy-Con 2 Optical Mouse Mode enabled (F12 toggles in-game)".to_owned()
                } else {
                    "Switch 2 Joy-Con 2 Optical Mouse Mode disabled".to_owned()
                };
            }
            Message::OpenCompatPortal => match open_url_in_browser(COMPAT_PORTAL_URL) {
                Ok(()) => self.status = format!("Opened {COMPAT_PORTAL_URL}"),
                Err(err) => self.status = format!("Portal URL: {COMPAT_PORTAL_URL} ({err})"),
            },
            Message::OpenExternalUrl(url) => match open_url_in_browser(url) {
                Ok(()) => self.status = format!("Opened {url}"),
                Err(err) => self.status = format!("URL: {url} ({err})"),
            },
            Message::OpenUploadedDumpUrl => {
                if let Some(ref receipt) = self.last_uploaded_dump {
                    match open_url_in_browser(&receipt.view_url) {
                        Ok(()) => self.status = format!("Opened dump {}", receipt.dump_id),
                        Err(err) => {
                            self.status = format!("Dump URL: {} ({err})", receipt.view_url);
                        }
                    }
                }
            }
            Message::OpenSupportForTitle(opt_idx) => {
                self.big_picture_mode = false;
                self.tab = Tab::Support;
                self.local_dumps = list_local_dumps(&self.data_dir);
                if let Some(idx) = opt_idx {
                    if let Some(entry) = self.games.get(idx) {
                        self.support_title_label =
                            format!("{} ({:016x})", entry.meta.name, entry.meta.title_id);
                    }
                }
            }
            Message::SupportKindSelected(kind) => {
                self.support_kind = kind;
            }
            Message::SupportTitleSelected(label) => {
                self.support_title_label = label;
            }
            Message::SupportSummaryChanged(text) => {
                self.support_summary = text;
            }
            Message::SupportIncludeLogsToggled(v) => {
                self.support_include_logs = v;
            }
            Message::SupportIncludeCrashToggled(v) => {
                self.support_include_crash = v;
            }
            Message::UploadDiagnosticDump => {
                let bundle = self.build_active_diagnostic_bundle();
                match bundle.upload_to_portal(DIAGNOSTIC_DUMP_API_URL) {
                    Ok(receipt) => {
                        let msg = format!(
                            "Uploaded sanitized dump {} (valid until {})",
                            receipt.dump_id, receipt.expires_at
                        );
                        self.last_uploaded_dump = Some(receipt);
                        clear_pending_crash_marker(&self.data_dir);
                        self.pending_crash = None;
                        self.status = msg;
                    }
                    Err(err) => {
                        self.status = format!(
                            "Dump upload failed ({err}) — use Export Dump Bundle (.zip) to attach manually"
                        );
                    }
                }
            }
            Message::ExportDiagnosticDumpZip => {
                let bundle = self.build_active_diagnostic_bundle();
                match bundle.export_zip(&self.data_dir, None) {
                    Ok(path) => {
                        self.status =
                            format!("Exported sanitized diagnostic dump to {}", path.display());
                        self.last_exported_dump_path = Some(path);
                        self.local_dumps = list_local_dumps(&self.data_dir);
                    }
                    Err(err) => {
                        self.status = format!("Failed to export dump bundle: {err}");
                    }
                }
            }
            Message::FileGitHubIssuePrefilled => {
                let bundle = self.build_active_diagnostic_bundle();
                let url = bundle.github_issue_url(self.last_uploaded_dump.as_ref());
                match open_url_in_browser(&url) {
                    Ok(()) => {
                        "Opened pre-filled GitHub Issue form in browser"
                            .clone_into(&mut self.status);
                    }
                    Err(err) => {
                        self.status = format!("GitHub Issue URL failed ({err})");
                    }
                }
            }
            Message::DismissPendingCrash => {
                clear_pending_crash_marker(&self.data_dir);
                self.pending_crash = None;
                self.support_include_crash = false;
                "Cleared pending crash notification (dump remains in crash_dumps/)"
                    .clone_into(&mut self.status);
            }
            Message::RefreshLocalDumps => {
                self.local_dumps = list_local_dumps(&self.data_dir);
                self.status = format!("Found {} local dump file(s)", self.local_dumps.len());
            }
            Message::VerifyTitleRom(idx) => {
                self.verify_title_by_index(idx);
            }
            Message::SubmitCompatReport(idx) => {
                self.submit_compat_report_by_index(idx);
            }
            Message::ExportCompatReport(idx) => {
                self.export_compat_report_by_index(idx);
            }
            Message::ToggleBigPicture => {
                self.big_picture_mode = !self.big_picture_mode;
                self.big_picture.overlay = BigPictureOverlay::None;
                self.status = if self.big_picture_mode {
                    "Switch 2 Big Picture Mode active (F11 or B for Desktop)".to_owned()
                } else {
                    "Returned to Desktop Mode".to_owned()
                };
            }
            Message::BigPictureNav(action) => {
                let cmd = self
                    .big_picture
                    .handle_nav(action, &self.games, &self.config.favorites);
                self.refresh_big_picture_cheats();
                if let Some(cmd) = cmd {
                    return self.execute_big_picture_cmd(cmd);
                }
            }
            Message::BigPictureClickCard(card_pos) => {
                let filtered = self
                    .big_picture
                    .filtered_indices(&self.games, &self.config.favorites);
                if let Some(cmd) = self
                    .big_picture
                    .click_card(card_pos, &filtered, &self.games)
                {
                    return self.execute_big_picture_cmd(cmd);
                }
            }
            Message::BigPictureClickDock(item) => {
                let filtered = self
                    .big_picture
                    .filtered_indices(&self.games, &self.config.favorites);
                if let Some(cmd) = self.big_picture.activate_dock_item(item, &filtered) {
                    return self.execute_big_picture_cmd(cmd);
                }
            }
            Message::BigPictureOverlayRow(row_idx) => {
                self.big_picture.overlay_index = row_idx;
                let cmd = self.big_picture.handle_nav(
                    NavAction::Confirm,
                    &self.games,
                    &self.config.favorites,
                );
                self.refresh_big_picture_cheats();
                if let Some(cmd) = cmd {
                    return self.execute_big_picture_cmd(cmd);
                }
            }
            Message::BigPictureGamepadTick => {
                if let Some(ref driver) = self.gamepad_driver {
                    let actions = self.gamepad_nav.poll(driver);
                    let mut tasks = Vec::new();
                    for action in actions {
                        let cmd = self.big_picture.handle_nav(
                            action,
                            &self.games,
                            &self.config.favorites,
                        );
                        self.refresh_big_picture_cheats();
                        if let Some(cmd) = cmd {
                            tasks.push(self.execute_big_picture_cmd(cmd));
                        }
                    }
                    if !tasks.is_empty() {
                        return Task::batch(tasks);
                    }
                }
            }
            Message::GlobalKeyEvent(ev) => {
                if let iced::keyboard::Event::KeyPressed { key, .. } = ev {
                    if self.big_picture_mode {
                        if let Some(action) = map_iced_key_to_nav(&key) {
                            let cmd = self.big_picture.handle_nav(
                                action,
                                &self.games,
                                &self.config.favorites,
                            );
                            if let Some(cmd) = cmd {
                                return self.execute_big_picture_cmd(cmd);
                            }
                        }
                    } else if matches!(
                        key,
                        iced::keyboard::Key::Named(iced::keyboard::key::Named::F11)
                    ) {
                        self.big_picture_mode = true;
                        self.big_picture.overlay = BigPictureOverlay::None;
                        "Switch 2 Big Picture Mode active (F11 or B for Desktop)"
                            .clone_into(&mut self.status);
                    }
                }
            }
            Message::ToggleInputRecording(opt_tid) => {
                self.poll_running_game();
                if let Some(rec_path) = self.record_input_path.take() {
                    if let Some(ref game) = self.running_game {
                        match write_record_control_command(
                            &game.control_file,
                            &RecordControlCommand::Stop,
                        ) {
                            Ok(()) => {
                                self.status =
                                    format!("Stopped input recording -> {}", rec_path.display());
                            }
                            Err(err) => {
                                self.status = format!("Failed to signal stop recording: {err}");
                            }
                        }
                    } else {
                        "Cancelled armed input recording".clone_into(&mut self.status);
                    }
                } else {
                    let dir = replays_dir(&self.data_dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let tid = opt_tid
                        .or_else(|| self.running_game.as_ref().and_then(|g| g.title_id))
                        .or_else(|| {
                            self.selected_game
                                .and_then(|i| self.games.get(i))
                                .map(|g| g.meta.title_id)
                        });
                    let default_name = default_replay_filename(tid);
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Save Recorded Input Replay")
                        .set_directory(&dir)
                        .set_file_name(&default_name)
                        .add_filter("Input Replay Script", &["txt"])
                        .save_file()
                    {
                        self.record_input_path = Some(path.clone());
                        if let Some(ref game) = self.running_game {
                            match write_record_control_command(
                                &game.control_file,
                                &RecordControlCommand::Start(path.clone()),
                            ) {
                                Ok(()) => {
                                    self.status =
                                        format!("Recording controller input -> {}", path.display());
                                }
                                Err(err) => {
                                    self.record_input_path = None;
                                    self.status = format!("Failed to start live recording: {err}");
                                }
                            }
                        } else {
                            self.status = format!(
                                "Input recording armed -> {} (launch any game to start)",
                                path.display()
                            );
                        }
                    }
                }
            }
            Message::PickReplayScript => {
                let dir = replays_dir(&self.data_dir);
                let _ = std::fs::create_dir_all(&dir);
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Select Input Replay Script")
                    .set_directory(&dir)
                    .add_filter("Input Replay Script", &["txt"])
                    .pick_file()
                {
                    self.status = format!(
                        "Loaded replay script: {} (will replay on next Launch)",
                        path.display()
                    );
                    self.replay_input_path = Some(path);
                }
            }
            Message::ClearReplayScript => {
                self.replay_input_path = None;
                "Cleared loaded input replay script".clone_into(&mut self.status);
            }
            Message::PollRunningGame => {
                self.poll_running_game();
            }
            Message::CheckForUpdates => {
                self.start_update_check(false);
            }
            Message::InstallAvailableUpdate => {
                self.start_update_install();
            }
            Message::ToggleUpdateReleaseNotes => {
                self.show_release_notes = !self.show_release_notes;
            }
            Message::DismissUpdateBanner => {
                self.update_banner_dismissed = true;
                self.show_release_notes = false;
            }
            Message::OpenUpdateReleasePage => {
                let url = match &self.update_state {
                    GuiUpdateState::Available(info)
                    | GuiUpdateState::Installing { info, .. }
                    | GuiUpdateState::Failed {
                        info: Some(info), ..
                    } => info.html_url.as_str(),
                    _ => RELEASES_PAGE_URL,
                };
                match open_url_in_browser(url) {
                    Ok(()) => self.status = format!("Opened release page: {url}"),
                    Err(err) => self.status = format!("Release page: {url} ({err})"),
                }
            }
            Message::ToggleCheckUpdatesOnStartup(enabled) => {
                self.config.check_updates_on_startup = enabled;
                let _ = self.config.save(&self.data_dir);
                self.status = if enabled {
                    "Startup update checks enabled".to_owned()
                } else {
                    "Startup update checks disabled".to_owned()
                };
            }
            Message::SelectUpdateChannel(channel) => {
                self.set_update_channel(channel);
            }
            Message::PollUpdateTasks => {
                return self.poll_update_tasks();
            }
            Message::PollBackgroundTasks => {
                self.poll_background_tasks();
            }
        }
        Task::none()
    }

    fn verify_title_by_index(&mut self, idx: usize) {
        let Some(entry) = self.games.get(idx).cloned() else {
            return;
        };
        let keys_dir = self
            .config
            .resolve_keys_dir(&self.data_dir, self.cli_keys.as_deref());
        match verify_rom_package(&entry.path, keys_dir.as_deref()) {
            Ok(rep) => {
                let short_sha = rep.sha256_hex.get(..16).unwrap_or(&rep.sha256_hex);
                let msg = if rep.is_valid() {
                    let toc_note = match rep.toc_hash_valid {
                        Some(true) => " | NUP TOC SHA-256 OK",
                        _ => "",
                    };
                    format!(
                        "VERIFIED OK: {} ({}{toc_note}) | SHA-256: {short_sha}...",
                        entry.meta.name, rep.format
                    )
                } else {
                    format!(
                        "VERIFY FAILED: {} -- {}",
                        entry.meta.name,
                        rep.issues.join("; ")
                    )
                };
                self.last_verify_summary = Some(msg.clone());
                self.big_picture.banner = Some(msg.clone());
                self.status = msg;
            }
            Err(err) => {
                let msg = format!("Verification error: {err}");
                self.last_verify_summary = Some(msg.clone());
                self.big_picture.banner = Some(msg.clone());
                self.status = msg;
            }
        }
    }

    fn submit_compat_report_by_index(&mut self, idx: usize) {
        let Some(entry) = self.games.get(idx) else {
            return;
        };
        let report = CompatibilityReport::from_library_entry(
            entry,
            &self.config,
            CompatibilityTier::Playable,
            "",
            None,
        );
        let url = report.portal_submit_url(COMPAT_PORTAL_URL);
        match open_url_in_browser(&url) {
            Ok(()) => {
                let msg = format!("Opened compatibility report form for {}", entry.meta.name);
                self.big_picture.banner = Some(msg.clone());
                self.status = msg;
            }
            Err(err) => {
                self.status = format!("Submit URL: {url} ({err})");
            }
        }
    }

    fn export_compat_report_by_index(&mut self, idx: usize) {
        let Some(entry) = self.games.get(idx) else {
            return;
        };
        let report = CompatibilityReport::from_library_entry(
            entry,
            &self.config,
            CompatibilityTier::Playable,
            "",
            None,
        );
        let dest = self
            .data_dir
            .join("reports")
            .join(format!("compat_{:016x}.json", entry.meta.title_id));
        match report.write_json(&dest) {
            Ok(()) => {
                let msg = format!("Exported sanitized report to {}", dest.display());
                self.big_picture.banner = Some(msg.clone());
                self.status = msg;
            }
            Err(err) => {
                self.status = format!("Export report failed: {err}");
            }
        }
    }

    fn refresh_big_picture_cheats(&mut self) {
        if self.big_picture.overlay != BigPictureOverlay::Cheats {
            return;
        }
        let filtered = self
            .big_picture
            .filtered_indices(&self.games, &self.config.favorites);
        let selected = self
            .big_picture
            .selected_card
            .min(filtered.len().saturating_sub(1));
        if let Some(&idx) = filtered.get(selected) {
            let tid = self.games[idx].meta.title_id;
            let cheats: Vec<String> =
                ryujinx_hle::cheats::discover_title_cheats(&self.data_dir, tid, None)
                    .into_iter()
                    .filter(|c| !c.master)
                    .map(|c| c.name)
                    .collect();
            self.big_picture.overlay_cheats = cheats;
        } else {
            self.big_picture.overlay_cheats.clear();
        }
    }

    #[allow(clippy::too_many_lines)]
    fn execute_big_picture_cmd(&mut self, cmd: BigPictureCommand) -> Task<Message> {
        match cmd {
            BigPictureCommand::LaunchRom(path) => {
                let _ = self.config.save(&self.data_dir);
                self.spawn_rom_process(&path);
            }
            BigPictureCommand::ToggleFavorite(tid) => {
                if let Some(pos) = self.config.favorites.iter().position(|t| t == &tid) {
                    self.config.favorites.remove(pos);
                    self.big_picture.banner = Some("Removed from Favorites".to_owned());
                } else {
                    self.config.favorites.push(tid);
                    self.big_picture.banner = Some("Added to Favorites".to_owned());
                }
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::VerifyRom(idx) => self.verify_title_by_index(idx),
            BigPictureCommand::SubmitCompatReport(idx) => self.submit_compat_report_by_index(idx),
            BigPictureCommand::ExportCompatReport(idx) => self.export_compat_report_by_index(idx),
            BigPictureCommand::OpenCompatDb => {
                let _ = open_url_in_browser(COMPAT_PORTAL_URL);
                self.big_picture.banner = Some(format!("Opened {COMPAT_PORTAL_URL}"));
            }
            BigPictureCommand::OpenBugReport(opt_idx) => {
                self.big_picture_mode = false;
                self.big_picture.overlay = BigPictureOverlay::None;
                self.tab = Tab::Support;
                self.local_dumps = list_local_dumps(&self.data_dir);
                if let Some(idx) = opt_idx {
                    if let Some(entry) = self.games.get(idx) {
                        self.support_title_label =
                            format!("{} ({:016x})", entry.meta.name, entry.meta.title_id);
                    }
                }
                "Opened Bug Report & Crash Dump Center".clone_into(&mut self.status);
            }
            BigPictureCommand::OpenDiscordCommunity => {
                let _ = open_url_in_browser(DISCORD_INVITE_URL);
                self.big_picture.banner =
                    Some(format!("Opened SwitchEmu Discord ({DISCORD_INVITE_URL})"));
            }
            BigPictureCommand::OpenGitHubStar => {
                let _ = open_url_in_browser(GITHUB_REPO_URL);
                self.big_picture.banner = Some(format!("Opened {GITHUB_REPO_URL}"));
            }
            BigPictureCommand::ManageTitleDesktop(idx) => {
                self.big_picture_mode = false;
                if idx < self.games.len() {
                    let tid = self.games[idx].meta.title_id;
                    self.selected_game = Some(idx);
                    self.selected_game_override =
                        GameConfigOverride::load(&self.data_dir, tid).unwrap_or_default();
                    self.tab = Tab::Content;
                }
            }
            BigPictureCommand::PrecompileTitleShaders(idx) => {
                if let Some(entry) = self.games.get(idx) {
                    self.start_precompile_targets(
                        vec![PrecompileTarget {
                            title_id: entry.meta.title_id,
                            title_name: entry.meta.name.clone(),
                            rom_path: Some(entry.path.clone()),
                        }],
                        false,
                    );
                }
            }
            BigPictureCommand::PrecompileAllShaders => {
                let targets = discover_precompile_targets(
                    &self.data_dir,
                    &self.config.game_dirs,
                    None,
                    Some(&self.games),
                );
                self.start_precompile_targets(targets, false);
            }
            BigPictureCommand::ToggleCheat(tid_hex, cheat_name) => {
                let list = self.config.enabled_cheats.entry(tid_hex).or_default();
                let now_on = if let Some(pos) = list.iter().position(|c| c == &cheat_name) {
                    list.remove(pos);
                    false
                } else {
                    list.push(cheat_name.clone());
                    true
                };
                let _ = self.config.save(&self.data_dir);
                self.big_picture.banner = Some(format!(
                    "Cheat '{cheat_name}': {}",
                    if now_on { "ENABLED" } else { "DISABLED" }
                ));
            }
            BigPictureCommand::ImportCheatArchive(fallback_tid) => {
                return self.update(Message::ImportCheatArchive(fallback_tid));
            }
            BigPictureCommand::DownloadCheatArchive => {
                return self.update(Message::DownloadCheatArchive);
            }
            BigPictureCommand::ToggleDocked => {
                self.config.docked_mode = !self.config.docked_mode;
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::CycleBackend => {
                self.config.graphics_backend = match self.config.graphics_backend {
                    GraphicsBackend::Vulkan => GraphicsBackend::OpenGl,
                    GraphicsBackend::OpenGl => GraphicsBackend::Vulkan,
                };
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::CycleVsync => {
                self.config.vsync_mode = match self.config.vsync_mode {
                    VSyncMode::Switch => VSyncMode::Unbounded,
                    VSyncMode::Unbounded => VSyncMode::Custom,
                    VSyncMode::Custom => VSyncMode::Switch,
                };
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::CycleResScale => {
                const QUICK_SCALES: &[f32] = &[0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
                let pos = QUICK_SCALES
                    .iter()
                    .position(|&s| (s - self.config.res_scale).abs() < 0.05)
                    .unwrap_or(1);
                self.config.res_scale = QUICK_SCALES[(pos + 1) % QUICK_SCALES.len()];
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::ToggleTarget4k => {
                self.config.target_4k = !self.config.target_4k;
                let _ = self.config.save(&self.data_dir);
                self.big_picture.banner = Some(format!(
                    "Native 4K Auto (3840x2160): {}",
                    if self.config.target_4k { "ON" } else { "OFF" }
                ));
            }
            BigPictureCommand::ToggleAutoPerfTune => {
                self.config.auto_performance_tune = !self.config.auto_performance_tune;
                let _ = self.config.save(&self.data_dir);
                self.big_picture.banner = Some(format!(
                    "Auto-Adjust Performance ({} Hz): {}",
                    self.config.auto_target_fps,
                    if self.config.auto_performance_tune {
                        "ON"
                    } else {
                        "OFF"
                    }
                ));
            }
            BigPictureCommand::ToggleJoycon2Mouse => {
                self.config.joycon2_mouse_mode = !self.config.joycon2_mouse_mode;
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::ToggleTheme => {
                self.config.dark_theme = !self.config.dark_theme;
                let _ = self.config.save(&self.data_dir);
            }
            BigPictureCommand::UpdateAction => match &self.update_state {
                GuiUpdateState::Available(info)
                | GuiUpdateState::Failed {
                    info: Some(info), ..
                } => {
                    if info.can_self_update() {
                        self.start_update_install();
                    } else {
                        let url = info.html_url.clone();
                        let _ = open_url_in_browser(&url);
                        self.big_picture.banner = Some(format!("Opened release page: {url}"));
                    }
                }
                GuiUpdateState::Checking { .. }
                | GuiUpdateState::Installing { .. }
                | GuiUpdateState::Restarting { .. } => {}
                GuiUpdateState::Idle
                | GuiUpdateState::UpToDate { .. }
                | GuiUpdateState::Failed { info: None, .. } => {
                    self.start_update_check(false);
                }
            },
            BigPictureCommand::ToggleAutoCheckUpdates => {
                self.config.check_updates_on_startup = !self.config.check_updates_on_startup;
                let _ = self.config.save(&self.data_dir);
                self.big_picture.banner = Some(format!(
                    "Auto-Check Updates on Startup: {}",
                    if self.config.check_updates_on_startup {
                        "ON"
                    } else {
                        "OFF"
                    }
                ));
            }
            BigPictureCommand::CycleUpdateChannel => {
                let next = self.effective_update_channel().toggled();
                self.set_update_channel(next);
            }
            BigPictureCommand::RefreshLibrary => {
                self.refresh_library();
                self.big_picture.banner = Some(self.status.clone());
            }
            BigPictureCommand::RefreshGamepads => {
                self.gamepad_driver = GilrsGamepadDriver::new().ok();
                self.refresh_gamepads();
                self.big_picture.banner = Some(format!(
                    "Detected {} gamepad(s)",
                    self.connected_gamepads.len()
                ));
            }
            BigPictureCommand::ExitToDesktop => {
                self.big_picture_mode = false;
                self.big_picture.overlay = BigPictureOverlay::None;
                "Returned to Desktop Mode".clone_into(&mut self.status);
            }
        }
        Task::none()
    }

    fn nav_button<'a>(&self, label: String, target: Tab) -> Element<'a, Message> {
        let b = button(text(label).size(14)).on_press(Message::SelectTab(target));
        if self.tab == target {
            b.style(button::primary).into()
        } else {
            b.style(button::secondary).into()
        }
    }

    fn view_available_update_banner(&self, info: &ReleaseUpdateInfo) -> Element<'_, Message> {
        let install_btn = if info.can_self_update() {
            button(text("Install Update & Restart").size(12))
                .style(button::primary)
                .on_press(Message::InstallAvailableUpdate)
        } else {
            button(text("Install Update & Restart").size(12)).style(button::secondary)
        };

        let headline = if info.is_nightly() {
            format!(
                "Nightly update available: SwitchEmu {} (current: {}) — via {}",
                info.target_label(),
                info.current_label,
                info.source_label
            )
        } else {
            format!(
                "Update available: SwitchEmu {} (current: {}) — via {}",
                info.target_label(),
                info.current_label,
                info.source_label
            )
        };

        let mut header = row![].spacing(8).align_y(Alignment::Center);
        if info.is_nightly() {
            header = header.push(
                container(text("NIGHTLY PRE-RELEASE").size(11))
                    .padding([2, 8])
                    .style(Self::warn_badge_style),
            );
        }
        header = header
            .push(text(headline).size(13).width(Length::Fill))
            .push(install_btn)
            .push(
                button(
                    text(if self.show_release_notes {
                        "Hide Release Notes"
                    } else {
                        "View Release Notes"
                    })
                    .size(12),
                )
                .style(button::secondary)
                .on_press(Message::ToggleUpdateReleaseNotes),
            )
            .push(
                button(text("Open on GitHub").size(12))
                    .style(button::secondary)
                    .on_press(Message::OpenUpdateReleasePage),
            )
            .push(
                button(text("Dismiss").size(12))
                    .style(button::secondary)
                    .on_press(Message::DismissUpdateBanner),
            );

        let mut banner_col = column![header].spacing(6);
        if let Some(reason) = info.self_update_block_reason() {
            banner_col = banner_col.push(
                text(format!("In-place install unavailable: {reason}"))
                    .size(12)
                    .color(self.muted_text_color()),
            );
        }
        if self.show_release_notes {
            let notes_body = if info.release_notes.trim().is_empty() {
                format!(
                    "No release notes published in API payload. Visit {} for details.",
                    info.html_url
                )
            } else {
                info.release_notes.trim().to_owned()
            };
            let published_suffix = if info.published_at.is_empty() {
                String::new()
            } else {
                format!(" ({})", info.published_at)
            };
            let notes_title = if info.is_nightly() {
                format!("[Nightly Pre-Release] {}{published_suffix}", info.title)
            } else {
                format!("{}{published_suffix}", info.title)
            };
            let notes_panel = container(
                column![
                    text(notes_title).size(13),
                    scrollable(text(notes_body).size(12))
                        .height(Length::Fixed(150.0))
                        .width(Length::Fill),
                ]
                .spacing(4),
            )
            .padding(10)
            .width(Length::Fill)
            .style(Self::card_style);
            banner_col = banner_col.push(notes_panel);
        }

        container(banner_col)
            .padding([8, 14])
            .width(Length::Fill)
            .style(Self::badge_style)
            .into()
    }

    fn view_update_banner(&self) -> Option<Element<'_, Message>> {
        match &self.update_state {
            GuiUpdateState::Available(info) if !self.update_banner_dismissed => {
                Some(self.view_available_update_banner(info))
            }
            GuiUpdateState::Installing { info, stage } => Some(
                container(
                    row![
                        text(format!(
                            "Updating SwitchEmu {} -> {} — {stage}",
                            info.current_label,
                            info.target_label()
                        ))
                        .size(13)
                        .width(Length::Fill),
                        button(text("Installing...").size(12)).style(button::secondary),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding([8, 14])
                .width(Length::Fill)
                .style(Self::ok_badge_style)
                .into(),
            ),
            GuiUpdateState::Restarting { new_label, channel } => Some(
                container(
                    text(if matches!(channel, UpdateChannel::Nightly) {
                        format!(
                            "Updated SwitchEmu to {new_label} [Nightly Pre-Release] (SHA-256 verified) — restarting..."
                        )
                    } else {
                        format!(
                            "Updated SwitchEmu to {new_label} (SHA-256 verified) — restarting..."
                        )
                    })
                    .size(13),
                )
                .padding([8, 14])
                .width(Length::Fill)
                .style(Self::ok_badge_style)
                .into(),
            ),
            GuiUpdateState::Failed {
                info: Some(info),
                message,
            } if !self.update_banner_dismissed => {
                let mut r = row![
                    text(format!(
                        "Update to SwitchEmu {} failed: {message}",
                        info.target_label()
                    ))
                    .size(13)
                    .width(Length::Fill),
                ]
                .spacing(8)
                .align_y(Alignment::Center);
                if info.can_self_update() {
                    r = r.push(
                        button(text("Retry Install").size(12))
                            .style(button::primary)
                            .on_press(Message::InstallAvailableUpdate),
                    );
                }
                r = r
                    .push(
                        button(text("Open on GitHub").size(12))
                            .style(button::secondary)
                            .on_press(Message::OpenUpdateReleasePage),
                    )
                    .push(
                        button(text("Dismiss").size(12))
                            .style(button::secondary)
                            .on_press(Message::DismissUpdateBanner),
                    );
                Some(
                    container(r)
                        .padding([8, 14])
                        .width(Length::Fill)
                        .style(Self::warn_badge_style)
                        .into(),
                )
            }
            _ => None,
        }
    }

    fn view_stale_shader_banner(&self) -> Option<Element<'_, Message>> {
        if self.stale_shader_titles.is_empty()
            || self.stale_banner_dismissed
            || !matches!(self.precompile_state, GuiPrecompileState::Idle)
        {
            return None;
        }
        let gpu_name = self
            .shader_env
            .as_ref()
            .map_or("your GPU", |env| env.device_name.as_str());
        let driver_changed = self
            .stale_shader_titles
            .iter()
            .any(|(_, r)| *r == StaleReason::DriverChanged);
        let headline = if driver_changed {
            format!(
                "GPU driver changed ({gpu_name}) — {} game shader cache(s) need rebuilding (portable guest shaders preserved)",
                self.stale_shader_titles.len()
            )
        } else {
            format!(
                "{} game shader cache(s) need pre-compiling/warming for {gpu_name}",
                self.stale_shader_titles.len()
            )
        };
        Some(
            container(
                row![
                    text(headline).size(13).width(Length::Fill),
                    button(text("Pre-compile Now").size(12))
                        .style(button::primary)
                        .on_press(Message::PrecompileStaleShaders),
                    button(text("Dismiss").size(12))
                        .style(button::secondary)
                        .on_press(Message::DismissStaleShaderBanner),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            )
            .padding([8, 14])
            .width(Length::Fill)
            .style(Self::badge_style)
            .into(),
        )
    }

    fn view_precompile_panel(&self) -> Option<Element<'_, Message>> {
        match &self.precompile_state {
            GuiPrecompileState::Idle => None,
            GuiPrecompileState::Running {
                progress,
                cancel_requested,
            } => {
                let game_frac = ratio_f32(progress.compiled, progress.total_shaders);
                let completed_games = progress.game_idx.saturating_sub(1);
                let batch_frac = if progress.total_games > 0 {
                    #[allow(clippy::cast_precision_loss)]
                    let num = (completed_games as f32) + game_frac;
                    #[allow(clippy::cast_precision_loss)]
                    let den = progress.total_games as f32;
                    (num / den).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cancel_btn = if *cancel_requested {
                    button(text("Cancelling...").size(12)).style(button::secondary)
                } else {
                    button(text("Cancel").size(12))
                        .style(button::danger)
                        .on_press(Message::CancelShaderPrecompile)
                };
                Some(
                    container(
                        column![
                            row![
                                text(format!(
                                    "Pre-compiling Shader Caches — Game {} / {}",
                                    progress.game_idx, progress.total_games
                                ))
                                .size(13)
                                .width(Length::Fill),
                                cancel_btn,
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center),
                            text(format!(
                                "{} ({:016x}) — {}",
                                progress.title_name, progress.title_id, progress.stage_label
                            ))
                            .size(12)
                            .color(self.muted_text_color()),
                            row![
                                text(format!(
                                    "Current Game ({} / {} shaders):",
                                    progress.compiled, progress.total_shaders
                                ))
                                .size(11)
                                .width(210),
                                progress_bar(0.0..=1.0, game_frac).girth(8),
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center),
                            row![
                                text(format!(
                                    "Overall Batch ({} / {} games):",
                                    progress.game_idx, progress.total_games
                                ))
                                .size(11)
                                .width(210),
                                progress_bar(0.0..=1.0, batch_frac).girth(8),
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center),
                        ]
                        .spacing(6),
                    )
                    .padding([10, 14])
                    .width(Length::Fill)
                    .style(Self::card_style)
                    .into(),
                )
            }
            GuiPrecompileState::Finished(summary) => {
                let mut parts = vec![
                    format!("Compiled: {}", summary.compiled),
                    format!("Up to Date: {}", summary.up_to_date),
                    format!("No Cache Yet — Play to Build: {}", summary.no_cache),
                ];
                if summary.cancelled > 0 {
                    parts.push(format!("Cancelled: {}", summary.cancelled));
                }
                if summary.failed > 0 {
                    parts.push(format!("Failed: {}", summary.failed));
                }
                let elapsed = Duration::from_millis(summary.elapsed_ms).as_secs_f64();
                let mut col = column![
                    row![
                        text(format!(
                            "Shader Pre-compile Complete ({elapsed:.1}s)  •  {}",
                            parts.join("  •  ")
                        ))
                        .size(13)
                        .width(Length::Fill),
                        button(text("Dismiss").size(12))
                            .style(button::secondary)
                            .on_press(Message::DismissPrecompileSummary),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                ]
                .spacing(4);
                if summary.no_cache > 0 {
                    col = col.push(
                        text(NO_CACHE_EXPLANATION)
                            .size(11)
                            .color(self.muted_text_color()),
                    );
                }
                let style = if summary.failed > 0 || summary.cancelled > 0 {
                    Self::warn_badge_style
                } else {
                    Self::ok_badge_style
                };
                Some(
                    container(col)
                        .padding([8, 14])
                        .width(Length::Fill)
                        .style(style)
                        .into(),
                )
            }
            GuiPrecompileState::Failed(err) => Some(
                container(
                    row![
                        text(format!("Shader pre-compile failed: {err}"))
                            .size(13)
                            .width(Length::Fill),
                        button(text("Dismiss").size(12))
                            .style(button::secondary)
                            .on_press(Message::DismissPrecompileSummary),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding([8, 14])
                .width(Length::Fill)
                .style(Self::warn_badge_style)
                .into(),
            ),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn view(&self) -> Element<'_, Message> {
        if self.big_picture_mode {
            return view_big_picture(&BigPictureViewProps {
                state: &self.big_picture,
                config: &self.config,
                games: &self.games,
                icons: &self.icons,
                brand_logo: &self.brand_logo,
                connected_gamepads: &self.connected_gamepads,
                update_info: self.big_picture_update_info(),
                status: &self.status,
                on_click_card: Message::BigPictureClickCard,
                on_click_dock: Message::BigPictureClickDock,
                on_nav: Message::BigPictureNav,
                on_overlay_row: Message::BigPictureOverlayRow,
            });
        }

        let nav = row![
            row![
                image(self.brand_logo.clone()).width(38).height(38),
                column![
                    text("SWITCHEMU").size(19),
                    text("Rust Edition • switchemu.dev")
                        .size(11)
                        .color(self.muted_text_color()),
                ]
                .spacing(1),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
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
            self.nav_button(
                if self.pending_crash.is_some() {
                    "Support (!)".to_owned()
                } else {
                    "Support".to_owned()
                },
                Tab::Support,
            ),
            container(row![]).width(Length::Fill),
            button(text("Big Picture").size(13))
                .style(button::secondary)
                .on_press(Message::ToggleBigPicture),
            button(text("Compat DB").size(13))
                .style(button::secondary)
                .on_press(Message::OpenCompatPortal),
            button(text("Discord").size(13))
                .style(button::secondary)
                .on_press(Message::OpenExternalUrl(DISCORD_INVITE_URL)),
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
            Tab::Support => self.view_support(),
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
                "{} {} | {}",
                UiBackend::from_cfg(self.config.graphics_backend),
                format_scale(self.config.res_scale),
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

        let mut footer = row![
            text(&self.status).size(13),
            container(row![]).width(Length::Fill),
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        if let Some(ref rec_path) = self.record_input_path {
            let label = short_filename(rec_path);
            let badge_txt = if self.running_game.is_some() {
                format!("REC: {label}")
            } else {
                format!("REC ARMED: {label}")
            };
            footer = footer.push(
                container(text(badge_txt).size(12))
                    .padding([3, 8])
                    .style(Self::warn_badge_style),
            );
        } else if let Some(ref rep_path) = self.replay_input_path {
            footer = footer.push(
                container(text(format!("REPLAY: {}", short_filename(rep_path))).size(12))
                    .padding([3, 8])
                    .style(Self::ok_badge_style),
            );
        }
        footer = footer
            .push(
                text(format!(
                    "User: {} | Locale: {}{}",
                    self.config.active_profile,
                    self.locale.language_code(),
                    if self.locale.is_rtl() { " (RTL)" } else { "" }
                ))
                .size(12)
                .color(self.muted_text_color()),
            )
            .push(keys_pill)
            .push(fw_pill)
            .push(gfx_pill);

        let mut root_col = column![
            container(nav)
                .padding([10, 14])
                .width(Length::Fill)
                .style(Self::bar_style),
        ]
        .spacing(0);

        if let Some(update_banner) = self.view_update_banner() {
            root_col = root_col.push(update_banner);
        }

        if let Some(stale_banner) = self.view_stale_shader_banner() {
            root_col = root_col.push(stale_banner);
        }

        if let Some(precompile_panel) = self.view_precompile_panel() {
            root_col = root_col.push(precompile_panel);
        }

        if let Some((_, ref crash)) = self.pending_crash {
            let crash_banner = container(
                row![
                    text(format!(
                        "Previous crash dump captured ({}): {}",
                        crash.created_at,
                        crash.panic_message.chars().take(90).collect::<String>()
                    ))
                    .size(13)
                    .width(Length::Fill),
                    button(text("Review & Send Crash Dump").size(12))
                        .style(button::primary)
                        .on_press(Message::OpenSupportForTitle(None)),
                    button(text("Dismiss").size(12))
                        .style(button::secondary)
                        .on_press(Message::DismissPendingCrash),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            )
            .padding([8, 14])
            .width(Length::Fill)
            .style(Self::warn_badge_style);
            root_col = root_col.push(crash_banner);
        }

        root_col = root_col
            .push(
                container(body)
                    .padding(14)
                    .width(Length::Fill)
                    .height(Length::Fill),
            )
            .push(
                container(footer)
                    .padding([8, 14])
                    .width(Length::Fill)
                    .style(Self::bar_style),
            );

        container(root_col)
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

        let rec_btn = if self.record_input_path.is_some() {
            button(text("Stop Input Recording").size(13))
                .style(button::danger)
                .on_press(Message::ToggleInputRecording(None))
        } else {
            button(text("Start Input Recording...").size(13))
                .style(button::secondary)
                .on_press(Message::ToggleInputRecording(None))
        };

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
            rec_btn,
            button(text("Pre-compile Shaders").size(13))
                .style(button::secondary)
                .on_press(Message::PrecompileAllShaders { force: false }),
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
        let body: Element<'_, Message> = if indices.is_empty() && self.library_scanning {
            container(
                column![
                    image(self.brand_logo.clone()).width(96).height(96),
                    text("Scanning game library...").size(17),
                    text("SwitchEmu is indexing your configured ROM folders in the background.")
                        .size(13)
                        .color(self.muted_text_color()),
                ]
                .spacing(10)
                .align_x(Alignment::Center),
            )
            .padding(40)
            .width(Length::Fill)
            .center_x(Length::Fill)
            .style(Self::card_style)
            .into()
        } else if indices.is_empty() {
            container(
                column![
                    image(self.brand_logo.clone()).width(96).height(96),
                    text("No Switch titles match the current filter.").size(17),
                    text("Click 'Add Folder' to point SwitchEmu at your ROM directory, or install prod.keys under Settings -> System.")
                        .size(13)
                        .color(self.muted_text_color()),
                ]
                .spacing(10)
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
                || image(self.brand_logo.clone()).width(64).height(64).into(),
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
        let cheat_count = self.config.enabled_cheats.get(&tid_hex).map_or(0, Vec::len);
        if cheat_count > 0 {
            badges = badges.push(
                container(text(format!("CHEAT x{cheat_count}")).size(11))
                    .padding([2, 6])
                    .style(Self::badge_style),
            );
        }
        if EmulatorConfig::has_game_override(&self.data_dir, entry.meta.title_id) {
            badges = badges.push(
                container(text("CUSTOM").size(11))
                    .padding([2, 6])
                    .style(Self::ok_badge_style),
            );
        }
        if let Some((_, reason)) = self
            .stale_shader_titles
            .iter()
            .find(|(t, _)| t.title_id == entry.meta.title_id)
        {
            badges = badges.push(
                container(text(reason.badge_label()).size(11))
                    .padding([2, 6])
                    .style(Self::warn_badge_style),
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
                || image(self.brand_logo.clone()).width(128).height(128).into(),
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
                    checkbox(self.config.enable_discord_rpc)
                        .label("Enable Discord Rich Presence while playing Switch titles")
                        .on_toggle(Message::ToggleDiscordRpc),
                    checkbox(self.config.check_updates_on_startup)
                        .label("Check for updates on startup (GitHub Releases with Forgejo fallback)")
                        .on_toggle(Message::ToggleCheckUpdatesOnStartup),
                    row![
                        text("Update Channel:").width(160),
                        pick_list(
                            UpdateChannel::ALL,
                            Some(self.effective_update_channel()),
                            Message::SelectUpdateChannel,
                        ),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    text(if self.effective_update_channel() == UpdateChannel::Nightly {
                        "Nightly builds are automated pre-releases from main (SHA-256 verified) and may contain experimental changes."
                    } else {
                        "Stable receives official tagged releases (recommended for most users)."
                    })
                    .size(12)
                    .color(self.muted_text_color()),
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
                text("Extended Switch Memory (DRAM) & Custom RTC").size(18),
                {
                    let mut dram_row = row![text("DRAM Size:").width(160)]
                        .spacing(6)
                        .align_y(Alignment::Center);
                    for &gib in DRAM_SIZE_OPTIONS {
                        let lbl = match gib {
                            8 => "8 GiB (Default)".to_owned(),
                            12 => "12 GiB (HD Mods)".to_owned(),
                            _ => format!("{gib} GiB"),
                        };
                        dram_row = dram_row.push(
                            button(text(lbl).size(12))
                                .style(if self.config.dram_size_gib == gib {
                                    button::primary
                                } else {
                                    button::secondary
                                })
                                .on_press(Message::SelectDramSize(gib)),
                        );
                    }
                    dram_row
                },
                checkbox(self.config.match_system_time)
                    .label("Match Host System Clock (uncheck for Custom RTC Offset)")
                    .on_toggle(Message::ToggleMatchSystemTime),
                row![
                    text(format!(
                        "RTC Offset ({:+}h):",
                        self.config.custom_rtc_offset_secs / 3600
                    ))
                    .width(160),
                    button(text("-24h").size(12))
                        .style(button::secondary)
                        .on_press(Message::AdjustRtcOffsetSecs(-86_400)),
                    button(text("-1h").size(12))
                        .style(button::secondary)
                        .on_press(Message::AdjustRtcOffsetSecs(-3_600)),
                    button(text("Reset").size(12))
                        .style(button::secondary)
                        .on_press(Message::ResetRtcOffset),
                    button(text("+1h").size(12))
                        .style(button::secondary)
                        .on_press(Message::AdjustRtcOffsetSecs(3_600)),
                    button(text("+24h").size(12))
                        .style(button::secondary)
                        .on_press(Message::AdjustRtcOffsetSecs(86_400)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
                text("Developer & Debugging (GDB Remote Stub)").size(18),
                row![
                    checkbox(self.config.enable_gdb_stub)
                        .label("Enable GDB RSP Debugger Server (127.0.0.1)")
                        .on_toggle(Message::ToggleGdbStub),
                    text("Port:").width(45),
                    text_input("5555", &self.config.gdb_port.to_string())
                        .on_input(Message::GdbPortChanged)
                        .width(80),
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
                row![
                    button(text("Purge All PPTC Caches").size(13))
                        .style(button::danger)
                        .on_press(Message::PurgeAllPptc),
                    button(text("Pre-compile All Shader Caches").size(13))
                        .style(button::primary)
                        .on_press(Message::PrecompileAllShaders { force: false }),
                    button(text("Force Re-compile All").size(13))
                        .style(button::secondary)
                        .on_press(Message::PrecompileAllShaders { force: true }),
                ]
                .spacing(10),
            ]
            .spacing(12)
            .into(),
            SettingsTab::Graphics => {
                let mut preset_row = row![].spacing(4);
                for &preset in RES_SCALE_PRESETS {
                    let active = (self.config.res_scale - preset).abs() < 0.01;
                    preset_row = preset_row.push(
                        button(text(format_scale(preset)).size(12))
                            .style(if active {
                                button::primary
                            } else {
                                button::secondary
                            })
                            .on_press(Message::ResScaleChanged(preset)),
                    );
                }

                let mut hz_preset_row = row![].spacing(4);
                for &hz in REFRESH_RATE_PRESETS {
                    let active = self.config.custom_vsync_interval == hz;
                    let label = if hz == 120 {
                        "120 Hz (S2 Max)".to_owned()
                    } else {
                        format!("{hz} Hz")
                    };
                    hz_preset_row = hz_preset_row.push(
                        button(text(label).size(12))
                            .style(if active {
                                button::primary
                            } else {
                                button::secondary
                            })
                            .on_press(Message::CustomVsyncHzChanged(hz)),
                    );
                }

                column![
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
                        text(format!(
                            "Custom Refresh ({} Hz):",
                            self.config.custom_vsync_interval
                        ))
                        .width(180),
                        slider(
                            15..=360,
                            self.config.custom_vsync_interval.clamp(15, 360),
                            Message::CustomVsyncHzChanged
                        )
                        .width(240),
                        hz_preset_row,
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    row![
                        text(format!(
                            "Resolution Scale ({}):",
                            format_scale(self.config.res_scale)
                        ))
                        .width(180),
                        slider(
                            MIN_RES_SCALE..=MAX_RES_SCALE,
                            self.config.res_scale,
                            Message::ResScaleChanged
                        )
                        .step(0.25_f32)
                        .width(240),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    row![text("Scale Presets:").width(180), preset_row]
                        .spacing(10)
                        .align_y(Alignment::Center),
                    checkbox(self.config.target_4k)
                        .label("Native 4K Auto (3840x2160 — auto-scales sub-4K Switch 1 & 2 titles without overscaling native 4K)")
                        .on_toggle(Message::ToggleTarget4k),
                    checkbox(self.config.auto_performance_tune)
                        .label("Auto-Adjust Performance (Hardware Auto-Profile + Runtime Dynamic Resolution Scaling)")
                        .on_toggle(Message::ToggleAutoPerfTune),
                    row![
                        text("Auto-Tune Target FPS:").width(180),
                        pick_list(
                            REFRESH_RATE_PRESETS,
                            Some(self.config.auto_target_fps),
                            Message::SelectAutoTargetFps,
                        ),
                        button(text("Auto-Tune Now (Optimize for This PC)").size(13))
                            .style(button::primary)
                            .on_press(Message::RunHardwareAutoTune),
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
                    row![
                        text(format!(
                            "Turbo Speed ({:.2}x):",
                            self.config.turbo_speed_multiplier
                        ))
                        .width(180),
                        slider(
                            1.25_f32..=4.0_f32,
                            self.config.turbo_speed_multiplier,
                            Message::TurboMultiplierChanged
                        )
                        .step(0.25_f32)
                        .width(240),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    row![
                        text("VRAM Usage Mode:").width(180),
                        pick_list(
                            UiVramMode::ALL,
                            Some(UiVramMode::from_cfg(self.config.vram_usage_mode)),
                            Message::SelectVramMode,
                        ),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    checkbox(self.config.enable_shader_cache)
                        .label("Enable Persistent Disk Shader Cache")
                        .on_toggle(Message::ToggleShaderCache),
                    row![
                        button(text("Pre-compile All Shader Caches").size(13))
                            .style(button::primary)
                            .on_press(Message::PrecompileAllShaders { force: false }),
                        button(text("Force Re-compile All").size(13))
                            .style(button::secondary)
                            .on_press(Message::PrecompileAllShaders { force: true }),
                        text(self.shader_env.as_ref().map_or_else(
                            || "Vulkan GPU status: probing...".to_owned(),
                            |env| format!(
                                "GPU: {} • {} title(s) need shader warming",
                                env.device_name,
                                self.stale_shader_titles.len()
                            ),
                        ))
                        .size(12)
                        .color(self.muted_text_color()),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                    text(NO_CACHE_EXPLANATION)
                        .size(12)
                        .color(self.muted_text_color()),
                    checkbox(self.config.enable_async_shader_compile)
                        .label("Enable Async / Background Shader & GPL Pipeline Compilation")
                        .on_toggle(Message::ToggleAsyncShaders),
                    checkbox(self.config.skip_draw_while_compiling)
                        .label("Async Skip-Draw Shaders (Eliminate First-Seen Stutter; Brief Pop-In)")
                        .on_toggle(Message::ToggleSkipDraw),
                    checkbox(self.config.enable_texture_recompression)
                        .label("Enable ASTC Texture Recompression (Low-VRAM Mode for 4 GiB GPUs)")
                        .on_toggle(Message::ToggleTextureRecompression),
                    checkbox(self.config.enable_macro_hle)
                        .label("Enable NVN GPU Macro High-Level Emulation (MacroHLE)")
                        .on_toggle(Message::ToggleMacroHle),
                    checkbox(self.config.show_hud)
                        .label("Show In-Window Performance HUD Overlay on Launch (F3 toggles)")
                        .on_toggle(Message::ToggleShowHud),
                ]
                .spacing(10)
                .into()
            }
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
                    text("Output Device:").width(180),
                    pick_list(
                        self.audio_output_devices.as_slice(),
                        Some(if self.config.audio_output_device.trim().is_empty() {
                            "Auto (System Default)".to_owned()
                        } else {
                            self.config.audio_output_device.clone()
                        }),
                        Message::SelectAudioDevice,
                    ),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                checkbox(self.config.audio_time_stretching)
                    .label("Enable WSOLA Adaptive Audio Time-Stretching (Eliminates Crackling on Frame Dips)")
                    .on_toggle(Message::ToggleAudioTimeStretch),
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
                    text_input("SwitchEmu-00000000", &self.config.ldn_passphrase)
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
            container(
                scrollable(
                    container(panel)
                        .width(Length::Fill)
                        .padding(iced::Padding::new(0.0).right(14.0)),
                )
                .width(Length::Fill)
                .height(Length::Fill),
            )
            .padding(16)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(Self::card_style),
            action_bar,
        ]
        .spacing(12)
        .into()
    }

    #[allow(clippy::too_many_lines)]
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

        let mut dsu_slot_row = row![text("DSU Slot:").width(160)]
            .spacing(6)
            .align_y(Alignment::Center);
        for slot in 0u8..4 {
            dsu_slot_row = dsu_slot_row.push(
                button(text(format!("Slot {slot}")).size(12))
                    .style(if self.config.dsu_slot == slot {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::DsuSlotChanged(slot)),
            );
        }

        let motion_card = container(
            column![
                text("Analog Stick & 6-Axis Motion / Gyro (SDL3 + Cemuhook DSU)").size(17),
                row![
                    text(format!(
                        "Stick Deadzone ({:.0}%):",
                        self.config.stick_deadzone * 100.0
                    ))
                    .width(180),
                    slider(
                        0.0_f32..=0.45_f32,
                        self.config.stick_deadzone,
                        Message::DeadzoneChanged
                    )
                    .step(0.01_f32)
                    .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Gyro Sensitivity ({:.2}x):",
                        self.config.gyro_sensitivity
                    ))
                    .width(180),
                    slider(
                        0.25_f32..=3.0_f32,
                        self.config.gyro_sensitivity,
                        Message::GyroSensitivityChanged
                    )
                    .step(0.05_f32)
                    .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Rumble Strength ({:.0}%):",
                        self.config.rumble_strength * 100.0
                    ))
                    .width(180),
                    slider(
                        0.0_f32..=1.0_f32,
                        self.config.rumble_strength,
                        Message::RumbleStrengthChanged
                    )
                    .step(0.05_f32)
                    .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Mouse Panning F7 ({:.2}x):",
                        self.config.mouse_panning_sensitivity
                    ))
                    .width(180),
                    slider(
                        0.25_f32..=3.0_f32,
                        self.config.mouse_panning_sensitivity,
                        Message::MousePanningSensChanged
                    )
                    .step(0.05_f32)
                    .width(240),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                checkbox(self.config.joycon2_mouse_mode)
                    .label("Enable Switch 2 Joy-Con 2 Optical Mouse Mode (F12 in-game, 1920x1080 Nmouse)")
                    .on_toggle(Message::ToggleJoycon2Mouse),
                checkbox(self.config.dsu_enabled)
                    .label("Enable Cemuhook / DSU UDP Motion Server (DS4Windows, BetterJoy, SteamDeckGyroDSU, Phone)")
                    .on_toggle(Message::ToggleDsu),
                row![
                    text("DSU Host:").width(160),
                    text_input("127.0.0.1", &self.config.dsu_host)
                        .on_input(Message::DsuHostChanged)
                        .width(180),
                    text("Port:").width(45),
                    text_input("26760", &self.config.dsu_port.to_string())
                        .on_input(Message::DsuPortChanged)
                        .width(90),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
                dsu_slot_row,
            ]
            .spacing(10),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let bind_pill = |btn: &'static str, label: &'static str| -> Element<'_, Message> {
            let is_capturing = self.capturing_binding.as_deref() == Some(btn);
            let cur = self
                .config
                .keyboard_bindings
                .get(btn)
                .map_or("Unbound", String::as_str);
            let caption = if is_capturing {
                format!("{label}: [Press Key...]")
            } else {
                format!("{label}: {cur}")
            };
            button(text(caption).size(12))
                .style(if is_capturing {
                    button::danger
                } else {
                    button::secondary
                })
                .on_press(Message::StartCaptureBinding(btn.to_owned()))
                .into()
        };

        let visual_pad = container(
            column![
                row![
                    text(format!(
                        "Interactive Pro Controller Mapper ({})",
                        PLAYER_SLOTS
                            .get(self.selected_player)
                            .copied()
                            .unwrap_or("Player 1")
                    ))
                    .size(17),
                    text("Click any button below, then press a key (Esc cancels)")
                        .size(12)
                        .color(self.muted_text_color()),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    column![
                        text("Left Side").size(13).color(self.muted_text_color()),
                        row![bind_pill("ZL", "ZL"), bind_pill("L", "L")].spacing(6),
                        row![bind_pill("DpadUp", "D-Up")].spacing(6),
                        row![
                            bind_pill("DpadLeft", "D-Left"),
                            bind_pill("DpadRight", "D-Right")
                        ]
                        .spacing(6),
                        row![bind_pill("DpadDown", "D-Down")].spacing(6),
                        text("Left Stick").size(12).color(self.muted_text_color()),
                        row![bind_pill("LeftStickUp", "LS Up"), bind_pill("L3", "L3")].spacing(6),
                        row![
                            bind_pill("LeftStickLeft", "LS Left"),
                            bind_pill("LeftStickRight", "LS Right")
                        ]
                        .spacing(6),
                        row![bind_pill("LeftStickDown", "LS Down")].spacing(6),
                    ]
                    .spacing(6)
                    .width(Length::Fill),
                    column![
                        text("System").size(13).color(self.muted_text_color()),
                        bind_pill("Minus", "Minus (-)"),
                        bind_pill("Plus", "Plus (+)"),
                    ]
                    .spacing(8)
                    .align_x(Alignment::Center),
                    column![
                        text("Right Side").size(13).color(self.muted_text_color()),
                        row![bind_pill("R", "R"), bind_pill("ZR", "ZR")].spacing(6),
                        row![bind_pill("X", "X")].spacing(6),
                        row![bind_pill("Y", "Y"), bind_pill("A", "A")].spacing(6),
                        row![bind_pill("B", "B")].spacing(6),
                        text("Right Stick").size(12).color(self.muted_text_color()),
                        row![bind_pill("RightStickUp", "RS Up"), bind_pill("R3", "R3")].spacing(6),
                        row![
                            bind_pill("RightStickLeft", "RS Left"),
                            bind_pill("RightStickRight", "RS Right")
                        ]
                        .spacing(6),
                        row![bind_pill("RightStickDown", "RS Down")].spacing(6),
                    ]
                    .spacing(6)
                    .width(Length::Fill),
                ]
                .spacing(16),
            ]
            .spacing(10),
        )
        .padding(12)
        .width(Length::Fill)
        .style(Self::card_style);

        let rec_status_text = match (&self.record_input_path, &self.running_game) {
            (Some(p), Some(_)) => format!("Recording LIVE -> {}", p.display()),
            (Some(p), None) => format!("Armed for next launch -> {}", p.display()),
            (None, _) => {
                "Idle -- record real controller play for deterministic headless replay (--input-script @<file>)."
                    .to_owned()
            }
        };
        let replay_status_text = self.replay_input_path.as_ref().map_or_else(
            || "No replay script loaded (normal human controller input).".to_owned(),
            |p| format!("Replay script armed for next launch -> {}", p.display()),
        );
        let input_rec_btn = if self.record_input_path.is_some() {
            button(text("Stop Input Recording").size(13))
                .style(button::danger)
                .on_press(Message::ToggleInputRecording(None))
        } else {
            button(text("Start Input Recording...").size(13))
                .style(button::primary)
                .on_press(Message::ToggleInputRecording(None))
        };
        let mut replay_controls = row![
            input_rec_btn,
            button(text("Load Replay Script...").size(13))
                .style(button::secondary)
                .on_press(Message::PickReplayScript),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        if self.replay_input_path.is_some() {
            replay_controls = replay_controls.push(
                button(text("Clear Replay").size(13))
                    .style(button::danger)
                    .on_press(Message::ClearReplayScript),
            );
        }
        replay_controls = replay_controls.push(
            button(text("Open Replays Folder").size(13))
                .style(button::secondary)
                .on_press(Message::OpenFolder(replays_dir(&self.data_dir))),
        );
        let recording_card = container(
            column![
                text("Human Controller Input Recording & Replay").size(17),
                text(rec_status_text).size(13),
                text(replay_status_text)
                    .size(12)
                    .color(self.muted_text_color()),
                replay_controls,
                text("Tip: Press Ctrl+Shift+R anytime inside a running game window to start/stop quick recording into replays/.")
                    .size(12)
                    .color(self.muted_text_color()),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let content = column![
            slot_bar,
            container(pads_col)
                .padding(14)
                .width(Length::Fill)
                .style(Self::card_style),
            recording_card,
            motion_card,
            container(
                column![
                    checkbox(self.config.keyboard_as_player1)
                        .label("Use Host Keyboard as Player 1 Pro Controller")
                        .on_toggle(Message::ToggleKeyboardP1),
                    visual_pad,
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
                || image(self.brand_logo.clone()).width(88).height(88).into(),
                |handle| image(handle.clone()).width(88).height(88).into(),
            );

        let mut header_actions = column![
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
            row![
                button(text("Verify ROM Integrity (SHA-256)").size(12))
                    .style(button::secondary)
                    .on_press(Message::VerifyTitleRom(idx)),
                button(text("Submit Compat Report").size(12))
                    .style(button::primary)
                    .on_press(Message::SubmitCompatReport(idx)),
                button(text("Export Report JSON").size(12))
                    .style(button::secondary)
                    .on_press(Message::ExportCompatReport(idx)),
                button(text("Report Bug / Dump").size(12))
                    .style(button::danger)
                    .on_press(Message::OpenSupportForTitle(Some(idx))),
                button(text("Open Compat DB").size(12))
                    .style(button::secondary)
                    .on_press(Message::OpenCompatPortal),
                if self.record_input_path.is_some() {
                    button(text("Stop Input Recording").size(12))
                        .style(button::danger)
                        .on_press(Message::ToggleInputRecording(Some(tid)))
                } else {
                    button(text("Start Input Recording...").size(12))
                        .style(button::secondary)
                        .on_press(Message::ToggleInputRecording(Some(tid)))
                },
            ]
            .spacing(8),
        ]
        .spacing(10);
        if let Some(ref verify_msg) = self.last_verify_summary {
            header_actions =
                header_actions.push(text(verify_msg).size(12).color(self.muted_text_color()));
        }
        let header_card = container(header_actions)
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
            text("Mods (ExeFS IPS / IPS32 / IPSwitch .pchtxt)").size(16),
            text(mods_dir.display().to_string())
                .size(12)
                .color(self.muted_text_color()),
            row![
                button(text("Install Mod (.zip)...").size(13))
                    .style(button::primary)
                    .on_press(Message::InstallModZip(tid, tid_hex.clone())),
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

        let saves_dir = title_save_payload_dir(&self.data_dir, tid);
        let backups_dir = save_backups_dir(&self.data_dir);
        let (save_files, save_bytes) = save_dir_stats(&self.data_dir, tid);
        let pptc_file = self
            .data_dir
            .join(format!("games/{tid:016x}/cache/cpu/pptc.bin"));
        let pptc_size = std::fs::metadata(&pptc_file).map_or(0, |m| m.len());
        let (shader_status_line, shader_needs_hint) = self.shader_env.as_ref().map_or_else(
            || {
                inspect_title_portable_stats(&self.data_dir, tid).map_or_else(
                    || {
                        (
                            "No Cache Yet — Play to Build or Import Portable Archive (.zip)"
                                .to_owned(),
                            true,
                        )
                    },
                    |(program_count, total_bytes)| {
                        (
                            format!(
                                "{program_count} portable shader(s) ({})",
                                format_bytes(total_bytes)
                            ),
                            false,
                        )
                    },
                )
            },
            |env| match classify_title_cache(&self.data_dir, tid, env, false) {
                CacheClassification::NoCache => (
                    "No Cache Yet — Play to Build or Import Portable Archive (.zip)".to_owned(),
                    true,
                ),
                CacheClassification::UpToDate {
                    program_count,
                    total_bytes,
                } => (
                    format!(
                        "{program_count} shader(s) ({}) — Up to Date for {}",
                        format_bytes(total_bytes),
                        env.device_name
                    ),
                    false,
                ),
                CacheClassification::NeedsCompile {
                    program_count,
                    total_bytes,
                    reason,
                } => (
                    format!(
                        "{program_count} shader(s) ({}) — {}",
                        format_bytes(total_bytes),
                        reason.label()
                    ),
                    false,
                ),
            },
        );
        let mut ext_import_row = row![].spacing(8);
        for (ext_idx, ext) in self.external_emulators.iter().enumerate() {
            if find_external_title_save(ext, tid).is_some() {
                ext_import_row = ext_import_row.push(
                    button(text(format!("Import Save from {}", ext.kind.label())).size(12))
                        .style(button::primary)
                        .on_press(Message::ImportExternalSave(ext_idx, tid)),
                );
            }
        }
        let mut cache_col = column![
            text("Save Manager (.zip Backup/Restore) & Per-Title Caches").size(16),
            text(format!(
                "Save Data: {} ({} file(s), {})",
                saves_dir.display(),
                save_files,
                format_bytes(save_bytes)
            ))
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
            text(format!("Shader Cache: {shader_status_line}"))
                .size(12)
                .color(self.muted_text_color()),
        ]
        .spacing(8);
        if shader_needs_hint {
            cache_col = cache_col.push(
                text(NO_CACHE_EXPLANATION)
                    .size(11)
                    .color(self.muted_text_color()),
            );
        }
        let shader_busy = self.running_game.is_some() || self.precompile_rx.is_some();
        let precompile_title_btn = if shader_busy {
            button(text("Pre-compile Shaders").size(13)).style(button::primary)
        } else {
            button(text("Pre-compile Shaders").size(13))
                .style(button::primary)
                .on_press(Message::PrecompileTitleShaders(tid, false))
        };
        let import_shaders_btn = if shader_busy {
            button(text("Import Shader Cache (.zip)...").size(13)).style(button::secondary)
        } else {
            button(text("Import Shader Cache (.zip)...").size(13))
                .style(button::secondary)
                .on_press(Message::ImportTitleShaders(tid))
        };
        let purge_shaders_btn = if shader_busy {
            button(text("Purge Shader Cache").size(13)).style(button::danger)
        } else {
            button(text("Purge Shader Cache").size(13))
                .style(button::danger)
                .on_press(Message::PurgeTitleShaders(tid))
        };
        let cache_card = container(
            cache_col
                .push(
                    row![
                        button(text("Backup Save (.zip)").size(13))
                            .style(button::primary)
                            .on_press(Message::BackupTitleSave(tid)),
                        button(text("Restore Save (.zip)...").size(13))
                            .style(button::secondary)
                            .on_press(Message::RestoreTitleSave(tid)),
                        button(text("Open Save Folder").size(13))
                            .style(button::secondary)
                            .on_press(Message::OpenFolder(saves_dir)),
                        button(text("Open Backups").size(13))
                            .style(button::secondary)
                            .on_press(Message::OpenFolder(backups_dir)),
                        button(text("Delete Save").size(13))
                            .style(button::danger)
                            .on_press(Message::DeleteTitleSave(tid)),
                    ]
                    .spacing(8),
                )
                .push(ext_import_row)
                .push(
                    row![
                        precompile_title_btn,
                        button(text("Export Shader Cache (.zip)...").size(13))
                            .style(button::secondary)
                            .on_press(Message::ExportTitleShaders(tid)),
                        import_shaders_btn,
                    ]
                    .spacing(8),
                )
                .push(
                    row![
                        button(text("Purge PPTC Cache").size(13))
                            .style(button::danger)
                            .on_press(Message::PurgeTitlePptc(tid)),
                        purge_shaders_btn,
                    ]
                    .spacing(10),
                ),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style);

        let cheats_dir = EmulatorConfig::title_cheats_dir(&self.data_dir, tid);
        let cheat_files =
            ryujinx_hle::cheats::discover_title_cheat_files(&self.data_dir, tid, None);
        let discovered_cheats: Vec<_> = cheat_files
            .iter()
            .flat_map(|f| f.cheats.iter().cloned())
            .collect();
        let enabled_cheats = self.config.enabled_cheats.get(&tid_hex);
        let is_s2 = tid >= 0x0400_0000_0000_0000;
        let master_count = discovered_cheats.iter().filter(|c| c.master).count();
        let regular_cheats: Vec<_> = discovered_cheats.iter().filter(|c| !c.master).collect();
        let mut cheats_col = column![
            row![
                text(if is_s2 {
                    "Switch 2 (Ounce) Cheats (Atmosphère dmnt:cht + Live JIT Patching)"
                } else {
                    "Switch 1 Cheats (Atmosphère dmnt:cht + Live JIT Patching)"
                })
                .size(16),
                container(row![]).width(Length::Fill),
                container(
                    text(if is_s2 { "SWITCH 2" } else { "SWITCH 1" }).size(11)
                )
                .padding([2, 8])
                .style(if is_s2 {
                    Self::ok_badge_style
                } else {
                    Self::badge_style
                }),
            ]
            .align_y(Alignment::Center),
            text(format!(
                "{}  •  {} file(s), {} cheat(s), {} master code(s)  •  Press F2 in-game to hot-reload",
                cheats_dir.display(),
                cheat_files.len(),
                regular_cheats.len(),
                master_count
            ))
            .size(12)
            .color(self.muted_text_color()),
            row![
                button(text("Download SwitchEmu Cheat Archive").size(13))
                    .style(button::primary)
                    .on_press(Message::DownloadCheatArchive),
                button(text("Import Cheat Archive (.zip)").size(13))
                    .style(button::secondary)
                    .on_press(Message::ImportCheatArchive(Some(tid))),
                button(text("Enable All").size(13))
                    .style(button::secondary)
                    .on_press(Message::SetAllCheats(tid_hex.clone(), tid, true)),
                button(text("Disable All").size(13))
                    .style(button::secondary)
                    .on_press(Message::SetAllCheats(tid_hex.clone(), tid, false)),
                button(text("Open Folder").size(13))
                    .style(button::secondary)
                    .on_press(Message::OpenFolder(cheats_dir)),
                button(text("Ensure Folder").size(13))
                    .style(button::secondary)
                    .on_press(Message::CreateCheatsFolder(tid)),
            ]
            .spacing(8),
        ]
        .spacing(6);

        if regular_cheats.is_empty() {
            cheats_col = cheats_col.push(
                text("No Atmosphère cheat .txt files installed for this title yet. Click 'Download SwitchEmu Cheat Archive', import a .zip pack, or add a custom code below.")
                    .size(12)
                    .color(self.muted_text_color()),
            );
        } else {
            for cf in &cheat_files {
                let file_regular: Vec<_> = cf.cheats.iter().filter(|c| !c.master).collect();
                if file_regular.is_empty() {
                    continue;
                }
                cheats_col = cheats_col.push(
                    text(format!("Build ID / Target: {}.txt", cf.build_id_stem))
                        .size(12)
                        .color(self.muted_text_color()),
                );
                for def in file_regular {
                    let is_on = enabled_cheats.is_some_and(|v| v.contains(&def.name));
                    let tid_c = tid_hex.clone();
                    let cheat_c = def.name.clone();
                    cheats_col =
                        cheats_col.push(checkbox(is_on).label(def.name.clone()).on_toggle(
                            move |v| Message::ToggleCheat(tid_c.clone(), cheat_c.clone(), v),
                        ));
                }
            }
        }
        cheats_col = cheats_col.push(
            column![
                text("Add Custom Atmosphère Cheat (Switch 2 & Switch 1)").size(14),
                row![
                    text_input(
                        "Cheat Name (e.g. 60 FPS / Infinite Health)",
                        &self.new_cheat_name
                    )
                    .on_input(Message::NewCheatNameChanged)
                    .width(Length::FillPortion(2)),
                    text_input("Build ID or DEFAULT", &self.new_cheat_bid)
                        .on_input(Message::NewCheatBidChanged)
                        .width(Length::FillPortion(1)),
                ]
                .spacing(8),
                row![
                    text_input(
                        "Hex code words (e.g. 04000000 00000010 D503201F)",
                        &self.new_cheat_code
                    )
                    .on_input(Message::NewCheatCodeChanged)
                    .width(Length::Fill),
                    button(text("Save & Enable").size(13))
                        .style(button::primary)
                        .on_press(Message::SaveCustomCheat(tid)),
                ]
                .spacing(8),
            ]
            .spacing(6),
        );
        let cheats_card = container(cheats_col)
            .padding(14)
            .width(Length::Fill)
            .style(Self::card_style);

        let profile_override_card = self.view_game_override_card(tid);

        let content = column![
            header_card,
            profile_override_card,
            update_card,
            dlc_card,
            mods_card,
            cheats_card,
            cache_card
        ]
        .spacing(12);
        scrollable(content).height(Length::Fill).into()
    }

    #[allow(clippy::too_many_lines)]
    fn view_game_override_card(&self, tid: u64) -> Element<'_, Message> {
        let ov = &self.selected_game_override;
        let has_saved = EmulatorConfig::has_game_override(&self.data_dir, tid);
        let ov_path = GameConfigOverride::path(&self.data_dir, tid);

        let tri_bool = |label: &'static str,
                        cur: Option<bool>,
                        on_label: &'static str,
                        off_label: &'static str,
                        mk: fn(Option<bool>) -> Message| {
            row![
                text(label).width(170),
                button(text("Global").size(12))
                    .style(if cur.is_none() {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(mk(None)),
                button(text(on_label).size(12))
                    .style(if cur == Some(true) {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(mk(Some(true))),
                button(text(off_label).size(12))
                    .style(if cur == Some(false) {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(mk(Some(false))),
            ]
            .spacing(6)
            .align_y(Alignment::Center)
        };

        let mut scale_row = row![
            text("Resolution Scale:").width(170),
            button(text("Global").size(12))
                .style(if ov.res_scale.is_none() {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::GameOvResScale(None)),
        ]
        .spacing(4)
        .align_y(Alignment::Center);
        for &preset in RES_SCALE_PRESETS {
            let active = ov.res_scale.is_some_and(|s| (s - preset).abs() < 0.01);
            scale_row = scale_row.push(
                button(text(format_scale(preset)).size(11))
                    .style(if active {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::GameOvResScale(Some(preset))),
            );
        }

        let mut vsync_row = row![
            text("VSync Mode:").width(170),
            button(text("Global").size(12))
                .style(if ov.vsync_mode.is_none() {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::GameOvVsync(None)),
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        for &mode in UiVsync::ALL {
            let active = ov.vsync_mode == Some(mode.to_cfg());
            vsync_row = vsync_row.push(
                button(text(mode.to_string()).size(12))
                    .style(if active {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::GameOvVsync(Some(mode))),
            );
        }

        let mut backend_row = row![
            text("Graphics Backend:").width(170),
            button(text("Global").size(12))
                .style(if ov.graphics_backend.is_none() {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::GameOvBackend(None)),
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        for &b in UiBackend::ALL {
            let active = ov.graphics_backend == Some(b.to_cfg());
            backend_row = backend_row.push(
                button(text(b.to_string()).size(12))
                    .style(if active {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::GameOvBackend(Some(b))),
            );
        }

        let mut scaling_row = row![
            text("Scaling Filter:").width(170),
            button(text("Global").size(12))
                .style(if ov.scaling_filter.is_none() {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::GameOvScaling(None)),
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        for &s in UiScaling::ALL {
            let active = ov.scaling_filter == Some(s.to_cfg());
            scaling_row = scaling_row.push(
                button(text(s.to_string()).size(12))
                    .style(if active {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::GameOvScaling(Some(s))),
            );
        }

        let mut aa_row = row![
            text("Anti-Aliasing:").width(170),
            button(text("Global").size(12))
                .style(if ov.anti_aliasing.is_none() {
                    button::primary
                } else {
                    button::secondary
                })
                .on_press(Message::GameOvAa(None)),
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        for &aa in UiAa::ALL {
            let active = ov.anti_aliasing == Some(aa.to_cfg());
            aa_row = aa_row.push(
                button(text(aa.to_string()).size(11))
                    .style(if active {
                        button::primary
                    } else {
                        button::secondary
                    })
                    .on_press(Message::GameOvAa(Some(aa))),
            );
        }

        container(
            column![
                row![
                    text("Per-Game Custom Profile").size(16),
                    container(
                        text(if has_saved {
                            "CUSTOM ACTIVE"
                        } else {
                            "INHERITING GLOBAL"
                        })
                        .size(11)
                    )
                    .padding([2, 6])
                    .style(if has_saved {
                        Self::ok_badge_style
                    } else {
                        Self::badge_style
                    }),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                text(ov_path.display().to_string())
                    .size(12)
                    .color(self.muted_text_color()),
                tri_bool(
                    "Console Mode:",
                    ov.docked_mode,
                    "Docked",
                    "Handheld",
                    Message::GameOvDocked
                ),
                backend_row,
                vsync_row,
                scale_row,
                scaling_row,
                aa_row,
                tri_bool(
                    "Async Shaders / GPL:",
                    ov.enable_async_shader_compile,
                    "Enabled",
                    "Disabled",
                    Message::GameOvAsyncShaders
                ),
                tri_bool(
                    "Async Skip-Draw:",
                    ov.skip_draw_while_compiling,
                    "Enabled",
                    "Disabled",
                    Message::GameOvSkipDraw
                ),
                tri_bool(
                    "ASTC Recompression:",
                    ov.enable_texture_recompression,
                    "Enabled",
                    "Disabled",
                    Message::GameOvTextureRecomp
                ),
                {
                    let mut vram_row = row![text("VRAM Mode:").width(160)]
                        .spacing(6)
                        .align_y(Alignment::Center);
                    vram_row = vram_row.push(
                        button(text("Global").size(12))
                            .style(if ov.vram_usage_mode.is_none() {
                                button::primary
                            } else {
                                button::secondary
                            })
                            .on_press(Message::GameOvVramMode(None)),
                    );
                    for (m, lbl) in [
                        (UiVramMode::Conservative, "Low"),
                        (UiVramMode::Balanced, "Balanced"),
                        (UiVramMode::Aggressive, "8G+"),
                        (UiVramMode::HighEnd, "High-End"),
                    ] {
                        vram_row = vram_row.push(
                            button(text(lbl).size(12))
                                .style(if ov.vram_usage_mode == Some(m.to_cfg()) {
                                    button::primary
                                } else {
                                    button::secondary
                                })
                                .on_press(Message::GameOvVramMode(Some(m))),
                        );
                    }
                    vram_row
                },
                {
                    let mut dram_row = row![text("Extended DRAM:").width(160)]
                        .spacing(6)
                        .align_y(Alignment::Center);
                    dram_row = dram_row.push(
                        button(text("Global").size(12))
                            .style(if ov.dram_size_gib.is_none() {
                                button::primary
                            } else {
                                button::secondary
                            })
                            .on_press(Message::GameOvDramSize(None)),
                    );
                    for &gib in DRAM_SIZE_OPTIONS {
                        dram_row = dram_row.push(
                            button(text(format!("{gib} GiB")).size(12))
                                .style(if ov.dram_size_gib == Some(gib) {
                                    button::primary
                                } else {
                                    button::secondary
                                })
                                .on_press(Message::GameOvDramSize(Some(gib))),
                        );
                    }
                    dram_row
                },
                tri_bool(
                    "Disk Shader Cache:",
                    ov.enable_shader_cache,
                    "Enabled",
                    "Disabled",
                    Message::GameOvShaderCache
                ),
                tri_bool(
                    "MacroHLE:",
                    ov.enable_macro_hle,
                    "Enabled",
                    "Disabled",
                    Message::GameOvMacroHle
                ),
                tri_bool(
                    "PPTC CPU Cache:",
                    ov.enable_ptc,
                    "Enabled",
                    "Disabled",
                    Message::GameOvPtc
                ),
                tri_bool(
                    "Performance HUD:",
                    ov.show_hud,
                    "Show",
                    "Hide",
                    Message::GameOvShowHud
                ),
                row![
                    button(text("Save Per-Game Profile").size(13))
                        .style(button::primary)
                        .on_press(Message::SaveGameOverride(tid)),
                    button(text("Reset to Global").size(13))
                        .style(button::danger)
                        .on_press(Message::ResetGameOverride(tid)),
                ]
                .spacing(10),
            ]
            .spacing(8),
        )
        .padding(14)
        .width(Length::Fill)
        .style(Self::card_style)
        .into()
    }

    #[allow(clippy::too_many_lines)]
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
                    text_input("Player 1", &self.config.active_profile)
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

        let amiibo_dir = EmulatorConfig::amiibo_dir(&self.data_dir);
        let selected_amiibo_label = self.config.selected_amiibo.as_ref().map_or_else(
            || "Default preset: Link (Tears of the Kingdom)".to_owned(),
            |p| p.display().to_string(),
        );
        let mut preset_rows = column![].spacing(6);
        for chunk in ryujinx_horizon::services::amiibo::BUILTIN_AMIIBO_PRESETS
            .iter()
            .enumerate()
            .collect::<Vec<_>>()
            .chunks(3)
        {
            let mut r = row![].spacing(6);
            for &(idx, preset) in chunk {
                r = r.push(
                    button(text(preset.name).size(12))
                        .style(button::secondary)
                        .on_press(Message::SelectAmiiboPreset(idx)),
                );
            }
            preset_rows = preset_rows.push(r);
        }
        let amiibo_card = container(
            column![
                text("Virtual Amiibo & NFC Manager (nfp:user -- Press F6 In-Game)").size(18),
                text(format!("Active Amiibo: {selected_amiibo_label}"))
                    .size(13)
                    .color(self.muted_text_color()),
                row![
                    button(text("Load Amiibo .bin / .json...").size(13))
                        .style(button::primary)
                        .on_press(Message::PickAmiiboFile),
                    button(text("Open Amiibo Folder").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenFolder(amiibo_dir)),
                    button(text("Clear Selection").size(13))
                        .style(button::danger)
                        .on_press(Message::ClearSelectedAmiibo),
                ]
                .spacing(8),
                text("Built-In Virtual Amiibo Presets (click to equip for F6):").size(13),
                preset_rows,
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        let mut sync_col = column![
            row![
                text("Cross-Emulator Sync (Eden / Yuzu / Citron / Sudachi)").size(18),
                button(text("Rescan").size(12))
                    .style(button::secondary)
                    .on_press(Message::RescanExternalEmulators),
            ]
            .spacing(12)
            .align_y(Alignment::Center),
        ]
        .spacing(8);
        if self.external_emulators.is_empty() {
            sync_col = sync_col.push(
                text("No sibling Switch emulator user folders detected automatically.")
                    .size(13)
                    .color(self.muted_text_color()),
            );
        } else {
            for (idx, ext) in self.external_emulators.iter().enumerate() {
                sync_col = sync_col.push(
                    row![
                        column![
                            text(ext.kind.label()).size(14),
                            text(format!(
                                "{} | Keys: {} | FW: {} | Saves: {}",
                                ext.root_dir.display(),
                                if ext.has_keys { "Yes" } else { "No" },
                                if ext.has_firmware { "Yes" } else { "No" },
                                if ext.has_saves { "Yes" } else { "No" },
                            ))
                            .size(12)
                            .color(self.muted_text_color()),
                        ]
                        .width(Length::Fill),
                        button(text("Import Keys & Firmware").size(12))
                            .style(button::primary)
                            .on_press(Message::ImportExternalKeysFw(idx)),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                );
            }
        }
        let sync_card = container(sync_col)
            .padding(16)
            .width(Length::Fill)
            .style(Self::card_style);

        let update_busy = matches!(
            self.update_state,
            GuiUpdateState::Checking { .. }
                | GuiUpdateState::Installing { .. }
                | GuiUpdateState::Restarting { .. }
        );
        let check_updates_about_btn = if update_busy {
            button(text("Checking...").size(12)).style(button::secondary)
        } else {
            button(text("Check for Updates").size(12))
                .style(button::primary)
                .on_press(Message::CheckForUpdates)
        };
        let mut about_actions = row![
            button(text("Join Discord Community").size(12))
                .style(button::primary)
                .on_press(Message::OpenExternalUrl(DISCORD_INVITE_URL)),
            button(text("Report Bug / Crash Dump").size(12))
                .style(button::danger)
                .on_press(Message::OpenSupportForTitle(None)),
            button(text("Compatibility DB").size(12))
                .style(button::secondary)
                .on_press(Message::OpenCompatPortal),
            button(text("Star on GitHub").size(12))
                .style(button::secondary)
                .on_press(Message::OpenExternalUrl(GITHUB_REPO_URL)),
            check_updates_about_btn,
        ]
        .spacing(8);
        if let GuiUpdateState::Available(ref info) = self.update_state {
            if info.can_self_update() {
                about_actions = about_actions.push(
                    button(text(format!("Install {} & Restart", info.target_label())).size(12))
                        .style(button::primary)
                        .on_press(Message::InstallAvailableUpdate),
                );
            }
        }

        let build_info = current_build_info();
        let mut about_title_row =
            row![text(format!("SwitchEmu {}", build_info.display_label())).size(18)]
                .spacing(8)
                .align_y(Alignment::Center);
        if build_info.is_nightly() {
            about_title_row = about_title_row.push(
                container(text("NIGHTLY PRE-RELEASE").size(11))
                    .padding([2, 8])
                    .style(Self::warn_badge_style),
            );
        }

        let about_card = container(
            row![
                image(self.brand_logo.clone()).width(88).height(88),
                column![
                    about_title_row,
                    text("High-performance Nintendo Switch & Switch 2 (Ounce) emulator written in Rust -- ARMeilleure AArch64/AArch32 JIT with PPTC, Maxwell & Ampere (T239) GPU + SPIR-V/GLSL shader translator, Vulkan (GPL fast-link & persistent descriptors) & OpenGL GAL backends, Switch 2 Big Picture UI, Horizon HOS kernel/services, Atmosphère cheats/PCHTXT, Virtual Amiibo, Joy-Con 2 Optical Mouse, and native NSP/XCI/NSZ/NUP/NRO/BKTR loader.")
                        .size(13)
                        .color(self.muted_text_color()),
                    row![
                        text("Update Channel:").size(12),
                        pick_list(
                            UpdateChannel::ALL,
                            Some(self.effective_update_channel()),
                            Message::SelectUpdateChannel,
                        ),
                        text(format!("•  {}", self.update_status_readout()))
                            .size(12)
                            .color(self.muted_text_color()),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                    text(format!("Website: {WEBSITE_URL}  |  Compat DB: {COMPAT_PORTAL_URL}  |  Discord: {DISCORD_INVITE_URL}  |  License: MIT"))
                        .size(12)
                        .color(self.muted_text_color()),
                    about_actions,
                ]
                .spacing(6),
            ]
            .spacing(16)
            .align_y(Alignment::Center),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        scrollable(
            column![
                about_card,
                profile_card,
                amiibo_card,
                sync_card,
                system_card
            ]
            .spacing(12)
            .padding(iced::Padding::new(0.0).right(14.0)),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn selected_support_entry(&self) -> Option<&LibraryEntry> {
        self.games.iter().find(|entry| {
            format!("{} ({:016x})", entry.meta.name, entry.meta.title_id)
                == self.support_title_label
        })
    }

    fn build_active_diagnostic_bundle(&self) -> DiagnosticDumpBundle {
        let entry = self.selected_support_entry();
        let crash = if self.support_include_crash {
            self.pending_crash.as_ref().map(|(_, rec)| rec)
        } else {
            None
        };
        DiagnosticDumpBundle::build(
            self.support_kind,
            &self.config,
            &self.data_dir,
            entry,
            &self.support_summary,
            self.support_include_logs,
            crash,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn view_support(&self) -> Element<'_, Message> {
        let support_update_busy = matches!(
            self.update_state,
            GuiUpdateState::Checking { .. }
                | GuiUpdateState::Installing { .. }
                | GuiUpdateState::Restarting { .. }
        );
        let check_updates_support_btn = if support_update_busy {
            button(text("Checking...").size(13)).style(button::secondary)
        } else {
            button(text("Check for Updates").size(13))
                .style(button::secondary)
                .on_press(Message::CheckForUpdates)
        };

        let community_card = container(
            column![
                text("SwitchEmu Community & Official Support").size(18),
                text("Join our official Discord community for live help, Switch 2 testing, compatibility discussions, and crash dump triage — or browse our live Compatibility Database and Wiki.")
                    .size(13)
                    .color(self.muted_text_color()),
                row![
                    button(text("Join Discord Community").size(13))
                        .style(button::primary)
                        .on_press(Message::OpenExternalUrl(DISCORD_INVITE_URL)),
                    button(text("Compatibility Portal").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenCompatPortal),
                    button(text("GitHub Issues").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenExternalUrl(GITHUB_ISSUES_URL)),
                    button(text("Star on GitHub").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenExternalUrl(GITHUB_REPO_URL)),
                    check_updates_support_btn,
                    button(text("Documentation Wiki").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenExternalUrl(WIKI_URL)),
                    button(text("switchemu.dev").size(13))
                        .style(button::secondary)
                        .on_press(Message::OpenExternalUrl(WEBSITE_URL)),
                ]
                .spacing(8),
                row![
                    text("Update Channel:").size(12),
                    pick_list(
                        UpdateChannel::ALL,
                        Some(self.effective_update_channel()),
                        Message::SelectUpdateChannel,
                    ),
                    text(format!(
                        "Application Updates: {}  |  Permanent Discord Invite: {DISCORD_INVITE_URL}",
                        self.update_status_readout()
                    ))
                    .size(12)
                    .color(self.muted_text_color()),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .style(Self::card_style);

        let mut title_options = vec!["General / Application / Launcher".to_owned()];
        for entry in &self.games {
            title_options.push(format!(
                "{} ({:016x})",
                entry.meta.name, entry.meta.title_id
            ));
        }

        let mut report_col = column![
            text("File Bug Report & Send Crash / App Diagnostic Dump").size(18),
            text("Automatically strips usernames, local paths, prod.keys/title.keys, firmware, ROMs, and saves before exporting or uploading. Uploaded dumps auto-expire after 30 days.")
                .size(12)
                .color(self.muted_text_color()),
            row![
                column![
                    text("Report Category").size(13),
                    pick_list(
                        DiagnosticDumpKind::ALL,
                        Some(self.support_kind),
                        Message::SupportKindSelected,
                    ),
                ]
                .spacing(4),
                column![
                    text("Affected Title (optional)").size(13),
                    pick_list(
                        title_options,
                        Some(self.support_title_label.clone()),
                        Message::SupportTitleSelected,
                    ),
                ]
                .spacing(4)
                .width(Length::Fill),
            ]
            .spacing(12)
            .align_y(Alignment::Center),
            text("What happened? (Steps to reproduce, glitch details, or crash context)").size(13),
            text_input(
                "Describe the bug, crash, or performance issue (no personal paths needed)...",
                &self.support_summary,
            )
            .on_input(Message::SupportSummaryChanged)
            .padding(8),
            checkbox(self.support_include_logs)
                .label("Include privacy-sanitized Config.json & recent session log tail")
                .on_toggle(Message::SupportIncludeLogsToggled),
        ]
        .spacing(10);

        if let Some((ref crash_path, ref crash)) = self.pending_crash {
            report_col = report_col.push(
                checkbox(self.support_include_crash)
                    .label(format!(
                        "Attach captured crash dump ({}: {})",
                        crash.created_at,
                        crash.panic_message.chars().take(80).collect::<String>()
                    ))
                    .on_toggle(Message::SupportIncludeCrashToggled),
            );
            report_col = report_col.push(
                text(format!("Pending crash file: {}", crash_path.display()))
                    .size(12)
                    .color(self.muted_text_color()),
            );
        }

        report_col = report_col.push(
            row![
                button(text("Upload Dump & Get Ref ID").size(13))
                    .style(button::primary)
                    .on_press(Message::UploadDiagnosticDump),
                button(text("File Issue on GitHub (Pre-filled)").size(13))
                    .style(button::danger)
                    .on_press(Message::FileGitHubIssuePrefilled),
                button(text("Export Dump Bundle (.zip)").size(13))
                    .style(button::secondary)
                    .on_press(Message::ExportDiagnosticDumpZip),
                button(text("Open Dumps Folder").size(13))
                    .style(button::secondary)
                    .on_press(Message::OpenFolder(crash_dumps_dir(&self.data_dir))),
            ]
            .spacing(8),
        );

        if let Some(ref receipt) = self.last_uploaded_dump {
            report_col = report_col.push(
                container(
                    row![
                        column![
                            text(format!("Uploaded Dump Reference ID: {}", receipt.dump_id)).size(14),
                            text(format!(
                                "Viewer: {}  |  Auto-expires: {}  (automatically attached when you click File Issue on GitHub)",
                                receipt.view_url, receipt.expires_at
                            ))
                            .size(12)
                            .color(self.muted_text_color()),
                        ]
                        .spacing(3)
                        .width(Length::Fill),
                        button(text("Open in Portal").size(12))
                            .style(button::primary)
                            .on_press(Message::OpenUploadedDumpUrl),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding(12)
                .width(Length::Fill)
                .style(Self::ok_badge_style),
            );
        }

        if let Some(ref zip_path) = self.last_exported_dump_path {
            report_col = report_col.push(
                text(format!(
                    "Latest exported ZIP bundle: {} (attach directly to GitHub Issues or Discord #crash-dumps)",
                    zip_path.display()
                ))
                .size(12)
                .color(self.muted_text_color()),
            );
        }

        let report_card = container(report_col)
            .padding(16)
            .width(Length::Fill)
            .style(Self::card_style);

        let dumps_dir = crash_dumps_dir(&self.data_dir);
        let mut local_col = column![
            row![
                text("Local Crash & Diagnostic Dumps")
                    .size(16)
                    .width(Length::Fill),
                button(text("Refresh").size(12))
                    .style(button::secondary)
                    .on_press(Message::RefreshLocalDumps),
                button(text("Open Folder").size(12))
                    .style(button::secondary)
                    .on_press(Message::OpenFolder(dumps_dir.clone())),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            text(dumps_dir.display().to_string())
                .size(12)
                .color(self.muted_text_color()),
        ]
        .spacing(6);

        if self.local_dumps.is_empty() {
            local_col = local_col.push(
                text("No local crash dumps or exported diagnostic bundles yet — everything has run cleanly!")
                    .size(13)
                    .color(self.muted_text_color()),
            );
        } else {
            for dump_path in &self.local_dumps {
                let name = dump_path.file_name().map_or_else(
                    || dump_path.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                );
                let size = std::fs::metadata(dump_path).map_or(0, |m| m.len());
                local_col = local_col.push(
                    text(format!("• {name}  ({})", format_bytes(size)))
                        .size(12)
                        .color(self.muted_text_color()),
                );
            }
        }

        let local_card = container(local_col)
            .padding(16)
            .width(Length::Fill)
            .style(Self::card_style);

        scrollable(
            column![community_card, report_card, local_card]
                .spacing(12)
                .padding(iced::Padding::new(0.0).right(14.0)),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }
}

fn iced_key_to_binding_name(key: &iced::keyboard::Key) -> Option<String> {
    use iced::keyboard::Key;
    use iced::keyboard::key::Named;
    match key {
        Key::Character(s) => {
            let trimmed = s.trim();
            if trimmed.len() == 1 {
                let ch = trimmed.chars().next()?;
                if ch.is_ascii_alphanumeric() {
                    return Some(ch.to_ascii_uppercase().to_string());
                }
                return match ch {
                    ',' => Some("Comma".to_owned()),
                    '.' => Some("Period".to_owned()),
                    '/' => Some("Slash".to_owned()),
                    ';' => Some("Semicolon".to_owned()),
                    '-' => Some("Minus".to_owned()),
                    '=' | '+' => Some("Plus".to_owned()),
                    _ => None,
                };
            }
            None
        }
        Key::Named(named) => match named {
            Named::ArrowUp => Some("Up".to_owned()),
            Named::ArrowDown => Some("Down".to_owned()),
            Named::ArrowLeft => Some("Left".to_owned()),
            Named::ArrowRight => Some("Right".to_owned()),
            Named::Enter => Some("Enter".to_owned()),
            Named::Space => Some("Space".to_owned()),
            Named::Tab => Some("Tab".to_owned()),
            Named::Backspace => Some("Backspace".to_owned()),
            Named::Escape => Some("Escape".to_owned()),
            Named::Shift => Some("Shift".to_owned()),
            Named::Control => Some("Ctrl".to_owned()),
            Named::Alt => Some("Alt".to_owned()),
            _ => None,
        },
        Key::Unidentified => None,
    }
}

fn short_filename(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

fn format_scale(scale: f32) -> String {
    if (scale.fract()).abs() < 0.01 {
        format!("{scale:.0}x")
    } else if ((scale * 10.0).fract()).abs() < 0.01 {
        format!("{scale:.1}x")
    } else {
        format!("{scale:.2}x")
    }
}

fn ratio_f32(num: usize, den: usize) -> f32 {
    if den == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let value = (num.min(den) as f32) / (den as f32);
    value.clamp(0.0, 1.0)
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

/// Startup configuration passed from CLI bootstrap (`app::run`) into [`run_gui`].
#[derive(Debug, Clone)]
pub struct GuiLaunchOptions {
    /// Active `SwitchEmu` user data directory (`Config.json`, saves, mods, logs).
    pub data_dir: PathBuf,
    /// Loaded persistent emulator configuration.
    pub config: EmulatorConfig,
    /// Additional `--rom-dir` paths passed on the command line.
    pub extra_rom_dirs: Vec<PathBuf>,
    /// Optional `--keys` CLI override directory.
    pub cli_keys: Option<PathBuf>,
    /// Optional `--firmware` CLI override directory.
    pub cli_firmware: Option<PathBuf>,
    /// Whether to start directly in Switch 2 Big Picture Mode (`--big-picture`).
    pub start_big_picture: bool,
    /// Arguments forwarded when relaunching after an in-place self-update.
    pub relaunch_args: Vec<String>,
    /// Session-only `--update-channel` override kept separate from `config.update_channel`
    /// so unrelated saves never overwrite `Config.json`.
    pub update_channel_override: Option<UpdateChannel>,
}

/// Launches the `iced` desktop GUI and blocks until the user closes it.
///
/// # Errors
///
/// Returns an error if the `iced` runtime fails to initialize or run.
pub fn run_gui(options: GuiLaunchOptions) -> Result<()> {
    iced::application(
        move || SwitchEmuGui::new(options.clone()),
        SwitchEmuGui::update,
        SwitchEmuGui::view,
    )
    .title("SwitchEmu")
    .subscription(SwitchEmuGui::subscription)
    .theme(SwitchEmuGui::theme)
    .window(iced::window::Settings {
        size: iced::Size::new(1280.0, 820.0),
        icon: load_app_window_icon(),
        #[cfg(target_os = "linux")]
        platform_specific: iced::window::settings::PlatformSpecific {
            application_id: String::from("SwitchEmu"),
            ..iced::window::settings::PlatformSpecific::default()
        },
        ..iced::window::Settings::default()
    })
    .run()
    .map_err(|err| anyhow::anyhow!("iced GUI error: {err}"))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    use super::{GuiLaunchOptions, GuiUpdateState, Message, RunningGameProcess, SwitchEmuGui};
    use crate::big_picture::BigPictureCommand;
    use crate::config::EmulatorConfig;
    use crate::updater::{
        AppVersion, InstallWritability, ReleaseAsset, ReleaseUpdateInfo, UpdateChannel,
    };

    fn test_gui(
        data_dir: PathBuf,
        config: EmulatorConfig,
        update_channel_override: Option<UpdateChannel>,
    ) -> SwitchEmuGui {
        SwitchEmuGui::new(GuiLaunchOptions {
            data_dir,
            config,
            extra_rom_dirs: Vec::new(),
            cli_keys: None,
            cli_firmware: None,
            start_big_picture: false,
            relaunch_args: Vec::new(),
            update_channel_override,
        })
    }

    /// An installable update whose downloads are refused before any network access.
    fn refused_update() -> ReleaseUpdateInfo {
        let asset = |name: &str| ReleaseAsset {
            name: name.to_owned(),
            download_url: format!("https://not-allowlisted.invalid/{name}"),
            size: 0,
        };
        ReleaseUpdateInfo {
            current: AppVersion::new(0, 5, 0),
            latest: AppVersion::new(0, 6, 0),
            tag_name: "v0.6.0".to_owned(),
            title: String::new(),
            release_notes: String::new(),
            html_url: String::new(),
            published_at: String::new(),
            source_label: String::new(),
            asset: Some(asset("update.zip")),
            checksums_asset: Some(asset("SHA256SUMS.txt")),
            writability: InstallWritability::Writable,
            channel: UpdateChannel::Stable,
            current_label: "v0.5.0".to_owned(),
        }
    }

    #[test]
    fn a_crashed_game_replaces_the_launched_status() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_gui_exit_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create test dir");
        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);
        let mut run = |code: i32| {
            let mut child = if cfg!(windows) {
                let mut cmd = Command::new("cmd");
                cmd.args(["/C", &format!("exit {code}")]);
                cmd
            } else {
                let mut cmd = Command::new("sh");
                cmd.args(["-c", &format!("exit {code}")]);
                cmd
            }
            .spawn()
            .expect("spawn child");
            child.wait().expect("wait for child");
            "Launched game".clone_into(&mut gui.status);
            gui.big_picture.banner = None;
            gui.running_game = Some(RunningGameProcess {
                child,
                title_id: None,
                control_file: dir.join("control.txt"),
            });
            gui.poll_running_game();
            assert!(gui.running_game.is_none());
            (gui.status.clone(), gui.big_picture.banner.clone())
        };

        assert_eq!(run(0), ("Launched game".to_owned(), None));
        let log = dir.join("logs").join("latest.log");
        let crashed = format!(
            "Game stopped unexpectedly (exit code 101). Log: {}",
            log.display()
        );
        assert_eq!(run(101), (crashed.clone(), Some(crashed)));
        #[cfg(windows)]
        assert!(run(-1_073_741_819).0.contains("exit code 0xC0000005"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn updates_are_not_installed_while_a_game_is_running() {
        let dir = std::env::temp_dir().join(format!("switchemu_gui_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create test dir");
        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);
        gui.update_state = GuiUpdateState::Available(Box::new(refused_update()));

        // Stands in for the game: both run until their input ends.
        let mut child = Command::new(if cfg!(windows) { "cmd" } else { "cat" })
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn child");
        let stdin = child.stdin.take();
        gui.running_game = Some(RunningGameProcess {
            child,
            title_id: None,
            control_file: dir.join("control.txt"),
        });

        gui.start_update_install();
        assert!(
            gui.update_install_rx.is_none(),
            "installing: {}",
            gui.status
        );
        assert!(gui.status.contains("running game"), "{}", gui.status);
        assert_eq!(gui.big_picture.banner.as_ref(), Some(&gui.status));
        // It is still on offer once the game has exited.
        assert!(matches!(gui.update_state, GuiUpdateState::Available(_)));

        drop(stdin);
        let game = gui.running_game.as_mut().expect("game is still running");
        game.child.wait().expect("wait for child");
        gui.start_update_install();
        assert!(gui.running_game.is_none());
        assert!(gui.update_install_rx.is_some(), "{}", gui.status);
        assert!(matches!(
            gui.update_state,
            GuiUpdateState::Installing { .. }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_shader_banner_counts_needs_compile_titles_and_respects_dismiss() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        use super::Message;
        use crate::emulator::LibraryEntry;
        use crate::shader_precompile::{HostShaderEnvironment, StaleReason};
        use ryujinx_graphics_gpu::shader::disk_cache::{
            CODEGEN_VERSION, FILE_FORMAT_VERSION_PACKED,
        };
        use ryujinx_hle::application::TitleMetadata;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "switchemu_gui_stale_banner_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let tid_stale = 0x0100_6a80_0016_e000;
        let tid_empty = 0x0100_0000_0002_0000;
        let shader_dir = EmulatorConfig::title_shader_cache_dir(&dir, tid_stale);
        fs::create_dir_all(&shader_dir).unwrap();

        let write_toc = |p: std::path::PathBuf, magic: &[u8; 4], fmt: u32, cg: u32, n: usize| {
            let mut buf = Vec::with_capacity(32 + n);
            buf.extend_from_slice(magic);
            buf.extend_from_slice(&fmt.to_le_bytes());
            buf.extend_from_slice(&cg.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&1000u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.resize(32 + n, 0);
            fs::write(p, buf).unwrap();
        };
        write_toc(shader_dir.join("guest.toc"), b"TOCG", 0x0001_0001, 0, 16);
        fs::write(shader_dir.join("guest.data"), b"g").unwrap();
        write_toc(
            shader_dir.join("shared.toc"),
            b"TOCS",
            FILE_FORMAT_VERSION_PACKED,
            CODEGEN_VERSION,
            24,
        );
        fs::write(shader_dir.join("shared.data"), b"s").unwrap();

        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);
        gui.games = vec![
            LibraryEntry {
                path: dir.join("smo.nsp"),
                file_size: 1024,
                meta: TitleMetadata {
                    title_id: tid_stale,
                    name: "Super Mario Odyssey".to_owned(),
                    publisher: "Nintendo".to_owned(),
                    display_version: "1.3.0".to_owned(),
                    format: "NSP",
                    icon_jpeg: None,
                },
            },
            LibraryEntry {
                path: dir.join("empty.nsp"),
                file_size: 1024,
                meta: TitleMetadata {
                    title_id: tid_empty,
                    name: "No Cache Game".to_owned(),
                    publisher: "Indie".to_owned(),
                    display_version: "1.0.0".to_owned(),
                    format: "NSP",
                    icon_jpeg: None,
                },
            },
        ];
        gui.shader_env = Some(HostShaderEnvironment {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 1,
            pipeline_cache_uuid: [7u8; 16],
            device_name: "Test GPU".to_owned(),
            gpl_supported: true,
            host_file_stem: "vulkan_nvidia".to_owned(),
            host_codegen_caps: 7,
            codegen_version: CODEGEN_VERSION,
            shader_cache_format_version: FILE_FORMAT_VERSION_PACKED,
            switchemu_version: "0.5.0".to_owned(),
        });

        gui.refresh_stale_shader_status();
        assert_eq!(gui.stale_shader_titles.len(), 1);
        assert_eq!(gui.stale_shader_titles[0].0.title_id, tid_stale);
        assert_eq!(gui.stale_shader_titles[0].1, StaleReason::MissingHostSpirv);
        assert!(gui.view_stale_shader_banner().is_some());

        let _ = gui.update(Message::DismissStaleShaderBanner);
        assert!(gui.stale_banner_dismissed);
        assert!(gui.view_stale_shader_banner().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn precompile_gui_state_handles_progress_cancel_and_summary() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        use super::{GuiPrecompileState, Message, PrecompileEvent};
        use crate::shader_precompile::{
            PrecompileBatchSummary, PrecompileProgress, TitlePrecompileOutcome,
        };

        let dir = std::env::temp_dir().join(format!(
            "switchemu_gui_precompile_state_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create test dir");
        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);

        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        gui.precompile_cancel = Some(Arc::clone(&cancel));
        gui.precompile_rx = Some(rx);

        tx.send(PrecompileEvent::Progress(PrecompileProgress {
            game_idx: 1,
            total_games: 2,
            title_id: 0x0100_6a80_0016_e000,
            title_name: "Test Game".to_owned(),
            compiled: 50,
            total_shaders: 100,
            stage_label: "Warming GPU pipelines".to_owned(),
        }))
        .unwrap();
        let _ = gui.update(Message::PollShaderPrecompile);
        assert!(matches!(
            gui.precompile_state,
            GuiPrecompileState::Running {
                cancel_requested: false,
                ..
            }
        ));
        assert!(gui.view_precompile_panel().is_some());

        // Request cancel sets atomic flag and preserves `cancel_requested`.
        let _ = gui.update(Message::CancelShaderPrecompile);
        assert!(cancel.load(Ordering::Acquire));
        assert!(matches!(
            gui.precompile_state,
            GuiPrecompileState::Running {
                cancel_requested: true,
                ..
            }
        ));

        // Delivering Done transitions to Finished summary and clears rx/cancel.
        tx.send(PrecompileEvent::Done(PrecompileBatchSummary {
            compiled: 1,
            up_to_date: 0,
            no_cache: 1,
            cancelled: 0,
            failed: 0,
            total_shaders_compiled: 100,
            elapsed_ms: 2500,
            per_title: vec![(
                0x0100_6a80_0016_e000,
                "Test Game".to_owned(),
                TitlePrecompileOutcome::Compiled {
                    shaders_compiled: 100,
                    errors: 0,
                    elapsed_ms: 2500,
                },
            )],
        }))
        .unwrap();
        let _ = gui.update(Message::PollShaderPrecompile);
        assert!(gui.precompile_rx.is_none());
        assert!(gui.precompile_cancel.is_none());
        assert!(matches!(
            gui.precompile_state,
            GuiPrecompileState::Finished(_)
        ));
        assert!(gui.view_precompile_panel().is_some());

        let _ = gui.update(Message::DismissPrecompileSummary);
        assert!(matches!(gui.precompile_state, GuiPrecompileState::Idle));
        assert!(gui.view_precompile_panel().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_update_channel_persists_config_and_resets_stale_update_state() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_gui_channel_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            update_channel: UpdateChannel::Stable,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);
        gui.update_state = GuiUpdateState::Available(Box::new(refused_update()));
        gui.update_banner_dismissed = true;
        gui.show_release_notes = true;

        // Switching Stable -> Nightly via GUI message persists Config.json and clears stale state.
        let _ = gui.update(Message::SelectUpdateChannel(UpdateChannel::Nightly));
        assert_eq!(gui.config.update_channel, UpdateChannel::Nightly);
        assert_eq!(gui.effective_update_channel(), UpdateChannel::Nightly);
        assert!(matches!(gui.update_state, GuiUpdateState::Idle));
        assert!(!gui.update_banner_dismissed);
        assert!(!gui.show_release_notes);
        let raw_cfg = std::fs::read_to_string(dir.join("Config.json")).expect("read Config.json");
        assert!(
            raw_cfg.contains("\"update_channel\": \"nightly\""),
            "expected nightly in Config.json, got: {raw_cfg}"
        );

        // Switching Nightly -> Stable via Big Picture Quick Settings also persists and resets state.
        gui.update_state = GuiUpdateState::Available(Box::new(refused_update()));
        let _ = gui.execute_big_picture_cmd(BigPictureCommand::CycleUpdateChannel);
        assert_eq!(gui.config.update_channel, UpdateChannel::Stable);
        assert_eq!(gui.effective_update_channel(), UpdateChannel::Stable);
        assert!(matches!(gui.update_state, GuiUpdateState::Idle));
        let raw_cfg_stable =
            std::fs::read_to_string(dir.join("Config.json")).expect("read Config.json");
        assert!(
            raw_cfg_stable.contains("\"update_channel\": \"stable\""),
            "expected stable in Config.json, got: {raw_cfg_stable}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shader_import_is_blocked_while_game_or_precompile_is_active() {
        use std::fs;
        use std::sync::mpsc;
        use std::time::{SystemTime, UNIX_EPOCH};

        use super::PrecompileEvent;
        use crate::shader_precompile::export_portable_shader_cache;
        use ryujinx_common::configuration::GraphicsBackend;
        use ryujinx_graphics_gpu::shader::disk_cache::{
            BinarySerializer, CODEGEN_VERSION, CompressionAlgorithm, DiskCacheHostStorage,
            FILE_FORMAT_VERSION_PACKED,
        };
        use ryujinx_graphics_gpu::shader::{GpuChannelComputeState, ShaderSpecializationState};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "switchemu_gui_import_guard_{}_{}",
            std::process::id(),
            nanos
        ));
        let src_dir = dir.join("src");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&src_dir).expect("create test dirs");

        let tid = 0x0100_6a80_0016_e000;
        let seed_cache = |root: &std::path::Path, programs: usize, ts: u64| {
            let shader_dir = EmulatorConfig::title_shader_cache_dir(root, tid);
            fs::create_dir_all(&shader_dir).unwrap();
            let mut guest_data = vec![1u8, 2, 3, 4, CompressionAlgorithm::None as u8];
            guest_data.extend_from_slice(&[0x10u8; 8]);
            fs::write(shader_dir.join("guest.data"), &guest_data).unwrap();
            let mut guest_toc = Vec::new();
            guest_toc.extend_from_slice(b"TOCG");
            guest_toc.extend_from_slice(&0x0001_0001u32.to_le_bytes());
            guest_toc.extend_from_slice(&0u32.to_le_bytes());
            guest_toc.extend_from_slice(&1u32.to_le_bytes());
            guest_toc.extend_from_slice(&0u64.to_le_bytes());
            guest_toc.extend_from_slice(&0u64.to_le_bytes());
            guest_toc.extend_from_slice(&0u32.to_le_bytes());
            guest_toc.extend_from_slice(&8u32.to_le_bytes());
            guest_toc.extend_from_slice(&4u32.to_le_bytes());
            guest_toc.extend_from_slice(&0u32.to_le_bytes());
            fs::write(shader_dir.join("guest.toc"), &guest_toc).unwrap();

            let mut raw_section = Vec::new();
            {
                let mut w = BinarySerializer::new_writer(&mut raw_section);
                w.write_pod(&0u32).unwrap();
                w.write_pod(&0i32).unwrap();
                ShaderSpecializationState::new_compute(&GpuChannelComputeState::default())
                    .write(&mut w)
                    .unwrap();
            }
            let mut shared_data = vec![CompressionAlgorithm::None as u8];
            shared_data.extend_from_slice(&raw_section);
            fs::write(shader_dir.join("shared.data"), &shared_data).unwrap();

            let mut shared_toc = Vec::new();
            shared_toc.extend_from_slice(b"TOCS");
            shared_toc.extend_from_slice(&FILE_FORMAT_VERSION_PACKED.to_le_bytes());
            shared_toc.extend_from_slice(&CODEGEN_VERSION.to_le_bytes());
            shared_toc.extend_from_slice(&0u32.to_le_bytes());
            shared_toc.extend_from_slice(&ts.to_le_bytes());
            shared_toc.extend_from_slice(&0u64.to_le_bytes());
            for _ in 0..programs {
                shared_toc.extend_from_slice(&0u64.to_le_bytes());
            }
            fs::write(shader_dir.join("shared.toc"), &shared_toc).unwrap();
            shader_dir
        };

        // Export a valid 5-shader portable archive; destination currently has 1 shader.
        seed_cache(&src_dir, 5, 2222);
        let zip_path = dir.join("portable.zip");
        export_portable_shader_cache(&src_dir, tid, Some("Test"), &zip_path).expect("export zip");
        let live_dir = seed_cache(&dir, 1, 1111);

        // Use OpenGL backend in this test so successful import doesn't spawn a Vulkan thread.
        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            graphics_backend: GraphicsBackend::OpenGl,
            ..EmulatorConfig::default()
        };
        let mut gui = test_gui(dir.clone(), config, None);

        // 1. Active running game blocks import without modifying files on disk.
        let mut child = Command::new(if cfg!(windows) { "cmd" } else { "cat" })
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn child");
        let stdin = child.stdin.take();
        gui.running_game = Some(RunningGameProcess {
            child,
            title_id: Some(tid),
            control_file: dir.join("control.txt"),
        });

        assert!(!gui.import_title_shader_cache_from_path(tid, &zip_path));
        assert!(gui.status.contains("running game"), "{}", gui.status);
        let unchanged = DiskCacheHostStorage::inspect_headers_for_host_stem(&live_dir, None);
        assert_eq!(unchanged.shared_program_count, 1);

        drop(stdin);
        gui.running_game
            .as_mut()
            .expect("child")
            .child
            .wait()
            .expect("wait");

        // 2. Active shader pre-compile blocks import without modifying files on disk.
        let (_tx, rx) = mpsc::channel::<PrecompileEvent>();
        gui.precompile_rx = Some(rx);
        assert!(!gui.import_title_shader_cache_from_path(tid, &zip_path));
        assert!(gui.status.contains("pre-compile"), "{}", gui.status);
        let unchanged2 = DiskCacheHostStorage::inspect_headers_for_host_stem(&live_dir, None);
        assert_eq!(unchanged2.shared_program_count, 1);

        // 3. Once idle, import succeeds and updates the live cache to 5 shaders.
        gui.precompile_rx = None;
        assert!(gui.import_title_shader_cache_from_path(tid, &zip_path));
        let updated = DiskCacheHostStorage::inspect_headers_for_host_stem(&live_dir, None);
        assert_eq!(updated.shared_program_count, 5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_update_channel_override_is_not_persisted_on_unrelated_config_saves() {
        let dir = std::env::temp_dir().join(format!(
            "switchemu_gui_channel_override_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        let config = EmulatorConfig {
            game_dirs: Vec::new(),
            check_updates_on_startup: false,
            update_channel: UpdateChannel::Stable,
            dark_theme: true,
            ..EmulatorConfig::default()
        };
        config.save(&dir).expect("save initial stable config");

        let mut gui = test_gui(dir.clone(), config, Some(UpdateChannel::Nightly));
        assert_eq!(gui.config.update_channel, UpdateChannel::Stable);
        assert_eq!(gui.effective_update_channel(), UpdateChannel::Nightly);
        assert_eq!(
            gui.big_picture_update_info().channel,
            UpdateChannel::Nightly
        );
        assert!(gui.update_status_readout().contains("[Nightly]"));

        // An unrelated GUI save (ToggleTheme) must preserve Config.json's persisted Stable channel.
        let _ = gui.update(Message::ToggleTheme);
        assert!(!gui.config.dark_theme);
        assert_eq!(gui.config.update_channel, UpdateChannel::Stable);
        assert_eq!(gui.effective_update_channel(), UpdateChannel::Nightly);
        let raw_after_theme =
            std::fs::read_to_string(dir.join("Config.json")).expect("read Config.json");
        assert!(
            raw_after_theme.contains("\"dark_theme\": false"),
            "ToggleTheme should have saved Config.json: {raw_after_theme}"
        );
        assert!(
            raw_after_theme.contains("\"update_channel\": \"stable\""),
            "unrelated save overwrote persisted update_channel: {raw_after_theme}"
        );

        // Explicitly choosing a channel clears the session override and persists the selection.
        let _ = gui.update(Message::SelectUpdateChannel(UpdateChannel::Nightly));
        assert_eq!(gui.update_channel_override, None);
        assert_eq!(gui.config.update_channel, UpdateChannel::Nightly);
        let raw_after_explicit =
            std::fs::read_to_string(dir.join("Config.json")).expect("read Config.json");
        assert!(
            raw_after_explicit.contains("\"update_channel\": \"nightly\""),
            "explicit selection should persist nightly: {raw_after_explicit}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
