// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Controller-first Nintendo Switch 2-inspired "Big Picture Mode" UI shell.
//!
//! Provides a 10-foot couch/handheld interface built on `iced` 0.14 with:
//! - Authentic Switch 2 Dark & Light HOME styling (rounded tile carousel with
//!   electric cyan / coral-red active focus ring, floating title headline,
//!   circular Switch 2 bottom dock, and Nintendo-style button legend).
//! - Full gamepad navigation via `GilrsGamepadDriver` (edge-detected D-Pad,
//!   analog stick repeat, A/B/X/Y/L/R/+/-/Guide) and full keyboard control.
//! - Controller-navigable Game Options, Quick Settings, and Controllers
//!   overlays without requiring a mouse.

#![deny(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use iced::widget::{button, column, container, image, row, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use ryujinx_input::{GamepadButtonInputId, GamepadDriver, StickInputId};

use crate::compat_report::ConsoleFamily;
use crate::config::EmulatorConfig;
use crate::emulator::LibraryEntry;
use crate::updater::{UpdateChannel, current_build_info};

/// Number of game cards visible simultaneously in the horizontal Switch 2 carousel.
const VISIBLE_CARDS: usize = 5;

/// Library filter tabs accessible from the Switch 2 bottom dock or `L`/`R`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BigPictureFilter {
    /// All discovered Switch 1 + Switch 2 + homebrew software.
    All,
    /// Switch 2 (`Ounce` / `.nup` / `0400...`) titles only.
    Switch2,
    /// Original Switch 1 (`NSP` / `XCI` / `NSZ` / `NRO`) titles only.
    Switch1,
    /// User-favorited titles only.
    Favorites,
}

impl BigPictureFilter {
    /// Display headline label for the top bar.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All Software",
            Self::Switch2 => "Switch 2",
            Self::Switch1 => "Switch 1",
            Self::Favorites => "Favorites",
        }
    }

    /// Cycles to the next filter (`R` bumper).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::All => Self::Switch2,
            Self::Switch2 => Self::Switch1,
            Self::Switch1 => Self::Favorites,
            Self::Favorites => Self::All,
        }
    }

    /// Cycles to the previous filter (`L` bumper).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::All => Self::Favorites,
            Self::Switch2 => Self::All,
            Self::Switch1 => Self::Switch2,
            Self::Favorites => Self::Switch1,
        }
    }

    /// Returns `true` if `entry` matches this filter.
    #[must_use]
    pub fn matches(self, entry: &LibraryEntry, favorites: &[String]) -> bool {
        let family = ConsoleFamily::detect(entry.meta.title_id, entry.meta.format);
        match self {
            Self::All => true,
            Self::Switch2 => family == ConsoleFamily::Switch2,
            Self::Switch1 => family == ConsoleFamily::Switch1,
            Self::Favorites => {
                let tid = format!("{:016x}", entry.meta.title_id);
                favorites.contains(&tid)
            }
        }
    }
}

/// Items in the circular Switch 2 bottom dock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockItem {
    /// Show all software.
    All,
    /// Filter to Switch 2 titles.
    Switch2,
    /// Filter to Switch 1 titles.
    Switch1,
    /// Filter to favorite titles.
    Favorites,
    /// Open the `SwitchEmu` Compatibility Database portal in the browser.
    CompatDb,
    /// Submit a privacy-sanitized compatibility report for the focused title.
    Report,
    /// Open Bug Report & Crash / App Dump center for the focused title.
    BugReport,
    /// Open the official `SwitchEmu` Discord community in the browser.
    Discord,
    /// Open the `SwitchEmu` GitHub repository in the browser to star it.
    StarGitHub,
    /// Open Quick Settings overlay.
    Settings,
    /// Open Controllers overlay.
    Controllers,
    /// Return to Desktop Mode.
    DesktopMode,
    /// Refresh library scan.
    Refresh,
}

impl DockItem {
    /// Ordered dock icons from left to right.
    pub const ALL: &'static [Self] = &[
        Self::All,
        Self::Switch2,
        Self::Switch1,
        Self::Favorites,
        Self::CompatDb,
        Self::Report,
        Self::BugReport,
        Self::Discord,
        Self::StarGitHub,
        Self::Settings,
        Self::Controllers,
        Self::Refresh,
        Self::DesktopMode,
    ];

    /// Short circular icon glyph text.
    #[must_use]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::All => "ALL",
            Self::Switch2 => "S2",
            Self::Switch1 => "S1",
            Self::Favorites => "FAV",
            Self::CompatDb => "DB",
            Self::Report => "RPT",
            Self::BugReport => "BUG",
            Self::Discord => "DSC",
            Self::StarGitHub => "STR",
            Self::Settings => "SET",
            Self::Controllers => "PAD",
            Self::Refresh => "UPD",
            Self::DesktopMode => "WIN",
        }
    }

    /// Full caption shown below the dock when focused.
    #[must_use]
    pub const fn caption(self) -> &'static str {
        match self {
            Self::All => "All Software",
            Self::Switch2 => "Switch 2 Library",
            Self::Switch1 => "Switch 1 Library",
            Self::Favorites => "Favorites",
            Self::CompatDb => "Compatibility Database",
            Self::Report => "Submit Compat Report",
            Self::BugReport => "Bug Report & Crash Dump",
            Self::Discord => "Discord Community",
            Self::StarGitHub => "Star on GitHub",
            Self::Settings => "Quick Settings",
            Self::Controllers => "Controllers",
            Self::Refresh => "Rescan Library",
            Self::DesktopMode => "Desktop Mode",
        }
    }

    /// Accent color for the circular Switch 2 dock badge.
    #[must_use]
    pub const fn accent(self) -> Color {
        match self {
            Self::All | Self::Refresh => Color::from_rgb(0.0, 0.76, 0.89),
            Self::Switch2 => Color::from_rgb(1.0, 0.27, 0.33),
            Self::Switch1 => Color::from_rgb(0.90, 0.14, 0.22),
            Self::Favorites => Color::from_rgb(0.98, 0.75, 0.14),
            Self::CompatDb => Color::from_rgb(0.18, 0.80, 0.56),
            Self::Report => Color::from_rgb(0.42, 0.56, 0.98),
            Self::BugReport => Color::from_rgb(0.98, 0.45, 0.24),
            Self::Discord => Color::from_rgb(0.35, 0.40, 0.95),
            Self::StarGitHub => Color::from_rgb(0.95, 0.76, 0.19),
            Self::Settings => Color::from_rgb(0.62, 0.68, 0.78),
            Self::Controllers => Color::from_rgb(0.68, 0.44, 0.98),
            Self::DesktopMode => Color::from_rgb(0.32, 0.82, 0.92),
        }
    }
}

/// Active focus zone on the Switch 2 HOME screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusZone {
    /// Horizontal hero game card carousel.
    Carousel,
    /// Circular Switch 2 bottom dock.
    Dock,
}

/// Controller-navigable modal overlay inside Big Picture Mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BigPictureOverlay {
    /// No overlay; main HOME carousel and dock are active.
    None,
    /// Per-title Game Options (`+` or `X` button).
    GameOptions,
    /// Per-title Switch 2 & Switch 1 Atmosphère Cheats overlay.
    Cheats,
    /// Quick Settings overlay (`Y` button or Dock -> Settings).
    QuickSettings,
    /// Connected controllers status overlay (Dock -> Controllers).
    Controllers,
}

/// Logical controller / keyboard navigation actions consumed by [`BigPictureState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavAction {
    /// Move focus left.
    Left,
    /// Move focus right.
    Right,
    /// Move focus up.
    Up,
    /// Move focus down.
    Down,
    /// Confirm (`A` / `Enter` / `Space`).
    Confirm,
    /// Back / close overlay (`B` / `Escape` / `Backspace`).
    Back,
    /// Open Game Options (`X` / `+`).
    Options,
    /// Open Quick Settings (`Y`).
    QuickSettings,
    /// Previous library filter (`L`).
    PrevFilter,
    /// Next library filter (`R`).
    NextFilter,
    /// Toggle between Big Picture Mode and Desktop Mode (`F11` / `Guide`).
    ToggleDesktop,
}

/// High-level commands emitted by [`BigPictureState`] for the parent GUI shell
/// to execute (launching ROMs, persisting config, verifying SHA-256, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BigPictureCommand {
    /// Launch the specified ROM path.
    LaunchRom(PathBuf),
    /// Toggle favorite status for the lowercase 16-hex Title ID.
    ToggleFavorite(String),
    /// Run ROM container & SHA-256 integrity verification on library index `usize`.
    VerifyRom(usize),
    /// Open the pre-filled Compatibility Report submission URL for library index `usize`.
    SubmitCompatReport(usize),
    /// Export a privacy-sanitized JSON report for library index `usize`.
    ExportCompatReport(usize),
    /// Open the `SwitchEmu` Compatibility Database portal homepage.
    OpenCompatDb,
    /// Open the Bug Report & Crash Dump center (optionally pre-selecting library index `Option<usize>`).
    OpenBugReport(Option<usize>),
    /// Open the official `SwitchEmu` Discord community invite URL in the browser.
    OpenDiscordCommunity,
    /// Open the `SwitchEmu` GitHub repository URL in the browser.
    OpenGitHubStar,
    /// Switch to Desktop Properties tab for library index `usize`.
    ManageTitleDesktop(usize),
    /// Pre-compile Vulkan shaders offline for library index `usize`.
    PrecompileTitleShaders(usize),
    /// Pre-compile Vulkan shaders offline for the entire library.
    PrecompileAllShaders,
    /// Toggle a named Atmosphère cheat for `(tid_hex, cheat_name)`.
    ToggleCheat(String, String),
    /// Import a Switch 2 / Switch 1 cheat `.zip` archive (optionally scoped to a title ID).
    ImportCheatArchive(Option<u64>),
    /// Download and install the official `SwitchEmu` Switch 2 + Switch 1 Cheat Archive.
    DownloadCheatArchive,
    /// Toggle Docked vs Handheld console mode.
    ToggleDocked,
    /// Cycle Vulkan / OpenGL backend.
    CycleBackend,
    /// Cycle `VSync` mode (`Switch` -> `Unbounded` -> `Custom`).
    CycleVsync,
    /// Cycle internal resolution scale preset.
    CycleResScale,
    /// Toggle automatic Native 4K (`3840x2160`) resolution scaling.
    ToggleTarget4k,
    /// Toggle automatic hardware profile & dynamic performance scaling.
    ToggleAutoPerfTune,
    /// Toggle Switch 2 Joy-Con 2 Optical Mouse Mode (`F12`).
    ToggleJoycon2Mouse,
    /// Toggle Dark / Light Switch 2 theme.
    ToggleTheme,
    /// Check for updates, install an available verified update, or open the release page.
    UpdateAction,
    /// Toggle automatic startup update checks (`check_updates_on_startup`).
    ToggleAutoCheckUpdates,
    /// Toggle update release channel between `Stable` and `Nightly` (`update_channel`).
    CycleUpdateChannel,
    /// Rescan configured game library directories.
    RefreshLibrary,
    /// Refresh connected host gamepads.
    RefreshGamepads,
    /// Exit Big Picture Mode back into Desktop Mode.
    ExitToDesktop,
}

/// Number of selectable rows inside the Game Options overlay.
const GAME_OPTIONS_COUNT: usize = 10;
/// Number of selectable rows inside the Quick Settings overlay.
const QUICK_SETTINGS_COUNT: usize = 14;

/// Live update status summary displayed inside Big Picture Mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigPictureUpdateInfo {
    /// Effective update release channel for this session (`Stable` or `Nightly`).
    pub channel: UpdateChannel,
    /// Concise status indicator (`"Up to date"`, `"Checking..."`, `"Update v0.6.0 available!"`, `"Installing..."`).
    pub status_indicator: String,
    /// Controller-navigable row label in Quick Settings (`"Check for Updates"`, `"Install Update vX.Y.Z & Restart"`, or `"Open Release Page"`).
    pub action_label: String,
    /// Optional short badge displayed in the Switch 2 HOME top status bar when an update is ready or installing.
    pub top_badge: Option<String>,
}

impl Default for BigPictureUpdateInfo {
    fn default() -> Self {
        Self {
            channel: UpdateChannel::Stable,
            status_indicator: "Up to date".to_owned(),
            action_label: "Check for Updates".to_owned(),
            top_badge: None,
        }
    }
}

/// Interactive state machine for Switch 2 Big Picture Mode.
#[derive(Debug, Clone)]
pub struct BigPictureState {
    /// Active library filter.
    pub filter: BigPictureFilter,
    /// Active HOME focus zone (carousel vs circular dock).
    pub zone: FocusZone,
    /// Focused index inside the filtered game slice.
    pub selected_card: usize,
    /// Focused index inside [`DockItem::ALL`].
    pub selected_dock: usize,
    /// Active modal overlay.
    pub overlay: BigPictureOverlay,
    /// Highlighted menu row inside the active modal overlay.
    pub overlay_index: usize,
    /// Discovered regular cheat names for the focused title when [`BigPictureOverlay::Cheats`] is open.
    pub overlay_cheats: Vec<String>,
    /// Optional inline banner message displayed inside Big Picture Mode.
    pub banner: Option<String>,
}

impl Default for BigPictureState {
    fn default() -> Self {
        Self {
            filter: BigPictureFilter::All,
            zone: FocusZone::Carousel,
            selected_card: 0,
            selected_dock: 0,
            overlay: BigPictureOverlay::None,
            overlay_index: 0,
            overlay_cheats: Vec::new(),
            banner: None,
        }
    }
}

impl BigPictureState {
    /// Returns library indices matching the active [`Self::filter`], favorites
    /// first and then alphabetical.
    #[must_use]
    pub fn filtered_indices(&self, games: &[LibraryEntry], favorites: &[String]) -> Vec<usize> {
        let mut out: Vec<usize> = games
            .iter()
            .enumerate()
            .filter(|(_, entry)| self.filter.matches(entry, favorites))
            .map(|(idx, _)| idx)
            .collect();
        out.sort_by_key(|&idx| {
            let tid = format!("{:016x}", games[idx].meta.title_id);
            let is_fav = favorites.contains(&tid);
            (!is_fav, games[idx].meta.name.to_ascii_lowercase())
        });
        out
    }

    /// Clamps [`Self::selected_card`] into the current filtered game list.
    pub const fn clamp_selection(&mut self, filtered_len: usize) {
        if filtered_len == 0 {
            self.selected_card = 0;
        } else if self.selected_card >= filtered_len {
            self.selected_card = filtered_len - 1;
        }
    }

    /// Applies one logical controller/keyboard navigation action and returns an
    /// optional side-effect [`BigPictureCommand`] for the shell to execute.
    #[allow(clippy::too_many_lines)]
    pub fn handle_nav(
        &mut self,
        action: NavAction,
        games: &[LibraryEntry],
        favorites: &[String],
    ) -> Option<BigPictureCommand> {
        let filtered = self.filtered_indices(games, favorites);
        self.clamp_selection(filtered.len());

        if action == NavAction::ToggleDesktop {
            self.overlay = BigPictureOverlay::None;
            return Some(BigPictureCommand::ExitToDesktop);
        }

        // Modal overlay navigation first.
        match self.overlay {
            BigPictureOverlay::GameOptions => {
                return self.handle_game_options_nav(action, &filtered, games);
            }
            BigPictureOverlay::Cheats => {
                return self.handle_cheats_nav(action, &filtered, games);
            }
            BigPictureOverlay::QuickSettings => {
                return self.handle_quick_settings_nav(action);
            }
            BigPictureOverlay::Controllers => {
                return match action {
                    NavAction::Back => {
                        self.overlay = BigPictureOverlay::None;
                        None
                    }
                    NavAction::Confirm => Some(BigPictureCommand::RefreshGamepads),
                    _ => None,
                };
            }
            BigPictureOverlay::None => {}
        }

        // Main Switch 2 HOME screen navigation.
        match action {
            NavAction::PrevFilter => {
                self.filter = self.filter.prev();
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                self.sync_dock_to_filter();
                None
            }
            NavAction::NextFilter => {
                self.filter = self.filter.next();
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                self.sync_dock_to_filter();
                None
            }
            NavAction::QuickSettings => {
                self.overlay = BigPictureOverlay::QuickSettings;
                self.overlay_index = 0;
                None
            }
            NavAction::Options => {
                if !filtered.is_empty() {
                    self.overlay = BigPictureOverlay::GameOptions;
                    self.overlay_index = 0;
                }
                None
            }
            NavAction::Back => {
                if self.zone == FocusZone::Dock {
                    self.zone = FocusZone::Carousel;
                    None
                } else {
                    Some(BigPictureCommand::ExitToDesktop)
                }
            }
            NavAction::Up => {
                self.zone = FocusZone::Carousel;
                None
            }
            NavAction::Down => {
                self.zone = FocusZone::Dock;
                None
            }
            NavAction::Left => {
                match self.zone {
                    FocusZone::Carousel => {
                        if !filtered.is_empty() {
                            self.selected_card = if self.selected_card == 0 {
                                filtered.len() - 1
                            } else {
                                self.selected_card - 1
                            };
                        }
                    }
                    FocusZone::Dock => {
                        self.selected_dock = if self.selected_dock == 0 {
                            DockItem::ALL.len() - 1
                        } else {
                            self.selected_dock - 1
                        };
                    }
                }
                None
            }
            NavAction::Right => {
                match self.zone {
                    FocusZone::Carousel => {
                        if !filtered.is_empty() {
                            self.selected_card = (self.selected_card + 1) % filtered.len();
                        }
                    }
                    FocusZone::Dock => {
                        self.selected_dock = (self.selected_dock + 1) % DockItem::ALL.len();
                    }
                }
                None
            }
            NavAction::Confirm => match self.zone {
                FocusZone::Carousel => filtered
                    .get(self.selected_card)
                    .and_then(|&idx| games.get(idx))
                    .map(|entry| BigPictureCommand::LaunchRom(entry.path.clone())),
                FocusZone::Dock => {
                    let item = DockItem::ALL
                        .get(self.selected_dock)
                        .copied()
                        .unwrap_or(DockItem::All);
                    self.activate_dock_item(item, &filtered)
                }
            },
            NavAction::ToggleDesktop => None,
        }
    }

    /// Activates a circular dock item (from controller `A` or mouse click).
    pub fn activate_dock_item(
        &mut self,
        item: DockItem,
        filtered: &[usize],
    ) -> Option<BigPictureCommand> {
        if let Some(pos) = DockItem::ALL.iter().position(|&d| d == item) {
            self.selected_dock = pos;
        }
        match item {
            DockItem::All => {
                self.filter = BigPictureFilter::All;
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                None
            }
            DockItem::Switch2 => {
                self.filter = BigPictureFilter::Switch2;
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                None
            }
            DockItem::Switch1 => {
                self.filter = BigPictureFilter::Switch1;
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                None
            }
            DockItem::Favorites => {
                self.filter = BigPictureFilter::Favorites;
                self.selected_card = 0;
                self.zone = FocusZone::Carousel;
                None
            }
            DockItem::CompatDb => Some(BigPictureCommand::OpenCompatDb),
            DockItem::Report => filtered
                .get(self.selected_card)
                .copied()
                .map(BigPictureCommand::SubmitCompatReport)
                .or(Some(BigPictureCommand::OpenCompatDb)),
            DockItem::BugReport => Some(BigPictureCommand::OpenBugReport(
                filtered.get(self.selected_card).copied(),
            )),
            DockItem::Discord => Some(BigPictureCommand::OpenDiscordCommunity),
            DockItem::StarGitHub => Some(BigPictureCommand::OpenGitHubStar),
            DockItem::Settings => {
                self.overlay = BigPictureOverlay::QuickSettings;
                self.overlay_index = 0;
                None
            }
            DockItem::Controllers => {
                self.overlay = BigPictureOverlay::Controllers;
                self.overlay_index = 0;
                None
            }
            DockItem::Refresh => Some(BigPictureCommand::RefreshLibrary),
            DockItem::DesktopMode => Some(BigPictureCommand::ExitToDesktop),
        }
    }

    /// Handles a mouse click on card position `card_pos` inside `filtered`.
    /// Clicking an unfocused card smoothly focuses it; clicking the already
    /// focused card launches it.
    pub fn click_card(
        &mut self,
        card_pos: usize,
        filtered: &[usize],
        games: &[LibraryEntry],
    ) -> Option<BigPictureCommand> {
        self.zone = FocusZone::Carousel;
        self.overlay = BigPictureOverlay::None;
        if self.selected_card == card_pos {
            filtered
                .get(card_pos)
                .and_then(|&idx| games.get(idx))
                .map(|entry| BigPictureCommand::LaunchRom(entry.path.clone()))
        } else if card_pos < filtered.len() {
            self.selected_card = card_pos;
            None
        } else {
            None
        }
    }

    const fn sync_dock_to_filter(&mut self) {
        self.selected_dock = match self.filter {
            BigPictureFilter::All => 0,
            BigPictureFilter::Switch2 => 1,
            BigPictureFilter::Switch1 => 2,
            BigPictureFilter::Favorites => 3,
        };
    }

    fn handle_game_options_nav(
        &mut self,
        action: NavAction,
        filtered: &[usize],
        games: &[LibraryEntry],
    ) -> Option<BigPictureCommand> {
        match action {
            NavAction::Up => {
                self.overlay_index = if self.overlay_index == 0 {
                    GAME_OPTIONS_COUNT - 1
                } else {
                    self.overlay_index - 1
                };
                None
            }
            NavAction::Down => {
                self.overlay_index = (self.overlay_index + 1) % GAME_OPTIONS_COUNT;
                None
            }
            NavAction::Back | NavAction::Options => {
                self.overlay = BigPictureOverlay::None;
                None
            }
            NavAction::Confirm => {
                let Some(&game_idx) = filtered.get(self.selected_card) else {
                    self.overlay = BigPictureOverlay::None;
                    return None;
                };
                let entry = games.get(game_idx)?;
                let tid_hex = format!("{:016x}", entry.meta.title_id);
                match self.overlay_index {
                    0 => {
                        self.overlay = BigPictureOverlay::None;
                        Some(BigPictureCommand::LaunchRom(entry.path.clone()))
                    }
                    1 => Some(BigPictureCommand::ToggleFavorite(tid_hex)),
                    2 => Some(BigPictureCommand::VerifyRom(game_idx)),
                    3 => {
                        self.overlay = BigPictureOverlay::Cheats;
                        self.overlay_index = 0;
                        None
                    }
                    4 => Some(BigPictureCommand::SubmitCompatReport(game_idx)),
                    5 => Some(BigPictureCommand::ExportCompatReport(game_idx)),
                    6 => {
                        self.overlay = BigPictureOverlay::None;
                        Some(BigPictureCommand::OpenBugReport(Some(game_idx)))
                    }
                    7 => {
                        self.overlay = BigPictureOverlay::None;
                        Some(BigPictureCommand::ManageTitleDesktop(game_idx))
                    }
                    8 => {
                        self.overlay = BigPictureOverlay::None;
                        Some(BigPictureCommand::PrecompileTitleShaders(game_idx))
                    }
                    _ => {
                        self.overlay = BigPictureOverlay::None;
                        None
                    }
                }
            }
            _ => None,
        }
    }

    fn handle_cheats_nav(
        &mut self,
        action: NavAction,
        filtered: &[usize],
        games: &[LibraryEntry],
    ) -> Option<BigPictureCommand> {
        let total_rows = self.overlay_cheats.len() + 3; // cheats + Download + Import + Back
        match action {
            NavAction::Up => {
                self.overlay_index = if self.overlay_index == 0 {
                    total_rows.saturating_sub(1)
                } else {
                    self.overlay_index - 1
                };
                None
            }
            NavAction::Down => {
                self.overlay_index = (self.overlay_index + 1) % total_rows.max(1);
                None
            }
            NavAction::Back => {
                self.overlay = BigPictureOverlay::GameOptions;
                self.overlay_index = 3;
                None
            }
            NavAction::Confirm | NavAction::Left | NavAction::Right => {
                let entry = filtered
                    .get(self.selected_card)
                    .and_then(|&idx| games.get(idx))?;
                let tid_hex = format!("{:016x}", entry.meta.title_id);
                let n = self.overlay_cheats.len();
                if self.overlay_index < n {
                    let name = self.overlay_cheats[self.overlay_index].clone();
                    Some(BigPictureCommand::ToggleCheat(tid_hex, name))
                } else if self.overlay_index == n {
                    Some(BigPictureCommand::DownloadCheatArchive)
                } else if self.overlay_index == n + 1 {
                    Some(BigPictureCommand::ImportCheatArchive(Some(
                        entry.meta.title_id,
                    )))
                } else {
                    self.overlay = BigPictureOverlay::GameOptions;
                    self.overlay_index = 3;
                    None
                }
            }
            _ => None,
        }
    }

    const fn handle_quick_settings_nav(&mut self, action: NavAction) -> Option<BigPictureCommand> {
        match action {
            NavAction::Up => {
                self.overlay_index = if self.overlay_index == 0 {
                    QUICK_SETTINGS_COUNT - 1
                } else {
                    self.overlay_index - 1
                };
                None
            }
            NavAction::Down => {
                self.overlay_index = (self.overlay_index + 1) % QUICK_SETTINGS_COUNT;
                None
            }
            NavAction::Back | NavAction::QuickSettings => {
                self.overlay = BigPictureOverlay::None;
                None
            }
            NavAction::Confirm | NavAction::Left | NavAction::Right => match self.overlay_index {
                0 => Some(BigPictureCommand::ToggleDocked),
                1 => Some(BigPictureCommand::CycleBackend),
                2 => Some(BigPictureCommand::CycleVsync),
                3 => Some(BigPictureCommand::CycleResScale),
                4 => Some(BigPictureCommand::ToggleTarget4k),
                5 => Some(BigPictureCommand::ToggleAutoPerfTune),
                6 => Some(BigPictureCommand::ToggleJoycon2Mouse),
                7 => Some(BigPictureCommand::ToggleTheme),
                8 => Some(BigPictureCommand::UpdateAction),
                9 => Some(BigPictureCommand::ToggleAutoCheckUpdates),
                10 => Some(BigPictureCommand::CycleUpdateChannel),
                11 => Some(BigPictureCommand::RefreshLibrary),
                12 => {
                    self.overlay = BigPictureOverlay::None;
                    Some(BigPictureCommand::PrecompileAllShaders)
                }
                _ => {
                    self.overlay = BigPictureOverlay::None;
                    None
                }
            },
            _ => None,
        }
    }
}

/// Edge-detecting and stick-repeating gamepad navigator for Big Picture Mode.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct GamepadNavigator {
    prev_up: bool,
    prev_down: bool,
    prev_left: bool,
    prev_right: bool,
    prev_a: bool,
    prev_b: bool,
    prev_x: bool,
    prev_y: bool,
    prev_l: bool,
    prev_r: bool,
    prev_plus: bool,
    prev_guide: bool,
    last_dir_repeat: Option<Instant>,
}

impl GamepadNavigator {
    /// Polls all connected host gamepads from `driver` and returns any newly
    /// triggered [`NavAction`]s (edge-triggered buttons + smooth directional repeat).
    pub fn poll(&mut self, driver: &dyn GamepadDriver) -> Vec<NavAction> {
        let mut up = false;
        let mut down = false;
        let mut left = false;
        let mut right = false;
        let mut btn_a = false;
        let mut btn_b = false;
        let mut btn_x = false;
        let mut btn_y = false;
        let mut btn_l = false;
        let mut btn_r = false;
        let mut plus = false;
        let mut guide = false;

        for id in driver.gamepad_ids() {
            let Some(pad) = driver.gamepad(&id) else {
                continue;
            };
            let (lx, ly) = pad.stick(StickInputId::Left);
            up |= pad.is_pressed(GamepadButtonInputId::DpadUp) || ly > 0.55;
            down |= pad.is_pressed(GamepadButtonInputId::DpadDown) || ly < -0.55;
            left |= pad.is_pressed(GamepadButtonInputId::DpadLeft) || lx < -0.55;
            right |= pad.is_pressed(GamepadButtonInputId::DpadRight) || lx > 0.55;
            // Support both Switch (A = East) and Xbox (A = South) confirm intuition cleanly.
            btn_a |= pad.is_pressed(GamepadButtonInputId::A);
            btn_b |= pad.is_pressed(GamepadButtonInputId::B);
            btn_x |= pad.is_pressed(GamepadButtonInputId::X);
            btn_y |= pad.is_pressed(GamepadButtonInputId::Y);
            btn_l |= pad.is_pressed(GamepadButtonInputId::LeftShoulder);
            btn_r |= pad.is_pressed(GamepadButtonInputId::RightShoulder);
            plus |= pad.is_pressed(GamepadButtonInputId::Plus);
            guide |= pad.is_pressed(GamepadButtonInputId::Guide)
                || pad.is_pressed(GamepadButtonInputId::Minus);
        }

        let now = Instant::now();
        let repeat_ready = self
            .last_dir_repeat
            .is_none_or(|prev| now.duration_since(prev).as_millis() >= 180);

        let mut actions = Vec::new();
        let mut push_dir = |held: bool, prev: bool, act: NavAction| {
            if held && (!prev || repeat_ready) {
                actions.push(act);
                self.last_dir_repeat = Some(now);
            }
        };
        push_dir(left, self.prev_left, NavAction::Left);
        push_dir(right, self.prev_right, NavAction::Right);
        push_dir(up, self.prev_up, NavAction::Up);
        push_dir(down, self.prev_down, NavAction::Down);
        if !left && !right && !up && !down {
            self.last_dir_repeat = None;
        }

        if btn_a && !self.prev_a {
            actions.push(NavAction::Confirm);
        }
        if btn_b && !self.prev_b {
            actions.push(NavAction::Back);
        }
        if (btn_x && !self.prev_x) || (plus && !self.prev_plus) {
            actions.push(NavAction::Options);
        }
        if btn_y && !self.prev_y {
            actions.push(NavAction::QuickSettings);
        }
        if btn_l && !self.prev_l {
            actions.push(NavAction::PrevFilter);
        }
        if btn_r && !self.prev_r {
            actions.push(NavAction::NextFilter);
        }
        if guide && !self.prev_guide {
            actions.push(NavAction::ToggleDesktop);
        }

        self.prev_up = up;
        self.prev_down = down;
        self.prev_left = left;
        self.prev_right = right;
        self.prev_a = btn_a;
        self.prev_b = btn_b;
        self.prev_x = btn_x;
        self.prev_y = btn_y;
        self.prev_l = btn_l;
        self.prev_r = btn_r;
        self.prev_plus = plus;
        self.prev_guide = guide;
        actions
    }
}

/// Maps an `iced` keyboard key press event to a Big Picture [`NavAction`].
#[must_use]
pub fn map_iced_key_to_nav(key: &iced::keyboard::Key) -> Option<NavAction> {
    use iced::keyboard::Key;
    use iced::keyboard::key::Named;
    match key {
        Key::Named(named) => match named {
            Named::ArrowLeft => Some(NavAction::Left),
            Named::ArrowRight => Some(NavAction::Right),
            Named::ArrowUp => Some(NavAction::Up),
            Named::ArrowDown => Some(NavAction::Down),
            Named::Enter | Named::Space => Some(NavAction::Confirm),
            Named::Escape | Named::Backspace => Some(NavAction::Back),
            Named::Tab => Some(NavAction::NextFilter),
            Named::F11 => Some(NavAction::ToggleDesktop),
            _ => None,
        },
        Key::Character(s) => match s.to_ascii_lowercase().as_str() {
            "a" => Some(NavAction::Left),
            "d" => Some(NavAction::Right),
            "w" => Some(NavAction::Up),
            "s" => Some(NavAction::Down),
            "q" => Some(NavAction::PrevFilter),
            "e" => Some(NavAction::NextFilter),
            "x" => Some(NavAction::Options),
            "y" => Some(NavAction::QuickSettings),
            _ => None,
        },
        Key::Unidentified => None,
    }
}

/// Switch 2 HOME palette (Dark or Light).
#[derive(Debug, Clone, Copy)]
struct Switch2Palette {
    bg: Color,
    surface: Color,
    surface_elevated: Color,
    border: Color,
    text_primary: Color,
    text_muted: Color,
    cyan_accent: Color,
    coral_accent: Color,
    dock_circle: Color,
}

impl Switch2Palette {
    const fn for_theme(dark: bool) -> Self {
        if dark {
            Self {
                bg: Color::from_rgb(0.063, 0.071, 0.086),
                surface: Color::from_rgb(0.106, 0.122, 0.153),
                surface_elevated: Color::from_rgb(0.145, 0.169, 0.212),
                border: Color::from_rgb(0.20, 0.24, 0.30),
                text_primary: Color::from_rgb(0.957, 0.969, 0.984),
                text_muted: Color::from_rgb(0.62, 0.67, 0.74),
                cyan_accent: Color::from_rgb(0.0, 0.765, 0.890),
                coral_accent: Color::from_rgb(1.0, 0.271, 0.329),
                dock_circle: Color::from_rgb(0.14, 0.16, 0.20),
            }
        } else {
            Self {
                bg: Color::from_rgb(0.922, 0.937, 0.961),
                surface: Color::from_rgb(1.0, 1.0, 1.0),
                surface_elevated: Color::from_rgb(0.965, 0.973, 0.988),
                border: Color::from_rgb(0.80, 0.84, 0.89),
                text_primary: Color::from_rgb(0.098, 0.114, 0.141),
                text_muted: Color::from_rgb(0.36, 0.41, 0.48),
                cyan_accent: Color::from_rgb(0.0, 0.612, 0.761),
                coral_accent: Color::from_rgb(0.902, 0.224, 0.275),
                dock_circle: Color::from_rgb(1.0, 1.0, 1.0),
            }
        }
    }
}

/// Borrowed view inputs needed to render the Switch 2 Big Picture UI.
pub struct BigPictureViewProps<'a, M> {
    /// Current Big Picture navigation state.
    pub state: &'a BigPictureState,
    /// Persistent emulator configuration.
    pub config: &'a EmulatorConfig,
    /// Discovered game library entries.
    pub games: &'a [LibraryEntry],
    /// Decoded game cover icons matching `games`.
    pub icons: &'a [Option<image::Handle>],
    /// Embedded `SwitchEmu` retro `SE` logo handle.
    pub brand_logo: &'a image::Handle,
    /// Connected host gamepad display names.
    pub connected_gamepads: &'a [String],
    /// Live application update status and Quick Settings action label.
    pub update_info: BigPictureUpdateInfo,
    /// Status footer message from the shell.
    pub status: &'a str,
    /// Message constructor when clicking a carousel card at filtered index `usize`.
    pub on_click_card: fn(usize) -> M,
    /// Message constructor when clicking a dock item.
    pub on_click_dock: fn(DockItem) -> M,
    /// Message constructor when clicking a navigation action (e.g., overlay button).
    pub on_nav: fn(NavAction) -> M,
    /// Message constructor when clicking a specific row in the active overlay.
    pub on_overlay_row: fn(usize) -> M,
}

/// Renders the complete Switch 2-inspired Big Picture HOME screen.
#[allow(clippy::too_many_lines)]
pub fn view_big_picture<'a, M: Clone + 'a>(props: &BigPictureViewProps<'a, M>) -> Element<'a, M> {
    let pal = Switch2Palette::for_theme(props.config.dark_theme);
    let filtered = props
        .state
        .filtered_indices(props.games, &props.config.favorites);
    let selected = props
        .state
        .selected_card
        .min(filtered.len().saturating_sub(1));

    let now = ryujinx_common::utilities::utc_time::UtcDateTime::now();
    let time_str = format!("{:02}:{:02} UTC", now.hour, now.minute);
    let pad_label = if props.connected_gamepads.is_empty() {
        "KB / Mouse".to_owned()
    } else {
        format!("PAD x{}", props.connected_gamepads.len())
    };
    let mode_label = if props.config.docked_mode {
        if props.config.target_4k {
            "DOCKED 4K"
        } else {
            "DOCKED 1080p"
        }
    } else {
        "HANDHELD 720p"
    };

    let build_label = current_build_info().display_label();

    // 1. Switch 2 Top Status Bar
    let mut top_bar = row![
        row![
            container(image(props.brand_logo.clone()).width(40).height(40))
                .padding(4)
                .style(move |_| container::Style {
                    background: Some(Background::Color(pal.surface_elevated)),
                    border: Border {
                        color: pal.cyan_accent,
                        width: 2.0,
                        radius: 24.0.into(),
                    },
                    ..container::Style::default()
                }),
            column![
                text(&props.config.active_profile)
                    .size(16)
                    .color(pal.text_primary),
                text(format!(
                    "SwitchEmu {build_label}  •  {}  •  {} ({} titles)",
                    props.update_info.status_indicator,
                    props.state.filter.label(),
                    filtered.len()
                ))
                .size(12)
                .color(pal.text_muted),
            ]
            .spacing(2),
        ]
        .spacing(12)
        .align_y(Alignment::Center),
        container(row![]).width(Length::Fill),
    ]
    .spacing(10)
    .align_y(Alignment::Center);
    if let Some(ref badge) = props.update_info.top_badge {
        top_bar = top_bar.push(status_pill(badge.clone(), pal.coral_accent, pal));
    }
    let top_bar = top_bar
        .push(status_pill(mode_label, pal.cyan_accent, pal))
        .push(status_pill(pad_label, pal.coral_accent, pal))
        .push(status_pill(time_str, pal.text_primary, pal))
        .push(
            button(text("Desktop (F11)").size(12).color(pal.text_primary))
                .padding([6, 12])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(pal.surface_elevated)),
                    text_color: pal.text_primary,
                    border: Border {
                        color: pal.border,
                        width: 1.0,
                        radius: 16.0.into(),
                    },
                    ..button::Style::default()
                })
                .on_press((props.on_nav)(NavAction::ToggleDesktop)),
        );

    // 2. Center Body: Active Modal Overlay OR Switch 2 Hero Carousel
    let center: Element<'a, M> = match props.state.overlay {
        BigPictureOverlay::None => render_carousel(props, &filtered, selected, pal),
        BigPictureOverlay::GameOptions => {
            render_game_options_overlay(props, &filtered, selected, pal)
        }
        BigPictureOverlay::Cheats => render_cheats_overlay(props, &filtered, selected, pal),
        BigPictureOverlay::QuickSettings => render_quick_settings_overlay(props, pal),
        BigPictureOverlay::Controllers => render_controllers_overlay(props, pal),
    };

    // 3. Switch 2 Circular Bottom Dock
    let mut dock_row = row![].spacing(14).align_y(Alignment::Center);
    for (idx, &item) in DockItem::ALL.iter().enumerate() {
        let is_focused = props.state.zone == FocusZone::Dock && props.state.selected_dock == idx;
        let is_active_filter = matches!(
            (item, props.state.filter),
            (DockItem::All, BigPictureFilter::All)
                | (DockItem::Switch2, BigPictureFilter::Switch2)
                | (DockItem::Switch1, BigPictureFilter::Switch1)
                | (DockItem::Favorites, BigPictureFilter::Favorites)
        );
        let ring_color = if is_focused {
            pal.cyan_accent
        } else if is_active_filter {
            item.accent()
        } else {
            pal.border
        };
        let border_w = if is_focused {
            3.0
        } else if is_active_filter {
            2.0
        } else {
            1.0
        };
        let circle_size = if is_focused { 60.0 } else { 52.0 };
        let glyph_color = item.accent();
        let dock_bg = pal.dock_circle;

        dock_row = dock_row.push(
            button(
                container(text(item.glyph()).size(13).color(glyph_color))
                    .width(circle_size)
                    .height(circle_size)
                    .center_x(circle_size)
                    .center_y(circle_size),
            )
            .padding(0)
            .style(move |_, _| button::Style {
                background: Some(Background::Color(dock_bg)),
                text_color: glyph_color,
                border: Border {
                    color: ring_color,
                    width: border_w,
                    radius: 32.0.into(),
                },
                ..button::Style::default()
            })
            .on_press((props.on_click_dock)(item)),
        );
    }

    let dock_caption = if props.state.zone == FocusZone::Dock {
        DockItem::ALL
            .get(props.state.selected_dock)
            .map_or("", |d| d.caption())
    } else if let Some(ref banner) = props.state.banner {
        banner.as_str()
    } else {
        props.status
    };

    let dock_section = column![
        container(dock_row).center_x(Length::Fill),
        container(text(dock_caption).size(13).color(pal.text_muted)).center_x(Length::Fill),
    ]
    .spacing(8)
    .align_x(Alignment::Center);

    // 4. Nintendo Switch 2 Legend Bar
    let legend = match props.state.overlay {
        BigPictureOverlay::None => row![
            text("SwitchEmu Big Picture  •  Controller Ready")
                .size(12)
                .color(pal.text_muted),
            container(row![]).width(Length::Fill),
            legend_chip("L / R", "Filter", pal),
            legend_chip("+", "Options", pal),
            legend_chip("Y", "Quick Settings", pal),
            legend_chip("B", "Back / Desktop", pal),
            legend_chip("A", "Launch", pal),
        ]
        .spacing(12)
        .align_y(Alignment::Center),
        _ => row![
            text("Overlay Active  •  Use D-Pad / Stick to select")
                .size(12)
                .color(pal.text_muted),
            container(row![]).width(Length::Fill),
            legend_chip("B / Esc", "Close", pal),
            legend_chip("A / Enter", "Select", pal),
        ]
        .spacing(12)
        .align_y(Alignment::Center),
    };

    let root = column![
        container(top_bar).padding(Padding::from([18, 28])),
        container(center)
            .width(Length::Fill)
            .height(Length::Fill)
            .padding(Padding::from([6, 28])),
        container(dock_section).padding(Padding::from([6, 28])),
        container(legend)
            .padding(Padding::from([12, 28]))
            .width(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(pal.surface)),
                border: Border {
                    color: pal.border,
                    width: 1.0,
                    radius: 0.0.into(),
                },
                ..container::Style::default()
            }),
    ]
    .spacing(4);

    container(root)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(pal.bg)),
            ..container::Style::default()
        })
        .into()
}

#[allow(clippy::too_many_lines)]
fn render_carousel<'a, M: Clone + 'a>(
    props: &BigPictureViewProps<'a, M>,
    filtered: &[usize],
    selected: usize,
    pal: Switch2Palette,
) -> Element<'a, M> {
    if filtered.is_empty() {
        return container(
            column![
                image(props.brand_logo.clone()).width(110).height(110),
                text(format!("No titles in '{}'", props.state.filter.label()))
                    .size(22)
                    .color(pal.text_primary),
                text("Press L / R to switch library filters, or choose Rescan / Desktop Mode on the bottom dock.")
                    .size(14)
                    .color(pal.text_muted),
            ]
            .spacing(12)
            .align_x(Alignment::Center),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .into();
    }

    let focused_game = &props.games[filtered[selected]];
    let focused_tid = format!("{:016x}", focused_game.meta.title_id);
    let focused_family =
        ConsoleFamily::detect(focused_game.meta.title_id, focused_game.meta.format);
    let is_fav = props.config.favorites.contains(&focused_tid);
    let has_upd = props.config.title_updates.contains_key(&focused_tid);
    let dlc_count = props.config.title_dlc.get(&focused_tid).map_or(0, Vec::len);
    let mod_count = props
        .config
        .enabled_mods
        .get(&focused_tid)
        .map_or(0, Vec::len);

    // Floating Switch 2 game title headline above carousel
    let family_color = if focused_family == ConsoleFamily::Switch2 {
        pal.coral_accent
    } else {
        pal.cyan_accent
    };
    let mut meta_badges = row![
        status_pill(focused_family.label(), family_color, pal),
        status_pill(focused_game.meta.format, pal.text_primary, pal),
    ]
    .spacing(8)
    .align_y(Alignment::Center);
    if !focused_game.meta.display_version.is_empty() {
        meta_badges = meta_badges.push(status_pill(
            format!("v{}", focused_game.meta.display_version),
            pal.text_muted,
            pal,
        ));
    }
    if is_fav {
        meta_badges = meta_badges.push(status_pill(
            "FAVORITE",
            Color::from_rgb(0.98, 0.75, 0.14),
            pal,
        ));
    }
    if has_upd {
        meta_badges = meta_badges.push(status_pill(
            "+UPDATE",
            Color::from_rgb(0.18, 0.80, 0.56),
            pal,
        ));
    }
    if dlc_count > 0 {
        meta_badges = meta_badges.push(status_pill(
            format!("+{dlc_count} DLC"),
            Color::from_rgb(0.18, 0.80, 0.56),
            pal,
        ));
    }
    if mod_count > 0 {
        meta_badges = meta_badges.push(status_pill(
            format!("+{mod_count} MOD"),
            pal.cyan_accent,
            pal,
        ));
    }

    let headline = column![
        text(&focused_game.meta.name)
            .size(28)
            .color(pal.text_primary),
        row![
            meta_badges,
            text(format!(
                "  •  {}  •  {} / {}",
                if focused_game.meta.publisher.is_empty() {
                    "Nintendo Switch Software"
                } else {
                    &focused_game.meta.publisher
                },
                selected + 1,
                filtered.len()
            ))
            .size(13)
            .color(pal.text_muted),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    ]
    .spacing(8)
    .align_x(Alignment::Center);

    // Sliding window of up to VISIBLE_CARDS rounded Switch 2 tiles
    let total = filtered.len();
    let window_len = total.min(VISIBLE_CARDS);
    let half = window_len / 2;
    let start = if total <= VISIBLE_CARDS || selected < half {
        0
    } else if selected + (window_len - half) > total {
        total - window_len
    } else {
        selected - half
    };

    let mut cards_row = row![].spacing(18).align_y(Alignment::Center);
    for (pos, &game_idx) in filtered.iter().enumerate().skip(start).take(window_len) {
        let entry = &props.games[game_idx];
        let is_focused = props.state.zone == FocusZone::Carousel && pos == selected;
        let family = ConsoleFamily::detect(entry.meta.title_id, entry.meta.format);
        let accent = if family == ConsoleFamily::Switch2 {
            pal.coral_accent
        } else {
            pal.cyan_accent
        };

        let img_size: f32 = if is_focused { 210.0 } else { 156.0 };
        let icon_el: Element<'a, M> = props
            .icons
            .get(game_idx)
            .and_then(Option::as_ref)
            .map_or_else(
                || {
                    image(props.brand_logo.clone())
                        .width(img_size)
                        .height(img_size)
                        .into()
                },
                |handle| {
                    image(handle.clone())
                        .width(img_size)
                        .height(img_size)
                        .into()
                },
            );

        let tag_label = if family == ConsoleFamily::Switch2 {
            "SWITCH 2"
        } else {
            entry.meta.format
        };
        let card_content = column![
            icon_el,
            row![
                container(text(tag_label).size(10).color(accent))
                    .padding([2, 7])
                    .style(move |_| container::Style {
                        background: Some(Background::Color(pal.bg)),
                        border: Border {
                            color: accent,
                            width: 1.0,
                            radius: 8.0.into(),
                        },
                        ..container::Style::default()
                    }),
                text(truncate_title(
                    &entry.meta.name,
                    if is_focused { 22 } else { 15 }
                ))
                .size(if is_focused { 13 } else { 11 })
                .color(if is_focused {
                    pal.text_primary
                } else {
                    pal.text_muted
                }),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        ]
        .spacing(10)
        .align_x(Alignment::Center);

        let card_bg = if is_focused {
            pal.surface_elevated
        } else {
            pal.surface
        };
        let border_color = if is_focused { accent } else { pal.border };
        let border_w = if is_focused { 3.5 } else { 1.0 };

        cards_row = cards_row.push(
            button(container(card_content).padding(if is_focused { 14 } else { 10 }))
                .padding(0)
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(card_bg)),
                    text_color: pal.text_primary,
                    border: Border {
                        color: border_color,
                        width: border_w,
                        radius: 20.0.into(),
                    },
                    ..button::Style::default()
                })
                .on_press((props.on_click_card)(pos)),
        );
    }

    let action_row = row![
        button(text("Launch Title (A)").size(14).color(Color::WHITE))
            .padding([10, 22])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(family_color)),
                text_color: Color::WHITE,
                border: Border {
                    color: family_color,
                    width: 1.0,
                    radius: 22.0.into(),
                },
                ..button::Style::default()
            })
            .on_press((props.on_click_card)(selected)),
        button(text("Game Options (+)").size(14).color(pal.text_primary))
            .padding([10, 18])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(pal.surface_elevated)),
                text_color: pal.text_primary,
                border: Border {
                    color: pal.border,
                    width: 1.0,
                    radius: 22.0.into(),
                },
                ..button::Style::default()
            })
            .on_press((props.on_nav)(NavAction::Options)),
    ]
    .spacing(12)
    .align_y(Alignment::Center);

    column![
        container(headline).center_x(Length::Fill),
        container(cards_row)
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill),
        container(action_row).center_x(Length::Fill),
    ]
    .spacing(12)
    .align_x(Alignment::Center)
    .into()
}

fn render_game_options_overlay<'a, M: Clone + 'a>(
    props: &BigPictureViewProps<'a, M>,
    filtered: &[usize],
    selected: usize,
    pal: Switch2Palette,
) -> Element<'a, M> {
    let Some(&game_idx) = filtered.get(selected) else {
        return text("No title selected").color(pal.text_primary).into();
    };
    let entry = &props.games[game_idx];
    let tid_hex = format!("{:016x}", entry.meta.title_id);
    let is_fav = props.config.favorites.contains(&tid_hex);

    let rows = [
        "Launch Software".to_owned(),
        if is_fav {
            "Remove from Favorites".to_owned()
        } else {
            "Add to Favorites".to_owned()
        },
        "Verify ROM Integrity (Header + TOC + SHA-256)".to_owned(),
        "Cheats (Switch 2 / Switch 1 Atmosphère)".to_owned(),
        "Submit Compatibility Report (compat.switchemu.dev)".to_owned(),
        "Export Privacy-Sanitized Report JSON".to_owned(),
        "Report Bug / Send Crash or App Dump".to_owned(),
        "Open Desktop Properties (Updates / DLC / Mods / Cheats)".to_owned(),
        "Pre-compile Shaders for This Game".to_owned(),
        "Back to HOME".to_owned(),
    ];

    render_overlay_card(
        &entry.meta.name,
        &format!("Title ID: {tid_hex}  •  {}", entry.meta.format),
        &rows,
        props.state.overlay_index,
        props.on_overlay_row,
        pal,
    )
}

fn render_cheats_overlay<'a, M: Clone + 'a>(
    props: &BigPictureViewProps<'a, M>,
    filtered: &[usize],
    selected: usize,
    pal: Switch2Palette,
) -> Element<'a, M> {
    let Some(&game_idx) = filtered.get(selected) else {
        return text("No title selected").color(pal.text_primary).into();
    };
    let entry = &props.games[game_idx];
    let tid_hex = format!("{:016x}", entry.meta.title_id);
    let enabled = props.config.enabled_cheats.get(&tid_hex);
    let family = ConsoleFamily::detect(entry.meta.title_id, entry.meta.format);

    let mut rows: Vec<String> = props
        .state
        .overlay_cheats
        .iter()
        .map(|name| {
            let on = enabled.is_some_and(|v| v.contains(name));
            format!("[{}] {name}", if on { "ON " } else { "OFF" })
        })
        .collect();
    rows.push("Download Official SwitchEmu Cheat Archive (S2 + S1)".to_owned());
    rows.push("Import Local Cheat Archive (.zip)...".to_owned());
    rows.push("Back to Game Options".to_owned());

    let subtitle = if props.state.overlay_cheats.is_empty() {
        format!(
            "{} ({tid_hex})  •  No cheats installed yet — download or import a .zip archive below",
            family.as_str()
        )
    } else {
        format!(
            "{} ({tid_hex})  •  {} cheat(s) available (press A to toggle, F2 hot-reloads in-game)",
            family.as_str(),
            props.state.overlay_cheats.len()
        )
    };

    render_overlay_card(
        &format!("Cheats — {}", entry.meta.name),
        &subtitle,
        &rows,
        props.state.overlay_index,
        props.on_overlay_row,
        pal,
    )
}

fn render_quick_settings_overlay<'a, M: Clone + 'a>(
    props: &BigPictureViewProps<'a, M>,
    pal: Switch2Palette,
) -> Element<'a, M> {
    let backend = match props.config.graphics_backend {
        ryujinx_common::configuration::GraphicsBackend::Vulkan => "Vulkan",
        ryujinx_common::configuration::GraphicsBackend::OpenGl => "OpenGL",
    };
    let vsync = match props.config.vsync_mode {
        ryujinx_common::configuration::VSyncMode::Switch => "Switch (60 Hz)".to_owned(),
        ryujinx_common::configuration::VSyncMode::Unbounded => "Unbounded (Off)".to_owned(),
        ryujinx_common::configuration::VSyncMode::Custom => {
            let hz = props.config.custom_vsync_interval;
            if hz == 120 {
                "Custom (120 Hz — S2 Max)".to_owned()
            } else {
                format!("Custom ({hz} Hz)")
            }
        }
    };
    let rows = [
        format!(
            "Console Mode: {}",
            if props.config.docked_mode {
                "Docked (4K S2 / 1080p S1)"
            } else {
                "Handheld (1080p S2 / 720p S1)"
            }
        ),
        format!("Graphics Backend: {backend}"),
        format!("VSync Pacing: {vsync}"),
        format!("Resolution Scale: {:.2}x", props.config.res_scale),
        format!(
            "Native 4K Auto (3840x2160): {}",
            if props.config.target_4k { "ON" } else { "OFF" }
        ),
        format!(
            "Auto-Adjust Performance ({} Hz): {}",
            props.config.auto_target_fps,
            if props.config.auto_performance_tune {
                "ON"
            } else {
                "OFF"
            }
        ),
        format!(
            "Switch 2 Joy-Con 2 Optical Mouse (F12): {}",
            if props.config.joycon2_mouse_mode {
                "ON"
            } else {
                "OFF"
            }
        ),
        format!(
            "HOME Theme: {}",
            if props.config.dark_theme {
                "Switch 2 Dark"
            } else {
                "Switch 2 Light"
            }
        ),
        props.update_info.action_label.clone(),
        format!(
            "Auto-Check Updates on Startup: {}",
            if props.config.check_updates_on_startup {
                "ON"
            } else {
                "OFF"
            }
        ),
        format!("Update Channel: {}", props.update_info.channel),
        "Rescan Game Library".to_owned(),
        "Pre-compile Library Shader Caches".to_owned(),
        "Close Quick Settings".to_owned(),
    ];

    let build_label = current_build_info().display_label();
    render_overlay_card(
        "Quick Settings",
        &format!(
            "SwitchEmu {build_label}  •  {}  •  All changes save to Config.json",
            props.update_info.status_indicator
        ),
        &rows,
        props.state.overlay_index,
        props.on_overlay_row,
        pal,
    )
}

fn render_controllers_overlay<'a, M: Clone + 'a>(
    props: &BigPictureViewProps<'a, M>,
    pal: Switch2Palette,
) -> Element<'a, M> {
    let mut body = column![
        text("Controllers & Switch 2 Input")
            .size(22)
            .color(pal.text_primary),
        text("Live host gamepads detected via gilrs + Switch 2 Joy-Con 2 Optical Mouse (F12)")
            .size(13)
            .color(pal.text_muted),
    ]
    .spacing(10);

    if props.connected_gamepads.is_empty() {
        body = body.push(
            text("No USB / Bluetooth gamepads detected yet — Keyboard (Arrows/WASD/Enter/Esc) is active.")
                .size(14)
                .color(pal.coral_accent),
        );
    } else {
        for (i, pad) in props.connected_gamepads.iter().enumerate() {
            body = body.push(status_pill(
                format!("Player {}: {pad}", i + 1),
                pal.cyan_accent,
                pal,
            ));
        }
    }

    body = body.push(
        row![
            button(text("Rescan Controllers (A)").size(14).color(Color::WHITE))
                .padding([10, 18])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(pal.cyan_accent)),
                    text_color: Color::WHITE,
                    border: Border {
                        color: pal.cyan_accent,
                        width: 1.0,
                        radius: 14.0.into(),
                    },
                    ..button::Style::default()
                })
                .on_press((props.on_nav)(NavAction::Confirm)),
            button(text("Close (B)").size(14).color(pal.text_primary))
                .padding([10, 18])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(pal.surface_elevated)),
                    text_color: pal.text_primary,
                    border: Border {
                        color: pal.border,
                        width: 1.0,
                        radius: 14.0.into(),
                    },
                    ..button::Style::default()
                })
                .on_press((props.on_nav)(NavAction::Back)),
        ]
        .spacing(12),
    );

    container(
        container(body)
            .padding(24)
            .width(640)
            .style(move |_| container::Style {
                background: Some(Background::Color(pal.surface)),
                border: Border {
                    color: pal.cyan_accent,
                    width: 2.0,
                    radius: 20.0.into(),
                },
                ..container::Style::default()
            }),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .center_x(Length::Fill)
    .center_y(Length::Fill)
    .into()
}

fn render_overlay_card<'a, M: Clone + 'a>(
    title: &str,
    subtitle: &str,
    rows: &[String],
    focused_idx: usize,
    on_row: fn(usize) -> M,
    pal: Switch2Palette,
) -> Element<'a, M> {
    let row_pad_v: u16 = if rows.len() > 10 { 7 } else { 10 };
    let mut list = column![
        text(title.to_owned()).size(22).color(pal.text_primary),
        text(subtitle.to_owned()).size(12).color(pal.text_muted),
    ]
    .spacing(if rows.len() > 10 { 6 } else { 8 });

    for (i, label) in rows.iter().enumerate() {
        let is_sel = i == focused_idx;
        let bg = if is_sel { pal.surface_elevated } else { pal.bg };
        let border_col = if is_sel { pal.cyan_accent } else { pal.border };
        let border_w = if is_sel { 2.5 } else { 1.0 };
        list = list.push(
            button(text(label.clone()).size(14).color(if is_sel {
                pal.cyan_accent
            } else {
                pal.text_primary
            }))
            .width(Length::Fill)
            .padding([row_pad_v, 16])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(bg)),
                text_color: pal.text_primary,
                border: Border {
                    color: border_col,
                    width: border_w,
                    radius: 12.0.into(),
                },
                ..button::Style::default()
            })
            .on_press(on_row(i)),
        );
    }

    container(
        container(list)
            .padding(24)
            .width(560)
            .style(move |_| container::Style {
                background: Some(Background::Color(pal.surface)),
                border: Border {
                    color: pal.cyan_accent,
                    width: 2.0,
                    radius: 20.0.into(),
                },
                ..container::Style::default()
            }),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .center_x(Length::Fill)
    .center_y(Length::Fill)
    .into()
}

fn status_pill<'a, M: 'a>(
    label: impl Into<String>,
    accent: Color,
    pal: Switch2Palette,
) -> Element<'a, M> {
    container(text(label.into()).size(12).color(accent))
        .padding([4, 10])
        .style(move |_| container::Style {
            background: Some(Background::Color(pal.surface_elevated)),
            border: Border {
                color: pal.border,
                width: 1.0,
                radius: 12.0.into(),
            },
            ..container::Style::default()
        })
        .into()
}

fn legend_chip<'a, M: 'a>(
    key: &'static str,
    action: &'static str,
    pal: Switch2Palette,
) -> Element<'a, M> {
    row![
        container(text(key).size(11).color(pal.bg))
            .padding([2, 7])
            .style(move |_| container::Style {
                background: Some(Background::Color(pal.text_primary)),
                border: Border {
                    color: pal.text_primary,
                    width: 1.0,
                    radius: 10.0.into(),
                },
                ..container::Style::default()
            }),
        text(action).size(12).color(pal.text_primary),
    ]
    .spacing(5)
    .align_y(Alignment::Center)
    .into()
}

fn truncate_title(title: &str, max_chars: usize) -> String {
    let mut chars = title.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BigPictureCommand, BigPictureFilter, BigPictureOverlay, BigPictureState, DockItem,
        FocusZone, NavAction,
    };
    use crate::emulator::LibraryEntry;
    use ryujinx_hle::application::TitleMetadata;
    use std::path::PathBuf;

    fn sample_games() -> Vec<LibraryEntry> {
        vec![
            LibraryEntry {
                path: PathBuf::from("games/hades.nsp"),
                file_size: 4_000_000_000,
                meta: TitleMetadata {
                    title_id: 0x0100_5350_1297_4000,
                    name: "Hades".to_owned(),
                    publisher: "Supergiant Games".to_owned(),
                    display_version: "1.0.38290".to_owned(),
                    format: "NSP",
                    icon_jpeg: None,
                },
            },
            LibraryEntry {
                path: PathBuf::from("games/nssr.nup"),
                file_size: 3_500_000_000,
                meta: TitleMetadata {
                    title_id: 0x0400_8E00_1F09_8000,
                    name: "Nintendo Switch Sports Resort".to_owned(),
                    publisher: "Nintendo".to_owned(),
                    display_version: "1.0.0".to_owned(),
                    format: "NUP (S2)",
                    icon_jpeg: None,
                },
            },
        ]
    }

    #[test]
    fn carousel_and_filter_navigation_selects_and_launches_titles() {
        let games = sample_games();
        let favs = vec!["04008e001f098000".to_owned()];
        let mut st = BigPictureState::default();

        // Favorites sort first -> index 0 is Switch 2 NSSR, index 1 is Switch 1 Hades.
        let filtered = st.filtered_indices(&games, &favs);
        assert_eq!(filtered, vec![1, 0]);

        // Right moves to Hades; Confirm launches Hades.
        assert_eq!(st.handle_nav(NavAction::Right, &games, &favs), None);
        assert_eq!(st.selected_card, 1);
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::LaunchRom(PathBuf::from(
                "games/hades.nsp"
            )))
        );

        // NextFilter switches to Switch 2 only.
        assert_eq!(st.handle_nav(NavAction::NextFilter, &games, &favs), None);
        assert_eq!(st.filter, BigPictureFilter::Switch2);
        assert_eq!(st.filtered_indices(&games, &favs), vec![1]);
    }

    #[test]
    fn dock_and_overlays_work_end_to_end_via_controller() {
        let games = sample_games();
        let favs: Vec<String> = Vec::new();
        let mut st = BigPictureState::default();

        // Down moves to circular dock; Right selects Switch2 dock icon.
        st.handle_nav(NavAction::Down, &games, &favs);
        assert_eq!(st.zone, FocusZone::Dock);
        st.handle_nav(NavAction::Right, &games, &favs);
        assert_eq!(DockItem::ALL[st.selected_dock], DockItem::Switch2);

        // Confirm activates Switch 2 filter and returns focus to carousel.
        st.handle_nav(NavAction::Confirm, &games, &favs);
        assert_eq!(st.filter, BigPictureFilter::Switch2);
        assert_eq!(st.zone, FocusZone::Carousel);

        // Options (+) opens Game Options; row 2 triggers VerifyRom.
        st.handle_nav(NavAction::Options, &games, &favs);
        assert_eq!(st.overlay, BigPictureOverlay::GameOptions);
        st.handle_nav(NavAction::Down, &games, &favs);
        st.handle_nav(NavAction::Down, &games, &favs);
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::VerifyRom(1))
        );

        // Back closes overlay; QuickSettings (Y) opens settings overlay and toggles docked.
        st.handle_nav(NavAction::Back, &games, &favs);
        assert_eq!(st.overlay, BigPictureOverlay::None);
        st.handle_nav(NavAction::QuickSettings, &games, &favs);
        assert_eq!(st.overlay, BigPictureOverlay::QuickSettings);
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::ToggleDocked)
        );

        // Quick Settings rows 8, 9, and 10 expose UpdateAction, ToggleAutoCheckUpdates, and CycleUpdateChannel.
        st.overlay_index = 8;
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::UpdateAction)
        );
        st.overlay_index = 9;
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::ToggleAutoCheckUpdates)
        );
        st.overlay_index = 10;
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::CycleUpdateChannel)
        );

        // Star on GitHub dock item opens the repository directly with no popup/overlay.
        st.handle_nav(NavAction::Back, &games, &favs);
        st.zone = FocusZone::Dock;
        st.selected_dock = DockItem::ALL
            .iter()
            .position(|&d| d == DockItem::StarGitHub)
            .expect("StarGitHub dock item present");
        assert_eq!(DockItem::StarGitHub.caption(), "Star on GitHub");
        assert_eq!(
            st.handle_nav(NavAction::Confirm, &games, &favs),
            Some(BigPictureCommand::OpenGitHubStar)
        );
        assert_eq!(st.overlay, BigPictureOverlay::None);
    }
}
