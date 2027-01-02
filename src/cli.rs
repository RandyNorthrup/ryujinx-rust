// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Command-line argument parsing for `SwitchEmu` (desktop GUI, windowed game
//! launch, headless execution, and content management utilities).

#![deny(unsafe_code)]

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Graphics backend selection flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBackend {
    /// Vulkan hardware renderer (default).
    Vulkan,
    /// OpenGL backend.
    Opengl,
    /// Record-only null renderer (diagnostics / headless CI).
    Null,
}

impl CliBackend {
    /// Returns the string identifier consumed by [`ryujinx_hle::gpu_executor::start_with_backend`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Opengl => "opengl",
            Self::Null => "null",
        }
    }
}

/// Audio backend selection flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliAudioBackend {
    /// Host audio output via `cpal` (default).
    Cpal,
    /// Silent dummy audio backend.
    Dummy,
}

/// VRAM texture cache eviction policy (`--vram-mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliVramMode {
    /// Strict eviction for 2-4 GiB GPUs / handhelds (prevents OOM).
    Conservative,
    /// Default balanced eviction budget.
    Balanced,
    /// Relaxed 1.5x budget for 8+ GiB discrete GPUs.
    Aggressive,
    /// High-End / Leak-Guarded 2x budget (max 12 GiB).
    HighEnd,
}

/// Display aspect ratio override (`--aspect-ratio`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliAspectRatio {
    /// 4:3 classic aspect ratio.
    #[value(name = "4:3")]
    Fixed4x3,
    /// 16:9 native Switch widescreen.
    #[value(name = "16:9")]
    Fixed16x9,
    /// 16:10 laptop / Steam Deck aspect ratio.
    #[value(name = "16:10")]
    Fixed16x10,
    /// 21:9 ultrawide aspect ratio.
    #[value(name = "21:9")]
    Fixed21x9,
    /// 32:9 super ultrawide aspect ratio.
    #[value(name = "32:9")]
    Fixed32x9,
    /// Stretch to fill the presentation window.
    Stretched,
}

/// Emulated `VSync` pacing mode override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliVSyncMode {
    /// Switch 60 Hz `VSync` honoring guest swap intervals.
    Switch,
    /// Unbounded frame pacing (uncapped FPS).
    Unbounded,
    /// Custom target refresh rate (`--custom-refresh-rate`).
    Custom,
}

/// Update release channel override (`--update-channel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliUpdateChannel {
    /// Official tagged stable releases (`vX.Y.Z`, default).
    Stable,
    /// Opt-in automated pre-release nightly builds from `main` (`nightly-YYYY-MM-DD-<shortsha>`).
    Nightly,
}

impl CliUpdateChannel {
    /// Converts this CLI channel flag into [`crate::updater::UpdateChannel`].
    #[must_use]
    pub const fn to_channel(self) -> crate::updater::UpdateChannel {
        match self {
            Self::Stable => crate::updater::UpdateChannel::Stable,
            Self::Nightly => crate::updater::UpdateChannel::Nightly,
        }
    }
}

/// `SwitchEmu` — Open-Source Nintendo Switch & Switch 2 emulator written in Rust.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "switchemu",
    version,
    about = "SwitchEmu — Open-Source Nintendo Switch & Switch 2 Emulator"
)]
#[allow(clippy::struct_excessive_bools)]
pub struct CliArgs {
    /// Optional path to a Switch / Switch 2 game/homebrew file (.nsp, .xci, .nsz, .nup, .nro, .nso).
    /// When omitted, launches the desktop GUI.
    pub rom: Option<PathBuf>,

    /// Run without creating an OS display window (headless execution).
    #[arg(long)]
    pub headless: bool,

    /// Start the game window in fullscreen mode.
    #[arg(short = 'f', long)]
    pub fullscreen: bool,

    /// Force docked console mode (1920x1080).
    #[arg(long, conflicts_with = "handheld")]
    pub docked: bool,

    /// Force handheld console mode (1280x720).
    #[arg(long, conflicts_with = "docked")]
    pub handheld: bool,

    /// Graphics backend override (`vulkan`, `opengl`, `null`).
    #[arg(long, value_enum)]
    pub backend: Option<CliBackend>,

    /// Audio backend override (`cpal`, `dummy`).
    #[arg(long, value_enum)]
    pub audio_backend: Option<CliAudioBackend>,

    /// Emulated `VSync` mode override (`switch`, `unbounded`, `custom`).
    #[arg(long, value_enum)]
    pub vsync_mode: Option<CliVSyncMode>,

    /// Custom target refresh rate in Hz when `--vsync-mode custom` is active (default: `120` Hz for Switch 2 max refresh).
    #[arg(long)]
    pub custom_refresh_rate: Option<u32>,

    /// Internal resolution scale multiplier (`0.5`..=`8.0`, e.g. `0.75`, `1.5`, `2.0`, `4.0`).
    #[arg(long)]
    pub resolution_scale: Option<f32>,

    /// Automatically target true native 4K (`3840x2160`) output across Switch 1 & Switch 2
    /// titles without overscaling already-4K Switch 2 games.
    #[arg(long)]
    pub native_4k: bool,

    /// Show the in-window Vulkan performance HUD overlay (`F3` toggles at runtime).
    #[arg(long)]
    pub show_hud: bool,

    /// Disable background/async shader and GPL pipeline compilation (force synchronous compile).
    #[arg(long)]
    pub no_async_shaders: bool,

    /// Enable optional async skip-draw shader compilation (skips draws whose shaders are compiling in background).
    #[arg(long)]
    pub async_skip_draw: bool,

    /// Enable ASTC texture recompression (BCn/low-VRAM mode for 4 GiB GPUs and handhelds).
    #[arg(long)]
    pub texture_recompression: bool,

    /// Automatically tune GPU/VRAM/shader settings for this PC and dynamically
    /// adjust internal resolution scale at runtime to sustain target FPS.
    #[arg(long)]
    pub auto_tune: bool,

    /// Target frame rate in Hz for `--auto-tune` (`30`, `60`, `120`, `144`; default `60`).
    #[arg(long)]
    pub auto_target_fps: Option<u32>,

    /// VRAM texture-cache budget policy (`conservative`, `balanced`, `aggressive`, `high-end`).
    #[arg(long, value_enum)]
    pub vram_mode: Option<CliVramMode>,

    /// Display aspect ratio override (`4:3`, `16:9`, `16:10`, `21:9`, `32:9`, `stretched`).
    #[arg(long, value_enum)]
    pub aspect_ratio: Option<CliAspectRatio>,

    /// Extended Switch DRAM pool size in GiB (`4`, `6`, `8`, or `12`).
    #[arg(long)]
    pub dram_size: Option<u32>,

    /// Signed custom RTC clock offset in seconds (e.g. `86400` = +1 day, `-3600` = -1 hour).
    #[arg(long, allow_hyphen_values = true)]
    pub rtc_offset: Option<i64>,

    /// Disable WSOLA adaptive audio time-stretching (raw buffer playback).
    #[arg(long)]
    pub no_audio_stretch: bool,

    /// Explicit host audio output device name (`cpal` backend; omit or `auto` for default).
    #[arg(long)]
    pub audio_device: Option<String>,

    /// Enable the GDB Remote Serial Protocol debugger stub on `127.0.0.1:<PORT>` (`0` = ephemeral port).
    #[arg(long)]
    pub gdb_port: Option<u16>,

    /// Path to an Amiibo `.bin` dump or virtual Amiibo `.json` to pre-load for `nfp:user`.
    #[arg(long)]
    pub amiibo: Option<PathBuf>,

    /// Enable all discovered Atmosphere cheats for the launched title.
    #[arg(long)]
    pub enable_cheats: bool,

    /// Import a Switch 1 / Switch 2 Atmosphère cheat & `.pchtxt` `.zip` archive into `<data-dir>/mods/` and exit.
    #[arg(long)]
    pub import_cheats: Option<PathBuf>,

    /// List all indexed user save-data slots in Horizon's `SaveDataStore` and exit.
    #[arg(long)]
    pub list_saves: bool,

    /// Import a Switch 1 / Switch 2 save `.zip` archive or folder (JKSV, Checkpoint,
    /// `EdiZon`, Yuzu/Eden, BAI-Gaming, `GBAtemp`) into Horizon's `SaveDataStore` and exit.
    /// Specify the target Title ID via `--save-title <HEX_OR_ROM>` (or positional `ROM`).
    #[arg(long)]
    pub import_save: Option<PathBuf>,

    /// Export a title's live committed save data to a `.zip` archive and exit.
    #[allow(clippy::option_option)]
    #[arg(long, value_name = "OUT_ZIP")]
    pub export_save: Option<Option<PathBuf>>,

    /// Inspect a title's live save files (format/magic, sizes, SHA-256) for verification and cheat design, then exit.
    #[arg(long)]
    pub inspect_save: bool,

    /// Target 16-hex Title ID (e.g. `040015100B514001`) or ROM path for `--import-save` / `--export-save` / `--inspect-save`.
    #[arg(long)]
    pub save_title: Option<String>,

    /// Target a device save slot (e.g. *Animal Crossing: New Horizons*) instead of an account save slot.
    #[arg(long)]
    pub device_save: bool,

    /// Optional title update package (.nsp) to layer via BKTR over the base ROM.
    #[arg(long)]
    pub update: Option<PathBuf>,

    /// Optional Add-On Content (DLC) package (.nsp) to mount (repeatable).
    #[arg(long = "dlc")]
    pub dlcs: Vec<PathBuf>,

    /// Scripted HID input specification, `@preset:<name>`, or `@<file>` for automated testing.
    #[arg(long)]
    pub input_script: Option<String>,

    /// Record Player 1's live controller inputs to a timestamped replay script file.
    #[arg(long, value_name = "PATH")]
    pub record_input_script: Option<PathBuf>,

    /// Directory to write scheduled screenshots during headless test runs.
    #[arg(long)]
    pub screenshot_dir: Option<PathBuf>,

    /// Comma-separated 1-indexed frame numbers to capture into `--screenshot-dir`.
    #[arg(long, value_delimiter = ',')]
    pub screenshot_frames: Vec<u64>,

    /// Capture a screenshot into `--screenshot-dir` every N presented frames.
    #[arg(long)]
    pub screenshot_interval_frames: Option<u64>,

    /// Capture a screenshot into `--screenshot-dir` every N milliseconds.
    #[arg(long)]
    pub screenshot_interval_ms: Option<u64>,

    /// Write a structured JSON test report on exit (headless mode).
    #[arg(long)]
    pub report_json: Option<PathBuf>,

    /// Start timestamp in milliseconds for strict in-game stress benchmark
    /// telemetry (excludes boot, title screens, menus, and loading).
    #[arg(long)]
    pub bench_start_ms: Option<u64>,

    /// Start frame index (1-indexed) for framerate-independent strict in-game
    /// stress telemetry (works identically in Switch `VSync` and Unbounded modes).
    #[arg(long)]
    pub bench_start_frame: Option<u64>,

    /// Optional CSV file path to write per-frame presentation timestamps
    /// (`frame,elapsed_us,dt_ms`) on exit.
    #[arg(long)]
    pub frametime_csv: Option<PathBuf>,

    /// Directory containing unpacked Switch firmware NCAs (`registered`).
    #[arg(long)]
    pub firmware: Option<PathBuf>,

    /// Directory containing `prod.keys` (and optional `title.keys`).
    #[arg(long)]
    pub keys: Option<PathBuf>,

    /// Override or add a game library directory to scan.
    #[arg(long = "rom-dir")]
    pub rom_dirs: Vec<PathBuf>,

    /// Custom root data directory (replaces default user profile directory).
    #[arg(short = 'r', long = "root-data-dir")]
    pub root_data_dir: Option<PathBuf>,

    /// Store configuration and data alongside the executable (portable mode).
    #[arg(long)]
    pub portable: bool,

    /// User profile name to select on boot.
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional execution time cap in milliseconds (for headless smoke tests).
    #[arg(long)]
    pub exec_cap_ms: Option<u64>,

    /// Scan configured game directories and print discovered titles, then exit.
    #[arg(long)]
    pub list_games: bool,

    /// Pre-compile Vulkan shader caches offline without booting Horizon OS or a window.
    /// Omit value to pre-compile the entire configured game library, or pass a 16-hex
    /// Title ID or ROM path (`--precompile-shaders=<ROM_OR_TITLE_ID>` or space-separated).
    #[allow(clippy::option_option)]
    #[arg(long, value_name = "ROM_OR_TITLE_ID")]
    pub precompile_shaders: Option<Option<String>>,

    /// Target 16-hex Title ID (e.g. `01006a800016e000`) or ROM path for
    /// `--precompile-shaders`, `--shader-cache-status`, `--export-shader-cache`, or
    /// `--import-shader-cache`.
    #[arg(long, value_name = "ROM_OR_TITLE_ID")]
    pub precompile_title: Option<String>,

    /// Force full re-compilation of host Vulkan SPIR-V and driver PSOs even when existing
    /// shader caches appear up to date (used with `--precompile-shaders` or `--precompile-title`).
    #[arg(long, alias = "force")]
    pub force_precompile: bool,

    /// Inspect shader cache status (Up to Date, Stale/Driver Changed, or No Cache) for
    /// the game library or `--precompile-title`, then exit.
    #[arg(long)]
    pub shader_cache_status: bool,

    /// Export a title's portable `SwitchEmu` guest shader cache (`.zip`, no GPU driver blobs)
    /// and exit. Specify target via `--precompile-title <TID_OR_ROM>` or positional ROM path.
    #[arg(long, value_name = "OUT_ZIP")]
    pub export_shader_cache: Option<PathBuf>,

    /// Import a portable `SwitchEmu` guest shader cache (`.zip`) for a title and exit
    /// (combine with `--precompile-shaders` to pre-compile for your local GPU immediately).
    #[arg(long, value_name = "IN_ZIP")]
    pub import_shader_cache: Option<PathBuf>,

    /// Install firmware from a directory or `.zip` archive into the data dir, then exit.
    #[arg(long)]
    pub install_firmware: Option<PathBuf>,

    /// Install `prod.keys` (file or directory) into the data dir, then exit.
    #[arg(long)]
    pub install_keys: Option<PathBuf>,

    /// Verify a Switch or Switch 2 ROM package's header, TOC hash, metadata, and SHA-256, then exit.
    #[arg(long)]
    pub verify_rom: Option<PathBuf>,

    /// Launch directly into the controller-first Switch 2-inspired Big Picture UI.
    #[arg(long)]
    pub big_picture: bool,

    /// Export a privacy-sanitized diagnostic / crash dump `.zip` bundle and exit.
    /// Optionally accepts an output file path; defaults to `<data-dir>/crash_dumps/`.
    #[allow(clippy::option_option)]
    #[arg(long, value_name = "PATH")]
    pub export_dump: Option<Option<PathBuf>>,

    /// Upload a privacy-sanitized diagnostic / crash dump to `compat.switchemu.dev`,
    /// print the shareable Dump Reference ID & pre-filled GitHub Issue URL, and exit.
    #[arg(long)]
    pub upload_dump: bool,

    /// Check GitHub Releases (with Forgejo mirror fallback) for a newer `SwitchEmu` release and exit.
    #[arg(long)]
    pub check_update: bool,

    /// Download, SHA-256 verify, and apply the latest `SwitchEmu` release in-place, then exit.
    #[arg(long)]
    pub self_update: bool,

    /// Override the update release channel (`stable` or `nightly`) for `--check-update`,
    /// `--self-update`, or this GUI session without modifying `Config.json`.
    #[arg(long, value_enum)]
    pub update_channel: Option<CliUpdateChannel>,
}

#[cfg(test)]
mod tests {
    use super::{CliArgs, CliBackend};
    use clap::Parser;

    #[test]
    fn parses_cli_flags_and_rom_path() {
        let args = CliArgs::try_parse_from([
            "switchemu",
            "/games/mario.nsp",
            "--headless",
            "--docked",
            "--backend",
            "vulkan",
            "--exec-cap-ms",
            "5000",
        ])
        .expect("parse args");
        assert_eq!(args.rom.unwrap().to_str(), Some("/games/mario.nsp"));
        assert!(args.headless);
        assert!(args.docked);
        assert_eq!(args.backend, Some(CliBackend::Vulkan));
        assert_eq!(args.exec_cap_ms, Some(5000));
    }

    #[test]
    fn rejects_conflicting_docked_and_handheld() {
        let res = CliArgs::try_parse_from(["switchemu", "--docked", "--handheld"]);
        assert!(res.is_err());
    }

    #[test]
    fn parses_resolution_scale_hud_and_async_shader_flags() {
        let args = CliArgs::try_parse_from([
            "switchemu",
            "/games/totk.nsp",
            "--resolution-scale",
            "1.5",
            "--show-hud",
            "--no-async-shaders",
            "--enable-cheats",
            "--vram-mode",
            "conservative",
            "--aspect-ratio",
            "21:9",
            "--dram-size",
            "12",
            "--rtc-offset",
            "-86400",
            "--async-skip-draw",
            "--texture-recompression",
            "--no-audio-stretch",
            "--gdb-port",
            "5555",
        ])
        .expect("parse extended flags");
        assert!((args.resolution_scale.unwrap() - 1.5).abs() < 1e-5);
        assert!(args.show_hud);
        assert!(args.no_async_shaders);
        assert!(args.enable_cheats);
        assert_eq!(args.vram_mode, Some(super::CliVramMode::Conservative));
        assert_eq!(args.aspect_ratio, Some(super::CliAspectRatio::Fixed21x9));
        assert_eq!(args.dram_size, Some(12));
        assert_eq!(args.rtc_offset, Some(-86_400));
        assert!(args.async_skip_draw);
        assert!(args.texture_recompression);
        assert!(args.no_audio_stretch);
        assert_eq!(args.gdb_port, Some(5555));
    }

    #[test]
    fn parses_verify_rom_and_big_picture_flags() {
        let verify = CliArgs::try_parse_from(["switchemu", "--verify-rom", "/games/nssr.nup"])
            .expect("parse verify-rom");
        assert_eq!(verify.verify_rom.unwrap().to_str(), Some("/games/nssr.nup"));
        assert!(!verify.big_picture);

        let bp =
            CliArgs::try_parse_from(["switchemu", "--big-picture"]).expect("parse big-picture");
        assert!(bp.big_picture);
        assert!(bp.rom.is_none());

        let dump = CliArgs::try_parse_from(["switchemu", "--export-dump", "--upload-dump"])
            .expect("parse dump flags");
        assert_eq!(dump.export_dump, Some(None));
        assert!(dump.upload_dump);

        let dump_custom = CliArgs::try_parse_from(["switchemu", "--export-dump=/tmp/out.zip"])
            .expect("parse explicit export-dump path");
        assert_eq!(
            dump_custom.export_dump,
            Some(Some(std::path::PathBuf::from("/tmp/out.zip")))
        );

        let native4k = CliArgs::try_parse_from(["switchemu", "/games/starfox.nup", "--native-4k"])
            .expect("parse native-4k flag");
        assert!(native4k.native_4k);

        let rec = CliArgs::try_parse_from([
            "switchemu",
            "/games/starfox.nup",
            "--record-input-script",
            "/tmp/starfox_replay.txt",
            "--input-script",
            "@/tmp/existing.txt",
        ])
        .expect("parse input recording and replay flags");
        assert_eq!(
            rec.record_input_script.as_deref(),
            Some(std::path::Path::new("/tmp/starfox_replay.txt"))
        );
        assert_eq!(rec.input_script.as_deref(), Some("@/tmp/existing.txt"));

        let upd = CliArgs::try_parse_from(["switchemu", "--check-update", "--self-update"])
            .expect("parse update flags");
        assert!(upd.check_update);
        assert!(upd.self_update);
        assert_eq!(upd.update_channel, None);
    }

    #[test]
    fn parses_update_channel_flag() {
        let nightly =
            CliArgs::try_parse_from(["switchemu", "--check-update", "--update-channel", "nightly"])
                .expect("parse nightly channel");
        assert!(nightly.check_update);
        assert_eq!(
            nightly.update_channel,
            Some(super::CliUpdateChannel::Nightly)
        );
        assert_eq!(
            nightly
                .update_channel
                .map(super::CliUpdateChannel::to_channel),
            Some(crate::updater::UpdateChannel::Nightly)
        );

        let stable =
            CliArgs::try_parse_from(["switchemu", "--self-update", "--update-channel", "stable"])
                .expect("parse stable channel");
        assert!(stable.self_update);
        assert_eq!(stable.update_channel, Some(super::CliUpdateChannel::Stable));
        assert_eq!(
            stable
                .update_channel
                .map(super::CliUpdateChannel::to_channel),
            Some(crate::updater::UpdateChannel::Stable)
        );

        let default_only =
            CliArgs::try_parse_from(["switchemu", "--check-update"]).expect("parse default");
        assert_eq!(default_only.update_channel, None);

        let invalid = CliArgs::try_parse_from(["switchemu", "--update-channel", "beta"]);
        assert!(invalid.is_err());
    }

    #[test]
    fn parses_precompile_shaders_library_inline_positional_and_force_flags() {
        let lib = CliArgs::try_parse_from(["switchemu", "--precompile-shaders"])
            .expect("parse library precompile");
        assert_eq!(lib.precompile_shaders, Some(None));
        assert!(!lib.force_precompile);
        assert!(lib.rom.is_none());

        let inline = CliArgs::try_parse_from([
            "switchemu",
            "--precompile-shaders=01006a800016e000",
            "--force",
        ])
        .expect("parse inline precompile + force alias");
        assert_eq!(
            inline.precompile_shaders,
            Some(Some("01006a800016e000".to_owned()))
        );
        assert!(inline.force_precompile);

        let spaced = CliArgs::try_parse_from([
            "switchemu",
            "--precompile-shaders",
            "/games/totk.nsp",
            "--force-precompile",
        ])
        .expect("parse space-separated precompile");
        assert_eq!(
            spaced.precompile_shaders,
            Some(Some("/games/totk.nsp".to_owned()))
        );
        assert!(spaced.force_precompile);

        let positional =
            CliArgs::try_parse_from(["switchemu", "--precompile-shaders", "--", "/games/totk.nsp"])
                .expect("parse positional rom after --");
        assert_eq!(positional.precompile_shaders, Some(None));
        assert_eq!(
            positional.rom.as_deref(),
            Some(std::path::Path::new("/games/totk.nsp"))
        );

        let explicit = CliArgs::try_parse_from([
            "switchemu",
            "--precompile-title",
            "04008e001f098000",
            "--shader-cache-status",
            "--export-shader-cache",
            "/tmp/out.zip",
            "--import-shader-cache",
            "/tmp/in.zip",
        ])
        .expect("parse shader cache management flags");
        assert_eq!(
            explicit.precompile_title.as_deref(),
            Some("04008e001f098000")
        );
        assert!(explicit.shader_cache_status);
        assert_eq!(
            explicit.export_shader_cache.as_deref(),
            Some(std::path::Path::new("/tmp/out.zip"))
        );
        assert_eq!(
            explicit.import_shader_cache.as_deref(),
            Some(std::path::Path::new("/tmp/in.zip"))
        );
    }
}
