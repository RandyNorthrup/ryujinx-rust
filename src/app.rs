//! Application bootstrap and mode dispatch (CLI utilities, headless runner,
//! native `winit` game window, and `iced` desktop GUI).

#![deny(unsafe_code)]

use anyhow::Result;
use clap::Parser;
use ryujinx_common::configuration::GraphicsBackend;
use tracing_subscriber::EnvFilter;

use crate::cli::{CliArgs, CliAudioBackend};
use crate::config::{EmulatorConfig, install_firmware, install_keys};
use crate::emulator::{LaunchOptions, run_headless, scan_game_library};
use crate::gui::run_gui;
use crate::test_harness::{InputScript, TestHarnessConfig};
use crate::window::run_windowed;

/// Initialize logging, parse CLI flags, load `Config.json`, and dispatch to
/// the requested mode (utility, headless, windowed game, or desktop GUI).
///
/// # Errors
///
/// Returns an error if configuration, installation, ROM loading, or UI/window
/// execution fails.
pub fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = CliArgs::parse();
    let (data_dir, mode) =
        EmulatorConfig::resolve_data_dir(args.root_data_dir.as_deref(), args.portable);
    let mut config = EmulatorConfig::load_or_create(&data_dir, mode)?;
    if let Some(vsync) = args.vsync_mode {
        config.vsync_mode = match vsync {
            crate::cli::CliVSyncMode::Switch => ryujinx_common::configuration::VSyncMode::Switch,
            crate::cli::CliVSyncMode::Unbounded => {
                ryujinx_common::configuration::VSyncMode::Unbounded
            }
            crate::cli::CliVSyncMode::Custom => ryujinx_common::configuration::VSyncMode::Custom,
        };
    }
    if let Some(hz) = args.custom_refresh_rate {
        config.custom_vsync_interval = hz.clamp(1, 1000);
    }

    if let Some(ref keys_src) = args.install_keys {
        let dest = install_keys(keys_src, &data_dir)?;
        config.keys_dir = Some(dest.clone());
        config.save(&data_dir)?;
        println!("Installed keys into {}", dest.display());
        return Ok(());
    }

    if let Some(ref fw_src) = args.install_firmware {
        let (dest, count) = install_firmware(fw_src, &data_dir)?;
        config.firmware_dir = Some(dest.clone());
        config.save(&data_dir)?;
        println!(
            "Installed {count} firmware NCA file(s) into {}",
            dest.display()
        );
        return Ok(());
    }

    if args.list_games {
        let dirs = if args.rom_dirs.is_empty() {
            config.game_dirs.clone()
        } else {
            args.rom_dirs.clone()
        };
        let keys_dir = config.resolve_keys_dir(&data_dir, args.keys.as_deref());
        let entries = scan_game_library(&dirs, keys_dir.as_deref());
        println!(
            "{:<16}  {:<4}  {:<10}  {:<4}  NAME",
            "TITLE_ID", "FMT", "VERSION", "ICON"
        );
        for entry in &entries {
            println!(
                "{:016x}  {:<4}  {:<10}  {:<4}  {}",
                entry.meta.title_id,
                entry.meta.format,
                if entry.meta.display_version.is_empty() {
                    "-"
                } else {
                    &entry.meta.display_version
                },
                if entry.meta.icon_jpeg.is_some() {
                    "yes"
                } else {
                    "no"
                },
                entry.meta.name,
            );
        }
        println!("Total: {} title(s)", entries.len());
        return Ok(());
    }

    if let Some(rom_path) = args.rom {
        let backend = args.backend.map_or_else(
            || match config.graphics_backend {
                GraphicsBackend::Vulkan => "vulkan".to_owned(),
                GraphicsBackend::OpenGl => "opengl".to_owned(),
            },
            |b| b.as_str().to_owned(),
        );
        let audio_backend = args.audio_backend.map_or_else(
            || config.audio_backend.clone(),
            |a| match a {
                CliAudioBackend::Cpal => "cpal".to_owned(),
                CliAudioBackend::Dummy => "dummy".to_owned(),
            },
        );
        let docked = if args.docked {
            true
        } else if args.handheld {
            false
        } else {
            config.docked_mode
        };

        let input_script_spec = args
            .input_script
            .or_else(|| std::env::var("RYUJINX_INPUT_SCRIPT").ok());
        let input_script = match input_script_spec {
            Some(ref spec) if !spec.trim().is_empty() => Some(InputScript::parse_spec(spec)?),
            _ => None,
        };
        let harness = TestHarnessConfig {
            screenshot_dir: args.screenshot_dir,
            screenshot_frames: args.screenshot_frames,
            screenshot_interval_frames: args.screenshot_interval_frames,
            screenshot_interval_ms: args.screenshot_interval_ms,
            single_screenshot: None,
            input_script,
            report_json: args.report_json,
            shot_seq_start: 0,
        };

        let opts = LaunchOptions {
            rom_path,
            update_path: args.update,
            dlc_paths: args.dlcs,
            backend,
            audio_backend,
            docked,
            fullscreen: args.fullscreen,
            exec_cap_ms: args.exec_cap_ms,
            firmware_dir: args.firmware,
            keys_dir: args.keys,
            harness,
        };

        if args.headless {
            let report = run_headless(&opts, &config, &data_dir)?;
            println!(
                "Finished {:016x} ({}) -- exit={:?}, presented_frames={}",
                report.title_id, report.title_name, report.exit_reason, report.presented_frames
            );
        } else if let Some(report) = run_windowed(&opts, &config, &data_dir)? {
            println!(
                "Exited {:016x} ({}) -- exit={:?}, presented_frames={}",
                report.title_id, report.title_name, report.exit_reason, report.presented_frames
            );
        }
        return Ok(());
    }

    run_gui(data_dir, config, args.rom_dirs, args.keys, args.firmware)
}
