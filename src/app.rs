// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Application bootstrap and mode dispatch (CLI utilities, headless runner,
//! native `winit` game window, and `iced` desktop GUI).

#![deny(unsafe_code)]

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

use crate::cli::{CliArgs, CliAspectRatio, CliAudioBackend, CliVramMode};
use crate::config::{EmulatorConfig, VramUsageModeConfig, install_firmware, install_keys};
use crate::crash_report::{
    DIAGNOSTIC_DUMP_API_URL, DISCORD_INVITE_URL, DiagnosticDumpBundle, DiagnosticDumpKind,
    RingLogLayer, clear_pending_crash_marker, configure_log_file, install_panic_hook,
    load_pending_crash_dump, set_active_session_context,
};
use crate::emulator::{
    CliOverrides, LaunchOptions, run_headless, scan_game_library, verify_rom_package,
};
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
#[allow(clippy::too_many_lines)]
pub fn run() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer())
        .with(RingLogLayer)
        .init();

    let args = CliArgs::parse();
    let (data_dir, mode) =
        EmulatorConfig::resolve_data_dir(args.root_data_dir.as_deref(), args.portable);
    configure_log_file(&data_dir);
    install_panic_hook(&data_dir);
    let mut config = EmulatorConfig::load_or_create(&data_dir, mode)?;
    if let Some(ref prof) = args.profile {
        if !prof.trim().is_empty() {
            prof.trim().clone_into(&mut config.active_profile);
        }
    }
    let cli_vsync = args.vsync_mode.map(|vsync| match vsync {
        crate::cli::CliVSyncMode::Switch => ryujinx_common::configuration::VSyncMode::Switch,
        crate::cli::CliVSyncMode::Unbounded => ryujinx_common::configuration::VSyncMode::Unbounded,
        crate::cli::CliVSyncMode::Custom => ryujinx_common::configuration::VSyncMode::Custom,
    });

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

    if let Some(ref rom_to_verify) = args.verify_rom {
        let keys_dir = config.resolve_keys_dir(&data_dir, args.keys.as_deref());
        let report = verify_rom_package(rom_to_verify, keys_dir.as_deref())?;
        println!("ROM Path:   {}", report.path.display());
        println!("Format:     {}", report.format);
        println!("Size:       {} bytes", report.file_size);
        println!(
            "Magic:      {}",
            if report.magic_valid { "OK" } else { "INVALID" }
        );
        if let Some(toc_ok) = report.toc_hash_valid {
            println!(
                "NUP TOC:    {}",
                if toc_ok { "SHA-256 OK" } else { "MISMATCH" }
            );
        }
        if let Some(pkgs) = report.nup_package_count {
            println!("Packages:   {pkgs}");
        }
        if let Some(ref meta) = report.metadata {
            println!("Title ID:   {:016x}", meta.title_id);
            println!("Title Name: {}", meta.name);
            if !meta.display_version.is_empty() {
                println!("Version:    {}", meta.display_version);
            }
        }
        println!("SHA-256:    {}", report.sha256_hex);
        if report.is_valid() {
            println!("Status:     VERIFIED OK");
            return Ok(());
        }
        for issue in &report.issues {
            eprintln!("Issue:      {issue}");
        }
        anyhow::bail!("ROM verification failed for {}", report.path.display());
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

    if args.export_dump.is_some() || args.upload_dump {
        let pending = load_pending_crash_dump(&data_dir);
        let kind = if pending.is_some() {
            DiagnosticDumpKind::CrashDump
        } else {
            DiagnosticDumpKind::BugReport
        };
        let bundle = DiagnosticDumpBundle::build(
            kind,
            &config,
            &data_dir,
            None,
            "CLI diagnostic dump export",
            true,
            pending.as_ref().map(|(_, rec)| rec),
        );
        if let Some(ref maybe_dest) = args.export_dump {
            let explicit = maybe_dest.as_deref();
            let zip_path = bundle.export_zip(&data_dir, explicit)?;
            println!("Exported sanitized diagnostic dump: {}", zip_path.display());
        }
        if args.upload_dump {
            let receipt = bundle.upload_to_portal(DIAGNOSTIC_DUMP_API_URL)?;
            clear_pending_crash_marker(&data_dir);
            println!("Uploaded Dump ID: {}", receipt.dump_id);
            println!("Viewer URL:       {}", receipt.view_url);
            println!("Expires At:       {}", receipt.expires_at);
            println!(
                "File Issue URL:   {}",
                bundle.github_issue_url(Some(&receipt))
            );
            println!("Discord Support:  {DISCORD_INVITE_URL}");
        }
        return Ok(());
    }

    if let Some(rom_path) = args.rom {
        set_active_session_context(
            None,
            rom_path.file_stem().and_then(|s| s.to_str()),
            None,
            args.backend.map(crate::cli::CliBackend::as_str),
        );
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
            bench_start_ms: args.bench_start_ms,
            bench_start_frame: args.bench_start_frame,
            frametime_csv: args.frametime_csv,
            shot_seq_start: 0,
        };

        let cli_overrides = CliOverrides {
            backend: args.backend.map(|b| b.as_str().to_owned()),
            audio_backend: args.audio_backend.map(|a| match a {
                CliAudioBackend::Cpal => "cpal".to_owned(),
                CliAudioBackend::Dummy => "dummy".to_owned(),
            }),
            docked: if args.docked {
                Some(true)
            } else if args.handheld {
                Some(false)
            } else {
                None
            },
            vsync_mode: cli_vsync,
            custom_refresh_rate: args.custom_refresh_rate,
            resolution_scale: args.resolution_scale,
            show_hud: args.show_hud.then_some(true),
            async_shaders: args.no_async_shaders.then_some(false),
            skip_draw_while_compiling: args.async_skip_draw.then_some(true),
            texture_recompression: args.texture_recompression.then_some(true),
            vram_usage_mode: args.vram_mode.map(|m| match m {
                CliVramMode::Conservative => VramUsageModeConfig::Conservative,
                CliVramMode::Balanced => VramUsageModeConfig::Balanced,
                CliVramMode::Aggressive => VramUsageModeConfig::Aggressive,
                CliVramMode::HighEnd => VramUsageModeConfig::HighEnd,
            }),
            aspect_ratio: args.aspect_ratio.map(|a| match a {
                CliAspectRatio::Fixed4x3 => ryujinx_common::configuration::AspectRatio::Fixed4x3,
                CliAspectRatio::Fixed16x9 => ryujinx_common::configuration::AspectRatio::Fixed16x9,
                CliAspectRatio::Fixed16x10 => {
                    ryujinx_common::configuration::AspectRatio::Fixed16x10
                }
                CliAspectRatio::Fixed21x9 => ryujinx_common::configuration::AspectRatio::Fixed21x9,
                CliAspectRatio::Fixed32x9 => ryujinx_common::configuration::AspectRatio::Fixed32x9,
                CliAspectRatio::Stretched => ryujinx_common::configuration::AspectRatio::Stretched,
            }),
            dram_size_gib: args.dram_size,
            rtc_offset_secs: args.rtc_offset,
            audio_time_stretching: args.no_audio_stretch.then_some(false),
            audio_output_device: args.audio_device,
            gdb_port: args.gdb_port,
            amiibo_path: args.amiibo,
            enable_all_cheats: args.enable_cheats,
        };

        let opts = LaunchOptions {
            rom_path,
            update_path: args.update,
            dlc_paths: args.dlcs,
            fullscreen: args.fullscreen,
            exec_cap_ms: args.exec_cap_ms,
            firmware_dir: args.firmware,
            keys_dir: args.keys,
            harness,
            cli_overrides,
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

    run_gui(
        data_dir,
        config,
        args.rom_dirs,
        args.keys,
        args.firmware,
        args.big_picture,
    )
}
