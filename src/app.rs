// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Application bootstrap and mode dispatch (CLI utilities, headless runner,
//! native `winit` game window, and `iced` desktop GUI).

#![deny(unsafe_code)]

use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

use crate::cli::{CliArgs, CliAspectRatio, CliAudioBackend, CliUpdateChannel, CliVramMode};
use crate::config::{
    EmulatorConfig, VramUsageModeConfig, install_cheat_archive_zip, install_firmware, install_keys,
};
use crate::crash_report::{
    DIAGNOSTIC_DUMP_API_URL, DISCORD_INVITE_URL, DiagnosticDumpBundle, DiagnosticDumpKind,
    RingLogLayer, clear_pending_crash_marker, configure_log_file, install_panic_hook,
    load_pending_crash_dump, set_active_session_context,
};
use crate::emulator::{
    CliOverrides, LaunchOptions, quick_rom_title_id, run_headless, scan_game_library,
    verify_rom_package,
};
use crate::gui::{GuiLaunchOptions, run_gui};
use crate::save_manager::{
    backup_title_save_to_zip, import_title_save_from_path, inspect_title_save, list_installed_saves,
};
use crate::shader_precompile::{
    CacheClassification, HostShaderEnvironment, NO_CACHE_EXPLANATION, TitlePrecompileOutcome,
    classify_title_cache, discover_precompile_targets, export_portable_shader_cache,
    import_portable_shader_cache, precompile_titles, resolve_single_target,
};
use crate::test_harness::{InputScript, TestHarnessConfig};
use crate::updater::{
    InstallWritability, UpdateCheckOutcome, check_for_updates_for_channel,
    cleanup_previous_update_artifacts_for_current_exe, current_build_info,
    download_and_apply_update,
};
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
    // Attach to parent terminal on Windows only when invoked with CLI flags so
    // double-clicking the executable opens straight into the GUI with no console.
    ryujinx_common::system_interop::attach_parent_console_if_cli();

    // Before anything else: it needs a process without other threads, and the driver only
    // looks at the environment when Vulkan is loaded.
    let nvidia_cache_configured =
        ryujinx_common::system_interop::configure_nvidia_shader_cache_env();

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,cranelift_jit=warn,cranelift_codegen=warn"));
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer())
        .with(RingLogLayer)
        .init();
    if !nvidia_cache_configured {
        tracing::warn!("Too late to configure the shader disk cache of the NVIDIA driver.");
    }

    // Silently remove any `.old` backups or staging leftovers from a prior self-update.
    cleanup_previous_update_artifacts_for_current_exe();

    let args = CliArgs::parse();
    let (data_dir, mode) =
        EmulatorConfig::resolve_data_dir(args.root_data_dir.as_deref(), args.portable);
    configure_log_file(&data_dir);
    install_panic_hook(&data_dir);
    let mut config = EmulatorConfig::load_or_create(&data_dir, mode)?;
    let update_channel_override = args.update_channel.map(CliUpdateChannel::to_channel);
    let effective_update_channel = update_channel_override.unwrap_or(config.update_channel);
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

    if let Some(ref cheats_zip) = args.import_cheats {
        let rep = install_cheat_archive_zip(cheats_zip, &data_dir, None)?;
        println!(
            "Imported cheat archive {}: {} cheat file(s) ({} Switch 2, {} Switch 1 titles) and {} .pchtxt patch(es)",
            cheats_zip.display(),
            rep.cheat_files_installed,
            rep.switch2_titles,
            rep.switch1_titles,
            rep.patch_files_installed,
        );
        return Ok(());
    }

    if args.list_saves {
        let slots = list_installed_saves(&data_dir);
        println!(
            "{:<16}  {:<16}  {:<9}  {:>6}  {:>12}  COMMITTED_DIR",
            "SAVE_DATA_ID", "TITLE_ID", "TYPE", "FILES", "BYTES"
        );
        for s in &slots {
            println!(
                "{:016x}  {:016x}  {:<9}  {:>6}  {:>12}  {}",
                s.save_data_id,
                s.program_id,
                s.type_label(),
                s.file_count,
                s.total_bytes,
                s.committed_dir.display(),
            );
        }
        println!("Total: {} indexed user save slot(s)", slots.len());
        return Ok(());
    }

    if args.import_save.is_some() || args.export_save.is_some() || args.inspect_save {
        let tid = resolve_save_target_title_id(
            args.save_title.as_deref(),
            args.rom.as_deref(),
            &config,
            &data_dir,
            args.keys.as_deref(),
        )?;
        if let Some(ref src) = args.import_save {
            let rep = import_title_save_from_path(&data_dir, tid, src, args.device_save)?;
            println!(
                "Imported {} save file(s) ({} bytes) into SaveDataStore slot {:016x} for {:016x} (unwrapped {} wrapper dir(s)) -> {}",
                rep.files_imported,
                rep.bytes_imported,
                rep.save_data_id,
                rep.title_id,
                rep.wrappers_unwrapped,
                rep.committed_dir.display(),
            );
            if let Some(ref bak) = rep.pre_import_backup {
                println!("Pre-import backup saved to {}", bak.display());
            }
        }
        if let Some(ref maybe_dest) = args.export_save {
            let (dest, count) = backup_title_save_to_zip(&data_dir, tid, maybe_dest.as_deref())?;
            println!(
                "Exported {count} save file(s) for {tid:016x} to {}",
                dest.display()
            );
        }
        if args.inspect_save {
            let info = inspect_title_save(&data_dir, tid)?;
            println!(
                "Save Inspection: title={:016x} slot={:016x} type={} total_bytes={} dir={}",
                info.title_id,
                info.save_data_id,
                info.save_type,
                info.total_bytes,
                info.committed_dir.display(),
            );
            for f in &info.files {
                println!(
                    "  {:<44} {:>10} B  [{}]  sha256={}  hdr={}",
                    f.rel_path, f.size, f.detected_format, f.sha256_short, f.header_hex
                );
            }
        }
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

    if args.export_shader_cache.is_some()
        || args.import_shader_cache.is_some()
        || args.shader_cache_status
        || args.precompile_shaders.is_some()
        || args.precompile_title.is_some()
    {
        return run_shader_cache_cli(&args, &config, &data_dir);
    }

    if args.check_update {
        let running = current_build_info();
        match check_for_updates_for_channel(effective_update_channel)? {
            UpdateCheckOutcome::UpToDate {
                latest,
                channel,
                latest_tag,
                ..
            } => {
                let latest_label = latest_tag.unwrap_or_else(|| format!("v{latest}"));
                println!("Update Channel:  {channel}");
                println!("Current Build:   {}", running.display_label());
                println!("Latest Build:    {latest_label}");
                println!("Status:          Up to date");
            }
            UpdateCheckOutcome::UpdateAvailable(info) => {
                println!("Update Channel:  {}", info.channel);
                println!("Current Build:   {}", info.current_label);
                if info.is_nightly() {
                    println!("Latest Nightly:  {} (Pre-Release)", info.target_label());
                } else {
                    println!("Latest Version:  v{} ({})", info.latest, info.tag_name);
                }
                println!("Source:          {}", info.source_label);
                match info.asset {
                    Some(ref asset) => {
                        println!("Platform Asset:  {} ({} bytes)", asset.name, asset.size);
                    }
                    None => println!("Platform Asset:  Not available for this OS/arch"),
                }
                println!(
                    "SHA-256 Sums:    {}",
                    if info.checksums_asset.is_some() {
                        "Available (SHA256SUMS.txt)"
                    } else {
                        "Missing (self-update refused)"
                    }
                );
                match info.writability {
                    InstallWritability::Writable => {
                        println!("Install Dir:     Writable (in-place self-update supported)");
                    }
                    InstallWritability::ReadOnly { ref reason, .. } => {
                        println!("Install Dir:     Read-only ({reason})");
                    }
                }
                println!("Release Page:    {}", info.html_url);
                let notes = info.release_notes.trim();
                if !notes.is_empty() {
                    println!("\nRelease Notes:");
                    for line in notes.lines().take(15) {
                        println!("  {line}");
                    }
                    if notes.lines().count() > 15 {
                        println!("  ... (see full notes at {})", info.html_url);
                    }
                }
            }
        }
        return Ok(());
    }

    if args.self_update {
        let running = current_build_info();
        match check_for_updates_for_channel(effective_update_channel)? {
            UpdateCheckOutcome::UpToDate {
                latest,
                channel,
                latest_tag,
                ..
            } => {
                let latest_label = latest_tag.unwrap_or_else(|| format!("v{latest}"));
                println!(
                    "SwitchEmu {} is already up to date on {channel} (latest: {latest_label}).",
                    running.display_label()
                );
            }
            UpdateCheckOutcome::UpdateAvailable(info) => {
                println!(
                    "Update available [{}]: SwitchEmu {} -> {} (via {})",
                    info.channel,
                    info.current_label,
                    info.target_label(),
                    info.source_label
                );
                let applied = download_and_apply_update(&info, |stage| {
                    println!("  {stage}");
                })?;
                println!("Verified SHA-256: {}", applied.verified_sha256);
                println!(
                    "Updated SwitchEmu {} -> {} successfully ({} file(s) installed). Restart SwitchEmu to launch the new build.",
                    info.current_label,
                    applied.target_label(),
                    applied.files_installed.len()
                );
            }
        }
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
            .or_else(|| std::env::var("SWITCHEMU_INPUT_SCRIPT").ok())
            .or_else(|| std::env::var("RYUJINX_INPUT_SCRIPT").ok());
        let input_script = match input_script_spec {
            Some(ref spec) if !spec.trim().is_empty() => Some(InputScript::parse_spec(spec)?),
            _ => None,
        };
        let record_input_script = args
            .record_input_script
            .or_else(|| {
                std::env::var_os("SWITCHEMU_RECORD_INPUT_SCRIPT")
                    .filter(|v| !v.is_empty())
                    .map(std::path::PathBuf::from)
            })
            .or_else(|| {
                std::env::var_os("RYUJINX_RECORD_INPUT_SCRIPT")
                    .filter(|v| !v.is_empty())
                    .map(std::path::PathBuf::from)
            });
        let harness = TestHarnessConfig {
            screenshot_dir: args.screenshot_dir,
            screenshot_frames: args.screenshot_frames,
            screenshot_interval_frames: args.screenshot_interval_frames,
            screenshot_interval_ms: args.screenshot_interval_ms,
            single_screenshot: None,
            input_script,
            record_input_script,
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
            target_4k: args.native_4k.then_some(true),
            auto_performance_tune: args.auto_tune.then_some(true),
            auto_target_fps: args.auto_target_fps,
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
        } else if let Some(report) = run_windowed(&opts, &config, &data_dir)
            // The desktop UI refers to the log file, and may have no console to print to.
            .inspect_err(|err| tracing::error!(error = %format!("{err:#}"), "session failed"))?
        {
            println!(
                "Exited {:016x} ({}) -- exit={:?}, presented_frames={}",
                report.title_id, report.title_name, report.exit_reason, report.presented_frames
            );
        }
        return Ok(());
    }

    let mut relaunch_args = Vec::new();
    if args.portable {
        relaunch_args.push("--portable".to_owned());
    } else if let Some(ref custom_dir) = args.root_data_dir {
        relaunch_args.push("--root-data-dir".to_owned());
        relaunch_args.push(custom_dir.display().to_string());
    }

    run_gui(GuiLaunchOptions {
        data_dir,
        config,
        extra_rom_dirs: args.rom_dirs,
        cli_keys: args.keys,
        cli_firmware: args.firmware,
        start_big_picture: args.big_picture,
        relaunch_args,
        update_channel_override,
    })
}

fn resolve_save_target_title_id(
    save_title: Option<&str>,
    rom: Option<&std::path::Path>,
    config: &EmulatorConfig,
    data_dir: &std::path::Path,
    cli_keys: Option<&std::path::Path>,
) -> Result<u64> {
    if let Some(spec) = save_title {
        let trimmed = spec
            .trim()
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        if trimmed.len() == 16 {
            if let Ok(tid) = u64::from_str_radix(trimmed, 16) {
                return Ok(tid);
            }
        }
        let p = std::path::Path::new(spec);
        if p.is_file() {
            let keys_dir = config.resolve_keys_dir(data_dir, cli_keys);
            return quick_rom_title_id(p, keys_dir.as_deref());
        }
        anyhow::bail!("--save-title must be a 16-hex Title ID or valid ROM path, got '{spec}'");
    }
    if let Some(rom_path) = rom {
        let keys_dir = config.resolve_keys_dir(data_dir, cli_keys);
        return quick_rom_title_id(rom_path, keys_dir.as_deref());
    }
    anyhow::bail!("specify --save-title <16-HEX-TID-OR-ROM> (or pass a ROM path)")
}

#[allow(clippy::too_many_lines)]
fn run_shader_cache_cli(
    args: &CliArgs,
    config: &EmulatorConfig,
    data_dir: &std::path::Path,
) -> Result<()> {
    let single_spec = args
        .precompile_title
        .as_deref()
        .or_else(|| {
            args.precompile_shaders
                .as_ref()
                .and_then(|opt| opt.as_deref())
        })
        .or(args.save_title.as_deref())
        .or_else(|| args.rom.as_deref().and_then(std::path::Path::to_str));

    if let Some(ref dest_zip) = args.export_shader_cache {
        let spec = single_spec.ok_or_else(|| {
            anyhow::anyhow!(
                "specify a Title ID or ROM path via --precompile-title <TID_OR_ROM> for --export-shader-cache"
            )
        })?;
        let target = resolve_single_target(spec, config, data_dir, args.keys.as_deref())?;
        let rep = export_portable_shader_cache(
            data_dir,
            target.title_id,
            Some(&target.title_name),
            dest_zip,
        )?;
        println!(
            "Exported portable SwitchEmu shader cache for {:016x} ({}): {} shader(s), {} bytes -> {}",
            rep.title_id,
            target.title_name,
            rep.program_count,
            rep.bytes_written,
            rep.dest_path.display()
        );
        if args.import_shader_cache.is_none()
            && !args.shader_cache_status
            && args.precompile_shaders.is_none()
        {
            return Ok(());
        }
    }

    if let Some(ref src_zip) = args.import_shader_cache {
        let spec = single_spec.ok_or_else(|| {
            anyhow::anyhow!(
                "specify a Title ID or ROM path via --precompile-title <TID_OR_ROM> for --import-shader-cache"
            )
        })?;
        let target = resolve_single_target(spec, config, data_dir, args.keys.as_deref())?;
        let rep = import_portable_shader_cache(data_dir, target.title_id, src_zip)?;
        println!(
            "Imported portable SwitchEmu shader cache for {:016x} ({}): {} shader(s), {} bytes installed.",
            rep.title_id, target.title_name, rep.program_count, rep.bytes_imported
        );
        if args.precompile_shaders.is_none() && !args.shader_cache_status {
            println!(
                "Next step: run `switchemu --precompile-title {:016x}` to pre-compile these shaders for your local GPU.",
                rep.title_id
            );
            return Ok(());
        }
    }

    let dirs = if args.rom_dirs.is_empty() {
        config.game_dirs.clone()
    } else {
        args.rom_dirs.clone()
    };
    let keys_dir = config.resolve_keys_dir(data_dir, args.keys.as_deref());
    let targets = if let Some(spec) = single_spec {
        vec![resolve_single_target(
            spec,
            config,
            data_dir,
            args.keys.as_deref(),
        )?]
    } else {
        discover_precompile_targets(data_dir, &dirs, keys_dir.as_deref(), None)
    };

    if args.shader_cache_status {
        let env = HostShaderEnvironment::probe_vulkan()?;
        println!(
            "SwitchEmu Shader Cache Status — GPU: {} (Vulkan driver {:#x}, SwitchEmu v{})",
            env.device_name, env.driver_version, env.switchemu_version
        );
        println!(
            "{:<16}  {:<14}  {:>8}  {:>10}  DETAILS / NAME",
            "TITLE_ID", "STATUS", "SHADERS", "SIZE"
        );
        let mut up_to_date = 0usize;
        let mut needs_compile = 0usize;
        let mut no_cache = 0usize;
        for target in &targets {
            match classify_title_cache(data_dir, target.title_id, &env, args.force_precompile) {
                CacheClassification::NoCache => {
                    no_cache += 1;
                    println!(
                        "{:016x}  {:<14}  {:>8}  {:>10}  {}",
                        target.title_id, "NO CACHE", "-", "-", target.title_name
                    );
                }
                CacheClassification::UpToDate {
                    program_count,
                    total_bytes,
                } => {
                    up_to_date += 1;
                    println!(
                        "{:016x}  {:<14}  {:>8}  {:>9}K  {}",
                        target.title_id,
                        "UP TO DATE",
                        program_count,
                        total_bytes / 1024,
                        target.title_name
                    );
                }
                CacheClassification::NeedsCompile {
                    program_count,
                    total_bytes,
                    reason,
                } => {
                    needs_compile += 1;
                    println!(
                        "{:016x}  {:<14}  {:>8}  {:>9}K  {} [{}]",
                        target.title_id,
                        reason.badge_label(),
                        program_count,
                        total_bytes / 1024,
                        target.title_name,
                        reason.label()
                    );
                }
            }
        }
        println!(
            "Summary: {up_to_date} up to date, {needs_compile} need pre-compile/rebuild, {no_cache} no cache yet."
        );
        if no_cache > 0 {
            println!("Note: {NO_CACHE_EXPLANATION}");
        }
        if args.precompile_shaders.is_none() {
            return Ok(());
        }
    }

    println!(
        "SwitchEmu Offline Shader Pre-Compiler — {} title(s), force={}",
        targets.len(),
        args.force_precompile
    );
    let mut last_print = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    let summary = precompile_titles(
        data_dir,
        config,
        &targets,
        args.force_precompile,
        &Arc::new(AtomicBool::new(false)),
        move |p| {
            let is_boundary = p.compiled == 0 || p.compiled >= p.total_shaders;
            if is_boundary || last_print.elapsed() >= Duration::from_millis(120) {
                print!(
                    "\r[{}/{}] {} — {} ({}/{})          ",
                    p.game_idx,
                    p.total_games,
                    p.title_name,
                    p.stage_label,
                    p.compiled,
                    p.total_shaders
                );
                let _ = std::io::stdout().flush();
                last_print = Instant::now();
            }
        },
    )?;
    println!();

    for (tid, name, outcome) in &summary.per_title {
        match outcome {
            TitlePrecompileOutcome::Compiled {
                shaders_compiled,
                errors,
                elapsed_ms,
            } => {
                println!(
                    "  [COMPILED]   {tid:016x}  {name} ({shaders_compiled} shaders, {errors} error(s), {:.1}s)",
                    Duration::from_millis(*elapsed_ms).as_secs_f64()
                );
            }
            TitlePrecompileOutcome::UpToDate { shaders } => {
                println!("  [UP TO DATE] {tid:016x}  {name} ({shaders} shaders)");
            }
            TitlePrecompileOutcome::NoCache => {
                println!("  [NO CACHE]   {tid:016x}  {name} (Play or import portable cache)");
            }
            TitlePrecompileOutcome::Cancelled {
                shaders_done,
                total_shaders,
            } => {
                println!(
                    "  [CANCELLED]  {tid:016x}  {name} ({shaders_done}/{total_shaders} shaders)"
                );
            }
            TitlePrecompileOutcome::Failed { error } => {
                eprintln!("  [FAILED]     {tid:016x}  {name} — {error}");
            }
        }
    }

    println!(
        "\nShader Pre-compile Summary ({:.1}s):",
        Duration::from_millis(summary.elapsed_ms).as_secs_f64()
    );
    println!("  Compiled:    {}", summary.compiled);
    println!("  Up to Date:  {}", summary.up_to_date);
    println!(
        "  No Cache:    {}  (Play or import to build)",
        summary.no_cache
    );
    if summary.cancelled > 0 {
        println!("  Cancelled:   {}", summary.cancelled);
    }
    println!("  Failed:      {}", summary.failed);
    if summary.no_cache > 0 {
        println!("\nNote: {NO_CACHE_EXPLANATION}");
    }

    if summary.failed == 0 {
        Ok(())
    } else {
        anyhow::bail!(
            "shader pre-compilation failed for {} title(s)",
            summary.failed
        )
    }
}
