// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Build script for the `switchemu` binary.
//!
//! - Embeds compile-time release channel, nightly tag, and Git SHA identity
//!   (`SWITCHEMU_BUILD_CHANNEL`, `SWITCHEMU_NIGHTLY_TAG`, `SWITCHEMU_GIT_SHA`)
//!   without altering `CARGO_PKG_VERSION` / `--version` output.
//! - Increases the Windows MSVC main-thread stack to 8 MiB (matching Linux).
//! - Embeds the multi-resolution `SwitchEmu` application icon (`assets/branding/icon.ico`)
//!   and `VS_VERSION_INFO` metadata into `switchemu.exe` on Windows targets so File
//!   Explorer, the Taskbar, UAC/SmartScreen, and Details properties display proper
//!   branding without requiring external crates.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/branding/icon.ico");
    emit_build_identity();

    // Match Linux's default 8 MiB main-thread stack on Windows MSVC (which
    // defaults to 1 MiB and overflows in unoptimized debug builds during
    // ServiceHost/Cranelift initialization).
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_windows_resources();
    }
}

fn emit_build_identity() {
    println!("cargo:rerun-if-env-changed=SWITCHEMU_BUILD_CHANNEL");
    println!("cargo:rerun-if-env-changed=SWITCHEMU_NIGHTLY_TAG");
    println!("cargo:rerun-if-env-changed=SWITCHEMU_GIT_SHA");

    let nightly_tag = env::var("SWITCHEMU_NIGHTLY_TAG")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !s.contains(['\r', '\n']))
        .unwrap_or_default();

    let channel_env = env::var("SWITCHEMU_BUILD_CHANNEL")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    let build_channel = match channel_env.as_deref() {
        Some("stable") => "stable",
        Some("nightly") => "nightly",
        _ if !nightly_tag.is_empty() => "nightly",
        _ => "stable",
    };

    let git_sha = env::var("SWITCHEMU_GIT_SHA")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && !s.contains(['\r', '\n']))
        .or_else(resolve_git_short_sha)
        .unwrap_or_default();

    println!("cargo:rustc-env=SWITCHEMU_BUILD_CHANNEL={build_channel}");
    println!("cargo:rustc-env=SWITCHEMU_NIGHTLY_TAG={nightly_tag}");
    println!("cargo:rustc-env=SWITCHEMU_GIT_SHA={git_sha}");
}

fn resolve_git_short_sha() -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "--short=9", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .to_ascii_lowercase();
    if sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(sha)
    } else {
        None
    }
}

fn embed_windows_resources() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let icon_path = manifest_dir
        .join("assets")
        .join("branding")
        .join("icon.ico");
    if !icon_path.is_file() {
        panic!("missing Windows application icon: {}", icon_path.display());
    }

    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.6.0".to_owned());
    let (major, minor, patch) = parse_version_triplet(&version);
    let icon_rc_path = icon_path.to_string_lossy().replace('\\', "\\\\");

    let rc_content = format!(
        "1 ICON \"{icon_rc_path}\"\n\
         1 VERSIONINFO\n\
         FILEVERSION {major},{minor},{patch},0\n\
         PRODUCTVERSION {major},{minor},{patch},0\n\
         FILEFLAGSMASK 0x3fL\n\
         FILEFLAGS 0x0L\n\
         FILEOS 0x40004L\n\
         FILETYPE 0x1L\n\
         FILESUBTYPE 0x0L\n\
         BEGIN\n\
             BLOCK \"StringFileInfo\"\n\
             BEGIN\n\
                 BLOCK \"040904b0\"\n\
                 BEGIN\n\
                     VALUE \"CompanyName\", \"Randy Northrup\\0\"\n\
                     VALUE \"FileDescription\", \"SwitchEmu - Nintendo Switch & Switch 2 Emulator\\0\"\n\
                     VALUE \"FileVersion\", \"{version}\\0\"\n\
                     VALUE \"InternalName\", \"switchemu\\0\"\n\
                     VALUE \"LegalCopyright\", \"Copyright (c) 2026 Randy Northrup\\0\"\n\
                     VALUE \"OriginalFilename\", \"switchemu.exe\\0\"\n\
                     VALUE \"ProductName\", \"SwitchEmu\\0\"\n\
                     VALUE \"ProductVersion\", \"{version}\\0\"\n\
                 END\n\
             END\n\
             BLOCK \"VarFileInfo\"\n\
             BEGIN\n\
                 VALUE \"Translation\", 0x0409, 1200\n\
             END\n\
         END\n"
    );

    let rc_path = out_dir.join("switchemu.rc");
    fs::write(&rc_path, rc_content).expect("write switchemu.rc");

    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let res_path = out_dir.join(if is_msvc {
        "switchemu.res"
    } else {
        "switchemu_res.o"
    });

    compile_rc(&rc_path, &res_path, is_msvc);
    println!("cargo:rustc-link-arg-bin=switchemu={}", res_path.display());
}

fn parse_version_triplet(ver: &str) -> (u16, u16, u16) {
    let core = ver.split('-').next().unwrap_or(ver);
    let mut parts = core.split('.').map(|s| s.parse::<u16>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    let patch = parts.next().unwrap_or(0);
    (major, minor, patch)
}

fn compile_rc(rc_path: &Path, res_path: &Path, is_msvc: bool) {
    if is_msvc {
        let rc_exe = find_rc_exe()
            .expect("failed to locate Windows SDK rc.exe (or llvm-rc) to embed switchemu.exe icon");
        let status = Command::new(&rc_exe)
            .arg("/nologo")
            .arg("/fo")
            .arg(res_path)
            .arg(rc_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", rc_exe.display()));
        assert!(
            status.success(),
            "{} failed with status {status}",
            rc_exe.display()
        );
    } else {
        let windres = find_in_path(&["x86_64-w64-mingw32-windres", "windres", "llvm-windres"])
            .expect("failed to locate windres to embed switchemu.exe icon");
        let status = Command::new(&windres)
            .args(["-O", "coff", "-o"])
            .arg(res_path)
            .arg(rc_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", windres.display()));
        assert!(
            status.success(),
            "{} failed with status {status}",
            windres.display()
        );
    }
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Some(p) = find_in_path(&["rc.exe", "rc", "llvm-rc.exe", "llvm-rc"]) {
        return Some(p);
    }
    let arch_dir = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86") => "x86",
        _ => "x64",
    };
    for root in [
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ] {
        let bin_dir = Path::new(root);
        let Ok(entries) = fs::read_dir(bin_dir) else {
            continue;
        };
        let mut versions: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for ver_dir in versions.into_iter().rev() {
            let candidate = ver_dir.join(arch_dir).join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
