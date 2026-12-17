// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Unified save-data backup/restore (`.zip`) and cross-emulator migration
//! utilities (Ryubing/Ryujinx, Eden, Yuzu, Citron, Sudachi).

#![deny(unsafe_code)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

use crate::config::{EmulatorConfig, install_firmware, install_keys};

/// Supported sibling Switch emulators for one-click save, key, and firmware sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalEmulatorKind {
    /// Upstream C# Ryujinx / Ryubing (`%APPDATA%\Ryujinx`).
    Ryujinx,
    /// Eden (`%APPDATA%\eden`).
    Eden,
    /// Yuzu (`%APPDATA%\yuzu`).
    Yuzu,
    /// Citron (`%APPDATA%\citron`).
    Citron,
    /// Sudachi (`%APPDATA%\sudachi`).
    Sudachi,
}

impl ExternalEmulatorKind {
    /// Human-readable display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ryujinx => "Ryujinx / Ryubing",
            Self::Eden => "Eden",
            Self::Yuzu => "Yuzu",
            Self::Citron => "Citron",
            Self::Sudachi => "Sudachi",
        }
    }

    const fn folder_name(self) -> &'static str {
        match self {
            Self::Ryujinx => "Ryujinx",
            Self::Eden => "eden",
            Self::Yuzu => "yuzu",
            Self::Citron => "citron",
            Self::Sudachi => "sudachi",
        }
    }

    const fn uses_nand_layout(self) -> bool {
        !matches!(self, Self::Ryujinx)
    }
}

/// One detected sibling Switch emulator data directory on the host machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalEmulatorInstall {
    /// Emulator family.
    pub kind: ExternalEmulatorKind,
    /// Root user data folder on disk.
    pub root_dir: PathBuf,
    /// Whether `prod.keys` is present.
    pub has_keys: bool,
    /// Whether firmware `.nca` files are present.
    pub has_firmware: bool,
    /// Whether a user save root directory exists.
    pub has_saves: bool,
}

impl ExternalEmulatorInstall {
    /// Inspects `root_dir` for keys, firmware, and saves.
    #[must_use]
    pub fn inspect(kind: ExternalEmulatorKind, root_dir: PathBuf) -> Option<Self> {
        if !root_dir.is_dir() {
            return None;
        }
        let keys_dir = Self::keys_dir_for(kind, &root_dir);
        let fw_dir = Self::firmware_dir_for(kind, &root_dir);
        let save_root = Self::save_root_for(kind, &root_dir);
        Some(Self {
            kind,
            root_dir,
            has_keys: keys_dir.join("prod.keys").is_file(),
            has_firmware: fw_dir.is_dir(),
            has_saves: save_root.is_dir(),
        })
    }

    /// Directory containing `prod.keys` inside this external emulator install.
    #[must_use]
    pub fn keys_dir(&self) -> PathBuf {
        Self::keys_dir_for(self.kind, &self.root_dir)
    }

    /// Directory containing unpacked firmware `.nca` files.
    #[must_use]
    pub fn firmware_dir(&self) -> PathBuf {
        Self::firmware_dir_for(self.kind, &self.root_dir)
    }

    /// Root directory containing user save data.
    #[must_use]
    pub fn save_root(&self) -> PathBuf {
        Self::save_root_for(self.kind, &self.root_dir)
    }

    fn keys_dir_for(kind: ExternalEmulatorKind, root: &Path) -> PathBuf {
        if kind.uses_nand_layout() {
            root.join("keys")
        } else {
            root.join("system")
        }
    }

    fn firmware_dir_for(kind: ExternalEmulatorKind, root: &Path) -> PathBuf {
        if kind.uses_nand_layout() {
            root.join("nand/system/Contents/registered")
        } else {
            root.join("bis/system/Contents/registered")
        }
    }

    fn save_root_for(kind: ExternalEmulatorKind, root: &Path) -> PathBuf {
        if kind.uses_nand_layout() {
            root.join("nand/user/save")
        } else {
            root.join("bis/user/save")
        }
    }
}

/// Auto-detects sibling Switch emulators (Ryubing/Ryujinx, Eden, Yuzu, Citron,
/// Sudachi) installed in standard OS user-data directories, excluding `current_data_dir`.
#[must_use]
pub fn detect_external_emulators(current_data_dir: &Path) -> Vec<ExternalEmulatorInstall> {
    let mut bases = Vec::new();
    #[cfg(windows)]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        bases.push(PathBuf::from(appdata));
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            bases.push(PathBuf::from(xdg));
        }
        if let Some(xdg_cfg) = std::env::var_os("XDG_CONFIG_HOME") {
            bases.push(PathBuf::from(xdg_cfg));
        }
        if let Some(home) = std::env::var_os("HOME") {
            let h = PathBuf::from(home);
            bases.push(h.join(".local/share"));
            bases.push(h.join(".config"));
        }
    }

    let current_canon = std::fs::canonicalize(current_data_dir).ok();
    let mut found = Vec::new();
    for kind in [
        ExternalEmulatorKind::Ryujinx,
        ExternalEmulatorKind::Eden,
        ExternalEmulatorKind::Yuzu,
        ExternalEmulatorKind::Citron,
        ExternalEmulatorKind::Sudachi,
    ] {
        for base in &bases {
            let candidate = base.join(kind.folder_name());
            if let (Some(cur), Ok(cand_canon)) = (&current_canon, std::fs::canonicalize(&candidate))
            {
                if cur == &cand_canon {
                    continue;
                }
            }
            if let Some(install) = ExternalEmulatorInstall::inspect(kind, candidate) {
                if !found
                    .iter()
                    .any(|e: &ExternalEmulatorInstall| e.root_dir == install.root_dir)
                {
                    found.push(install);
                }
            }
        }
    }
    found
}

/// Directory storing timestamped per-title `.zip` save backups.
#[must_use]
pub fn save_backups_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("backups/saves")
}

/// Returns `(file_count, total_bytes)` currently stored in a title's save folder.
#[must_use]
pub fn save_dir_stats(data_dir: &Path, title_id: u64) -> (usize, u64) {
    let dir = EmulatorConfig::title_saves_dir(data_dir, title_id);
    dir_stats(&dir)
}

fn dir_stats(dir: &Path) -> (usize, u64) {
    if !dir.is_dir() {
        return (0, 0);
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(meta) = entry.metadata() {
                files += 1;
                bytes = bytes.saturating_add(meta.len());
            }
        }
    }
    (files, bytes)
}

/// Backs up a title's save directory (`<data_dir>/bis/user/save/<tid16_hex>`)
/// to a compressed `.zip` archive, returning `(archive_path, archived_file_count)`.
///
/// # Errors
///
/// Returns an error if no save data exists or archive creation fails.
pub fn backup_title_save_to_zip(
    data_dir: &Path,
    title_id: u64,
    explicit_dest: Option<&Path>,
) -> Result<(PathBuf, usize)> {
    let save_dir = EmulatorConfig::title_saves_dir(data_dir, title_id);
    anyhow::ensure!(
        save_dir.is_dir(),
        "no save directory found for {title_id:016x} at {}",
        save_dir.display()
    );

    let dest = if let Some(p) = explicit_dest {
        p.to_path_buf()
    } else {
        let dir = save_backups_dir(data_dir);
        std::fs::create_dir_all(&dir)?;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        dir.join(format!("{title_id:016x}_{ts}.zip"))
    };
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = std::fs::File::create(&dest)
        .with_context(|| format!("create save backup {}", dest.display()))?;
    let mut zip = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    let mut count = 0usize;
    let mut stack = vec![save_dir.clone()];
    let mut buf = Vec::new();
    while let Some(cur) = stack.pop() {
        for entry in std::fs::read_dir(&cur)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let rel = path
                .strip_prefix(&save_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            zip.start_file(&rel, opts)?;
            buf.clear();
            std::fs::File::open(&path)?.read_to_end(&mut buf)?;
            zip.write_all(&buf)?;
            count += 1;
        }
    }
    zip.finish()?;
    anyhow::ensure!(count > 0, "save directory {} is empty", save_dir.display());
    Ok((dest, count))
}

/// Restores a title's save directory from a `.zip` archive created by
/// [`backup_title_save_to_zip`] (creating a conflict-safe pre-restore backup
/// automatically when existing save files are present).
///
/// # Errors
///
/// Returns an error if reading or extracting the `.zip` archive fails.
pub fn restore_title_save_from_zip(
    data_dir: &Path,
    title_id: u64,
    src_zip: &Path,
) -> Result<usize> {
    let save_dir = EmulatorConfig::title_saves_dir(data_dir, title_id);
    if dir_stats(&save_dir).0 > 0 {
        // Conflict-safe automatic snapshot before overwriting existing save data.
        let _ = backup_title_save_to_zip(data_dir, title_id, None);
    }

    let file = std::fs::File::open(src_zip)
        .with_context(|| format!("open save zip {}", src_zip.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("read save zip {}", src_zip.display()))?;

    std::fs::create_dir_all(&save_dir)?;
    let mut restored = 0usize;
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx)?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out_path = save_dir.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = std::fs::File::create(&out_path)?;
        std::io::copy(&mut entry, &mut out)?;
        restored += 1;
    }
    Ok(restored)
}

/// Deletes a title's save directory cleanly, returning `true` if a folder existed.
///
/// # Errors
///
/// Returns an error if filesystem removal fails.
pub fn delete_title_save(data_dir: &Path, title_id: u64) -> Result<bool> {
    let save_dir = EmulatorConfig::title_saves_dir(data_dir, title_id);
    if !save_dir.is_dir() {
        return Ok(false);
    }
    std::fs::remove_dir_all(&save_dir)
        .with_context(|| format!("delete save dir {}", save_dir.display()))?;
    Ok(true)
}

/// Imports `prod.keys`/`title.keys` and firmware `.nca` files from a detected
/// sibling Switch emulator into `data_dir`, returning `(keys_installed, fw_nca_count)`.
///
/// # Errors
///
/// Returns an error if copying keys or firmware fails.
pub fn import_keys_and_firmware(
    ext: &ExternalEmulatorInstall,
    data_dir: &Path,
) -> Result<(bool, usize)> {
    let mut keys_ok = false;
    let mut fw_count = 0usize;
    if ext.has_keys {
        install_keys(&ext.keys_dir(), data_dir)?;
        keys_ok = true;
    }
    if ext.has_firmware {
        let (_, n) = install_firmware(&ext.firmware_dir(), data_dir)?;
        fw_count = n;
    }
    Ok((keys_ok, fw_count))
}

/// Finds a title's save directory inside an external emulator installation
/// (supports both Ryujinx `bis/user/save/<tid>` and Yuzu/Eden/Citron/Sudachi
/// `nand/user/save/0000000000000000/<user_uid>/<tid>` layouts).
#[must_use]
pub fn find_external_title_save(ext: &ExternalEmulatorInstall, title_id: u64) -> Option<PathBuf> {
    let root = ext.save_root();
    if !root.is_dir() {
        return None;
    }
    let tid_lower = format!("{title_id:016x}");
    let tid_upper = format!("{title_id:016X}");
    let base_lower = format!("{:016x}", title_id & !0xF);
    let base_upper = format!("{:016X}", title_id & !0xF);

    let direct = [
        root.join(&tid_lower),
        root.join(&tid_upper),
        root.join(&base_lower),
        root.join(&base_upper),
    ];
    for p in direct {
        if p.is_dir() {
            return Some(p);
        }
    }

    // Yuzu / Eden / Citron / Sudachi layout: `nand/user/save/0000000000000000/<user_uid>/<tid16>`
    let zero_slot = root.join("0000000000000000");
    if let Ok(users) = std::fs::read_dir(&zero_slot) {
        for user in users.flatten() {
            let up = user.path();
            if !up.is_dir() {
                continue;
            }
            for name in [&tid_lower, &tid_upper, &base_lower, &base_upper] {
                let cand = up.join(name);
                if cand.is_dir() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Imports a title's save files from an external emulator into `data_dir`
/// (creating a pre-import `.zip` backup if existing saves are present).
///
/// # Errors
///
/// Returns an error if the title has no save in `ext` or copying fails.
pub fn import_title_save_from_external(
    ext: &ExternalEmulatorInstall,
    data_dir: &Path,
    title_id: u64,
) -> Result<usize> {
    let src_dir = find_external_title_save(ext, title_id).with_context(|| {
        format!(
            "no save found for {title_id:016x} in {} ({})",
            ext.kind.label(),
            ext.root_dir.display()
        )
    })?;
    let dst_dir = EmulatorConfig::title_saves_dir(data_dir, title_id);
    if dir_stats(&dst_dir).0 > 0 {
        let _ = backup_title_save_to_zip(data_dir, title_id, None);
    }
    copy_dir_recursive(&src_dir, &dst_dir)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize> {
    std::fs::create_dir_all(dst)?;
    let mut copied = 0usize;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copied += copy_dir_recursive(&sp, &dp)?;
        } else {
            std::fs::copy(&sp, &dp)?;
            copied += 1;
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::{
        ExternalEmulatorInstall, ExternalEmulatorKind, backup_title_save_to_zip, delete_title_save,
        find_external_title_save, import_title_save_from_external, restore_title_save_from_zip,
        save_dir_stats,
    };
    use crate::config::EmulatorConfig;

    #[test]
    fn save_zip_backup_delete_and_restore_round_trip() {
        let dir =
            std::env::temp_dir().join(format!("ryujinx_save_mgr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tid = 0x0100_0000_0001_0000_u64;
        let save_dir = EmulatorConfig::title_saves_dir(&dir, tid);
        std::fs::create_dir_all(save_dir.join("slot0")).unwrap();
        std::fs::write(save_dir.join("slot0/progress.sav"), b"MARIO_SAVE_DATA_123").unwrap();
        std::fs::write(save_dir.join("settings.bin"), b"\x01\x02\x03\x04").unwrap();

        let (count, bytes) = save_dir_stats(&dir, tid);
        assert_eq!(count, 2);
        assert_eq!(bytes, 23);

        let (zip_path, archived) = backup_title_save_to_zip(&dir, tid, None).expect("backup zip");
        assert_eq!(archived, 2);
        assert!(zip_path.is_file());

        assert!(delete_title_save(&dir, tid).expect("delete save"));
        assert_eq!(save_dir_stats(&dir, tid).0, 0);

        let restored = restore_title_save_from_zip(&dir, tid, &zip_path).expect("restore zip");
        assert_eq!(restored, 2);
        assert_eq!(
            std::fs::read(save_dir.join("slot0/progress.sav")).unwrap(),
            b"MARIO_SAVE_DATA_123"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_eden_yuzu_save_discovery_and_import() {
        let base =
            std::env::temp_dir().join(format!("ryujinx_ext_sync_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ext_root = base.join("eden");
        let our_root = base.join("ryujinx_rust");
        let tid = 0x0100_F2C0_115B_6000_u64;

        let eden_save = ext_root.join(format!(
            "nand/user/save/0000000000000000/1111222233334444/{tid:016X}"
        ));
        std::fs::create_dir_all(&eden_save).unwrap();
        std::fs::write(eden_save.join("caption.sav"), b"TOTK_PROGRESS").unwrap();

        let ext = ExternalEmulatorInstall::inspect(ExternalEmulatorKind::Eden, ext_root)
            .expect("inspect eden");
        assert!(ext.has_saves);
        assert_eq!(
            find_external_title_save(&ext, tid).and_then(|p| std::fs::canonicalize(p).ok()),
            std::fs::canonicalize(&eden_save).ok()
        );

        let copied = import_title_save_from_external(&ext, &our_root, tid).expect("import save");
        assert_eq!(copied, 1);
        assert_eq!(
            std::fs::read(EmulatorConfig::title_saves_dir(&our_root, tid).join("caption.sav"))
                .unwrap(),
            b"TOTK_PROGRESS"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
