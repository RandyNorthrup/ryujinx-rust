// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Unified save-data manager backed directly by Horizon's [`SaveDataStore`]
//! (`bis/user/save/<save_data_id:016x>/{0,1,ExtraData0,ExtraData1}`), with
//! universal `.zip`/directory import (Ryujinx, JKSV, Checkpoint, `EdiZon`,
//! Yuzu/Eden/Citron/Sudachi, BAI-Gaming, `GBAtemp`), conflict-safe backup/restore,
//! and save-structure inspection for cheat-engine correlation.

#![deny(unsafe_code)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ryujinx_horizon::services::save_data::{
    SaveDataExtraData, SaveDataInfo, SaveDataStore, save_data_type, space_id,
};
use sha2::{Digest, Sha256};

use crate::config::{EmulatorConfig, install_firmware, install_keys};

/// Default launch user UID matching `BootConfig::default().users[0]`
/// (`0x1111_1111_1111_1111_1111_1111_1111_1111`).
pub const DEFAULT_USER_UID: (u64, u64) = (0x1111_1111_1111_1111, 0x1111_1111_1111_1111);

/// Default allocation size (64 MiB) when pre-creating an application save slot
/// prior to the title's first boot.
const DEFAULT_IMPORT_SAVE_SIZE: i64 = 64 * 1024 * 1024;

/// Metadata/junk file names emitted by Switch save dumpers and OS archivers
/// that should never pollute a title's live save filesystem.
const IGNORED_IMPORT_NAMES: &[&str] = &[
    ".nx_save_meta.bin",
    "jksv_meta",
    "edizon_save_metadata.json",
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
];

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

/// Summary of one indexed user save slot in Horizon's [`SaveDataStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveSlotSummary {
    /// Assigned 64-bit `SaveDataId` (`bis/user/save/<save_data_id:016x>`).
    pub save_data_id: u64,
    /// Owning base application Title ID.
    pub program_id: u64,
    /// `SaveDataType` (`1` = Account, `3` = Device, `5` = Cache, etc.).
    pub save_type: u8,
    /// Account UID (zeros for Device/Cache saves).
    pub user_id: (u64, u64),
    /// Committed payload directory (`.../0`).
    pub committed_dir: PathBuf,
    /// Number of files currently in the committed directory.
    pub file_count: usize,
    /// Total byte size of all files in the committed directory.
    pub total_bytes: u64,
}

impl SaveSlotSummary {
    /// Human-readable save type label.
    #[must_use]
    pub const fn type_label(&self) -> &'static str {
        match self.save_type {
            save_data_type::SYSTEM => "System",
            save_data_type::ACCOUNT => "Account",
            save_data_type::BCAT => "BCAT",
            save_data_type::DEVICE => "Device",
            save_data_type::TEMPORARY => "Temporary",
            save_data_type::CACHE => "Cache",
            save_data_type::SYSTEM_BCAT => "SysBCAT",
            _ => "Other",
        }
    }
}

/// Outcome of importing a save `.zip` or directory into [`SaveDataStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveImportReport {
    /// Target base application Title ID.
    pub title_id: u64,
    /// Target `SaveDataStore` slot ID.
    pub save_data_id: u64,
    /// Host path to the committed `/0` payload directory.
    pub committed_dir: PathBuf,
    /// Number of payload files imported.
    pub files_imported: usize,
    /// Total bytes imported.
    pub bytes_imported: u64,
    /// Number of single-child wrapper folders automatically unwrapped (e.g. `JKSV/<Game>/<Slot>/`).
    pub wrappers_unwrapped: usize,
    /// Automatic pre-import backup archive created if prior save files existed.
    pub pre_import_backup: Option<PathBuf>,
}

/// Structural metadata for one file inside an active title save slot (for
/// save verification and cheat-engine correlation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveFileEntryInfo {
    /// Relative path inside the save filesystem (e.g. `slot_00/progress.sav`).
    pub rel_path: String,
    /// File length in bytes.
    pub size: u64,
    /// Detected container/serialization format from header magic.
    pub detected_format: String,
    /// First 16 bytes formatted as lowercase hex.
    pub header_hex: String,
    /// First 16 hex chars of SHA-256 digest (for before/after save diffing).
    pub sha256_short: String,
}

/// Inspection summary of a title's live [`SaveDataStore`] slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveInspectionReport {
    /// Base application Title ID.
    pub title_id: u64,
    /// Assigned `SaveDataId` (0 if only a legacy unindexed folder exists).
    pub save_data_id: u64,
    /// Save type label (`Account`, `Device`, etc.).
    pub save_type: String,
    /// Host path to the committed payload directory (`.../0`).
    pub committed_dir: PathBuf,
    /// Total bytes across all save files.
    pub total_bytes: u64,
    /// Per-file format, header magic, and SHA-256 summaries.
    pub files: Vec<SaveFileEntryInfo>,
}

/// Normalizes a Title ID to its base application ID (clearing the low program-index
/// nibble, matching `ServiceHost::bind_application`).
#[must_use]
pub const fn base_application_id(title_id: u64) -> u64 {
    title_id & !0xF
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

/// Lists all indexed user-space save slots in `data_dir` via [`SaveDataStore`].
#[must_use]
pub fn list_installed_saves(data_dir: &Path) -> Vec<SaveSlotSummary> {
    let store = SaveDataStore::new(data_dir.to_path_buf());
    let saves_root = data_dir.join("bis/user/save");
    store
        .list(Some(space_id::USER))
        .into_iter()
        .map(|info| {
            let committed_dir = saves_root
                .join(format!("{:016x}", info.save_data_id))
                .join("0");
            let (file_count, total_bytes) = dir_stats(&committed_dir);
            SaveSlotSummary {
                save_data_id: info.save_data_id,
                program_id: info.attribute.program_id,
                save_type: info.attribute.ty,
                user_id: info.attribute.user_id,
                committed_dir,
                file_count,
                total_bytes,
            }
        })
        .collect()
}

/// Finds the best matching [`SaveDataInfo`] for `title_id` in `space_id::USER`.
///
/// Preference order (when `prefer_device` is `false`):
/// 1. `ACCOUNT` save for [`DEFAULT_USER_UID`]
/// 2. Any other `ACCOUNT` save for the title
/// 3. `DEVICE` save for the title
fn find_best_save_info(
    store: &SaveDataStore,
    title_id: u64,
    prefer_device: bool,
) -> Option<SaveDataInfo> {
    let base_tid = base_application_id(title_id);
    let matches: Vec<SaveDataInfo> = store
        .list(Some(space_id::USER))
        .into_iter()
        .filter(|info| {
            let pid = info.attribute.program_id;
            (pid == title_id || pid == base_tid)
                && matches!(
                    info.attribute.ty,
                    save_data_type::ACCOUNT | save_data_type::DEVICE
                )
        })
        .collect();

    if prefer_device {
        if let Some(dev) = matches
            .iter()
            .find(|i| i.attribute.ty == save_data_type::DEVICE)
        {
            return Some(*dev);
        }
    }
    if let Some(acc_default) = matches.iter().find(|i| {
        i.attribute.ty == save_data_type::ACCOUNT && i.attribute.user_id == DEFAULT_USER_UID
    }) {
        return Some(*acc_default);
    }
    if let Some(acc_any) = matches
        .iter()
        .find(|i| i.attribute.ty == save_data_type::ACCOUNT)
    {
        return Some(*acc_any);
    }
    matches
        .iter()
        .find(|i| i.attribute.ty == save_data_type::DEVICE)
        .copied()
}

/// Resolves the live committed payload directory (`bis/user/save/<save_data_id>/0`)
/// for `title_id` in Horizon's [`SaveDataStore`]. Falls back to the legacy
/// `bis/user/save/<tid>` path only if no indexed slot exists yet.
#[must_use]
pub fn title_save_payload_dir(data_dir: &Path, title_id: u64) -> PathBuf {
    let store = SaveDataStore::new(data_dir.to_path_buf());
    if let Some(info) = find_best_save_info(&store, title_id, false) {
        return data_dir
            .join("bis/user/save")
            .join(format!("{:016x}", info.save_data_id))
            .join("0");
    }
    EmulatorConfig::title_saves_dir(data_dir, title_id)
}

/// Ensures an indexed [`SaveDataStore`] slot exists for `title_id` and returns
/// `(save_data_id, slot_root_dir)` where `slot_root_dir` contains `0/`, `1/`,
/// `ExtraData0`, and `ExtraData1`.
fn ensure_title_save_slot(
    data_dir: &Path,
    title_id: u64,
    device_save: bool,
) -> Result<(u64, PathBuf)> {
    let base_tid = base_application_id(title_id);
    let store = SaveDataStore::new(data_dir.to_path_buf());
    if let Some(info) = find_best_save_info(&store, base_tid, device_save) {
        let want_ty = if device_save {
            save_data_type::DEVICE
        } else {
            save_data_type::ACCOUNT
        };
        if info.attribute.ty == want_ty
            && (device_save || info.attribute.user_id == DEFAULT_USER_UID)
        {
            let slot_dir = data_dir
                .join("bis/user/save")
                .join(format!("{:016x}", info.save_data_id));
            return Ok((info.save_data_id, slot_dir));
        }
    }

    if device_save {
        store
            .ensure_application_device_save_data(
                base_tid,
                base_tid,
                DEFAULT_IMPORT_SAVE_SIZE,
                DEFAULT_IMPORT_SAVE_SIZE,
            )
            .map_err(|rc| {
                anyhow::anyhow!(
                    "SaveDataStore::ensure_application_device_save_data({base_tid:016x}) failed: {rc:#x}"
                )
            })?;
    } else {
        store
            .ensure_application_save_data(
                base_tid,
                DEFAULT_USER_UID,
                DEFAULT_IMPORT_SAVE_SIZE,
                DEFAULT_IMPORT_SAVE_SIZE,
            )
            .map_err(|rc| {
                anyhow::anyhow!(
                    "SaveDataStore::ensure_application_save_data({base_tid:016x}) failed: {rc:#x}"
                )
            })?;
    }

    let info = find_best_save_info(&store, base_tid, device_save)
        .with_context(|| format!("newly ensured save slot not indexed for {base_tid:016x}"))?;
    let slot_dir = data_dir
        .join("bis/user/save")
        .join(format!("{:016x}", info.save_data_id));
    Ok((info.save_data_id, slot_dir))
}

/// Returns `(file_count, total_bytes)` currently stored in a title's live
/// committed save folder (`bis/user/save/<save_data_id>/0`).
#[must_use]
pub fn save_dir_stats(data_dir: &Path, title_id: u64) -> (usize, u64) {
    let dir = title_save_payload_dir(data_dir, title_id);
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

/// Backs up a title's live committed save directory (`bis/user/save/<save_data_id>/0`)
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
    let save_dir = title_save_payload_dir(data_dir, title_id);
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

fn is_ignored_import_entry(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "__macosx" || IGNORED_IMPORT_NAMES.contains(&lower.as_str())
}

/// Descends through wrapper directories (e.g. `JKSV/<Game>/<Slot>/`,
/// `<TID16>/`, Ryujinx `<slot>/0/` with `ExtraData0`) to find the actual save
/// payload root directory. Returns `(payload_root, wrappers_unwrapped)`.
fn unwrap_save_payload_root(root: &Path, title_id: u64) -> (PathBuf, usize) {
    let mut cur = root.to_path_buf();
    let mut unwrapped = 0usize;
    let tid_lower = format!("{title_id:016x}");
    let base_lower = format!("{:016x}", base_application_id(title_id));

    for _ in 0..8 {
        // Ryujinx SaveDataStore slot layout: `ExtraData0` + `0/`
        if cur.join("ExtraData0").is_file() && cur.join("0").is_dir() {
            cur = cur.join("0");
            unwrapped += 1;
            continue;
        }

        let Ok(rd) = std::fs::read_dir(&cur) else {
            break;
        };
        let mut real_files = 0usize;
        let mut subdirs: Vec<PathBuf> = Vec::new();
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if is_ignored_import_entry(&name) {
                continue;
            }
            let p = entry.path();
            if p.is_dir() {
                subdirs.push(p);
            } else {
                real_files += 1;
            }
        }

        // If a multi-folder archive contains an explicit `<TID>` subfolder, descend into it.
        if real_files == 0 && subdirs.len() > 1 {
            if let Some(tid_dir) = subdirs.iter().find(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.eq_ignore_ascii_case(&tid_lower) || n.eq_ignore_ascii_case(&base_lower)
                })
            }) {
                cur.clone_from(tid_dir);
                unwrapped += 1;
                continue;
            }
        }

        if real_files == 0 && subdirs.len() == 1 {
            cur = subdirs.remove(0);
            unwrapped += 1;
            continue;
        }
        break;
    }

    (cur, unwrapped)
}

/// Imports a save `.zip` archive OR an extracted save directory into Horizon's
/// real [`SaveDataStore`] slot for `title_id` (`bis/user/save/<save_data_id>/{0,1}`),
/// preserving valid `ExtraData0`/`ExtraData1` metadata and creating an automatic
/// pre-import backup if existing save files are present.
///
/// Automatically handles Ryujinx (`ExtraData0`+`0/`), JKSV, Checkpoint, `EdiZon`,
/// BAI-Gaming, `GBAtemp`, Yuzu/Eden/Citron/Sudachi, and flat save archive layouts.
///
/// # Errors
///
/// Returns an error if the source path does not exist, extraction fails, no
/// save payload files are found, or writing to the save slot fails.
pub fn import_title_save_from_path(
    data_dir: &Path,
    title_id: u64,
    src_path: &Path,
    device_save: bool,
) -> Result<SaveImportReport> {
    let base_tid = base_application_id(title_id);
    anyhow::ensure!(
        src_path.exists(),
        "save import source does not exist: {}",
        src_path.display()
    );

    let pre_import_backup = if save_dir_stats(data_dir, base_tid).0 > 0 {
        backup_title_save_to_zip(data_dir, base_tid, None)
            .ok()
            .map(|(p, _)| p)
    } else {
        None
    };

    let mut temp_stage: Option<PathBuf> = None;
    let scan_root = if src_path.is_file() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let stage = std::env::temp_dir().join(format!(
            "switchemu_save_import_{}_{}_{}",
            std::process::id(),
            base_tid,
            ts
        ));
        std::fs::create_dir_all(&stage)?;
        let file = std::fs::File::open(src_path)
            .with_context(|| format!("open save archive {}", src_path.display()))?;
        let mut archive = zip::ZipArchive::new(file)
            .with_context(|| format!("read save zip {}", src_path.display()))?;
        for idx in 0..archive.len() {
            let mut entry = archive.by_index(idx)?;
            let Some(rel) = entry.enclosed_name() else {
                continue;
            };
            if rel
                .components()
                .any(|c| is_ignored_import_entry(&c.as_os_str().to_string_lossy()))
            {
                continue;
            }
            let out_path = stage.join(rel);
            if entry.is_dir() {
                std::fs::create_dir_all(&out_path)?;
                continue;
            }
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = std::fs::File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out)?;
        }
        temp_stage = Some(stage.clone());
        stage
    } else {
        src_path.to_path_buf()
    };

    let (payload_root, wrappers_unwrapped) = unwrap_save_payload_root(&scan_root, base_tid);
    let (staged_files, _) = dir_stats(&payload_root);
    if staged_files == 0 {
        if let Some(ref stage) = temp_stage {
            let _ = std::fs::remove_dir_all(stage);
        }
        anyhow::bail!("no save payload files found inside {}", src_path.display());
    }

    let (save_data_id, slot_dir) = ensure_title_save_slot(data_dir, base_tid, device_save)?;
    let dir_0 = slot_dir.join("0");
    let dir_1 = slot_dir.join("1");

    // Clean both committed (/0) and working journal (/1) directories before populating.
    for target in [&dir_0, &dir_1] {
        if target.exists() {
            std::fs::remove_dir_all(target)
                .with_context(|| format!("clear save slot dir {}", target.display()))?;
        }
        std::fs::create_dir_all(target)?;
    }

    let copy_res = copy_dir_filtered(&payload_root, &dir_0)
        .and_then(|count| copy_dir_filtered(&payload_root, &dir_1).map(|_| count));

    if let Some(ref stage) = temp_stage {
        let _ = std::fs::remove_dir_all(stage);
    }

    let files_imported = copy_res?;
    let (_, bytes_imported) = dir_stats(&dir_0);

    // Refresh ExtraData0 & ExtraData1 timestamp so games & HOS see a fresh committed save.
    let extra0_path = slot_dir.join("ExtraData0");
    if let Ok(bytes) = std::fs::read(&extra0_path) {
        if let Some(mut extra) = SaveDataExtraData::parse(&bytes) {
            extra.timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
            extra.commit_id = extra.commit_id.wrapping_add(1).max(1);
            let encoded = extra.encode();
            let _ = std::fs::write(slot_dir.join("ExtraData1"), encoded);
            let _ = std::fs::write(&extra0_path, encoded);
        }
    }

    Ok(SaveImportReport {
        title_id: base_tid,
        save_data_id,
        committed_dir: dir_0,
        files_imported,
        bytes_imported,
        wrappers_unwrapped,
        pre_import_backup,
    })
}

/// Restores a title's live save slot from a `.zip` archive (creating a
/// conflict-safe pre-restore backup automatically when existing save files are
/// present).
///
/// # Errors
///
/// Returns an error if reading or extracting the `.zip` archive fails.
pub fn restore_title_save_from_zip(
    data_dir: &Path,
    title_id: u64,
    src_zip: &Path,
) -> Result<usize> {
    let report = import_title_save_from_path(data_dir, title_id, src_zip, false)?;
    Ok(report.files_imported)
}

/// Deletes all user-space save slots belonging to `title_id` from [`SaveDataStore`]
/// (plus any legacy `bis/user/save/<tid>` directory), returning `true` if any
/// save existed.
///
/// # Errors
///
/// Returns an error if filesystem removal fails.
pub fn delete_title_save(data_dir: &Path, title_id: u64) -> Result<bool> {
    let base_tid = base_application_id(title_id);
    let store = SaveDataStore::new(data_dir.to_path_buf());
    let mut deleted = false;
    for info in store.list(Some(space_id::USER)) {
        if info.attribute.program_id == title_id || info.attribute.program_id == base_tid {
            store
                .delete(Some(space_id::USER), info.save_data_id)
                .map_err(|rc| {
                    anyhow::anyhow!(
                        "SaveDataStore::delete({:016x}) failed: {rc:#x}",
                        info.save_data_id
                    )
                })?;
            deleted = true;
        }
    }
    let legacy = EmulatorConfig::title_saves_dir(data_dir, title_id);
    if legacy.is_dir() {
        std::fs::remove_dir_all(&legacy)
            .with_context(|| format!("delete legacy save dir {}", legacy.display()))?;
        deleted = true;
    }
    Ok(deleted)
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
/// (supports both Ryujinx `SaveDataStore` `ExtraData0` slots AND Yuzu/Eden/Citron/Sudachi
/// `nand/user/save/0000000000000000/<user_uid>/<tid>` layouts).
#[must_use]
pub fn find_external_title_save(ext: &ExternalEmulatorInstall, title_id: u64) -> Option<PathBuf> {
    let root = ext.save_root();
    if !root.is_dir() {
        return None;
    }

    // Ryujinx / Ryubing indexed `SaveDataStore` layout (`bis/user/save/<save_id>/{0,ExtraData0}`).
    if matches!(ext.kind, ExternalEmulatorKind::Ryujinx) {
        let ext_store = SaveDataStore::new(ext.root_dir.clone());
        if let Some(info) = find_best_save_info(&ext_store, title_id, false) {
            let committed = root.join(format!("{:016x}", info.save_data_id)).join("0");
            if committed.is_dir() {
                return Some(committed);
            }
        }
    }

    let tid_lower = format!("{title_id:016x}");
    let tid_upper = format!("{title_id:016X}");
    let base_lower = format!("{:016x}", base_application_id(title_id));
    let base_upper = format!("{:016X}", base_application_id(title_id));

    for p in [
        root.join(&tid_lower),
        root.join(&tid_upper),
        root.join(&base_lower),
        root.join(&base_upper),
    ] {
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

/// Imports a title's save files from an external emulator into Horizon's
/// [`SaveDataStore`] inside `data_dir` (creating a pre-import `.zip` backup if
/// existing saves are present).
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
    let report = import_title_save_from_path(data_dir, title_id, &src_dir, false)?;
    Ok(report.files_imported)
}

/// Inspects a title's live [`SaveDataStore`] slot, classifying each file's
/// container/serialization magic and SHA-256 hash to aid save verification and
/// Switch 1 / Switch 2 cheat-engine correlation.
///
/// # Errors
///
/// Returns an error if no save data exists for `title_id` or reading fails.
pub fn inspect_title_save(data_dir: &Path, title_id: u64) -> Result<SaveInspectionReport> {
    let base_tid = base_application_id(title_id);
    let store = SaveDataStore::new(data_dir.to_path_buf());
    let info = find_best_save_info(&store, base_tid, false);
    let (save_data_id, save_type, committed_dir) = if let Some(slot) = info {
        let label = match slot.attribute.ty {
            save_data_type::ACCOUNT => "Account",
            save_data_type::DEVICE => "Device",
            save_data_type::CACHE => "Cache",
            _ => "Other",
        };
        let dir = data_dir
            .join("bis/user/save")
            .join(format!("{:016x}", slot.save_data_id))
            .join("0");
        (slot.save_data_id, label.to_owned(), dir)
    } else {
        let legacy = EmulatorConfig::title_saves_dir(data_dir, base_tid);
        anyhow::ensure!(
            legacy.is_dir(),
            "no save slot found for {base_tid:016x} in {}",
            data_dir.display()
        );
        (0, "Legacy".to_owned(), legacy)
    };

    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    let mut stack = vec![committed_dir.clone()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let bytes =
                std::fs::read(&p).with_context(|| format!("read save file {}", p.display()))?;
            let size = u64::try_from(bytes.len()).unwrap_or(0);
            total_bytes = total_bytes.saturating_add(size);
            let rel_path = p
                .strip_prefix(&committed_dir)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let detected_format = classify_save_blob(&bytes).to_owned();
            let header_hex = bytes
                .iter()
                .take(16)
                .map(|b| format!("{b:02x}"))
                .collect::<Vec<_>>()
                .join(" ");
            let digest = Sha256::digest(&bytes);
            let mut sha256_short = String::with_capacity(16);
            for b in digest.iter().take(8) {
                let _ = std::fmt::Write::write_fmt(&mut sha256_short, format_args!("{b:02x}"));
            }
            files.push(SaveFileEntryInfo {
                rel_path,
                size,
                detected_format,
                header_hex,
                sha256_short,
            });
        }
    }
    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    Ok(SaveInspectionReport {
        title_id: base_tid,
        save_data_id,
        save_type,
        committed_dir,
        total_bytes,
        files,
    })
}

fn classify_save_blob(bytes: &[u8]) -> &'static str {
    if bytes.is_empty() {
        return "Empty";
    }
    if bytes.starts_with(&[0x04, 0x03, 0x02, 0x01]) {
        return "Nintendo EPD SaveData (0x01020304 MurmurHash3)";
    }
    if bytes.starts_with(b"BY") || bytes.starts_with(b"YB") {
        return "Nintendo BYML (structured key-value)";
    }
    if bytes.starts_with(b"Yaz0") {
        return "Nintendo Yaz0 compressed";
    }
    if bytes.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        return "Zstandard (zstd) compressed";
    }
    if bytes.starts_with(b"SARC") {
        return "Nintendo SARC archive";
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "PNG thumbnail";
    }
    if bytes.starts_with(b"\xFF\xD8\xFF") {
        return "JPEG thumbnail";
    }
    if bytes.starts_with(b"SQLite format 3\0") {
        return "SQLite 3 database";
    }
    if bytes.starts_with(b"SAV") || bytes.starts_with(b"SNFM") {
        return "Engine structured save header";
    }
    if bytes.len() >= 2 && bytes[0] == 0x78 && matches!(bytes[1], 0x01 | 0x5E | 0x9C | 0xDA) {
        return "Zlib compressed";
    }
    if bytes.starts_with(&[0x1F, 0x8B]) {
        return "Gzip compressed";
    }
    if bytes
        .iter()
        .take(64)
        .all(|&b| b == b'\n' || b == b'\r' || b == b'\t' || (0x20..=0x7E).contains(&b))
    {
        let trimmed = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
        return match trimmed {
            Some(b'{' | b'[') => "JSON text",
            Some(b'<') => "XML text",
            _ => "ASCII / UTF-8 text",
        };
    }
    "Raw binary struct / checksummed payload"
}

fn copy_dir_filtered(src: &Path, dst: &Path) -> Result<usize> {
    std::fs::create_dir_all(dst)?;
    let mut copied = 0usize;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_ignored_import_entry(&name) {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copied += copy_dir_filtered(&sp, &dp)?;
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
        DEFAULT_USER_UID, ExternalEmulatorInstall, ExternalEmulatorKind, backup_title_save_to_zip,
        delete_title_save, find_external_title_save, import_title_save_from_external,
        import_title_save_from_path, inspect_title_save, list_installed_saves,
        restore_title_save_from_zip, save_dir_stats, title_save_payload_dir,
    };
    use std::io::Write as _;

    use ryujinx_horizon::services::save_data::{
        SaveDataAttribute, SaveDataStore, save_data_type, space_id,
    };

    #[test]
    fn save_zip_backup_delete_and_restore_round_trip_in_real_save_store() {
        let dir =
            std::env::temp_dir().join(format!("ryujinx_save_mgr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tid = 0x0100_0000_0001_0000_u64;

        // Stage a JKSV-style multi-nested zip to prove wrapper unwrapping + SaveDataStore indexing.
        let src_zip = dir.join("jksv_sample.zip");
        std::fs::create_dir_all(&dir).unwrap();
        {
            let f = std::fs::File::create(&src_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("JKSV/Super Mario Odyssey/100%/slot0/progress.sav", opts)
                .unwrap();
            zw.write_all(b"YB\x00\x04MARIO_SAVE_DATA_123").unwrap();
            zw.start_file("JKSV/Super Mario Odyssey/100%/settings.bin", opts)
                .unwrap();
            zw.write_all(b"\x01\x02\x03\x04").unwrap();
            zw.start_file("JKSV/Super Mario Odyssey/100%/.nx_save_meta.bin", opts)
                .unwrap();
            zw.write_all(b"META_SHOULD_BE_STRIPPED").unwrap();
            zw.finish().unwrap();
        }

        let rep = import_title_save_from_path(&dir, tid, &src_zip, false).expect("import zip");
        assert_eq!(rep.files_imported, 2);
        assert_eq!(rep.wrappers_unwrapped, 3);
        assert!(rep.save_data_id >= 1);

        // Verify Horizon's real SaveDataStore opens the exact slot games see!
        let store = SaveDataStore::new(dir.clone());
        let attr = SaveDataAttribute {
            program_id: tid,
            user_id: DEFAULT_USER_UID,
            ty: save_data_type::ACCOUNT,
            ..SaveDataAttribute::default()
        };
        let (opened_id, _journal) = store
            .open_with_mode(space_id::USER, &attr, true)
            .expect("SaveDataStore must resolve imported save");
        assert_eq!(opened_id, rep.save_data_id);

        let slots = list_installed_saves(&dir);
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].program_id, tid);
        assert_eq!(slots[0].file_count, 2);

        let (count, bytes) = save_dir_stats(&dir, tid);
        assert_eq!(count, 2);
        assert_eq!(bytes, 27);

        let inspected = inspect_title_save(&dir, tid).expect("inspect save");
        assert_eq!(inspected.files.len(), 2);
        assert!(
            inspected
                .files
                .iter()
                .any(|f| f.rel_path == "slot0/progress.sav" && f.detected_format.contains("BYML"))
        );

        let (zip_path, archived) = backup_title_save_to_zip(&dir, tid, None).expect("backup zip");
        assert_eq!(archived, 2);
        assert!(zip_path.is_file());

        assert!(delete_title_save(&dir, tid).expect("delete save"));
        assert_eq!(save_dir_stats(&dir, tid).0, 0);

        let restored = restore_title_save_from_zip(&dir, tid, &zip_path).expect("restore zip");
        assert_eq!(restored, 2);
        assert_eq!(
            std::fs::read(title_save_payload_dir(&dir, tid).join("slot0/progress.sav")).unwrap(),
            b"YB\x00\x04MARIO_SAVE_DATA_123"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_eden_yuzu_save_discovery_and_import_into_save_store() {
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
            std::fs::read(title_save_payload_dir(&our_root, tid).join("caption.sav")).unwrap(),
            b"TOTK_PROGRESS"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
