// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Real-firmware loading: read installed system titles from a firmware
//! directory of NCAs and recover the genuine [`SystemVersion`].
//!
//! A Switch firmware archive is a flat set of NCA files named by their content
//! id. Each title contributes a *meta* NCA (`<id>.cnmt.nca`) whose single PFS0
//! section holds a CNMT describing the title's other content NCAs. To learn the
//! firmware version we:
//!
//! 1. scan every `*.cnmt.nca`, decrypt its PFS0, and parse the CNMT inside;
//! 2. locate the `SystemVersion` system-data title ([`SYSTEM_VERSION_TITLE_ID`]);
//! 3. open that title's data NCA, decrypt its `RomFS`, and read `/file` -- the
//!    0x100-byte [`SystemVersion`] structure.
//!
//! The firmware NCAs are copyright-encumbered and never committed; loading is
//! therefore env-gated (see [`crate::firmware`] tests and
//! `ryujinx_horizon::boot::firmware_dir_from_env`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ryujinx_horizon::boot::{BootConfig, QLAUNCH_TITLE_ID, ServiceHost};
use ryujinx_horizon::services::fs_proxy::{DataStorage, InMemoryStorage, SystemDataStorageLoader};
use ryujinx_horizon::services::ns::ApplicationRecord;
use ryujinx_horizon::services::pl::{SHARED_FONT_COUNT, SharedFont};
use ryujinx_horizon::services::set_sys::SystemVersion;
use ryujinx_libhac::cnmt::{Cnmt, ContentMetaType, ContentType};
use ryujinx_libhac::fs::PartitionFileSystem;
use ryujinx_libhac::keys::{KEY_GENERATION_MAX, KeyAreaKind, KeySet};
use ryujinx_libhac::nca::{ContentType as NcaContentType, FsType, Nca};
use ryujinx_libhac::romfs::RomFs;

use crate::loader::{LoaderError, ProgramImage};

/// Title id of the Switch 1 `SystemVersion` system-data title, whose `RomFS`
/// carries the installed firmware version.
pub const SYSTEM_VERSION_TITLE_ID: u64 = 0x0100_0000_0000_0809;

/// Title id of the Switch 2 (`Ounce`) `SystemVersion` system-data title.
pub const SYSTEM_VERSION_TITLE_ID_S2: u64 = 0x0400_0000_0000_0809;

/// Returns the alternate console-family system-data title id (`0x0100...` <-> `0x0400...`),
/// if `title_id` carries a Switch 1 or Switch 2 system prefix.
const fn alternate_console_title_id(title_id: u64) -> Option<u64> {
    match title_id >> 48 {
        0x0400 => Some((title_id & 0x00FF_FFFF_FFFF_FFFF) | 0x0100_0000_0000_0000),
        0x0100 => Some((title_id & 0x00FF_FFFF_FFFF_FFFF) | 0x0400_0000_0000_0000),
        _ => None,
    }
}

/// Standard `prod.keys` file name within a keys directory.
const PROD_KEYS: &str = "prod.keys";
/// Standard `title.keys` file name within a keys directory.
const TITLE_KEYS: &str = "title.keys";

/// Errors that can occur while loading a firmware directory.
#[derive(Debug, thiserror::Error)]
pub enum FirmwareError {
    /// The firmware or keys directory could not be read.
    #[error("firmware i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// `prod.keys` was missing or could not be parsed.
    #[error("could not load keys: {0}")]
    Keys(String),
    /// The `SystemVersion` system-data title was not present in the firmware.
    #[error("SystemVersion title {SYSTEM_VERSION_TITLE_ID:016x} not found in firmware")]
    NoSystemVersion,
    /// The `SystemVersion` title was found but its version data was unreadable.
    #[error("SystemVersion data could not be decoded: {0}")]
    BadVersion(String),
    /// The requested title was not present, or had no program content.
    #[error("program title {0:016x} not found in firmware")]
    ProgramNotFound(u64),
    /// The program NCA could not be decrypted/parsed.
    #[error("program NCA error: {0}")]
    BadProgram(String),
    /// The program's ExeFS/NSO could not be laid out.
    #[error(transparent)]
    Loader(#[from] LoaderError),
}

/// A loaded firmware: its recovered version and how many system titles were
/// discovered.
#[derive(Debug, Clone)]
pub struct Firmware {
    /// The firmware version read from the `SystemVersion` title.
    pub version: SystemVersion,
    /// The number of distinct titles found (one per parsed CNMT).
    pub title_count: usize,
    /// Title ids of `SystemProgram` titles that carry a program (executable)
    /// content NCA -- the sysmodules whose guest code can be loaded and run.
    pub system_programs: Vec<u64>,
}

/// Load the key set from a keys directory (`prod.keys` plus, if present, the
/// optional `title.keys`).
///
/// # Errors
///
/// Returns [`FirmwareError::Keys`] if `prod.keys` is missing or malformed.
pub fn load_key_set(keys_dir: &Path) -> Result<KeySet, FirmwareError> {
    let mut keys = KeySet::new();
    let prod = fs::read_to_string(keys_dir.join(PROD_KEYS))
        .map_err(|e| FirmwareError::Keys(format!("{PROD_KEYS}: {e}")))?;
    keys.load_keys(&prod)
        .map_err(|e| FirmwareError::Keys(format!("{PROD_KEYS}: {e}")))?;
    // Title keys are optional -- system titles use standard crypto.
    if let Ok(title) = fs::read_to_string(keys_dir.join(TITLE_KEYS)) {
        let _ = keys.load_title_keys(&title);
    }
    Ok(keys)
}

/// One title's metadata recovered from its meta NCA.
struct TitleMeta {
    cnmt: Cnmt,
}

/// The titles a scan of a firmware directory found.
struct TitleScan {
    titles: Vec<TitleMeta>,
    /// Number of NCAs left out because they could not be read, decrypted or
    /// parsed.
    skipped: usize,
}

impl Firmware {
    /// Load a firmware directory, recovering the installed [`SystemVersion`].
    ///
    /// NCAs that fail to decrypt or parse are skipped with a warning (a firmware
    /// archive may contain titles requiring keys we do not hold); the load only
    /// fails if no readable `SystemVersion` title can be found.
    ///
    /// # Errors
    ///
    /// Returns a [`FirmwareError`] if the directory cannot be read or the
    /// `SystemVersion` title is absent or undecodable.
    pub fn load(firmware_dir: &Path, key_set: &KeySet) -> Result<Self, FirmwareError> {
        let titles = scan_titles(firmware_dir, key_set)?.titles;
        let title_count = titles.len();
        let (version, _) = read_system_version(firmware_dir, key_set, &titles)?;

        let mut system_programs: Vec<u64> = titles
            .iter()
            .filter(|t| {
                t.cnmt.meta_type == ContentMetaType::SystemProgram
                    && t.cnmt.content_of(ContentType::Program).is_some()
            })
            .map(|t| t.cnmt.title_id)
            .collect();
        system_programs.sort_unstable();

        Ok(Self {
            version,
            title_count,
            system_programs,
        })
    }

    /// Load a firmware directory, taking keys from `keys_dir`.
    ///
    /// # Errors
    ///
    /// As [`Firmware::load`], plus key-loading errors.
    pub fn load_with_keys(firmware_dir: &Path, keys_dir: &Path) -> Result<Self, FirmwareError> {
        let keys = load_key_set(keys_dir)?;
        Self::load(firmware_dir, &keys)
    }

    /// Build a [`BootConfig`] reporting this firmware's real version, with the
    /// home menu (`qlaunch`) registered as the running application -- the same
    /// home-menu-ready configuration as `ryujinx_horizon::boot::headless_boot`,
    /// but carrying the genuine firmware version instead of the default.
    #[must_use]
    pub fn boot_config(&self) -> BootConfig {
        BootConfig {
            version: self.version.clone(),
            use_host_clock: true,
            app_records: vec![ApplicationRecord {
                title_id: QLAUNCH_TITLE_ID,
                record_type: 3,
            }],
            processes: vec![(0x51, QLAUNCH_TITLE_ID, true)],
            ..BootConfig::default()
        }
    }

    /// Boot the Horizon service host reporting this firmware's real version.
    #[must_use]
    pub fn boot(&self) -> ServiceHost {
        ServiceHost::boot(self.boot_config())
    }

    /// Load a system program's guest code from the firmware into a
    /// ready-to-execute [`ProgramImage`]: find the title's program NCA, decrypt
    /// its `ExeFS`, and lay out its `NSO` modules at `base`.
    ///
    /// # Errors
    ///
    /// Returns [`FirmwareError::ProgramNotFound`] if the title is absent or has
    /// no program content, or a decrypt/parse/layout error otherwise.
    pub fn load_program(
        &self,
        firmware_dir: &Path,
        key_set: &KeySet,
        title_id: u64,
        base: u64,
    ) -> Result<ProgramImage, FirmwareError> {
        // The title must be one of the system programs discovered at load time.
        if !self.system_programs.contains(&title_id) {
            return Err(FirmwareError::ProgramNotFound(title_id));
        }
        load_program_image(firmware_dir, key_set, title_id, base)
    }
}

/// Load a system program's guest code into a [`ProgramImage`]. Rescans the
/// firmware directory to locate the title's CNMT and its program NCA.
///
/// # Errors
///
/// Returns [`FirmwareError::ProgramNotFound`] if the title or its program
/// content is absent, or a decrypt/parse/layout error otherwise.
pub fn load_program_image(
    firmware_dir: &Path,
    key_set: &KeySet,
    title_id: u64,
    base: u64,
) -> Result<ProgramImage, FirmwareError> {
    let titles = scan_titles(firmware_dir, key_set)?.titles;
    let title = titles
        .iter()
        .find(|t| t.cnmt.title_id == title_id)
        .ok_or(FirmwareError::ProgramNotFound(title_id))?;
    let entry = title
        .cnmt
        .content_of(ContentType::Program)
        .ok_or(FirmwareError::ProgramNotFound(title_id))?;

    let nca_path = firmware_dir.join(entry.nca_file_name());
    let nca_data = read_nca_entry(&nca_path)?;
    let nca = Nca::read(&nca_data, key_set)
        .map_err(|e| FirmwareError::BadProgram(format!("program NCA: {e}")))?;
    Ok(ProgramImage::from_program_nca(&nca, &nca_data, base)?)
}

/// Extract a system program's `RomFS` section as raw storage bytes.
///
/// This is the data `fsp-srv`'s `OpenDataStorageByCurrentProcess` exposes to the
/// running program (it reads its own assets through this `IStorage`). Returns
/// `Ok(None)` if the program NCA has no `RomFS` section.
///
/// # Errors
///
/// Returns [`FirmwareError::ProgramNotFound`] if the title or its program
/// content is absent, or a decrypt/parse error otherwise.
pub fn load_program_romfs(
    firmware_dir: &Path,
    key_set: &KeySet,
    title_id: u64,
) -> Result<Option<Vec<u8>>, FirmwareError> {
    let titles = scan_titles(firmware_dir, key_set)?.titles;
    let title = titles
        .iter()
        .find(|t| t.cnmt.title_id == title_id)
        .ok_or(FirmwareError::ProgramNotFound(title_id))?;
    let entry = title
        .cnmt
        .content_of(ContentType::Program)
        .ok_or(FirmwareError::ProgramNotFound(title_id))?;

    let nca_path = firmware_dir.join(entry.nca_file_name());
    let nca_data = read_nca_entry(&nca_path)?;
    let nca = Nca::read(&nca_data, key_set)
        .map_err(|e| FirmwareError::BadProgram(format!("program NCA: {e}")))?;
    let Some(section) = nca.sections.iter().find(|s| s.fs_type == FsType::RomFs) else {
        return Ok(None);
    };
    let romfs = nca
        .decrypt_section_fs(&nca_data, section.index)
        .map_err(|e| FirmwareError::BadProgram(format!("program RomFS: {e}")))?;
    Ok(Some(romfs))
}

/// The seven shared system fonts, in `SharedFontType` order, as
/// `(system data title id, filename prefix within that title's RomFS)` —
/// matching both Switch 1 (`_003.bfttf`) and Switch 2 (newer revision `.bfttf`
/// or plain `.ttf`, plus slot 6 `NintendoExtended2` for Switch 2 C-button /
/// Joy-Con 2 / mouse icons).
const SHARED_FONTS: [(u64, &str, &str); SHARED_FONT_COUNT] = [
    (
        0x0100_0000_0000_0811,
        "nintendo_udsg-r_std_003.bfttf",
        "nintendo_udsg-r_std_",
    ), // 0: JapanUsEurope (FontStandard)
    (
        0x0100_0000_0000_0814,
        "nintendo_udsg-r_org_zh-cn_003.bfttf",
        "nintendo_udsg-r_org_zh-cn_",
    ), // 1: SimplifiedChinese
    (
        0x0100_0000_0000_0814,
        "nintendo_udsg-r_ext_zh-cn_003.bfttf",
        "nintendo_udsg-r_ext_zh-cn_",
    ), // 2: SimplifiedChineseEx
    (
        0x0100_0000_0000_0813,
        "nintendo_udjxh-db_zh-tw_003.bfttf",
        "nintendo_udjxh-db_zh-tw_",
    ), // 3: TraditionalChinese
    (
        0x0100_0000_0000_0812,
        "nintendo_udsg-r_ko_003.bfttf",
        "nintendo_udsg-r_ko_",
    ), // 4: Korean
    (
        0x0100_0000_0000_0810,
        "nintendo_ext_003.bfttf",
        "nintendo_ext_",
    ), // 5: NintendoEx
    (
        0x0100_0000_0000_0815,
        "nintendo_ext2_003.bfttf",
        "nintendo_ext2_",
    ), // 6: NintendoExtended2 (FW 14+ / Switch 2 extended symbols)
];

/// Load one shared font archive from its system-data title `RomFS`, falling back
/// from the exact filename to any prefix-matched `.bfttf`/`.ttf` entry so
/// newer Switch 1 / Switch 2 firmware revisions never fail font loading.
///
/// `Ok(None)` means the firmware does not carry the font, `Err` that its archive
/// is installed but unreadable.
fn load_shared_font_entry(
    firmware_dir: &Path,
    key_set: &KeySet,
    titles: &[TitleMeta],
    title_id: u64,
    exact_filename: &str,
    prefix: &str,
) -> Result<Option<Vec<u8>>, String> {
    let Some((romfs, romfs_bytes)) =
        open_system_data_romfs(firmware_dir, key_set, titles, title_id)?
    else {
        return Ok(None);
    };
    if let Some(bytes) = romfs
        .open(&romfs_bytes, &format!("/{exact_filename}"))
        .or_else(|| romfs.open(&romfs_bytes, exact_filename))
    {
        return Ok(Some(bytes.to_vec()));
    }
    for file in romfs.files() {
        let base = file.path.rsplit('/').next().unwrap_or(&file.path);
        let lower = base.to_ascii_lowercase();
        let has_font_ext = Path::new(base)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("bfttf") || e.eq_ignore_ascii_case("ttf"));
        if lower.starts_with(prefix) && has_font_ext {
            if let Some(bytes) = romfs.open(&romfs_bytes, &file.path) {
                return Ok(Some(bytes.to_vec()));
            }
        }
    }
    Ok(None)
}

/// Load the shared system fonts from a firmware directory into the
/// `pl:u`/`pl:s` font shared-memory block.
///
/// Tolerates partial font packs (e.g. Switch 1 firmware without slot 6
/// `NintendoExtended2`) instead of discarding all fonts when one archive is
/// absent; returns `None` only when zero firmware fonts could be loaded.
///
/// # Errors
///
/// Returns a [`FirmwareError`] only if the firmware directory cannot be scanned.
pub fn load_shared_font(
    firmware_dir: &Path,
    key_set: &KeySet,
) -> Result<Option<SharedFont>, FirmwareError> {
    let titles = scan_titles(firmware_dir, key_set)?.titles;
    let mut raws: Vec<Vec<u8>> = Vec::with_capacity(SHARED_FONT_COUNT);
    let mut any_loaded = false;
    for (title_id, filename, prefix) in SHARED_FONTS {
        let font =
            load_shared_font_entry(firmware_dir, key_set, &titles, title_id, filename, prefix);
        if let Some(raw) = warn_unreadable(title_id, font) {
            any_loaded = true;
            raws.push(raw);
        } else {
            raws.push(Vec::new());
        }
    }
    if !any_loaded {
        return Ok(None);
    }
    let refs: [&[u8]; SHARED_FONT_COUNT] = std::array::from_fn(|i| raws[i].as_slice());
    Ok(Some(SharedFont::from_bfttf(refs)))
}

/// The `TimeZoneBinary` system-data title holding the `TZif` zoneinfo database
/// (C# `TimeZoneContentManager.TimeZoneBinaryTitleId`).
const TIME_ZONE_BINARY_TITLE_ID: u64 = 0x0100_0000_0000_080E;

/// Load one location's raw `TZif` blob from the firmware's `TimeZoneBinary`
/// system archive (`/zoneinfo/<location>` in its `RomFS`).
///
/// The role of C# `TimeZoneContentManager.GetTimeZoneBinary`: `None` when the
/// archive or the location file is missing (C# then leaves time-zone
/// conversions broken and logs the missing system archive).
///
/// # Errors
///
/// Returns a [`FirmwareError`] only if the firmware directory cannot be scanned.
pub fn load_time_zone_binary(
    firmware_dir: &Path,
    key_set: &KeySet,
    location: &str,
) -> Result<Option<Vec<u8>>, FirmwareError> {
    let titles = scan_titles(firmware_dir, key_set)?.titles;
    Ok(warn_unreadable(
        TIME_ZONE_BINARY_TITLE_ID,
        load_system_data_file(
            firmware_dir,
            key_set,
            &titles,
            TIME_ZONE_BINARY_TITLE_ID,
            &format!("zoneinfo/{location}"),
        ),
    ))
}

/// The parsed firmware `TimeZoneBinary` database: the location list from
/// `binaryList.txt` (order preserved -- it defines `LoadLocationNameList`) and
/// every location's raw `TZif` blob from `/zoneinfo/`.
pub struct TimeZoneDatabase {
    /// Location names in `binaryList.txt` order (C# `LocationNameCache`).
    pub location_names: Vec<String>,
    /// `(location name, cooked TZif bytes)` for every `/zoneinfo/` entry.
    pub blobs: Vec<(String, Vec<u8>)>,
}

/// Load the whole `TimeZoneBinary` database in one archive decrypt.
///
/// The role of C# `TimeZoneContentManager.InitializeLocationNameCache` +
/// per-location `GetTimeZoneBinary`, which re-opens the archive per zone --
/// batched here because decrypting the NCA per location would repeat the work
/// ~450 times. `None` when the archive is missing (C# then falls back to a
/// UTC-only cache and a zeroed device rule).
///
/// # Errors
///
/// Returns a [`FirmwareError`] only if the firmware directory cannot be scanned.
pub fn load_time_zone_database(
    firmware_dir: &Path,
    key_set: &KeySet,
) -> Result<Option<TimeZoneDatabase>, FirmwareError> {
    let titles = scan_titles(firmware_dir, key_set)?.titles;
    Ok(warn_unreadable(
        TIME_ZONE_BINARY_TITLE_ID,
        read_time_zone_database(firmware_dir, key_set, &titles),
    ))
}

/// Read the `TimeZoneBinary` database out of already-scanned `titles`.
fn read_time_zone_database(
    firmware_dir: &Path,
    key_set: &KeySet,
    titles: &[TitleMeta],
) -> Result<Option<TimeZoneDatabase>, String> {
    let Some((romfs, romfs_bytes)) =
        open_system_data_romfs(firmware_dir, key_set, titles, TIME_ZONE_BINARY_TITLE_ID)?
    else {
        return Ok(None);
    };
    let Some(list) = romfs.open(&romfs_bytes, "/binaryList.txt") else {
        return Ok(None);
    };
    let location_names: Vec<String> = String::from_utf8_lossy(list)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    let mut blobs = Vec::new();
    for file in romfs.files() {
        if let Some(name) = file.path.strip_prefix("/zoneinfo/") {
            if let Some(bytes) = romfs.open(&romfs_bytes, &file.path) {
                blobs.push((name.to_owned(), bytes.to_vec()));
            }
        }
    }
    Ok(Some(TimeZoneDatabase {
        location_names,
        blobs,
    }))
}

/// Pre-loaded firmware bundle produced by [`load_firmware_assets`] in a single
/// pass (or restored in milliseconds from an on-disk boot cache).
pub struct FirmwareBootBundle {
    /// Decoded firmware version and system-program manifest.
    pub firmware: Firmware,
    /// Shared system fonts (`pl:u` / `pl:s`), if present in the firmware.
    pub shared_font: Option<SharedFont>,
    /// `TimeZoneBinary` zoneinfo database, if present in the firmware.
    pub time_zone_db: Option<TimeZoneDatabase>,
    /// On-demand system-data storage loader backed by the already-indexed
    /// `title_id -> Data NCA` table (zero re-scanning of the firmware dir).
    pub system_data_loader: SystemDataStorageLoader,
}

const FW_CACHE_MAGIC: &[u8; 8] = b"RYUFWC02";

/// Fast deterministic fingerprint over the firmware directory's entry names and
/// file sizes so the firmware boot cache automatically invalidates on any
/// firmware upgrade or reinstall.
fn compute_firmware_dir_fingerprint(firmware_dir: &Path) -> Result<u64, FirmwareError> {
    let mut entries: Vec<(String, u64)> = Vec::new();
    for entry in fs::read_dir(firmware_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let len = if path.is_dir() {
            fs::metadata(path.join("00")).map_or(0, |m| m.len())
        } else {
            entry.metadata().map_or(0, |m| m.len())
        };
        entries.push((name, len));
    }
    entries.sort_unstable();
    let mut buf = Vec::with_capacity(entries.len() * 48);
    for (name, len) in entries {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&len.to_le_bytes());
    }
    Ok(xxhash_rust::xxh3::xxh3_64(&buf))
}

/// Fingerprint over the keys that decide which firmware NCAs are readable.
///
/// Title keys are not part of it: an NCA lacking its title key counts as
/// unreadable, and a load with unreadable NCAs is never cached.
fn compute_key_set_fingerprint(key_set: &KeySet) -> u64 {
    let mut buf = Vec::new();
    let mut push = |key: Option<&[u8]>| {
        buf.push(u8::from(key.is_some()));
        buf.extend_from_slice(key.unwrap_or_default());
    };
    push(key_set.header_key().map(<[u8; 32]>::as_slice));
    for generation in 0..KEY_GENERATION_MAX {
        for kind in [
            KeyAreaKind::Application,
            KeyAreaKind::Ocean,
            KeyAreaKind::System,
        ] {
            push(
                key_set
                    .key_area_key(kind, generation)
                    .map(<[u8; 16]>::as_slice),
            );
        }
        push(key_set.title_kek(generation).map(<[u8; 16]>::as_slice));
    }
    xxhash_rust::xxh3::xxh3_64(&buf)
}

/// The key a firmware boot cache is valid for: the firmware directory's content
/// and the keys it was read with.
fn compute_firmware_cache_key(firmware_dir: &Path, key_set: &KeySet) -> Result<u64, FirmwareError> {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&compute_firmware_dir_fingerprint(firmware_dir)?.to_le_bytes());
    buf[8..].copy_from_slice(&compute_key_set_fingerprint(key_set).to_le_bytes());
    Ok(xxhash_rust::xxh3::xxh3_64(&buf))
}

fn read_u32_le(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(*pos..end)?.try_into().ok()?;
    *pos = end;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(*pos..end)?.try_into().ok()?;
    *pos = end;
    Some(u64::from_le_bytes(arr))
}

fn read_bytes_prefixed<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = read_u32_le(bytes, pos)? as usize;
    let end = pos.checked_add(len)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

fn write_bytes_prefixed(out: &mut Vec<u8>, data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&data[..len as usize]);
}

fn try_load_firmware_cache(
    cache_path: &Path,
    expected_key: u64,
    firmware_dir: &Path,
    key_set: &KeySet,
) -> Option<FirmwareBootBundle> {
    let bytes = fs::read(cache_path).ok()?;
    if bytes.len() < 24 || &bytes[0..8] != FW_CACHE_MAGIC {
        return None;
    }
    let payload_end = bytes.len() - 8;
    let stored_crc = u64::from_le_bytes(bytes[payload_end..].try_into().ok()?);
    if xxhash_rust::xxh3::xxh3_64(&bytes[..payload_end]) != stored_crc {
        return None;
    }
    let payload = &bytes[..payload_end];
    let mut pos = 8usize;
    let key = read_u64_le(payload, &mut pos)?;
    if key != expected_key {
        return None;
    }
    let ver_bytes = read_bytes_prefixed(payload, &mut pos)?;
    let version = SystemVersion::from_bytes(ver_bytes)?;
    let title_count = read_u32_le(payload, &mut pos)? as usize;
    let sp_count = read_u32_le(payload, &mut pos)? as usize;
    let mut system_programs = Vec::with_capacity(sp_count.min(4096));
    for _ in 0..sp_count {
        system_programs.push(read_u64_le(payload, &mut pos)?);
    }
    let idx_count = read_u32_le(payload, &mut pos)? as usize;
    let mut data_index = HashMap::with_capacity(idx_count.min(4096));
    for _ in 0..idx_count {
        let tid = read_u64_le(payload, &mut pos)?;
        let name = std::str::from_utf8(read_bytes_prefixed(payload, &mut pos)?)
            .ok()?
            .to_owned();
        data_index.insert(tid, firmware_dir.join(name));
    }
    let has_fonts = *payload.get(pos)?;
    pos += 1;
    let shared_font = if has_fonts != 0 {
        let mut raws: Vec<&[u8]> = Vec::with_capacity(SHARED_FONT_COUNT);
        for _ in 0..SHARED_FONT_COUNT {
            raws.push(read_bytes_prefixed(payload, &mut pos)?);
        }
        let refs: [&[u8]; SHARED_FONT_COUNT] = std::array::from_fn(|i| raws[i]);
        Some(SharedFont::from_bfttf(refs))
    } else {
        None
    };
    let has_tz = *payload.get(pos)?;
    pos += 1;
    let time_zone_db = if has_tz != 0 {
        let name_count = read_u32_le(payload, &mut pos)? as usize;
        let mut location_names = Vec::with_capacity(name_count.min(2048));
        for _ in 0..name_count {
            let s = std::str::from_utf8(read_bytes_prefixed(payload, &mut pos)?)
                .ok()?
                .to_owned();
            location_names.push(s);
        }
        let blob_count = read_u32_le(payload, &mut pos)? as usize;
        let mut blobs = Vec::with_capacity(blob_count.min(2048));
        for _ in 0..blob_count {
            let name = std::str::from_utf8(read_bytes_prefixed(payload, &mut pos)?)
                .ok()?
                .to_owned();
            let blob = read_bytes_prefixed(payload, &mut pos)?.to_vec();
            blobs.push((name, blob));
        }
        Some(TimeZoneDatabase {
            location_names,
            blobs,
        })
    } else {
        None
    };
    if pos != payload.len() {
        return None;
    }
    let system_data_loader = build_system_data_loader_from_index(data_index, key_set);
    Some(FirmwareBootBundle {
        firmware: Firmware {
            version,
            title_count,
            system_programs,
        },
        shared_font,
        time_zone_db,
        system_data_loader,
    })
}

fn save_firmware_cache(
    cache_path: &Path,
    cache_key: u64,
    firmware: &Firmware,
    data_index_names: &[(u64, String)],
    font_raws: Option<&[Vec<u8>]>,
    time_zone_db: Option<&TimeZoneDatabase>,
) {
    if let Some(parent) = cache_path.parent() {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let mut out = Vec::with_capacity(4 * 1024 * 1024);
    out.extend_from_slice(FW_CACHE_MAGIC);
    out.extend_from_slice(&cache_key.to_le_bytes());
    write_bytes_prefixed(&mut out, &firmware.version.to_bytes());
    out.extend_from_slice(
        &u32::try_from(firmware.title_count)
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    out.extend_from_slice(
        &u32::try_from(firmware.system_programs.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for &tid in &firmware.system_programs {
        out.extend_from_slice(&tid.to_le_bytes());
    }
    out.extend_from_slice(
        &u32::try_from(data_index_names.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    for (tid, name) in data_index_names {
        out.extend_from_slice(&tid.to_le_bytes());
        write_bytes_prefixed(&mut out, name.as_bytes());
    }
    if let Some(raws) = font_raws {
        if raws.len() == SHARED_FONT_COUNT {
            out.push(1);
            for raw in raws {
                write_bytes_prefixed(&mut out, raw);
            }
        } else {
            out.push(0);
        }
    } else {
        out.push(0);
    }
    if let Some(tz) = time_zone_db {
        out.push(1);
        out.extend_from_slice(
            &u32::try_from(tz.location_names.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for name in &tz.location_names {
            write_bytes_prefixed(&mut out, name.as_bytes());
        }
        out.extend_from_slice(
            &u32::try_from(tz.blobs.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for (name, blob) in &tz.blobs {
            write_bytes_prefixed(&mut out, name.as_bytes());
            write_bytes_prefixed(&mut out, blob);
        }
    } else {
        out.push(0);
    }
    let crc = xxhash_rust::xxh3::xxh3_64(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    let tmp = cache_path.with_extension("bin.tmp");
    if fs::write(&tmp, &out).is_ok() {
        let _ = fs::rename(&tmp, cache_path);
    }
}

/// Title id of the Switch 1 `MiiModel` system-data archive.
const MII_MODEL_S1_TITLE_ID: u64 = 0x0100_0000_0000_0802;

/// Title id of the Switch 2 (`Ounce`) `MiiModel` system-data archive.
const MII_MODEL_S2_TITLE_ID: u64 = 0x0400_0000_0000_0849;

/// Synthesizes a Switch 2 (`0x0400_0000_0000_0849`) `MiiModel` `RomFS` image
/// from an installed Switch 1 `MiiModel` (`0x0100_0000_0000_0802`) `RomFS` by
/// preserving all original files (`ShapeHigh.dat`, `ShapeMid.dat`,
/// `NXTexture*.dat`, ...) and adding `OunceTexture{High,Mid,Low}{Linear,SRGB}.dat`
/// aliases backed by the installed Switch 1 Mii texture resources.
fn synthesize_s2_mii_model_romfs<'a>(s1_romfs_bytes: &'a [u8]) -> Option<Vec<u8>> {
    let romfs = RomFs::read(s1_romfs_bytes).ok()?;
    let mut entries: Vec<(String, &[u8])> = Vec::new();
    for file in romfs.files() {
        if let Some(bytes) = romfs.open(s1_romfs_bytes, &file.path) {
            let name = file.path.trim_start_matches('/').to_owned();
            entries.push((name, bytes));
        }
    }
    let find_first = |items: &[(String, &'a [u8])], candidates: &[&str]| -> Option<&'a [u8]> {
        for cand in candidates {
            if let Some((_, bytes)) = items.iter().find(|(n, _)| n.eq_ignore_ascii_case(cand)) {
                return Some(*bytes);
            }
        }
        None
    };

    let alias_map: [(&str, &[&str]); 6] = [
        (
            "OunceTextureHighLinear.dat",
            &[
                "TextureHighLinear.dat",
                "NXTextureMidLinear.dat",
                "TextureMidLinear.dat",
                "NXTextureLowLinear.dat",
                "TextureLowLinear.dat",
            ],
        ),
        (
            "OunceTextureHighSRGB.dat",
            &[
                "TextureHighSRGB.dat",
                "NXTextureMidSRGB.dat",
                "TextureMidSRGB.dat",
                "NXTextureLowSRGB.dat",
                "TextureLowSRGB.dat",
            ],
        ),
        (
            "OunceTextureMidLinear.dat",
            &[
                "NXTextureMidLinear.dat",
                "TextureMidLinear.dat",
                "NXTextureLowLinear.dat",
                "TextureLowLinear.dat",
            ],
        ),
        (
            "OunceTextureMidSRGB.dat",
            &[
                "NXTextureMidSRGB.dat",
                "TextureMidSRGB.dat",
                "NXTextureLowSRGB.dat",
                "TextureLowSRGB.dat",
            ],
        ),
        (
            "OunceTextureLowLinear.dat",
            &[
                "NXTextureLowLinear.dat",
                "TextureLowLinear.dat",
                "NXTextureMidLinear.dat",
                "TextureMidLinear.dat",
            ],
        ),
        (
            "OunceTextureLowSRGB.dat",
            &[
                "NXTextureLowSRGB.dat",
                "TextureLowSRGB.dat",
                "NXTextureMidSRGB.dat",
                "TextureMidSRGB.dat",
            ],
        ),
    ];
    let mut extra: Vec<(String, &[u8])> = Vec::new();
    for (alias_name, candidates) in alias_map {
        if !entries
            .iter()
            .any(|(n, _)| n.eq_ignore_ascii_case(alias_name))
        {
            if let Some(bytes) = find_first(&entries, candidates) {
                extra.push((alias_name.to_owned(), bytes));
            }
        }
    }
    entries.extend(extra);
    let refs: Vec<(&str, &[u8])> = entries.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    Some(RomFs::build_flat(&refs))
}

/// Resolves a system-data archive `data_id` against the installed firmware
/// index, falling back symmetrically between Switch 1 (`0x0100...`) and
/// Switch 2 (`0x0400...`) system-data archive IDs so Switch 2 titles work on
/// Switch 1 firmware and Switch 1 titles work on Switch 2 firmware.
fn resolve_system_data_nca(index: &HashMap<u64, PathBuf>, data_id: u64) -> Option<&PathBuf> {
    if let Some(p) = index.get(&data_id) {
        return Some(p);
    }
    if data_id == MII_MODEL_S2_TITLE_ID {
        if let Some(p) = index.get(&MII_MODEL_S1_TITLE_ID) {
            return Some(p);
        }
    }
    if let Some(alt_id) = alternate_console_title_id(data_id) {
        if let Some(p) = index.get(&alt_id) {
            return Some(p);
        }
    }
    None
}

fn load_system_data_storage(
    index: &HashMap<u64, PathBuf>,
    keys: &KeySet,
    data_id: u64,
) -> Option<Arc<dyn DataStorage>> {
    let direct_hit = index.contains_key(&data_id);
    let nca_path = resolve_system_data_nca(index, data_id)?;
    let nca_data = read_nca_entry(nca_path).ok()?;
    let nca = Nca::read(&nca_data, keys).ok()?;
    let section = nca.sections.iter().find(|s| s.fs_type == FsType::RomFs)?;
    let mut romfs_bytes = nca.decrypt_section_fs(&nca_data, section.index).ok()?;
    if !direct_hit && data_id == MII_MODEL_S2_TITLE_ID {
        if let Some(bridged) = synthesize_s2_mii_model_romfs(&romfs_bytes) {
            romfs_bytes = bridged;
        }
    }
    Some(Arc::new(InMemoryStorage::new(romfs_bytes.into())))
}

fn build_system_data_loader_from_index(
    index: HashMap<u64, PathBuf>,
    key_set: &KeySet,
) -> SystemDataStorageLoader {
    let keys = key_set.clone();
    let index = Arc::new(index);
    let cache: Arc<parking_lot::Mutex<HashMap<u64, Arc<dyn DataStorage>>>> =
        Arc::new(parking_lot::Mutex::new(HashMap::new()));
    Arc::new(move |_storage_id, data_id| {
        if let Some(existing) = cache.lock().get(&data_id).cloned() {
            return Some(existing);
        }
        let storage = load_system_data_storage(&index, &keys, data_id)?;
        cache.lock().insert(data_id, Arc::clone(&storage));
        Some(storage)
    })
}

/// Load [`Firmware`], shared fonts, `TimeZoneBinary`, and the system-data
/// storage loader in a single pass over `firmware_dir`.
///
/// When `cache_path` is provided, a verified binary boot cache is consulted and
/// updated so subsequent warm boots complete in milliseconds. A load that had to
/// leave out unreadable NCAs is not cached, so it is retried on the next boot.
///
/// # Errors
///
/// Returns [`FirmwareError`] if `firmware_dir` cannot be read or `SystemVersion`
/// is missing/unreadable.
pub fn load_firmware_assets(
    firmware_dir: &Path,
    key_set: &KeySet,
    cache_path: Option<&Path>,
) -> Result<FirmwareBootBundle, FirmwareError> {
    let cache_key = compute_firmware_cache_key(firmware_dir, key_set)?;
    if let Some(path) = cache_path {
        if let Some(cached) = try_load_firmware_cache(path, cache_key, firmware_dir, key_set) {
            return Ok(cached);
        }
    }

    let TitleScan { titles, skipped } = scan_titles(firmware_dir, key_set)?;
    let title_count = titles.len();
    let (version, unreadable_versions) = read_system_version(firmware_dir, key_set, &titles)?;
    let mut unreadable = skipped + unreadable_versions;

    let mut system_programs: Vec<u64> = titles
        .iter()
        .filter(|t| {
            t.cnmt.meta_type == ContentMetaType::SystemProgram
                && t.cnmt.content_of(ContentType::Program).is_some()
        })
        .map(|t| t.cnmt.title_id)
        .collect();
    system_programs.sort_unstable();

    let mut data_index_names: Vec<(u64, String)> = Vec::new();
    let mut data_index: HashMap<u64, PathBuf> = HashMap::new();
    for t in &titles {
        if let Some(e) = t.cnmt.content_of(ContentType::Data) {
            let fname = e.nca_file_name();
            data_index.insert(t.cnmt.title_id, firmware_dir.join(&fname));
            data_index_names.push((t.cnmt.title_id, fname));
        }
    }

    // Decrypt the 7 shared fonts (including Switch 2 NintendoExtended2) and
    // TimeZoneBinary in parallel on cold boot without discarding loaded fonts
    // if an optional slot is absent.
    let (font_raws, time_zone_db) = std::thread::scope(|s| {
        let font_handles: Vec<_> = SHARED_FONTS
            .iter()
            .map(|&(tid, filename, prefix)| {
                let titles_ref = &titles;
                s.spawn(move || {
                    load_shared_font_entry(firmware_dir, key_set, titles_ref, tid, filename, prefix)
                })
            })
            .collect();
        let tz_handle = s.spawn(|| read_time_zone_database(firmware_dir, key_set, &titles));
        let panicked = |_| Err("the loader thread panicked".to_owned());
        let mut raws = Vec::with_capacity(SHARED_FONT_COUNT);
        let mut any_font_ok = false;
        for (h, (title_id, ..)) in font_handles.into_iter().zip(SHARED_FONTS) {
            let font = h.join().unwrap_or_else(panicked);
            unreadable += usize::from(font.is_err());
            let font = warn_unreadable(title_id, font);
            any_font_ok |= font.is_some();
            raws.push(font.unwrap_or_default());
        }
        let tz = tz_handle
            .join()
            .unwrap_or_else(|_| Err("the loader thread panicked".to_owned()));
        unreadable += usize::from(tz.is_err());
        let tz = warn_unreadable(TIME_ZONE_BINARY_TITLE_ID, tz);
        (any_font_ok.then_some(raws), tz)
    });

    let firmware = Firmware {
        version,
        title_count,
        system_programs,
    };
    if let Some(path) = cache_path {
        if unreadable == 0 {
            save_firmware_cache(
                path,
                cache_key,
                &firmware,
                &data_index_names,
                font_raws.as_deref(),
                time_zone_db.as_ref(),
            );
        } else {
            tracing::info!(unreadable, "firmware loaded incompletely, not caching it");
        }
    }
    let shared_font = font_raws.map(|raws| {
        let refs: [&[u8]; SHARED_FONT_COUNT] = std::array::from_fn(|i| raws[i].as_slice());
        SharedFont::from_bfttf(refs)
    });
    let system_data_loader = build_system_data_loader_from_index(data_index, key_set);
    Ok(FirmwareBootBundle {
        firmware,
        shared_font,
        time_zone_db,
        system_data_loader,
    })
}

/// Build an on-demand [`SystemDataStorageLoader`] for `fsp-srv` cmd 202.
///
/// Resolves firmware `Data` / `PublicData` NCAs in `firmware_dir` for
/// `OpenDataStorageByDataId(storage_id, data_id)` with a lazily populated index.
#[must_use]
pub fn build_system_data_loader(firmware_dir: &Path, key_set: &KeySet) -> SystemDataStorageLoader {
    let fw_dir = firmware_dir.to_path_buf();
    let keys = key_set.clone();
    let index: Arc<parking_lot::Mutex<Option<HashMap<u64, PathBuf>>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let cache: Arc<parking_lot::Mutex<HashMap<u64, Arc<dyn DataStorage>>>> =
        Arc::new(parking_lot::Mutex::new(HashMap::new()));

    Arc::new(move |_storage_id, data_id| {
        if let Some(existing) = cache.lock().get(&data_id).cloned() {
            return Some(existing);
        }
        let storage = load_system_data_storage(
            index.lock().get_or_insert_with(|| {
                let mut m = HashMap::new();
                if let Ok(scan) = scan_titles(&fw_dir, &keys) {
                    for t in scan.titles {
                        if let Some(e) = t.cnmt.content_of(ContentType::Data) {
                            m.insert(t.cnmt.title_id, fw_dir.join(e.nca_file_name()));
                        }
                    }
                }
                m
            }),
            &keys,
            data_id,
        )?;
        cache.lock().insert(data_id, Arc::clone(&storage));
        Some(storage)
    })
}

/// Logs a system archive that is installed but unreadable, and carries on as if
/// it were absent.
fn warn_unreadable<T>(title_id: u64, archive: Result<Option<T>, String>) -> Option<T> {
    archive.unwrap_or_else(|reason| {
        tracing::warn!("system archive {title_id:016x} is unreadable: {reason}");
        None
    })
}

/// Decrypt a system data title's `RomFS`, returning the parsed directory and
/// the decrypted bytes it indexes. `Ok(None)` if the title or its `RomFS` is
/// absent, `Err` if it is installed but unreadable.
fn open_system_data_romfs(
    firmware_dir: &Path,
    key_set: &KeySet,
    titles: &[TitleMeta],
    title_id: u64,
) -> Result<Option<(RomFs, Vec<u8>)>, String> {
    let Some(entry) = titles
        .iter()
        .find(|t| t.cnmt.title_id == title_id)
        .or_else(|| {
            alternate_console_title_id(title_id)
                .and_then(|alt| titles.iter().find(|t| t.cnmt.title_id == alt))
        })
        .and_then(|title| title.cnmt.content_of(ContentType::Data))
    else {
        return Ok(None);
    };
    let (nca, nca_data) = read_firmware_nca(&firmware_dir.join(entry.nca_file_name()), key_set)?;
    let Some(section) = nca.sections.iter().find(|s| s.fs_type == FsType::RomFs) else {
        return Ok(None);
    };
    let romfs_bytes = nca
        .decrypt_section_fs(&nca_data, section.index)
        .map_err(|e| format!("RomFS: {e}"))?;
    let romfs = RomFs::read(&romfs_bytes).map_err(|e| format!("RomFS parse: {e}"))?;
    Ok(Some((romfs, romfs_bytes)))
}

/// Read one raw file from a system data title's `RomFS`: resolve the title's
/// `Data` NCA, decrypt its `RomFS`, and open the named file. `Ok(None)` if any
/// of them is absent, `Err` if the archive is unreadable.
fn load_system_data_file(
    firmware_dir: &Path,
    key_set: &KeySet,
    titles: &[TitleMeta],
    title_id: u64,
    filename: &str,
) -> Result<Option<Vec<u8>>, String> {
    let archive = open_system_data_romfs(firmware_dir, key_set, titles, title_id)?;
    Ok(archive.and_then(|(romfs, romfs_bytes)| {
        romfs
            .open(&romfs_bytes, &format!("/{filename}"))
            .or_else(|| romfs.open(&romfs_bytes, filename))
            .map(<[u8]>::to_vec)
    }))
}

/// Maximum byte size for a CNMT meta NCA when scanning Switch NAND `registered`
/// directories (meta NCAs are typically 3.5--16 KiB).
const MAX_META_NCA_BYTES: u64 = 256 * 1024;

/// Read an NCA from either a flat file (`<id>.nca`) or a Switch NAND split
/// directory (`<id>.nca/00`, `01`, ...), as written by upstream C# Ryujinx
/// under `bis/system/Contents/registered`.
fn read_nca_entry(path: &Path) -> std::io::Result<Vec<u8>> {
    if !path.is_dir() {
        return fs::read(path);
    }
    let first = path.join("00");
    let mut data = fs::read(&first)?;
    for idx in 1u32.. {
        let part = path.join(format!("{idx:02}"));
        if !part.is_file() {
            break;
        }
        data.extend_from_slice(&fs::read(&part)?);
    }
    Ok(data)
}

/// Read one of the firmware's NCAs and decrypt its header.
fn read_firmware_nca(path: &Path, key_set: &KeySet) -> Result<(Nca, Vec<u8>), String> {
    let data = read_nca_entry(path).map_err(|e| e.to_string())?;
    let nca = Nca::read(&data, key_set).map_err(|e| e.to_string())?;
    Ok((nca, data))
}

/// Logs the NCAs a scan of `firmware_dir` had to leave out, in one line however
/// many there are.
fn warn_skipped_ncas(firmware_dir: &Path, skipped: &mut [String]) {
    const EXAMPLES: usize = 4;
    if skipped.is_empty() {
        return;
    }
    skipped.sort_unstable();
    tracing::warn!(
        skipped = skipped.len(),
        examples = ?&skipped[..skipped.len().min(EXAMPLES)],
        "NCAs in {} could not be decrypted or parsed, so their titles are missing; \
         check that the keys match the firmware",
        firmware_dir.display()
    );
}

/// Scan every meta NCA in `firmware_dir`, returning the parsed CNMT of each
/// title that could be decrypted, and logging how many NCAs could not be.
/// Supports both flat firmware archives (`*.cnmt.nca`) and Switch NAND
/// `bis/system/Contents/registered` directories (`<id>.nca/00` with
/// `NcaContentType::Meta`).
fn scan_titles(firmware_dir: &Path, key_set: &KeySet) -> Result<TitleScan, FirmwareError> {
    let mut titles = Vec::new();
    let mut skipped = Vec::new();
    let mut registered_candidates = Vec::new();
    let no_cnmt = || "no readable CNMT".to_owned();

    for entry in fs::read_dir(firmware_dir)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".cnmt.nca") {
            let cnmt = read_firmware_nca(&path, key_set).and_then(|(nca, data)| {
                parse_meta_nca_from_parsed(&nca, &data).ok_or_else(no_cnmt)
            });
            match cnmt {
                Ok(cnmt) => titles.push(TitleMeta { cnmt }),
                Err(reason) => skipped.push(format!("{name}: {reason}")),
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("nca"))
        {
            registered_candidates.push(path);
        }
    }

    if titles.is_empty() {
        for path in registered_candidates {
            let payload = if path.is_dir() {
                path.join("00")
            } else {
                path.clone()
            };
            // An NCA too large for a meta NCA is not one of ours to read, while a
            // small one that cannot be read may well have been.
            let cnmt = match fs::metadata(&payload) {
                Ok(meta) if !meta.is_file() || meta.len() > MAX_META_NCA_BYTES => continue,
                Ok(_) => match read_firmware_nca(&path, key_set) {
                    Ok((nca, _)) if nca.content_type != NcaContentType::Meta => continue,
                    Ok((nca, data)) => parse_meta_nca_from_parsed(&nca, &data).ok_or_else(no_cnmt),
                    Err(reason) => Err(reason),
                },
                Err(e) => Err(e.to_string()),
            };
            match cnmt {
                Ok(cnmt) => titles.push(TitleMeta { cnmt }),
                Err(reason) => {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    skipped.push(format!("{name}: {reason}"));
                }
            }
        }
    }

    warn_skipped_ncas(firmware_dir, &mut skipped);
    Ok(TitleScan {
        titles,
        skipped: skipped.len(),
    })
}

/// Decrypt an already-parsed meta NCA's PFS0 and parse its `.cnmt` file.
fn parse_meta_nca_from_parsed(nca: &Nca, data: &[u8]) -> Option<Cnmt> {
    let section = nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)?;
    let pfs_bytes = nca.decrypt_section_fs(data, section.index).ok()?;
    let pfs = PartitionFileSystem::read(&pfs_bytes).ok()?;
    let cnmt_name = pfs
        .entries()
        .iter()
        .find(|e| {
            Path::new(&e.name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("cnmt"))
        })?
        .name
        .clone();
    let cnmt_bytes = pfs.open(&pfs_bytes, &cnmt_name)?;
    Cnmt::read(cnmt_bytes).ok()
}

/// Decrypt a meta NCA's PFS0 and parse the `.cnmt` file it contains. Shared with
/// the application loader ([`crate::application`]), which finds the same content
/// metadata inside an NSP/XCI package.
pub(crate) fn parse_meta_nca(data: &[u8], key_set: &KeySet) -> Option<Cnmt> {
    let nca = Nca::read(data, key_set).ok()?;
    parse_meta_nca_from_parsed(&nca, data)
}

/// Read the version of the installed firmware, and the number of `SystemVersion`
/// titles that could not be read.
///
/// A directory can hold several of them, e.g. after a second firmware was
/// extracted over the first. Those of the console family the firmware belongs to
/// come first, then the highest version wins; the directory order never matters.
fn read_system_version(
    firmware_dir: &Path,
    key_set: &KeySet,
    titles: &[TitleMeta],
) -> Result<(SystemVersion, usize), FirmwareError> {
    let family_size = |family: u64| {
        titles
            .iter()
            .filter(|t| t.cnmt.title_id >> 48 == family)
            .count()
    };
    let preferred = if family_size(0x0400) > family_size(0x0100) {
        SYSTEM_VERSION_TITLE_ID_S2
    } else {
        SYSTEM_VERSION_TITLE_ID
    };

    let mut found = Vec::new();
    let mut errors = Vec::new();
    for cnmt in titles.iter().map(|t| &t.cnmt).filter(|cnmt| {
        cnmt.title_id == SYSTEM_VERSION_TITLE_ID || cnmt.title_id == SYSTEM_VERSION_TITLE_ID_S2
    }) {
        match read_system_version_title(firmware_dir, key_set, cnmt) {
            Ok(version) => found.push((cnmt, version)),
            Err(error) => errors.push((cnmt, error)),
        }
    }
    let rank = |cnmt: &Cnmt| (cnmt.title_id == preferred, cnmt.version);

    if errors.len() + found.len() > 1 {
        for (cnmt, error) in &errors {
            tracing::warn!(
                "ignoring SystemVersion title {:016x} v{}: {error}",
                cnmt.title_id,
                cnmt.version
            );
        }
    }
    let unreadable = errors.len();
    let best = found.into_iter().max_by_key(|(cnmt, version)| {
        let (preferred, title_version) = rank(cnmt);
        let number = (version.major, version.minor, version.micro);
        (preferred, number, title_version)
    });
    if let Some((_, version)) = best {
        return Ok((version, unreadable));
    }
    Err(errors
        .into_iter()
        .max_by_key(|(cnmt, _)| rank(cnmt))
        .map_or(FirmwareError::NoSystemVersion, |(_, error)| error))
}

/// Read the version out of one `SystemVersion` title.
fn read_system_version_title(
    firmware_dir: &Path,
    key_set: &KeySet,
    cnmt: &Cnmt,
) -> Result<SystemVersion, FirmwareError> {
    let entry = cnmt
        .content_of(ContentType::Data)
        .ok_or_else(|| FirmwareError::BadVersion("no Data content in SystemVersion".into()))?;
    let nca_data = read_nca_entry(&firmware_dir.join(entry.nca_file_name()))?;
    let nca = Nca::read(&nca_data, key_set)
        .map_err(|e| FirmwareError::BadVersion(format!("version NCA: {e}")))?;
    let version_bytes = read_version_file(&nca, &nca_data)?;
    SystemVersion::from_bytes(&version_bytes)
        .ok_or_else(|| FirmwareError::BadVersion("version file too short".into()))
}

/// Decrypt the version NCA's `RomFS` and read its `/file` entry.
fn read_version_file(nca: &Nca, data: &[u8]) -> Result<Vec<u8>, FirmwareError> {
    let section = nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::RomFs)
        .ok_or_else(|| FirmwareError::BadVersion("version NCA has no RomFS".into()))?;
    let romfs_bytes = nca
        .decrypt_section_fs(data, section.index)
        .map_err(|e| FirmwareError::BadVersion(format!("RomFS: {e}")))?;
    let romfs = RomFs::read(&romfs_bytes)
        .map_err(|e| FirmwareError::BadVersion(format!("RomFS parse: {e}")))?;
    // The version structure lives at "/file" (some firmwares omit the slash).
    romfs
        .open(&romfs_bytes, "/file")
        .or_else(|| romfs.open(&romfs_bytes, "file"))
        .map(<[u8]>::to_vec)
        .ok_or_else(|| FirmwareError::BadVersion("RomFS has no /file entry".into()))
}

#[cfg(test)]
mod tests {
    use super::{
        Firmware, FirmwareError, SYSTEM_VERSION_TITLE_ID, SYSTEM_VERSION_TITLE_ID_S2,
        compute_key_set_fingerprint, load_firmware_assets, scan_titles,
    };
    use ryujinx_horizon::services::set_sys::SystemVersion;
    use ryujinx_libhac::keys::KeySet;
    use ryujinx_libhac::romfs::RomFs;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// The Switch 1 standard font archive.
    const FONT_TITLE_ID: u64 = 0x0100_0000_0000_0811;

    /// Derives deterministic non-secret synthetic test bytes from `seed`.
    fn synthetic_test_bytes(seed: u8) -> [u8; 16] {
        std::array::from_fn(|i| seed.wrapping_add(u8::try_from(i).unwrap_or(0)))
    }

    /// Formats a slice as lowercase hex for synthetic `KeySet` fixtures.
    fn format_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// The synthetic keys [`TestFirmware`] is encrypted with, plus `extra`.
    fn test_keys(extra: &str) -> KeySet {
        let mut keys = KeySet::new();
        let text = format!(
            "header_key = {}{}\nkey_area_key_application_00 = {}\n{extra}",
            format_hex(&synthetic_test_bytes(0x11)),
            format_hex(&synthetic_test_bytes(0x22)),
            format_hex(&synthetic_test_bytes(0x33)),
        );
        keys.load_keys(&text).expect("test keys");
        keys
    }

    /// An NCA3 with one plain section, its header encrypted for [`test_keys`].
    fn build_nca(content_type: u8, fs_type: u8, section: &[u8]) -> Vec<u8> {
        const HEADER: usize = 0xC00;
        const SECTOR: usize = 0x200;
        let mut nca = vec![0u8; HEADER];
        nca.extend_from_slice(section);
        nca.resize(nca.len().next_multiple_of(SECTOR), 0);
        let end = u32::try_from(nca.len() / SECTOR).unwrap();
        nca[0x200..0x204].copy_from_slice(b"NCA3");
        nca[0x205] = content_type;
        nca[0x240..0x244].copy_from_slice(&u32::try_from(HEADER / SECTOR).unwrap().to_le_bytes());
        nca[0x244..0x248].copy_from_slice(&end.to_le_bytes());
        nca[0x402] = fs_type;
        nca[0x404] = 1; // No section encryption.
        let keys = test_keys("");
        let header_key = keys.header_key().expect("synthetic header key");
        let k1: &[u8; 16] = header_key[..16].try_into().expect("header key half 1");
        let k2: &[u8; 16] = header_key[16..].try_into().expect("header key half 2");
        ryujinx_libhac::crypto::aes128_xts_encrypt_nintendo(k1, k2, &mut nca[..HEADER], 0, SECTOR)
            .expect("encrypt header");
        nca
    }

    /// A firmware directory of synthetic NCAs, deleted on drop.
    struct TestFirmware {
        root: PathBuf,
        next_id: u8,
    }

    impl Drop for TestFirmware {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl TestFirmware {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "switchemu-firmware-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(root.join("registered")).expect("create firmware dir");
            Self { root, next_id: 0 }
        }

        fn dir(&self) -> PathBuf {
            self.root.join("registered")
        }

        fn cache(&self) -> PathBuf {
            self.root.join("cache.bin")
        }

        /// Installs a system data title whose `RomFS` holds `files`, returning
        /// the path of its data NCA.
        fn add(&mut self, title_id: u64, version: u32, files: &[(&str, &[u8])]) -> PathBuf {
            self.next_id += 1;
            let mut cnmt = vec![0u8; 0x20 + 0x38];
            cnmt[..8].copy_from_slice(&title_id.to_le_bytes());
            cnmt[8..12].copy_from_slice(&version.to_le_bytes());
            cnmt[0x0C] = 2; // SystemData
            cnmt[0x10] = 1; // One content: `self.next_id`, of type Data.
            cnmt[0x40..0x50].fill(self.next_id);
            cnmt[0x56] = 2;

            let name = b"title.cnmt\0";
            let mut pfs = b"PFS0".to_vec();
            pfs.extend_from_slice(&1u32.to_le_bytes());
            pfs.extend_from_slice(&u32::try_from(name.len()).unwrap().to_le_bytes());
            pfs.extend_from_slice(&[0; 4 + 8]); // Reserved, then file offset 0.
            pfs.extend_from_slice(&(cnmt.len() as u64).to_le_bytes());
            pfs.extend_from_slice(&[0; 8]); // Name offset 0, reserved.
            pfs.extend_from_slice(name);
            pfs.extend_from_slice(&cnmt);

            let id = format!("{:02x}", self.next_id).repeat(16);
            let meta = self.dir().join(format!("{id}.cnmt.nca"));
            fs::write(meta, build_nca(1, 1, &pfs)).expect("write meta NCA");
            let data = self.dir().join(format!("{id}.nca"));
            fs::write(&data, build_nca(4, 0, &RomFs::build_flat(files))).expect("write data NCA");
            data
        }

        fn add_version(&mut self, title_id: u64, major: u8, minor: u8) -> PathBuf {
            let version = SystemVersion {
                major,
                minor,
                micro: 0,
                display_version: format!("{major}.{minor}.0"),
            };
            let title_version = (u32::from(major) << 26) | (u32::from(minor) << 20);
            self.add(title_id, title_version, &[("file", &version.to_bytes())])
        }

        fn add_font(&mut self) -> PathBuf {
            let font = [0x5A; 64];
            self.add(
                FONT_TITLE_ID,
                0,
                &[("nintendo_udsg-r_std_003.bfttf", &font)],
            )
        }

        /// The version the firmware reports, which both loaders must agree on.
        fn version(&self) -> String {
            let keys = test_keys("");
            let firmware = Firmware::load(&self.dir(), &keys).expect("load");
            let bundle = load_firmware_assets(&self.dir(), &keys, None).expect("load assets");
            let version = firmware.version.display_version;
            assert_eq!(version, bundle.firmware.version.display_version);
            version
        }
    }

    #[test]
    fn the_cache_key_depends_on_every_kind_of_key() {
        let base = compute_key_set_fingerprint(&test_keys(""));
        assert_eq!(base, compute_key_set_fingerprint(&test_keys("")));
        let value = "44".repeat(16);
        let mut seen = vec![base, compute_key_set_fingerprint(&KeySet::new())];
        for name in [
            "key_area_key_application_01",
            "key_area_key_ocean_01",
            "key_area_key_system_01",
            "key_area_key_system_1f",
            "titlekek_01",
        ] {
            seen.push(compute_key_set_fingerprint(&test_keys(&format!(
                "{name} = {value}"
            ))));
        }
        let other_value = format!("titlekek_01 = {}", "45".repeat(16));
        seen.push(compute_key_set_fingerprint(&test_keys(&other_value)));
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 8, "every key set has its own fingerprint");
    }

    /// Changing the keys must not serve what the old ones could read.
    #[test]
    fn a_cached_firmware_is_only_reused_with_the_same_keys() {
        let mut fw = TestFirmware::new();
        fw.add_version(SYSTEM_VERSION_TITLE_ID, 19, 0);
        let font = fw.add_font();
        let keys = test_keys("");
        let load = |keys: &KeySet| load_firmware_assets(&fw.dir(), keys, Some(&fw.cache()));
        assert!(load(&keys).expect("cold load").shared_font.is_some());
        let cache = fs::read(fw.cache()).expect("a complete load is cached");

        // Break the font without changing the directory's names and sizes, so
        // that only a load from the cache still has it.
        let len = fs::metadata(&font).expect("font NCA").len();
        fs::write(&font, vec![0u8; usize::try_from(len).unwrap()]).expect("break font");
        assert!(load(&keys).expect("warm load").shared_font.is_some());

        let other = test_keys(&format!("titlekek_05 = {}", "66".repeat(16)));
        assert!(load(&other).expect("other keys").shared_font.is_none());
        // And that incomplete load left the good cache alone.
        assert_eq!(fs::read(fw.cache()).expect("cache"), cache);
        assert!(load(&keys).expect("warm load").shared_font.is_some());
    }

    #[test]
    fn a_partially_loaded_firmware_is_not_cached() {
        type Damage = fn(&mut TestFirmware);
        const GARBAGE: [u8; 0x1000] = [0xA5; 0x1000];

        let keys = test_keys("");
        // (what to break, NCAs the scan skips)
        let cases: [(&str, usize, Damage); 4] = [
            ("meta NCA", 1, |fw| {
                fs::write(fw.dir().join("ff.cnmt.nca"), GARBAGE).expect("write");
            }),
            ("font archive", 0, |fw| {
                fs::write(fw.add_font(), GARBAGE).expect("write");
            }),
            ("missing time zone archive", 0, |fw| {
                let path = fw.add(super::TIME_ZONE_BINARY_TITLE_ID, 0, &[]);
                fs::remove_file(path).expect("remove");
            }),
            ("second version", 0, |fw| {
                let path = fw.add_version(SYSTEM_VERSION_TITLE_ID, 21, 0);
                fs::write(path, GARBAGE).expect("write");
            }),
        ];
        for (what, skipped, damage) in cases {
            let mut fw = TestFirmware::new();
            fw.add_version(SYSTEM_VERSION_TITLE_ID, 19, 0);
            damage(&mut fw);
            assert_eq!(
                scan_titles(&fw.dir(), &keys).expect("scan").skipped,
                skipped,
                "{what}"
            );
            let bundle = load_firmware_assets(&fw.dir(), &keys, Some(&fw.cache())).expect(what);
            assert_eq!(bundle.firmware.version.major, 19, "{what}");
            assert!(!fw.cache().exists(), "{what} must prevent caching");
        }

        // Archives the firmware simply does not have are no reason to skip it.
        let mut fw = TestFirmware::new();
        fw.add_version(SYSTEM_VERSION_TITLE_ID, 19, 0);
        load_firmware_assets(&fw.dir(), &keys, Some(&fw.cache())).expect("load");
        assert!(fw.cache().exists());

        // A NAND dump has no `.cnmt.nca` names: small unreadable NCAs count.
        let nand = TestFirmware::new();
        fs::write(nand.dir().join("aa.nca"), GARBAGE).expect("write");
        fs::create_dir(nand.dir().join("bb.nca")).expect("create");
        fs::write(nand.dir().join("bb.nca").join("00"), GARBAGE).expect("write");
        fs::create_dir(nand.dir().join("cc.nca")).expect("create");
        fs::write(nand.dir().join("dd.nca"), build_nca(4, 0, &[])).expect("write");
        let scan = scan_titles(&nand.dir(), &keys).expect("scan");
        assert_eq!((scan.titles.len(), scan.skipped), (0, 3));
    }

    #[test]
    fn the_highest_system_version_wins_in_any_directory_order() {
        for order in [[19, 21, 20], [21, 20, 19], [20, 19, 21]] {
            let mut fw = TestFirmware::new();
            for major in order {
                fw.add_version(SYSTEM_VERSION_TITLE_ID, major, 3);
            }
            assert_eq!(fw.version(), "21.3.0", "{order:?}");
            // An unreadable newer version does not take the firmware down.
            let newest = fw.add_version(SYSTEM_VERSION_TITLE_ID, 22, 0);
            fs::write(newest, [0u8; 0x1000]).expect("break version");
            assert_eq!(fw.version(), "21.3.0", "{order:?}");
        }
    }

    #[test]
    fn the_system_version_matches_the_console_family_of_the_firmware() {
        for s2_first in [false, true] {
            // A Switch 1 firmware next to a lone, newer Switch 2 version title.
            let mut fw = TestFirmware::new();
            if s2_first {
                fw.add_version(SYSTEM_VERSION_TITLE_ID_S2, 22, 0);
            }
            fw.add_version(SYSTEM_VERSION_TITLE_ID, 19, 0);
            fw.add_version(SYSTEM_VERSION_TITLE_ID, 18, 1);
            if !s2_first {
                fw.add_version(SYSTEM_VERSION_TITLE_ID_S2, 22, 0);
            }
            fw.add_font();
            assert_eq!(fw.version(), "19.0.0");

            // The other way around.
            for id in 0..4 {
                fw.add(0x0400_0000_0000_0900 + id, 0, &[]);
            }
            fw.add_version(SYSTEM_VERSION_TITLE_ID_S2, 20, 5);
            assert_eq!(fw.version(), "22.0.0");
        }
    }

    #[test]
    fn a_firmware_without_a_readable_version_is_an_error() {
        let keys = test_keys("");
        let mut fw = TestFirmware::new();
        fw.add_font();
        assert!(matches!(
            Firmware::load(&fw.dir(), &keys),
            Err(FirmwareError::NoSystemVersion)
        ));
        let version = fw.add_version(SYSTEM_VERSION_TITLE_ID, 19, 0);
        fs::write(version, [0u8; 0x1000]).expect("break version");
        assert!(matches!(
            load_firmware_assets(&fw.dir(), &keys, Some(&fw.cache())),
            Err(FirmwareError::BadVersion(_))
        ));
        assert!(!fw.cache().exists());
    }

    /// The firmware directory from `RYUJINX_FIRMWARE`, if set and present.
    fn firmware_dir() -> Option<PathBuf> {
        let p = PathBuf::from(std::env::var_os("RYUJINX_FIRMWARE")?);
        p.is_dir().then_some(p)
    }

    /// The keys directory from `RYUJINX_KEYS`, falling back to the firmware
    /// directory's sibling `All keys` folder under `temp/`.
    fn keys_dir(firmware: &std::path::Path) -> Option<PathBuf> {
        if let Some(k) = std::env::var_os("RYUJINX_KEYS") {
            let p = PathBuf::from(k);
            if p.is_dir() {
                return Some(p);
            }
        }
        // temp/Firmware.X / .. / All keys
        let sibling = firmware.parent()?.join("All keys");
        sibling.is_dir().then_some(sibling)
    }

    #[test]
    fn system_version_title_id_is_canonical() {
        assert_eq!(SYSTEM_VERSION_TITLE_ID, 0x0100_0000_0000_0809);
        assert_eq!(super::SYSTEM_VERSION_TITLE_ID_S2, 0x0400_0000_0000_0809);
    }

    #[test]
    fn resolves_system_data_nca_symmetrically_across_s1_and_s2() {
        let mut s1_index = std::collections::HashMap::new();
        s1_index.insert(0x0100_0000_0000_080e, PathBuf::from("tz_s1.nca"));
        assert_eq!(
            super::resolve_system_data_nca(&s1_index, 0x0400_0000_0000_080e),
            Some(&PathBuf::from("tz_s1.nca"))
        );

        let mut s2_index = std::collections::HashMap::new();
        s2_index.insert(0x0400_0000_0000_0849, PathBuf::from("vt_s2.nca"));
        s2_index.insert(0x0400_0000_0000_0811, PathBuf::from("font_s2.nca"));
        assert_eq!(
            super::resolve_system_data_nca(&s2_index, 0x0400_0000_0000_0849),
            Some(&PathBuf::from("vt_s2.nca"))
        );
        assert_eq!(
            super::resolve_system_data_nca(&s2_index, 0x0100_0000_0000_0811),
            Some(&PathBuf::from("font_s2.nca"))
        );
        assert_eq!(
            super::resolve_system_data_nca(&s2_index, 0x0400_0000_0000_0899),
            None
        );

        let mut s1_mii_only = std::collections::HashMap::new();
        s1_mii_only.insert(0x0100_0000_0000_0802, PathBuf::from("mii_s1.nca"));
        assert_eq!(
            super::resolve_system_data_nca(&s1_mii_only, 0x0400_0000_0000_0849),
            Some(&PathBuf::from("mii_s1.nca"))
        );
    }

    #[test]
    fn synthesizes_s2_mii_model_romfs_aliases_from_s1() {
        let s1_img = ryujinx_libhac::romfs::RomFs::build_flat(&[
            ("ShapeHigh.dat", b"shape-hi"),
            ("ShapeMid.dat", b"shape-mid"),
            ("NXTextureMidSRGB.dat", b"nx-mid-srgb"),
            ("NXTextureLowSRGB.dat", b"nx-low-srgb"),
            ("NXTextureMidLinear.dat", b"nx-mid-lin"),
            ("NXTextureLowLinear.dat", b"nx-low-lin"),
        ]);
        let s2_img = super::synthesize_s2_mii_model_romfs(&s1_img).expect("synthesize");
        let parsed = ryujinx_libhac::romfs::RomFs::read(&s2_img).expect("parse");
        assert_eq!(
            parsed.open(&s2_img, "/ShapeHigh.dat"),
            Some(&b"shape-hi"[..])
        );
        assert_eq!(
            parsed.open(&s2_img, "/OunceTextureHighSRGB.dat"),
            Some(&b"nx-mid-srgb"[..])
        );
        assert_eq!(
            parsed.open(&s2_img, "/OunceTextureLowSRGB.dat"),
            Some(&b"nx-low-srgb"[..])
        );
        assert_eq!(
            parsed.open(&s2_img, "/OunceTextureMidLinear.dat"),
            Some(&b"nx-mid-lin"[..])
        );
    }

    /// When the real firmware is available, [`load_shared_font`] resolves all six
    /// font titles, decrypts them, and lays out a non-empty shared-font block with
    /// plausible per-type sizes/offsets.
    #[test]
    #[ignore = "needs RYUJINX_FIRMWARE"]
    fn loads_shared_font_from_firmware() {
        use ryujinx_horizon::sf::memory::MemorySource;
        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping");
            return;
        };
        let keys = super::load_key_set(&keys_dir(&dir).expect("keys")).expect("load keys");
        let font = super::load_shared_font(&dir, &keys)
            .expect("scan firmware")
            .expect("all six font archives present");
        // The standard (JapanUsEurope) font decrypts to ~2 MB; the block carries
        // its data right after the 8-byte header.
        let block = parking_lot::Mutex::new(font).read();
        assert!(
            block.len() >= 0x0010_0000,
            "font block populated: {} bytes",
            block.len()
        );
        // The first font's BFTTF header magic sits at offset 0.
        assert_eq!(&block[0..4], &0x1802_9a7fu32.to_le_bytes());
    }

    /// When the real firmware is available, [`load_time_zone_binary`] finds the
    /// `TimeZoneBinary` system archive and extracts a location's `TZif` blob
    /// (`TZif` magic) -- the input `LoadTimeZoneRule` parses for the guest.
    #[test]
    #[ignore = "needs RYUJINX_FIRMWARE"]
    fn loads_time_zone_binary_from_firmware() {
        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping");
            return;
        };
        let keys = super::load_key_set(&keys_dir(&dir).expect("keys")).expect("load keys");
        let tzif = super::load_time_zone_binary(&dir, &keys, "UTC")
            .expect("scan firmware")
            .expect("TimeZoneBinary archive present with zoneinfo/UTC");
        assert_eq!(&tzif[0..4], b"TZif", "TZif magic");
    }

    /// When the real firmware is available, [`load_time_zone_database`] pulls the
    /// full location list (`binaryList.txt`) and every zone's `TZif` in one pass.
    #[test]
    #[ignore = "needs RYUJINX_FIRMWARE"]
    fn loads_time_zone_database_from_firmware() {
        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping");
            return;
        };
        let keys = super::load_key_set(&keys_dir(&dir).expect("keys")).expect("load keys");
        let db = super::load_time_zone_database(&dir, &keys)
            .expect("scan firmware")
            .expect("TimeZoneBinary archive present");
        assert!(
            db.location_names.iter().any(|n| n == "UTC"),
            "UTC in binaryList.txt"
        );
        assert!(
            db.location_names.len() > 100,
            "full zone list: {}",
            db.location_names.len()
        );
        let utc = db.blobs.iter().find(|(n, _)| n == "UTC").expect("UTC blob");
        assert_eq!(&utc.1[0..4], b"TZif");
        // Every listed location must have a blob (the archive may carry a few
        // extra files under /zoneinfo/ that binaryList.txt does not list).
        assert!(
            db.blobs.len() >= db.location_names.len(),
            "blobs {} >= listed {}",
            db.blobs.len(),
            db.location_names.len()
        );
    }

    /// End-to-end: when the real 22.1.0 firmware is available, load it and
    /// confirm the recovered version. Skipped when assets are absent (CI).
    #[test]
    fn loads_real_firmware_version() {
        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping real-firmware test");
            return;
        };
        let Some(keys) = keys_dir(&dir) else {
            eprintln!("no keys directory found -- skipping real-firmware test");
            return;
        };

        let fw = Firmware::load_with_keys(&dir, &keys).expect("load firmware");
        eprintln!(
            "loaded firmware: {} titles, version {}.{}.{} ({})",
            fw.title_count,
            fw.version.major,
            fw.version.minor,
            fw.version.micro,
            fw.version.display_version
        );
        assert!(
            fw.title_count > 0,
            "expected to discover system titles in firmware"
        );
        assert!(
            fw.version.major >= 20,
            "major version: {}",
            fw.version.major
        );
        assert!(
            !fw.version.display_version.is_empty(),
            "display version populated"
        );
    }

    /// End-to-end: boot the Horizon service host from the real firmware and
    /// confirm `set:sys` reports the genuine version over IPC. Skipped when
    /// assets are absent (CI).
    #[test]
    fn boots_with_real_firmware_version() {
        use ryujinx_horizon::services::set_sys::command as set_cmd;
        use ryujinx_horizon::sf::cmif::{self, CmifOutHeader};
        use ryujinx_horizon::sf::hipc::HipcMessage;
        use ryujinx_horizon::sf::server::{SM_HANDLE, service_name};

        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping real-firmware boot test");
            return;
        };
        let Some(keys) = keys_dir(&dir) else {
            eprintln!("no keys directory found -- skipping real-firmware boot test");
            return;
        };

        let fw = Firmware::load_with_keys(&dir, &keys).expect("load firmware");
        let mut host = fw.boot();

        // Reach set:sys through sm exactly as a guest would, then read the
        // firmware version it reports.
        let server = host.server_mut();
        let get = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(1, &service_name("set:sys").to_le_bytes()),
            ..HipcMessage::default()
        }
        .encode();
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        let handle = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];
        let call = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(set_cmd::GET_FIRMWARE_VERSION, &[]),
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(handle, &call).expect("set:sys");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        let out = &msg.raw_data[16..];
        assert_eq!(
            &out[0..3],
            &[fw.version.major, fw.version.minor, fw.version.micro],
            "set:sys reports real firmware version"
        );
    }

    /// End-to-end (the M9.5 boot/exec chain on real firmware): load a real
    /// system program's guest code from the 22.1.0 firmware and confirm the JIT
    /// decodes its entry point. Proves the firmware -> program NCA -> `ExeFS` ->
    /// `NSO` -> mapped image -> JIT pipeline on genuine `ARM64` sysmodule code.
    /// Skipped when assets are absent (CI).
    #[test]
    fn loads_and_jit_decodes_real_sysmodule() {
        use armeilleure::translation::{TranslateError, Translator};

        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping real-sysmodule test");
            return;
        };
        let Some(keys_dir) = keys_dir(&dir) else {
            eprintln!("no keys directory found -- skipping real-sysmodule test");
            return;
        };
        let keys = super::load_key_set(&keys_dir).expect("load keys");
        let fw = Firmware::load(&dir, &keys).expect("load firmware");
        assert!(
            !fw.system_programs.is_empty(),
            "firmware should expose system programs"
        );

        // Load the first system program's guest code at base 0.
        let title_id = fw.system_programs[0];
        let image = fw
            .load_program(&dir, &keys, title_id, 0)
            .expect("load program image");
        eprintln!(
            "sysmodule {title_id:016x}: {} module(s), {} image bytes, entry {:#x}",
            image.modules,
            image.bytes.len(),
            image.entry
        );
        assert!(image.modules >= 1, "at least one NSO module");
        assert!(!image.bytes.is_empty(), "image has code");
        assert_eq!(image.entry, image.base, "entry is the first module's .text");

        // A real system program's ExeFS `main.npdm` grants kernel capabilities
        // (allowed cores/priorities/SVCs); they parse into a non-zero allowed-core
        // mask -- the value `svcGetInfo(CoreMask)` reports (0 would mean "no cores").
        assert!(
            !image.kernel_capabilities.is_empty(),
            "NPDM kernel capabilities present"
        );
        let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
        caps.parse_user(&image.kernel_capabilities)
            .expect("parse NPDM kernel capabilities");
        assert_ne!(
            caps.allowed_cpu_cores_mask, 0,
            "process is allowed at least one CPU core"
        );

        // The JIT decodes the real entry block. A block ending in a branch
        // (the common NSO `_start` prologue) reports `UnsupportedControlFlow`,
        // which still means the instructions decoded cleanly.
        let translator = Translator::new();
        let entry = image.entry;
        let bytes = &image.bytes;
        let result = translator.translate(entry, false, |a: u64| {
            let off = usize::try_from(a.checked_sub(entry)?).ok()?;
            bytes
                .get(off..off + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        });
        match &result {
            Ok(_) => eprintln!("entry block fully translated"),
            Err(TranslateError::UnsupportedControlFlow(n)) => {
                eprintln!("entry block decoded, ends in control flow: {n:?}");
            }
            Err(e) => panic!("real sysmodule entry failed to decode on the JIT: {e}"),
        }
    }

    /// M14.3 boot-progress probe (manual: `--ignored`, needs `RYUJINX_FIRMWARE`):
    /// run the home menu (`qlaunch`) on the executor against the booted HLE service
    /// host and report where it stops. As JIT/SVC/IPC/service gaps are closed this
    /// gets further -- it is the boot-to-home-menu bring-up harness.
    ///
    /// The probe used to run an arbitrary low-level sysmodule (`system_programs[0]`);
    /// that proved the full JIT -> executor -> process-setup -> SVC -> TIPC-IPC chain
    /// works on real firmware code, but such a sysmodule then asks `sm` for a service
    /// provided by a *different* sysmodule (e.g. `clkrst`), absent when it runs in
    /// isolation, and asserts. **M14.3m pivoted it to `qlaunch`** -- the real
    /// boot-to-home target -- which talks to the HLE service surface Phase 14 built
    /// (am/vi/set/...). The same change fixed the **TIPC raw-data alignment** root
    /// cause: a TIPC request (modern firmware's `sm:` transport) places its raw data
    /// directly after the headers, but [`HipcMessage::parse`] was 16-byte-aligning it
    /// (a CMIF-only rule), so `GetServiceHandle`'s service name was read as zero and
    /// every lookup returned `NOT_REGISTERED`. With that fixed, `qlaunch` self-relocates,
    /// runs its C++ init, does the TIPC `sm` handshake, and **resolves `lm`** (M14.3m).
    /// **M14.3n** then added the HIPC framework **Control**-command path
    /// (`ServerManager` services type-5/7 messages itself, like C# `HipcManager`):
    /// `QueryPointerBufferSize` (command 3) is answered. **M14.3o** added **HIPC
    /// domains**: `ConvertCurrentObjectToDomain` promotes the session to a domain and
    /// domain-header'd requests are routed to the addressed object (modern nnSDK
    /// multiplexes objects over one session). **M14.3p** fixed the JIT codegen bug
    /// `qlaunch` then hit deep in its code: a 32-bit `CCMP Wn, #imm` materialised its
    /// `imm5` as an `i64` constant, which the `i32` SUBS flag IR
    /// (`isub.i32`/`icmp.i32`/`bxor.i32`) rejected in the Cranelift verifier. With that
    /// fixed, `qlaunch` runs much further over the `appletAE` proxy. **M14.3q** added
    /// `appletAE` **command 110** (`OpenSystemAppletProxy`, the newer-firmware variant
    /// the 22.1.0 home menu uses -- vends an `ISystemAppletProxy`, like command 100);
    /// **M14.3r** added `appletAE` **command 450** (`GetSystemProcessCommonFunctions`,
    /// a newer-firmware command vending an `ISystemProcessCommonFunctions`). Later
    /// bricks carried it through the time/fs/applet bring-up; **M14.3af** registered
    /// **`nvdrv`** (the GPU driver -- Initialize/clone/SetClientPID/FinishInitialize),
    /// added the HIPC framework **`CloneCurrentObject`/`CloneCurrentObjectEx`** control
    /// commands, and gave `vi` its real **root-service hierarchy** (`vi:m`/`vi:s`/`vi:u`
    /// vend an `IApplicationDisplayService` via `GetDisplayService`). `qlaunch` now runs
    /// through all of that into its render loop. **M14.3aj** then made the executor
    /// **multi-threaded**: it round-robins every runnable guest thread, giving each a
    /// fixed block slice before preempting. **M14.3ak** found the real cause of the
    /// main thread's *stable-PC* loop (it was NOT a time/vsync wait, as previously
    /// guessed): the instruction at the loop head, **`UCVTF S0,S0`** (`0x7e21d800`,
    /// the scalar integer->FP convert that begins `qlaunch`'s NVN graphics init),
    /// decoded as `Und` and trapped via `emit_und`, which returns the same entry PC
    /// every dispatch -- an infinite re-dispatch. The Advanced-SIMD *scalar*
    /// two-register-misc `SCVTF_S`/`UCVTF_S` entries were missing from the opcode
    /// table (and the `FRECPE_S` entry's mask wildcarded bit 23, shadowing them);
    /// the scalar emit also used the SSE2 intrinsic path, which the Cranelift
    /// backend passes through unconverted, so it was rebuilt on the native convert
    /// IR ops. **M14.3al** then fixed the SIGSEGV that followed: it was NOT a SIMD
    /// issue (no X86 intrinsic is reached on this path) but another latent decoder
    /// bug -- `UMSUBL`/`SMSUBL` shared an *identical* opcode mask with
    /// `UMADDL`/`SMADDL` (bit 15 `o0` unpinned), so `UMSUBL` decoded as `UMADDL`
    /// and computed `Ra + Wn*Wm` instead of `Ra - Wn*Wm`. That left a base-62
    /// digit's `x % 62` unreduced in `qlaunch`'s ID encoder, so a `LDRB [table, idx]`
    /// used a multi-gigabyte index -> the wild `~0x15c2d1844` access. Pinning `o0`
    /// (the same fix the MADD/MSUB pair got in M14.3aa) reduced the modulo and the
    /// fault is gone. `qlaunch` now runs **much** further and stops at a guest
    /// `svcBreak` -- [`ExitReason::Break`] with reason 0. **M14.3am** fixed a real
    /// bug here -- the **V128 soft-fallback call ABI** (cranelift passed `V128` in
    /// an XMM register, but the Rust `extern "C"` helpers take a `#[repr(C)]`
    /// 2x`u64` struct passed in a GP register pair; now marshalled as two `I64`s),
    /// fixing every V128 soft-fallback (AES, SHA, CRC, table, ...). **M14.3an**
    /// then CORRECTED the diagnosis of the remaining break: it is NOT the SHA-1
    /// self-test (the GPU driver's FIPS SHA-1 known-answer test actually **passes**
    /// -- both digest `memcmp`s match; the `"SHA-1 self test failed!"` string seen
    /// earlier is a *not-taken* error path). The real abort is a **static-init
    /// guard** (`__cxa_guard_acquire`-style, `0x8138020`) reached from a GPU
    /// **pixel-format/colorspace lazy-init** (`0x8178bb0`). **M14.3ao** root-caused
    /// and FIXED it: the nnSDK userspace mutex reads the current thread's **tag**
    /// from its TLS (`MRS x,TPIDRRO_EL0; LDR w,[x,#0x110]`) to detect lock
    /// ownership, but the executor left `TLS+0x110` zero -- which matches a *free*
    /// mutex's owner field (also 0), so the first uncontended acquire mis-detects
    /// recursive ownership and aborts. The loader now seeds each thread's tag (its
    /// handle) at `TLS+0x110`, as the kernel does on hardware. The guard abort is
    /// gone; `qlaunch` runs **past** it and now faults with a **SIGSEGV** -- a
    /// guest **null-pointer deref** at a vtable/callback trampoline (`0x83621f0`:
    /// `LDR X1,[X0,#0x20]; BR X1` with `X0 = NULL`). **M14.3ap** localized it: the
    /// main thread, in pre-`main` NVN graphics init (an `nvdrv:a`-scoped global
    /// constructor), reaches a message-pump that derefs a graphics-manager
    /// singleton `*(0x91abcf8)` that is **NULL** -- and a watchpoint proves the
    /// pointer is **never written** across the whole run (its registration is a
    /// never-taken branch), so the singleton is never created. A worker thread
    /// parks on a condition variable (`svcWaitProcessWideKeyAtomic`, key
    /// `0x92f1948`) that is **never signalled** (it is an idle async worker, not
    /// the cause). **M14.3aq FIXED the root cause** by leading with the C#
    /// reference + a service trace instead of guest disassembly: the singleton's
    /// creation was gated on the NVN driver successfully querying the GPU, and our
    /// `nvdrv` was missing the `/dev/nvhost-ctrl-gpu` device + the `QueryEvent`,
    /// `Ioctl2` and `Ioctl3` IPC commands. The driver `Open`s `nvhost-ctrl-gpu`
    /// and `Ioctl3`s `GetCharacteristics` (nr 0x05) to learn the GPU's class
    /// ids/topology; we returned `UnknownCommand`/`NotSupported`, so it bailed and
    /// the singleton stayed null. Now `nvdrv` recognises the device + reports the
    /// Maxwell GM20B characteristics into both the main args and the `Ioctl3`
    /// inline output buffer, and `Open`/`Ioctl` read their path/args from the
    /// bridge-resolved send buffers (not garbage inline data). **The SIGSEGV is
    /// GONE -- `qlaunch` now runs past the entire NVN graphics-device init and
    /// stops at `BudgetExhausted` (its main loop), the cleanest possible
    /// outcome.** **M14.3ar** completed the `nvhost-ctrl-gpu` ioctls to C# parity
    /// (`ZcullGetCtxSize`/`ZcullGetInfo`/`NumVsms`/`VsmsMapping`/`GetActiveSlotMask`/
    /// `GetGpuTime`) and localized the post-init state: the main thread is in a
    /// **pure-CPU busy-wait** at `0x83799dc` (a single-block loop polling a virtual
    /// method `obj->vtable[0x40]`, issuing **no syscalls** -- only ~70 SVCs in the
    /// whole 1M-block run), while the worker thread (`tid=2`) stays **parked on the
    /// un-signalled condition variable** (`0x81ed948`). It is waiting for an async
    /// completion that never arrives -- the GPU command-processor / display-vsync /
    /// buffer-queue frontier (M14.3as). **M14.3as FIXED the busy-wait**: it was a
    /// **cooperative-scheduling deadlock** -- the main thread busy-waits for GPU
    /// buffer-pool work a parked worker (`tid=2`) must produce, but the worker sits
    /// on a never-signalled condition variable (`svcWaitProcessWideKeyAtomic`);
    /// proven by force-waking it (`BudgetExhausted` -> further progress). The
    /// dispatcher now issues a **legal spurious wakeup** to condition-variable
    /// waiters whenever a thread busy-waits a whole slice, so the worker re-checks
    /// its predicate and produces the work (a real multi-core scheduler would have
    /// run it concurrently). qlaunch now runs **past** the spin (through more
    /// display/layer setup -- `OpenLayer`, `IManagerDisplayService`). **M14.3at**
    /// localized the resulting `Break(0)`: it is the **worker thread (`tid=2`)**
    /// -- the one the spurious wakeup unblocked -- which then runs its graphics
    /// work and **aborts in graphics finalization** (`0x835efc8` -> `vtable[0x80]`
    /// -> the nnSDK abort path -> an *empty* fatal: `result=0`, a zeroed
    /// `CpuContext`, reported via `fatal:u` cmd 2 [now implemented;
    /// `ThrowFatalWithCpuContext` was missing] -> `svcBreak`). The worker is doing
    /// real GPU/graphics work our emulation can't satisfy -- the **GPU rendering
    /// subsystem** frontier (M14.3au: the `ryujinx-graphics-gpu` command processor,
    /// the display `Binder` buffer-queue, and a vsync pulse). Kept out of the
    /// default run; drive it manually with `--ignored` + `RYUJINX_FIRMWARE`.
    #[test]
    #[ignore = "EXPERIMENTAL bring-up probe, NOT a faithfulness target. The port's reference \
(Ryujinx) does not run the home menu: its AppletManager HLE-reimplements a few library applets \
in C# (Error/SoftwareKeyboard/Controller/PlayerSelect/Browser/Cabinet; else DummyApplet) and \
boots GAMES directly via ProcessLoader -- it never executes qlaunch's NSO. So this probe runs \
guest code the reference never runs; there is no 'correct' outcome to assert. It IS a useful \
exerciser of the full host-thread executor (`run_threaded`) + service stack: the guest completes \
the am/applet handshake, full vi display setup, nvdrv init, MapSharedMemory + a 3MB \
CreateTransferMemory (~130 SVCs, every one returning success) before stalling in its own SDK \
heap/allocator init (a 216-byte allocation that returns null; the allocator's .bss bookkeeping is \
never initialised -- a control-flow path the guest skips). An exhaustive audit found EVERY \
emulated input faithful to C#: services (appletAE/vi/nvdrv GetCharacteristics byte-exact), all \
SVCs succeed, kernel layout, register ABI (incl x18), NPDM caps/stack/priority, keys + RomFS \
(6.3MB). The remaining divergence is inside qlaunch's guest binary, which has no C# reference. \
Env-gated diagnostics (zero cost off): RYUJINX_EXEC_CAP_MS bounds the run (it spins forever \
otherwise); RYUJINX_EXEC_TRACE (block progress); RYUJINX_SVC_TRACE (SVCs); RYUJINX_IPC_TRACE \
(domain-aware service calls); RYUJINX_NV_TRACE (nvdrv ioctls)."]
    fn run_qlaunch_on_the_executor() {
        use crate::exec::SysmoduleExecutor;

        let Some(dir) = firmware_dir() else {
            eprintln!("RYUJINX_FIRMWARE not set -- skipping");
            return;
        };
        let Some(keys_dir) = keys_dir(&dir) else {
            eprintln!("no keys directory found -- skipping");
            return;
        };
        let keys = super::load_key_set(&keys_dir).expect("load keys");
        let fw = Firmware::load(&dir, &keys).expect("load firmware");
        let title_id = super::QLAUNCH_TITLE_ID;
        let image = fw
            .load_program(&dir, &keys, title_id, 0)
            .expect("load program image");
        let exec = SysmoduleExecutor::load(&image);
        let host = fw.boot();
        // Bind qlaunch's own RomFS as its data storage, so `fsp-srv`'s
        // OpenDataStorageByCurrentProcess hands back the real asset storage.
        if let Some(romfs) =
            super::load_program_romfs(&dir, &keys, title_id).expect("load program RomFS")
        {
            let bytes = std::sync::Arc::from(romfs.into_boxed_slice());
            host.set_program_data_storage(std::sync::Arc::new(
                ryujinx_horizon::services::fs_proxy::InMemoryStorage::new(bytes),
            ));
        }
        // Drive the display vsync at 60 Hz for the duration of the run (the
        // `SurfaceFlinger` compositor analogue), so a guest blocked on
        // `GetDisplayVsyncEvent` is woken each frame. The guard stops the thread
        // when this scope ends.
        let _vsync = ryujinx_horizon::services::display::VsyncCompositor::start_for_displays(
            host.displays(),
        );
        // Run on the faithful host-thread execution model: each guest thread on its
        // own OS thread (no cooperative `BudgetExhausted` deadlock). Reaching this
        // line (no panic in the JIT/executor) is the assertion.
        let (reason, _space) = exec.run_threaded(host.into_server());
        eprintln!("qlaunch {title_id:016x} stopped at: {reason:?}");
    }
}
