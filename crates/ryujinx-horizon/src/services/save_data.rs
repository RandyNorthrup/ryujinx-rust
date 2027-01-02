// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Save-data storage: the host-backed store behind `fsp-srv`'s save commands.
//!
//! Port of the save-data half of C# `Ryujinx.HLE.HOS.Services.Fs.IFileSystemProxy`
//! and the `LibHac` services it wraps (`SaveDataFileSystemService[Impl]`,
//! `SaveDataFileSystemCreator`, `SaveDataIndexer`, `DirectorySaveDataFileSystem`,
//! `FileSystemInterfaceAdapter` + `FileInterfaceAdapter`/`DirectoryInterfaceAdapter`).
//!
//! Layout on the host mirrors C# exactly (everything under the emulator data
//! dir): each space has a save root (`bis/user/save`, `bis/system/save`,
//! `bis/user/temp`, `sdcard/Nintendo/save`, `bis/safe/save`), each save is the
//! directory `<root>/<save_data_id:016x>` -- C# runs `LibHac` with
//! `IsPseudoSaveData = true`, so saves are plain directories, never formatted
//! save images. Inside, `LibHac`'s `DirectorySaveDataFileSystem` keeps `/0` (the
//! committed data games read), `/1` (the working copy writes go to; `Commit`
//! publishes it to `/0`) and the 0x200-byte extra-data blobs `ExtraData0`
//! (committed) / `ExtraData1` (working), which carry the full
//! [`SaveDataAttribute`] -- making the directory tree self-describing.
//!
//! The one deliberate divergence from `LibHac` internals: the save-data *indexer*
//! (attribute -> id map) is rebuilt by scanning the save directories'
//! `ExtraData0` blobs instead of persisting `LibHac`'s private `imkvdb.arc`
//! key-value archive inside save `8000000000000000`. The indexer is a server
//! implementation detail the guest can never read directly; every wire-visible
//! behaviour (ids, `TargetNotFound`, enumeration order by id) is preserved.
//! Access-control (FAC) checks are permissive for the same reason C# replaces
//! SD-card encryption with a pass-through: a real title's own save calls always
//! carry sufficient rights, and nothing in the HLE process model can forge a
//! caller identity.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::services::UNKNOWN_COMMAND;
use crate::services::result;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// fs result codes (module 2) used by the save-data machinery. Values follow
/// the canonical `LibHac` `ResultFs` descriptions (see
/// `ryujinx-horizon-common`'s result-name table).
pub mod rc {
    use crate::services::result;

    /// `PathNotFound` (2002-0001).
    pub const PATH_NOT_FOUND: u32 = result(2, 1);
    /// `PathAlreadyExists` (2002-0002).
    pub const PATH_ALREADY_EXISTS: u32 = result(2, 2);
    /// `TargetLocked` (2002-0007).
    pub const TARGET_LOCKED: u32 = result(2, 7);
    /// `DirectoryNotEmpty` (2002-0008).
    pub const DIRECTORY_NOT_EMPTY: u32 = result(2, 8);
    /// `UsableSpaceNotEnough` (2002-0030).
    pub const USABLE_SPACE_NOT_ENOUGH: u32 = result(2, 30);
    /// `TargetNotFound` (2002-1002) -- "no such save data".
    pub const TARGET_NOT_FOUND: u32 = result(2, 1002);
    /// `OutOfRange` (2002-3005) -- offset/size out of bounds.
    pub const OUT_OF_RANGE: u32 = result(2, 3005);
    /// `InvalidArgument` (2002-6001).
    pub const INVALID_ARGUMENT: u32 = result(2, 6001);
    /// `TooLongPath` (2002-6003).
    pub const TOO_LONG_PATH: u32 = result(2, 6003);
    /// `InvalidCharacter` (2002-6004).
    pub const INVALID_CHARACTER: u32 = result(2, 6004);
    /// `InvalidPathFormat` (2002-6005).
    pub const INVALID_PATH_FORMAT: u32 = result(2, 6005);
    /// `DirectoryUndeletable` (2002-6031) -- delete of "/".
    pub const DIRECTORY_UNDELETABLE: u32 = result(2, 6031);
    /// `DirectoryUnrenamable` (2002-6032) -- rename where one path contains the other.
    pub const DIRECTORY_UNRENAMABLE: u32 = result(2, 6032);
    /// `InvalidOffset` (2002-6061).
    pub const INVALID_OFFSET: u32 = result(2, 6061);
    /// `InvalidSize` (2002-6062).
    pub const INVALID_SIZE: u32 = result(2, 6062);
    /// `NullptrArgument` (2002-6063).
    pub const NULLPTR_ARGUMENT: u32 = result(2, 6063);
    /// `InvalidModeForFileOpen` (2002-6072).
    pub const INVALID_MODE_FOR_FILE_OPEN: u32 = result(2, 6072);
    /// `InvalidSaveDataSpaceId` (2002-6082).
    pub const INVALID_SAVE_DATA_SPACE_ID: u32 = result(2, 6082);
    /// `ReadUnpermitted` (2002-6202).
    pub const READ_UNPERMITTED: u32 = result(2, 6202);
    /// `WriteUnpermitted` (2002-6203).
    pub const WRITE_UNPERMITTED: u32 = result(2, 6203);
    /// `FileExtensionWithoutOpenModeAllowAppend` (2002-6201).
    pub const FILE_EXTENSION_WITHOUT_ALLOW_APPEND: u32 = result(2, 6201);
    /// `UnsupportedWriteForReadOnlyFileSystem` (2002-6369).
    pub const UNSUPPORTED_WRITE_FOR_READ_ONLY: u32 = result(2, 6369);
    /// `SaveDataExtending` (2002-6906).
    pub const SAVE_DATA_EXTENDING: u32 = result(2, 6906);
    /// Host I/O failure surfaced as the fs data-corrupted range base (2002-4000).
    pub const DATA_CORRUPTED: u32 = result(2, 4000);
}

/// `SaveDataType` (u8): the kind of save data an attribute names.
pub mod save_data_type {
    /// System save data.
    pub const SYSTEM: u8 = 0;
    /// Per-user account save data.
    pub const ACCOUNT: u8 = 1;
    /// BCAT delivery cache storage.
    pub const BCAT: u8 = 2;
    /// Device (user-independent) save data.
    pub const DEVICE: u8 = 3;
    /// Temporary storage (no journal, cleared on boot).
    pub const TEMPORARY: u8 = 4;
    /// Cache storage.
    pub const CACHE: u8 = 5;
    /// System BCAT storage.
    pub const SYSTEM_BCAT: u8 = 6;
}

/// `SaveDataSpaceId` (u8): which storage a save lives on.
pub mod space_id {
    /// The system BIS partition.
    pub const SYSTEM: u8 = 0;
    /// The user BIS partition.
    pub const USER: u8 = 1;
    /// System saves on the SD card.
    pub const SD_SYSTEM: u8 = 2;
    /// Temporary storage.
    pub const TEMPORARY: u8 = 3;
    /// User saves on the SD card.
    pub const SD_USER: u8 = 4;
    /// The proper-system partition (aliases onto System).
    pub const PROPER_SYSTEM: u8 = 100;
    /// The safe-mode partition (aliases onto System).
    pub const SAFE_MODE: u8 = 101;
}

/// `ProperSystem`/`SafeMode` alias onto the `System` indexer (`LibHac`
/// `ConvertToRealSpaceId`).
#[must_use]
pub const fn real_space_id(space: u8) -> u8 {
    match space {
        space_id::PROPER_SYSTEM | space_id::SAFE_MODE => space_id::SYSTEM,
        other => other,
    }
}

/// The id of the save-data indexer's own system save (`SaveData.SaveIndexerId`).
pub const SAVE_INDEXER_ID: u64 = 0x8000_0000_0000_0000;

/// `nn::fs::SaveDataAttribute` -- the 0x40-byte key naming one save.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SaveDataAttribute {
    /// Owning program (0 = resolve to the calling application).
    pub program_id: u64,
    /// Account user id as `(high, low)` -- byte-identical to `nn::account::Uid`.
    pub user_id: (u64, u64),
    /// Static (system) save-data id; bit 63 set marks a system save.
    pub static_save_data_id: u64,
    /// [`save_data_type`] value.
    pub ty: u8,
    /// `SaveDataRank` (0 primary, 1 secondary).
    pub rank: u8,
    /// Cache-storage index.
    pub index: u16,
}

impl SaveDataAttribute {
    /// Byte length of the wire struct.
    pub const SIZE: usize = 0x40;

    /// Parse from the CMIF raw-data bytes (`None` if `bytes` is too short).
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(0..Self::SIZE)?;
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        Some(Self {
            program_id: u64_at(0x00),
            user_id: (u64_at(0x08), u64_at(0x10)),
            static_save_data_id: u64_at(0x18),
            ty: b[0x20],
            rank: b[0x21],
            index: u16::from_le_bytes(b[0x22..0x24].try_into().unwrap_or([0; 2])),
        })
    }

    /// Encode to the 0x40-byte wire struct.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0x00..0x08].copy_from_slice(&self.program_id.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&self.user_id.0.to_le_bytes());
        out[0x10..0x18].copy_from_slice(&self.user_id.1.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.static_save_data_id.to_le_bytes());
        out[0x20] = self.ty;
        out[0x21] = self.rank;
        out[0x22..0x24].copy_from_slice(&self.index.to_le_bytes());
        out
    }
}

/// `nn::fs::SaveDataCreationInfo` -- the 0x40-byte creation parameters.
#[derive(Debug, Clone, Copy, Default)]
pub struct SaveDataCreationInfo {
    /// Data size in bytes.
    pub size: i64,
    /// Journal size in bytes.
    pub journal_size: i64,
    /// Block size (fs uses 0x4000).
    pub block_size: i64,
    /// Owning program id.
    pub owner_id: u64,
    /// `SaveDataFlags`.
    pub flags: u32,
    /// [`space_id`] value the save is created in.
    pub space_id: u8,
}

impl SaveDataCreationInfo {
    /// Byte length of the wire struct.
    pub const SIZE: usize = 0x40;

    /// Parse from the CMIF raw-data bytes.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(0..Self::SIZE)?;
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        let i64_at = |o: usize| i64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        Some(Self {
            size: i64_at(0x00),
            journal_size: i64_at(0x08),
            block_size: i64_at(0x10),
            owner_id: u64_at(0x18),
            flags: u32::from_le_bytes(b[0x20..0x24].try_into().unwrap_or([0; 4])),
            space_id: b[0x24],
        })
    }
}

/// `nn::fs::SaveDataExtraData` -- the 0x200-byte per-save metadata blob
/// (`ExtraData0`/`ExtraData1` files of a directory save).
#[derive(Debug, Clone, Copy, Default)]
pub struct SaveDataExtraData {
    /// The save's attribute key.
    pub attribute: SaveDataAttribute,
    /// Owning program id.
    pub owner_id: u64,
    /// POSIX creation/commit timestamp.
    pub timestamp: i64,
    /// `SaveDataFlags`.
    pub flags: u32,
    /// `SaveDataFormatType` (0 normal, 1 no-journal).
    pub format_type: u8,
    /// Data size in bytes.
    pub data_size: i64,
    /// Journal size in bytes.
    pub journal_size: i64,
    /// Random non-zero id stamped at creation.
    pub commit_id: i64,
}

impl SaveDataExtraData {
    /// Byte length of the wire struct.
    pub const SIZE: usize = 0x200;

    /// Parse from a 0x200-byte blob.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(0..Self::SIZE)?;
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        let i64_at = |o: usize| i64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        Some(Self {
            attribute: SaveDataAttribute::parse(b)?,
            owner_id: u64_at(0x40),
            timestamp: i64_at(0x48),
            flags: u32::from_le_bytes(b[0x50..0x54].try_into().unwrap_or([0; 4])),
            format_type: b[0x54],
            data_size: i64_at(0x58),
            journal_size: i64_at(0x60),
            commit_id: i64_at(0x68),
        })
    }

    /// Encode to the 0x200-byte wire blob.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0x00..0x40].copy_from_slice(&self.attribute.encode());
        out[0x40..0x48].copy_from_slice(&self.owner_id.to_le_bytes());
        out[0x48..0x50].copy_from_slice(&self.timestamp.to_le_bytes());
        out[0x50..0x54].copy_from_slice(&self.flags.to_le_bytes());
        out[0x54] = self.format_type;
        out[0x58..0x60].copy_from_slice(&self.data_size.to_le_bytes());
        out[0x60..0x68].copy_from_slice(&self.journal_size.to_le_bytes());
        out[0x68..0x70].copy_from_slice(&self.commit_id.to_le_bytes());
        out
    }
}

/// `nn::fs::SaveDataInfo` -- one 0x60-byte record of the info readers.
#[derive(Debug, Clone, Copy)]
pub struct SaveDataInfo {
    /// The assigned save-data id.
    pub save_data_id: u64,
    /// [`space_id`] value the save lives in.
    pub space_id: u8,
    /// The save's attribute key.
    pub attribute: SaveDataAttribute,
    /// Data size in bytes.
    pub size: i64,
    /// `SaveDataState` (0 = Normal).
    pub state: u8,
}

impl SaveDataInfo {
    /// Byte length of the wire struct.
    pub const SIZE: usize = 0x60;

    /// Encode to the 0x60-byte wire struct.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0x00..0x08].copy_from_slice(&self.save_data_id.to_le_bytes());
        out[0x08] = self.space_id;
        out[0x09] = self.attribute.ty;
        out[0x10..0x18].copy_from_slice(&self.attribute.user_id.0.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.attribute.user_id.1.to_le_bytes());
        out[0x20..0x28].copy_from_slice(&self.attribute.static_save_data_id.to_le_bytes());
        out[0x28..0x30].copy_from_slice(&self.attribute.program_id.to_le_bytes());
        out[0x30..0x38].copy_from_slice(&self.size.to_le_bytes());
        out[0x38..0x3A].copy_from_slice(&self.attribute.index.to_le_bytes());
        out[0x3A] = self.attribute.rank;
        out[0x3B] = 0; // SaveDataState::Normal
        out
    }
}

/// `nn::fs::SaveDataFilter` -- the 0x48-byte filter of `FindSaveDataWithFilter`
/// and the filtered info readers.
// The five independent enable booleans are the wire struct's exact layout
// (one byte each at offsets 0..5); folding them into flags would misrepresent
// the format this parses.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaveDataFilter {
    /// Match on `attribute.program_id`.
    pub by_program_id: bool,
    /// Match on `attribute.ty`.
    pub by_type: bool,
    /// Match on `attribute.user_id`.
    pub by_user_id: bool,
    /// Match on `attribute.static_save_data_id`.
    pub by_save_data_id: bool,
    /// Match on `attribute.index`.
    pub by_index: bool,
    /// The attribute values the enabled criteria compare against.
    pub attribute: SaveDataAttribute,
}

impl SaveDataFilter {
    /// Byte length of the wire struct.
    pub const SIZE: usize = 0x48;

    /// Parse from the CMIF raw-data bytes.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(0..Self::SIZE)?;
        Some(Self {
            by_program_id: b[0] != 0,
            by_type: b[1] != 0,
            by_user_id: b[2] != 0,
            by_save_data_id: b[3] != 0,
            by_index: b[4] != 0,
            attribute: SaveDataAttribute::parse(&b[8..])?,
        })
    }

    /// Whether `info` matches every enabled criterion.
    #[must_use]
    pub fn matches(&self, info: &SaveDataInfo) -> bool {
        (!self.by_program_id || info.attribute.program_id == self.attribute.program_id)
            && (!self.by_type || info.attribute.ty == self.attribute.ty)
            && (!self.by_user_id || info.attribute.user_id == self.attribute.user_id)
            && (!self.by_save_data_id
                || info.attribute.static_save_data_id == self.attribute.static_save_data_id)
            && (!self.by_index || info.attribute.index == self.attribute.index)
    }
}

// ---------------------------------------------------------------------------
// Guest path normalization
// ---------------------------------------------------------------------------

/// Normalize a guest fs path (the NUL-terminated UTF-8 string of a 0x301
/// pointer buffer) to its canonical component list.
///
/// Mirrors `LibHac` `PathNormalizer` under the default `PathFlags`: the path
/// must start with `/`; `.` components collapse; `..` pops (escaping the root
/// is a path-format error); backslashes are invalid characters; the string is
/// bounded at 0x300.
///
/// # Errors
///
/// `TooLongPath`, `InvalidCharacter` or `InvalidPathFormat` per the rules
/// above.
pub fn normalize_path(raw: &[u8]) -> Result<Vec<String>, u32> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let s = std::str::from_utf8(&raw[..end]).map_err(|_| rc::INVALID_CHARACTER)?;
    if s.len() > 0x300 {
        return Err(rc::TOO_LONG_PATH);
    }
    if !s.starts_with('/') {
        return Err(rc::INVALID_PATH_FORMAT);
    }
    if s.contains('\\') {
        return Err(rc::INVALID_CHARACTER);
    }
    let mut components: Vec<String> = Vec::new();
    for part in s.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if components.pop().is_none() {
                    return Err(rc::INVALID_PATH_FORMAT);
                }
            }
            other => components.push(other.to_owned()),
        }
    }
    Ok(components)
}

// ---------------------------------------------------------------------------
// The store
// ---------------------------------------------------------------------------

/// One indexed save: the attribute key plus its assigned id and size.
#[derive(Debug, Clone)]
struct IndexEntry {
    space_id: u8,
    attribute: SaveDataAttribute,
    save_data_id: u64,
    size: i64,
}

/// The save-data store: the indexer plus the host directory layout, shared by
/// `fsp-srv` and `am` (`EnsureSaveData`). One per boot (C#: one `LibHac` FS
/// server per `HOS.Horizon`).
pub struct SaveDataStore {
    root: PathBuf,
    state: Mutex<StoreState>,
}

#[derive(Default)]
struct StoreState {
    /// Whether the host tree has been scanned yet (lazy, so a boot that never
    /// touches save data never creates host directories).
    loaded: bool,
    entries: Vec<IndexEntry>,
    last_published_id: u64,
    /// Guest paths currently opened for write per save id -- `LibHac`'s base
    /// `Fsa` layer returns `TargetLocked` for a second write-mode open.
    write_locks: Arc<Mutex<HashSet<(u64, String)>>>,
    /// Save-data ids currently opened read-write (concurrent RW opens of the
    /// same save return `TargetLocked`; read-only opens bypass this lock).
    open_rw_saves: Arc<Mutex<HashSet<u64>>>,
}

impl StoreState {
    /// Look up a save by id across the indexer (delete / extra-data commands).
    fn find_by_id(&self, save_data_id: u64) -> Option<IndexEntry> {
        self.entries
            .iter()
            .find(|e| e.save_data_id == save_data_id)
            .cloned()
    }
}

/// Shared handle to the boot's save-data store.
pub type SharedSaveData = Arc<SaveDataStore>;

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The default emulator data root (the C# `AppDataManager.BaseDirPath`
/// analogue): `$XDG_DATA_HOME/ryujinx-rust` or `~/.local/share/ryujinx-rust`.
#[must_use]
pub fn default_data_root() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME").map_or_else(
        || {
            let home = std::env::var_os("HOME").unwrap_or_else(|| ".".into());
            PathBuf::from(home).join(".local/share/ryujinx-rust")
        },
        |x| PathBuf::from(x).join("ryujinx-rust"),
    )
}

impl SaveDataStore {
    /// Create a store rooted at the host directory `root` (nothing is created
    /// until save data is actually touched).
    #[must_use]
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            state: Mutex::new(StoreState::default()),
        }
    }

    /// The host emulator data root directory (parent of `bis/` and `sdcard/`).
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The host save root for a space (C# `SaveDataFileSystemServiceImpl.
    /// OpenSaveDataDirectoryFileSystem` + `EmulatedBisFileSystemCreator` paths).
    fn space_dir(&self, space: u8, temporary: bool) -> Result<PathBuf, u32> {
        let sub = match real_space_id(space) {
            space_id::SYSTEM => "bis/system/save",
            space_id::USER if temporary => "bis/user/temp",
            space_id::USER => "bis/user/save",
            space_id::TEMPORARY => "bis/user/temp",
            space_id::SD_SYSTEM | space_id::SD_USER => "sdcard/Nintendo/save",
            _ => return Err(rc::INVALID_ARGUMENT),
        };
        Ok(self.root.join(sub))
    }

    /// The host directory of one save.
    fn save_dir(&self, space: u8, ty: u8, save_data_id: u64) -> Result<PathBuf, u32> {
        Ok(self
            .space_dir(space, ty == save_data_type::TEMPORARY)?
            .join(format!("{save_data_id:016x}")))
    }

    /// Scan the host tree once, rebuilding the indexer from each save's
    /// committed `ExtraData0` blob.
    fn ensure_loaded(&self, state: &mut StoreState) {
        if state.loaded {
            return;
        }
        state.loaded = true;
        let spaces = [
            (space_id::SYSTEM, "bis/system/save"),
            (space_id::USER, "bis/user/save"),
            (space_id::TEMPORARY, "bis/user/temp"),
            (space_id::SD_USER, "sdcard/Nintendo/save"),
        ];
        for (space, sub) in spaces {
            let dir = self.root.join(sub);
            let Ok(read) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in read.flatten() {
                let name = entry.file_name();
                let Some(id) = name.to_str().and_then(|n| u64::from_str_radix(n, 16).ok()) else {
                    continue;
                };
                // Claim the id even when the extra data is beyond repair, so a
                // new save is never created on top of that directory.
                if id & SAVE_INDEXER_ID == 0 {
                    state.last_published_id = state.last_published_id.max(id);
                }
                let Ok(extra) = load_extra_data(&entry.path()) else {
                    tracing::warn!(
                        "save data {id:016x} has no readable extra data; leaving it out of the index"
                    );
                    continue;
                };
                state.entries.push(IndexEntry {
                    space_id: space,
                    attribute: extra.attribute,
                    save_data_id: id,
                    size: extra.data_size,
                });
            }
        }
    }

    /// Create save data (fsp-srv `CreateSaveDataFileSystem`, cmd 22/23; also
    /// the launch-time / `am` `EnsureSaveData` path). Mirrors `LibHac`
    /// `CreateSaveDataFileSystemCore` with `IsPseudoSaveData = true`: assign
    /// the id (static for system saves, published otherwise), create the plain
    /// save directory (with `/0`, `/1`) and write the initial extra data.
    ///
    /// # Errors
    ///
    /// `PathAlreadyExists` when the attribute is already indexed; the fs
    /// data-corrupted result on host I/O failure; `InvalidArgument` for an
    /// unknown space.
    pub fn create(
        &self,
        space: u8,
        attribute: &SaveDataAttribute,
        info: &SaveDataCreationInfo,
    ) -> Result<u64, u32> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let space = real_space_id(space);
        if state
            .entries
            .iter()
            .any(|e| e.space_id == space && e.attribute == *attribute)
        {
            return Err(rc::PATH_ALREADY_EXISTS);
        }
        let save_data_id = if attribute.static_save_data_id != 0 {
            attribute.static_save_data_id
        } else {
            state.last_published_id += 1;
            state.last_published_id
        };

        let dir = self.save_dir(space, attribute.ty, save_data_id)?;
        std::fs::create_dir_all(dir.join("0")).map_err(|_| rc::DATA_CORRUPTED)?;
        std::fs::create_dir_all(dir.join("1")).map_err(|_| rc::DATA_CORRUPTED)?;
        let extra = SaveDataExtraData {
            attribute: *attribute,
            owner_id: info.owner_id,
            timestamp: posix_now(),
            flags: info.flags,
            format_type: u8::from(attribute.ty == save_data_type::TEMPORARY),
            data_size: info.size,
            journal_size: info.journal_size,
            commit_id: fresh_commit_id(),
        };
        store_extra_data(&dir, &extra.encode())?;

        state.entries.push(IndexEntry {
            space_id: space,
            attribute: *attribute,
            save_data_id,
            size: info.size,
        });
        drop(state);
        Ok(save_data_id)
    }

    /// Resolve a save by attribute for read-write access (fsp-srv open paths).
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when no save matches (or its directory vanished);
    /// `TargetLocked` when another read-write session holds this save;
    /// `DataCorrupted` on host I/O failure.
    pub fn open(
        &self,
        space: u8,
        attribute: &SaveDataAttribute,
    ) -> Result<(u64, SaveJournal), u32> {
        self.open_with_mode(space, attribute, false)
    }

    /// Resolve a save by attribute with explicit read-only vs read-write mode.
    ///
    /// Read-only opens (`OpenReadOnlySaveDataFileSystem`) mount the committed
    /// `/0` directory directly without resetting `/1` or locking out writers.
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when no save matches (or its directory vanished);
    /// `TargetLocked` on concurrent read-write opens; `DataCorrupted` on host I/O failure.
    pub fn open_with_mode(
        &self,
        space: u8,
        attribute: &SaveDataAttribute,
        read_only: bool,
    ) -> Result<(u64, SaveJournal), u32> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let space = real_space_id(space);
        let position = state
            .entries
            .iter()
            .position(|e| e.space_id == space && e.attribute == *attribute)
            .ok_or(rc::TARGET_NOT_FOUND)?;
        let entry = state.entries[position].clone();
        let dir = self.save_dir(space, entry.attribute.ty, entry.save_data_id)?;
        if !dir.is_dir() {
            state.entries.remove(position);
            return Err(rc::TARGET_NOT_FOUND);
        }
        let journaling = !read_only && entry.attribute.ty != save_data_type::TEMPORARY;
        let write_locks = Arc::clone(&state.write_locks);
        let open_rw_saves = Arc::clone(&state.open_rw_saves);
        drop(state);
        Ok((
            entry.save_data_id,
            SaveJournal::open(
                dir,
                journaling,
                read_only,
                entry.save_data_id,
                &write_locks,
                &open_rw_saves,
            )?,
        ))
    }

    /// Delete save data by id (fsp-srv cmds 21/25). `space` restricts the
    /// lookup when given (cmd 25's pre-check); mirrors `LibHac`
    /// `DeleteSaveDataFileSystemCommon`.
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when the id is unknown (or in another space); the fs
    /// data-corrupted result on host I/O failure.
    pub fn delete(&self, space: Option<u8>, save_data_id: u64) -> Result<(), u32> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let entry = state.find_by_id(save_data_id).ok_or(rc::TARGET_NOT_FOUND)?;
        if let Some(space) = space {
            if entry.space_id != real_space_id(space) {
                return Err(rc::TARGET_NOT_FOUND);
            }
        }
        let dir = self.save_dir(entry.space_id, entry.attribute.ty, save_data_id)?;
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir).map_err(|_| rc::DATA_CORRUPTED)?;
        }
        state.entries.retain(|e| e.save_data_id != save_data_id);
        drop(state);
        Ok(())
    }

    /// Read a save's committed extra data by id (fsp-srv cmds 57/58).
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when the id is unknown (or in another space, or the
    /// blob is unreadable); the fs data-corrupted result on a short blob.
    pub fn read_extra_data(
        &self,
        space: Option<u8>,
        save_data_id: u64,
    ) -> Result<SaveDataExtraData, u32> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let entry = state.find_by_id(save_data_id).ok_or(rc::TARGET_NOT_FOUND)?;
        if let Some(space) = space {
            if entry.space_id != real_space_id(space) {
                return Err(rc::TARGET_NOT_FOUND);
            }
        }
        let dir = self.save_dir(entry.space_id, entry.attribute.ty, save_data_id)?;
        drop(state);
        load_extra_data(&dir)
    }

    /// Overwrite the masked bytes of a save's extra data (fsp-srv cmd 59
    /// restricts the mask to the flags field; cmd 66 passes it through).
    /// `new & mask | old & !mask`, then committed to both blobs (`LibHac`
    /// `WriteExtraData` + `CommitExtraData`).
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when the id is unknown; the fs data-corrupted result
    /// on host I/O failure.
    pub fn write_extra_data(
        &self,
        space: Option<u8>,
        save_data_id: u64,
        data: &[u8],
        mask: &[u8],
    ) -> Result<(), u32> {
        let current = self.read_extra_data(space, save_data_id)?;
        let mut merged = current.encode();
        for (i, out) in merged.iter_mut().enumerate() {
            let new = data.get(i).copied().unwrap_or(0);
            let m = mask.get(i).copied().unwrap_or(0);
            *out = (new & m) | (*out & !m);
        }
        let entry = {
            let state = locked(&self.state);
            state.find_by_id(save_data_id).ok_or(rc::TARGET_NOT_FOUND)?
        };
        let dir = self.save_dir(entry.space_id, entry.attribute.ty, save_data_id)?;
        store_extra_data(&dir, &merged)
    }

    /// Extend a save's data and journal sizes (`fsp-srv` `ExtendSaveDataFileSystem`,
    /// cmd 32). Updates both extra-data blobs and the in-memory index entry.
    ///
    /// # Errors
    ///
    /// `InvalidSize` if either size is negative; `TargetNotFound` if no save
    /// with `save_data_id` exists in `space`; `DataCorrupted` on host I/O error.
    pub fn extend(
        &self,
        space: u8,
        save_data_id: u64,
        data_size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        if data_size < 0 || journal_size < 0 {
            return Err(rc::INVALID_SIZE);
        }
        let mut extra = self.read_extra_data(Some(space), save_data_id)?;
        extra.data_size = data_size;
        extra.journal_size = journal_size;
        let encoded = extra.encode();
        let (entry_space_id, entry_ty) = {
            let mut state = locked(&self.state);
            self.ensure_loaded(&mut state);
            let target_space = real_space_id(space);
            let entry = state
                .entries
                .iter_mut()
                .find(|e| e.save_data_id == save_data_id && e.space_id == target_space)
                .ok_or(rc::TARGET_NOT_FOUND)?;
            entry.size = data_size;
            let info = (entry.space_id, entry.attribute.ty);
            drop(state);
            info
        };
        let dir = self.save_dir(entry_space_id, entry_ty, save_data_id)?;
        store_extra_data(&dir, &encoded)
    }

    /// All saves of a space, ordered by save-data id (the indexer enumeration
    /// order of the info readers).
    #[must_use]
    pub fn list(&self, space: Option<u8>) -> Vec<SaveDataInfo> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let mut by_id: BTreeMap<u64, SaveDataInfo> = BTreeMap::new();
        for e in &state.entries {
            if space.is_some_and(|s| real_space_id(s) != e.space_id) {
                continue;
            }
            by_id.insert(
                e.save_data_id,
                SaveDataInfo {
                    save_data_id: e.save_data_id,
                    space_id: e.space_id,
                    attribute: e.attribute,
                    size: e.size,
                    state: 0,
                },
            );
        }
        drop(state);
        by_id.into_values().collect()
    }

    /// The launch-time / `am` save-ensure helper (`LibHac`
    /// `ApplicationSaveDataManagement.EnsureApplicationSaveData`): create the
    /// user-account save for `(program_id, uid)` if it does not exist.
    /// `PathAlreadyExists` counts as success; returns the required size (always
    /// 0 -- directory saves never exhaust the virtual space).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_save_data(
        &self,
        program_id: u64,
        uid: (u64, u64),
        size: i64,
        journal_size: i64,
    ) -> Result<u64, u32> {
        let attribute = SaveDataAttribute {
            program_id,
            user_id: uid,
            ty: save_data_type::ACCOUNT,
            ..SaveDataAttribute::default()
        };
        self.ensure(&attribute, program_id, size, journal_size)
            .map(|()| 0)
    }

    /// Ensure the device (user-independent) save exists, per the C# `LibHac`
    /// `EnsureApplicationSaveData` device branch (`SaveDataType.Device`, no
    /// user id, sizes from the control property).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_device_save_data(
        &self,
        program_id: u64,
        owner_id: u64,
        size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        let attribute = SaveDataAttribute {
            program_id,
            ty: save_data_type::DEVICE,
            ..SaveDataAttribute::default()
        };
        self.ensure(&attribute, owner_id, size, journal_size)
    }

    /// Ensure cache storage index 0 exists, per the C# `LibHac`
    /// `EnsureApplicationCacheStorage` (`SaveDataType.Cache`, no user id,
    /// `CacheStorageSize`/`CacheStorageJournalSize` from the control property).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_cache_storage(
        &self,
        program_id: u64,
        owner_id: u64,
        size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        self.ensure_application_cache_storage_with_index(
            program_id,
            owner_id,
            0,
            size,
            journal_size,
        )
    }

    /// Ensure cache storage for `index` exists (`SaveDataType.Cache`, user
    /// space, no user id). Used both at boot (index 0) and by `am`'s
    /// `CreateCacheStorage` (cmd 27).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_cache_storage_with_index(
        &self,
        program_id: u64,
        owner_id: u64,
        index: u16,
        size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        let attribute = SaveDataAttribute {
            program_id,
            ty: save_data_type::CACHE,
            index,
            ..SaveDataAttribute::default()
        };
        self.ensure(&attribute, owner_id, size, journal_size)
    }

    /// Ensure BCAT delivery cache storage exists (`SaveDataType.Bcat`, user
    /// space, `BcatDeliveryCacheStorageSize` from the control property).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_bcat_storage(
        &self,
        program_id: u64,
        owner_id: u64,
        size: i64,
    ) -> Result<(), u32> {
        let attribute = SaveDataAttribute {
            program_id,
            ty: save_data_type::BCAT,
            ..SaveDataAttribute::default()
        };
        self.ensure_in_space(space_id::USER, &attribute, owner_id, size, 0)
    }

    /// Ensure temporary storage exists (`SaveDataType.Temporary` in
    /// `SaveDataSpaceId.Temporary`, `TemporaryStorageSize` from the control
    /// property).
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the save cannot be created on the host.
    pub fn ensure_application_temporary_storage(
        &self,
        program_id: u64,
        owner_id: u64,
        size: i64,
    ) -> Result<(), u32> {
        let attribute = SaveDataAttribute {
            program_id,
            ty: save_data_type::TEMPORARY,
            ..SaveDataAttribute::default()
        };
        self.ensure_in_space(space_id::TEMPORARY, &attribute, owner_id, size, 0)
    }

    /// Create the save described by `attribute` in `space_id::USER` if it does
    /// not exist yet.
    fn ensure(
        &self,
        attribute: &SaveDataAttribute,
        owner_id: u64,
        size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        self.ensure_in_space(space_id::USER, attribute, owner_id, size, journal_size)
    }

    /// Create the save described by `attribute` in `space` if it does not exist
    /// yet (the create step of C# `LibHac` `EnsureAndExtendSaveData`).
    fn ensure_in_space(
        &self,
        space: u8,
        attribute: &SaveDataAttribute,
        owner_id: u64,
        size: i64,
        journal_size: i64,
    ) -> Result<(), u32> {
        let info = SaveDataCreationInfo {
            size,
            journal_size,
            block_size: 0x4000,
            owner_id: if owner_id == 0 {
                attribute.program_id
            } else {
                owner_id
            },
            flags: 0,
            space_id: space,
        };
        match self.create(space, attribute, &info) {
            Ok(_) | Err(rc::PATH_ALREADY_EXISTS) => Ok(()),
            Err(other) => Err(other),
        }
    }
}

/// Current POSIX time (extra-data timestamps).
fn posix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// A random non-zero commit id (`LibHac` stamps one at creation and on commit).
fn fresh_commit_id() -> i64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| {
            u64::try_from(d.as_nanos() & u128::from(u64::MAX)).unwrap_or(1)
        });
    // splitmix64 scramble; never zero.
    let mut z = nanos.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    i64::try_from((z ^ (z >> 31)) >> 1).unwrap_or(1).max(1)
}

// ---------------------------------------------------------------------------
// Crash-safe extra-data blobs
// ---------------------------------------------------------------------------

/// Read a save's extra data, falling back to the `ExtraData1` copy when
/// `ExtraData0` is missing or torn.
///
/// # Errors
///
/// `TargetNotFound` when `ExtraData0` is unreadable and the fs data-corrupted
/// result when it is torn, if `ExtraData1` cannot stand in for it.
fn load_extra_data(save_dir: &Path) -> Result<SaveDataExtraData, u32> {
    let read = |name: &str| {
        let bytes = std::fs::read(save_dir.join(name)).map_err(|_| rc::TARGET_NOT_FOUND)?;
        // A crash can also leave a blob at its full length but never written.
        // Real extra data always carries an attribute, so it is never all zero.
        if bytes.iter().all(|&b| b == 0) {
            return Err(rc::DATA_CORRUPTED);
        }
        SaveDataExtraData::parse(&bytes).ok_or(rc::DATA_CORRUPTED)
    };
    read("ExtraData0").or_else(|err| {
        let extra = read("ExtraData1").map_err(|_| err)?;
        tracing::warn!(
            "ExtraData0 of the save in {} is missing or damaged; using ExtraData1",
            save_dir.display()
        );
        Ok(extra)
    })
}

/// Write a save's extra data to both blobs. `ExtraData1` goes first, so a crash
/// at any point leaves at least one blob complete.
fn store_extra_data(save_dir: &Path, bytes: &[u8]) -> Result<(), u32> {
    /// Concurrent writers would otherwise share the temporary file.
    static WRITER: Mutex<()> = Mutex::new(());
    let _writer = locked(&WRITER);
    for name in ["ExtraData1", "ExtraData0"] {
        let path = save_dir.join(name);
        write_atomic(&path, bytes).map_err(|err| {
            tracing::warn!("failed to write {}: {err}", path.display());
            rc::DATA_CORRUPTED
        })?;
    }
    Ok(())
}

/// Replace the file at `path` with `bytes` through a flushed temporary file, so
/// a crash leaves either the old contents or the new ones, never a mix.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut temp = path.as_os_str().to_owned();
    temp.push(".tmp");
    let temp = PathBuf::from(temp);
    let written = std::fs::File::create(&temp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| rename_with_retry(&temp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// `std::fs::rename` (which replaces an existing file on every host), retried
/// briefly while the host refuses access: on Windows a virus scanner or search
/// indexer may hold a freshly written file for a few milliseconds.
fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    for delay_ms in [1, 5, 20] {
        match std::fs::rename(from, to) {
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            done => return done,
        }
    }
    std::fs::rename(from, to)
}

// ---------------------------------------------------------------------------
// The directory-save journal (LibHac DirectorySaveDataFileSystem)
// ---------------------------------------------------------------------------

/// How a [`SaveJournal`] maps guest paths to host directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JournalMode {
    /// Standard save data: `/0` committed, `/1` working, `Commit` publishes `/1` -> `/0`.
    Journaled,
    /// Temporary / non-journaling save data: operates directly in `/0`.
    UnjournaledSubdir0,
    /// Plain host directory (`sdcard`, BIS partition): operates directly in `save_dir`.
    Direct,
}

/// An opened save-data journal: owns the working directory (`/1`) and commits
/// it to `/0` on `Commit`.
///
/// Opening a save resets `/1` from `/0` (discarding any uncommitted writes
/// from a previous session -- `LibHac` `DirectorySaveDataFileSystem.Initialize`).
/// Temporary saves disable journaling and work in `/0` directly; plain
/// directories (SD card, BIS) operate directly on their root directory.
pub struct SaveJournal {
    save_dir: PathBuf,
    mode: JournalMode,
    save_data_id: u64,
    write_locks: Arc<Mutex<HashSet<(u64, String)>>>,
    open_rw_saves: Option<Arc<Mutex<HashSet<u64>>>>,
}

impl Drop for SaveJournal {
    fn drop(&mut self) {
        if let Some(ref rw) = self.open_rw_saves {
            locked(rw).remove(&self.save_data_id);
        }
    }
}

impl SaveJournal {
    fn open(
        save_dir: PathBuf,
        journaling: bool,
        read_only: bool,
        save_data_id: u64,
        write_locks: &Arc<Mutex<HashSet<(u64, String)>>>,
        open_rw_saves: &Arc<Mutex<HashSet<u64>>>,
    ) -> Result<Self, u32> {
        let acquired_rw = if read_only {
            None
        } else {
            if !locked(open_rw_saves).insert(save_data_id) {
                return Err(rc::TARGET_LOCKED);
            }
            Some(Arc::clone(open_rw_saves))
        };
        let mode = if journaling {
            JournalMode::Journaled
        } else {
            JournalMode::UnjournaledSubdir0
        };
        let journal = Self {
            save_dir,
            mode,
            save_data_id,
            write_locks: Arc::clone(write_locks),
            open_rw_saves: acquired_rw,
        };
        {
            // Read-only opens bypass the writer lock, so keep them from seeing
            // the gap between the two renames of a commit in progress.
            let _swap = locked(open_rw_saves);
            journal.recover_committed()?;
            std::fs::create_dir_all(journal.committed_dir()).map_err(|_| rc::DATA_CORRUPTED)?;
        }
        if journaling {
            // Working copy := committed copy (discard uncommitted state).
            replace_dir(&journal.committed_dir(), &journal.working_dir())?;
        }
        Ok(journal)
    }

    /// Open a plain host directory (such as the emulated SD card or a BIS
    /// partition root) directly without save-data `/0`/`/1` journaling.
    ///
    /// # Errors
    ///
    /// Returns [`rc::DATA_CORRUPTED`] if the root directory cannot be created.
    pub fn open_direct(dir: PathBuf) -> Result<Self, u32> {
        std::fs::create_dir_all(&dir).map_err(|_| rc::DATA_CORRUPTED)?;
        Ok(Self {
            save_dir: dir,
            mode: JournalMode::Direct,
            save_data_id: 0,
            write_locks: Arc::new(Mutex::new(HashSet::new())),
            open_rw_saves: None,
        })
    }

    fn committed_dir(&self) -> PathBuf {
        match self.mode {
            JournalMode::Direct => self.save_dir.clone(),
            JournalMode::Journaled | JournalMode::UnjournaledSubdir0 => self.save_dir.join("0"),
        }
    }

    /// The directory operations run against.
    fn working_dir(&self) -> PathBuf {
        match self.mode {
            JournalMode::Journaled => self.save_dir.join("1"),
            JournalMode::UnjournaledSubdir0 => self.save_dir.join("0"),
            JournalMode::Direct => self.save_dir.clone(),
        }
    }

    /// Restore a `/0` that went missing when the process died between the two
    /// renames of [`Self::commit`].
    ///
    /// The commit renames `/0` away only after `/_` is complete, so `/_` holds
    /// everything the guest asked to commit and is preferred over `/_old`, the
    /// state before that commit. An existing `/0` is never touched.
    ///
    /// # Errors
    ///
    /// The fs data-corrupted result when the host refuses the rename. The
    /// recoverable data stays where it is, for the next attempt.
    fn recover_committed(&self) -> Result<(), u32> {
        let committed = self.committed_dir();
        if self.mode == JournalMode::Direct || committed.exists() {
            return Ok(());
        }
        let Some(source) = ["_", "_old"]
            .map(|name| self.save_dir.join(name))
            .into_iter()
            .find(|dir| dir.is_dir())
        else {
            return Ok(());
        };
        rename_with_retry(&source, &committed).map_err(|err| {
            tracing::warn!(
                "save data {:016x} was left mid-commit and {} could not be restored: {err}",
                self.save_data_id,
                source.display()
            );
            rc::DATA_CORRUPTED
        })?;
        tracing::warn!(
            "save data {:016x} was left mid-commit; restored it from {}",
            self.save_data_id,
            source.display()
        );
        Ok(())
    }

    /// `Commit`: atomically publish `/1` -> `/0` via `/_` and `/_old` backup
    /// (recovering `/_old` on failure) and stamp `ExtraData1` -> `ExtraData0`
    /// with a fresh `commit_id` and UTC `timestamp`.
    fn commit(&self) -> Result<(), u32> {
        if self.mode != JournalMode::Journaled {
            return Ok(());
        }
        let swap_lock = || self.open_rw_saves.as_ref().map(|rw| locked(rw));
        let temp = self.save_dir.join("_");
        let backup = self.save_dir.join("_old");
        let committed = self.committed_dir();
        {
            // An earlier commit of this session may have failed halfway; `/_`
            // and `/_old` are only disposable while `/0` exists.
            let _swap = swap_lock();
            self.recover_committed()?;
        }
        if temp.exists() {
            std::fs::remove_dir_all(&temp).map_err(|_| rc::DATA_CORRUPTED)?;
        }
        if backup.exists() {
            std::fs::remove_dir_all(&backup).map_err(|_| rc::DATA_CORRUPTED)?;
        }
        copy_dir(&self.working_dir(), &temp)?;
        // Recovery trusts `/_` once `/0` is gone, so it has to be on the disk
        // before the first rename.
        sync_tree(&temp);
        {
            let _swap = swap_lock();
            let had_committed = committed.exists();
            if had_committed {
                rename_with_retry(&committed, &backup).map_err(|_| rc::DATA_CORRUPTED)?;
            }
            if rename_with_retry(&temp, &committed).is_err() {
                if had_committed {
                    let _ = rename_with_retry(&backup, &committed);
                }
                return Err(rc::DATA_CORRUPTED);
            }
        }
        if backup.exists() {
            let _ = std::fs::remove_dir_all(&backup);
        }
        // Update ExtraData1 -> ExtraData0 with fresh commit_id and UTC timestamp.
        // The data is already published, so a failure here (logged by the
        // writer) does not fail the commit.
        if let Ok(mut extra) = load_extra_data(&self.save_dir) {
            extra.timestamp = posix_now();
            extra.commit_id = fresh_commit_id();
            let _ = store_extra_data(&self.save_dir, &extra.encode());
        }
        Ok(())
    }
}

/// Flush every file under `dir` to the disk. Best effort: a file the host will
/// not open for writing (a read-only attribute, say) is skipped.
fn sync_tree(dir: &Path) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|ty| ty.is_dir()) {
            sync_tree(&path);
        } else if let Ok(file) = std::fs::OpenOptions::new().write(true).open(&path) {
            let _ = file.sync_all();
        }
    }
}

/// Replace `to` with a copy of `from`.
fn replace_dir(from: &Path, to: &Path) -> Result<(), u32> {
    if to.exists() {
        std::fs::remove_dir_all(to).map_err(|_| rc::DATA_CORRUPTED)?;
    }
    copy_dir(from, to)
}

/// Recursively copy a directory tree.
fn copy_dir(from: &Path, to: &Path) -> Result<(), u32> {
    std::fs::create_dir_all(to).map_err(|_| rc::DATA_CORRUPTED)?;
    let read = std::fs::read_dir(from).map_err(|_| rc::DATA_CORRUPTED)?;
    for entry in read {
        let entry = entry.map_err(|_| rc::DATA_CORRUPTED)?;
        let target = to.join(entry.file_name());
        let ty = entry.file_type().map_err(|_| rc::DATA_CORRUPTED)?;
        if ty.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target).map_err(|_| rc::DATA_CORRUPTED)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IFileSystem / IFile / IDirectory IPC objects
// ---------------------------------------------------------------------------

/// `IFileSystem` command ids (C# `FileSystemProxy.IFileSystem`).
mod fs_command {
    pub const CREATE_FILE: u32 = 0;
    pub const DELETE_FILE: u32 = 1;
    pub const CREATE_DIRECTORY: u32 = 2;
    pub const DELETE_DIRECTORY: u32 = 3;
    pub const DELETE_DIRECTORY_RECURSIVELY: u32 = 4;
    pub const RENAME_FILE: u32 = 5;
    pub const RENAME_DIRECTORY: u32 = 6;
    pub const GET_ENTRY_TYPE: u32 = 7;
    pub const OPEN_FILE: u32 = 8;
    pub const OPEN_DIRECTORY: u32 = 9;
    pub const COMMIT: u32 = 10;
    pub const GET_FREE_SPACE_SIZE: u32 = 11;
    pub const GET_TOTAL_SPACE_SIZE: u32 = 12;
    pub const CLEAN_DIRECTORY_RECURSIVELY: u32 = 13;
    pub const GET_FILE_TIME_STAMP_RAW: u32 = 14;
    pub const GET_FILE_SYSTEM_ATTRIBUTE: u32 = 16;
}

/// `IFile` command ids.
mod file_command {
    pub const READ: u32 = 0;
    pub const WRITE: u32 = 1;
    pub const FLUSH: u32 = 2;
    pub const SET_SIZE: u32 = 3;
    pub const GET_SIZE: u32 = 4;
    pub const OPERATE_RANGE: u32 = 5;
    pub const OPERATE_RANGE_WITH_BUFFER: u32 = 6;
}

/// `IDirectory` command ids.
mod dir_command {
    pub const READ: u32 = 0;
    pub const GET_ENTRY_COUNT: u32 = 1;
}

/// `OpenMode` flags (`IFileSystem::OpenFile`).
mod open_mode {
    pub const READ: u32 = 1;
    pub const WRITE: u32 = 2;
    pub const ALLOW_APPEND: u32 = 4;
    pub const ALL: u32 = 7;
}

/// Map a host I/O error to the fs result the `LibHac` layer reports.
fn io_result(err: &std::io::Error) -> u32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => rc::PATH_NOT_FOUND,
        std::io::ErrorKind::AlreadyExists => rc::PATH_ALREADY_EXISTS,
        _ => rc::DATA_CORRUPTED,
    }
}

/// An opened save-data `IFileSystem` (C# `FileSystemProxy.IFileSystem` over
/// `LibHac`'s `FileSystemInterfaceAdapter` + `DirectorySaveDataFileSystem`).
///
/// All operations run against the journal's working directory; `Commit`
/// publishes it.
pub struct HostFileSystem {
    journal: Arc<SaveJournal>,
    read_only: bool,
    pending: Vec<Box<dyn IpcService>>,
}

impl HostFileSystem {
    /// Wrap an opened save journal (read-write unless `read_only` -- the
    /// `OpenReadOnlySaveDataFileSystem` path).
    #[must_use]
    pub fn new(journal: SaveJournal, read_only: bool) -> Self {
        Self {
            journal: Arc::new(journal),
            read_only,
            pending: Vec::new(),
        }
    }

    /// Open a plain host directory directly as an `IFileSystem` (for SD card
    /// and BIS partitions).
    ///
    /// # Errors
    ///
    /// Returns [`rc::DATA_CORRUPTED`] if the host directory cannot be created.
    pub fn open_direct_directory(dir: PathBuf, read_only: bool) -> Result<Self, u32> {
        Ok(Self::new(SaveJournal::open_direct(dir)?, read_only))
    }

    /// The shared journal (multi-commit managers hold this to commit later).
    #[must_use]
    pub fn journal(&self) -> Arc<SaveJournal> {
        Arc::clone(&self.journal)
    }

    /// Resolve the request's `index`-th path pointer buffer to a host path
    /// (plus its normalized guest form, used as the write-lock key).
    fn host_path(&self, ctx: &ServiceContext, index: usize) -> Result<(PathBuf, String), u32> {
        let raw = ctx
            .request
            .send_data
            .get(index)
            .ok_or(rc::NULLPTR_ARGUMENT)?;
        let components = normalize_path(raw)?;
        let mut host = self.journal.working_dir();
        for c in &components {
            host.push(c);
        }
        Ok((host, format!("/{}", components.join("/"))))
    }

    /// A write command against a read-only filesystem is rejected before
    /// touching the path (`LibHac` `ReadOnlyFileSystem` wrapper).
    fn deny_read_only(&self) -> Option<ServiceReply> {
        self.read_only
            .then(|| ServiceReply::err(rc::UNSUPPORTED_WRITE_FOR_READ_ONLY))
    }

    /// `CreateFile(u32 option, pad, s64 size, path)`.
    fn create_file(&self, ctx: &ServiceContext) -> ServiceReply {
        if let Some(denied) = self.deny_read_only() {
            return denied;
        }
        let Some(bytes) = ctx.input.get(8..16) else {
            return ServiceReply::err(rc::INVALID_ARGUMENT);
        };
        let size = i64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        if size < 0 {
            return ServiceReply::err(rc::INVALID_SIZE);
        }
        let (host, _) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if host.exists() {
            return ServiceReply::err(rc::PATH_ALREADY_EXISTS);
        }
        if !host.parent().is_some_and(Path::is_dir) {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        match std::fs::File::create(&host).and_then(|f| f.set_len(u64::try_from(size).unwrap_or(0)))
        {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(e) => ServiceReply::err(io_result(&e)),
        }
    }

    /// `DeleteFile(path)`.
    fn delete_file(&self, ctx: &ServiceContext) -> ServiceReply {
        if let Some(denied) = self.deny_read_only() {
            return denied;
        }
        let (host, _) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if !host.is_file() {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        match std::fs::remove_file(&host) {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(e) => ServiceReply::err(io_result(&e)),
        }
    }

    /// `CreateDirectory(path)`.
    fn create_directory(&self, ctx: &ServiceContext) -> ServiceReply {
        if let Some(denied) = self.deny_read_only() {
            return denied;
        }
        let (host, guest) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if guest == "/" {
            return ServiceReply::err(rc::PATH_ALREADY_EXISTS);
        }
        if host.exists() {
            return ServiceReply::err(rc::PATH_ALREADY_EXISTS);
        }
        if !host.parent().is_some_and(Path::is_dir) {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        match std::fs::create_dir(&host) {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(e) => ServiceReply::err(io_result(&e)),
        }
    }

    /// `DeleteDirectory(path)` / `DeleteDirectoryRecursively(path)`.
    fn delete_directory(&self, ctx: &ServiceContext, recursive: bool) -> ServiceReply {
        if let Some(denied) = self.deny_read_only() {
            return denied;
        }
        let (host, guest) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if guest == "/" {
            return ServiceReply::err(rc::DIRECTORY_UNDELETABLE);
        }
        if !host.is_dir() {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        let outcome = if recursive {
            std::fs::remove_dir_all(&host)
        } else if std::fs::read_dir(&host).is_ok_and(|mut d| d.next().is_some()) {
            return ServiceReply::err(rc::DIRECTORY_NOT_EMPTY);
        } else {
            std::fs::remove_dir(&host)
        };
        match outcome {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(e) => ServiceReply::err(io_result(&e)),
        }
    }

    /// `RenameFile(old, new)` / `RenameDirectory(old, new)`.
    fn rename(&self, ctx: &ServiceContext, directory: bool) -> ServiceReply {
        if let Some(denied) = self.deny_read_only() {
            return denied;
        }
        let (old_host, old_guest) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        let (new_host, new_guest) = match self.host_path(ctx, 1) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        let old_is_dir = old_host.is_dir();
        if directory {
            // LibHac rejects a rename where either path is a subpath of the
            // other before touching the filesystem.
            let sub = |a: &str, b: &str| b.starts_with(&format!("{a}/"));
            if sub(&old_guest, &new_guest) || sub(&new_guest, &old_guest) {
                return ServiceReply::err(rc::DIRECTORY_UNRENAMABLE);
            }
            if !old_is_dir {
                return ServiceReply::err(rc::PATH_NOT_FOUND);
            }
        } else if !old_host.is_file() {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        if old_guest == new_guest {
            return ServiceReply::ok(vec![]);
        }
        if new_host.exists() {
            return ServiceReply::err(rc::PATH_ALREADY_EXISTS);
        }
        match std::fs::rename(&old_host, &new_host) {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(e) => ServiceReply::err(io_result(&e)),
        }
    }

    /// `GetEntryType(path) -> u32` (0 = directory, 1 = file).
    fn get_entry_type(&self, ctx: &ServiceContext) -> ServiceReply {
        let (host, _) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        std::fs::metadata(&host).map_or_else(
            |_| ServiceReply::err(rc::PATH_NOT_FOUND),
            |meta| ServiceReply::ok(u32::from(!meta.is_dir()).to_le_bytes().to_vec()),
        )
    }

    /// `OpenFile(u32 mode, path) -> object<IFile>`.
    fn open_file(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let mode = ctx
            .input
            .get(0..4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
        if mode & (open_mode::READ | open_mode::WRITE) == 0 || mode & !open_mode::ALL != 0 {
            return ServiceReply::err(rc::INVALID_MODE_FOR_FILE_OPEN);
        }
        let mut mode = mode;
        if self.read_only {
            if mode & open_mode::WRITE != 0 {
                return ServiceReply::err(rc::UNSUPPORTED_WRITE_FOR_READ_ONLY);
            }
            mode &= !open_mode::ALLOW_APPEND;
        }
        let (host, guest) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if !host.is_file() {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        if mode & open_mode::WRITE != 0 {
            // A second write-mode open of the same file is TargetLocked
            // (LibHac base Fsa open-count tracking).
            let key = (self.journal.save_data_id, guest.clone());
            let mut locks = locked(&self.journal.write_locks);
            if !locks.insert(key) {
                return ServiceReply::err(rc::TARGET_LOCKED);
            }
        }
        self.pending.push(Box::new(FileObject {
            host,
            guest,
            mode,
            journal: Arc::clone(&self.journal),
        }));
        ServiceReply::ok(vec![])
    }

    /// `OpenDirectory(u32 mode, path) -> object<IDirectory>`.
    fn open_directory(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let mode = ctx
            .input
            .get(0..4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
        // Directory=1, File=2 filter bits; NoFileSize (bit 31) tolerated.
        if mode.trailing_zeros() >= 2 || mode & 0x7FFF_FFFC != 0 {
            return ServiceReply::err(rc::INVALID_MODE_FOR_FILE_OPEN);
        }
        let (host, _) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        if !host.is_dir() {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        }
        let entries = match read_directory_entries(&host, mode) {
            Ok(entries) => entries,
            Err(e) => return ServiceReply::err(e),
        };
        self.pending.push(Box::new(DirectoryObject {
            entries,
            position: 0,
        }));
        ServiceReply::ok(vec![])
    }

    /// `GetFreeSpaceSize`/`GetTotalSpaceSize(path) -> s64`: reports the save's
    /// configured quota (`ExtraData0.data_size` minus working-dir usage) for
    /// save filesystems, or the host volume's space for SD/BIS direct mounts.
    fn space_size(&self, free: bool) -> ServiceReply {
        if self.journal.save_data_id != 0 {
            if let Ok(extra) = load_extra_data(&self.journal.save_dir) {
                if extra.data_size > 0 {
                    let value = if free {
                        let used = dir_used_bytes(&self.journal.working_dir());
                        extra.data_size.saturating_sub(used).max(0)
                    } else {
                        extra.data_size
                    };
                    return ServiceReply::ok(value.to_le_bytes().to_vec());
                }
            }
        }
        match host_space(&self.journal.working_dir(), free) {
            Ok(size) => ServiceReply::ok(size.to_le_bytes().to_vec()),
            Err(e) => ServiceReply::err(e),
        }
    }

    /// `GetFileTimeStampRaw(path) -> bytes<0x20>`: Ryujinx writes Created,
    /// Modified, Accessed, then the constant 1 (deliberately not the nn struct
    /// order -- reproduced for parity).
    fn file_time_stamp(&self, ctx: &ServiceContext) -> ServiceReply {
        let (host, _) = match self.host_path(ctx, 0) {
            Ok(p) => p,
            Err(e) => return ServiceReply::err(e),
        };
        let Ok(meta) = std::fs::metadata(&host) else {
            return ServiceReply::err(rc::PATH_NOT_FOUND);
        };
        let secs = |t: std::io::Result<std::time::SystemTime>| {
            t.ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0i64, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        };
        let mut out = Vec::with_capacity(0x20);
        out.extend_from_slice(&secs(meta.created()).to_le_bytes());
        out.extend_from_slice(&secs(meta.modified()).to_le_bytes());
        out.extend_from_slice(&secs(meta.accessed()).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        ServiceReply::ok(out)
    }
}

impl IpcService for HostFileSystem {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            fs_command::CREATE_FILE => self.create_file(ctx),
            fs_command::DELETE_FILE => self.delete_file(ctx),
            fs_command::CREATE_DIRECTORY => self.create_directory(ctx),
            fs_command::DELETE_DIRECTORY => self.delete_directory(ctx, false),
            fs_command::DELETE_DIRECTORY_RECURSIVELY => self.delete_directory(ctx, true),
            fs_command::RENAME_FILE => self.rename(ctx, false),
            fs_command::RENAME_DIRECTORY => self.rename(ctx, true),
            fs_command::GET_ENTRY_TYPE => self.get_entry_type(ctx),
            fs_command::OPEN_FILE => self.open_file(ctx),
            fs_command::OPEN_DIRECTORY => self.open_directory(ctx),
            // Commit publishes the working copy; C# logs-and-returns 0xE02 when
            // locked, which cannot happen under the single service instance.
            fs_command::COMMIT => match self.journal.commit() {
                Ok(()) => ServiceReply::ok(vec![]),
                Err(e) => ServiceReply::err(e),
            },
            fs_command::GET_FREE_SPACE_SIZE => self.space_size(true),
            fs_command::GET_TOTAL_SPACE_SIZE => self.space_size(false),
            fs_command::CLEAN_DIRECTORY_RECURSIVELY => {
                if let Some(denied) = self.deny_read_only() {
                    return denied;
                }
                let (host, _) = match self.host_path(ctx, 0) {
                    Ok(p) => p,
                    Err(e) => return ServiceReply::err(e),
                };
                if !host.is_dir() {
                    return ServiceReply::err(rc::PATH_NOT_FOUND);
                }
                match clean_dir(&host) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            fs_command::GET_FILE_TIME_STAMP_RAW => self.file_time_stamp(ctx),
            // No limits reported: all 13 HasValue flags false (0xC0 zeroed).
            fs_command::GET_FILE_SYSTEM_ATTRIBUTE => ServiceReply::ok(vec![0u8; 0xC0]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        // May be passed as an input object (IMultiCommitManager::Add).
        Some(self)
    }
}

/// Remove all children of `dir`, keeping `dir` itself.
fn clean_dir(dir: &Path) -> Result<(), u32> {
    let read = std::fs::read_dir(dir).map_err(|e| io_result(&e))?;
    for entry in read {
        let entry = entry.map_err(|e| io_result(&e))?;
        let ty = entry.file_type().map_err(|e| io_result(&e))?;
        let outcome = if ty.is_dir() {
            std::fs::remove_dir_all(entry.path())
        } else {
            std::fs::remove_file(entry.path())
        };
        outcome.map_err(|e| io_result(&e))?;
    }
    Ok(())
}

/// Recursively sums the byte size of all regular files under `dir`.
fn dir_used_bytes(dir: &Path) -> i64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0i64;
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            total = total.saturating_add(dir_used_bytes(&entry.path()));
        } else if meta.is_file() {
            let sz = i64::try_from(meta.len()).unwrap_or(i64::MAX);
            total = total.saturating_add(sz);
        }
    }
    total
}

/// The host volume's free / total bytes at `path` (the analogue of C#'s
/// `DriveInfo.AvailableFreeSpace` / `TotalSize`, via
/// `ryujinx_common::system_interop`).
fn host_space(path: &Path, free: bool) -> Result<i64, u32> {
    ryujinx_common::system_interop::host_volume_space(path, free)
        .map(|bytes| i64::try_from(bytes).unwrap_or(i64::MAX))
        .ok_or(rc::PATH_NOT_FOUND)
}

/// One opened `IFile`. Stateless over the host path (each command opens the
/// host file for exactly the access it needs), with the `OpenMode` enforced at
/// dispatch like `LibHac`'s base `Fsa` layer.
struct FileObject {
    host: PathBuf,
    guest: String,
    mode: u32,
    journal: Arc<SaveJournal>,
}

impl FileObject {
    /// `Read(u32 option, pad, s64 offset, s64 size) -> (s64 read, recv buffer)`.
    fn read(&self, ctx: &ServiceContext) -> ServiceReply {
        let (Some(offset), Some(size)) = (read_i64(ctx.input, 8), read_i64(ctx.input, 16)) else {
            return ServiceReply::err(rc::INVALID_ARGUMENT);
        };
        if offset < 0 {
            return ServiceReply::err(rc::INVALID_OFFSET);
        }
        if size < 0 {
            return ServiceReply::err(rc::INVALID_SIZE);
        }
        if self.mode & open_mode::READ == 0 {
            return ServiceReply::err(rc::READ_UNPERMITTED);
        }
        let (offset, size) = (
            u64::try_from(offset).unwrap_or(0),
            u64::try_from(size).unwrap_or(0),
        );
        let buffer_size = ctx.request.out_buffer(0).map_or(0, |(_, size)| size);
        let mut file = match std::fs::File::open(&self.host) {
            Ok(f) => f,
            Err(e) => return ServiceReply::err(io_result(&e)),
        };
        let len = file.metadata().map_or(0, |m| m.len());
        if offset >= len {
            return ServiceReply {
                recv_data: Vec::new(),
                ..ServiceReply::ok(0u64.to_le_bytes().to_vec())
            };
        }
        let want = size.min(buffer_size).min(len - offset);
        let mut buf = vec![0u8; usize::try_from(want).unwrap_or(0)];
        if file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut buf))
            .is_err()
        {
            return ServiceReply::err(rc::DATA_CORRUPTED);
        }
        let read = buf.len() as u64;
        ServiceReply {
            recv_data: buf,
            ..ServiceReply::ok(read.to_le_bytes().to_vec())
        }
    }

    /// `Write(u32 option, pad, s64 offset, s64 size, send buffer)`.
    fn write(&self, ctx: &ServiceContext) -> ServiceReply {
        let (Some(offset), Some(size)) = (read_i64(ctx.input, 8), read_i64(ctx.input, 16)) else {
            return ServiceReply::err(rc::INVALID_ARGUMENT);
        };
        if offset < 0 {
            return ServiceReply::err(rc::INVALID_OFFSET);
        }
        if size < 0 {
            return ServiceReply::err(rc::INVALID_SIZE);
        }
        if self.mode & open_mode::WRITE == 0 {
            return ServiceReply::err(rc::WRITE_UNPERMITTED);
        }
        let offset = u64::try_from(offset).unwrap_or(0);
        let empty = Vec::new();
        let data = ctx.request.send_data.first().unwrap_or(&empty);
        let size = usize::try_from(size).unwrap_or(0);
        if data.len() < size {
            return ServiceReply::err(rc::INVALID_SIZE);
        }
        let mut file = match std::fs::OpenOptions::new().write(true).open(&self.host) {
            Ok(f) => f,
            Err(e) => return ServiceReply::err(io_result(&e)),
        };
        let len = file.metadata().map_or(0, |m| m.len());
        let end = offset + size as u64;
        if end > len && self.mode & open_mode::ALLOW_APPEND == 0 {
            return ServiceReply::err(rc::FILE_EXTENSION_WITHOUT_ALLOW_APPEND);
        }
        let flush = ctx.input.first().is_some_and(|&b| b & 1 != 0);
        let outcome = file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| file.write_all(&data[..size]))
            .and_then(|()| if flush { file.sync_all() } else { Ok(()) });
        match outcome {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(_) => ServiceReply::err(rc::DATA_CORRUPTED),
        }
    }
}

impl IpcService for FileObject {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            file_command::READ => self.read(ctx),
            file_command::WRITE => self.write(ctx),
            file_command::FLUSH => ServiceReply::ok(vec![]),
            file_command::SET_SIZE => {
                let Some(size) = read_i64(ctx.input, 0) else {
                    return ServiceReply::err(rc::INVALID_ARGUMENT);
                };
                if size < 0 {
                    return ServiceReply::err(rc::INVALID_SIZE);
                }
                if self.mode & open_mode::WRITE == 0 {
                    return ServiceReply::err(rc::WRITE_UNPERMITTED);
                }
                match std::fs::OpenOptions::new()
                    .write(true)
                    .open(&self.host)
                    .and_then(|f| f.set_len(u64::try_from(size).unwrap_or(0)))
                {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(io_result(&e)),
                }
            }
            file_command::GET_SIZE => match std::fs::metadata(&self.host) {
                Ok(meta) => ServiceReply::ok(meta.len().to_le_bytes().to_vec()),
                Err(e) => ServiceReply::err(io_result(&e)),
            },
            file_command::OPERATE_RANGE => ServiceReply::ok(vec![0u8; 0x40]),
            file_command::OPERATE_RANGE_WITH_BUFFER => {
                let out_size = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, sz)| usize::try_from(sz.min(0x4000)).unwrap_or(0));
                ServiceReply {
                    recv_data: vec![0u8; out_size],
                    ..ServiceReply::ok(vec![0u8; 0x40])
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl Drop for FileObject {
    fn drop(&mut self) {
        if self.mode & open_mode::WRITE != 0 {
            locked(&self.journal.write_locks)
                .remove(&(self.journal.save_data_id, self.guest.clone()));
        }
    }
}

/// Read a little-endian `i64` at `offset` of the CMIF input.
fn read_i64(input: &[u8], offset: usize) -> Option<i64> {
    input
        .get(offset..offset + 8)
        .map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")))
}

/// One 0x310-byte `DirectoryEntry` for `IDirectory::Read`.
fn encode_directory_entry(name: &str, is_dir: bool, size: u64) -> [u8; 0x310] {
    let mut out = [0u8; 0x310];
    let bytes = name.as_bytes();
    let n = bytes.len().min(0x300);
    out[..n].copy_from_slice(&bytes[..n]);
    out[0x301] = u8::from(is_dir); // NxFileAttributes: Directory = 1
    out[0x304] = u8::from(!is_dir); // DirectoryEntryType: 0 = dir, 1 = file
    out[0x308..0x310].copy_from_slice(&size.to_le_bytes());
    out
}

/// Snapshot a host directory's entries for an `IDirectory`, honouring the
/// `OpenDirectoryMode` filter (bit0 directories, bit1 files, bit31 `NoFileSize`).
fn read_directory_entries(host: &Path, mode: u32) -> Result<Vec<[u8; 0x310]>, u32> {
    let mut entries = Vec::new();
    let read = std::fs::read_dir(host).map_err(|e| io_result(&e))?;
    for entry in read {
        let entry = entry.map_err(|e| io_result(&e))?;
        let meta = entry.metadata().map_err(|e| io_result(&e))?;
        let is_dir = meta.is_dir();
        if (is_dir && mode & 1 == 0) || (!is_dir && mode & 2 == 0) {
            continue;
        }
        let size = if is_dir || mode & 0x8000_0000 != 0 {
            0
        } else {
            meta.len()
        };
        entries.push(encode_directory_entry(
            &entry.file_name().to_string_lossy(),
            is_dir,
            size,
        ));
    }
    // Stable enumeration order (the host's read_dir order is arbitrary).
    entries.sort_unstable_by(|a, b| a[..0x301].cmp(&b[..0x301]));
    Ok(entries)
}

/// One opened `IDirectory`: a snapshot iterator over the entries.
struct DirectoryObject {
    entries: Vec<[u8; 0x310]>,
    position: usize,
}

impl IpcService for DirectoryObject {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Read() -> (s64 count, buffer of 0x310 entries): as many pending
            // entries as fit the receive buffer; the iterator persists.
            dir_command::READ => {
                let buffer_size = ctx.request.out_buffer(0).map_or(0, |(_, size)| size);
                let fit = usize::try_from(buffer_size / 0x310).unwrap_or(0);
                let take = fit.min(self.entries.len() - self.position);
                let mut recv = Vec::with_capacity(take * 0x310);
                for entry in &self.entries[self.position..self.position + take] {
                    recv.extend_from_slice(entry);
                }
                self.position += take;
                ServiceReply {
                    recv_data: recv,
                    ..ServiceReply::ok((take as u64).to_le_bytes().to_vec())
                }
            }
            dir_command::GET_ENTRY_COUNT => {
                ServiceReply::ok((self.entries.len() as u64).to_le_bytes().to_vec())
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `ISaveDataInfoReader` -- a stateful iterator over 0x60-byte `SaveDataInfo`
/// records (C# `ISaveDataInfoReader` over the `LibHac` indexer reader).
pub struct SaveDataInfoReader {
    infos: Vec<SaveDataInfo>,
    position: usize,
}

impl SaveDataInfoReader {
    /// Snapshot a listing (already filtered by the opening command).
    #[must_use]
    pub const fn new(infos: Vec<SaveDataInfo>) -> Self {
        Self { infos, position: 0 }
    }
}

impl IpcService for SaveDataInfoReader {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ReadSaveDataInfo() -> (s64 count, buffer of 0x60 records).
            0 => {
                let buffer_size = ctx.request.out_buffer(0).map_or(0, |(_, size)| size);
                let fit = usize::try_from(buffer_size / SaveDataInfo::SIZE as u64).unwrap_or(0);
                let take = fit.min(self.infos.len() - self.position);
                let mut recv = Vec::with_capacity(take * SaveDataInfo::SIZE);
                for info in &self.infos[self.position..self.position + take] {
                    recv.extend_from_slice(&info.encode());
                }
                self.position += take;
                ServiceReply {
                    recv_data: recv,
                    ..ServiceReply::ok((take as u64).to_le_bytes().to_vec())
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IMultiCommitManager` (fsp-srv cmd 1200): collects opened save filesystems
/// and commits them together.
///
/// C# wraps `LibHac` `MultiCommitManager` (max 10, duplicates rejected); the
/// crash-recovery context save is unnecessary here because the host-side
/// commit below is not interruptible by the guest.
pub struct MultiCommitManager {
    journals: Vec<Arc<SaveJournal>>,
}

/// `MultiCommitFileSystemLimit` (2002-6710).
const MULTI_COMMIT_LIMIT: u32 = result(2, 6710);
/// `MultiCommitFileSystemDuplicated` (2002-6463).
const MULTI_COMMIT_DUPLICATED: u32 = result(2, 6463);

impl MultiCommitManager {
    /// An empty manager.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            journals: Vec::new(),
        }
    }
}

impl Default for MultiCommitManager {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcService for MultiCommitManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let _ = ctx;
        ServiceReply::err(UNKNOWN_COMMAND)
    }

    fn dispatch_with_in_objects(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
    ) -> ServiceReply {
        match ctx.command_id {
            // Add(object<IFileSystem>).
            1 => {
                if self.journals.len() >= 10 {
                    return ServiceReply::err(MULTI_COMMIT_LIMIT);
                }
                let Some(fs) = in_objects
                    .first()
                    .and_then(|o| o.as_any())
                    .and_then(|a| a.downcast_ref::<HostFileSystem>())
                else {
                    return ServiceReply::err(rc::INVALID_ARGUMENT);
                };
                let journal = fs.journal();
                if self.journals.iter().any(|j| Arc::ptr_eq(j, &journal)) {
                    return ServiceReply::err(MULTI_COMMIT_DUPLICATED);
                }
                self.journals.push(journal);
                ServiceReply::ok(vec![])
            }
            // Commit().
            2 => {
                for journal in &self.journals {
                    if let Err(e) = journal.commit() {
                        return ServiceReply::err(e);
                    }
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl SaveDataStore {
    /// Resolve an attribute to its save-data id without opening (the
    /// `GetSaveDataInfo` helper behind the attribute-keyed commands).
    ///
    /// # Errors
    ///
    /// `TargetNotFound` when no save matches.
    pub fn find_id(&self, space: u8, attribute: &SaveDataAttribute) -> Result<u64, u32> {
        let mut state = locked(&self.state);
        self.ensure_loaded(&mut state);
        let space = real_space_id(space);
        let id = state
            .entries
            .iter()
            .find(|e| e.space_id == space && e.attribute == *attribute)
            .map(|e| e.save_data_id);
        drop(state);
        id.ok_or(rc::TARGET_NOT_FOUND)
    }

    /// Create a save-meta file (`<space>/saveMeta/<id:016x>/<type:08x>.meta` of
    /// `size` zero bytes; a thumbnail meta's 0x20-byte header is part of the
    /// zero fill). C# `SaveDataFileSystemServiceImpl.CreateSaveDataMeta`.
    ///
    /// # Errors
    ///
    /// `InvalidSize` for a negative size; the fs data-corrupted result on host
    /// I/O failure.
    pub fn create_meta(
        &self,
        space: u8,
        ty: u8,
        save_data_id: u64,
        meta_type: u8,
        size: i32,
    ) -> Result<(), u32> {
        if size < 0 {
            return Err(rc::INVALID_SIZE);
        }
        let save_root = self.space_dir(space, ty == save_data_type::TEMPORARY)?;
        let meta_dir = save_root
            .parent()
            .ok_or(rc::INVALID_ARGUMENT)?
            .join("saveMeta")
            .join(format!("{save_data_id:016x}"));
        std::fs::create_dir_all(&meta_dir).map_err(|_| rc::DATA_CORRUPTED)?;
        let meta = meta_dir.join(format!("{meta_type:08x}.meta"));
        std::fs::File::create(meta)
            .and_then(|f| f.set_len(u64::try_from(size).unwrap_or(0)))
            .map_err(|_| rc::DATA_CORRUPTED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};

    /// A unique per-test host root under the system temp dir.
    fn temp_root(tag: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ryujinx-savedata-test-{}-{tag}-{n}",
            std::process::id()
        ))
    }

    fn account_attribute() -> SaveDataAttribute {
        SaveDataAttribute {
            program_id: 0x0100_0000_0000_1234,
            user_id: (0xAAAA, 0xBBBB),
            ty: save_data_type::ACCOUNT,
            ..SaveDataAttribute::default()
        }
    }

    fn creation_info() -> SaveDataCreationInfo {
        SaveDataCreationInfo {
            size: 0x4000,
            journal_size: 0x4000,
            block_size: 0x4000,
            owner_id: 0x0100_0000_0000_1234,
            flags: 0,
            space_id: space_id::USER,
        }
    }

    /// Dispatch `command_id` with a path pointer buffer (and optional second
    /// path / write payload) resolved into `send_data`, plus a receive buffer
    /// of `recv_size` for read-style commands.
    fn dispatch_with(
        service: &mut dyn IpcService,
        command_id: u32,
        input: &[u8],
        send_data: Vec<Vec<u8>>,
        recv_size: u64,
    ) -> ServiceReply {
        let request = HipcMessage {
            send_data,
            recv_buffers: if recv_size > 0 {
                vec![HipcBufferDescriptor {
                    address: 0x2000,
                    size: recv_size,
                    mode: 0,
                }]
            } else {
                Vec::new()
            },
            ..HipcMessage::default()
        };
        service.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    fn path(p: &str) -> Vec<u8> {
        let mut bytes = p.as_bytes().to_vec();
        bytes.push(0);
        bytes
    }

    #[test]
    fn normalize_path_canonicalizes_and_rejects() {
        assert_eq!(normalize_path(b"/\0").unwrap(), Vec::<String>::new());
        assert_eq!(normalize_path(b"/a/b\0").unwrap(), vec!["a", "b"]);
        assert_eq!(normalize_path(b"/a/./b//c\0").unwrap(), vec!["a", "b", "c"]);
        assert_eq!(normalize_path(b"/a/../b\0").unwrap(), vec!["b"]);
        assert_eq!(
            normalize_path(b"relative\0").unwrap_err(),
            rc::INVALID_PATH_FORMAT
        );
        assert_eq!(
            normalize_path(b"/..\0").unwrap_err(),
            rc::INVALID_PATH_FORMAT
        );
        assert_eq!(
            normalize_path(b"/a\\b\0").unwrap_err(),
            rc::INVALID_CHARACTER
        );
    }

    #[test]
    fn create_then_open_round_trips_and_missing_save_is_target_not_found() {
        let store = SaveDataStore::new(temp_root("open"));
        let attribute = account_attribute();
        assert_eq!(
            store
                .open(space_id::USER, &attribute)
                .map(|_| ())
                .unwrap_err(),
            rc::TARGET_NOT_FOUND,
            "no save yet -> the classic 'no save data' result"
        );
        let id = store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        assert_eq!(id, 1, "first published id");
        assert_eq!(
            store
                .create(space_id::USER, &attribute, &creation_info())
                .unwrap_err(),
            rc::PATH_ALREADY_EXISTS
        );
        let (opened, _journal) = store.open(space_id::USER, &attribute).unwrap();
        assert_eq!(opened, id);

        // A second, distinct attribute publishes the next id.
        let other = SaveDataAttribute {
            user_id: (1, 2),
            ..attribute
        };
        assert_eq!(
            store
                .create(space_id::USER, &other, &creation_info())
                .unwrap(),
            2
        );
    }

    #[test]
    fn system_saves_use_their_static_id() {
        let store = SaveDataStore::new(temp_root("system"));
        let attribute = SaveDataAttribute {
            static_save_data_id: 0x8000_0000_0000_0030,
            ty: save_data_type::SYSTEM,
            ..SaveDataAttribute::default()
        };
        let info = SaveDataCreationInfo {
            space_id: space_id::SYSTEM,
            ..creation_info()
        };
        let id = store.create(space_id::SYSTEM, &attribute, &info).unwrap();
        assert_eq!(id, 0x8000_0000_0000_0030);
    }

    #[test]
    fn index_is_rebuilt_from_extra_data_on_a_fresh_store() {
        let root = temp_root("rescan");
        let attribute = account_attribute();
        let id = {
            let store = SaveDataStore::new(root.clone());
            store
                .create(space_id::USER, &attribute, &creation_info())
                .unwrap()
        };
        // A brand-new store over the same host root sees the save (the tree is
        // self-describing through ExtraData0).
        let store = SaveDataStore::new(root);
        let (opened, _) = store.open(space_id::USER, &attribute).unwrap();
        assert_eq!(opened, id);
        let extra = store.read_extra_data(None, id).unwrap();
        assert_eq!(extra.attribute, attribute);
        assert_eq!(extra.data_size, 0x4000);
    }

    #[test]
    fn write_extra_data_merges_only_masked_bytes() {
        let store = SaveDataStore::new(temp_root("extra"));
        let attribute = account_attribute();
        let id = store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();

        // Cmd-59-style write: everything in `data` differs, but only the Flags
        // field (0x50..0x54) is masked in.
        let mut data = [0xFFu8; SaveDataExtraData::SIZE];
        data[0x50..0x54].copy_from_slice(&5u32.to_le_bytes());
        let mut mask = [0u8; SaveDataExtraData::SIZE];
        mask[0x50..0x54].fill(0xFF);
        store
            .write_extra_data(Some(space_id::USER), id, &data, &mask)
            .unwrap();

        let extra = store.read_extra_data(None, id).unwrap();
        assert_eq!(extra.flags, 5, "flags updated");
        assert_eq!(extra.attribute, attribute, "attribute untouched");
        assert_eq!(extra.data_size, 0x4000, "sizes untouched");
    }

    #[test]
    fn file_round_trip_through_the_ipc_objects() {
        let store = SaveDataStore::new(temp_root("file"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);

        // CreateFile(option=0, size=4, "/flag.bin").
        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&4i64.to_le_bytes());
        let reply = dispatch_with(
            &mut fs,
            fs_command::CREATE_FILE,
            &args,
            vec![path("/flag.bin")],
            0,
        );
        assert_eq!(reply.result, 0);

        // GetEntryType -> 1 (file).
        let reply = dispatch_with(
            &mut fs,
            fs_command::GET_ENTRY_TYPE,
            &[],
            vec![path("/flag.bin")],
            0,
        );
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, 1u32.to_le_bytes());

        // OpenFile(ReadWrite|AllowAppend) -> an IFile object.
        let mode = (open_mode::READ | open_mode::WRITE | open_mode::ALLOW_APPEND).to_le_bytes();
        let reply = dispatch_with(
            &mut fs,
            fs_command::OPEN_FILE,
            &mode,
            vec![path("/flag.bin")],
            0,
        );
        assert_eq!(reply.result, 0);
        let mut file = fs.take_pending_objects().remove(0);

        // Write(offset=0, size=8, payload) extends past the 4-byte file
        // (AllowAppend), then Read it back and GetSize.
        let mut args = 0u32.to_le_bytes().to_vec(); // no flush
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&0i64.to_le_bytes());
        args.extend_from_slice(&8i64.to_le_bytes());
        let payload = vec![9u8, 8, 7, 6, 5, 4, 3, 2];
        let reply = dispatch_with(
            file.as_mut(),
            file_command::WRITE,
            &args,
            vec![payload.clone()],
            0,
        );
        assert_eq!(reply.result, 0);

        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&2i64.to_le_bytes());
        args.extend_from_slice(&4i64.to_le_bytes());
        let reply = dispatch_with(file.as_mut(), file_command::READ, &args, Vec::new(), 4);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, 4u64.to_le_bytes(), "bytes read");
        assert_eq!(reply.recv_data, payload[2..6]);

        let reply = dispatch_with(file.as_mut(), file_command::GET_SIZE, &[], Vec::new(), 0);
        assert_eq!(reply.output, 8u64.to_le_bytes());
    }

    #[test]
    fn read_only_filesystem_and_read_only_files_reject_writes() {
        let store = SaveDataStore::new(temp_root("ro"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();

        // Seed a file through a writable session + commit.
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);
        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&0i64.to_le_bytes());
        dispatch_with(&mut fs, fs_command::CREATE_FILE, &args, vec![path("/a")], 0);
        assert_eq!(
            dispatch_with(&mut fs, fs_command::COMMIT, &[], Vec::new(), 0).result,
            0
        );

        // A read-only session rejects mutations up front and coexists cleanly with an open RW handle.
        let (_, journal) = store
            .open_with_mode(space_id::USER, &attribute, true)
            .unwrap();
        let mut ro = HostFileSystem::new(journal, true);
        let reply = dispatch_with(&mut ro, fs_command::DELETE_FILE, &[], vec![path("/a")], 0);
        assert_eq!(reply.result, rc::UNSUPPORTED_WRITE_FOR_READ_ONLY);
        let mode = open_mode::WRITE.to_le_bytes();
        let reply = dispatch_with(&mut ro, fs_command::OPEN_FILE, &mode, vec![path("/a")], 0);
        assert_eq!(reply.result, rc::UNSUPPORTED_WRITE_FOR_READ_ONLY);

        // A file opened read-only rejects Write with WriteUnpermitted.
        let mode = open_mode::READ.to_le_bytes();
        let reply = dispatch_with(&mut ro, fs_command::OPEN_FILE, &mode, vec![path("/a")], 0);
        assert_eq!(reply.result, 0);
        let mut file = ro.take_pending_objects().remove(0);
        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&0i64.to_le_bytes());
        args.extend_from_slice(&1i64.to_le_bytes());
        let reply = dispatch_with(file.as_mut(), file_command::WRITE, &args, vec![vec![1]], 0);
        assert_eq!(reply.result, rc::WRITE_UNPERMITTED);
    }

    #[test]
    fn commit_publishes_and_reopen_discards_uncommitted_writes() {
        let store = SaveDataStore::new(temp_root("journal"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();

        // Session 1: create a file WITHOUT committing.
        {
            let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
            let mut fs = HostFileSystem::new(journal, false);
            let mut args = 0u32.to_le_bytes().to_vec();
            args.extend_from_slice(&[0; 4]);
            args.extend_from_slice(&0i64.to_le_bytes());
            dispatch_with(
                &mut fs,
                fs_command::CREATE_FILE,
                &args,
                vec![path("/lost")],
                0,
            );
        }
        // Session 2 (re-open synchronizes working from committed): gone.
        {
            let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
            let mut fs = HostFileSystem::new(journal, false);
            let reply = dispatch_with(
                &mut fs,
                fs_command::GET_ENTRY_TYPE,
                &[],
                vec![path("/lost")],
                0,
            );
            assert_eq!(
                reply.result,
                rc::PATH_NOT_FOUND,
                "uncommitted write discarded"
            );

            // Now create + Commit.
            let mut args = 0u32.to_le_bytes().to_vec();
            args.extend_from_slice(&[0; 4]);
            args.extend_from_slice(&0i64.to_le_bytes());
            dispatch_with(
                &mut fs,
                fs_command::CREATE_FILE,
                &args,
                vec![path("/kept")],
                0,
            );
            assert_eq!(
                dispatch_with(&mut fs, fs_command::COMMIT, &[], Vec::new(), 0).result,
                0
            );
        }
        // Session 3: the committed file survives.
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);
        let reply = dispatch_with(
            &mut fs,
            fs_command::GET_ENTRY_TYPE,
            &[],
            vec![path("/kept")],
            0,
        );
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, 1u32.to_le_bytes());
    }

    /// Creates a save holding `/slot` (`contents`) and `/dir/nested`, committed,
    /// and returns its host directory.
    fn committed_save(store: &SaveDataStore, contents: &[u8]) -> PathBuf {
        let attribute = account_attribute();
        let id = store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        std::fs::write(journal.working_dir().join("slot"), contents).unwrap();
        std::fs::create_dir(journal.working_dir().join("dir")).unwrap();
        std::fs::write(journal.working_dir().join("dir/nested"), b"nested").unwrap();
        journal.commit().unwrap();
        store.save_dir(space_id::USER, attribute.ty, id).unwrap()
    }

    /// Opens the save of [`committed_save`] on a fresh store, as the next boot
    /// does, and returns `/slot`. The rest of the save has to be there as well.
    fn slot_after_reboot(root: &Path, read_only: bool) -> Vec<u8> {
        let store = SaveDataStore::new(root.to_path_buf());
        let (_, journal) = store
            .open_with_mode(space_id::USER, &account_attribute(), read_only)
            .unwrap();
        let dir = journal.working_dir();
        assert_eq!(std::fs::read(dir.join("dir/nested")).unwrap(), b"nested");
        std::fs::read(dir.join("slot")).unwrap()
    }

    /// The process died between `/0` -> `/_old` and `/_` -> `/0`. Whichever of
    /// the two copies is left, the next open restores it, and the save stays
    /// intact through the next commit (which deletes `/_` and `/_old`).
    #[test]
    fn open_recovers_a_save_left_without_its_committed_directory() {
        for leftover in ["_", "_old"] {
            for read_only in [false, true] {
                let root = temp_root("recover");
                let dir = committed_save(&SaveDataStore::new(root.clone()), b"progress");
                std::fs::rename(dir.join("0"), dir.join(leftover)).unwrap();
                std::fs::remove_dir_all(dir.join("1")).unwrap();

                let what = format!("{leftover}, read_only {read_only}");
                assert_eq!(slot_after_reboot(&root, read_only), b"progress", "{what}");
                assert_eq!(
                    std::fs::read(dir.join("0/slot")).unwrap(),
                    b"progress",
                    "{what}"
                );

                let store = SaveDataStore::new(root.clone());
                let (_, journal) = store.open(space_id::USER, &account_attribute()).unwrap();
                journal.commit().unwrap();
                drop(journal);
                assert!(!dir.join("_").exists() && !dir.join("_old").exists());
                assert_eq!(slot_after_reboot(&root, false), b"progress", "{what}");
            }
        }
    }

    #[test]
    fn recovery_prefers_the_new_commit_over_the_previous_one() {
        let root = temp_root("recover-both");
        let dir = committed_save(&SaveDataStore::new(root.clone()), b"old");
        copy_dir(&dir.join("0"), &dir.join("_")).unwrap();
        std::fs::write(dir.join("_/slot"), b"new").unwrap();
        std::fs::rename(dir.join("0"), dir.join("_old")).unwrap();
        assert_eq!(slot_after_reboot(&root, false), b"new");
    }

    /// A crash while `/_` was still being copied leaves `/0` in place; the
    /// partial copy must not replace it.
    #[test]
    fn an_existing_committed_directory_wins_over_a_partial_copy() {
        let root = temp_root("recover-partial");
        let dir = committed_save(&SaveDataStore::new(root.clone()), b"progress");
        std::fs::create_dir(dir.join("_")).unwrap();
        std::fs::write(dir.join("_/slot"), b"pro").unwrap();
        assert_eq!(slot_after_reboot(&root, false), b"progress");
    }

    /// A commit that could neither publish nor roll back leaves `/0` missing
    /// while the session goes on. The next commit must not start by deleting
    /// the only committed copy.
    #[test]
    fn commit_restores_a_missing_committed_directory_before_cleaning_up() {
        let root = temp_root("recover-commit");
        let store = SaveDataStore::new(root.clone());
        let dir = committed_save(&store, b"first");
        let (_, journal) = store.open(space_id::USER, &account_attribute()).unwrap();
        std::fs::rename(dir.join("0"), dir.join("_old")).unwrap();
        // The copy of `/1` fails: it is not a directory any more.
        std::fs::rename(dir.join("1"), dir.join("aside")).unwrap();
        std::fs::write(dir.join("1"), b"").unwrap();
        assert_eq!(journal.commit().unwrap_err(), rc::DATA_CORRUPTED);
        assert_eq!(std::fs::read(dir.join("0/slot")).unwrap(), b"first");

        std::fs::remove_file(dir.join("1")).unwrap();
        std::fs::rename(dir.join("aside"), dir.join("1")).unwrap();
        std::fs::write(dir.join("1/slot"), b"second").unwrap();
        journal.commit().unwrap();
        drop(journal);
        assert_eq!(slot_after_reboot(&root, false), b"second");
    }

    #[test]
    fn extra_data_writes_replace_the_file_or_leave_it_untouched() {
        let dir = temp_root("atomic");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ExtraData0");
        write_atomic(&file, b"first").unwrap();
        write_atomic(&file, b"second, longer").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"second, longer");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "no temporary file is left behind"
        );

        // The new contents cannot be staged, so the old ones have to survive.
        std::fs::create_dir(dir.join("ExtraData0.tmp")).unwrap();
        assert!(write_atomic(&file, b"third").is_err());
        assert_eq!(std::fs::read(&file).unwrap(), b"second, longer");
    }

    #[test]
    fn a_damaged_extra_data_blob_does_not_hide_the_save() {
        type Damage = fn(&Path);
        let damages: [(&str, Damage); 3] = [
            ("missing", |blob| std::fs::remove_file(blob).unwrap()),
            ("torn", |blob| std::fs::write(blob, [1; 7]).unwrap()),
            ("unwritten", |blob| {
                std::fs::write(blob, [0; SaveDataExtraData::SIZE]).unwrap();
            }),
        ];
        for (what, damage) in damages {
            let root = temp_root("torn-extra");
            let dir = committed_save(&SaveDataStore::new(root.clone()), b"progress");
            damage(&dir.join("ExtraData0"));
            assert_eq!(slot_after_reboot(&root, false), b"progress", "{what}");

            // The next commit repairs the damaged blob.
            let store = SaveDataStore::new(root);
            let (_, journal) = store.open(space_id::USER, &account_attribute()).unwrap();
            journal.commit().unwrap();
            let bytes = std::fs::read(dir.join("ExtraData0")).unwrap();
            let extra = SaveDataExtraData::parse(&bytes).unwrap();
            assert_eq!(extra.attribute, account_attribute(), "{what}");
        }
    }

    /// With both blobs gone the save cannot be indexed, but its directory must
    /// not be handed to the next save that is created.
    #[test]
    fn a_new_save_never_reuses_an_unreadable_directory() {
        let root = temp_root("unreadable-extra");
        let dir = committed_save(&SaveDataStore::new(root.clone()), b"progress");
        for blob in ["ExtraData0", "ExtraData1"] {
            std::fs::write(dir.join(blob), []).unwrap();
        }
        let store = SaveDataStore::new(root);
        let id = store
            .create(space_id::USER, &account_attribute(), &creation_info())
            .unwrap();
        assert_eq!(id, 2);
        assert_eq!(std::fs::read(dir.join("0/slot")).unwrap(), b"progress");
    }

    #[test]
    fn directories_create_rename_list_and_delete() {
        let store = SaveDataStore::new(temp_root("dirs"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);

        assert_eq!(
            dispatch_with(
                &mut fs,
                fs_command::CREATE_DIRECTORY,
                &[],
                vec![path("/d")],
                0
            )
            .result,
            0
        );
        // A file inside, then list "/" with the All filter.
        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&3i64.to_le_bytes());
        dispatch_with(
            &mut fs,
            fs_command::CREATE_FILE,
            &args,
            vec![path("/d/x.bin")],
            0,
        );

        let mode = 3u32.to_le_bytes(); // Directory | File
        let reply = dispatch_with(
            &mut fs,
            fs_command::OPEN_DIRECTORY,
            &mode,
            vec![path("/")],
            0,
        );
        assert_eq!(reply.result, 0);
        let mut dir = fs.take_pending_objects().remove(0);
        let reply = dispatch_with(
            dir.as_mut(),
            dir_command::GET_ENTRY_COUNT,
            &[],
            Vec::new(),
            0,
        );
        assert_eq!(reply.output, 1u64.to_le_bytes());
        let reply = dispatch_with(dir.as_mut(), dir_command::READ, &[], Vec::new(), 0x310 * 4);
        assert_eq!(reply.output, 1u64.to_le_bytes());
        assert_eq!(&reply.recv_data[0..1], b"d");
        assert_eq!(reply.recv_data[0x304], 0, "DirectoryEntryType::Directory");

        // Deleting the non-empty directory non-recursively fails; recursively works.
        let reply = dispatch_with(
            &mut fs,
            fs_command::DELETE_DIRECTORY,
            &[],
            vec![path("/d")],
            0,
        );
        assert_eq!(reply.result, rc::DIRECTORY_NOT_EMPTY);
        let reply = dispatch_with(
            &mut fs,
            fs_command::DELETE_DIRECTORY_RECURSIVELY,
            &[],
            vec![path("/d")],
            0,
        );
        assert_eq!(reply.result, 0);

        // Deleting "/" is DirectoryUndeletable.
        let reply = dispatch_with(
            &mut fs,
            fs_command::DELETE_DIRECTORY,
            &[],
            vec![path("/")],
            0,
        );
        assert_eq!(reply.result, rc::DIRECTORY_UNDELETABLE);
    }

    #[test]
    fn second_write_open_of_the_same_file_is_target_locked() {
        let store = SaveDataStore::new(temp_root("lock"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);

        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&0i64.to_le_bytes());
        dispatch_with(&mut fs, fs_command::CREATE_FILE, &args, vec![path("/f")], 0);

        let mode = (open_mode::READ | open_mode::WRITE).to_le_bytes();
        assert_eq!(
            dispatch_with(&mut fs, fs_command::OPEN_FILE, &mode, vec![path("/f")], 0).result,
            0
        );
        let file = fs.take_pending_objects().remove(0);
        assert_eq!(
            dispatch_with(&mut fs, fs_command::OPEN_FILE, &mode, vec![path("/f")], 0).result,
            rc::TARGET_LOCKED,
            "a second write-mode open is locked out"
        );
        // Dropping the first IFile releases the lock.
        drop(file);
        assert_eq!(
            dispatch_with(&mut fs, fs_command::OPEN_FILE, &mode, vec![path("/f")], 0).result,
            0
        );
    }

    #[test]
    fn ensure_application_save_data_is_idempotent_and_lists() {
        let store = SaveDataStore::new(temp_root("ensure"));
        assert_eq!(
            store.ensure_application_save_data(0x1234, (7, 8), 0x4000, 0x4000),
            Ok(0)
        );
        assert_eq!(
            store.ensure_application_save_data(0x1234, (7, 8), 0x4000, 0x4000),
            Ok(0),
            "already exists counts as success"
        );
        let infos = store.list(Some(space_id::USER));
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].attribute.program_id, 0x1234);
        assert_eq!(infos[0].attribute.user_id, (7, 8));

        // The info reader serves the 0x60-byte records.
        let mut reader = SaveDataInfoReader::new(infos);
        let request = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x2000,
                size: 0x60,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let reply = reader.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, 1u64.to_le_bytes());
        assert_eq!(reply.recv_data.len(), 0x60);
        assert_eq!(reply.recv_data[0x28..0x30], 0x1234u64.to_le_bytes());
        // A second read reports the end of the enumeration.
        let reply = reader.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.output, 0u64.to_le_bytes());
    }

    #[test]
    fn delete_removes_the_save_and_its_index_entry() {
        let store = SaveDataStore::new(temp_root("delete"));
        let attribute = account_attribute();
        let id = store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        // Wrong space -> TargetNotFound; right space deletes.
        assert_eq!(
            store.delete(Some(space_id::SYSTEM), id).unwrap_err(),
            rc::TARGET_NOT_FOUND
        );
        store.delete(Some(space_id::USER), id).unwrap();
        assert_eq!(
            store
                .open(space_id::USER, &attribute)
                .map(|_| ())
                .unwrap_err(),
            rc::TARGET_NOT_FOUND
        );
        assert_eq!(store.delete(None, id).unwrap_err(), rc::TARGET_NOT_FOUND);
    }

    #[test]
    fn multi_commit_manager_adds_and_commits_filesystems() {
        let store = SaveDataStore::new(temp_root("multicommit"));
        let attribute = account_attribute();
        store
            .create(space_id::USER, &attribute, &creation_info())
            .unwrap();
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);

        // Stage an uncommitted file, then commit through the manager.
        let mut args = 0u32.to_le_bytes().to_vec();
        args.extend_from_slice(&[0; 4]);
        args.extend_from_slice(&0i64.to_le_bytes());
        dispatch_with(
            &mut fs,
            fs_command::CREATE_FILE,
            &args,
            vec![path("/mc")],
            0,
        );

        let mut manager = MultiCommitManager::new();
        let request = HipcMessage::default();
        let ctx = ServiceContext {
            command_id: 1,
            input: &[],
            request: &request,
        };
        let reply = manager.dispatch_with_in_objects(&ctx, &[&fs as &dyn IpcService]);
        assert_eq!(reply.result, 0, "Add");
        let reply = manager.dispatch_with_in_objects(&ctx, &[&fs as &dyn IpcService]);
        assert_eq!(
            reply.result,
            super::MULTI_COMMIT_DUPLICATED,
            "duplicate Add"
        );
        let ctx = ServiceContext {
            command_id: 2,
            input: &[],
            request: &request,
        };
        let reply = manager.dispatch_with_in_objects(&ctx, &[]);
        assert_eq!(reply.result, 0, "Commit");
        drop(manager);
        drop(fs);

        // The committed file survives a re-open.
        let (_, journal) = store.open(space_id::USER, &attribute).unwrap();
        let mut fs = HostFileSystem::new(journal, false);
        let reply = dispatch_with(
            &mut fs,
            fs_command::GET_ENTRY_TYPE,
            &[],
            vec![path("/mc")],
            0,
        );
        assert_eq!(reply.result, 0);
    }
}
