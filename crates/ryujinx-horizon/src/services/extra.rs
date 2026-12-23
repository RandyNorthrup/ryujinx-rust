// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Remaining Horizon OS system services frequently queried by retail titles:
//! - `mii:u` / `mii:e` (Mii character database + default Mii generator)
//! - `ldr:ro` / `ro:1` (dynamic NRO/NRR loader interface)
//! - `ncm` & `lr` (content manager & location resolver)
//! - `nfp:user` / `nfp:sys` / `nfc:user` (Amiibo / NFC tag interface)
//! - `nim` / `nim:eca`, `ntc`, `olsc:u`, `usb:hs`, `wlan:inf`, `es`

use std::collections::BTreeMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::services::UNKNOWN_COMMAND;
use crate::services::amiibo::SharedAmiiboBridge;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

// ---------------------------------------------------------------------------
// mii:u / mii:e -- Mii Database Service
// ---------------------------------------------------------------------------

/// Wire size of `nn::mii::CharInfo` (88 bytes).
const MII_CHAR_INFO_SIZE: usize = 88;
/// Wire size of `nn::mii::CharInfoElement` (`CharInfo` + 4-byte `Source`, 92 bytes).
const MII_CHAR_INFO_ELEMENT_SIZE: usize = 92;
/// Wire size of `nn::mii::StoreData` (68 bytes).
const MII_STORE_DATA_SIZE: usize = 68;
/// Number of built-in default Mii templates exposed by `BuildDefault` / `SourceFlag::Default`.
const MII_DEFAULT_COUNT: usize = 6;
/// Maximum number of Miis stored in the database (`NintendoFigurineDatabase`).
const MII_MAX_DATABASE_ENTRIES: usize = 100;

/// Horizon's 6 built-in `DefaultMii` facial/attribute blocks (`CharInfo` bytes `0x26..0x58`),
/// matching C# `DefaultMii.Table[_fromIndex[0..6]]` with `Ver3` color tables applied.
const DEFAULT_MII_BODIES: [[u8; 50]; MII_DEFAULT_COUNT] = [
    [
        0x00, 0x04, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x44, 0x08, 0x00, 0x02,
        0x08, 0x04, 0x03, 0x04, 0x02, 0x0c, 0x06, 0x08, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
    [
        0x00, 0x05, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x37, 0x06, 0x00, 0x02,
        0x0c, 0x04, 0x03, 0x04, 0x02, 0x0c, 0x06, 0x06, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
    [
        0x00, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x21, 0x01, 0x00, 0x02,
        0x08, 0x04, 0x03, 0x04, 0x02, 0x0c, 0x06, 0x01, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
    [
        0x00, 0x02, 0x01, 0x40, 0x40, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x18, 0x08, 0x00, 0x04,
        0x08, 0x04, 0x03, 0x03, 0x02, 0x0c, 0x00, 0x08, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
    [
        0x00, 0x06, 0x01, 0x40, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x07, 0x00, 0x04,
        0x0d, 0x04, 0x03, 0x03, 0x02, 0x0c, 0x00, 0x07, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
    [
        0x00, 0x07, 0x01, 0x40, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x01, 0x00, 0x04,
        0x08, 0x04, 0x03, 0x03, 0x02, 0x0c, 0x00, 0x01, 0x04, 0x03, 0x06, 0x02, 0x0a, 0x01, 0x04,
        0x09, 0x17, 0x13, 0x04, 0x03, 0x0d, 0x08, 0x00, 0x00, 0x04, 0x0a, 0x00, 0x08, 0x04, 0x0a,
        0x00, 0x04, 0x02, 0x14, 0x00,
    ],
];

/// `mii` service result codes (module 126).
pub mod mii_rc {
    use crate::services::result;
    /// Invalid argument (`MiiResult.InvalidArgument`).
    pub const INVALID_ARGUMENT: u32 = result(126, 1);
    /// Mii has not changed since the caller's copy (`MiiResult.NotUpdated`).
    pub const NOT_UPDATED: u32 = result(126, 3);
    /// Requested Mii `CreateId` was not found (`MiiResult.NotFound`).
    pub const NOT_FOUND: u32 = result(126, 4);
    /// Database already contains 100 Miis (`MiiResult.DatabaseFull`).
    pub const DATABASE_FULL: u32 = result(126, 5);
    /// `CharInfo` failed field validation (`MiiResult.InvalidCharInfo`).
    pub const INVALID_CHAR_INFO: u32 = result(126, 100);
    /// Operation rejected on a special Mii (`MiiResult.InvalidOperationOnSpecialMii`).
    pub const INVALID_OPERATION_ON_SPECIAL_MII: u32 = result(126, 202);
}

/// Shared backing database across `mii:u` and `mii:e` sessions.
pub struct MiiDatabaseState {
    miis: Vec<[u8; MII_CHAR_INFO_SIZE]>,
    next_id_counter: u64,
}

impl Default for MiiDatabaseState {
    fn default() -> Self {
        Self {
            miis: vec![MiiDatabaseService::build_default_char_info(0)],
            next_id_counter: 100,
        }
    }
}

/// Shared handle to the system Mii database.
pub type SharedMiiDatabase = Arc<Mutex<MiiDatabaseState>>;

/// `mii:u` / `mii:e` root service (`IStaticService`).
pub struct MiiStaticService {
    db: SharedMiiDatabase,
    pending: Vec<Box<dyn IpcService>>,
}

impl Default for MiiStaticService {
    fn default() -> Self {
        Self::with_database(Arc::new(Mutex::new(MiiDatabaseState::default())))
    }
}

impl MiiStaticService {
    /// Creates a `mii` root service backed by a shared [`SharedMiiDatabase`].
    #[must_use]
    pub const fn with_database(db: SharedMiiDatabase) -> Self {
        Self {
            db,
            pending: Vec::new(),
        }
    }
}

impl IpcService for MiiStaticService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetDatabaseService(u32 key_code) -> object<IDatabaseService>
            0 => {
                self.pending
                    .push(Box::new(MiiDatabaseService::with_database(Arc::clone(
                        &self.db,
                    ))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::mii::detail::IDatabaseService` holding stored Miis + default Mii builder.
pub struct MiiDatabaseService {
    db: SharedMiiDatabase,
    updated: bool,
    interface_version: u32,
}

impl MiiDatabaseService {
    const fn with_database(db: SharedMiiDatabase) -> Self {
        Self {
            db,
            updated: false,
            interface_version: 1,
        }
    }

    /// Build a deterministic valid 88-byte `CharInfo` for default index `idx`.
    ///
    /// Populates the full packed `nn::mii::CharInfo` layout (`0x58` bytes)
    /// from Horizon's 6 built-in `DefaultMii` templates (including valid
    /// `EyebrowY = 10`, facial scales/aspects, and `CommonColor` indices) so
    /// guest `nn::mii::CharInfo::Verify()` succeeds unconditionally.
    #[must_use]
    pub fn build_default_char_info(index: u32) -> [u8; MII_CHAR_INFO_SIZE] {
        let mut info = [0u8; MII_CHAR_INFO_SIZE];
        // CreateId (16-byte non-zero UUID with RFC 4122 variant bits `(byte[8] & 0xC0) == 0x80`,
        // required by `nn::mii::CreateId::IsValid`).
        info[0..4].copy_from_slice(&(index.wrapping_add(1)).to_le_bytes());
        info[6] = 0x40;
        info[8] = 0x80;
        info[15] = 0x4D;
        // Nickname (UTF-16LE, 11 chars at offset 0x10..0x26): "no name\0"
        for (i, ch) in "no name".encode_utf16().enumerate() {
            info[0x10 + i * 2..0x10 + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
        }
        let template = &DEFAULT_MII_BODIES[(index as usize) % MII_DEFAULT_COUNT];
        info[0x26..MII_CHAR_INFO_SIZE].copy_from_slice(template);
        info
    }

    /// Validates core `nn::mii::CharInfo` invariants matching C# `CharInfo.Verify`.
    fn validate_char_info(info: &[u8; MII_CHAR_INFO_SIZE]) -> bool {
        // CreateId must be non-zero and carry the Horizon/RFC 4122 variant bits
        // (`((u128 >> 64) & 0xC0) == 0x80`, i.e. byte 8 in little-endian).
        if info[0..16].iter().all(|&b| b == 0) || (info[8] & 0xC0) != 0x80 {
            return false;
        }
        // Nickname (11 UTF-16LE units at 0x10..0x26): non-empty and NUL-terminated.
        let mut has_char = false;
        let mut has_nul = false;
        for chunk in info[0x10..0x26].chunks_exact(2) {
            let unit = u16::from_le_bytes([chunk[0], chunk[1]]);
            if unit == 0 {
                has_nul = true;
                break;
            }
            has_char = true;
        }
        if !has_char || !has_nul {
            return false;
        }
        info[0x26] <= 3 // FontRegion
            && info[0x27] <= 11 // FavoriteColor
            && info[0x28] <= 1 // Gender
            && info[0x29] <= 127 // Height
            && info[0x2A] <= 127 // Build
            && info[0x2B] <= 1 // Type
            && info[0x2C] <= 3 // RegionMove
            && info[0x36] <= 7 // EyeScale
            && info[0x37] <= 6 // EyeAspect
            && info[0x38] <= 7 // EyeRotate
            && info[0x39] <= 12 // EyeX
            && info[0x3A] <= 18 // EyeY
            && info[0x3D] <= 8 // EyebrowScale
            && info[0x3E] <= 6 // EyebrowAspect
            && info[0x3F] <= 11 // EyebrowRotate
            && info[0x40] <= 12 // EyebrowX
            && (3..=18).contains(&info[0x41]) // EyebrowY
            && info[0x43] <= 8 // NoseScale
            && info[0x44] <= 18 // NoseY
            && info[0x47] <= 8 // MouthScale
            && info[0x48] <= 6 // MouthAspect
            && info[0x49] <= 18 // MouthY
            && info[0x4D] <= 8 // MustacheScale
            && info[0x4E] <= 16 // MustacheY
            && info[0x51] <= 7 // GlassScale
            && info[0x52] <= 20 // GlassY
            && info[0x54] <= 8 // MoleScale
            && info[0x55] <= 16 // MoleX
            && info[0x56] < 31 // MoleY
    }

    /// Allocates a unique 16-byte `CreateId` not already present in `state.miis`.
    fn next_unique_create_id(state: &mut MiiDatabaseState) -> [u8; 16] {
        loop {
            state.next_id_counter = state.next_id_counter.wrapping_add(1);
            let mut id = [0u8; 16];
            id[0..8].copy_from_slice(&state.next_id_counter.to_le_bytes());
            id[6] = (id[6] & 0x0F) | 0x40;
            id[8] = 0x80; // required by `nn::mii::CreateId::IsValid`
            id[9..15].copy_from_slice(b"RYUMII");
            id[15] = 0x4D;
            if !state.miis.iter().any(|m| m[0..16] == id) {
                return id;
            }
        }
    }
    /// `UpdateLatest(5)(CharInfo old_info, SourceFlag flag) -> CharInfo` (Ryubing `#43`).
    fn update_latest(&self, input: &[u8]) -> ServiceReply {
        let Some(old_slice) = input.get(0..MII_CHAR_INFO_SIZE) else {
            return ServiceReply::err(mii_rc::INVALID_CHAR_INFO);
        };
        let flag = input
            .get(MII_CHAR_INFO_SIZE..MII_CHAR_INFO_SIZE + 4)
            .and_then(|b| b.try_into().ok())
            .map_or(1u32, u32::from_le_bytes);
        if (flag & 1) == 0 {
            return ServiceReply::err(mii_rc::NOT_FOUND);
        }
        let stored = self
            .db
            .lock()
            .miis
            .iter()
            .find(|m| m[0..16] == old_slice[0..16])
            .copied();
        let Some(stored) = stored else {
            return ServiceReply::err(mii_rc::NOT_FOUND);
        };
        if stored.as_slice() == old_slice {
            return ServiceReply::err(mii_rc::NOT_UPDATED);
        }
        ServiceReply::ok(stored.to_vec())
    }

    /// `Append(26)(CharInfo)` (10.2.0+, Ryubing `#43`).
    fn append_char_info(&mut self, input: &[u8]) -> ServiceReply {
        let Some(raw) = input.get(0..MII_CHAR_INFO_SIZE) else {
            return ServiceReply::err(mii_rc::INVALID_CHAR_INFO);
        };
        let mut info = [0u8; MII_CHAR_INFO_SIZE];
        info.copy_from_slice(raw);
        if !Self::validate_char_info(&info) {
            return ServiceReply::err(mii_rc::INVALID_CHAR_INFO);
        }
        if info[0x2B] == 1 {
            return ServiceReply::err(mii_rc::INVALID_OPERATION_ON_SPECIAL_MII);
        }
        {
            let mut guard = self.db.lock();
            if guard.miis.len() >= MII_MAX_DATABASE_ENTRIES {
                return ServiceReply::err(mii_rc::DATABASE_FULL);
            }
            let new_id = Self::next_unique_create_id(&mut guard);
            info[0..16].copy_from_slice(&new_id);
            guard.miis.push(info);
        }
        self.updated = true;
        ServiceReply::ok(vec![])
    }
}

impl IpcService for MiiDatabaseService {
    #[allow(clippy::too_many_lines)]
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // IsUpdated(0) -> bool
            0 => {
                let was = std::mem::replace(&mut self.updated, false);
                ServiceReply::ok(vec![u8::from(was)])
            }
            // IsFullDatabase(1) -> bool
            1 => {
                let full = self.db.lock().miis.len() >= MII_MAX_DATABASE_ENTRIES;
                ServiceReply::ok(vec![u8::from(full)])
            }
            // GetCount(2)(SourceFlag flag) -> u32
            2 => {
                let flag = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(1u32, u32::from_le_bytes);
                let mut count = 0usize;
                if (flag & 1) != 0 {
                    count += self.db.lock().miis.len();
                }
                if (flag & 2) != 0 {
                    count += MII_DEFAULT_COUNT;
                }
                let count = u32::try_from(count).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // Get(3)(SourceFlag) -> (i32 count, buffer<CharInfoElement, 6>)
            // Get1(4)(SourceFlag) -> (i32 count, buffer<CharInfo, 6>)
            3 | 4 => {
                let include_source = ctx.command_id == 3;
                let flag = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(1u32, u32::from_le_bytes);
                let stride = if include_source {
                    MII_CHAR_INFO_ELEMENT_SIZE
                } else {
                    MII_CHAR_INFO_SIZE
                };
                let mut data = Vec::new();
                let mut total = 0usize;
                if (flag & 1) != 0 {
                    let guard = self.db.lock();
                    data.reserve(guard.miis.len() * stride);
                    for m in &guard.miis {
                        data.extend_from_slice(m);
                        if include_source {
                            data.extend_from_slice(&0u32.to_le_bytes()); // Source::Database
                        }
                        total += 1;
                    }
                }
                if (flag & 2) != 0 {
                    for idx in 0..MII_DEFAULT_COUNT {
                        let m = Self::build_default_char_info(u32::try_from(idx).unwrap_or(0));
                        data.extend_from_slice(&m);
                        if include_source {
                            data.extend_from_slice(&1u32.to_le_bytes()); // Source::Default
                        }
                        total += 1;
                    }
                }
                let count = i32::try_from(total).unwrap_or(0);
                let mut reply = ServiceReply::ok(count.to_le_bytes().to_vec());
                reply.recv_data = data;
                reply
            }
            // UpdateLatest(5)(CharInfo old_info, SourceFlag flag) -> CharInfo (Ryubing #43)
            5 => self.update_latest(ctx.input),
            // BuildRandom(6) -> CharInfo
            6 => {
                let idx = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes);
                ServiceReply::ok(Self::build_default_char_info(idx).to_vec())
            }
            // BuildDefault(7)(u32 index) -> CharInfo
            7 => {
                let idx = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes);
                if (idx as usize) >= MII_DEFAULT_COUNT {
                    return ServiceReply::err(mii_rc::INVALID_ARGUMENT);
                }
                ServiceReply::ok(Self::build_default_char_info(idx).to_vec())
            }
            // Get2(8) / Get3(9) -> (u32 count, buffer<StoreData, 6>)
            8 | 9 => {
                let (count, data) = {
                    let guard = self.db.lock();
                    let count = u32::try_from(guard.miis.len()).unwrap_or(0);
                    let mut data = Vec::with_capacity(guard.miis.len() * MII_STORE_DATA_SIZE);
                    for m in &guard.miis {
                        data.extend_from_slice(&pack_mii_store_data(m));
                    }
                    drop(guard);
                    (count, data)
                };
                let mut reply = ServiceReply::ok(count.to_le_bytes().to_vec());
                reply.recv_data = data;
                reply
            }
            // Convert(10)(StoreData 68B) -> CharInfo (88B)
            10 => {
                let Some(store_slice) = ctx.input.get(0..MII_STORE_DATA_SIZE) else {
                    return ServiceReply::err(mii_rc::INVALID_ARGUMENT);
                };
                let mut store = [0u8; MII_STORE_DATA_SIZE];
                store.copy_from_slice(store_slice);
                ServiceReply::ok(unpack_mii_store_data(&store).to_vec())
            }
            // FindIndex(11) / GetIndex(21)(CreateId) -> i32
            11 | 21 => {
                let Some(create_id) = ctx.input.get(0..16) else {
                    return ServiceReply::err(mii_rc::NOT_FOUND);
                };
                let pos = self
                    .db
                    .lock()
                    .miis
                    .iter()
                    .position(|m| &m[0..16] == create_id);
                let Some(idx) = pos else {
                    return ServiceReply::err(mii_rc::NOT_FOUND);
                };
                let idx = i32::try_from(idx).unwrap_or(0);
                ServiceReply::ok(idx.to_le_bytes().to_vec())
            }
            // Move(12)(CreateId, i32 new_index)
            12 => {
                if let (Some(create_id), Some(idx_bytes)) = (
                    ctx.input.get(0..16),
                    ctx.input.get(16..20).and_then(|b| b.try_into().ok()),
                ) {
                    let moved = {
                        let mut guard = self.db.lock();
                        guard
                            .miis
                            .iter()
                            .position(|m| &m[0..16] == create_id)
                            .map(|old_pos| {
                                let new_pos = usize::try_from(i32::from_le_bytes(idx_bytes))
                                    .unwrap_or(0)
                                    .min(guard.miis.len().saturating_sub(1));
                                let entry = guard.miis.remove(old_pos);
                                guard.miis.insert(new_pos, entry);
                            })
                            .is_some()
                    };
                    if moved {
                        self.updated = true;
                    }
                }
                ServiceReply::ok(vec![])
            }
            // AddOrReplace(13)(StoreData 68B or CharInfo 88B)
            13 => {
                if ctx.input.len() >= MII_STORE_DATA_SIZE {
                    let entry = if ctx.input.len() >= MII_CHAR_INFO_SIZE {
                        let mut e = [0u8; MII_CHAR_INFO_SIZE];
                        e.copy_from_slice(&ctx.input[..MII_CHAR_INFO_SIZE]);
                        e
                    } else {
                        let mut s = [0u8; MII_STORE_DATA_SIZE];
                        s.copy_from_slice(&ctx.input[..MII_STORE_DATA_SIZE]);
                        unpack_mii_store_data(&s)
                    };
                    let full = {
                        let mut guard = self.db.lock();
                        if let Some(pos) = guard.miis.iter().position(|m| m[0..16] == entry[0..16])
                        {
                            guard.miis[pos] = entry;
                            false
                        } else if guard.miis.len() >= MII_MAX_DATABASE_ENTRIES {
                            true
                        } else {
                            guard.miis.push(entry);
                            false
                        }
                    };
                    if full {
                        return ServiceReply::err(mii_rc::DATABASE_FULL);
                    }
                    self.updated = true;
                }
                ServiceReply::ok(vec![])
            }
            // Delete(14)(CreateId)
            14 => {
                if let Some(create_id) = ctx.input.get(0..16) {
                    let removed = {
                        let mut guard = self.db.lock();
                        guard
                            .miis
                            .iter()
                            .position(|m| &m[0..16] == create_id)
                            .map(|pos| guard.miis.remove(pos))
                            .is_some()
                    };
                    if !removed {
                        return ServiceReply::err(mii_rc::NOT_FOUND);
                    }
                    self.updated = true;
                }
                ServiceReply::ok(vec![])
            }
            // DestroyFile(15) / DeleteFile(16) / Format(17)
            15..=17 => {
                if ctx.command_id == 17 {
                    self.db.lock().miis.clear();
                    self.updated = true;
                }
                ServiceReply::ok(vec![])
            }
            // UpdateLatest1(18)(StoreData 68B, u32 source_flag) -> StoreData (68B)
            18 => {
                let Some(store_slice) = ctx.input.get(0..MII_STORE_DATA_SIZE) else {
                    return ServiceReply::err(mii_rc::INVALID_ARGUMENT);
                };
                let mut store = [0u8; MII_STORE_DATA_SIZE];
                store.copy_from_slice(store_slice);
                let unpacked = unpack_mii_store_data(&store);
                let found = self
                    .db
                    .lock()
                    .miis
                    .iter()
                    .find(|m| m[0..16] == unpacked[0..16])
                    .copied();
                found.map_or_else(
                    || ServiceReply::err(mii_rc::NOT_FOUND),
                    |m| ServiceReply::ok(pack_mii_store_data(&m).to_vec()),
                )
            }
            // IsBrokenDatabaseWithClearFlag(20) -> bool
            20 => ServiceReply::ok(vec![0]),
            // SetInterfaceVersion(22)
            22 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.interface_version = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            // Append(26)(CharInfo) (10.2.0+, Ryubing #43)
            26 => self.append_char_info(ctx.input),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// notif:a / notif:s -- Notification Services (9.0.0+, Ryubing #6)
// ---------------------------------------------------------------------------

/// `notif:a` (`INotificationServicesForApplication`) service.
#[derive(Default)]
pub struct NotificationServicesForApplication;

impl IpcService for NotificationServicesForApplication {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ListAlarmSettings(520) -> s32 alarm_settings_count
            520 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            // Initialize(1000)(pid_desc, u64 pid_reserved)
            1000 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `notif:s` (`INotificationServices`) service.
#[derive(Default)]
pub struct NotificationServices {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for NotificationServices {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetNotificationCount(1000) / GetNotificationSendingNotifier(1040)
            // -> object<INotificationSystemEventAccessor>
            1000 | 1040 => {
                self.pending
                    .push(Box::new(NotificationSystemEventAccessor::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `INotificationSystemEventAccessor` vended by [`NotificationServices`].
pub struct NotificationSystemEventAccessor {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl NotificationSystemEventAccessor {
    /// Creates an accessor with a quiescent notification event.
    #[must_use]
    pub fn new() -> Self {
        Self {
            event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl Default for NotificationSystemEventAccessor {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcService for NotificationSystemEventAccessor {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetSystemEvent(0) -> handle<copy>
            0 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

// ---------------------------------------------------------------------------
// ldr:ro / ro:1 -- Dynamic NRO / NRR Loader Interface
// ---------------------------------------------------------------------------

/// `ldr:ro` / `ro:1` (`IRoInterface`) tracking registered NRR/NRO modules.
#[derive(Default)]
pub struct RoInterface {
    initialized: bool,
    nrr_addresses: Vec<u64>,
    /// `mapped_addr -> (nro_addr, nro_size, bss_addr, bss_size)`.
    loaded_nros: BTreeMap<u64, (u64, u64, u64, u64)>,
}

impl RoInterface {
    fn dispatch_ro(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn crate::sf::service::RequestMemory>,
    ) -> ServiceReply {
        let read_u64 = |off: usize| -> u64 {
            ctx.input
                .get(off..off + 8)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u64::from_le_bytes)
        };
        match ctx.command_id {
            // LoadNro(0)(pid_ph, nro_addr, nro_size, bss_addr, bss_size) -> u64 mapped_addr
            0 => {
                let nro_addr = read_u64(8);
                let nro_size = read_u64(16);
                let bss_addr = read_u64(24);
                let bss_size = read_u64(32);
                let mapped_addr = match memory {
                    Some(mem) => match mem.map_nro(nro_addr, nro_size, bss_addr, bss_size) {
                        Ok(addr) => addr,
                        Err(rc) => return ServiceReply::err(rc),
                    },
                    None => nro_addr,
                };
                self.loaded_nros
                    .insert(mapped_addr, (nro_addr, nro_size, bss_addr, bss_size));
                ServiceReply::ok(mapped_addr.to_le_bytes().to_vec())
            }
            // UnloadNro(1)(pid_ph, mapped_addr)
            1 => {
                let mapped_addr = read_u64(8);
                if let Some((nro_addr, nro_size, bss_addr, bss_size)) =
                    self.loaded_nros.remove(&mapped_addr)
                {
                    if let Some(mem) = memory {
                        if let Err(rc) =
                            mem.unmap_nro(mapped_addr, nro_addr, nro_size, bss_addr, bss_size)
                        {
                            return ServiceReply::err(rc);
                        }
                    }
                }
                ServiceReply::ok(vec![])
            }
            // LoadNrr(2) / LoadNrr2(10)(pid_ph, nrr_addr, nrr_size)
            2 | 10 => {
                let nrr_addr = read_u64(8);
                if !self.nrr_addresses.contains(&nrr_addr) {
                    self.nrr_addresses.push(nrr_addr);
                }
                ServiceReply::ok(vec![])
            }
            // UnloadNrr(3)(pid_ph, nrr_addr)
            3 => {
                let nrr_addr = read_u64(8);
                self.nrr_addresses.retain(|&a| a != nrr_addr);
                ServiceReply::ok(vec![])
            }
            // Initialize(4)
            4 => {
                self.initialized = true;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for RoInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_ro(ctx, None)
    }

    #[allow(clippy::too_many_lines)]
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn crate::sf::service::RequestMemory>,
    ) -> ServiceReply {
        self.dispatch_ro(ctx, memory)
    }
}

// ---------------------------------------------------------------------------
// ncm / lr -- Content Manager & Location Resolver
// ---------------------------------------------------------------------------

/// `ncm` (`IContentManager`) root service.
#[derive(Default)]
pub struct NcmContentManager {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for NcmContentManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateContentStorage(0) / CreateContentMetaDatabase(1) / VerifyContentStorage(2) / ...
            0..=3 => ServiceReply::ok(vec![]),
            // OpenContentStorage(4) / OpenContentMetaDatabase(5)
            4 | 5 => {
                self.pending.push(Box::new(NcmStorageSession));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

struct NcmStorageSession;

impl IpcService for NcmStorageSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetFreeSpaceSize / GetTotalSpaceSize
            25 | 26 => ServiceReply::ok((64u64 * 1024 * 1024 * 1024).to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `lr` (`ILocationResolverManager`) root service.
#[derive(Default)]
pub struct LrLocationResolverManager {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for LrLocationResolverManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenLocationResolver(0) / OpenRegisteredLocationResolver(1) / OpenAddOnContentLocationResolver(3)
            0 | 1 | 3 => {
                self.pending.push(Box::new(LrLocationResolver::default()));
                ServiceReply::ok(vec![])
            }
            // RefreshLocationResolver(2)
            2 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Default)]
struct LrLocationResolver {
    paths: BTreeMap<u64, String>,
}

impl IpcService for LrLocationResolver {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ResolveProgramPath(0) / ResolveDataPath(2) / ResolveApplicationControlPath(3) / ...
            0 | 2 | 3 | 4 | 5 | 6 => {
                let tid = ctx
                    .input
                    .get(0..8)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u64::from_le_bytes);
                let path = self
                    .paths
                    .get(&tid)
                    .cloned()
                    .unwrap_or_else(|| format!("@SystemContent:/{tid:016x}.nca"));
                let mut buf = vec![0u8; 0x300];
                let bytes = path.as_bytes();
                let len = bytes.len().min(buf.len() - 1);
                buf[..len].copy_from_slice(&bytes[..len]);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = buf;
                reply
            }
            // RedirectProgramPath(1) / ClearLocationResolver(9) / EraseProgramRedirection(10)
            1 | 9 | 10 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// nfp:user / nfp:sys / nfc:user -- NFC / Amiibo Service
// ---------------------------------------------------------------------------

/// `nfp:user` / `nfp:sys` / `nfc:user` root manager.
pub struct NfpManager {
    bridge: crate::services::amiibo::SharedAmiiboBridge,
    pending: Vec<Box<dyn IpcService>>,
}

impl Default for NfpManager {
    fn default() -> Self {
        Self::new(std::sync::Arc::new(parking_lot::Mutex::new(
            crate::services::amiibo::AmiiboBridge::new(std::env::temp_dir().join("ryujinx_amiibo")),
        )))
    }
}

impl NfpManager {
    /// Creates an `nfp:user` / `nfp:sys` / `nfc:user` manager backed by `bridge`.
    #[must_use]
    pub const fn new(bridge: crate::services::amiibo::SharedAmiiboBridge) -> Self {
        Self {
            bridge,
            pending: Vec::new(),
        }
    }
}

impl IpcService for NfpManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateUserInterface(0) / CreateSystemInterface(0)
            0 => {
                self.pending
                    .push(Box::new(NfpInterface::new(std::sync::Arc::clone(
                        &self.bridge,
                    ))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::nfp::detail::IUser` / `ISystem` state machine + virtual Amiibo bridge.
pub struct NfpInterface {
    bridge: crate::services::amiibo::SharedAmiiboBridge,
    initialized: bool,
    device_state: u32,
    activate_event: ServiceEvent,
    deactivate_event: ServiceEvent,
    availability_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    app_area: Vec<u8>,
}

impl NfpInterface {
    fn new(bridge: crate::services::amiibo::SharedAmiiboBridge) -> Self {
        Self {
            bridge,
            initialized: false,
            device_state: 0, // Initialized
            activate_event: ServiceEvent::new(),
            deactivate_event: ServiceEvent::new(),
            availability_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            app_area: vec![0u8; 0xD8],
        }
    }
}

impl IpcService for NfpInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    #[allow(clippy::too_many_lines)]
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // Initialize(0) / Switch 2 InitializeWithExtendedApplicationArea(300)
            0 | 300 => {
                self.initialized = true;
                self.device_state = 0;
                ServiceReply::ok(vec![])
            }
            // Finalize(1)
            1 => {
                self.initialized = false;
                ServiceReply::ok(vec![])
            }
            // ListDevices(2) -> (u32 count, buffer<DeviceHandle[1]>)
            2 => {
                let mut reply = ServiceReply::ok(1u32.to_le_bytes().to_vec());
                reply.recv_data = 1u64.to_le_bytes().to_vec();
                reply
            }
            // StartDetection(3)
            3 => {
                let has_tag = self.bridge.lock().active_tag().is_some();
                if has_tag {
                    self.device_state = 2; // TagFound
                    self.activate_event.signal();
                } else {
                    self.device_state = 1; // SearchingForTag
                }
                ServiceReply::ok(vec![])
            }
            // StopDetection(4)
            4 => {
                self.device_state = 0;
                ServiceReply::ok(vec![])
            }
            // Mount(5)
            5 => {
                let guard = self.bridge.lock();
                let Some(tag) = guard.active_tag() else {
                    drop(guard);
                    // Module 115 (NFP), Desc 115 (TagNotFound)
                    return ServiceReply::err((115 << 9) | 0x0073);
                };
                self.device_state = 3; // TagMounted
                self.app_area.clone_from(&tag.app_area);
                drop(guard);
                ServiceReply::ok(vec![])
            }
            // Unmount(6)
            6 => {
                self.device_state = if self.bridge.lock().active_tag().is_some() {
                    2 // TagFound
                } else {
                    4 // TagRemoved
                };
                ServiceReply::ok(vec![])
            }
            // OpenApplicationArea(7)
            7 => {
                let access_id = ctx
                    .input
                    .get(8..12)
                    .and_then(|b| <[u8; 4]>::try_from(b).ok())
                    .map_or(0, u32::from_le_bytes);
                let guard = self.bridge.lock();
                let Some(tag) = guard.active_tag() else {
                    drop(guard);
                    return ServiceReply::err((115 << 9) | 0x0073); // TagNotFound
                };
                if !tag.app_area_initialized {
                    drop(guard);
                    // Module 115 (NFP), Desc 128 (ApplicationAreaDoesNotExist)
                    return ServiceReply::err((128 << 9) | 0x0073);
                }
                if access_id != 0 && tag.app_area_id != 0 && tag.app_area_id != access_id {
                    drop(guard);
                    // Module 115 (NFP), Desc 152 (AccessIdMismatch)
                    return ServiceReply::err((152 << 9) | 0x0073);
                }
                self.app_area.clone_from(&tag.app_area);
                drop(guard);
                ServiceReply::ok(vec![])
            }
            // Flush(10) / Restore(11)
            10 | 11 => {
                let mut b = self.bridge.lock();
                if b.active_tag().is_none() {
                    drop(b);
                    return ServiceReply::err((115 << 9) | 0x0073); // TagNotFound
                }
                if ctx.command_id == 10 {
                    if let Some(tag) = b.active_tag_mut() {
                        tag.app_area.clone_from(&self.app_area);
                    }
                    b.flush_active_tag();
                } else if let Some(tag) = b.active_tag() {
                    self.app_area.clone_from(&tag.app_area);
                }
                drop(b);
                ServiceReply::ok(vec![])
            }
            // GetApplicationArea(8) / GetExtendedApplicationArea(302) -> (u32 size, buf)
            8 | 302 => {
                if let Some(tag) = self.bridge.lock().active_tag() {
                    self.app_area.clone_from(&tag.app_area);
                }
                let size = u32::try_from(self.app_area.len()).unwrap_or(0xD8);
                let mut reply = ServiceReply::ok(size.to_le_bytes().to_vec());
                reply.recv_data.clone_from(&self.app_area);
                reply
            }
            // SetApplicationArea(9) / CreateApplicationArea(12) / RecreateApplicationArea(24)
            // / SetExtendedApplicationArea(303)
            9 | 12 | 24 | 303 => {
                let access_id = if matches!(ctx.command_id, 12 | 24) {
                    ctx.input
                        .get(8..12)
                        .and_then(|b| <[u8; 4]>::try_from(b).ok())
                        .map_or(0, u32::from_le_bytes)
                } else {
                    0
                };
                let raw = ctx.request.send_data.first().cloned().unwrap_or_else(|| {
                    memory.map_or_else(Vec::new, |mem| {
                        ctx.request.send_buffers.first().map_or_else(Vec::new, |d| {
                            mem.read(d.address, usize::try_from(d.size).unwrap_or(0))
                        })
                    })
                });
                let mut b = self.bridge.lock();
                if b.active_tag().is_none() {
                    drop(b);
                    return ServiceReply::err((115 << 9) | 0x0073); // TagNotFound
                }
                if !raw.is_empty() {
                    self.app_area = raw;
                    self.app_area.resize(0xD8, 0);
                } else if matches!(ctx.command_id, 12 | 24) {
                    self.app_area = vec![0u8; 0xD8];
                }
                if let Some(tag) = b.active_tag_mut() {
                    tag.app_area.clone_from(&self.app_area);
                    if access_id != 0 {
                        tag.app_area_id = access_id;
                    }
                    tag.app_area_initialized = true;
                }
                if matches!(ctx.command_id, 12 | 24) {
                    b.flush_active_tag();
                }
                drop(b);
                ServiceReply::ok(vec![])
            }
            // GetTagInfo(13) -> 0x58 bytes
            13 => {
                let data = {
                    let guard = self.bridge.lock();
                    let Some(tag) = guard.active_tag() else {
                        drop(guard);
                        return ServiceReply::err((115 << 9) | 0x0073);
                    };
                    tag.encode_tag_info().to_vec()
                };
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = data;
                reply
            }
            // GetRegisterInfo(14) / GetRegisterInfo2(102) -> 0x100 bytes
            14 | 102 => {
                let data = {
                    let guard = self.bridge.lock();
                    let Some(tag) = guard.active_tag() else {
                        drop(guard);
                        return ServiceReply::err((115 << 9) | 0x0073);
                    };
                    tag.encode_register_info().to_vec()
                };
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = data;
                reply
            }
            // GetCommonInfo(15) -> 0x40 bytes
            15 => {
                let data = {
                    let guard = self.bridge.lock();
                    let Some(tag) = guard.active_tag() else {
                        drop(guard);
                        return ServiceReply::err((115 << 9) | 0x0073);
                    };
                    tag.encode_common_info().to_vec()
                };
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = data;
                reply
            }
            // GetModelInfo(16) -> 0x40 bytes
            16 => {
                let data = {
                    let guard = self.bridge.lock();
                    let Some(tag) = guard.active_tag() else {
                        drop(guard);
                        return ServiceReply::err((115 << 9) | 0x0073);
                    };
                    tag.encode_model_info().to_vec()
                };
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = data;
                reply
            }
            // AttachActivateEvent(17) / AttachDeactivateEvent(18) / AttachAvailabilityChangeEvent(23)
            17 => {
                self.bridge
                    .lock()
                    .register_activate_event(self.activate_event.clone());
                self.pending_events.push(self.activate_event.clone());
                ServiceReply::ok(vec![])
            }
            18 => {
                self.bridge
                    .lock()
                    .register_deactivate_event(self.deactivate_event.clone());
                self.pending_events.push(self.deactivate_event.clone());
                ServiceReply::ok(vec![])
            }
            23 => {
                self.pending_events.push(self.availability_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetState(19) -> u32 (0=NonInitialized, 1=Initialized)
            19 => ServiceReply::ok(u32::from(self.initialized).to_le_bytes().to_vec()),
            // GetDeviceState(20) -> u32
            20 => {
                let has_tag = self.bridge.lock().active_tag().is_some();
                if self.device_state == 1 && has_tag {
                    self.device_state = 2; // TagFound
                } else if matches!(self.device_state, 2 | 3) && !has_tag {
                    self.device_state = 4; // TagRemoved
                } else if self.device_state == 4 && has_tag {
                    self.device_state = 2; // TagFound
                }
                ServiceReply::ok(self.device_state.to_le_bytes().to_vec())
            }
            // GetNpadId(21) -> u32 (Player 1 = 0)
            21 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // GetApplicationAreaSize(22) -> u32 (0xD8 = 216 bytes)
            22 => ServiceReply::ok(0xD8u32.to_le_bytes().to_vec()),
            // nfp:sys Format(100) / DeleteRegisterInfo(104) / DeleteApplicationArea(105)
            100 | 104 | 105 => {
                let mut b = self.bridge.lock();
                if let Some(tag) = b.active_tag_mut() {
                    if matches!(ctx.command_id, 100 | 105) {
                        tag.app_area.fill(0);
                        tag.app_area_id = 0;
                        tag.app_area_initialized = false;
                        self.app_area.fill(0);
                    }
                    if matches!(ctx.command_id, 100 | 104) {
                        "Amiibo".clone_into(&mut tag.nickname);
                    }
                }
                drop(b);
                ServiceReply::ok(vec![])
            }
            // nfp:sys GetAdminInfo(101) -> 0x40 bytes
            101 => {
                let mut out = vec![0u8; 0x40];
                let guard = self.bridge.lock();
                if let Some(tag) = guard.active_tag() {
                    out[0x08..0x0C].copy_from_slice(&tag.app_area_id.to_le_bytes());
                    out[0x0C..0x0E].copy_from_slice(&tag.write_counter.to_le_bytes());
                    out[0x10] = u8::from(tag.app_area_initialized);
                }
                drop(guard);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = out;
                reply
            }
            // nfp:sys SetRegisterInfoPrivate(103)
            103 => ServiceReply::ok(vec![]),
            // nfp:sys ExistsApplicationArea(106) -> bool
            106 => {
                let exists = self
                    .bridge
                    .lock()
                    .active_tag()
                    .is_some_and(|t| t.app_area_initialized);
                ServiceReply::ok(vec![u8::from(exists)])
            }
            // GetExtendedApplicationAreaInfo(301) [20.0.0+/S2] -> (u32 size, u32 flags)
            301 => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0xD8u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

// ---------------------------------------------------------------------------
// olsc:u -- Online Save Data Cloud
// ---------------------------------------------------------------------------

/// `olsc:u` (`IOlscServiceForApplication`) tracking per-user cloud backup flags.
#[derive(Default)]
pub struct OlscService {
    initialized: bool,
    backup_enabled: BTreeMap<u128, u8>,
}

impl IpcService for OlscService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let uid = ctx
            .input
            .get(0..16)
            .and_then(|b| b.try_into().ok())
            .map_or(0, u128::from_le_bytes);
        match ctx.command_id {
            // Initialize(0)
            0 => {
                self.initialized = true;
                ServiceReply::ok(vec![])
            }
            // GetSaveDataBackupSetting(13)(uid) -> u8
            13 => {
                let v = self.backup_enabled.get(&uid).copied().unwrap_or(0);
                ServiceReply::ok(vec![v])
            }
            // SetSaveDataBackupSettingEnabled(14)(uid, bool)
            14 => {
                let enabled = ctx.input.get(16).copied().unwrap_or(0);
                self.backup_enabled.insert(uid, enabled);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// nim / usb:hs / wlan:inf / es -- Lightweight System Services
// ---------------------------------------------------------------------------

/// `nim` / `nim:eca` (Network Install Manager) service.
#[derive(Default)]
pub struct NimService;

impl IpcService for NimService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ListSystemUpdateTask / ListNetworkInstallTask -> 0 items
            0..=10 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `usb:hs` (USB Host Stack) service reporting no attached USB peripherals
/// while vending real waitable events for interface-state / availability queries.
pub struct UsbHsService {
    state_change_event: ServiceEvent,
    available_events: Vec<ServiceEvent>,
    pending_events: Vec<ServiceEvent>,
}

impl Default for UsbHsService {
    fn default() -> Self {
        Self {
            state_change_event: ServiceEvent::new(),
            available_events: Vec::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for UsbHsService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // QueryAllInterfaces(1) / QueryAvailableInterfaces(2) / QueryAcquiredInterfaces(3) -> 0 count
            1..=3 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            // GetInterfaceStateChangeEvent(4) -> handle<copy>
            4 => {
                self.pending_events.push(self.state_change_event.clone());
                ServiceReply::ok(vec![])
            }
            // CreateInterfaceAvailableEvent(6) -> handle<copy>
            6 => {
                let ev = ServiceEvent::new();
                self.pending_events.push(ev.clone());
                self.available_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // BindClientProcess(0) / DestroyInterfaceAvailableEvent(7) / others -> Success
            _ => ServiceReply::ok(vec![]),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `wlan:inf` (Wireless LAN Infrastructure) service reporting connected Wi-Fi.
#[derive(Default)]
pub struct WlanInfService;

impl IpcService for WlanInfService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetState(10) -> u32 (Connected = 3)
            10 => ServiceReply::ok(3u32.to_le_bytes().to_vec()),
            // GetRssi(12) -> i32 (-40 dBm strong signal)
            12 => ServiceReply::ok((-40i32).to_le_bytes().to_vec()),
            // GetMacAddress(14) -> 6 bytes
            14 => ServiceReply::ok(vec![0x02, 0x00, 0x52, 0x59, 0x55, 0x00]),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `es` (`ETicket` Service) reporting installed ticket counts.
#[derive(Default)]
pub struct EsService;

impl IpcService for EsService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CountCommonTicket(9) / CountPersonalizedTicket(10) -> u32
            9 | 10 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// Result codes for `friend:*` (module 121).
mod friend_rc {
    const fn rc(desc: u32) -> u32 {
        (desc << 9) | 0x79
    }
    /// `FriendResult::InvalidArgument` (2121-0002).
    pub const INVALID_ARGUMENT: u32 = rc(2);
    /// `FriendResult::NotificationQueueEmpty` (2121-0015).
    pub const NOTIFICATION_QUEUE_EMPTY: u32 = rc(15);
}

/// Result codes for `bcat:*` (module 122).
mod bcat_rc {
    const fn rc(desc: u32) -> u32 {
        (desc << 9) | 0x7A
    }
    /// `BcatResult::TargetNotFound` (2122-0001) when a delivery-cache entry is absent.
    pub const TARGET_NOT_FOUND: u32 = rc(1);
}

/// `friend:u` / `friend:a` / `friend:m` / `friend:s` / `friend:v` (`IServiceCreator`).
///
/// Port of C# `Ryujinx.Horizon.Services.Friends.Ipc.ServiceCreator`. Vends real
/// `IFriendService`, `INotificationService`, and `IDaemonSuspendSessionService`
/// sub-objects (rather than returning an empty ack, which caused `nn::friends`
/// clients like *Super Smash Bros. Ultimate* and *Pokémon Legends: Arceus* to
/// dereference a null session handle).
#[derive(Default)]
pub struct FriendsServiceCreator {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for FriendsServiceCreator {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateFriendService() -> object<IFriendService>
            0 => {
                self.pending.push(Box::new(FriendService::new()));
                ServiceReply::ok(vec![])
            }
            // CreateNotificationService(Uid user_id) -> object<INotificationService>
            1 => {
                let uid = ctx.input.get(0..16).map_or(0u128, |b| {
                    u128::from_le_bytes(b.try_into().unwrap_or([0; 16]))
                });
                if uid == 0 {
                    return ServiceReply::err(friend_rc::INVALID_ARGUMENT);
                }
                self.pending
                    .push(Box::new(FriendsNotificationService::new()));
                ServiceReply::ok(vec![])
            }
            // CreateDaemonSuspendSessionService() -> object<IDaemonSuspendSessionService>
            2 => {
                self.pending
                    .push(Box::new(FriendsDaemonSuspendSessionService));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::friends::detail::ipc::IFriendService`.
pub struct FriendService {
    completion_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl FriendService {
    fn new() -> Self {
        let completion_event = ServiceEvent::new();
        completion_event.signal();
        Self {
            completion_event,
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for FriendService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetCompletionEvent() -> handle<copy>
            0 => {
                self.pending_events.push(self.completion_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetFriendListIds(10100) / GetFriendList(10101) / GetBlockedUserListIds(10400) /
            // GetFriendProfileImage(10110) / GetFriendCount(20100) / GetBlockedUserList(20400) /
            // GetPlayHistoryList(20700) / GetFriendRequestList(20201) / GetFriendCandidateList(20300) /
            // GetSnsAccountFriendList(20304): return 0 count.
            10100 | 10101 | 10110 | 10400 | 20100 | 20201 | 20300 | 20304 | 20400 | 20700 => {
                if matches!(ctx.command_id, 10100 | 10101 | 10400) {
                    // Horizon wire layout for 10100/10101/10400 is `(s32 offset @ 0, pad4, Uid @ 8..24)`;
                    // fall back to `0..16` for compact 16-byte unit-test payloads.
                    let uid_slice = if ctx.input.len() >= 24 {
                        ctx.input.get(8..24)
                    } else {
                        ctx.input.get(0..16)
                    };
                    let uid = uid_slice.map_or(0u128, |b| {
                        u128::from_le_bytes(b.try_into().unwrap_or([0; 16]))
                    });
                    if uid == 0 {
                        return ServiceReply::err(friend_rc::INVALID_ARGUMENT);
                    }
                }
                ServiceReply::ok(0i32.to_le_bytes().to_vec())
            }
            // GetReceivedFriendRequestCount(20200) -> (i32 count, i32 count2)
            20200 => ServiceReply::ok(vec![0u8; 8]),
            // CheckFriendListAvailability(10120) / CheckBlockedUserListAvailability(10420) -> bool
            10120 | 10420 => ServiceReply::ok(vec![1]),
            // GetPlayHistoryRegistrationKey(10700) / WithNetworkServiceAccountId(10701) -> 0x40 buffer
            10700 | 10701 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0x40];
                reply
            }
            // GetUserPresenceView(20600) -> 0xE0 buffer
            20600 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0xE0];
                reply
            }
            // Cancel(1) / UpdateFriendInfo(10102) / EnsureFriendListAvailable(10121) /
            // SendFriendRequestForApplication(10200) / AddFacedFriendRequestForApplication(10211) /
            // EnsureBlockedUserListAvailable(10421) / GetProfileList(10500) /
            // DeclareOpenOnlinePlaySession(10600) / DeclareCloseOnlinePlaySession(10601) /
            // UpdateUserPresence(10610) / AddPlayHistory(10702) / GetProfileImageUrl(11000) /
            // SyncFriendList(20103) / RequestSyncFriendList(20104) / SyncBlockedUserList(20401)
            1 | 10102 | 10121 | 10200 | 10211 | 10421 | 10500 | 10600 | 10601 | 10610 | 10702
            | 11000 | 20103 | 20104 | 20401 => ServiceReply::ok(vec![]),
            // GetRelationship(20501) -> u8 Relationship::None (0)
            20501 => ServiceReply::ok(vec![0]),
            // GetSnsAccountLinkage(20302) -> 0x38 zeroed struct
            20302 => ServiceReply::ok(vec![0u8; 0x38]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nn::friends::detail::ipc::INotificationService`.
pub struct FriendsNotificationService {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl FriendsNotificationService {
    fn new() -> Self {
        Self {
            event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for FriendsNotificationService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetEvent() -> handle<copy>
            0 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            // Clear()
            1 => ServiceReply::ok(vec![]),
            // Pop() -> SizedNotificationInfo (empty queue)
            2 => ServiceReply::err(friend_rc::NOTIFICATION_QUEUE_EMPTY),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nn::friends::detail::ipc::IDaemonSuspendSessionService`.
pub struct FriendsDaemonSuspendSessionService;

impl IpcService for FriendsDaemonSuspendSessionService {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::ok(vec![])
    }
}

/// `bcat:u` / `bcat:a` / `bcat:m` / `bcat:s` (`IServiceCreator`).
#[derive(Default)]
pub struct BcatServiceCreator {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for BcatServiceCreator {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateBcatService(u64 pid) -> object<IBcatService>
            0 => {
                self.pending.push(Box::new(BcatService::default()));
                ServiceReply::ok(vec![])
            }
            // CreateDeliveryCacheStorageService(1) / WithApplicationId(2)
            1 | 2 => {
                self.pending
                    .push(Box::new(BcatDeliveryCacheStorageService::default()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::bcat::detail::ipc::IBcatService`.
#[derive(Default)]
pub struct BcatService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for BcatService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // RequestSyncDeliveryCache(10100) /
            // RequestSyncDeliveryCacheWithDirectoryName(10101) -> object<IDeliveryCacheProgressService>
            10100 | 10101 => {
                self.pending
                    .push(Box::new(BcatDeliveryCacheProgressService::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::bcat::detail::ipc::IDeliveryCacheProgressService`.
pub struct BcatDeliveryCacheProgressService {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl BcatDeliveryCacheProgressService {
    fn new() -> Self {
        let event = ServiceEvent::new();
        event.signal();
        Self {
            event,
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for BcatDeliveryCacheProgressService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetEvent() -> handle<copy>
            0 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            // GetImpl() -> buffer<DeliveryCacheProgressImpl, 0x200> (State = Done(9), Result = 0)
            1 => {
                let mut progress = vec![0u8; 0x200];
                progress[0..4].copy_from_slice(&9u32.to_le_bytes());
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = progress;
                reply
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nn::bcat::detail::ipc::IDeliveryCacheStorageService`.
#[derive(Default)]
pub struct BcatDeliveryCacheStorageService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for BcatDeliveryCacheStorageService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateFileService() -> object<IDeliveryCacheFileService>
            0 => {
                self.pending.push(Box::new(BcatDeliveryCacheFileService));
                ServiceReply::ok(vec![])
            }
            // CreateDirectoryService() -> object<IDeliveryCacheDirectoryService>
            1 => {
                self.pending
                    .push(Box::new(BcatDeliveryCacheDirectoryService));
                ServiceReply::ok(vec![])
            }
            // EnumerateDeliveryCacheDirectory() -> (i32 count=0, buffer<out>)
            10 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::bcat::detail::ipc::IDeliveryCacheFileService` (empty offline cache).
pub struct BcatDeliveryCacheFileService;

impl IpcService for BcatDeliveryCacheFileService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => ServiceReply::err(bcat_rc::TARGET_NOT_FOUND),
            1 | 2 => ServiceReply::ok(0i64.to_le_bytes().to_vec()),
            3 => ServiceReply::ok(vec![0u8; 16]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `nn::bcat::detail::ipc::IDeliveryCacheDirectoryService` (empty offline cache).
pub struct BcatDeliveryCacheDirectoryService;

impl IpcService for BcatDeliveryCacheDirectoryService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => ServiceReply::err(bcat_rc::TARGET_NOT_FOUND),
            1 | 2 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `psc:m` / `psc:c` / `psc:l` power-state-control service (`IPmService`).
#[derive(Default)]
pub struct PscService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for PscService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetPmModule() -> object<IPmModule>
            0 => {
                self.pending.push(Box::new(PscPmModule::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::psc::sf::IPmModule`.
pub struct PscPmModule {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl PscPmModule {
    fn new() -> Self {
        Self {
            event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for PscPmModule {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Initialize(u32 module_id, buffer<deps>) -> handle<copy>
            0 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            // GetRequest() -> (u32 state=0, u32 flags=0)
            1 => ServiceReply::ok(vec![0u8; 8]),
            // Acknowledge(2) / Finalize(3) / AcknowledgeEx(4)
            2..=4 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `ovln:rcv` overlay notification receiver creator (`IReceiverService`).
#[derive(Default)]
pub struct OvlnService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for OvlnService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenReceiver() -> object<IReceiver>
            0 => {
                self.pending.push(Box::new(OvlnReceiver::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::ovln::IReceiver`.
pub struct OvlnReceiver {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl OvlnReceiver {
    fn new() -> Self {
        Self {
            event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for OvlnReceiver {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // AddSource(0) / RemoveSource(1)
            0 | 1 => ServiceReply::ok(vec![]),
            // GetReceiveEvent(2) -> handle<copy>
            2 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `ngc:u` profanity filter service (`nn::ngc::detail::INgcService`).
/// Mirrors C# `Ryujinx.Horizon.Services.Ngc.Ngc.Ipc.Service`.
#[derive(Default)]
pub struct NgcService;

impl IpcService for NgcService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetContentVersion() -> u32
            0 => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // Check(in text, u32 regionMask, ProfanityFilterOption) -> u32 checkMask (0 = clean)
            1 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // Mask(out filteredText, in text, u32 regionMask, ProfanityFilterOption) -> i32 maskedCount
            2 => {
                let text = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                let out_len = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
                let copy_len = text.len().min(out_len);
                let mut filtered = vec![0u8; out_len];
                filtered[..copy_len].copy_from_slice(&text[..copy_len]);
                ServiceReply {
                    recv_data: filtered,
                    ..ServiceReply::ok(0i32.to_le_bytes().to_vec())
                }
            }
            // Reload() -> Result::Success
            3 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `ngct` profanity filter test service (`nn::ngc::t::detail::IService`).
#[derive(Default)]
pub struct NgctService;

impl IpcService for NgctService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Match(in text) -> bool (0 = clean)
            0 => ServiceReply::ok(vec![0u8]),
            // Filter(out filteredText, in text)
            1 => {
                let text = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                let out_len = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
                let copy_len = text.len().min(out_len);
                let mut filtered = vec![0u8; out_len];
                filtered[..copy_len].copy_from_slice(&text[..copy_len]);
                ServiceReply {
                    recv_data: filtered,
                    ..ServiceReply::ok(vec![])
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// Computes Switch Mii `StoreData` CRC-16/XMODEM (`poly = 0x1021`, `init = 0x0000`).
fn mii_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Packs an 88-byte Horizon `CharInfo` into a valid 68-byte `StoreData` with
/// Switch `CoreData` + `CreateId` + device/data CRC-16 checksums so
/// `nn::mii::StoreData::IsValid()` succeeds.
fn pack_mii_store_data(char_info: &[u8; MII_CHAR_INFO_SIZE]) -> [u8; MII_STORE_DATA_SIZE] {
    let mut out = [0u8; MII_STORE_DATA_SIZE];
    out[0x00..0x14].copy_from_slice(&char_info[0x10..0x24]);
    out[0x14] = char_info[0x26];
    out[0x15] = char_info[0x27];
    out[0x16] = char_info[0x28];
    out[0x17] = char_info[0x29];
    out[0x18] = char_info[0x2A];
    out[0x19] = char_info[0x2C];
    out[0x1A] = char_info[0x2F];
    out[0x1B..0x30].copy_from_slice(&char_info[0x33..0x48]);
    out[0x30..0x40].copy_from_slice(&char_info[0x00..0x10]);
    let data_crc = mii_crc16(&out[0x00..0x40]);
    out[0x40..0x42].copy_from_slice(&data_crc.to_be_bytes());
    let mut dev_buf = [0u8; 0x42 + 16];
    dev_buf[..0x42].copy_from_slice(&out[..0x42]);
    dev_buf[0x42..0x4A].copy_from_slice(b"RyuMiiNx");
    let dev_crc = mii_crc16(&dev_buf);
    out[0x42..0x44].copy_from_slice(&dev_crc.to_be_bytes());
    out
}

/// Unpacks a 68-byte Horizon `StoreData` back into an 88-byte `CharInfo`.
fn unpack_mii_store_data(store: &[u8; MII_STORE_DATA_SIZE]) -> [u8; MII_CHAR_INFO_SIZE] {
    let mut out = [0u8; MII_CHAR_INFO_SIZE];
    out[0x00..0x10].copy_from_slice(&store[0x30..0x40]);
    out[0x10..0x24].copy_from_slice(&store[0x00..0x14]);
    out[0x26] = store[0x14];
    out[0x27] = store[0x15];
    out[0x28] = store[0x16];
    out[0x29] = if store[0x17] == 0 { 64 } else { store[0x17] };
    out[0x2A] = if store[0x18] == 0 { 64 } else { store[0x18] };
    out[0x2C] = store[0x19];
    out[0x2F] = store[0x1A];
    out[0x33..0x48].copy_from_slice(&store[0x1B..0x30]);
    out
}

/// `nfc:user` (`nn::nfc::detail::IUserManager`): distinct from `nfp:user`, using
/// Horizon NFC command IDs `400..=412` on its vended `IUser` interface.
pub struct NfcUserManager {
    amiibo: SharedAmiiboBridge,
    pending: Vec<Box<dyn IpcService>>,
}

impl NfcUserManager {
    /// Creates an `nfc:user` manager backed by the shared [`SharedAmiiboBridge`].
    #[must_use]
    pub const fn new(amiibo: SharedAmiiboBridge) -> Self {
        Self {
            amiibo,
            pending: Vec::new(),
        }
    }
}

impl IpcService for NfcUserManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => {
                self.pending
                    .push(Box::new(NfcUserInterface::new(Arc::clone(&self.amiibo))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::nfc::detail::IUser`: raw NFC polling interface (cmds `0..3` legacy & `400..=412` FW 4+).
struct NfcUserInterface {
    amiibo: SharedAmiiboBridge,
    initialized: bool,
    availability_event: ServiceEvent,
    activate_event: ServiceEvent,
    deactivate_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl NfcUserInterface {
    fn new(amiibo: SharedAmiiboBridge) -> Self {
        Self {
            amiibo,
            initialized: false,
            availability_event: ServiceEvent::new(),
            activate_event: ServiceEvent::new(),
            deactivate_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for NfcUserInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 | 400 => {
                self.initialized = true;
                ServiceReply::ok(vec![])
            }
            1 | 401 => {
                self.initialized = false;
                ServiceReply::ok(vec![])
            }
            2 | 402 => ServiceReply::ok(u32::from(self.initialized).to_le_bytes().to_vec()),
            3 | 403 => ServiceReply::ok(vec![1]),
            404 => ServiceReply {
                recv_data: 1u64.to_le_bytes().to_vec(),
                ..ServiceReply::ok(1i32.to_le_bytes().to_vec())
            },
            405 => {
                let state: u32 = if self.amiibo.lock().active_tag().is_some() {
                    2
                } else {
                    0
                };
                ServiceReply::ok(state.to_le_bytes().to_vec())
            }
            406 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            407 => {
                self.pending_events.push(self.availability_event.clone());
                ServiceReply::ok(vec![])
            }
            408 => {
                if self.amiibo.lock().active_tag().is_some() {
                    self.activate_event.signal();
                }
                ServiceReply::ok(vec![])
            }
            409 => ServiceReply::ok(vec![]),
            410 => {
                let out = self
                    .amiibo
                    .lock()
                    .active_tag()
                    .map_or_else(|| vec![0u8; 0x58], |t| t.encode_tag_info().to_vec());
                ServiceReply {
                    recv_data: out,
                    ..ServiceReply::ok(vec![])
                }
            }
            411 => {
                self.amiibo
                    .lock()
                    .register_activate_event(self.activate_event.clone());
                self.pending_events.push(self.activate_event.clone());
                ServiceReply::ok(vec![])
            }
            412 => {
                self.amiibo
                    .lock()
                    .register_deactivate_event(self.deactivate_event.clone());
                self.pending_events.push(self.deactivate_event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `mnpp:app` (FW 14.0.0+ Nintendo EPD telemetry/diagnostics service).
#[derive(Default)]
pub struct MnppService;

impl IpcService for MnppService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0..=10 | 100..=110 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `grc:c` / `grc:d` (`IGameRecordingService` — video capture control).
#[derive(Default)]
pub struct GrcService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for GrcService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            1..=3 => {
                self.pending.push(Box::<GrcRecorderSession>::default());
                ServiceReply::ok(vec![])
            }
            0 | 4..=20 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Sub-session vended by `grc:c` / `grc:d`.
#[derive(Default)]
struct GrcRecorderSession;

impl IpcService for GrcRecorderSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0..=30 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `pdm:qry` (`IQueryService` — play-data history queries).
#[derive(Default)]
pub struct PdmQueryService;

impl IpcService for PdmQueryService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0..=20 => ServiceReply::ok(vec![0u8; 8]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `miiimg` (`IImageDatabaseService` — Mii portrait image database).
#[derive(Default)]
pub struct MiiImageService;

impl IpcService for MiiImageService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 | 11 => ServiceReply::ok(vec![1]),
            1 | 10 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            12 => ServiceReply::ok(vec![0]),
            13 | 14 => ServiceReply::err(mii_rc::NOT_FOUND),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `npns:u` / `npns:s` (`INpnsUser` / `INpnsSystem` — push notification client).
#[derive(Default)]
pub struct NpnsService {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for NpnsService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            1..=4 | 7 | 11..=15 | 21 | 23 | 25 => ServiceReply::ok(vec![]),
            5 | 6 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Minimal compliant stub service for secondary FW system ports (`jit:u`,
/// `audctl`, `audrec:u`, `fgm*`, `bpc`, `clkrst`, `srepo:u`, `ns:*` secondary, etc.).
#[derive(Default)]
pub struct AuxiliarySystemService;

impl IpcService for AuxiliarySystemService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0..=64 => ServiceReply::ok(vec![0u8; 8]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `ntc` network time client result codes (Horizon `Timesrv` module 116).
pub mod ntc_rc {
    use crate::services::result;

    /// Network time is unavailable (`TimeResult.NetworkTimeNotAvailable`, module 116 desc 1000).
    pub const NETWORK_TIME_NOT_AVAILABLE: u32 = result(116, 1000);
    /// Network time availability task was canceled (`TimeResult.NetworkTimeTaskCanceled`, module 116 desc 1003).
    pub const NETWORK_TIME_TASK_CANCELED: u32 = result(116, 1003);
}

/// `ntc` root static service (`nn::ntc::detail::service::IStaticService`).
///
/// Mirrors C# `Ryujinx.Horizon.Services.Nim.Ntc.Ipc.StaticService`.
#[derive(Default)]
pub struct NtcStaticService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for NtcStaticService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenEnsureNetworkClockAvailabilityService(u64) -> object<IEnsureNetworkClockAvailabilityService>
            0 => {
                self.pending
                    .push(Box::new(EnsureNetworkClockAvailabilityService::default()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService`.
///
/// Mirrors C# `Ryujinx.Horizon.Services.Nim.Ntc.Ipc.EnsureNetworkClockAvailabilityService`:
/// exposes a manual-clear completion event, completes `StartTask` immediately
/// (matching the online host clock path), and tracks `Cancel` via
/// `TimeResult.NetworkTimeTaskCanceled`.
#[derive(Default)]
pub struct EnsureNetworkClockAvailabilityService {
    finish_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    task_result: u32,
}

impl IpcService for EnsureNetworkClockAvailabilityService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // StartTask()
            0 => {
                self.finish_event.signal();
                ServiceReply::ok(vec![])
            }
            // GetFinishNotificationEvent() -> handle<copy>
            1 => {
                self.pending_events.push(self.finish_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetResult()
            2 => {
                if self.task_result == 0 {
                    ServiceReply::ok(vec![])
                } else {
                    ServiceReply::err(self.task_result)
                }
            }
            // Cancel()
            3 => {
                self.finish_event.signal();
                self.task_result = ntc_rc::NETWORK_TIME_TASK_CANCELED;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    fn call(svc: &mut dyn IpcService, cmd: u32, input: &[u8]) -> ServiceReply {
        let req = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: cmd,
            input,
            request: &req,
        })
    }

    #[test]
    fn mii_ro_nfp_and_olsc_commands_work() {
        let mut mii_root = MiiStaticService::default();
        assert_eq!(call(&mut mii_root, 0, &0u32.to_le_bytes()).result, 0);
        let mut mii = mii_root.take_pending_objects().pop().unwrap();
        let count = call(mii.as_mut(), 2, &[]);
        assert_eq!(
            u32::from_le_bytes(count.output[0..4].try_into().unwrap()),
            1
        );
        let built = call(mii.as_mut(), 7, &3u32.to_le_bytes());
        assert_eq!(built.output.len(), MII_CHAR_INFO_SIZE);

        let mut ro = RoInterface::default();
        assert_eq!(call(&mut ro, 4, &[]).result, 0);
        let mut load_in = vec![0u8; 40];
        load_in[8..16].copy_from_slice(&0x8000_0000_u64.to_le_bytes());
        let loaded = call(&mut ro, 0, &load_in);
        assert_eq!(
            u64::from_le_bytes(loaded.output[0..8].try_into().unwrap()),
            0x8000_0000
        );

        let mut nfp_root = NfpManager::default();
        assert_eq!(call(&mut nfp_root, 0, &[]).result, 0);
        let mut nfp = nfp_root.take_pending_objects().pop().unwrap();
        assert_eq!(call(nfp.as_mut(), 0, &[]).result, 0);
        assert_eq!(
            u32::from_le_bytes(call(nfp.as_mut(), 19, &[]).output[0..4].try_into().unwrap()),
            1
        );

        let mut olsc = OlscService::default();
        assert_eq!(call(&mut olsc, 0, &[]).result, 0);
        let mut set_in = vec![0u8; 17];
        set_in[0..16].copy_from_slice(&42u128.to_le_bytes());
        set_in[16] = 1;
        assert_eq!(call(&mut olsc, 14, &set_in).result, 0);
        let got = call(&mut olsc, 13, &42u128.to_le_bytes());
        assert_eq!(got.output, vec![1]);
    }

    #[test]
    fn mii_append_update_latest_and_special_mii_rejection() {
        let mut root = MiiStaticService::default();
        assert_eq!(call(&mut root, 0, &0u32.to_le_bytes()).result, 0);
        let mut mii = root.take_pending_objects().pop().unwrap();

        // UpdateLatest returns updated CharInfo when Height differs, NotUpdated when identical.
        let mut old = MiiDatabaseService::build_default_char_info(0);
        let mut req_same = old.to_vec();
        req_same.extend_from_slice(&1u32.to_le_bytes()); // SourceFlag::Database
        assert_eq!(call(mii.as_mut(), 5, &req_same).result, mii_rc::NOT_UPDATED);

        old[0x29] = 50; // modify Height
        let mut req_diff = old.to_vec();
        req_diff.extend_from_slice(&1u32.to_le_bytes());
        let updated = call(mii.as_mut(), 5, &req_diff);
        assert_eq!(updated.result, 0);
        assert_eq!(updated.output[0x29], 64); // restored stored Height
        assert_eq!(updated.output[0x28], 0); // valid Gender::Male

        // Append(26) adds a regular CharInfo with a newly generated unique CreateId.
        let regular = MiiDatabaseService::build_default_char_info(1);
        assert_eq!(call(mii.as_mut(), 26, &regular).result, 0);
        let count = u32::from_le_bytes(call(mii.as_mut(), 2, &[]).output[0..4].try_into().unwrap());
        assert_eq!(count, 2);
        let list_elem = call(mii.as_mut(), 3, &[]);
        assert_eq!(list_elem.recv_data.len(), 2 * MII_CHAR_INFO_ELEMENT_SIZE);
        let list = call(mii.as_mut(), 4, &[]);
        assert_eq!(list.recv_data.len(), 2 * MII_CHAR_INFO_SIZE);
        assert_ne!(
            &list.recv_data[MII_CHAR_INFO_SIZE..MII_CHAR_INFO_SIZE + 16],
            &regular[0..16]
        );
        // SourceFlag::Default returns all 6 built-in Miis and rejects index >= 6.
        let def_count = u32::from_le_bytes(
            call(mii.as_mut(), 2, &2u32.to_le_bytes()).output[0..4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(def_count, 6);
        assert_eq!(
            call(mii.as_mut(), 7, &6u32.to_le_bytes()).result,
            mii_rc::INVALID_ARGUMENT
        );
        for i in 0..6u32 {
            let built = call(mii.as_mut(), 7, &i.to_le_bytes());
            assert_eq!(built.result, 0);
            let arr: [u8; MII_CHAR_INFO_SIZE] = built.output.try_into().unwrap();
            assert!(MiiDatabaseService::validate_char_info(&arr));
            assert!((3..=18).contains(&arr[0x41])); // valid EyebrowY
        }

        // Append(26) rejects special Mii (Type == 1).
        let mut special = MiiDatabaseService::build_default_char_info(2);
        special[0x2B] = 1;
        assert_eq!(
            call(mii.as_mut(), 26, &special).result,
            mii_rc::INVALID_OPERATION_ON_SPECIAL_MII
        );
    }

    #[test]
    fn notification_services_match_canary_contract() {
        let mut notif_a = NotificationServicesForApplication;
        let list = call(&mut notif_a, 520, &[]);
        assert_eq!(list.result, 0);
        assert_eq!(i32::from_le_bytes(list.output[0..4].try_into().unwrap()), 0);
        assert_eq!(call(&mut notif_a, 1000, &[0u8; 8]).result, 0);

        let mut notif_s = NotificationServices::default();
        for cmd in [1000u32, 1040] {
            assert_eq!(call(&mut notif_s, cmd, &[]).result, 0);
            let mut accessor = notif_s.take_pending_objects().pop().expect("accessor");
            assert_eq!(call(accessor.as_mut(), 0, &[]).result, 0);
            let events = accessor.take_pending_events();
            assert_eq!(events.len(), 1);
            assert!(!events[0].is_signaled());
        }
    }

    #[test]
    fn usb_hs_vends_waitable_interface_events() {
        let mut usb = UsbHsService::default();
        assert_eq!(call(&mut usb, 0, &[]).result, 0);
        assert_eq!(call(&mut usb, 4, &[]).result, 0);
        assert_eq!(usb.take_pending_events().len(), 1);
        assert_eq!(call(&mut usb, 6, &[]).result, 0);
        assert_eq!(usb.take_pending_events().len(), 1);
        assert_eq!(call(&mut usb, 7, &[]).result, 0);
    }

    #[test]
    fn friends_bcat_psc_and_ovln_vend_real_subobjects_and_events() {
        // friend:u -> IFriendService + INotificationService + IDaemonSuspendSessionService
        let mut friend_creator = FriendsServiceCreator::default();
        assert_eq!(call(&mut friend_creator, 0, &[]).result, 0);
        let mut fs = friend_creator
            .take_pending_objects()
            .pop()
            .expect("IFriendService");
        assert_eq!(call(fs.as_mut(), 0, &[]).result, 0);
        let evs = fs.take_pending_events();
        assert_eq!(evs.len(), 1);
        assert!(evs[0].is_signaled());
        // Invalid null UID rejected, valid UID succeeds with 0 friends.
        assert_eq!(
            call(fs.as_mut(), 10101, &[0u8; 16]).result,
            friend_rc::INVALID_ARGUMENT
        );
        let uid = 0x1111_1111_1111_1111_1111_1111_1111_1111_u128.to_le_bytes();
        let list = call(fs.as_mut(), 10101, &uid);
        assert_eq!(list.result, 0);
        assert_eq!(i32::from_le_bytes(list.output[0..4].try_into().unwrap()), 0);
        assert_eq!(call(fs.as_mut(), 10120, &uid).output, vec![1]);

        assert_eq!(
            call(&mut friend_creator, 1, &[0u8; 16]).result,
            friend_rc::INVALID_ARGUMENT
        );
        assert_eq!(call(&mut friend_creator, 1, &uid).result, 0);
        let mut notif = friend_creator
            .take_pending_objects()
            .pop()
            .expect("INotificationService");
        assert_eq!(call(notif.as_mut(), 0, &[]).result, 0);
        assert_eq!(notif.take_pending_events().len(), 1);
        assert_eq!(
            call(notif.as_mut(), 2, &[]).result,
            friend_rc::NOTIFICATION_QUEUE_EMPTY
        );

        // bcat:u -> IBcatService -> IDeliveryCacheProgressService(Done=9)
        let mut bcat_creator = BcatServiceCreator::default();
        assert_eq!(call(&mut bcat_creator, 0, &[]).result, 0);
        let mut bcat = bcat_creator
            .take_pending_objects()
            .pop()
            .expect("IBcatService");
        assert_eq!(call(bcat.as_mut(), 10100, &[]).result, 0);
        let mut prog = bcat.take_pending_objects().pop().expect("progress");
        assert_eq!(call(prog.as_mut(), 0, &[]).result, 0);
        assert!(prog.take_pending_events()[0].is_signaled());
        let impl_reply = call(prog.as_mut(), 1, &[]);
        assert_eq!(impl_reply.recv_data.len(), 0x200);
        assert_eq!(
            u32::from_le_bytes(impl_reply.recv_data[0..4].try_into().unwrap()),
            9
        );

        // psc:m -> IPmModule -> waitable event
        let mut psc = PscService::default();
        assert_eq!(call(&mut psc, 0, &[]).result, 0);
        let mut pm = psc.take_pending_objects().pop().expect("IPmModule");
        assert_eq!(call(pm.as_mut(), 0, &[]).result, 0);
        assert_eq!(pm.take_pending_events().len(), 1);

        // ovln:rcv -> IReceiver -> waitable event
        let mut ovln = OvlnService::default();
        assert_eq!(call(&mut ovln, 0, &[]).result, 0);
        let mut rcv = ovln.take_pending_objects().pop().expect("IReceiver");
        assert_eq!(call(rcv.as_mut(), 2, &[]).result, 0);
        assert_eq!(rcv.take_pending_events().len(), 1);

        // ngc:u / ngct -> profanity filter services
        let mut ngc = NgcService;
        assert_eq!(
            u32::from_le_bytes(call(&mut ngc, 0, &[]).output[0..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(call(&mut ngc, 1, &[]).output[0..4].try_into().unwrap()),
            0
        );
        assert_eq!(call(&mut ngc, 3, &[]).result, 0);
        let mut ngct = NgctService;
        assert_eq!(call(&mut ngct, 0, &[]).output, vec![0]);

        // ntc -> IEnsureNetworkClockAvailabilityService
        let mut ntc = NtcStaticService::default();
        assert_eq!(call(&mut ntc, 0, &0u64.to_le_bytes()).result, 0);
        let mut ensure = ntc
            .take_pending_objects()
            .pop()
            .expect("IEnsureNetworkClockAvailabilityService");
        assert_eq!(call(ensure.as_mut(), 1, &[]).result, 0);
        let evs = ensure.take_pending_events();
        assert_eq!(evs.len(), 1);
        assert!(!evs[0].is_signaled());
        assert_eq!(call(ensure.as_mut(), 0, &[]).result, 0);
        assert!(evs[0].is_signaled());
        assert_eq!(call(ensure.as_mut(), 2, &[]).result, 0);
        assert_eq!(call(ensure.as_mut(), 3, &[]).result, 0);
        assert_eq!(
            call(ensure.as_mut(), 2, &[]).result,
            ntc_rc::NETWORK_TIME_TASK_CANCELED
        );
    }
}
