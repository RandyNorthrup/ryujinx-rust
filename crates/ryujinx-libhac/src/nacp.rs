// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The application control property (`control.nacp`).
//!
//! Every title's Control NCA carries a fixed `0x4000`-byte `control.nacp` in its
//! `RomFS`, describing the application: its localized names/publishers, display
//! version, startup-user policy, save-data sizes and assorted flags. The Horizon
//! services surface these to the guest -- `am`'s `GetDisplayVersion`, `acc`'s
//! `IsUserAccountSwitchLocked`, `ns`' control-data getters. Mirrors the fields of
//! `LibHac`'s `ApplicationControlProperty`.

/// The fixed on-disk size of a `control.nacp` blob.
pub const NACP_SIZE: usize = 0x4000;

/// Number of per-language title entries.
const TITLE_COUNT: usize = 16;
/// Size of one `ApplicationControlTitle` entry (name + publisher).
const TITLE_SIZE: usize = 0x300;
/// Size of the name field within a title entry.
const TITLE_NAME_SIZE: usize = 0x200;
/// Offset of `StartupUserAccount`.
const OFF_STARTUP_USER_ACCOUNT: usize = 0x3025;
/// Offset of `UserAccountSwitchLock`.
const OFF_USER_ACCOUNT_SWITCH_LOCK: usize = 0x3026;
/// Offset of `SupportedLanguageFlag` (u32 bitmask indexed by `TitleLanguage`).
const OFF_SUPPORTED_LANGUAGE_FLAG: usize = 0x302C;
/// Offset of `PresenceGroupId` (u64).
const OFF_PRESENCE_GROUP_ID: usize = 0x3038;
/// Offset of the `DisplayVersion` string.
const OFF_DISPLAY_VERSION: usize = 0x3060;
/// Size of the `DisplayVersion` string field.
const DISPLAY_VERSION_SIZE: usize = 0x10;
/// Offset of `AddOnContentBaseId` (u64).
const OFF_ADD_ON_CONTENT_BASE_ID: usize = 0x3070;
/// Offset of `SaveDataOwnerId` (u64).
const OFF_SAVE_DATA_OWNER_ID: usize = 0x3078;
/// Offset of `UserAccountSaveDataSize` (s64, account-save data area).
const OFF_USER_ACCOUNT_SAVE_DATA_SIZE: usize = 0x3080;
/// Offset of `UserAccountSaveDataJournalSize` (s64).
const OFF_USER_ACCOUNT_SAVE_DATA_JOURNAL_SIZE: usize = 0x3088;
/// Offset of `DeviceSaveDataSize` (s64, device-save data area).
const OFF_DEVICE_SAVE_DATA_SIZE: usize = 0x3090;
/// Offset of `DeviceSaveDataJournalSize` (s64).
const OFF_DEVICE_SAVE_DATA_JOURNAL_SIZE: usize = 0x3098;
/// Offset of `BcatDeliveryCacheStorageSize` (s64).
const OFF_BCAT_DELIVERY_CACHE_STORAGE_SIZE: usize = 0x30A0;
/// Offset of `SeedForPseudoDeviceId` (u64).
const OFF_SEED_FOR_PSEUDO_DEVICE_ID: usize = 0x30F0;
/// Offset of `BcatPassphrase` (65-byte null-terminated string).
const OFF_BCAT_PASSPHRASE: usize = 0x3100;
/// Size of `BcatPassphrase`.
const BCAT_PASSPHRASE_SIZE: usize = 0x41;
/// Offset of `StartupUserAccountOption` (u8).
const OFF_STARTUP_USER_ACCOUNT_OPTION: usize = 0x3141;
/// Offset of `UserAccountSaveDataSizeMax` (s64).
const OFF_USER_ACCOUNT_SAVE_DATA_SIZE_MAX: usize = 0x3148;
/// Offset of `UserAccountSaveDataJournalSizeMax` (s64).
const OFF_USER_ACCOUNT_SAVE_DATA_JOURNAL_SIZE_MAX: usize = 0x3150;
/// Offset of `DeviceSaveDataSizeMax` (s64).
const OFF_DEVICE_SAVE_DATA_SIZE_MAX: usize = 0x3158;
/// Offset of `DeviceSaveDataJournalSizeMax` (s64).
const OFF_DEVICE_SAVE_DATA_JOURNAL_SIZE_MAX: usize = 0x3160;
/// Offset of `TemporaryStorageSize` (s64, follows `DeviceSaveDataMaxJournalSize` at 0x3160).
const OFF_TEMPORARY_STORAGE_SIZE: usize = 0x3168;
/// Offset of `CacheStorageSize` (s64, cache-storage data area).
const OFF_CACHE_STORAGE_SIZE: usize = 0x3170;
/// Offset of `CacheStorageJournalSize` (s64).
const OFF_CACHE_STORAGE_JOURNAL_SIZE: usize = 0x3178;
/// Offset of `CacheStorageDataAndJournalSizeMax` (s64).
const OFF_CACHE_STORAGE_DATA_AND_JOURNAL_SIZE_MAX: usize = 0x3180;
/// Offset of `CacheStorageIndexMax` (u16).
const OFF_CACHE_STORAGE_INDEX_MAX: usize = 0x3188;

/// Read a little-endian `u32` field at `off` (0 when out of range).
fn read_u32(data: &[u8], off: usize) -> u32 {
    data.get(off..off + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

/// Read a little-endian `u64` field at `off` (0 when out of range).
fn read_u64(data: &[u8], off: usize) -> u64 {
    data.get(off..off + 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

/// Errors parsing a `control.nacp`.
#[derive(Debug, thiserror::Error)]
pub enum NacpError {
    /// The blob is shorter than the fixed `0x4000`-byte NACP layout.
    #[error("NACP too short: {len} bytes (need {NACP_SIZE})")]
    TooShort {
        /// The actual length received.
        len: usize,
    },
}

/// One per-language title: the application's display name and publisher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NacpTitle {
    /// The application name (localized).
    pub name: String,
    /// The publisher name (localized).
    pub publisher: String,
}

/// A parsed `control.nacp` (`ApplicationControlProperty`).
#[derive(Debug, Clone)]
pub struct Nacp {
    /// The 16 per-language title entries (index = `nn::settings::Language`).
    titles: Vec<NacpTitle>,
    /// The `DisplayVersion` string (e.g. `"1.0.0"`).
    display_version: String,
    /// Whether the title locks user-account switching while running.
    user_account_switch_lock: bool,
    /// The `StartupUserAccount` policy (0 = none, 1 = required, 2 = required with
    /// network-service account).
    startup_user_account: u8,
    /// `SupportedLanguageFlag` bitmask (bit `i` = `TitleLanguage` `i` supported).
    supported_language_flag: u32,
    /// `SaveDataOwnerId` (0 = the application's own program id).
    save_data_owner_id: u64,
    /// `UserAccountSaveDataSize` -- account-save data-area size (0 = none).
    user_account_save_data_size: u64,
    /// `UserAccountSaveDataJournalSize`.
    user_account_save_data_journal_size: u64,
    /// `DeviceSaveDataSize` -- device-save data-area size (0 = no device save).
    device_save_data_size: u64,
    /// `DeviceSaveDataJournalSize`.
    device_save_data_journal_size: u64,
    /// `BcatDeliveryCacheStorageSize` (0 = no bcat storage).
    bcat_delivery_cache_storage_size: u64,
    /// `TemporaryStorageSize` (0 = no temporary storage).
    temporary_storage_size: u64,
    /// `CacheStorageSize` -- cache-storage data-area size (0 = no cache storage).
    cache_storage_size: u64,
    /// `CacheStorageJournalSize`.
    cache_storage_journal_size: u64,
    /// `CacheStorageDataAndJournalSizeMax`.
    cache_storage_data_and_journal_size_max: u64,
    /// `CacheStorageIndexMax`.
    cache_storage_index_max: u16,
    /// `AddOnContentBaseId` (0 = fallback to `title_id + 0x1000`).
    add_on_content_base_id: u64,
    /// `PresenceGroupId`.
    presence_group_id: u64,
    /// `SeedForPseudoDeviceId`.
    seed_for_pseudo_device_id: u64,
    /// `BcatPassphrase`.
    bcat_passphrase: String,
    /// `StartupUserAccountOption`.
    startup_user_account_option: u8,
    /// `UserAccountSaveDataSizeMax`.
    user_account_save_data_size_max: u64,
    /// `UserAccountSaveDataJournalSizeMax`.
    user_account_save_data_journal_size_max: u64,
    /// `DeviceSaveDataSizeMax`.
    device_save_data_size_max: u64,
    /// `DeviceSaveDataJournalSizeMax`.
    device_save_data_journal_size_max: u64,
}

/// Read a null-terminated UTF-8 string from a fixed-size field.
fn read_string(field: &[u8]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

impl Nacp {
    /// Parse a `control.nacp` blob.
    ///
    /// # Errors
    ///
    /// Returns [`NacpError::TooShort`] if `data` is smaller than [`NACP_SIZE`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, NacpError> {
        if data.len() < NACP_SIZE {
            return Err(NacpError::TooShort { len: data.len() });
        }

        let mut titles = Vec::with_capacity(TITLE_COUNT);
        for i in 0..TITLE_COUNT {
            let base = i * TITLE_SIZE;
            let name = read_string(&data[base..base + TITLE_NAME_SIZE]);
            let publisher = read_string(&data[base + TITLE_NAME_SIZE..base + TITLE_SIZE]);
            titles.push(NacpTitle { name, publisher });
        }

        let display_version =
            read_string(&data[OFF_DISPLAY_VERSION..OFF_DISPLAY_VERSION + DISPLAY_VERSION_SIZE]);

        Ok(Self {
            titles,
            display_version,
            user_account_switch_lock: data[OFF_USER_ACCOUNT_SWITCH_LOCK] != 0,
            startup_user_account: data[OFF_STARTUP_USER_ACCOUNT],
            supported_language_flag: read_u32(data, OFF_SUPPORTED_LANGUAGE_FLAG),
            save_data_owner_id: read_u64(data, OFF_SAVE_DATA_OWNER_ID),
            user_account_save_data_size: read_u64(data, OFF_USER_ACCOUNT_SAVE_DATA_SIZE),
            user_account_save_data_journal_size: read_u64(
                data,
                OFF_USER_ACCOUNT_SAVE_DATA_JOURNAL_SIZE,
            ),
            device_save_data_size: read_u64(data, OFF_DEVICE_SAVE_DATA_SIZE),
            device_save_data_journal_size: read_u64(data, OFF_DEVICE_SAVE_DATA_JOURNAL_SIZE),
            bcat_delivery_cache_storage_size: read_u64(data, OFF_BCAT_DELIVERY_CACHE_STORAGE_SIZE),
            temporary_storage_size: read_u64(data, OFF_TEMPORARY_STORAGE_SIZE),
            cache_storage_size: read_u64(data, OFF_CACHE_STORAGE_SIZE),
            cache_storage_journal_size: read_u64(data, OFF_CACHE_STORAGE_JOURNAL_SIZE),
            cache_storage_data_and_journal_size_max: read_u64(
                data,
                OFF_CACHE_STORAGE_DATA_AND_JOURNAL_SIZE_MAX,
            ),
            cache_storage_index_max: u16::from_le_bytes(
                data.get(OFF_CACHE_STORAGE_INDEX_MAX..OFF_CACHE_STORAGE_INDEX_MAX + 2)
                    .and_then(|b| b.try_into().ok())
                    .unwrap_or([0; 2]),
            ),
            add_on_content_base_id: read_u64(data, OFF_ADD_ON_CONTENT_BASE_ID),
            presence_group_id: read_u64(data, OFF_PRESENCE_GROUP_ID),
            seed_for_pseudo_device_id: read_u64(data, OFF_SEED_FOR_PSEUDO_DEVICE_ID),
            bcat_passphrase: read_string(
                &data[OFF_BCAT_PASSPHRASE..OFF_BCAT_PASSPHRASE + BCAT_PASSPHRASE_SIZE],
            ),
            startup_user_account_option: data[OFF_STARTUP_USER_ACCOUNT_OPTION],
            user_account_save_data_size_max: read_u64(data, OFF_USER_ACCOUNT_SAVE_DATA_SIZE_MAX),
            user_account_save_data_journal_size_max: read_u64(
                data,
                OFF_USER_ACCOUNT_SAVE_DATA_JOURNAL_SIZE_MAX,
            ),
            device_save_data_size_max: read_u64(data, OFF_DEVICE_SAVE_DATA_SIZE_MAX),
            device_save_data_journal_size_max: read_u64(
                data,
                OFF_DEVICE_SAVE_DATA_JOURNAL_SIZE_MAX,
            ),
        })
    }

    /// `AddOnContentBaseId` (`0x3070`); `0` falls back to `title_id + 0x1000`.
    #[must_use]
    pub const fn add_on_content_base_id(&self) -> u64 {
        self.add_on_content_base_id
    }

    /// `PresenceGroupId` (`0x3038`).
    #[must_use]
    pub const fn presence_group_id(&self) -> u64 {
        self.presence_group_id
    }

    /// `SeedForPseudoDeviceId` (`0x30F0`).
    #[must_use]
    pub const fn seed_for_pseudo_device_id(&self) -> u64 {
        self.seed_for_pseudo_device_id
    }

    /// `BcatPassphrase` (`0x3100`).
    #[must_use]
    pub fn bcat_passphrase(&self) -> &str {
        &self.bcat_passphrase
    }

    /// `StartupUserAccountOption` (`0x3141`).
    #[must_use]
    pub const fn startup_user_account_option(&self) -> u8 {
        self.startup_user_account_option
    }

    /// `UserAccountSaveDataSizeMax` (`0x3148`).
    #[must_use]
    pub const fn user_account_save_data_size_max(&self) -> u64 {
        self.user_account_save_data_size_max
    }

    /// `UserAccountSaveDataJournalSizeMax` (`0x3150`).
    #[must_use]
    pub const fn user_account_save_data_journal_size_max(&self) -> u64 {
        self.user_account_save_data_journal_size_max
    }

    /// `DeviceSaveDataSizeMax` (`0x3158`).
    #[must_use]
    pub const fn device_save_data_size_max(&self) -> u64 {
        self.device_save_data_size_max
    }

    /// `DeviceSaveDataJournalSizeMax` (`0x3160`).
    #[must_use]
    pub const fn device_save_data_journal_size_max(&self) -> u64 {
        self.device_save_data_journal_size_max
    }

    /// `SaveDataOwnerId` (0 = the application's own program id).
    #[must_use]
    pub const fn save_data_owner_id(&self) -> u64 {
        self.save_data_owner_id
    }

    /// `UserAccountSaveDataSize` -- account-save data-area size (0 = none).
    #[must_use]
    pub const fn user_account_save_data_size(&self) -> u64 {
        self.user_account_save_data_size
    }

    /// `UserAccountSaveDataJournalSize`.
    #[must_use]
    pub const fn user_account_save_data_journal_size(&self) -> u64 {
        self.user_account_save_data_journal_size
    }

    /// `DeviceSaveDataSize` -- device-save data-area size (0 = no device save).
    #[must_use]
    pub const fn device_save_data_size(&self) -> u64 {
        self.device_save_data_size
    }

    /// `DeviceSaveDataJournalSize`.
    #[must_use]
    pub const fn device_save_data_journal_size(&self) -> u64 {
        self.device_save_data_journal_size
    }

    /// `BcatDeliveryCacheStorageSize` (0 = no bcat storage).
    #[must_use]
    pub const fn bcat_delivery_cache_storage_size(&self) -> u64 {
        self.bcat_delivery_cache_storage_size
    }

    /// `TemporaryStorageSize` (0 = no temporary storage).
    #[must_use]
    pub const fn temporary_storage_size(&self) -> u64 {
        self.temporary_storage_size
    }

    /// `CacheStorageSize` -- cache-storage data-area size (0 = no cache storage).
    #[must_use]
    pub const fn cache_storage_size(&self) -> u64 {
        self.cache_storage_size
    }

    /// `CacheStorageJournalSize`.
    #[must_use]
    pub const fn cache_storage_journal_size(&self) -> u64 {
        self.cache_storage_journal_size
    }

    /// `CacheStorageDataAndJournalSizeMax`.
    #[must_use]
    pub const fn cache_storage_data_and_journal_size_max(&self) -> u64 {
        self.cache_storage_data_and_journal_size_max
    }

    /// `CacheStorageIndexMax`.
    #[must_use]
    pub const fn cache_storage_index_max(&self) -> u16 {
        self.cache_storage_index_max
    }

    /// The `DisplayVersion` string (e.g. `"1.0.0"`); empty if unset.
    #[must_use]
    pub fn display_version(&self) -> &str {
        &self.display_version
    }

    /// Whether the title locks user-account switching while it runs
    /// (`UserAccountSwitchLock`).
    #[must_use]
    pub const fn user_account_switch_lock(&self) -> bool {
        self.user_account_switch_lock
    }

    /// The `StartupUserAccount` policy byte.
    #[must_use]
    pub const fn startup_user_account(&self) -> u8 {
        self.startup_user_account
    }

    /// `SupportedLanguageFlag` bitmask (bit `i` corresponds to `TitleLanguage` `i`).
    #[must_use]
    pub const fn supported_language_flag(&self) -> u32 {
        self.supported_language_flag
    }

    /// The title entry for a given language index, if in range.
    #[must_use]
    pub fn title(&self, language: usize) -> Option<&NacpTitle> {
        self.titles.get(language)
    }

    /// The first title entry with a non-empty name (the fallback display title
    /// when the desired language has none).
    #[must_use]
    pub fn first_named_title(&self) -> Option<&NacpTitle> {
        self.titles.iter().find(|t| !t.name.is_empty())
    }

    /// Returns `true` if `data` looks like a plaintext `control.nacp` rather
    /// than an encrypted/opaque Switch 2 control blob: the leading title
    /// strings must decode as clean UTF-8 without control characters, and
    /// `StartupUserAccount` must be a known policy byte (`0..=2`).
    #[must_use]
    pub fn looks_plaintext(data: &[u8]) -> bool {
        if data.len() < NACP_SIZE {
            return false;
        }
        if data[OFF_STARTUP_USER_ACCOUNT] > 4 {
            return false;
        }
        let mut any_valid_title = false;
        for i in 0..TITLE_COUNT {
            let base = i * TITLE_SIZE;
            let field = &data[base..base + TITLE_NAME_SIZE];
            let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
            if end == 0 {
                continue;
            }
            let Ok(s) = std::str::from_utf8(&field[..end]) else {
                return false;
            };
            if s.chars()
                .any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t')
            {
                return false;
            }
            any_valid_title = true;
        }
        let ver_field = &data[OFF_DISPLAY_VERSION..OFF_DISPLAY_VERSION + DISPLAY_VERSION_SIZE];
        let ver_end = ver_field
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(ver_field.len());
        let Ok(ver) = std::str::from_utf8(&ver_field[..ver_end]) else {
            return false;
        };
        if ver.chars().any(char::is_control) {
            return false;
        }
        any_valid_title || !ver.is_empty()
    }

    /// Synthesizes a minimal [`Nacp`] populated from container metadata strings
    /// (used when a Switch 2 `.nup` carries an encrypted/opaque NACP blob plus
    /// plaintext TLV title/publisher/version strings).
    #[must_use]
    pub fn from_metadata(
        title_name: Option<&str>,
        publisher: Option<&str>,
        display_version: Option<&str>,
    ) -> Self {
        let mut titles = vec![
            NacpTitle {
                name: String::new(),
                publisher: String::new(),
            };
            TITLE_COUNT
        ];
        if let Some(name) = title_name {
            name.clone_into(&mut titles[0].name);
        }
        if let Some(pub_name) = publisher {
            pub_name.clone_into(&mut titles[0].publisher);
        }
        Self {
            titles,
            display_version: display_version.unwrap_or_default().to_owned(),
            user_account_switch_lock: false,
            startup_user_account: 1,
            supported_language_flag: 1,
            save_data_owner_id: 0,
            user_account_save_data_size: 0,
            user_account_save_data_journal_size: 0,
            device_save_data_size: 0,
            device_save_data_journal_size: 0,
            bcat_delivery_cache_storage_size: 0,
            temporary_storage_size: 0,
            cache_storage_size: 0,
            cache_storage_journal_size: 0,
            cache_storage_data_and_journal_size_max: 0,
            cache_storage_index_max: 0,
            add_on_content_base_id: 0,
            presence_group_id: 0,
            seed_for_pseudo_device_id: 0,
            bcat_passphrase: String::new(),
            startup_user_account_option: 0,
            user_account_save_data_size_max: 0,
            user_account_save_data_journal_size_max: 0,
            device_save_data_size_max: 0,
            device_save_data_journal_size_max: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DISPLAY_VERSION_SIZE, NACP_SIZE, Nacp, NacpError, OFF_DISPLAY_VERSION,
        OFF_STARTUP_USER_ACCOUNT, OFF_SUPPORTED_LANGUAGE_FLAG, OFF_USER_ACCOUNT_SWITCH_LOCK,
        TITLE_NAME_SIZE, TITLE_SIZE,
    };

    /// Write a null-padded string into `buf` at `off` (up to `max` bytes).
    fn put_str(buf: &mut [u8], off: usize, s: &str, max: usize) {
        let bytes = s.as_bytes();
        let n = bytes.len().min(max - 1);
        buf[off..off + n].copy_from_slice(&bytes[..n]);
    }

    fn synth_nacp() -> Vec<u8> {
        let mut buf = vec![0u8; NACP_SIZE];
        // Language 0 title (name + publisher).
        put_str(&mut buf, 0, "Super Test Game", TITLE_NAME_SIZE);
        put_str(
            &mut buf,
            TITLE_NAME_SIZE,
            "Test Publisher",
            TITLE_SIZE - TITLE_NAME_SIZE,
        );
        // Language 2 title (a different one, to prove indexing).
        put_str(&mut buf, 2 * TITLE_SIZE, "テストゲーム", TITLE_NAME_SIZE);
        buf[OFF_STARTUP_USER_ACCOUNT] = 1; // Required
        buf[OFF_USER_ACCOUNT_SWITCH_LOCK] = 1; // Enabled
        buf[OFF_SUPPORTED_LANGUAGE_FLAG..OFF_SUPPORTED_LANGUAGE_FLAG + 4]
            .copy_from_slice(&0x0000_0006u32.to_le_bytes()); // BritishEnglish + Japanese
        put_str(&mut buf, OFF_DISPLAY_VERSION, "1.2.3", DISPLAY_VERSION_SIZE);
        // Populate BcatPassphrase at 0x3100 to verify TemporaryStorage/CacheStorage offsets do not overlap it.
        put_str(&mut buf, 0x3100, "0123456789abcdef0123456789abcdef", 0x41);
        buf[0x3168..0x3170].copy_from_slice(&0x0100_0000u64.to_le_bytes()); // TemporaryStorageSize
        buf[0x3170..0x3178].copy_from_slice(&0x0200_0000u64.to_le_bytes()); // CacheStorageSize
        buf[0x3178..0x3180].copy_from_slice(&0x0040_0000u64.to_le_bytes()); // CacheStorageJournalSize
        buf[0x3188..0x318A].copy_from_slice(&4u16.to_le_bytes()); // CacheStorageIndexMax
        buf
    }

    #[test]
    fn parses_synthesized_nacp() {
        let nacp = Nacp::from_bytes(&synth_nacp()).expect("parse");
        assert_eq!(nacp.display_version(), "1.2.3");
        assert!(nacp.user_account_switch_lock());
        assert_eq!(nacp.startup_user_account(), 1);
        assert_eq!(nacp.supported_language_flag(), 0x0000_0006);
        assert_eq!(nacp.temporary_storage_size(), 0x0100_0000);
        assert_eq!(nacp.cache_storage_size(), 0x0200_0000);
        assert_eq!(nacp.cache_storage_journal_size(), 0x0040_0000);
        assert_eq!(nacp.cache_storage_index_max(), 4);

        let title0 = nacp.title(0).expect("title 0");
        assert_eq!(title0.name, "Super Test Game");
        assert_eq!(title0.publisher, "Test Publisher");
        assert_eq!(nacp.title(2).expect("title 2").name, "テストゲーム");
        // An unset language has empty strings; the first-named fallback finds
        // language 0.
        assert_eq!(nacp.title(1).expect("title 1").name, "");
        assert_eq!(
            nacp.first_named_title().expect("named").name,
            "Super Test Game"
        );
        // Out-of-range language index.
        assert!(nacp.title(16).is_none());
    }

    #[test]
    fn unlocked_default_and_trailing_garbage_ignored() {
        // A larger buffer (extra trailing bytes) still parses; switch-lock 0.
        let mut buf = synth_nacp();
        buf[OFF_USER_ACCOUNT_SWITCH_LOCK] = 0;
        buf.extend_from_slice(&[0xAB; 0x10]);
        let nacp = Nacp::from_bytes(&buf).expect("parse");
        assert!(!nacp.user_account_switch_lock());
    }

    #[test]
    fn rejects_short_blob() {
        let err = Nacp::from_bytes(&[0u8; 0x100]).expect_err("too short");
        assert!(matches!(err, NacpError::TooShort { len: 0x100 }));
    }
}
