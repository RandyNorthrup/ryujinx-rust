// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Virtual Amiibo & NFC (`nfp:user` / `nfp:sys` / `nfc:user`) tag model,
//! `.bin` NTAG215 parser, built-in virtual Amiibo catalog, persistent app-area
//! storage, and live scan/remove event bridge.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::sf::event::ServiceEvent;

/// Standard Switch Amiibo application area size (`0xD8` = 216 bytes).
pub const AMIIBO_APP_AREA_SIZE: usize = 0xD8;
/// Minimum byte size of a standard NTAG215 retail `.bin` Amiibo dump.
pub const NTAG215_MIN_SIZE: usize = 540;

/// One built-in virtual Amiibo preset selectable without an external `.bin` dump.
#[derive(Debug, Clone, Copy)]
pub struct AmiiboPreset {
    /// Display name shown in the UI.
    pub name: &'static str,
    /// First 8 hex digits of the Amiibo ID (`character_id` + `variant` + `type`).
    pub head_hex: &'static str,
    /// Last 8 hex digits of the Amiibo ID (`model_number` + `series` + `02`).
    pub tail_hex: &'static str,
    /// Series label shown in the UI.
    pub series_name: &'static str,
}

/// Curated virtual Amiibo presets covering top Switch titles (*`TotK`*, *`BotW`*,
/// *Mario Odyssey*, *Splatoon 3*, *Animal Crossing*, *Metroid Dread*, *Smash*).
pub const BUILTIN_AMIIBO_PRESETS: &[AmiiboPreset] = &[
    AmiiboPreset {
        name: "Link (Tears of the Kingdom)",
        head_hex: "01000000",
        tail_hex: "04170902",
        series_name: "Legend of Zelda",
    },
    AmiiboPreset {
        name: "Link (Archer - BotW)",
        head_hex: "01000000",
        tail_hex: "03520902",
        series_name: "Legend of Zelda",
    },
    AmiiboPreset {
        name: "Zelda (Tears of the Kingdom)",
        head_hex: "01010000",
        tail_hex: "04180902",
        series_name: "Legend of Zelda",
    },
    AmiiboPreset {
        name: "Wolf Link (20 Hearts)",
        head_hex: "01030000",
        tail_hex: "024F0902",
        series_name: "Legend of Zelda",
    },
    AmiiboPreset {
        name: "Mario (Wedding - Odyssey)",
        head_hex: "00000000",
        tail_hex: "03740102",
        series_name: "Super Mario",
    },
    AmiiboPreset {
        name: "Peach (Wedding - Odyssey)",
        head_hex: "00020000",
        tail_hex: "03750102",
        series_name: "Super Mario",
    },
    AmiiboPreset {
        name: "Bowser (Wedding - Odyssey)",
        head_hex: "00050000",
        tail_hex: "03760102",
        series_name: "Super Mario",
    },
    AmiiboPreset {
        name: "Inkling Girl (Splatoon)",
        head_hex: "08000000",
        tail_hex: "003E0402",
        series_name: "Splatoon",
    },
    AmiiboPreset {
        name: "Isabelle (Animal Crossing)",
        head_hex: "01810000",
        tail_hex: "00460502",
        series_name: "Animal Crossing",
    },
    AmiiboPreset {
        name: "Samus (Metroid Dread)",
        head_hex: "05C00000",
        tail_hex: "040C1302",
        series_name: "Metroid",
    },
    AmiiboPreset {
        name: "Shulk (Super Smash Bros.)",
        head_hex: "22400000",
        tail_hex: "00250002",
        series_name: "Xenoblade",
    },
    AmiiboPreset {
        name: "Pikachu (Super Smash Bros.)",
        head_hex: "19190000",
        tail_hex: "00090002",
        series_name: "Pokemon",
    },
];

/// Virtual or `.bin`-loaded NTAG215 Amiibo tag with persistent application area.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AmiiboTag {
    /// 7-byte NFC Tag UID (e.g. `[0x04, ...]`).
    pub uid: [u8; 7],
    /// Character identifier (`nn::nfp::ModelInfo::character_id`).
    pub character_id: u16,
    /// Character variant byte.
    pub character_variant: u8,
    /// Figure type (`0 = Figure`, `1 = Card`, `2 = Yarn`).
    pub amiibo_type: u8,
    /// Model number (`nn::nfp::ModelInfo::model_number`).
    pub model_number: u16,
    /// Series identifier (`nn::nfp::ModelInfo::series`).
    pub series: u8,
    /// User-visible nickname stored in `RegisterInfo`.
    pub nickname: String,
    /// Number of times app data has been written/flushed.
    pub write_counter: u16,
    /// Last write date `(year, month, day)`.
    pub last_write_date: (u16, u8, u8),
    /// Owning application area ID (`0` when uninitialized).
    pub app_area_id: u32,
    /// Whether this Amiibo carries initialized game app data.
    pub app_area_initialized: bool,
    /// 216-byte game-specific application area payload.
    pub app_area: Vec<u8>,
}

impl Default for AmiiboTag {
    fn default() -> Self {
        Self::from_preset(&BUILTIN_AMIIBO_PRESETS[0])
    }
}

impl AmiiboTag {
    /// Builds a virtual [`AmiiboTag`] from one of [`BUILTIN_AMIIBO_PRESETS`].
    #[must_use]
    pub fn from_preset(preset: &AmiiboPreset) -> Self {
        Self::from_amiibo_id(preset.head_hex, preset.tail_hex, preset.name).unwrap_or_else(|_| {
            Self {
                uid: [0x04, 0x52, 0x59, 0x55, 0x01, 0x00, 0x01],
                character_id: 0x0100,
                character_variant: 0,
                amiibo_type: 0,
                model_number: 0x0417,
                series: 0x09,
                nickname: preset.name.to_owned(),
                write_counter: 1,
                last_write_date: (2026, 1, 1),
                app_area_id: 0,
                app_area_initialized: false,
                app_area: vec![0u8; AMIIBO_APP_AREA_SIZE],
            }
        })
    }

    /// Parses a standard 16-hex-digit Amiibo ID (`head_hex` + `tail_hex`) into a
    /// virtual [`AmiiboTag`].
    ///
    /// # Errors
    ///
    /// Returns an error string if either hex string is not 8 hex digits.
    pub fn from_amiibo_id(head_hex: &str, tail_hex: &str, nickname: &str) -> Result<Self, String> {
        let head = u32::from_str_radix(head_hex.trim(), 16)
            .map_err(|e| format!("invalid amiibo head hex '{head_hex}': {e}"))?;
        let tail = u32::from_str_radix(tail_hex.trim(), 16)
            .map_err(|e| format!("invalid amiibo tail hex '{tail_hex}': {e}"))?;
        let hb = head.to_be_bytes();
        let tb = tail.to_be_bytes();
        let character_id = u16::from_le_bytes([hb[0], hb[1]]);
        let character_variant = hb[2];
        let amiibo_type = hb[3];
        let model_number = u16::from_be_bytes([tb[0], tb[1]]);
        let series = tb[2];
        // Deterministic valid NTAG215 7-byte UID starting with NXP manufacturer byte 0x04.
        let uid = [0x04, hb[0], hb[1], hb[2], tb[0], tb[1], tb[2]];
        Ok(Self {
            uid,
            character_id,
            character_variant,
            amiibo_type,
            model_number,
            series,
            nickname: nickname.to_owned(),
            write_counter: 1,
            last_write_date: (2026, 1, 1),
            app_area_id: 0,
            app_area_initialized: false,
            app_area: vec![0u8; AMIIBO_APP_AREA_SIZE],
        })
    }

    /// Parses a real retail 540-byte or 572-byte NTAG215 `.bin` Amiibo dump.
    ///
    /// Extracts the 7-byte NFC UID (`0x00..0x03`, `0x04..0x08`) and the
    /// unencrypted 8-byte Amiibo Model ID (`0x54..0x5C`).
    ///
    /// # Errors
    ///
    /// Returns an error if the dump is shorter than `540` bytes.
    pub fn from_bin_bytes(bytes: &[u8], fallback_name: &str) -> Result<Self, String> {
        if bytes.len() < NTAG215_MIN_SIZE {
            return Err(format!(
                "Amiibo .bin dump too short ({} bytes, expected >= {NTAG215_MIN_SIZE})",
                bytes.len()
            ));
        }
        let uid = [
            bytes[0x00],
            bytes[0x01],
            bytes[0x02],
            bytes[0x04],
            bytes[0x05],
            bytes[0x06],
            bytes[0x07],
        ];
        // Unencrypted Amiibo Model ID at pages 21-22 (`0x54..0x5C`).
        let character_id = u16::from_le_bytes([bytes[0x54], bytes[0x55]]);
        let character_variant = bytes[0x56];
        let amiibo_type = bytes[0x57];
        let model_number = u16::from_be_bytes([bytes[0x58], bytes[0x59]]);
        let series = bytes[0x5A];

        Ok(Self {
            uid,
            character_id,
            character_variant,
            amiibo_type,
            model_number,
            series,
            nickname: fallback_name.to_owned(),
            write_counter: 1,
            last_write_date: (2026, 1, 1),
            app_area_id: 0,
            app_area_initialized: false,
            app_area: vec![0u8; AMIIBO_APP_AREA_SIZE],
        })
    }

    /// Loads an Amiibo from either a `.bin` NTAG215 dump or a virtual `.json` file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or parsed.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let fallback_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Amiibo")
            .to_owned();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            let mut tag: Self = serde_json::from_str(&text)
                .map_err(|e| format!("parse {}: {e}", path.display()))?;
            if tag.app_area.len() < AMIIBO_APP_AREA_SIZE {
                tag.app_area.resize(AMIIBO_APP_AREA_SIZE, 0);
            }
            if tag.nickname.is_empty() {
                tag.nickname = fallback_name;
            }
            return Ok(tag);
        }
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bin_bytes(&raw, &fallback_name)
    }

    /// Canonical 16-hex-character Amiibo identifier string (`HEADTAIL`).
    #[must_use]
    pub fn amiibo_id_hex(&self) -> String {
        let cid = self.character_id.to_le_bytes();
        let mdl = self.model_number.to_be_bytes();
        format!(
            "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}02",
            cid[0], cid[1], self.character_variant, self.amiibo_type, mdl[0], mdl[1], self.series
        )
    }

    /// Loads any persisted app area & write counter saved under `amiibo_dir/<id>.json`.
    pub fn load_persisted_state(&mut self, amiibo_dir: &Path) {
        let path = amiibo_dir.join(format!("{}.json", self.amiibo_id_hex()));
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(saved) = serde_json::from_str::<Self>(&text) {
                self.write_counter = saved.write_counter;
                self.last_write_date = saved.last_write_date;
                self.app_area_id = saved.app_area_id;
                self.app_area_initialized = saved.app_area_initialized;
                if !saved.app_area.is_empty() {
                    self.app_area = saved.app_area;
                    self.app_area.resize(AMIIBO_APP_AREA_SIZE, 0);
                }
            }
        }
    }

    /// Persists this Amiibo's app area & metadata to `amiibo_dir/<id>.json`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if directory creation or writing fails.
    pub fn save_persisted_state(&self, amiibo_dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(amiibo_dir)?;
        let path = amiibo_dir.join(format!("{}.json", self.amiibo_id_hex()));
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, json)
    }

    /// Encodes `nn::nfp::TagInfo` (`0x58` bytes).
    #[must_use]
    pub fn encode_tag_info(&self) -> [u8; 0x58] {
        let mut out = [0u8; 0x58];
        out[0..7].copy_from_slice(&self.uid);
        out[0x0A] = 7; // uuid_length
        out[0x20..0x24].copy_from_slice(&1u32.to_le_bytes()); // ISO14443A protocol
        out[0x24..0x28].copy_from_slice(&2u32.to_le_bytes()); // Type2 (NTAG215)
        out
    }

    /// Encodes `nn::nfp::ModelInfo` (`0x40` bytes).
    ///
    /// Note: on Nintendo Switch `nn::nfp::ModelInfo`, `model_number` at offset
    /// `4..6` preserves the raw big-endian Amiibo ID bytes from NTAG215 page 22.
    #[must_use]
    pub fn encode_model_info(&self) -> [u8; 0x40] {
        let mut out = [0u8; 0x40];
        out[0..2].copy_from_slice(&self.character_id.to_le_bytes());
        out[2] = self.character_variant;
        out[3] = self.amiibo_type;
        out[4..6].copy_from_slice(&self.model_number.to_be_bytes());
        out[6] = self.series;
        out
    }

    /// Encodes `nn::nfp::CommonInfo` (`0x40` bytes).
    #[must_use]
    pub fn encode_common_info(&self) -> [u8; 0x40] {
        let mut out = [0u8; 0x40];
        out[0..2].copy_from_slice(&self.last_write_date.0.to_le_bytes());
        out[2] = self.last_write_date.1;
        out[3] = self.last_write_date.2;
        out[4..6].copy_from_slice(&self.write_counter.to_le_bytes());
        out[6] = 0; // version
        #[allow(clippy::cast_possible_truncation)]
        out[8..12].copy_from_slice(&(AMIIBO_APP_AREA_SIZE as u32).to_le_bytes());
        out
    }

    /// Encodes `nn::nfp::RegisterInfo` (`0x100` bytes).
    #[must_use]
    pub fn encode_register_info(&self) -> [u8; 0x100] {
        let mut out = [0u8; 0x100];
        // Valid default Mii owner CharInfo at [0x00..0x58] so `CharInfo::Verify()` passes.
        out[0x00..0x10].copy_from_slice(&[
            0x53, 0x57, 0x49, 0x54, 0x43, 0x48, 0x45, 0x4D, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x02,
        ]);
        for (i, unit) in "SwitchEmu".encode_utf16().enumerate() {
            let off = 0x10 + i * 2;
            out[off..off + 2].copy_from_slice(&unit.to_le_bytes());
        }
        // Valid default Mii owner CharInfo body at [0x26..0x58] matching
        // `nn::mii::CharInfo::Verify()` ranges (`extra.rs:validate_char_info`).
        out[0x26] = 0; // font_region (0..=3)
        out[0x27] = 0; // favorite_color (0..=11)
        out[0x28] = 0; // gender (0..=1)
        out[0x29] = 64; // height (0..=127)
        out[0x2A] = 64; // build (0..=127)
        out[0x2B] = 0; // type (0..=1)
        out[0x2C] = 0; // region_move (0..=3)
        out[0x36] = 4; // eye_scale (0..=7)
        out[0x37] = 3; // eye_aspect (0..=6)
        out[0x38] = 4; // eye_rotate (0..=7)
        out[0x39] = 2; // eye_x (0..=12)
        out[0x3A] = 12; // eye_y (0..=18)
        out[0x3D] = 4; // eyebrow_scale (0..=8)
        out[0x3E] = 3; // eyebrow_aspect (0..=6)
        out[0x3F] = 6; // eyebrow_rotate (0..=11)
        out[0x40] = 2; // eyebrow_x (0..=12)
        out[0x41] = 10; // eyebrow_y (3..=18)
        out[0x43] = 4; // nose_scale (0..=8)
        out[0x44] = 9; // nose_y (0..=18)
        out[0x47] = 4; // mouth_scale (0..=8)
        out[0x48] = 3; // mouth_aspect (0..=6)
        out[0x49] = 13; // mouth_y (0..=18)
        out[0x4D] = 4; // mustache_scale (0..=8)
        out[0x4E] = 10; // mustache_y (0..=16)
        out[0x51] = 4; // glass_scale (0..=7)
        out[0x52] = 10; // glass_y (0..=20)
        out[0x54] = 4; // mole_scale (0..=8)
        out[0x55] = 2; // mole_x (0..=16)
        out[0x56] = 20; // mole_y (0..31)
        out[0x58..0x5A].copy_from_slice(&self.last_write_date.0.to_le_bytes());
        out[0x5A] = self.last_write_date.1;
        out[0x5B] = self.last_write_date.2;
        let name_bytes = self.nickname.as_bytes();
        let copy_len = name_bytes.len().min(40);
        out[0x5C..0x5C + copy_len].copy_from_slice(&name_bytes[..copy_len]);
        out[0x5C + copy_len] = 0;
        out[0x85] = 0; // font_region
        out
    }
}

/// Shared Amiibo / NFC tag state bridging the frontend (`F6` / GUI picker) with
/// all live Horizon `nfp:user` / `nfp:sys` / `nfc:user` sessions.
#[derive(Debug)]
pub struct AmiiboBridge {
    amiibo_dir: PathBuf,
    active_tag: Option<AmiiboTag>,
    activate_listeners: Vec<ServiceEvent>,
    deactivate_listeners: Vec<ServiceEvent>,
}

/// Thread-safe handle to [`AmiiboBridge`].
pub type SharedAmiiboBridge = Arc<Mutex<AmiiboBridge>>;

impl AmiiboBridge {
    /// Creates an idle [`AmiiboBridge`] persisting app areas under `amiibo_dir`.
    #[must_use]
    pub const fn new(amiibo_dir: PathBuf) -> Self {
        Self {
            amiibo_dir,
            active_tag: None,
            activate_listeners: Vec::new(),
            deactivate_listeners: Vec::new(),
        }
    }

    /// Returns a reference to the currently placed Amiibo tag, if any.
    #[must_use]
    pub const fn active_tag(&self) -> Option<&AmiiboTag> {
        self.active_tag.as_ref()
    }

    /// Returns a mutable reference to the currently placed Amiibo tag, if any.
    pub const fn active_tag_mut(&mut self) -> Option<&mut AmiiboTag> {
        self.active_tag.as_mut()
    }

    /// Registers an `nfp:user` activate event to signal when an Amiibo is placed.
    pub fn register_activate_event(&mut self, ev: ServiceEvent) {
        if self.active_tag.is_some() {
            ev.signal();
        }
        self.activate_listeners.push(ev);
    }

    /// Registers an `nfp:user` deactivate event to signal when an Amiibo is removed.
    pub fn register_deactivate_event(&mut self, ev: ServiceEvent) {
        self.deactivate_listeners.push(ev);
    }

    /// Places `tag` on the virtual NFC reader, restoring any previously saved
    /// app area and firing all registered `activate_event` listeners.
    pub fn scan_tag(&mut self, mut tag: AmiiboTag) {
        tag.load_persisted_state(&self.amiibo_dir);
        self.active_tag = Some(tag);
        for ev in &self.activate_listeners {
            ev.signal();
        }
    }

    /// Removes the active Amiibo tag from the virtual NFC reader, persisting
    /// its app area and firing all registered `deactivate_event` listeners.
    pub fn remove_tag(&mut self) {
        if let Some(tag) = self.active_tag.take() {
            if tag.app_area_initialized {
                let _ = tag.save_persisted_state(&self.amiibo_dir);
            }
            for ev in &self.deactivate_listeners {
                ev.signal();
            }
        }
    }

    /// Flushes the active tag's app area to `<amiibo_dir>/<id>.json`.
    pub fn flush_active_tag(&mut self) {
        if let Some(ref mut tag) = self.active_tag {
            tag.write_counter = tag.write_counter.saturating_add(1);
            tag.app_area_initialized = true;
            let _ = tag.save_persisted_state(&self.amiibo_dir);
        }
    }

    /// Toggles scanning `tag`: places it if no tag is present, or removes the
    /// active tag if one is currently scanned. Returns `true` if now scanned.
    pub fn toggle_tag(&mut self, tag: AmiiboTag) -> bool {
        if self.active_tag.is_some() {
            self.remove_tag();
            false
        } else {
            self.scan_tag(tag);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AMIIBO_APP_AREA_SIZE, AmiiboBridge, AmiiboTag, BUILTIN_AMIIBO_PRESETS};
    use crate::sf::event::ServiceEvent;

    #[test]
    fn parses_540_byte_bin_dump_and_encodes_switch_wire_structs() {
        let mut dump = vec![0u8; 540];
        // UID bytes: [0x04, 0x11, 0x22] + bcc + [0x33, 0x44, 0x55, 0x66]
        dump[0x00..0x08].copy_from_slice(&[0x04, 0x11, 0x22, 0x88, 0x33, 0x44, 0x55, 0x66]);
        // Model ID at 0x54..0x5C (Link TotK: 01000000 04170902)
        dump[0x54..0x5C].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x04, 0x17, 0x09, 0x02]);

        let tag = AmiiboTag::from_bin_bytes(&dump, "Link TotK").expect("parse bin");
        assert_eq!(tag.uid, [0x04, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
        assert_eq!(tag.character_id, 0x0001);
        assert_eq!(tag.model_number, 0x0417);
        assert_eq!(tag.series, 0x09);
        assert_eq!(tag.amiibo_id_hex(), "0100000004170902");

        let tag_info = tag.encode_tag_info();
        assert_eq!(&tag_info[0..7], &tag.uid);
        assert_eq!(tag_info[0x0A], 7);

        let model_info = tag.encode_model_info();
        assert_eq!(u16::from_be_bytes([model_info[4], model_info[5]]), 0x0417);
        assert_eq!(model_info[6], 0x09);

        let common_info = tag.encode_common_info();
        assert_eq!(
            u32::from_le_bytes(common_info[8..12].try_into().unwrap()) as usize,
            AMIIBO_APP_AREA_SIZE
        );

        let reg_info = tag.encode_register_info();
        assert!(reg_info[0x5C..].starts_with(b"Link TotK\0"));
        // Verify embedded Mii CharInfo satisfies `nn::mii::CharInfo::Verify()` invariants.
        assert!(reg_info[0x37] <= 6); // EyeAspect
        assert!((3..=18).contains(&reg_info[0x41])); // EyebrowY
        assert!(reg_info[0x47] <= 8); // MouthScale
    }

    #[test]
    fn bridge_fires_events_and_persists_app_area() {
        let dir = std::env::temp_dir().join(format!("ryujinx_amiibo_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut bridge = AmiiboBridge::new(dir.clone());
        let act = ServiceEvent::new();
        let deact = ServiceEvent::new();
        bridge.register_activate_event(act.clone());
        bridge.register_deactivate_event(deact.clone());
        assert!(!act.is_signaled());

        let preset = AmiiboTag::from_preset(&BUILTIN_AMIIBO_PRESETS[0]);
        bridge.scan_tag(preset.clone());
        assert!(act.is_signaled());
        assert!(bridge.active_tag().is_some());

        // Write app area and flush to disk.
        if let Some(tag) = bridge.active_tag_mut() {
            tag.app_area[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
            tag.app_area_id = 0x1011_0E00;
        }
        bridge.flush_active_tag();
        bridge.remove_tag();
        assert!(deact.is_signaled());
        assert!(bridge.active_tag().is_none());

        // Rescanning the same Amiibo restores its persisted app area automatically!
        bridge.scan_tag(preset);
        let restored = bridge.active_tag().expect("restored tag");
        assert!(restored.app_area_initialized);
        assert_eq!(&restored.app_area[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
