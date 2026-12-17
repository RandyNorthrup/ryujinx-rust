// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Switch key set and key derivation.

use std::collections::HashMap;

use crate::crypto::aes128_ecb_decrypt_block;

use super::{KeyError, decode_hex, parse_key_lines};

/// Maximum number of key generations (master-key revisions) tracked.
pub const KEY_GENERATION_MAX: usize = 0x20;

/// The family of key-area key used to decrypt an NCA's key area, selected by
/// the NCA header's key-area-key index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAreaKind {
    /// Application titles.
    Application,
    /// "Ocean" titles.
    Ocean,
    /// System titles.
    System,
}

impl KeyAreaKind {
    const fn index(self) -> usize {
        match self {
            Self::Application => 0,
            Self::Ocean => 1,
            Self::System => 2,
        }
    }
}

const ZERO16: [u8; 16] = [0u8; 16];

/// A loaded set of console/title keys plus the derived keys needed to decrypt
/// NCA content.
#[derive(Clone)]
pub struct KeySet {
    header_key: [u8; 32],
    header_key_present: bool,
    master_keys: [[u8; 16]; KEY_GENERATION_MAX],
    key_area_keys: [[[u8; 16]; 3]; KEY_GENERATION_MAX],
    key_area_key_present: [[bool; 3]; KEY_GENERATION_MAX],
    title_keks: [[u8; 16]; KEY_GENERATION_MAX],
    title_kek_present: [bool; KEY_GENERATION_MAX],
    aes_kek_generation_source: [u8; 16],
    aes_key_generation_source: [u8; 16],
    key_area_key_sources: [[u8; 16]; 3],
    titlekek_source: [u8; 16],
    title_keys: HashMap<[u8; 16], [u8; 16]>,
}

impl Default for KeySet {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_gen(name: &str, prefix: &str) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?;
    if rest.len() != 2 {
        return None;
    }
    let generation = usize::from_str_radix(rest, 16).ok()?;
    (generation < KEY_GENERATION_MAX).then_some(generation)
}

fn set_sized(dst: &mut [u8], name: &str, bytes: &[u8]) -> Result<(), KeyError> {
    if bytes.len() != dst.len() {
        return Err(KeyError::WrongLength {
            name: name.to_string(),
            expected: dst.len(),
            got: bytes.len(),
        });
    }
    dst.copy_from_slice(bytes);
    Ok(())
}

impl KeySet {
    /// Creates an empty key set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            header_key: [0u8; 32],
            header_key_present: false,
            master_keys: [ZERO16; KEY_GENERATION_MAX],
            key_area_keys: [[ZERO16; 3]; KEY_GENERATION_MAX],
            key_area_key_present: [[false; 3]; KEY_GENERATION_MAX],
            title_keks: [ZERO16; KEY_GENERATION_MAX],
            title_kek_present: [false; KEY_GENERATION_MAX],
            aes_kek_generation_source: ZERO16,
            aes_key_generation_source: ZERO16,
            key_area_key_sources: [ZERO16; 3],
            titlekek_source: ZERO16,
            title_keys: HashMap::new(),
        }
    }

    /// Loads keys from a `prod.keys`-format string and then derives any missing
    /// key-area keys / title KEKs from the loaded master keys and sources.
    ///
    /// # Errors
    ///
    /// Returns a [`KeyError`] if a value is not valid hex or a known key has the
    /// wrong length.
    pub fn load_keys(&mut self, text: &str) -> Result<(), KeyError> {
        for (name, bytes) in parse_key_lines(text)? {
            self.set_key(&name, &bytes)?;
        }
        self.derive_keys();
        Ok(())
    }

    /// Loads external title keys from a `title.keys`-format string
    /// (`rights_id = encrypted_title_key`). Entries whose id or key are not
    /// exactly 16 bytes are skipped.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError::InvalidHex`] if a value is not valid hex.
    pub fn load_title_keys(&mut self, text: &str) -> Result<(), KeyError> {
        for (name, value) in parse_key_lines(text)? {
            let Some(rights_id) = decode_hex(&name) else {
                continue;
            };
            if rights_id.len() == 16 && value.len() == 16 {
                let mut id = ZERO16;
                let mut key = ZERO16;
                id.copy_from_slice(&rights_id);
                key.copy_from_slice(&value);
                self.title_keys.insert(id, key);
            }
        }
        Ok(())
    }

    /// Registers a single `titlekek`-encrypted title key under its rights id, as
    /// if it had come from `title.keys`. Used to import the title key carried by
    /// a common ticket (`.tik`) embedded in a package. Later inserts for the same
    /// rights id overwrite earlier ones.
    pub fn add_title_key(&mut self, rights_id: [u8; 16], encrypted_title_key: [u8; 16]) {
        self.title_keys.insert(rights_id, encrypted_title_key);
    }

    #[allow(clippy::too_many_lines)]
    fn set_key(&mut self, name: &str, bytes: &[u8]) -> Result<(), KeyError> {
        match name {
            "header_key" => {
                set_sized(&mut self.header_key, name, bytes)?;
                self.header_key_present = true;
            }
            "aes_kek_generation_source" => {
                set_sized(&mut self.aes_kek_generation_source, name, bytes)?;
            }
            "aes_key_generation_source" => {
                set_sized(&mut self.aes_key_generation_source, name, bytes)?;
            }
            "titlekek_source" => set_sized(&mut self.titlekek_source, name, bytes)?,
            "key_area_key_application_source" => {
                set_sized(&mut self.key_area_key_sources[0], name, bytes)?;
            }
            "key_area_key_ocean_source" => {
                set_sized(&mut self.key_area_key_sources[1], name, bytes)?;
            }
            "key_area_key_system_source" => {
                set_sized(&mut self.key_area_key_sources[2], name, bytes)?;
            }
            _ => self.set_indexed_key(name, bytes)?,
        }
        Ok(())
    }

    fn set_indexed_key(&mut self, name: &str, bytes: &[u8]) -> Result<(), KeyError> {
        if let Some(generation) = parse_gen(name, "master_key_") {
            set_sized(&mut self.master_keys[generation], name, bytes)?;
        } else if let Some(generation) = parse_gen(name, "titlekek_") {
            set_sized(&mut self.title_keks[generation], name, bytes)?;
            self.title_kek_present[generation] = true;
        } else if let Some(generation) = parse_gen(name, "key_area_key_application_") {
            set_sized(&mut self.key_area_keys[generation][0], name, bytes)?;
            self.key_area_key_present[generation][0] = true;
        } else if let Some(generation) = parse_gen(name, "key_area_key_ocean_") {
            set_sized(&mut self.key_area_keys[generation][1], name, bytes)?;
            self.key_area_key_present[generation][1] = true;
        } else if let Some(generation) = parse_gen(name, "key_area_key_system_") {
            set_sized(&mut self.key_area_keys[generation][2], name, bytes)?;
            self.key_area_key_present[generation][2] = true;
        }
        // Unknown keys are ignored, matching LibHac's lenient reader.
        Ok(())
    }

    /// Derives missing key-area keys and title KEKs from the loaded master keys
    /// and key sources. Directly-loaded keys are never overwritten.
    pub fn derive_keys(&mut self) {
        for generation in 0..KEY_GENERATION_MAX {
            let master_key = self.master_keys[generation];
            if master_key == ZERO16 {
                continue;
            }

            if !self.title_kek_present[generation] && self.titlekek_source != ZERO16 {
                let mut tk = self.titlekek_source;
                aes128_ecb_decrypt_block(&master_key, &mut tk);
                self.title_keks[generation] = tk;
                self.title_kek_present[generation] = true;
            }

            for kind in 0..3 {
                if !self.key_area_key_present[generation][kind]
                    && self.key_area_key_sources[kind] != ZERO16
                {
                    self.key_area_keys[generation][kind] = self.generate_kek(&master_key, kind);
                    self.key_area_key_present[generation][kind] = true;
                }
            }
        }
    }

    /// `LibHac` `GenerateKek`: `dec(dec(master_key, aes_kek_gen_src), src)` then,
    /// if present, `dec(.., aes_key_gen_src)`.
    fn generate_kek(&self, master_key: &[u8; 16], kind: usize) -> [u8; 16] {
        let mut kek = self.aes_kek_generation_source;
        aes128_ecb_decrypt_block(master_key, &mut kek);

        let mut src_kek = self.key_area_key_sources[kind];
        aes128_ecb_decrypt_block(&kek, &mut src_kek);

        if self.aes_key_generation_source == ZERO16 {
            src_kek
        } else {
            let mut out = self.aes_key_generation_source;
            aes128_ecb_decrypt_block(&src_kek, &mut out);
            out
        }
    }

    /// The 32-byte NCA header key (two 16-byte XTS keys), if loaded.
    #[must_use]
    pub const fn header_key(&self) -> Option<&[u8; 32]> {
        if self.header_key_present {
            Some(&self.header_key)
        } else {
            None
        }
    }

    /// The key-area key for `kind` at `generation`, if available.
    #[must_use]
    pub const fn key_area_key(&self, kind: KeyAreaKind, generation: usize) -> Option<&[u8; 16]> {
        let g = generation;
        if g < KEY_GENERATION_MAX && self.key_area_key_present[g][kind.index()] {
            Some(&self.key_area_keys[g][kind.index()])
        } else {
            None
        }
    }

    /// The title KEK for `generation`, if available.
    #[must_use]
    pub const fn title_kek(&self, generation: usize) -> Option<&[u8; 16]> {
        if generation < KEY_GENERATION_MAX && self.title_kek_present[generation] {
            Some(&self.title_keks[generation])
        } else {
            None
        }
    }

    /// Decrypts the title key for `rights_id` (loaded from `title.keys`) using
    /// the title KEK for `generation`. Returns `None` if either is missing.
    #[must_use]
    pub fn decrypt_title_key(&self, rights_id: &[u8; 16], generation: usize) -> Option<[u8; 16]> {
        let encrypted = self.title_keys.get(rights_id)?;
        let kek = self.title_kek(generation)?;
        let mut decrypted = *encrypted;
        aes128_ecb_decrypt_block(kek, &mut decrypted);
        Some(decrypted)
    }
}

#[cfg(test)]
mod tests {
    use super::{KeyAreaKind, KeySet};
    use crate::crypto::aes128_ecb_encrypt_block;

    fn hex_encode(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        for b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    // Synthetic keys -- not real console secrets.
    const KEYS: &str = "\
        header_key = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\n\
        aes_kek_generation_source = 11111111111111111111111111111111\n\
        aes_key_generation_source = 22222222222222222222222222222222\n\
        titlekek_source = 33333333333333333333333333333333\n\
        key_area_key_application_source = 44444444444444444444444444444444\n\
        master_key_00 = 55555555555555555555555555555555\n";

    #[test]
    fn loads_and_derives() {
        let mut ks = KeySet::new();
        ks.load_keys(KEYS).unwrap();

        assert!(ks.header_key().is_some());
        // key-area-key application generation 0 is derived from master_key + sources.
        let kak = ks.key_area_key(KeyAreaKind::Application, 0);
        assert!(kak.is_some());
        assert_ne!(kak.unwrap(), &[0u8; 16]);
        // title kek generation 0 derived.
        assert!(ks.title_kek(0).is_some());
        // unset generation -> None.
        assert!(ks.key_area_key(KeyAreaKind::Application, 5).is_none());
    }

    #[test]
    fn directly_loaded_key_area_key_wins() {
        let mut text = KEYS.to_string();
        text.push_str("key_area_key_application_00 = ffffffffffffffffffffffffffffffff\n");
        let mut ks = KeySet::new();
        ks.load_keys(&text).unwrap();
        assert_eq!(
            ks.key_area_key(KeyAreaKind::Application, 0).unwrap(),
            &[0xff; 16]
        );
    }

    #[test]
    fn title_key_decrypt_roundtrip() {
        let mut ks = KeySet::new();
        ks.load_keys(KEYS).unwrap();
        let kek = *ks.title_kek(0).unwrap();

        let rights_id = [0x11u8; 16];
        let plain_title_key = [0xABu8; 16];
        // Encrypt the title key with the KEK to produce the stored value.
        let mut encrypted = plain_title_key;
        aes128_ecb_encrypt_block(&kek, &mut encrypted);

        let title_keys_file = format!("{} = {}\n", hex_encode(&rights_id), hex_encode(&encrypted));

        ks.load_title_keys(&title_keys_file).unwrap();
        assert_eq!(ks.decrypt_title_key(&rights_id, 0), Some(plain_title_key));
        assert_eq!(ks.decrypt_title_key(&[0x22u8; 16], 0), None);
    }

    /// Real-asset validation: loads an actual `prod.keys` (and `title.keys` if
    /// present) from the directory named by `$RYUJINX_TEST_KEYS`. Skipped when
    /// the env var is unset, so it never runs in public CI.
    #[test]
    fn real_key_files_load() {
        let Ok(dir) = std::env::var("RYUJINX_TEST_KEYS") else {
            return;
        };
        let prod = std::fs::read_to_string(format!("{dir}/prod.keys")).unwrap();
        let mut ks = KeySet::new();
        ks.load_keys(&prod).unwrap();
        assert!(
            ks.header_key().is_some(),
            "real prod.keys must provide the NCA header key",
        );
        assert!(
            ks.key_area_key(KeyAreaKind::Application, 0).is_some(),
            "real prod.keys must yield application key-area key gen 0",
        );
        if let Ok(titles) = std::fs::read_to_string(format!("{dir}/title.keys")) {
            ks.load_title_keys(&titles).unwrap();
        }
    }
}
