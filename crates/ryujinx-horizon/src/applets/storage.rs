// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Applet storage payloads. Port of the C# `IStorage` data and
//! `Ryujinx.HLE.HOS.Services.Am.AppletAE.Storage.StorageHelper`.
//!
//! An [`AppletStorage`] is the byte buffer behind an `IStorage` object that
//! applets exchange (via [`super::session::AppletSession`]). [`make_launch_params`]
//! builds the launch-parameters storage the application reads at startup.

/// The byte buffer behind an `IStorage` object.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppletStorage {
    data: Vec<u8>,
}

impl AppletStorage {
    /// Wraps `data` as a storage payload.
    #[must_use]
    pub const fn new(data: Vec<u8>) -> Self {
        Self { data }
    }

    /// The payload bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The payload length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the payload is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Magic value at the start of the launch-parameters payload.
const LAUNCH_PARAMS_MAGIC: u32 = 0xc794_97ca;
/// The application errors if the launch parameters are smaller than this.
const LAUNCH_PARAMS_SIZE: usize = 0x88;

/// Builds the launch-parameters storage for `user_id` (the selected user's
/// 16-byte id). Port of `StorageHelper.MakeLaunchParams`.
#[must_use]
pub fn make_launch_params(user_id: [u8; 16]) -> AppletStorage {
    let mut data = vec![0u8; LAUNCH_PARAMS_SIZE];
    data[0..4].copy_from_slice(&LAUNCH_PARAMS_MAGIC.to_le_bytes());
    data[4..8].copy_from_slice(&1u32.to_le_bytes()); // account selected (low 8 bits used)
    data[8..24].copy_from_slice(&user_id);
    AppletStorage::new(data)
}

#[cfg(test)]
mod tests {
    use super::{AppletStorage, LAUNCH_PARAMS_MAGIC, LAUNCH_PARAMS_SIZE, make_launch_params};

    #[test]
    fn storage_wraps_bytes() {
        let storage = AppletStorage::new(vec![1, 2, 3]);
        assert_eq!(storage.len(), 3);
        assert!(!storage.is_empty());
        assert_eq!(storage.data(), &[1, 2, 3]);
        assert!(AppletStorage::default().is_empty());
    }

    #[test]
    fn launch_params_layout() {
        let user_id = [0xAB; 16];
        let storage = make_launch_params(user_id);
        assert_eq!(storage.len(), LAUNCH_PARAMS_SIZE);

        let data = storage.data();
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().unwrap()),
            LAUNCH_PARAMS_MAGIC
        );
        assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 1); // account selected
        assert_eq!(&data[8..24], &user_id);
        assert_eq!(&data[24..], &[0u8; LAUNCH_PARAMS_SIZE - 24]); // zero-padded
    }
}
