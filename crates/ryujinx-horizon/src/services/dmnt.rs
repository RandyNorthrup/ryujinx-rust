// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `dmnt` -- the debug monitor, here the cheat-process manager (`dmnt:cht`).
//!
//! `dmnt:cht` lets a frontend inspect and toggle Atmosphère-style cheats for the
//! running application: it reports the attached cheat process's metadata, lists
//! the loaded cheats, and enables/disables them. With no cheat process attached
//! (the default), metadata queries report "not attached". This is the cheat
//! manager core; the IPC surface is a thin wrapper over it.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Dmnt.ICheatInterface`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Shared thread-safe handle to the running process's [`CheatManager`],
/// shared between the Horizon `dmnt:cht` IPC service and the live cheat VM.
pub type SharedCheatManager = Arc<Mutex<CheatManager>>;

/// Thin `IpcService` adapter delegating `dmnt:cht` IPC requests to a
/// [`SharedCheatManager`].
pub struct SharedCheatService(pub SharedCheatManager);

impl IpcService for SharedCheatService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.0.lock().dispatch(ctx)
    }
}

/// `dmnt:cht` command ids (Atmosphere / C# `ICheatInterface`).
pub mod command {
    /// `HasCheatProcess() -> bool`.
    pub const HAS_CHEAT_PROCESS: u32 = 65_000;
    /// `GetCheatProcessMetadata() -> CheatProcessMetadata`.
    pub const GET_CHEAT_PROCESS_METADATA: u32 = 65_002;
    /// `ForceOpenCheatProcess()`.
    pub const FORCE_OPEN_CHEAT_PROCESS: u32 = 65_003;
    /// `PauseCheatProcess()`.
    pub const PAUSE_CHEAT_PROCESS: u32 = 65_100;
    /// `ResumeCheatProcess()`.
    pub const RESUME_CHEAT_PROCESS: u32 = 65_101;
    /// `GetCheatCount() -> u64`.
    pub const GET_CHEAT_COUNT: u32 = 65_200;
    /// `GetCheats(offset: u64) -> (u64 count, buffer)`.
    pub const GET_CHEATS: u32 = 65_201;
    /// `ToggleCheat(cheat_id: u32)`.
    pub const TOGGLE_CHEAT: u32 = 65_203;
}

/// `dmnt:cht` result codes (module 349, Atmosphere `ResultDmnt`).
pub mod rc {
    use super::result;
    /// No cheat process is currently attached (`ResultCheatNotAttached`, 349-1).
    pub const CHEAT_NOT_ATTACHED: u32 = result(349, 1);
    /// Cheat id out of range (`ResultCheatNotFound`, 349-2).
    pub const CHEAT_NOT_FOUND: u32 = result(349, 2);
}

/// One loaded cheat entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheatEntry {
    /// Human-readable cheat name.
    pub name: String,
    /// Whether the cheat is currently enabled.
    pub enabled: bool,
}

/// Metadata for the attached cheat process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheatProcessMetadata {
    /// Title id of the attached application.
    pub title_id: u64,
    /// Process id of the attached application.
    pub process_id: u64,
    /// Build id (the 0x20-byte module build id, as loaded).
    pub build_id: [u8; 0x20],
    /// Base address of the main module.
    pub main_module_address: u64,
    /// Size of the main module.
    pub main_module_size: u64,
}

/// The cheat-process manager: tracks the attached process + its cheats.
#[derive(Debug, Default)]
pub struct CheatManager {
    metadata: Option<CheatProcessMetadata>,
    cheats: Vec<CheatEntry>,
    /// Whether the cheat process is paused.
    paused: bool,
}

impl CheatManager {
    /// Create a manager with no cheat process attached.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a cheat process with the given `metadata` and `cheats`.
    pub fn attach(&mut self, metadata: CheatProcessMetadata, cheats: Vec<CheatEntry>) {
        self.metadata = Some(metadata);
        self.cheats = cheats;
        self.paused = false;
    }

    /// Detach the cheat process (clearing its cheats).
    pub fn detach(&mut self) {
        self.metadata = None;
        self.cheats.clear();
        self.paused = false;
    }

    /// Whether a cheat process is attached.
    #[must_use]
    pub const fn has_cheat_process(&self) -> bool {
        self.metadata.is_some()
    }

    /// The attached cheat process's metadata, if any. Mirrors
    /// `GetCheatProcessMetadata`.
    // `const` would require Rust 1.87 (`Option::as_ref`/`Vec::len`/`as_slice` in
    // const context); the MSRV is 1.85.
    #[allow(clippy::missing_const_for_fn)]
    #[must_use]
    pub fn metadata(&self) -> Option<&CheatProcessMetadata> {
        self.metadata.as_ref()
    }

    /// The number of loaded cheats. Mirrors `GetCheatCount`.
    #[allow(clippy::missing_const_for_fn)]
    #[must_use]
    pub fn cheat_count(&self) -> usize {
        self.cheats.len()
    }

    /// Replaces the active cheat entry list in place (used for live cheat hot-reload).
    pub fn replace_cheats(&mut self, cheats: Vec<CheatEntry>) {
        self.cheats = cheats;
    }

    /// The loaded cheats. Mirrors `GetCheats`.
    #[allow(clippy::missing_const_for_fn)]
    #[must_use]
    pub fn cheats(&self) -> &[CheatEntry] {
        self.cheats.as_slice()
    }

    /// Enable or disable the cheat at `index`. Mirrors `ToggleCheat`. Returns
    /// `false` if the index is out of range.
    pub fn toggle_cheat(&mut self, index: usize, enabled: bool) -> bool {
        match self.cheats.get_mut(index) {
            Some(cheat) => {
                cheat.enabled = enabled;
                true
            }
            None => false,
        }
    }

    /// Pause the cheat process. Mirrors `PauseCheatProcess`.
    pub const fn pause(&mut self) {
        if self.metadata.is_some() {
            self.paused = true;
        }
    }

    /// Resume the cheat process. Mirrors `ResumeCheatProcess`.
    pub const fn resume(&mut self) {
        self.paused = false;
    }

    /// Whether the cheat process is currently paused.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Encode [`CheatProcessMetadata`] into the wire struct (process id,
    /// title id, main NSO extents, build id).
    fn encode_metadata(meta: &CheatProcessMetadata) -> Vec<u8> {
        let mut out = Vec::with_capacity(0x50);
        out.extend_from_slice(&meta.process_id.to_le_bytes());
        out.extend_from_slice(&meta.title_id.to_le_bytes());
        out.extend_from_slice(&meta.main_module_address.to_le_bytes());
        out.extend_from_slice(&meta.main_module_size.to_le_bytes());
        out.extend_from_slice(&meta.build_id);
        out
    }
}

impl IpcService for CheatManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::HAS_CHEAT_PROCESS => {
                ServiceReply::ok(vec![u8::from(self.has_cheat_process())])
            }
            command::GET_CHEAT_PROCESS_METADATA => self.metadata.as_ref().map_or_else(
                || ServiceReply::err(rc::CHEAT_NOT_ATTACHED),
                |meta| ServiceReply::ok(Self::encode_metadata(meta)),
            ),
            command::FORCE_OPEN_CHEAT_PROCESS => ServiceReply::ok(vec![]),
            command::PAUSE_CHEAT_PROCESS => {
                if !self.has_cheat_process() {
                    return ServiceReply::err(rc::CHEAT_NOT_ATTACHED);
                }
                self.pause();
                ServiceReply::ok(vec![])
            }
            command::RESUME_CHEAT_PROCESS => {
                if !self.has_cheat_process() {
                    return ServiceReply::err(rc::CHEAT_NOT_ATTACHED);
                }
                self.resume();
                ServiceReply::ok(vec![])
            }
            command::GET_CHEAT_COUNT => {
                ServiceReply::ok((self.cheat_count() as u64).to_le_bytes().to_vec())
            }
            command::GET_CHEATS => {
                const ENTRY_SIZE: usize = 0x48;
                let offset = ctx.input.get(0..8).map_or(0, |b| {
                    usize::try_from(u64::from_le_bytes(b.try_into().expect("8 bytes")))
                        .unwrap_or(usize::MAX)
                });
                let max = ctx
                    .request
                    .out_buffer(0)
                    .map_or(self.cheats.len(), |(_, sz)| {
                        usize::try_from(sz / ENTRY_SIZE as u64).unwrap_or(0)
                    });
                let mut recv_data = Vec::new();
                let mut count = 0u64;
                for (idx, cheat) in self.cheats.iter().enumerate().skip(offset).take(max) {
                    let mut entry = [0u8; ENTRY_SIZE];
                    entry[0] = u8::from(cheat.enabled);
                    #[allow(clippy::cast_possible_truncation)]
                    entry[4..8].copy_from_slice(&(idx as u32).to_le_bytes());
                    let name = cheat.name.as_bytes();
                    let n = name.len().min(0x3F);
                    entry[8..8 + n].copy_from_slice(&name[..n]);
                    recv_data.extend_from_slice(&entry);
                    count += 1;
                }
                ServiceReply {
                    recv_data,
                    ..ServiceReply::ok(count.to_le_bytes().to_vec())
                }
            }
            command::TOGGLE_CHEAT => {
                let Some(id_bytes) = ctx.input.get(0..4) else {
                    return ServiceReply::err(rc::CHEAT_NOT_FOUND);
                };
                let idx = u32::from_le_bytes(id_bytes.try_into().expect("4 bytes")) as usize;
                let Some(cheat) = self.cheats.get_mut(idx) else {
                    return ServiceReply::err(rc::CHEAT_NOT_FOUND);
                };
                cheat.enabled = !cheat.enabled;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CheatEntry, CheatManager, CheatProcessMetadata};

    fn metadata() -> CheatProcessMetadata {
        CheatProcessMetadata {
            title_id: 0x0100_0000_0000_1000,
            process_id: 0x42,
            build_id: [0xAB; 0x20],
            main_module_address: 0x8000_0000,
            main_module_size: 0x10_0000,
        }
    }

    #[test]
    fn reports_no_cheat_process_by_default() {
        let mgr = CheatManager::new();
        assert!(!mgr.has_cheat_process());
        assert!(mgr.metadata().is_none());
        assert_eq!(mgr.cheat_count(), 0);
        assert!(!mgr.is_paused());
    }

    #[test]
    fn attach_exposes_metadata_and_cheats() {
        let mut mgr = CheatManager::new();
        mgr.attach(
            metadata(),
            vec![
                CheatEntry {
                    name: "Infinite HP".to_owned(),
                    enabled: false,
                },
                CheatEntry {
                    name: "Max Coins".to_owned(),
                    enabled: true,
                },
            ],
        );
        assert!(mgr.has_cheat_process());
        assert_eq!(mgr.metadata().unwrap().process_id, 0x42);
        assert_eq!(mgr.cheat_count(), 2);

        assert!(mgr.toggle_cheat(0, true));
        assert!(mgr.cheats()[0].enabled);
        assert!(!mgr.toggle_cheat(9, true), "out-of-range toggle fails");

        mgr.pause();
        assert!(mgr.is_paused());
        mgr.resume();
        assert!(!mgr.is_paused());

        mgr.detach();
        assert!(!mgr.has_cheat_process());
        assert_eq!(mgr.cheat_count(), 0);
    }

    #[test]
    fn cannot_pause_without_a_process() {
        let mut mgr = CheatManager::new();
        mgr.pause();
        assert!(!mgr.is_paused(), "no process -> pause is a no-op");
    }
}
