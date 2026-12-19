// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `aoc:u` -- the add-on-content (DLC) manager (`nn::aoc`, `IAddOnContentManager`).
//!
//! The application runtime's `nn::aoc` singleton connects to `aoc:u` during boot
//! and immediately calls `CountAddOnContent` (cmd 2) to learn how much DLC it has.
//! When the service is absent, the SDK proceeds with an invalid session handle and
//! later aborts with `sf::ResultSessionClosed` -- so the service must be present
//! even with no DLC installed. We have no DLC content, so the count is `0` and the
//! list is empty (the faithful "no add-on content" answer); the
//! add-on-content-list-changed event is vended but never signalled (it only fires
//! when DLC is mounted/unmounted at runtime, which never happens host-side).
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Ns.Aoc.IAddOnContentManager`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::services::UNKNOWN_COMMAND;
use crate::services::fs_proxy::ProgramIdSlot;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Shared registry of installed Add-On Content (DLC) title IDs for the active
/// session (each entry is a 64-bit AOC title ID like `base_id + index`).
pub type SharedAocRegistry = Arc<Mutex<Vec<u64>>>;

/// `aoc:u` (`IAddOnContentManager`) command ids.
pub mod command {
    /// `CountAddOnContentByApplicationId(u64 title_id) -> u32`.
    pub const COUNT_BY_APPLICATION_ID: u32 = 0;
    /// `ListAddOnContentByApplicationId(u64, u32, u32) -> (u32, buffer<u32>)`.
    pub const LIST_BY_APPLICATION_ID: u32 = 1;
    /// `CountAddOnContent(pid) -> u32`.
    pub const COUNT: u32 = 2;
    /// `ListAddOnContent(u32 start, u32 count, pid) -> (u32, buffer<u32>)`.
    pub const LIST: u32 = 3;
    /// `GetAddOnContentBaseIdByApplicationId(u64 title_id) -> u64`.
    pub const BASE_ID_BY_APPLICATION_ID: u32 = 4;
    /// `GetAddOnContentBaseId(pid) -> u64`.
    pub const BASE_ID: u32 = 5;
    /// `PrepareAddOnContentByApplicationId(u64 title_id, u32 index)`.
    pub const PREPARE_BY_APPLICATION_ID: u32 = 6;
    /// `PrepareAddOnContent(u32 index, pid)`.
    pub const PREPARE: u32 = 7;
    /// `GetAddOnContentListChangedEvent() -> handle<copy>`.
    pub const GET_LIST_CHANGED_EVENT: u32 = 8;
    /// `GetAddOnContentLostErrorCode() -> u64`.
    pub const GET_LOST_ERROR_CODE: u32 = 9;
    /// `GetAddOnContentListChangedEventWithProcessId(pid) -> handle<copy>`.
    pub const GET_LIST_CHANGED_EVENT_WITH_PID: u32 = 10;
    /// `NotifyMountAddOnContent(pid, u64 title_id)`.
    pub const NOTIFY_MOUNT: u32 = 11;
    /// `NotifyUnmountAddOnContent(pid, u64 title_id)`.
    pub const NOTIFY_UNMOUNT: u32 = 12;
    /// `CheckAddOnContentMountStatus(pid)`.
    pub const CHECK_MOUNT_STATUS: u32 = 50;
    /// `CreateEcPurchasedEventManager() -> object<nn::ec::IPurchaseEventManager>` (7.0.0+).
    pub const CREATE_EC_PURCHASED_EVENT_MANAGER: u32 = 100;
    /// `CreatePermanentEcPurchasedEventManager() -> object<nn::ec::IPurchaseEventManager>` (9.0.0+).
    pub const CREATE_PERMANENT_EC_PURCHASED_EVENT_MANAGER: u32 = 101;
    /// `CreateContentsServiceManager() -> object<nn::ec::IContentsServiceManager>` (12.0.0+).
    pub const CREATE_CONTENTS_SERVICE_MANAGER: u32 = 110;
}

/// `NsResult.NoPurchasedProductInfoAvailable`: `(400 << 9) | 164` (`0x320A4`).
const NO_PURCHASED_PRODUCT_INFO_AVAILABLE: u32 = crate::services::result(164, 400);

/// `nn::ec::IPurchaseEventManager` sub-interface vended by `aoc:u` cmds 100/101.
/// Mirrors C# `Ryujinx.Horizon.Services.Ns.Aoc.Ipc.PurchaseEventManager`.
struct PurchaseEventManager {
    purchased_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl PurchaseEventManager {
    fn new() -> Self {
        Self {
            purchased_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for PurchaseEventManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // SetDefaultDeliveryTarget(pid, buffer<bytes, 5>)
            0 => ServiceReply::ok(vec![]),
            // GetPurchasedEventReadableHandle() -> handle<copy, event>
            2 => {
                self.pending_events.push(self.purchased_event.clone());
                ServiceReply::ok(vec![])
            }
            // PopPurchasedProductInfo() -> nn::ec::detail::PurchasedProductInfo
            3 => ServiceReply::err(NO_PURCHASED_PRODUCT_INFO_AVAILABLE),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nn::ec::IContentsServiceManager` sub-interface vended by `aoc:u` cmd 110.
struct ContentsServiceManager;

impl IpcService for ContentsServiceManager {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `aoc:u` (`IAddOnContentManager`): reports installed add-on content (DLC)
/// title IDs for the active application.
pub struct AddOnContentManager {
    /// Fixed title id override (used by unit tests), or `0` to read from `program_id`.
    application_title_id: u64,
    /// Shared slot holding the running application's program id (updated on `bind_application`).
    program_id: ProgramIdSlot,
    /// Shared slot holding the NACP `AddOnContentBaseId` (`0` = fallback to `title_id + 0x1000`).
    aoc_base_id: ProgramIdSlot,
    /// Shared registry of installed DLC title IDs.
    aoc_titles: SharedAocRegistry,
    /// The add-on-content-list-changed event, re-vended on each `GetAddOnContentListChangedEvent`.
    list_changed_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl Default for AddOnContentManager {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AddOnContentManager {
    /// A manager for the application identified by `application_title_id` (`0` if
    /// unknown) with no installed DLCs.
    #[must_use]
    pub fn new(application_title_id: u64) -> Self {
        Self {
            application_title_id,
            program_id: Arc::new(Mutex::new(application_title_id)),
            aoc_base_id: Arc::new(Mutex::new(0)),
            aoc_titles: Arc::new(Mutex::new(Vec::new())),
            list_changed_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            pending_objects: Vec::new(),
        }
    }

    /// A manager backed by the host's shared `program_id` slot and `aoc_titles`
    /// DLC registry (bound by the loader before guest execution).
    #[must_use]
    pub fn with_shared(program_id: ProgramIdSlot, aoc_titles: SharedAocRegistry) -> Self {
        Self {
            application_title_id: 0,
            program_id,
            aoc_base_id: Arc::new(Mutex::new(0)),
            aoc_titles,
            list_changed_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            pending_objects: Vec::new(),
        }
    }

    /// Attach a shared NACP `AddOnContentBaseId` slot (used when a title's
    /// `control.nacp` specifies a custom DLC base ID distinct from `title_id + 0x1000`).
    #[must_use]
    pub fn with_aoc_base_id(mut self, aoc_base_id: ProgramIdSlot) -> Self {
        self.aoc_base_id = aoc_base_id;
        self
    }

    fn current_app_id(&self) -> u64 {
        if self.application_title_id != 0 {
            self.application_title_id
        } else {
            *self.program_id.lock()
        }
    }

    fn effective_base_id(&self, app_id: u64) -> u64 {
        let nacp_base = *self.aoc_base_id.lock();
        if nacp_base != 0 && (app_id == 0 || app_id == self.current_app_id()) {
            nacp_base
        } else {
            base_id(app_id)
        }
    }

    /// Returns sorted 0-based AOC indices (`dlc_tid - base_id`) belonging to `app_id`.
    fn indices_for(&self, app_id: u64) -> Vec<u32> {
        let base = self.effective_base_id(app_id);
        let mut indices: Vec<u32> = self
            .aoc_titles
            .lock()
            .iter()
            .filter_map(|&tid| {
                if base == 0 {
                    Some((tid & 0xFFF) as u32)
                } else if tid >= base && tid < base.saturating_add(0x1000) {
                    u32::try_from(tid - base).ok()
                } else {
                    None
                }
            })
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    /// Vend the list-changed event as a copy handle.
    fn list_changed_event_reply(&mut self) -> ServiceReply {
        self.pending_events.push(self.list_changed_event.clone());
        ServiceReply::ok(vec![])
    }
}

/// C# `GetAddOnContentBaseIdFromTitleId`: the application's control-property
/// add-on-content base id, falling back to `title_id + 0x1000` when unset (`0`
/// when the title id is unknown).
const fn base_id(title_id: u64) -> u64 {
    if title_id == 0 { 0 } else { title_id + 0x1000 }
}

impl IpcService for AddOnContentManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::COUNT => {
                let count =
                    u32::try_from(self.indices_for(self.current_app_id()).len()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            command::COUNT_BY_APPLICATION_ID => {
                let app_id = read_u64(ctx.input);
                let count = u32::try_from(self.indices_for(app_id).len()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            command::LIST => {
                let start = read_u32(ctx.input, 0) as usize;
                let max_count = read_u32(ctx.input, 4) as usize;
                let indices = self.indices_for(self.current_app_id());
                let out_cap = ctx.request.out_buffer(0).map(|(_, sz)| sz);
                list_reply(&indices, start, max_count, out_cap)
            }
            command::LIST_BY_APPLICATION_ID => {
                let app_id = read_u64(ctx.input);
                let start = read_u32(ctx.input, 8) as usize;
                let max_count = read_u32(ctx.input, 12) as usize;
                let indices = self.indices_for(app_id);
                let out_cap = ctx.request.out_buffer(0).map(|(_, sz)| sz);
                list_reply(&indices, start, max_count, out_cap)
            }
            command::BASE_ID => ServiceReply::ok(
                self.effective_base_id(self.current_app_id())
                    .to_le_bytes()
                    .to_vec(),
            ),
            command::BASE_ID_BY_APPLICATION_ID => ServiceReply::ok(
                self.effective_base_id(read_u64(ctx.input))
                    .to_le_bytes()
                    .to_vec(),
            ),
            // Prepare / notify / mount-status: nothing to do host-side (no DLC).
            command::PREPARE
            | command::PREPARE_BY_APPLICATION_ID
            | command::NOTIFY_MOUNT
            | command::NOTIFY_UNMOUNT
            | command::CHECK_MOUNT_STATUS => ServiceReply::ok(vec![]),
            command::GET_LIST_CHANGED_EVENT | command::GET_LIST_CHANGED_EVENT_WITH_PID => {
                self.list_changed_event_reply()
            }
            // `GetAddOnContentLostErrorCode`: C# `GetAddOnContentLostErrorCodeImpl(0x7D0A4)`.
            command::GET_LOST_ERROR_CODE => ServiceReply::ok(
                add_on_content_lost_error_code(0x7_D0A4)
                    .to_le_bytes()
                    .to_vec(),
            ),
            command::CREATE_EC_PURCHASED_EVENT_MANAGER
            | command::CREATE_PERMANENT_EC_PURCHASED_EVENT_MANAGER => {
                self.pending_objects
                    .push(Box::new(PurchaseEventManager::new()));
                ServiceReply::ok(vec![])
            }
            command::CREATE_CONTENTS_SERVICE_MANAGER => {
                self.pending_objects.push(Box::new(ContentsServiceManager));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Read a little-endian `u64` from the start of `input` (`0` if too short).
fn read_u64(input: &[u8]) -> u64 {
    input
        .get(..8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// Read a little-endian `u32` at byte `offset` in `input` (`0` if too short).
fn read_u32(input: &[u8], offset: usize) -> u32 {
    input
        .get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// Build the `ListAddOnContent` reply `(u32 count, buffer<u32>)`, clamped to
/// the caller's receive buffer capacity when present.
fn list_reply(
    indices: &[u32],
    start: usize,
    max_count: usize,
    out_buf_bytes: Option<u64>,
) -> ServiceReply {
    let slice = indices.get(start..).unwrap_or(&[]);
    let buf_cap = out_buf_bytes.filter(|&sz| sz > 0).map_or(usize::MAX, |sz| {
        usize::try_from(sz / 4).unwrap_or(usize::MAX)
    });
    let take = slice.len().min(max_count).min(buf_cap);
    let mut recv_data = Vec::with_capacity(take * 4);
    for &idx in &slice[..take] {
        recv_data.extend_from_slice(&idx.to_le_bytes());
    }
    let count = u32::try_from(take).unwrap_or(0);
    ServiceReply {
        output: count.to_le_bytes().to_vec(),
        recv_data,
        ..ServiceReply::ok(vec![])
    }
}

/// C# `GetAddOnContentLostErrorCodeImpl`: re-pack an `nn::Result` (module/desc)
/// into the runtime's 64-bit "content lost" error code and offset by 2000.
const fn add_on_content_lost_error_code(error_code: u64) -> u64 {
    ((error_code & 0x1FF) | (((error_code >> 9) & 0x1FFF) << 32)) + 2000
}

#[cfg(test)]
mod tests {
    use super::{AddOnContentManager, command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

    fn call(svc: &mut dyn IpcService, command_id: u32, input: &[u8]) -> ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    /// With no DLC, `CountAddOnContent` reports zero.
    #[test]
    fn count_add_on_content_is_zero() {
        let mut aoc = AddOnContentManager::default();
        let reply = call(&mut aoc, command::COUNT, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(u32::from_le_bytes(reply.output[..4].try_into().unwrap()), 0);
    }

    /// `ListAddOnContent` returns a zero count (and writes no entries).
    #[test]
    fn list_add_on_content_is_empty() {
        let mut aoc = AddOnContentManager::default();
        let reply = call(&mut aoc, command::LIST, &0u64.to_le_bytes());
        assert_eq!(reply.result, 0);
        assert_eq!(u32::from_le_bytes(reply.output[..4].try_into().unwrap()), 0);
    }

    /// `GetAddOnContentBaseId` derives `title_id + 0x1000` (C# fallback).
    #[test]
    fn base_id_derives_from_title_id() {
        let mut aoc = AddOnContentManager::new(0x0100_A3D0_08C5_C000);
        let reply = call(&mut aoc, command::BASE_ID, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(
            u64::from_le_bytes(reply.output[..8].try_into().unwrap()),
            0x0100_A3D0_08C5_C000 + 0x1000
        );
    }

    /// The base id by explicit application id reads the title from the input.
    #[test]
    fn base_id_by_application_id_reads_input() {
        let mut aoc = AddOnContentManager::default();
        let reply = call(
            &mut aoc,
            command::BASE_ID_BY_APPLICATION_ID,
            &0x0100_0000_0000_8000u64.to_le_bytes(),
        );
        assert_eq!(
            u64::from_le_bytes(reply.output[..8].try_into().unwrap()),
            0x0100_0000_0000_9000
        );
    }

    /// `GetAddOnContentListChangedEvent` vends an unsignalled event handle.
    #[test]
    fn list_changed_event_is_vended_unsignalled() {
        let mut aoc = AddOnContentManager::default();
        let reply = call(&mut aoc, command::GET_LIST_CHANGED_EVENT, &[]);
        assert_eq!(reply.result, 0);
        let events = aoc.take_pending_events();
        assert_eq!(events.len(), 1, "one event vended");
        assert!(
            !events[0].is_signaled(),
            "the list-changed event never fires with no DLC"
        );
    }

    /// The "content lost" error code matches C# `GetAddOnContentLostErrorCodeImpl`.
    #[test]
    fn lost_error_code_matches_reference() {
        // 0x7D0A4 -> module 0xA4 (164), desc 0x3E8 (1000) -> 2164-1000 form + 2000.
        let code = super::add_on_content_lost_error_code(0x7_D0A4);
        assert_eq!(code, (0xA4 | (1000u64 << 32)) + 2000);
    }

    /// `CreateEcPurchasedEventManager` (100/101) and `CreateContentsServiceManager` (110)
    /// vend working sub-interfaces matching Horizon OS `nn::ec`.
    #[test]
    fn creates_ec_purchase_event_and_contents_managers() {
        let mut aoc = AddOnContentManager::default();
        for cmd in [
            command::CREATE_EC_PURCHASED_EVENT_MANAGER,
            command::CREATE_PERMANENT_EC_PURCHASED_EVENT_MANAGER,
        ] {
            let reply = call(&mut aoc, cmd, &[]);
            assert_eq!(reply.result, 0);
            let mut objs = aoc.take_pending_objects();
            assert_eq!(objs.len(), 1);
            let mgr = objs.pop().unwrap();
            let mut mgr = mgr;
            assert_eq!(call(mgr.as_mut(), 0, &[]).result, 0);
            assert_eq!(call(mgr.as_mut(), 2, &[]).result, 0);
            assert_eq!(mgr.take_pending_events().len(), 1);
            assert_eq!(
                call(mgr.as_mut(), 3, &[]).result,
                super::NO_PURCHASED_PRODUCT_INFO_AVAILABLE
            );
        }

        let reply = call(&mut aoc, command::CREATE_CONTENTS_SERVICE_MANAGER, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(aoc.take_pending_objects().len(), 1);
    }
}
