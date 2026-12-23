// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The library-applet proxy IPC: `ILibraryAppletCreator` + `ILibraryAppletAccessor`.
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Am.AppletAE` (`ILibraryAppletCreator` +
//! `LibraryAppletCreator.ILibraryAppletAccessor`).
//!
//! A guest creates a library applet via [`ILibraryAppletCreator`], exchanges
//! [`IStorage`] payloads with it over the normal / interactive channels (the
//! applet's [`AppletSession`]s), starts it, and pops its output. `PushInData`
//! receives an `IStorage` as an *input object* (resolved by the `sf` framework's
//! [`IpcService::dispatch_with_in_objects`]).

use crate::applets::{
    AppletContext, AppletId, AppletManager, AppletSession, AppletStateChangedEvent, IApplet,
};
use crate::services::UNKNOWN_COMMAND;
use crate::services::am_storage::IStorage;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// am result codes (module 128).
mod rc {
    use crate::services::result;
    /// No output data is available.
    pub const NOT_AVAILABLE: u32 = result(128, 2);
    /// The object/argument is invalid.
    pub const OBJECT_INVALID: u32 = result(128, 500);
    /// The am `999` sentinel result Ryujinx returns for unsupported applet-accessor
    /// queries (`NeedsToExitProcess`, `RequestForAppletToGetForeground`).
    pub const COMMAND_NOT_SUPPORTED: u32 = result(128, 999);
}

fn read_u32(input: &[u8], offset: usize) -> Option<u32> {
    input
        .get(offset..offset + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// `ILibraryAppletCreator` -- creates library applets and storage objects.
pub struct ILibraryAppletCreator {
    context: AppletContext,
    pending: Vec<Box<dyn IpcService>>,
}

impl ILibraryAppletCreator {
    /// Creates the applet-creator, reading host state from `context` and guest
    #[must_use]
    pub fn new(context: AppletContext) -> Self {
        Self {
            context,
            pending: Vec::new(),
        }
    }

    /// `CreateLibraryApplet(u32 applet_id, u32 mode) -> ILibraryAppletAccessor`.
    /// Also serves `CreateLibraryAppletEx(u32 applet_id, u32 mode, u64 thread_id)`
    /// (20.0.0+), which adds a trailing thread id this HLE path ignores.
    fn create_library_applet(&mut self, input: &[u8]) -> ServiceReply {
        let (Some(applet_id_raw), Some(_mode)) = (read_u32(input, 0), read_u32(input, 4)) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let Some(applet_id) = AppletId::from_u32(applet_id_raw) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        self.pending.push(Box::new(ILibraryAppletAccessor::new(
            applet_id,
            &self.context,
        )));
        ServiceReply::ok(vec![])
    }

    /// `CreateStorage(i64 size) -> IStorage`.
    fn create_storage(&mut self, input: &[u8]) -> ServiceReply {
        let Some(bytes) = input.get(0..8) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let size = i64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        let Ok(size) = usize::try_from(size) else {
            return ServiceReply::err(rc::OBJECT_INVALID); // size <= 0
        };
        if size == 0 {
            return ServiceReply::err(rc::OBJECT_INVALID);
        }
        self.pending
            .push(Box::new(IStorage::new(vec![0u8; size], false)));
        ServiceReply::ok(vec![])
    }

    /// Build an `IStorage` backed by the bytes of a guest `KTransferMemory`
    /// copy-handle (shared by `CreateTransferMemoryStorage` cmd 11 and
    /// `CreateHandleStorage` cmd 12).
    fn create_transfer_memory_storage_impl(
        &mut self,
        size: i64,
        read_only: bool,
        copy_handles: &[u32],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Ok(req_size) = usize::try_from(size) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        if req_size == 0 {
            return ServiceReply::err(rc::OBJECT_INVALID);
        }
        let Some(&raw_handle) = copy_handles.first() else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
        let data = if let Some(mem) = memory {
            let Some((va, tmem_size)) = mem.resolve_transfer_memory(handle) else {
                return ServiceReply::err(rc::OBJECT_INVALID);
            };
            let copy_len = req_size.min(usize::try_from(tmem_size).unwrap_or(req_size));
            let mut buf = mem.read(va, copy_len);
            if buf.len() < req_size {
                buf.resize(req_size, 0);
            }
            buf
        } else {
            vec![0u8; req_size]
        };
        self.pending.push(Box::new(IStorage::new(data, read_only)));
        ServiceReply::ok(vec![])
    }

    /// `CreateTransferMemoryStorage(bool is_writable, [7 pad], i64 size, copy_handle tmem) -> IStorage`.
    fn create_transfer_memory_storage(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(&writable_byte) = ctx.input.first() else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let Some(size_bytes) = ctx.input.get(8..16) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let is_writable = writable_byte != 0;
        let size = i64::from_le_bytes(size_bytes.try_into().expect("8 bytes"));
        self.create_transfer_memory_storage_impl(
            size,
            !is_writable,
            &ctx.request.copy_handles,
            memory,
        )
    }

    /// `CreateHandleStorage(i64 size, copy_handle tmem) -> IStorage`.
    fn create_handle_storage(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(size_bytes) = ctx.input.get(0..8) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let size = i64::from_le_bytes(size_bytes.try_into().expect("8 bytes"));
        self.create_transfer_memory_storage_impl(size, false, &ctx.request.copy_handles, memory)
    }
}

impl IpcService for ILibraryAppletCreator {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // CreateLibraryApplet(0) and CreateLibraryAppletEx(3) share a handler;
            // the latter's trailing thread id is ignored.
            0 | 3 => self.create_library_applet(ctx.input),
            10 => self.create_storage(ctx.input),
            11 => self.create_transfer_memory_storage(ctx, memory),
            12 => self.create_handle_storage(ctx, memory),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ILibraryAppletAccessor` -- drives one launched library applet.
///
/// The accessor exposes three real waitable events: the applet's
/// [`AppletStateChangedEvent`] (signalled when the applet completes) and the
/// pop-data events for the normal / interactive channels (signalled while output
/// is waiting to be popped).
pub struct ILibraryAppletAccessor {
    applet: Box<dyn IApplet>,
    state_changed: AppletStateChangedEvent,
    pop_out_event: ServiceEvent,
    pop_interactive_out_event: ServiceEvent,
    /// `[22.0.0+]` cmd `170` waitable event copy handle.
    unknown_170_event: ServiceEvent,
    normal_session: AppletSession,
    interactive_session: AppletSession,
    pending: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl ILibraryAppletAccessor {
    /// Creates an accessor for the applet `applet_id`, using `context` for the
    /// applet.
    #[must_use]
    pub fn new(applet_id: AppletId, context: &AppletContext) -> Self {
        let state_changed = AppletStateChangedEvent::new();
        let applet = AppletManager::create(applet_id, state_changed.clone(), context);
        Self {
            applet,
            state_changed,
            pop_out_event: ServiceEvent::new(),
            pop_interactive_out_event: ServiceEvent::new(),
            unknown_170_event: ServiceEvent::new(),
            normal_session: AppletSession::new(),
            interactive_session: AppletSession::new(),
            pending: Vec::new(),
            pending_events: Vec::new(),
        }
    }

    /// Updates the pop-data events to match whether each channel has output
    /// waiting to be popped (they are level-triggered).
    fn refresh_pop_events(&self) {
        set_event(&self.pop_out_event, !self.normal_session.input_is_empty());
        set_event(
            &self.pop_interactive_out_event,
            !self.interactive_session.input_is_empty(),
        );
    }

    /// `Start()` -- runs the applet with the consumer ends of its sessions.
    fn start(&mut self) -> ServiceReply {
        let result = self.applet.start(
            &self.normal_session.consumer(),
            &self.interactive_session.consumer(),
        );
        self.refresh_pop_events();
        ServiceReply {
            result,
            ..ServiceReply::default()
        }
    }

    /// `PushInData` / `PushInteractiveInData` -- push the input object's storage
    /// bytes onto the chosen session. An interactive push also drives the applet's
    /// background protocol via [`IApplet::on_interactive_data`].
    fn push_in_data(&mut self, in_objects: &[&dyn IpcService], interactive: bool) -> ServiceReply {
        let Some(data) = in_objects
            .first()
            .and_then(|object| object.as_any())
            .and_then(|any| any.downcast_ref::<IStorage>())
            .map(IStorage::data)
        else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        if interactive {
            self.interactive_session.push(data);
            self.applet.on_interactive_data(
                &self.normal_session.consumer(),
                &self.interactive_session.consumer(),
            );
        } else {
            self.normal_session.push(data);
        }
        self.refresh_pop_events();
        ServiceReply::ok(vec![])
    }

    /// `PopOutData` / `PopInteractiveOutData` -- pop the next output as a new
    /// `IStorage`, or `NotAvailable` if none is waiting.
    fn pop_out_data(&mut self, interactive: bool) -> ServiceReply {
        let popped = if interactive {
            self.interactive_session.pop()
        } else {
            self.normal_session.pop()
        };
        let reply = match popped {
            Some(data) => {
                self.pending.push(Box::new(IStorage::new(data, false)));
                ServiceReply::ok(vec![])
            }
            None => ServiceReply::err(rc::NOT_AVAILABLE),
        };
        self.refresh_pop_events();
        reply
    }

    /// Stages `event` to be handed back as a copy handle and replies success.
    fn event_reply(&mut self, event: ServiceEvent) -> ServiceReply {
        self.pending_events.push(event);
        ServiceReply::ok(vec![])
    }
}

/// Signals or clears `event` to match `signaled`.
fn set_event(event: &ServiceEvent, signaled: bool) {
    if signaled {
        event.signal();
    } else {
        event.clear();
    }
}

impl IpcService for ILibraryAppletAccessor {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => self.event_reply(self.state_changed.event()), // GetAppletStateChangedEvent
            // IsCompleted(1) -> bool.
            1 => ServiceReply::ok(vec![u8::from(self.state_changed.is_signaled())]),
            105 => self.event_reply(self.pop_out_event.clone()), // GetPopOutDataEvent
            106 => self.event_reply(self.pop_interactive_out_event.clone()), // GetPopInteractiveOutDataEvent
            10 => self.start(),
            // RequestExit(20) / Terminate(25): signal completion.
            20 | 25 => {
                self.state_changed.signal();
                ServiceReply::ok(vec![])
            }
            30 => ServiceReply {
                result: self.applet.get_result(),
                ..ServiceReply::default()
            },
            // SetOutOfFocusApplicationSuspendingEnabled(50) / PresetLibraryAppletGpuTimeSliceZero(60): host-inert.
            50 | 60 => ServiceReply::ok(vec![]),
            // Unknown90(u64[4]): SDK 20+ sends this with all-zero args when an
            // applet is invoked; C# only rejects non-zero values (to learn their
            // meaning), so accept the zero case and flag anything else.
            90 => {
                if ctx.input.iter().take(32).all(|&b| b == 0) {
                    ServiceReply::ok(vec![])
                } else {
                    ServiceReply::err(rc::OBJECT_INVALID)
                }
            }
            101 => self.pop_out_data(false), // PopOutData
            104 => self.pop_out_data(true),  // PopInteractiveOutData
            // NeedsToExitProcess / RequestForAppletToGetForeground: C# returns the
            // am `999` sentinel for both.
            110 | 150 => ServiceReply::err(rc::COMMAND_NOT_SUPPORTED),
            // GetIndirectLayerConsumerHandle() -> u64: a synthetic non-zero consumer
            // handle (the indirect-layer compositor path is not modelled here).
            160 => ServiceReply::ok(1u64.to_le_bytes().to_vec()),
            // [22.0.0+] Unknown170() -> copy_handle (KReadableEvent).
            // Required by Switch 2 SDK 22+ titles (e.g. Nintendo Switch Sports Resort).
            170 => self.event_reply(self.unknown_170_event.clone()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn dispatch_with_in_objects(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
    ) -> ServiceReply {
        match ctx.command_id {
            100 => self.push_in_data(in_objects, false), // PushInData
            103 => self.push_in_data(in_objects, true),  // PushInteractiveInData
            _ => self.dispatch(ctx),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::{ILibraryAppletAccessor, ILibraryAppletCreator};
    use crate::applets::{AppletContext, AppletId, CommonArguments, ShimKind};
    use crate::services::am_storage::IStorage;
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn ctx<'a>(command_id: u32, input: &'a [u8], request: &'a HipcMessage) -> ServiceContext<'a> {
        ServiceContext {
            command_id,
            input,
            request,
        }
    }

    #[test]
    fn applet_round_trip_push_start_pop() {
        let mut accessor =
            ILibraryAppletAccessor::new(AppletId::LibAppletWeb, &AppletContext::new());
        let request = HipcMessage::default();

        // PushInData: the common arguments (new-format-triggering version), then
        // the web arguments (a Web shim). Both go on the normal channel.
        let common = IStorage::new(
            CommonArguments {
                applet_version: 0x8_0000,
                ..CommonArguments::default()
            }
            .to_bytes()
            .to_vec(),
            false,
        );
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&common]);

        let mut web_bytes = vec![0u8; 8];
        web_bytes[4..8].copy_from_slice(&(ShimKind::Web as u32).to_le_bytes());
        let web = IStorage::new(web_bytes, false);
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&web]);

        // Start the applet (it pops the two inputs and pushes its response).
        assert_eq!(accessor.dispatch(&ctx(10, &[], &request)).result, 0);

        // PopOutData vends the response as a new IStorage sub-object.
        assert_eq!(accessor.dispatch(&ctx(101, &[], &request)).result, 0);
        let objects = accessor.take_pending_objects();
        assert_eq!(objects.len(), 1);
        let response = objects[0]
            .as_any()
            .and_then(|any| any.downcast_ref::<IStorage>())
            .expect("output storage")
            .data();
        // The browser's new-format response is 0x2000 bytes.
        assert_eq!(response.len(), 0x2000);
    }

    #[test]
    fn pop_out_data_without_output_is_not_available() {
        let mut accessor = ILibraryAppletAccessor::new(AppletId::Error, &AppletContext::new());
        let request = HipcMessage::default();
        // No data pushed/produced yet.
        assert_eq!(
            accessor.dispatch(&ctx(101, &[], &request)).result,
            super::rc::NOT_AVAILABLE
        );
    }

    #[test]
    fn creator_vends_applet_and_storage_objects() {
        let mut creator = ILibraryAppletCreator::new(AppletContext::new());
        let request = HipcMessage::default();

        // CreateLibraryApplet(Error, mode=0) -> accessor.
        let mut args = Vec::new();
        args.extend_from_slice(&(AppletId::Error as u32).to_le_bytes());
        args.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(creator.dispatch(&ctx(0, &args, &request)).result, 0);
        assert_eq!(creator.take_pending_objects().len(), 1);

        // CreateStorage(0x88) -> IStorage.
        assert_eq!(
            creator
                .dispatch(&ctx(10, &0x88i64.to_le_bytes(), &request))
                .result,
            0
        );
        assert_eq!(creator.take_pending_objects().len(), 1);

        // CreateStorage(0) is rejected.
        assert_eq!(
            creator
                .dispatch(&ctx(10, &0i64.to_le_bytes(), &request))
                .result,
            super::rc::OBJECT_INVALID
        );
    }

    #[test]
    fn accessor_serves_lifecycle_command_table() {
        let request = HipcMessage::default();

        // CreateLibraryAppletEx(Error, mode=0, thread_id=7) vends an accessor too.
        let mut creator = ILibraryAppletCreator::new(AppletContext::new());
        let mut args = (AppletId::Error as u32).to_le_bytes().to_vec();
        args.extend_from_slice(&0u32.to_le_bytes());
        args.extend_from_slice(&7u64.to_le_bytes());
        assert_eq!(creator.dispatch(&ctx(3, &args, &request)).result, 0);
        assert_eq!(creator.take_pending_objects().len(), 1);

        let mut accessor = ILibraryAppletAccessor::new(AppletId::Error, &AppletContext::new());

        // RequestExit(20) signals the state-changed event (observed via cmd 0).
        assert_eq!(accessor.dispatch(&ctx(20, &[], &request)).result, 0);
        assert_eq!(accessor.dispatch(&ctx(0, &[], &request)).result, 0);
        let events = accessor.take_pending_events();
        assert!(events[0].is_signaled(), "RequestExit completes the applet");

        // PresetLibraryAppletGpuTimeSliceZero(60) acks.
        assert_eq!(accessor.dispatch(&ctx(60, &[], &request)).result, 0);

        // Unknown90(90): all-zero args succeed, non-zero is rejected.
        assert_eq!(accessor.dispatch(&ctx(90, &[0u8; 32], &request)).result, 0);
        assert_eq!(
            accessor.dispatch(&ctx(90, &[1u8; 32], &request)).result,
            super::rc::OBJECT_INVALID
        );

        // NeedsToExitProcess(110) / RequestForAppletToGetForeground(150) -> 999.
        assert_eq!(
            accessor.dispatch(&ctx(110, &[], &request)).result,
            super::rc::COMMAND_NOT_SUPPORTED
        );
        assert_eq!(
            accessor.dispatch(&ctx(150, &[], &request)).result,
            super::rc::COMMAND_NOT_SUPPORTED
        );

        // GetIndirectLayerConsumerHandle(160) -> a non-zero u64 handle.
        let handle = accessor.dispatch(&ctx(160, &[], &request)).output;
        assert_ne!(u64::from_le_bytes(handle[0..8].try_into().unwrap()), 0);

        // [22.0.0+] Unknown170(170) -> 1 copy handle (waitable event).
        assert_eq!(accessor.dispatch(&ctx(170, &[], &request)).result, 0);
        assert_eq!(accessor.take_pending_events().len(), 1);
    }

    #[test]
    fn push_interactive_in_data_drives_the_inline_keyboard() {
        let context = AppletContext::new().with_keyboard_text("Test".to_owned());
        let mut accessor = ILibraryAppletAccessor::new(AppletId::SoftwareKeyboard, &context);
        let request = HipcMessage::default();

        // PushInData the launch params, then the inline-mode config (8 bytes).
        let launch = IStorage::new(vec![], false);
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&launch]);
        let config = IStorage::new(vec![0u8; 8], false);
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&config]);

        // Start: inline mode, no immediate completion.
        assert_eq!(accessor.dispatch(&ctx(10, &[], &request)).result, 0);

        // PushInteractiveInData a Calc(Initialize) -> the accessor invokes the
        // applet's interactive handler, which queues the inline responses.
        let mut calc = vec![0u8; 4 + 64];
        calc[0..4].copy_from_slice(&0xAu32.to_le_bytes()); // request: Calc
        calc[12..20].copy_from_slice(&1u64.to_le_bytes()); // Flags: Initialize
        let calc_storage = IStorage::new(calc, false);
        accessor.dispatch_with_in_objects(&ctx(103, &[], &request), &[&calc_storage]);

        // PopInteractiveOutData vends the FinishedInitialize response (code 0).
        assert_eq!(accessor.dispatch(&ctx(104, &[], &request)).result, 0);
        let objects = accessor.take_pending_objects();
        assert_eq!(objects.len(), 1);
        let response = objects[0]
            .as_any()
            .and_then(|any| any.downcast_ref::<IStorage>())
            .expect("response storage")
            .data();
        assert_eq!(&response[4..8], &0u32.to_le_bytes()); // FinishedInitialize
    }

    #[test]
    fn applet_events_are_real_and_track_completion_and_output() {
        let mut accessor =
            ILibraryAppletAccessor::new(AppletId::LibAppletWeb, &AppletContext::new());
        let request = HipcMessage::default();

        // GetAppletStateChangedEvent stages the real (unsignalled) event.
        accessor.dispatch(&ctx(0, &[], &request));
        let state_event = accessor.take_pending_events().pop().expect("state event");
        assert!(!state_event.is_signaled());

        // Push the browser applet's inputs, then Start.
        let common = IStorage::new(
            CommonArguments {
                applet_version: 0x8_0000,
                ..CommonArguments::default()
            }
            .to_bytes()
            .to_vec(),
            false,
        );
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&common]);
        let mut web_bytes = vec![0u8; 8];
        web_bytes[4..8].copy_from_slice(&(ShimKind::Web as u32).to_le_bytes());
        let web = IStorage::new(web_bytes, false);
        accessor.dispatch_with_in_objects(&ctx(100, &[], &request), &[&web]);
        accessor.dispatch(&ctx(10, &[], &request)); // Start

        // The applet completed -> the real state event is signalled.
        assert!(state_event.is_signaled());

        // The pop-out-data event is signalled while output waits...
        accessor.dispatch(&ctx(105, &[], &request)); // GetPopOutDataEvent
        let pop_event = accessor.take_pending_events().pop().expect("pop event");
        assert!(pop_event.is_signaled());
        // ...and cleared once the output is drained.
        accessor.dispatch(&ctx(101, &[], &request)); // PopOutData
        assert!(!pop_event.is_signaled());
    }

    #[test]
    fn creator_builds_transfer_memory_and_handle_storages() {
        use crate::sf::service::RequestMemory;

        struct MockMem {
            handle: i32,
            va: u64,
            bytes: Vec<u8>,
        }
        impl RequestMemory for MockMem {
            fn read(&self, address: u64, size: usize) -> Vec<u8> {
                if address == self.va {
                    let mut out = self.bytes[..size.min(self.bytes.len())].to_vec();
                    out.resize(size, 0);
                    out
                } else {
                    vec![0; size]
                }
            }
            fn resolve_transfer_memory(&self, handle: i32) -> Option<(u64, u64)> {
                (handle == self.handle).then_some((self.va, self.bytes.len() as u64))
            }
        }

        let mem = MockMem {
            handle: 0x1_0007,
            va: 0x2000_0000,
            bytes: b"HELLO_SWKBD_WORK".to_vec(),
        };
        let mut creator = ILibraryAppletCreator::new(AppletContext::new());
        let request = HipcMessage {
            copy_handles: vec![0x1_0007],
            ..HipcMessage::default()
        };

        // CreateTransferMemoryStorage(is_writable=false, size=16, copy_handle=0x10007)
        let mut args11 = [0u8; 16];
        args11[0] = 0; // read-only
        args11[8..16].copy_from_slice(&16i64.to_le_bytes());
        assert_eq!(
            creator
                .dispatch_with_memory(&ctx(11, &args11, &request), &[], Some(&mem))
                .result,
            0
        );
        let obj = creator.take_pending_objects().pop().expect("tmem storage");
        let st = obj
            .as_any()
            .and_then(|a| a.downcast_ref::<IStorage>())
            .expect("IStorage");
        assert_eq!(st.data(), b"HELLO_SWKBD_WORK");

        // CreateHandleStorage(size=5, copy_handle=0x10007)
        assert_eq!(
            creator
                .dispatch_with_memory(&ctx(12, &5i64.to_le_bytes(), &request), &[], Some(&mem))
                .result,
            0
        );
        let obj2 = creator
            .take_pending_objects()
            .pop()
            .expect("handle storage");
        let st2 = obj2
            .as_any()
            .and_then(|a| a.downcast_ref::<IStorage>())
            .expect("IStorage");
        assert_eq!(st2.data(), b"HELLO");

        // Unknown handle rejected with OBJECT_INVALID.
        let bad_req = HipcMessage {
            copy_handles: vec![0x9999],
            ..HipcMessage::default()
        };
        assert_eq!(
            creator
                .dispatch_with_memory(&ctx(11, &args11, &bad_req), &[], Some(&mem))
                .result,
            super::rc::OBJECT_INVALID
        );
    }
}
