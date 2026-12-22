// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The applet controller sub-interfaces vended by the applet proxies:
//! `ISelfController`, `IAudioController`, `IWindowController`,
//! `IDisplayController` and `IDebugFunctions`.
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Am.AppletAE.AllSystemAppletProxiesService`
//! `SystemAppletProxy.{ISelfController,IAudioController,IWindowController,
//! IDisplayController,IDebugFunctions}`. These are reached through the
//! [`crate::services::am_proxy`] chain (`GetSelfController` / `GetAudioController`
//! / `GetWindowController` / `GetDisplayController` / `GetDebugFunctions`).

use std::sync::Arc;

use crate::services::UNKNOWN_COMMAND;
use crate::services::display::SharedDisplay;
use crate::services::gsv::{GsvBridge, GsvUserSession, NvDrvFactory};
use crate::sf::event::ServiceEvent;
use crate::sf::memory::{MemorySource, ServiceMemory};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// am result codes (module 128) used by the controllers.
mod rc {
    use crate::services::result;
    /// A capture buffer was released without first being acquired.
    pub const BUFFER_NOT_ACQUIRED: u32 = result(128, 504);
    /// A capture buffer was acquired while already held.
    pub const BUFFER_ALREADY_ACQUIRED: u32 = result(128, 505);
    /// A command argument was out of range.
    pub const INVALID_PARAMETERS: u32 = result(128, 506);
    /// `LeaveFatalSection` was called more times than `EnterFatalSection`.
    pub const UNBALANCED_FATAL_SECTION: u32 = result(128, 512);
    /// The command is not implemented (e.g. system buffer sharing).
    pub const NOT_IMPLEMENTED: u32 = result(128, 998);
}

fn read_bool(input: &[u8]) -> bool {
    input.first().copied().unwrap_or(0) != 0
}

fn read_u32(input: &[u8]) -> u32 {
    input
        .get(0..4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

fn read_i32(input: &[u8]) -> i32 {
    input
        .get(0..4)
        .map_or(0, |b| i32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// Size of the applet screenshot capture buffer (upstream `AppletCaptureBufferSize`).
pub const APPLET_CAPTURE_BUFFER_SIZE: usize = 0x0038_4000;

/// The applet screenshot capture buffer: the fixed, system-wide region an applet
/// acquires a transfer-memory handle to (upstream `AppletCaptureBufferTransfer`).
///
/// It is zero-filled: no screenshot content is rendered into it, exactly as
/// upstream's HLE path leaves the backing storage zeroed (its
/// `TakeScreenShotOfOwnLayer` likewise never populates the region). The handle the
/// guest receives is real and backs a region of the correct size -- only the
/// capture *feature* (writing pixels into the buffer) is absent, which is
/// orthogonal to the handle.
struct CaptureBuffer;

impl MemorySource for CaptureBuffer {
    fn read(&self) -> Vec<u8> {
        vec![0u8; APPLET_CAPTURE_BUFFER_SIZE]
    }

    fn is_static(&self) -> bool {
        true
    }

    fn copy_into(&self, dst: &mut [u8]) {
        let n = APPLET_CAPTURE_BUFFER_SIZE.min(dst.len());
        dst[..n].fill(0);
    }
}

/// Build the system-wide applet capture buffer as a transfer-memory region.
///
/// A real boot creates one and shares it across every [`IDisplayController`],
/// matching upstream's single `Device.System.AppletCaptureBufferTransfer`.
#[must_use]
pub fn applet_capture_buffer() -> ServiceMemory {
    ServiceMemory::transfer(Arc::new(CaptureBuffer))
}

fn read_f32(input: &[u8], offset: usize) -> Option<f32> {
    input
        .get(offset..offset + 4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// `ISelfController` -- an applet's control over its own lifecycle, screenshot /
/// focus / sleep behaviour, and managed display layers.
///
/// Only the state that is read back over IPC is stored (the fatal-section depth,
/// the idle-time-detection extension and the auto-sleep flag); the many
/// notification / permission setters are accepted and acknowledged but have no
/// observable effect (matching upstream, where those fields are written but never
/// read). The two kernel events are real waitable [`ServiceEvent`]s.
pub struct ISelfController {
    fatal_section_count: u32,
    idle_time_detection_extension: u32,
    auto_sleep_disabled: bool,
    displays: SharedDisplay,
    nvdrv_factory: Option<NvDrvFactory>,
    gsv_bridge: Option<Arc<GsvBridge>>,
    library_applet_launchable_event: ServiceEvent,
    accumulated_suspended_tick_changed_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    pending_sessions: Vec<Box<dyn IpcService>>,
}

impl ISelfController {
    /// Create the controller, creating managed display layers on the `displays`
    /// compositor shared with `vi`.
    #[must_use]
    pub fn new(displays: SharedDisplay) -> Self {
        Self {
            fatal_section_count: 0,
            idle_time_detection_extension: 0,
            auto_sleep_disabled: false,
            displays,
            nvdrv_factory: None,
            gsv_bridge: None,
            library_applet_launchable_event: ServiceEvent::new(),
            accumulated_suspended_tick_changed_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            pending_sessions: Vec::new(),
        }
    }

    /// Attach the host's shared `nvdrv` session factory for Switch 2 `GSV`.
    #[must_use]
    pub fn with_nvdrv_factory(mut self, factory: NvDrvFactory) -> Self {
        self.nvdrv_factory = Some(factory);
        self
    }

    /// Attach the host's Switch 2 [`GsvBridge`] for GPU VA mapping & syncpt SHM.
    #[must_use]
    pub fn with_gsv_bridge(mut self, bridge: Arc<GsvBridge>) -> Self {
        self.gsv_bridge = Some(bridge);
        self
    }

    /// `EnterFatalSection()` -- increment the fatal-section depth.
    fn enter_fatal_section(&mut self) -> ServiceReply {
        self.fatal_section_count += 1;
        ServiceReply::ok(vec![])
    }

    /// `LeaveFatalSection()` -- decrement the depth, erroring if already zero.
    fn leave_fatal_section(&mut self) -> ServiceReply {
        if self.fatal_section_count == 0 {
            return ServiceReply::err(rc::UNBALANCED_FATAL_SECTION);
        }
        self.fatal_section_count -= 1;
        ServiceReply::ok(vec![])
    }

    /// Create a managed display layer on the shared compositor, returning its id
    /// (a real `vi` layer on the internal display).
    fn create_managed_layer(&self) -> u64 {
        self.displays.lock().create_managed_layer()
    }

    /// Signals `event` and stages it to be handed back as a copy handle (both
    /// self-controller events are signalled when the guest fetches their handle,
    /// matching upstream).
    fn event_reply(&mut self, event: ServiceEvent) -> ServiceReply {
        event.signal();
        self.pending_events.push(event);
        ServiceReply::ok(vec![])
    }
}

impl IpcService for ISelfController {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Commands with no observable HLE state, all replying success:
            //   0/1/2   Exit / LockExit / UnlockExit
            //   10..=14 SetScreenShotPermission / Set{Operation,Performance}Mode-
            //           ChangedNotification / SetFocusHandlingMode / SetRestart-
            //           MessageEnabled
            //   16      SetOutOfFocusSuspendingEnabled
            //   19      SetScreenShotImageOrientation
            //   50      SetHandlesRequestToDisplay
            //   65      ReportUserIsActive
            //   100     SetAlbumImageTakenNotificationEnabled
            //   130     SetRecordVolumeMuted
            // (the setters' values are write-only on hardware too -- never read).
            0..=2
            | 10..=16
            | 19
            | 20
            | 50
            | 51
            | 60
            | 61
            | 64
            | 65
            | 72
            | 100
            | 110
            | 130
            | 2100
            | 2200
            | 2300
            | 2400..=2402 => ServiceReply::ok(vec![]),
            // Switch 2 GetGraphicsSupervisor(2000) -> standalone TIPC GsvUserSession copy handle.
            2000 => {
                let mut gsv = GsvUserSession::new(self.displays.clone());
                if let Some(ref factory) = self.nvdrv_factory {
                    gsv = gsv.with_nvdrv_factory(Arc::clone(factory));
                }
                if let Some(ref bridge) = self.gsv_bridge {
                    gsv = gsv.with_bridge(Arc::clone(bridge));
                }
                self.pending_sessions.push(Box::new(gsv));
                ServiceReply::ok(vec![])
            }
            3 => self.enter_fatal_section(),
            4 => self.leave_fatal_section(),
            // GetLibraryAppletLaunchableEvent (9) -> handle<copy>.
            9 => self.event_reply(self.library_applet_launchable_event.clone()),
            // CreateManagedDisplayLayer() -> u64 layer_id.
            40 => ServiceReply::ok(self.create_managed_layer().to_le_bytes().to_vec()),
            // IsSystemBufferSharingEnabled() -- disabled here.
            41 => ServiceReply::err(rc::NOT_IMPLEMENTED),
            // CreateManagedDisplaySeparableLayer() -> (u64 display, u64 recording).
            44 => {
                let mut out = self.create_managed_layer().to_le_bytes().to_vec();
                out.extend_from_slice(&self.create_managed_layer().to_le_bytes());
                ServiceReply::ok(out)
            }
            // SetIdleTimeDetectionExtension(u32).
            62 => {
                self.idle_time_detection_extension = read_u32(ctx.input);
                ServiceReply::ok(vec![])
            }
            // GetIdleTimeDetectionExtension() -> u32.
            63 => ServiceReply::ok(self.idle_time_detection_extension.to_le_bytes().to_vec()),
            // GetCurrentIlluminance(66) -> f32 lux (ambient daylight).
            66 => ServiceReply::ok(10_000f32.to_le_bytes().to_vec()),
            // IsIlluminanceAvailable() -> bool (always available).
            67 => ServiceReply::ok(vec![1]),
            // SetAutoSleepDisabled(u8).
            68 => {
                self.auto_sleep_disabled = read_bool(ctx.input);
                ServiceReply::ok(vec![])
            }
            // IsAutoSleepDisabled() -> u8.
            69 => ServiceReply::ok(vec![u8::from(self.auto_sleep_disabled)]),
            // GetCurrentIlluminanceEx() -> (s32 over_limit, f32 lux). 10K lux is
            // ambient daylight.
            71 => {
                let mut out = 1i32.to_le_bytes().to_vec();
                out.extend_from_slice(&10_000f32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // SetWirelessPriorityMode(s32) -- Default/OptimizedForWlan/Unknown2.
            80 => {
                if read_i32(ctx.input) > 2 {
                    return ServiceReply::err(rc::INVALID_PARAMETERS);
                }
                ServiceReply::ok(vec![])
            }
            // GetAccumulatedSuspendedTickValue(90) / GetAppletResourceUserIdOfCallerApplet(140) -> u64 (0).
            90 | 140 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            // GetAccumulatedSuspendedTickChangedEvent() -> handle<copy>.
            91 => self.event_reply(self.accumulated_suspended_tick_changed_event.clone()),
            // SaveCurrentScreenshot(s32 album_report_option).
            120 => {
                if read_i32(ctx.input) > 3 {
                    return ServiceReply::err(rc::INVALID_PARAMETERS);
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn take_pending_copy_sessions(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_sessions)
    }
}

/// `IAudioController` -- the applet master-volume controller.
///
/// Tracks the expected master volumes the applet was told to present at (upstream
/// discards them and always reports `1.0`; tracking the real values is strictly
/// more faithful).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IAudioController {
    main_applet_volume: f32,
    library_applet_volume: f32,
    transparent_volume_rate: f32,
}

impl Default for IAudioController {
    fn default() -> Self {
        Self {
            main_applet_volume: 1.0,
            library_applet_volume: 1.0,
            transparent_volume_rate: 0.0,
        }
    }
}

impl IAudioController {
    /// Create the controller at the default master volumes (`1.0`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl IpcService for IAudioController {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // SetExpectedMasterVolume(f32 main, f32 library).
            0 => {
                let (Some(main), Some(library)) = (read_f32(ctx.input, 0), read_f32(ctx.input, 4))
                else {
                    return ServiceReply::err(UNKNOWN_COMMAND);
                };
                self.main_applet_volume = main;
                self.library_applet_volume = library;
                ServiceReply::ok(vec![])
            }
            // GetMainAppletExpectedMasterVolume() -> f32.
            1 => ServiceReply::ok(self.main_applet_volume.to_le_bytes().to_vec()),
            // GetLibraryAppletExpectedMasterVolume() -> f32.
            2 => ServiceReply::ok(self.library_applet_volume.to_le_bytes().to_vec()),
            // ChangeMainAppletMasterVolume(f32 volume, u64 fade_time_ns): the fade
            // is applied instantly here.
            3 => {
                let Some(volume) = read_f32(ctx.input, 0) else {
                    return ServiceReply::err(UNKNOWN_COMMAND);
                };
                self.main_applet_volume = volume;
                ServiceReply::ok(vec![])
            }
            // SetTransparentVolumeRate(f32).
            4 => {
                let Some(rate) = read_f32(ctx.input, 0) else {
                    return ServiceReply::err(UNKNOWN_COMMAND);
                };
                self.transparent_volume_rate = rate;
                ServiceReply::ok(vec![])
            }
            // GetAppletResourceUserIdOfCallerApplet(140) -> u64 (0).
            140 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IWindowController` -- reports the applet resource user id and acquires
/// foreground rights.
pub struct IWindowController {
    applet_resource_user_id: u64,
}

impl IWindowController {
    /// Create the controller reporting `applet_resource_user_id`.
    #[must_use]
    pub const fn new(applet_resource_user_id: u64) -> Self {
        Self {
            applet_resource_user_id,
        }
    }
}

impl IpcService for IWindowController {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetAppletResourceUserId() -> nn::applet::AppletResourceUserId (i64).
            1 => ServiceReply::ok(self.applet_resource_user_id.to_le_bytes().to_vec()),
            // AcquireForegroundRights(10) / ReleaseForegroundRights(11) /
            // RejectToChangeIntoBackground(12) / SetAppletWindowVisibility(20) /
            // SetAppletGpuTimeSlice(21).
            10..=12 | 20 | 21 => ServiceReply::ok(vec![]),
            // GetAppletResourceUserIdOfCallerApplet(140) -> u64 (0).
            140 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IDisplayController` -- the applet capture-buffer (screenshot) controller.
///
/// Tracks whether the last-application and caller-applet capture buffers are
/// acquired; acquiring one hands the guest a real transfer-memory handle to the
/// shared [`applet_capture_buffer`] (a region of the correct size, zero-filled
/// until a screenshot is rendered into it).
pub struct IDisplayController {
    last_application_capture_buffer_acquired: bool,
    caller_applet_capture_buffer_acquired: bool,
    capture_buffer: ServiceMemory,
    pending: Vec<ServiceMemory>,
}

impl IDisplayController {
    /// Create the controller over the system-wide `capture_buffer`, with no buffer
    /// acquired yet.
    #[must_use]
    pub const fn new(capture_buffer: ServiceMemory) -> Self {
        Self {
            last_application_capture_buffer_acquired: false,
            caller_applet_capture_buffer_acquired: false,
            capture_buffer,
            pending: Vec::new(),
        }
    }

    /// Acquire a capture buffer, replying `(b8 acquired, handle<copy>)` with a real
    /// handle to the shared capture buffer; errors if it is already held.
    fn acquire(&mut self, last_application: bool) -> ServiceReply {
        let already = if last_application {
            self.last_application_capture_buffer_acquired
        } else {
            self.caller_applet_capture_buffer_acquired
        };
        if already {
            return ServiceReply::err(rc::BUFFER_ALREADY_ACQUIRED);
        }
        if last_application {
            self.last_application_capture_buffer_acquired = true;
        } else {
            self.caller_applet_capture_buffer_acquired = true;
        }
        // The server registers this and appends the real copy handle to the reply.
        self.pending.push(self.capture_buffer.clone());
        ServiceReply {
            result: 0,
            output: vec![1],
            ..ServiceReply::default()
        }
    }

    /// Release a capture buffer; errors if it was not acquired.
    fn release(&mut self, last_application: bool) -> ServiceReply {
        let acquired = if last_application {
            &mut self.last_application_capture_buffer_acquired
        } else {
            &mut self.caller_applet_capture_buffer_acquired
        };
        if *acquired {
            *acquired = false;
            ServiceReply::ok(vec![])
        } else {
            ServiceReply::err(rc::BUFFER_NOT_ACQUIRED)
        }
    }
}

impl IpcService for IDisplayController {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // TakeScreenShotOfOwnLayer(b8, s32).
            8 => ServiceReply::ok(vec![]),
            11 => self.release(true),
            15 => self.release(false),
            16 => self.acquire(true),
            18 => self.acquire(false),
            // GetAppletResourceUserIdOfCallerApplet(140) -> u64 (0).
            140 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending)
    }
}

/// `IDebugFunctions` -- the applet debug interface (no production commands).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IDebugFunctions;

impl IDebugFunctions {
    /// Create the debug interface.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for IDebugFunctions {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        APPLET_CAPTURE_BUFFER_SIZE, IAudioController, IDisplayController, ISelfController,
        IWindowController, applet_capture_buffer,
    };
    use crate::services::display::{DisplayManager, SharedDisplay};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::memory::MemoryKind;
    use crate::sf::service::{IpcService, ServiceContext, ServiceReply};
    use parking_lot::Mutex;
    use std::sync::Arc;

    /// A fresh shared display compositor for the self-controller tests.
    fn shared_display() -> SharedDisplay {
        Arc::new(Mutex::new(DisplayManager::new()))
    }

    fn call(svc: &mut dyn IpcService, command_id: u32, input: &[u8]) -> ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    #[test]
    fn self_controller_fatal_section_balances() {
        let mut sc = ISelfController::new(shared_display());
        // Leaving without entering is unbalanced.
        assert_eq!(
            call(&mut sc, 4, &[]).result,
            super::rc::UNBALANCED_FATAL_SECTION
        );
        assert_eq!(call(&mut sc, 3, &[]).result, 0); // enter
        assert_eq!(call(&mut sc, 3, &[]).result, 0); // enter (depth 2)
        assert_eq!(call(&mut sc, 4, &[]).result, 0); // leave
        assert_eq!(call(&mut sc, 4, &[]).result, 0); // leave (depth 0)
        assert_eq!(
            call(&mut sc, 4, &[]).result,
            super::rc::UNBALANCED_FATAL_SECTION
        );
    }

    #[test]
    fn self_controller_managed_layers_are_real_shared_compositor_layers() {
        let displays = shared_display();
        let mut sc = ISelfController::new(Arc::clone(&displays));

        // CreateManagedDisplayLayer (40) creates real layers on the compositor.
        assert_eq!(call(&mut sc, 40, &[]).output, 1u64.to_le_bytes());
        assert_eq!(call(&mut sc, 40, &[]).output, 2u64.to_le_bytes());

        // CreateManagedDisplaySeparableLayer (44) returns two ids (display, recording).
        let separable = call(&mut sc, 44, &[]).output;
        assert_eq!(separable.len(), 16);
        assert_eq!(&separable[0..8], &3u64.to_le_bytes());
        assert_eq!(&separable[8..16], &4u64.to_le_bytes());

        // A second controller sharing the compositor continues the sequence...
        let mut sc2 = ISelfController::new(Arc::clone(&displays));
        assert_eq!(call(&mut sc2, 40, &[]).output, 5u64.to_le_bytes());

        // ...and the layers are real (registered in the shared display manager).
        assert_eq!(displays.lock().layer_count(), 5);
    }

    #[test]
    fn self_controller_read_back_state_and_validation() {
        let mut sc = ISelfController::new(shared_display());

        // Idle-time-detection extension round-trips.
        assert_eq!(call(&mut sc, 62, &7u32.to_le_bytes()).result, 0);
        assert_eq!(call(&mut sc, 63, &[]).output, 7u32.to_le_bytes());

        // Auto-sleep flag round-trips.
        assert_eq!(call(&mut sc, 68, &[1]).result, 0);
        assert_eq!(call(&mut sc, 69, &[]).output, vec![1]);

        // Illuminance is always available; GetCurrentIlluminanceEx is (s32, f32).
        assert_eq!(call(&mut sc, 67, &[]).output, vec![1]);
        let illuminance = call(&mut sc, 71, &[]).output;
        assert_eq!(&illuminance[0..4], &1i32.to_le_bytes());
        assert_eq!(&illuminance[4..8], &10_000f32.to_le_bytes());

        // Out-of-range wireless priority / album report options are rejected.
        assert_eq!(
            call(&mut sc, 80, &3i32.to_le_bytes()).result,
            super::rc::INVALID_PARAMETERS
        );
        assert_eq!(call(&mut sc, 80, &2i32.to_le_bytes()).result, 0);
        assert_eq!(
            call(&mut sc, 120, &4i32.to_le_bytes()).result,
            super::rc::INVALID_PARAMETERS
        );
        assert_eq!(call(&mut sc, 120, &0i32.to_le_bytes()).result, 0);

        // System buffer sharing is reported not-implemented (as on hardware).
        assert_eq!(call(&mut sc, 41, &[]).result, super::rc::NOT_IMPLEMENTED);

        // The kernel-event commands stage a real (signalled) waitable event the
        // server hands back as a handle.
        assert_eq!(call(&mut sc, 9, &[]).result, 0);
        let launchable = sc.take_pending_events();
        assert_eq!(launchable.len(), 1);
        assert!(launchable[0].is_signaled());
        assert_eq!(call(&mut sc, 91, &[]).result, 0);
        assert_eq!(sc.take_pending_events().len(), 1);

        // GetAccumulatedSuspendedTickValue is zero (never suspended here).
        assert_eq!(call(&mut sc, 90, &[]).output, 0u64.to_le_bytes());
    }

    #[test]
    fn audio_controller_tracks_master_volumes() {
        let mut ac = IAudioController::new();
        // Defaults to 1.0 before anything is set (matching the hardware default).
        assert_eq!(call(&mut ac, 1, &[]).output, 1.0f32.to_le_bytes());
        assert_eq!(call(&mut ac, 2, &[]).output, 1.0f32.to_le_bytes());

        // SetExpectedMasterVolume(main=0.5, library=0.25) is read back.
        let mut args = Vec::new();
        args.extend_from_slice(&0.5f32.to_le_bytes());
        args.extend_from_slice(&0.25f32.to_le_bytes());
        assert_eq!(call(&mut ac, 0, &args).result, 0);
        assert_eq!(call(&mut ac, 1, &[]).output, 0.5f32.to_le_bytes());
        assert_eq!(call(&mut ac, 2, &[]).output, 0.25f32.to_le_bytes());

        // ChangeMainAppletMasterVolume(0.75, fade) updates only the main volume.
        let mut change = Vec::new();
        change.extend_from_slice(&0.75f32.to_le_bytes());
        change.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(call(&mut ac, 3, &change).result, 0);
        assert_eq!(call(&mut ac, 1, &[]).output, 0.75f32.to_le_bytes());
        assert_eq!(call(&mut ac, 2, &[]).output, 0.25f32.to_le_bytes());
    }

    #[test]
    fn window_controller_reports_applet_resource_user_id() {
        let mut wc = IWindowController::new(0x1234);
        assert_eq!(call(&mut wc, 1, &[]).output, 0x1234u64.to_le_bytes());
        assert_eq!(call(&mut wc, 10, &[]).result, 0);
    }

    #[test]
    fn display_controller_capture_buffer_state_machine() {
        let mut dc = IDisplayController::new(applet_capture_buffer());

        // Releasing an unacquired buffer errors.
        assert_eq!(
            call(&mut dc, 11, &[]).result,
            super::rc::BUFFER_NOT_ACQUIRED
        );

        // Acquire returns the bool and stages the real capture buffer for the
        // server to hand back as a copy handle.
        let acquired = call(&mut dc, 16, &[]);
        assert_eq!(acquired.result, 0);
        assert_eq!(acquired.output, vec![1]);
        let staged = dc.take_pending_memories();
        assert_eq!(staged.len(), 1);
        // It is a real transfer-memory region of the correct (upstream) size.
        assert_eq!(staged[0].kind(), MemoryKind::Transfer);
        assert_eq!(staged[0].read().len(), APPLET_CAPTURE_BUFFER_SIZE);

        // Acquiring again (without releasing) errors.
        assert_eq!(
            call(&mut dc, 16, &[]).result,
            super::rc::BUFFER_ALREADY_ACQUIRED
        );

        // Release succeeds, then a second release errors again.
        assert_eq!(call(&mut dc, 11, &[]).result, 0);
        assert_eq!(
            call(&mut dc, 11, &[]).result,
            super::rc::BUFFER_NOT_ACQUIRED
        );

        // The caller-applet buffer (15/18) is tracked independently and also stages
        // a real handle on acquire.
        assert_eq!(call(&mut dc, 18, &[]).result, 0);
        assert_eq!(dc.take_pending_memories().len(), 1);
        assert_eq!(call(&mut dc, 15, &[]).result, 0);
    }
}
