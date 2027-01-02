// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `am` -- the applet manager: applet lifecycle, focus/operation state, and
//! application functions.
//!
//! The core is [`AppletStateMachine`]: the message queue plus focus, operation
//! and performance state that drive an applet's lifecycle. [`CommonStateGetter`]
//! exposes that state over IPC (the `ICommonStateGetter` interface), and
//! [`ApplicationFunctions`] the `IApplicationFunctions` interface (launch
//! parameters, language, run notification). Mirrors C#
//! `Ryujinx.HLE.HOS.Services.Am`.
//!
//! These are vended as sub-interface objects from the applet proxies in
//! [`crate::services::am_proxy`] (`appletOE`/`appletAE` ->
//! `OpenXxxProxy` -> `GetCommonStateGetter` / `GetApplicationFunctions`),
//! backed by a shared [`AppletStateMachine`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::services::UNKNOWN_COMMAND;
use crate::services::am_storage::IStorage;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Build the preselected-user launch parameter (port of C# `StorageHelper.MakeLaunchParams`).
///
/// A 0x88-byte block of a magic, the `IsAccountSelected` flag (1), then the
/// 128-bit account user id. A game reads it via `PopLaunchParameter` to learn
/// which account launched it.
#[must_use]
pub fn make_launch_params(user: u128) -> Vec<u8> {
    const LAUNCH_PARAMS_MAGIC: u32 = 0xc794_97ca;
    let mut out = vec![0u8; 0x88];
    out[0..4].copy_from_slice(&LAUNCH_PARAMS_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&1u32.to_le_bytes()); // IsAccountSelected
    out[8..24].copy_from_slice(&user.to_le_bytes());
    out
}

/// How `IApplicationFunctions::ExecuteProgram` selects the next program to launch
/// (mirrors C# `Ryujinx.Horizon.Sdk.Am.Types.ProgramSpecifyKind`).
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ProgramSpecifyKind {
    /// Switch to the multi-program title's sub-program at `value` (`id_offset`).
    ExecuteProgram = 0,
    /// Launch a sub-application program (rare; treated as execute).
    SubApplicationProgram = 1,
    /// Restart the currently running program index.
    RestartProgram = 2,
}

impl ProgramSpecifyKind {
    /// Convert a raw CMIF `u32` into a [`ProgramSpecifyKind`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::ExecuteProgram),
            1 => Some(Self::SubApplicationProgram),
            2 => Some(Self::RestartProgram),
            _ => None,
        }
    }
}

/// Persistent user-channel storage stack and program-relaunch state.
///
/// Shared across sub-program launches within a multi-program title (e.g.
/// *Super Mario 3D All-Stars*). Mirrors C#
/// `Ryujinx.Horizon.Sdk.Am.UserChannelPersistence`.
#[derive(Debug)]
pub struct UserChannelPersistence {
    user_channel_storages: Vec<Vec<u8>>,
    previous_index: i32,
    index: i32,
    kind: ProgramSpecifyKind,
    should_restart: bool,
    restart_trigger: Option<Arc<AtomicBool>>,
}

impl Default for UserChannelPersistence {
    fn default() -> Self {
        Self::new()
    }
}

impl UserChannelPersistence {
    /// Create a fresh persistence state at program index `0` (`previous_index = -1`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            user_channel_storages: Vec::new(),
            previous_index: -1,
            index: 0,
            kind: ProgramSpecifyKind::ExecuteProgram,
            should_restart: false,
            restart_trigger: None,
        }
    }

    /// Attach the running session's cooperative stop flag so calling
    /// [`execute_program`](Self::execute_program) terminates the current guest
    /// immediately so the host can relaunch the requested sub-program.
    pub fn set_restart_trigger(&mut self, trigger: Option<Arc<AtomicBool>>) {
        self.restart_trigger = trigger;
    }

    /// Clear all queued user-channel storage payloads (`ClearUserChannel`, cmd 121).
    pub fn clear(&mut self) {
        self.user_channel_storages.clear();
    }

    /// Push a storage payload onto the LIFO user-channel stack
    /// (`UnpopToUserChannel`, cmd 122).
    pub fn push(&mut self, data: Vec<u8>) {
        self.user_channel_storages.push(data);
    }

    /// Pop the top storage payload from the LIFO user-channel stack
    /// (`PopLaunchParameter(UserChannel)`, cmd 1).
    pub fn pop(&mut self) -> Option<Vec<u8>> {
        self.user_channel_storages.pop()
    }

    /// Whether the user-channel stack is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.user_channel_storages.is_empty()
    }

    /// The program index that launched the current program (`-1` on initial boot;
    /// returned by `GetPreviousProgramIndex`, cmd 123).
    #[must_use]
    pub const fn previous_index(&self) -> i32 {
        self.previous_index
    }

    /// The active/requested program index (`0` on initial boot).
    #[must_use]
    pub const fn index(&self) -> i32 {
        self.index
    }

    /// The most recent [`ProgramSpecifyKind`] passed to [`execute_program`](Self::execute_program).
    #[must_use]
    pub const fn kind(&self) -> ProgramSpecifyKind {
        self.kind
    }

    /// Whether the guest requested a program relaunch.
    #[must_use]
    pub const fn should_restart(&self) -> bool {
        self.should_restart
    }

    /// Atomically consume and clear `should_restart`, returning the requested
    /// program index if a relaunch was pending.
    pub const fn take_pending_restart(&mut self) -> Option<usize> {
        if self.should_restart {
            self.should_restart = false;
            #[allow(clippy::cast_sign_loss)]
            Some(if self.index < 0 {
                0
            } else {
                self.index as usize
            })
        } else {
            None
        }
    }

    /// Record a guest `ExecuteProgram(kind, value)` (cmd 120) or
    /// `CreateApplicationAndRequestToStart(0)` (cmd 12) request and signal the
    /// active session's stop flag so the host relaunches immediately.
    pub fn execute_program(&mut self, kind: ProgramSpecifyKind, value: u64) {
        self.kind = kind;
        self.previous_index = self.index;
        self.should_restart = true;

        match kind {
            ProgramSpecifyKind::ExecuteProgram | ProgramSpecifyKind::SubApplicationProgram => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                {
                    self.index = value as i32;
                }
            }
            ProgramSpecifyKind::RestartProgram => {}
        }

        if let Some(ref trigger) = self.restart_trigger {
            trigger.store(true, Ordering::Release);
        }
    }
}

/// Shared handle to [`UserChannelPersistence`] threaded across `ApplicationFunctions`
/// and the host emulator relaunch loop.
pub type SharedUserChannelPersistence = Arc<Mutex<UserChannelPersistence>>;

/// Shared slot for the loaded title's NACP account-save `(data, journal)` sizes,
/// which [`bind_application`] fills once the title is known.
///
/// [`bind_application`]: crate::boot::ServiceHost::bind_application
pub type AccountSaveSizeSlot = Arc<parking_lot::Mutex<(i64, i64)>>;

/// The account-save `(data, journal)` sizes used when the title's NACP declares none.
pub const DEFAULT_ACCOUNT_SAVE_SIZES: (i64, i64) = (0x4000, 0x4000);

/// Applet lifecycle messages delivered via `ReceiveMessage` (Horizon values).
pub mod message {
    /// The applet was brought into the foreground.
    pub const CHANGE_INTO_FOREGROUND: u32 = 1;
    /// The applet was asked to exit.
    pub const EXIT_REQUESTED: u32 = 4;
    /// The applet's focus state changed.
    pub const FOCUS_STATE_CHANGED: u32 = 15;
    /// The applet was resumed.
    pub const RESUME: u32 = 16;
    /// The operation mode changed (handheld <-> docked).
    pub const OPERATION_MODE_CHANGED: u32 = 30;
    /// The performance mode changed.
    pub const PERFORMANCE_MODE_CHANGED: u32 = 31;
}

/// Applet focus state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusState {
    /// The applet has focus.
    InFocus = 1,
    /// The applet lost focus.
    OutOfFocus = 2,
    /// The applet is backgrounded.
    Background = 3,
}

/// Console operation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationMode {
    /// Handheld (undocked).
    Handheld = 0,
    /// Docked / console.
    Console = 1,
}

/// CPU/GPU performance mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceMode {
    /// Normal clocks.
    Normal = 0,
    /// Boosted (docked) clocks.
    Boost = 1,
}

/// The applet lifecycle state: a message queue plus focus/operation/performance
/// state. State changes enqueue the corresponding lifecycle message.
#[derive(Debug, Clone)]
pub struct AppletStateMachine {
    messages: VecDeque<u32>,
    focus: FocusState,
    operation_mode: OperationMode,
    performance_mode: PerformanceMode,
    /// Whether the running title is a Switch 2 (`Ounce`) application, reporting
    /// native 4K (`3840x2160`) docked / 1080p (`1920x1080`) handheld default
    /// display resolutions via `GetDefaultDisplayResolution`.
    switch2: bool,
    /// Signalled while a lifecycle message is queued; the guest fetches it via
    /// `ICommonStateGetter::GetEventHandle` and waits on it to know when to
    /// `ReceiveMessage`. Mirrors C# `AppletStateMgr.MessageEvent`.
    message_event: ServiceEvent,
    /// Signalled when the default display resolution changes. Created when the
    /// guest first asks for it, so mode changes before that leave nothing pending.
    display_resolution_changed_event: Option<ServiceEvent>,
}

impl Default for AppletStateMachine {
    fn default() -> Self {
        // Docked is the reference default: C# `ConfigurationState` boots with
        // `EnableDockedMode = true`, so `GetOperationMode` reports Docked and
        // `PerformanceState.PerformanceMode` is Boost (`Switch.cs`:
        // `DockedMode ? PerformanceMode.Boost : PerformanceMode.Default`). The
        // mode a game observes here steers its graphics init (Pokémon Let's Go
        // takes the docked path straight into NVN device setup; the handheld
        // answer routed it through an apm reconfiguration path instead).
        Self {
            messages: VecDeque::new(),
            focus: FocusState::InFocus,
            operation_mode: OperationMode::Console,
            performance_mode: PerformanceMode::Boost,
            switch2: false,
            message_event: ServiceEvent::new(),
            display_resolution_changed_event: None,
        }
    }
}

impl AppletStateMachine {
    /// Create an applet in the default state (docked, in focus, boost perf --
    /// the C# reference defaults).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueue a raw lifecycle message, signalling the message event so a guest
    /// waiting on it wakes to `ReceiveMessage`.
    pub fn push_message(&mut self, message: u32) {
        self.messages.push_back(message);
        self.message_event.signal();
    }

    /// Pop the next lifecycle message, if any. The message event tracks the queue:
    /// it stays signalled while messages remain and clears once drained (matching
    /// C# `ICommonStateGetter::ReceiveMessage`).
    pub fn receive_message(&mut self) -> Option<u32> {
        let message = self.messages.pop_front();
        if self.messages.is_empty() {
            self.message_event.clear();
        } else {
            self.message_event.signal();
        }
        message
    }

    /// A handle to the lifecycle message event (shared; signalled while messages
    /// are queued), for `ICommonStateGetter::GetEventHandle`.
    #[must_use]
    pub fn message_event(&self) -> ServiceEvent {
        self.message_event.clone()
    }

    /// The default-display-resolution-change event, shared by every
    /// `ICommonStateGetter` session.
    pub fn display_resolution_changed_event(&mut self) -> ServiceEvent {
        self.display_resolution_changed_event
            .get_or_insert_with(ServiceEvent::new)
            .clone()
    }

    /// `true` if a lifecycle message is pending.
    #[must_use]
    pub fn has_message(&self) -> bool {
        !self.messages.is_empty()
    }

    /// Current focus state.
    #[must_use]
    pub const fn focus(&self) -> FocusState {
        self.focus
    }

    /// Change focus, enqueuing `FocusStateChanged` if it actually changed.
    pub fn set_focus(&mut self, focus: FocusState) {
        if self.focus != focus {
            self.focus = focus;
            self.push_message(message::FOCUS_STATE_CHANGED);
        }
    }

    /// Current operation mode.
    #[must_use]
    pub const fn operation_mode(&self) -> OperationMode {
        self.operation_mode
    }

    /// Enables Switch 2 (`Ounce`) native 4K docked (`3840x2160`) / 1080p
    /// handheld (`1920x1080`) default display resolution reporting.
    pub const fn set_switch2(&mut self, switch2: bool) {
        self.switch2 = switch2;
    }

    /// Whether Switch 2 (`Ounce`) native 4K display reporting is enabled.
    #[must_use]
    pub const fn is_switch2(&self) -> bool {
        self.switch2
    }

    /// Change operation mode (and matching performance mode), enqueuing the
    /// `OperationModeChanged`/`PerformanceModeChanged` messages on change. The
    /// default display resolution follows the mode, so its event is signalled too.
    pub fn set_operation_mode(&mut self, mode: OperationMode) {
        if self.operation_mode != mode {
            self.operation_mode = mode;
            self.performance_mode = match mode {
                OperationMode::Handheld => PerformanceMode::Normal,
                OperationMode::Console => PerformanceMode::Boost,
            };
            self.push_message(message::OPERATION_MODE_CHANGED);
            self.push_message(message::PERFORMANCE_MODE_CHANGED);
            if let Some(event) = &self.display_resolution_changed_event {
                event.signal();
            }
        }
    }

    /// Current performance mode.
    #[must_use]
    pub const fn performance_mode(&self) -> PerformanceMode {
        self.performance_mode
    }

    /// Request the applet exit (enqueues `ExitRequested`).
    pub fn request_exit(&mut self) {
        self.push_message(message::EXIT_REQUESTED);
    }

    /// Enqueue the lifecycle messages an application receives at launch: the
    /// system focuses the freshly-created applet, so it observes
    /// `FocusStateChanged` then `ChangeIntoForeground` (signalling the message
    /// event). Mirrors C# `Horizon` initialization calling
    /// `AppletStateMgr.SetFocus(true)` before the application runs -- without it
    /// the application's first `svcWaitSynchronization` on the message event would
    /// block forever.
    pub fn signal_initial_focus(&mut self) {
        self.focus = FocusState::InFocus;
        self.push_message(message::FOCUS_STATE_CHANGED);
        self.push_message(message::CHANGE_INTO_FOREGROUND);
    }
}

mod rc {
    use crate::services::result;
    /// No launch parameter / object is available (C# `am` `NotAvailable`).
    pub const NOT_AVAILABLE: u32 = result(128, 2);
    /// An argument named no valid object (C# `am` `ObjectInvalid`).
    pub const OBJECT_INVALID: u32 = result(128, 500);
    /// No applet message is available.
    pub const NO_MESSAGES: u32 = result(128, 3);
    /// A command argument was out of range (C# `am` `InvalidParameters`).
    pub const INVALID_PARAMETERS: u32 = result(128, 506);
}

/// Shared applet state behind the common-state-getter / application-functions.
pub type SharedApplet = Arc<Mutex<AppletStateMachine>>;

/// `ICommonStateGetter` command ids (this HLE subset).
pub mod csg_command {
    /// `GetEventHandle() -> handle<copy>` -- the applet message event.
    pub const GET_EVENT_HANDLE: u32 = 0;
    /// `ReceiveMessage() -> u32`.
    pub const RECEIVE_MESSAGE: u32 = 1;
    /// `GetOperationMode() -> u8`.
    pub const GET_OPERATION_MODE: u32 = 5;
    /// `GetPerformanceMode() -> u32`.
    pub const GET_PERFORMANCE_MODE: u32 = 6;
    /// `GetCurrentFocusState() -> u8`.
    pub const GET_CURRENT_FOCUS_STATE: u32 = 9;
    /// `RequestToAcquireSleepLock()` -- a no-op in C# (it only logs). First of the
    /// sleep-lock family the applet runtime drives during init.
    pub const REQUEST_TO_ACQUIRE_SLEEP_LOCK: u32 = 10;
    /// `ReleaseSleepLock()` -- a void no-op (releases the lock we never hold).
    pub const RELEASE_SLEEP_LOCK: u32 = 11;
    /// `ReleaseSleepLockTransiently()` -- a void no-op, the sibling of cmd 11.
    pub const RELEASE_SLEEP_LOCK_TRANSIENTLY: u32 = 12;
    /// `GetBootMode() -> u8`.
    pub const GET_BOOT_MODE: u32 = 8;
    /// `GetAcquiredSleepLockEvent() -> handle<copy>`.
    pub const GET_ACQUIRED_SLEEP_LOCK_EVENT: u32 = 13;
    /// `IsVrModeEnabled() -> bool` (3.0.0+).
    pub const IS_VR_MODE_ENABLED: u32 = 50;
    /// `SetVrModeEnabled(bool)` (3.0.0+).
    pub const SET_VR_MODE_ENABLED: u32 = 51;
    /// `SetLcdBacklighOffEnabled(bool)` (4.0.0+).
    pub const SET_LCD_BACKLIGHT_OFF_ENABLED: u32 = 52;
    /// `BeginVrModeEx()` (7.0.0+).
    pub const BEGIN_VR_MODE_EX: u32 = 53;
    /// `EndVrModeEx()` (7.0.0+).
    pub const END_VR_MODE_EX: u32 = 54;
    /// `GetDefaultDisplayResolution() -> (u32 width, u32 height)` (3.0.0+).
    pub const GET_DEFAULT_DISPLAY_RESOLUTION: u32 = 60;
    /// `GetDefaultDisplayResolutionChangeEvent() -> handle<copy>` (3.0.0+).
    pub const GET_DEFAULT_DISPLAY_RESOLUTION_CHANGE_EVENT: u32 = 61;
    /// `GetHdcpAuthenticationState() -> s32` (4.0.0+).
    pub const GET_HDCP_AUTHENTICATION_STATE: u32 = 62;
    /// `SetCpuBoostMode(u32)` (6.0.0+).
    pub const SET_CPU_BOOST_MODE: u32 = 66;
    /// `GetCurrentPerformanceConfiguration() -> u32` (7.0.0+).
    pub const GET_CURRENT_PERFORMANCE_CONFIGURATION: u32 = 91;
    /// `GetSettingsPlatformRegion() -> u8` (9.0.0+).
    pub const GET_SETTINGS_PLATFORM_REGION: u32 = 300;
    /// `SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled()` (11.0.0+) --
    /// a config-only setter with no output.
    pub const SET_REQUEST_EXIT_TO_LIBRARY_APPLET_AT_EXECUTE_NEXT_PROGRAM_ENABLED: u32 = 900;
}

/// `ICommonStateGetter` over a shared [`AppletStateMachine`].
#[derive(Clone)]
pub struct CommonStateGetter {
    applet: SharedApplet,
    /// C# `_vrModeEnabled`: toggled by the VR-mode setters, read by `IsVrModeEnabled`.
    vr_mode_enabled: bool,
    /// The acquired-sleep-lock event (C# `_acquiredSleepLockEvent`) handed back by
    /// `GetAcquiredSleepLockEvent`; never signalled (we hold no real lock).
    acquired_sleep_lock_event: ServiceEvent,
    /// HDCP authentication state change event (`cmd 63`); never signalled here.
    hdcp_auth_state_changed_event: ServiceEvent,
    /// Events staged to be handed back as copy handles by the server.
    pending_events: Vec<ServiceEvent>,
}

impl CommonStateGetter {
    /// Wrap the shared applet state.
    #[must_use]
    pub fn new(applet: SharedApplet) -> Self {
        Self {
            applet,
            vr_mode_enabled: false,
            acquired_sleep_lock_event: ServiceEvent::new(),
            hdcp_auth_state_changed_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for CommonStateGetter {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // The applet lock is taken per-arm (tightest scope) so the arms that do
        // not touch applet state hold no guard.
        match ctx.command_id {
            // The applet message event, handed back as a copy handle the guest
            // waits on for lifecycle messages. Mirrors C# `GetEventHandle`.
            csg_command::GET_EVENT_HANDLE => {
                let event = self.applet.lock().expect("applet state").message_event();
                self.pending_events.push(event);
                ServiceReply::ok(vec![])
            }
            csg_command::RECEIVE_MESSAGE => {
                let message = self.applet.lock().expect("applet state").receive_message();
                message.map_or_else(
                    || ServiceReply::err(rc::NO_MESSAGES),
                    |m| ServiceReply::ok(m.to_le_bytes().to_vec()),
                )
            }
            csg_command::GET_OPERATION_MODE => {
                let mode = self.applet.lock().expect("applet state").operation_mode();
                ServiceReply::ok(vec![mode as u8])
            }
            csg_command::GET_PERFORMANCE_MODE => {
                let mode = self.applet.lock().expect("applet state").performance_mode();
                ServiceReply::ok((mode as u32).to_le_bytes().to_vec())
            }
            csg_command::GET_CURRENT_FOCUS_STATE => {
                let focus = self.applet.lock().expect("applet state").focus();
                ServiceReply::ok(vec![focus as u8])
            }
            // The pure host-inert acknowledgements (all reply Success with no
            // payload, so they share one arm):
            //   10/11/12 the sleep-lock family -- RequestToAcquireSleepLock (a C#
            //            no-op that only logs) + ReleaseSleepLock /
            //            ReleaseSleepLockTransiently (void no-ops). The applet
            //            runtime drives these during init and aborts (`svcBreak`)
            //            on a non-Success result; we hold no real sleep lock.
            //            (`ReleaseSleepLock` (11) was the boot's break -- present
            //            in firmware 22.1.0 but absent from upstream's older
            //            ICommonStateGetter.)
            //   52       SetLcdBacklighOffEnabled -- no backlight to drive.
            //   900      SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled --
            //            a config-only setter (11.0.0+); the SDK treats a failure
            //            here as fatal.
            csg_command::REQUEST_TO_ACQUIRE_SLEEP_LOCK
            | csg_command::RELEASE_SLEEP_LOCK
            | csg_command::RELEASE_SLEEP_LOCK_TRANSIENTLY
            | csg_command::SET_LCD_BACKLIGHT_OFF_ENABLED
            | csg_command::SET_REQUEST_EXIT_TO_LIBRARY_APPLET_AT_EXECUTE_NEXT_PROGRAM_ENABLED
            // Switch 2 (`am` SDK 20+) host-inert acknowledgements (`0xe5040` / `0xf1e30`).
            | 650
            | 651
            | 1000
            | 1001
            | 2000 => {
                ServiceReply::ok(vec![])
            }
            // GetBootMode() -> u8. C# always reports `0` (Normal).
            csg_command::GET_BOOT_MODE => ServiceReply::ok(vec![0]),
            // GetAcquiredSleepLockEvent() -> handle<copy>: an unsignalled event (we
            // hold no real sleep lock, so it never fires).
            csg_command::GET_ACQUIRED_SLEEP_LOCK_EVENT => {
                self.pending_events
                    .push(self.acquired_sleep_lock_event.clone());
                ServiceReply::ok(vec![])
            }
            // IsVrModeEnabled() -> bool.
            csg_command::IS_VR_MODE_ENABLED => {
                ServiceReply::ok(vec![u8::from(self.vr_mode_enabled)])
            }
            // SetVrModeEnabled(bool) / BeginVrModeEx() / EndVrModeEx() drive the VR
            // flag (the lbl backlight calls are host-inert; C# `UpdateVrMode`).
            csg_command::SET_VR_MODE_ENABLED => {
                self.vr_mode_enabled = ctx.input.first().is_some_and(|&b| b != 0);
                ServiceReply::ok(vec![])
            }
            csg_command::BEGIN_VR_MODE_EX => {
                self.vr_mode_enabled = true;
                ServiceReply::ok(vec![])
            }
            csg_command::END_VR_MODE_EX => {
                self.vr_mode_enabled = false;
                ServiceReply::ok(vec![])
            }
            // GetDefaultDisplayResolution() -> (u32 width, u32 height): Switch 2
            // docked reports native 4K (3840x2160) and handheld 1920x1080; Switch 1
            // docked reports 1920x1080 and handheld 1280x720.
            csg_command::GET_DEFAULT_DISPLAY_RESOLUTION => {
                let (switch2, docked) = {
                    let st = self.applet.lock().expect("applet state");
                    (
                        st.is_switch2(),
                        matches!(st.operation_mode(), OperationMode::Console),
                    )
                };
                let (width, height): (u32, u32) = match (switch2, docked) {
                    (true, true) => (3840, 2160),
                    (true, false) | (false, true) => (1920, 1080),
                    (false, false) => (1280, 720),
                };
                let mut out = width.to_le_bytes().to_vec();
                out.extend_from_slice(&height.to_le_bytes());
                ServiceReply::ok(out)
            }
            // GetDefaultDisplayResolutionChangeEvent() -> handle<copy>: signalled when
            // docking or undocking changes the resolution above.
            csg_command::GET_DEFAULT_DISPLAY_RESOLUTION_CHANGE_EVENT => {
                let event = self
                    .applet
                    .lock()
                    .expect("applet state")
                    .display_resolution_changed_event();
                self.pending_events.push(event);
                ServiceReply::ok(vec![])
            }
            // GetHdcpAuthenticationState() -> s32: C# always reports `0`.
            csg_command::GET_HDCP_AUTHENTICATION_STATE => {
                ServiceReply::ok(0i32.to_le_bytes().to_vec())
            }
            // SetCpuBoostMode(u32): valid modes are 0/1 on Switch 1 and 0/2 on
            // Switch 2 (`FastLoad`); host-inert.
            csg_command::SET_CPU_BOOST_MODE => {
                let mode = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()));
                if mode > 2 {
                    return ServiceReply::err(rc::INVALID_PARAMETERS);
                }
                ServiceReply::ok(vec![])
            }
            // GetCurrentPerformanceConfiguration() -> u32 nn::apm::PerformanceConfiguration:
            // Boost -> PerformanceConfiguration8, else PerformanceConfiguration7.
            csg_command::GET_CURRENT_PERFORMANCE_CONFIGURATION => {
                let boost = matches!(
                    self.applet.lock().expect("applet state").performance_mode(),
                    PerformanceMode::Boost
                );
                let config: u32 = if boost { 0x0002_0004 } else { 0x0002_0003 };
                ServiceReply::ok(config.to_le_bytes().to_vec())
            }
            // GetSettingsPlatformRegion() -> u8: Global (1); China (2) is not modelled.
            csg_command::GET_SETTINGS_PLATFORM_REGION => ServiceReply::ok(vec![1]),
            // GetWakeupCount(14) -> u64 (0).
            14 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            // GetCradleStatus(40) -> u8 (1 = docked, 0 = handheld).
            40 => {
                let docked = matches!(
                    self.applet.lock().expect("applet state").operation_mode(),
                    OperationMode::Console
                );
                ServiceReply::ok(vec![u8::from(docked)])
            }
            // IsInControllerFirmwareUpdateSection(55) -> bool (false).
            55 => ServiceReply::ok(vec![0]),
            // GetHdcpAuthenticationStateChangeEvent(63) -> handle<copy>.
            63 => {
                self.pending_events
                    .push(self.hdcp_auth_state_changed_event.clone());
                ServiceReply::ok(vec![])
            }
            // CancelCpuBoostMode(67) / PerformSystemButtonPressingIfInFocus(70): ack Success.
            67 | 70 => ServiceReply::ok(vec![]),
            // GetBuiltInDisplayType(68) -> s32 (0 = LCD).
            68 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `IApplicationFunctions` command ids (this HLE subset).
pub mod af_command {
    /// `PopLaunchParameter() -> bytes`.
    pub const POP_LAUNCH_PARAMETER: u32 = 1;
    /// `EnsureSaveData() -> u64`.
    pub const ENSURE_SAVE_DATA: u32 = 20;
    /// `GetDesiredLanguage() -> u64`.
    pub const GET_DESIRED_LANGUAGE: u32 = 21;
    /// `SetTerminateResult(u32)` -- the result the app will terminate with.
    pub const SET_TERMINATE_RESULT: u32 = 22;
    /// `GetDisplayVersion() -> nn::oe::DisplayVersion` (16-byte string).
    pub const GET_DISPLAY_VERSION: u32 = 23;
    /// `GetCacheStorageMax() -> (s32 index_max, s64 data_and_journal_size_max)` (11.0.0+).
    pub const GET_CACHE_STORAGE_MAX: u32 = 29;
    /// `NotifyRunning() -> u8`.
    pub const NOTIFY_RUNNING: u32 = 40;
    /// `GetPseudoDeviceId() -> nn::util::Uuid` (16 bytes) (2.0.0+).
    pub const GET_PSEUDO_DEVICE_ID: u32 = 50;
    /// `SetMediaPlaybackStateForApplication(bool)` (2.0.0+).
    pub const SET_MEDIA_PLAYBACK_STATE_FOR_APPLICATION: u32 = 60;
    /// `IsGamePlayRecordingSupported() -> u8` (3.0.0+).
    pub const IS_GAME_PLAY_RECORDING_SUPPORTED: u32 = 65;
    /// `InitializeGamePlayRecording(u64, handle<copy>)` (3.0.0+).
    pub const INITIALIZE_GAME_PLAY_RECORDING: u32 = 66;
    /// `SetGamePlayRecordingState(u32)` (3.0.0+).
    pub const SET_GAME_PLAY_RECORDING_STATE: u32 = 67;
    /// `EnableApplicationCrashReport(u8)` (4.0.0+).
    pub const ENABLE_APPLICATION_CRASH_REPORT: u32 = 90;
    /// `GetGpuErrorDetectedSystemEvent() -> handle<copy>` (8.0.0+).
    pub const GET_GPU_ERROR_DETECTED_SYSTEM_EVENT: u32 = 130;
    /// `GetFriendInvitationStorageChannelEvent() -> handle<copy>` (9.0.0+).
    pub const GET_FRIEND_INVITATION_STORAGE_CHANNEL_EVENT: u32 = 140;
    /// `TryPopFromFriendInvitationStorageChannel() -> object<IStorage>` (9.0.0+).
    pub const TRY_POP_FROM_FRIEND_INVITATION_STORAGE_CHANNEL: u32 = 141;
    /// `GetNotificationStorageChannelEvent() -> handle<copy>` (9.0.0+).
    pub const GET_NOTIFICATION_STORAGE_CHANNEL_EVENT: u32 = 150;
    /// `GetHealthWarningDisappearedSystemEvent() -> handle<copy>` (9.0.0+).
    pub const GET_HEALTH_WARNING_DISAPPEARED_SYSTEM_EVENT: u32 = 160;
    /// `GetUnknownEvent() -> handle<copy>` (20.0.0+).
    pub const GET_UNKNOWN_EVENT: u32 = 210;
}

/// Reads a little-endian `i32` from `input` at `offset`, or `0` if out of range.
fn read_i32(input: &[u8], offset: usize) -> i32 {
    input
        .get(offset..offset + 4)
        .map_or(0, |b| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
}

/// Reads a little-endian `i64` from `input` at `offset`, or `0` if out of range.
fn read_i64(input: &[u8], offset: usize) -> i64 {
    input
        .get(offset..offset + 8)
        .map_or(0, |b| i64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
}

/// Reads a little-endian `u64` from `input` at `offset`, or `0` if out of range.
fn read_u64(input: &[u8], offset: usize) -> u64 {
    input
        .get(offset..offset + 8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
}

/// `IApplicationFunctions`: launch parameters, language, run notification.
pub struct ApplicationFunctions {
    launch_parameter: Option<Vec<u8>>,
    desired_language: u64,
    /// The loaded title's NACP `DisplayVersion`, reported by `GetDisplayVersion`
    /// as a 16-byte null-padded string (empty when no application is loaded).
    display_version: String,
    running: bool,
    /// The GPU-error-detected event the runtime waits on during applet-application
    /// initialization. It is never signalled (a real GPU error would signal it,
    /// and the SDK asserts on signal), so it stays a quiescent waitable handle.
    gpu_error_detected_event: ServiceEvent,
    /// C# `_gamePlayRecordingState`: set by `SetGamePlayRecordingState`, reported
    /// by `IsGamePlayRecordingSupported`.
    game_play_recording_state: bool,
    /// The friend-invitation / notification / health-warning / unknown channel
    /// events handed back as copy handles. With no friend or notification feature
    /// they never signal (exactly like the GPU-error event above).
    friend_invitation_storage_channel_event: ServiceEvent,
    notification_storage_channel_event: ServiceEvent,
    health_warning_disappeared_event: ServiceEvent,
    unknown_event: ServiceEvent,
    /// Events staged to be handed back as copy handles by the server.
    pending_events: Vec<ServiceEvent>,
    /// Sub-objects (the launch-parameter `IStorage`) staged as move handles.
    pending: Vec<Box<dyn IpcService>>,
    /// C# `_defaultSaveDataSize` (default `200_000_000`): set by `ExtendSaveData`(25),
    /// reported by `GetSaveDataSize`(26) / `GetSaveDataSizeMax`(28).
    default_save_data_size: i64,
    /// C# `_defaultJournalSaveDataSize` (default `200_000_000`): the journal companion
    /// to [`Self::default_save_data_size`].
    default_journal_save_data_size: i64,
    /// Loaded title's NACP `CacheStorageIndexMax`, reported by `GetCacheStorageMax` (29).
    cache_storage_index_max: i32,
    /// Loaded title's NACP `CacheStorageDataAndJournalSizeMax`, reported by `GetCacheStorageMax` (29).
    cache_storage_data_and_journal_size_max: i64,
    /// The boot's save-data store (`EnsureSaveData` creates the account save).
    save_data: crate::services::save_data::SharedSaveData,
    /// The running application's program id (the save attribute's owner).
    program_id: crate::services::fs_proxy::ProgramIdSlot,
    /// Loaded title's NACP account-save sizes, used by `EnsureSaveData`.
    account_save_sizes: AccountSaveSizeSlot,
    /// Persistent user-channel stack + sub-program relaunch state shared across
    /// `ExecuteProgram` restarts (C# `AmService.UserChannelPersistence`).
    user_channel: SharedUserChannelPersistence,
}

impl ApplicationFunctions {
    /// Create with an optional launch parameter (the preselected-user block built
    /// by [`make_launch_params`]), a language code (a packed
    /// `nn::settings::LanguageCode`, e.g. `"en-US"`), the loaded title's NACP
    /// `display_version`, and the boot's save-data store + program-id slot
    /// (`EnsureSaveData` creates the user-account save through them).
    #[must_use]
    pub fn new(
        launch_parameter: Option<Vec<u8>>,
        desired_language: u64,
        display_version: String,
        save_data: crate::services::save_data::SharedSaveData,
        program_id: crate::services::fs_proxy::ProgramIdSlot,
    ) -> Self {
        Self {
            launch_parameter,
            desired_language,
            display_version,
            save_data,
            program_id,
            account_save_sizes: Arc::new(parking_lot::Mutex::new(DEFAULT_ACCOUNT_SAVE_SIZES)),
            user_channel: Arc::new(Mutex::new(UserChannelPersistence::new())),
            running: false,
            gpu_error_detected_event: ServiceEvent::new(),
            game_play_recording_state: false,
            friend_invitation_storage_channel_event: ServiceEvent::new(),
            notification_storage_channel_event: ServiceEvent::new(),
            health_warning_disappeared_event: ServiceEvent::new(),
            unknown_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            pending: Vec::new(),
            default_save_data_size: 200_000_000,
            default_journal_save_data_size: 200_000_000,
            cache_storage_index_max: 0,
            cache_storage_data_and_journal_size_max: 0,
        }
    }

    /// Share the emulator's persistent [`UserChannelPersistence`] state so
    /// `ExecuteProgram` / `UnpopToUserChannel` / `PopLaunchParameter(UserChannel)` /
    /// `GetPreviousProgramIndex` survive sub-program relaunches.
    #[must_use]
    pub fn with_user_channel(mut self, user_channel: SharedUserChannelPersistence) -> Self {
        self.user_channel = user_channel;
        self
    }

    /// Share the loaded title's NACP account-save sizes used by `EnsureSaveData`.
    #[must_use]
    pub fn with_account_save_sizes(mut self, sizes: AccountSaveSizeSlot) -> Self {
        self.account_save_sizes = sizes;
        self
    }

    /// Sets the loaded title's NACP `CacheStorageIndexMax` and
    /// `CacheStorageDataAndJournalSizeMax` returned by `GetCacheStorageMax` (cmd 29).
    #[must_use]
    pub const fn with_cache_storage_max(
        mut self,
        index_max: i32,
        data_and_journal_size_max: i64,
    ) -> Self {
        self.cache_storage_index_max = index_max;
        self.cache_storage_data_and_journal_size_max = data_and_journal_size_max;
        self
    }

    /// `EnsureSaveData(nn::account::Uid) -> u64 requiredSize`: create the
    /// user-account save if missing, with the sizes the title's NACP declares (C#
    /// `LibHac` `EnsureApplicationSaveData`; the application id is the program id
    /// with its low nibble masked).
    fn ensure_save_data(&self, ctx: &ServiceContext) -> ServiceReply {
        let Some(uid) = ctx.input.get(0..16) else {
            return ServiceReply::err(rc::OBJECT_INVALID);
        };
        let uid = (
            u64::from_le_bytes(uid[0..8].try_into().expect("8 bytes")),
            u64::from_le_bytes(uid[8..16].try_into().expect("8 bytes")),
        );
        let application_id = *self.program_id.lock() & !0xF;
        let (size, journal_size) = *self.account_save_sizes.lock();
        match self
            .save_data
            .ensure_application_save_data(application_id, uid, size, journal_size)
        {
            Ok(required) => ServiceReply::ok(required.to_le_bytes().to_vec()),
            Err(e) => ServiceReply::err(e),
        }
    }

    /// The infra-adjacent `IApplicationFunctions` commands, ported to their faithful
    /// C# results: save-data sizing (25-28), home-button blocking (30-33), the
    /// copyright framebuffer (100-102), play statistics (110-111), the user channel
    /// and program execution (12, 120-123), and JIT preparation (1001).
    fn extended(&mut self, ctx: &ServiceContext, in_objects: &[&dyn IpcService]) -> ServiceReply {
        match ctx.command_id {
            // CreateApplicationAndRequestToStart(12): u64 title_id @ 0.
            // Mirrors C# `ApplicationFunctions.CreateApplicationAndRequestToStart`:
            // title_id == 0 requests a restart of the current program.
            12 => {
                let title_id = read_u64(ctx.input, 0);
                if title_id == 0 {
                    self.user_channel
                        .lock()
                        .expect("user channel lock")
                        .execute_program(ProgramSpecifyKind::RestartProgram, 0);
                }
                ServiceReply::ok(vec![])
            }
            // Plain Success no-ops: Begin/End home-button blocking (30-33),
            // SetApplicationCopyrightImage(101)/Visibility(102),
            // SetGpuTimeSliceBoost(320), SetGpuTimeSliceBoostDueToApplication(321),
            // PrepareForJit(1001).
            30..=33 | 101 | 102 | 320 | 321 | 1001 => ServiceReply::ok(vec![]),
            // Switch 2 (`20.x+`) `IApplicationFunctions::330` query -> u64(0).
            330 => ServiceReply::ok(vec![0u8; 8]),
            // ExecuteProgram(120): ProgramSpecifyKind(u32)@0, pad(4), value(u64)@8.
            // Mirrors C# `ApplicationFunctions.ExecuteProgram`.
            120 => {
                let kind_raw = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()));
                let value = read_u64(ctx.input, 8);
                let Some(kind) = ProgramSpecifyKind::from_raw(kind_raw) else {
                    return ServiceReply::err(rc::INVALID_PARAMETERS);
                };
                self.user_channel
                    .lock()
                    .expect("user channel lock")
                    .execute_program(kind, value);
                ServiceReply::ok(vec![])
            }
            // ClearUserChannel(121): clears the persistent user-channel stack.
            121 => {
                self.user_channel.lock().expect("user channel lock").clear();
                ServiceReply::ok(vec![])
            }
            // UnpopToUserChannel(122): pushes an input `IStorage` payload onto the
            // persistent user-channel stack so the relaunched program can read it
            // via `PopLaunchParameter(UserChannel)`.
            122 => {
                if let Some(data) = in_objects
                    .first()
                    .and_then(|obj| obj.as_any())
                    .and_then(|any| any.downcast_ref::<IStorage>())
                    .map(IStorage::data)
                {
                    self.user_channel
                        .lock()
                        .expect("user channel lock")
                        .push(data);
                }
                ServiceReply::ok(vec![])
            }
            // ExtendSaveData(25): type(u64)@0, Uid(16)@8, saveSize(i64)@24,
            // journalSize(i64)@32; updates backing SaveDataStore if present and writes Success.
            25 => {
                let save_size = read_i64(ctx.input, 24);
                let journal_size = read_i64(ctx.input, 32);
                self.default_save_data_size = save_size;
                self.default_journal_save_data_size = journal_size;
                let application_id = *self.program_id.lock() & !0xF;
                if application_id != 0 && ctx.input.len() >= 24 {
                    let uid = (read_u64(ctx.input, 8), read_u64(ctx.input, 16));
                    let space = crate::services::save_data::space_id::USER;
                    if let Some(info) = self.save_data.list(Some(space)).into_iter().find(|i| {
                        i.attribute.program_id == application_id && i.attribute.user_id == uid
                    }) {
                        let _ = self.save_data.extend(
                            space,
                            info.save_data_id,
                            save_size,
                            journal_size,
                        );
                    }
                }
                ServiceReply::ok(0u32.to_le_bytes().to_vec())
            }
            // GetSaveDataSize(26): looks up backing SaveDataStore sizes when present.
            26 => {
                let mut save_size = self.default_save_data_size;
                let mut journal_size = self.default_journal_save_data_size;
                let application_id = *self.program_id.lock() & !0xF;
                if application_id != 0 && ctx.input.len() >= 24 {
                    let uid = (read_u64(ctx.input, 8), read_u64(ctx.input, 16));
                    let space = crate::services::save_data::space_id::USER;
                    if let Some(info) = self.save_data.list(Some(space)).into_iter().find(|i| {
                        i.attribute.program_id == application_id && i.attribute.user_id == uid
                    }) {
                        if let Ok(extra) = self
                            .save_data
                            .read_extra_data(Some(space), info.save_data_id)
                        {
                            save_size = extra.data_size;
                            journal_size = extra.journal_size;
                        }
                    }
                }
                let mut out = save_size.to_le_bytes().to_vec();
                out.extend_from_slice(&journal_size.to_le_bytes());
                ServiceReply::ok(out)
            }
            // GetSaveDataSizeMax(28) -> (i64 saveSize, i64 journalSize).
            28 => {
                let mut out = self.default_save_data_size.to_le_bytes().to_vec();
                out.extend_from_slice(&self.default_journal_save_data_size.to_le_bytes());
                ServiceReply::ok(out)
            }
            // GetCacheStorageMax(29) (11.0.0+, Ryubing #217) ->
            // (s32 index_max @ 0, 4-byte CMIF alignment pad @ 4,
            //  s64 data_and_journal_size_max @ 8).
            af_command::GET_CACHE_STORAGE_MAX => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&self.cache_storage_index_max.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&self.cache_storage_data_and_journal_size_max.to_le_bytes());
                ServiceReply::ok(out)
            }
            // CreateCacheStorage(27): index(u16, padded to 8)@0, saveSize(i64)@8,
            // journalSize(i64)@16 -> (u32 storageTarget @ 0, pad4, u64 requiredSize @ 8).
            27 => {
                let index = ctx
                    .input
                    .get(0..2)
                    .map_or(0, |b| u16::from_le_bytes([b[0], b[1]]));
                let save_size = read_i64(ctx.input, 8).max(0x4000);
                let journal_size = read_i64(ctx.input, 16).max(0x4000);
                let application_id = *self.program_id.lock() & !0xF;
                if application_id != 0 {
                    if let Err(e) = self.save_data.ensure_application_cache_storage_with_index(
                        application_id,
                        application_id,
                        index,
                        save_size,
                        journal_size,
                    ) {
                        return ServiceReply::err(e);
                    }
                }
                let mut out = 1u64.to_le_bytes().to_vec(); // CacheStorageTargetMedia.Nand
                out.extend_from_slice(&0i64.to_le_bytes()); // requiredSize = 0 on success
                ServiceReply::ok(out)
            }
            // InitializeApplicationCopyrightFrameBuffer(100): width(i32)@0, height(i32)@4,
            // [copy handle], transferMemorySize(u64)@8. Valid iff the size is a non-zero
            // multiple of 0x40000 and the dims fit 1280x720; else InvalidParameters.
            100 => {
                let width = read_i32(ctx.input, 0);
                let height = read_i32(ctx.input, 4);
                let size = read_u64(ctx.input, 8);
                // (size & 0x3_FFFF) == 0 : aligned to 0x40000 (2^18).
                if size != 0 && size.trailing_zeros() >= 18 && width <= 1280 && height <= 720 {
                    ServiceReply::ok(vec![])
                } else {
                    ServiceReply::err(rc::INVALID_PARAMETERS)
                }
            }
            // QueryApplicationPlayStatistics(110)/ByUid(111) -> i32 entryCount (+ a filled
            // output buffer). No play-log is modelled, so 0 entries.
            110 | 111 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // GetPreviousProgramIndex(123) -> i32 (C# `UserChannelPersistence.PreviousIndex`).
            123 => {
                let prev = self
                    .user_channel
                    .lock()
                    .expect("user channel lock")
                    .previous_index();
                ServiceReply::ok(prev.to_le_bytes().to_vec())
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn dispatch_inner(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
    ) -> ServiceReply {
        match ctx.command_id {
            // PopLaunchParameter(LaunchParameterKind kind) -> object<IStorage>.
            // C# dispatches on the kind: UserChannel (1) pops the user-channel
            // persistence (empty at a normal launch -> NotAvailable),
            // PreselectedUser (2) returns the preselected-user launch params, and
            // any other kind is ObjectInvalid. Handing the preselected-user blob
            // to a UserChannel pop asserts the guest SDK (2162-0001).
            af_command::POP_LAUNCH_PARAMETER => {
                let kind = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()));
                match kind {
                    // UserChannel: pop top storage from persistent user-channel stack.
                    1 => {
                        let popped = self.user_channel.lock().expect("user channel lock").pop();
                        if let Some(data) = popped {
                            self.pending.push(Box::new(IStorage::new(data, true)));
                            ServiceReply::ok(vec![])
                        } else {
                            ServiceReply::err(rc::NOT_AVAILABLE)
                        }
                    }
                    // PreselectedUser: the account that launched the application.
                    2 => {
                        if let Some(data) = self.launch_parameter.clone() {
                            self.pending.push(Box::new(IStorage::new(data, true)));
                            ServiceReply::ok(vec![])
                        } else {
                            ServiceReply::err(rc::NOT_AVAILABLE)
                        }
                    }
                    _ => ServiceReply::err(rc::OBJECT_INVALID),
                }
            }
            // EnsureSaveData(nn::account::Uid) -> u64 requiredSize. Creates the
            // user-account save if missing (C# LibHac EnsureApplicationSaveData;
            // the application id is the program id with its low nibble masked).
            af_command::ENSURE_SAVE_DATA => self.ensure_save_data(ctx),
            af_command::GET_DESIRED_LANGUAGE => {
                ServiceReply::ok(self.desired_language.to_le_bytes().to_vec())
            }
            // The app registers the result code it will terminate with (for crash
            // reporting); upstream logs it and returns success. Host-inert, so
            // acknowledge it as a no-op. The value is the app's abort/exit result --
            // a key bring-up signal when a boot panics right after setting it, so
            // log it under the same gate as the executor's `[break]` trace.
            af_command::SET_TERMINATE_RESULT => {
                if std::env::var_os("RYUJINX_SVC_TRACE").is_some() {
                    let result = ctx
                        .input
                        .get(0..4)
                        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()));
                    eprintln!(
                        "[am] SetTerminateResult({result:#010x}) module={} description={}",
                        result & 0x1FF,
                        (result >> 9) & 0x1FFF,
                    );
                }
                ServiceReply::ok(vec![])
            }
            af_command::NOTIFY_RUNNING => {
                self.running = true;
                ServiceReply::ok(vec![1])
            }
            // GetDisplayVersion writes the loaded application's NACP `DisplayVersion`
            // as a 16-byte null-padded string (empty when no application is loaded --
            // the documented no-NACP result).
            af_command::GET_DISPLAY_VERSION => {
                let mut out = [0u8; 16];
                let bytes = self.display_version.as_bytes();
                let n = bytes.len().min(out.len() - 1); // keep the null terminator
                out[..n].copy_from_slice(&bytes[..n]);
                ServiceReply::ok(out.to_vec())
            }
            // GetPseudoDeviceId returns a deterministic non-zero RFC-4122 v4 UUID derived
            // from the active application program ID (never all-zeros, which fails assertions
            // in UE4/RE Engine/telemetry SDKs).
            af_command::GET_PSEUDO_DEVICE_ID => {
                let seed = (*self.program_id.lock()).wrapping_add(0x5357_4954_4348_454D);
                let lo = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
                let hi = lo.wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0x6C62_272E_07BB_0142;
                let mut uuid = [0u8; 16];
                uuid[0..8].copy_from_slice(&lo.to_le_bytes());
                uuid[8..16].copy_from_slice(&hi.to_le_bytes());
                uuid[6] = (uuid[6] & 0x0F) | 0x40; // UUID version 4
                uuid[8] = (uuid[8] & 0x3F) | 0x80; // RFC 4122 variant
                ServiceReply::ok(uuid.to_vec())
            }
            // Host-inert acknowledgements (identical bodies, so merged):
            // `SetMediaPlaybackStateForApplication(bool)`,
            // `InitializeGamePlayRecording(u64, handle<copy>)`,
            // `EnableApplicationCrashReport(u8)`.
            af_command::SET_MEDIA_PLAYBACK_STATE_FOR_APPLICATION
            | af_command::INITIALIZE_GAME_PLAY_RECORDING
            | af_command::ENABLE_APPLICATION_CRASH_REPORT => ServiceReply::ok(vec![]),
            // IsGamePlayRecordingSupported() -> u8 (the recorded flag).
            af_command::IS_GAME_PLAY_RECORDING_SUPPORTED => {
                ServiceReply::ok(vec![u8::from(self.game_play_recording_state)])
            }
            // SetGamePlayRecordingState(u32): records the flag (C# `_gamePlayRecordingState`).
            af_command::SET_GAME_PLAY_RECORDING_STATE => {
                self.game_play_recording_state = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()))
                    != 0;
                ServiceReply::ok(vec![])
            }
            // The runtime fetches this event during applet-application init and
            // waits on it from a dedicated thread; it is handed back as a copy
            // handle and left unsignalled (it only signals on a real GPU error,
            // which the SDK asserts on). Matches C# `GetGpuErrorDetectedSystemEvent`.
            af_command::GET_GPU_ERROR_DETECTED_SYSTEM_EVENT => {
                self.pending_events
                    .push(self.gpu_error_detected_event.clone());
                ServiceReply::ok(vec![])
            }
            // The storage-channel / system event getters each hand back a copy
            // handle to an event that, lacking friend/notification features, never
            // signals (matches C#, which returns the same quiescent events).
            af_command::GET_FRIEND_INVITATION_STORAGE_CHANNEL_EVENT => {
                self.pending_events
                    .push(self.friend_invitation_storage_channel_event.clone());
                ServiceReply::ok(vec![])
            }
            // TryPopFromFriendInvitationStorageChannel() -> IStorage: no friend
            // feature, so no storage is ever queued (C# returns NotAvailable).
            af_command::TRY_POP_FROM_FRIEND_INVITATION_STORAGE_CHANNEL => {
                ServiceReply::err(rc::NOT_AVAILABLE)
            }
            af_command::GET_NOTIFICATION_STORAGE_CHANNEL_EVENT => {
                self.pending_events
                    .push(self.notification_storage_channel_event.clone());
                ServiceReply::ok(vec![])
            }
            af_command::GET_HEALTH_WARNING_DISAPPEARED_SYSTEM_EVENT => {
                self.pending_events
                    .push(self.health_warning_disappeared_event.clone());
                ServiceReply::ok(vec![])
            }
            af_command::GET_UNKNOWN_EVENT => {
                self.pending_events.push(self.unknown_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetLaunchRequiredVersion(2) / GetLastApplicationExitReason(190) -> u32 (0).
            2 | 190 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // FlushPlayLog(112) -> ().
            112 => ServiceReply::ok(vec![]),
            // TryPopFromNotificationStorageChannel(151) -> IStorage (NotAvailable).
            151 => ServiceReply::err(rc::NOT_AVAILABLE),
            // The infra-adjacent command block (save-data sizing, cache storage max,
            // home-button blocking, copyright framebuffer, play statistics, user channel,
            // program execution, JIT) -- delegated to keep this dispatch small.
            12 | 25..=33 | 100..=102 | 110 | 111 | 120..=123 | 320 | 321 | 330 | 1001 => {
                self.extended(ctx, in_objects)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for ApplicationFunctions {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_inner(ctx, &[])
    }

    fn dispatch_with_in_objects(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
    ) -> ServiceReply {
        self.dispatch_inner(ctx, in_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AppletStateMachine, ApplicationFunctions, CommonStateGetter, FocusState, OperationMode,
        PerformanceMode, af_command, csg_command, make_launch_params, message,
    };
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};
    use std::sync::{Arc, Mutex};

    /// An `ApplicationFunctions` over a temp-dir save store (nothing is created
    /// unless a test actually ensures save data).
    fn app_functions(
        launch_parameter: Option<Vec<u8>>,
        desired_language: u64,
        display_version: String,
    ) -> ApplicationFunctions {
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(
            std::env::temp_dir().join(format!("ryujinx-am-test-{}", std::process::id())),
        ));
        ApplicationFunctions::new(
            launch_parameter,
            desired_language,
            display_version,
            store,
            Arc::new(parking_lot::Mutex::new(0)),
        )
    }

    #[test]
    fn resolution_change_event_fires_on_dock_changes() {
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let set_mode = |mode| applet.lock().unwrap().set_operation_mode(mode);
        let request_event = || {
            let mut csg = CommonStateGetter::new(Arc::clone(&applet));
            let request = HipcMessage::default();
            let reply = csg.dispatch(&ServiceContext {
                command_id: csg_command::GET_DEFAULT_DISPLAY_RESOLUTION_CHANGE_EVENT,
                input: &[],
                request: &request,
            });
            assert_eq!(reply.result, 0);
            csg.take_pending_events().pop().expect("the change event")
        };

        // The mode chosen at boot is not a change the guest missed.
        set_mode(OperationMode::Handheld);
        let event = request_event();
        assert!(!event.is_signaled());

        // Setting the same mode again changes nothing.
        set_mode(OperationMode::Handheld);
        assert!(!event.is_signaled());

        // Every session shares the event.
        let other_session = request_event();
        set_mode(OperationMode::Console);
        assert!(event.is_signaled());
        assert!(other_session.is_signaled());
    }

    #[test]
    fn ensure_save_data_uses_the_nacp_sizes() {
        let root =
            std::env::temp_dir().join(format!("switchemu-am-save-sizes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(root.clone()));
        let sizes = Arc::new(parking_lot::Mutex::new(super::DEFAULT_ACCOUNT_SAVE_SIZES));
        let program_id = Arc::new(parking_lot::Mutex::new(0x0100_0000_0001_0000));
        let mut functions = ApplicationFunctions::new(
            None,
            0,
            String::new(),
            Arc::clone(&store),
            Arc::clone(&program_id),
        )
        .with_account_save_sizes(Arc::clone(&sizes));
        let mut ensured_sizes = |program: u64| {
            *program_id.lock() = program;
            let request = HipcMessage::default();
            let reply = functions.dispatch(&ServiceContext {
                command_id: af_command::ENSURE_SAVE_DATA,
                input: &[1u8; 16],
                request: &request,
            });
            assert_eq!(reply.result, 0);
            let space = crate::services::save_data::space_id::USER;
            let info = store
                .list(Some(space))
                .into_iter()
                .find(|i| i.attribute.program_id == program)
                .expect("the account save");
            let extra = store
                .read_extra_data(Some(space), info.save_data_id)
                .expect("its extra data");
            (extra.data_size, extra.journal_size)
        };

        // No NACP: the defaults.
        assert_eq!(ensured_sizes(0x0100_0000_0001_0000), (0x4000, 0x4000));
        // The sizes arrive after the session's `am` objects are built.
        *sizes.lock() = (0x40_0000, 0x10_0000);
        assert_eq!(ensured_sizes(0x0100_0000_0002_0000), (0x40_0000, 0x10_0000));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lifecycle_transitions_enqueue_messages() {
        let mut applet = AppletStateMachine::new();
        assert_eq!(applet.focus(), FocusState::InFocus);
        assert!(!applet.has_message());

        applet.set_focus(FocusState::OutOfFocus);
        assert_eq!(applet.receive_message(), Some(message::FOCUS_STATE_CHANGED));

        // Undocking (from the docked reference default) changes operation +
        // performance mode and enqueues both.
        applet.set_operation_mode(OperationMode::Handheld);
        assert_eq!(applet.performance_mode(), PerformanceMode::Normal);
        assert_eq!(
            applet.receive_message(),
            Some(message::OPERATION_MODE_CHANGED)
        );
        assert_eq!(
            applet.receive_message(),
            Some(message::PERFORMANCE_MODE_CHANGED)
        );

        // Idempotent set: no new message.
        applet.set_focus(FocusState::OutOfFocus);
        assert!(!applet.has_message());

        applet.request_exit();
        assert_eq!(applet.receive_message(), Some(message::EXIT_REQUESTED));
    }

    fn call(svc: &mut dyn IpcService, id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    #[test]
    fn common_state_getter_reports_state_over_ipc() {
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let mut csg = CommonStateGetter::new(Arc::clone(&applet));

        // The reference default is docked (C# `EnableDockedMode = true`):
        // OperationMode Docked (1), PerformanceMode Boost (1), InFocus (1).
        assert_eq!(
            call(&mut csg, csg_command::GET_OPERATION_MODE, &[]).output,
            vec![1]
        );
        assert_eq!(
            call(&mut csg, csg_command::GET_PERFORMANCE_MODE, &[]).output,
            1u32.to_le_bytes()
        );
        assert_eq!(
            call(&mut csg, csg_command::GET_CURRENT_FOCUS_STATE, &[]).output,
            vec![1]
        );

        // Undocking flips both modes and enqueues the two mode-change messages;
        // drain them, then it errors (empty).
        applet
            .lock()
            .unwrap()
            .set_operation_mode(OperationMode::Handheld);
        assert_eq!(
            call(&mut csg, csg_command::GET_OPERATION_MODE, &[]).output,
            vec![0]
        );
        assert_eq!(
            call(&mut csg, csg_command::GET_PERFORMANCE_MODE, &[]).output,
            0u32.to_le_bytes()
        );
        assert_eq!(call(&mut csg, csg_command::RECEIVE_MESSAGE, &[]).result, 0);
        assert_eq!(call(&mut csg, csg_command::RECEIVE_MESSAGE, &[]).result, 0);
        assert_ne!(call(&mut csg, csg_command::RECEIVE_MESSAGE, &[]).result, 0);
    }

    /// The sleep-lock family (10 `RequestToAcquireSleepLock`, 11 `ReleaseSleepLock`,
    /// 12 `ReleaseSleepLockTransiently`) each acks Success as a no-op. Command 11
    /// was the boot's `svcBreak` (the guest aborts on any non-Success result).
    #[test]
    fn common_state_getter_sleep_lock_family_acks() {
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let mut csg = CommonStateGetter::new(applet);
        for id in [
            csg_command::REQUEST_TO_ACQUIRE_SLEEP_LOCK,
            csg_command::RELEASE_SLEEP_LOCK,
            csg_command::RELEASE_SLEEP_LOCK_TRANSIENTLY,
        ] {
            let reply = call(&mut csg, id, &[]);
            assert_eq!(reply.result, 0, "cmd {id} acks Success");
            assert_eq!(reply.output, [] as [u8; 0]);
        }
    }

    /// `GetEventHandle` (command 0) vends the applet message event as a copy
    /// handle, and that event tracks the message queue: enqueuing a lifecycle
    /// message signals it, draining the last message clears it. A failure here
    /// aborts a real game's applet-application initialization.
    #[test]
    fn common_state_getter_vends_message_event_tracking_the_queue() {
        use crate::sf::service::IpcService;
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let mut csg = CommonStateGetter::new(applet.clone());

        let reply = call(&mut csg, csg_command::GET_EVENT_HANDLE, &[]);
        assert_eq!(reply.result, 0, "GetEventHandle succeeds");
        let events = csg.take_pending_events();
        assert_eq!(
            events.len(),
            1,
            "the message event is staged for a copy handle"
        );
        let message_event = events[0].clone();
        assert!(!message_event.is_signaled(), "no messages queued yet");

        // Enqueue a lifecycle message -> the event signals; drain it -> it clears.
        applet.lock().unwrap().set_focus(FocusState::OutOfFocus);
        assert!(
            message_event.is_signaled(),
            "enqueue signals the message event"
        );
        assert_eq!(call(&mut csg, csg_command::RECEIVE_MESSAGE, &[]).result, 0);
        assert!(
            !message_event.is_signaled(),
            "draining the queue clears the event"
        );
    }

    /// `SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled` (command 900,
    /// firmware 11.0.0+) is a config-only setter the applet runtime calls during
    /// init: it succeeds with no output. A failure here aborts a real game's boot.
    #[test]
    fn common_state_getter_acknowledges_request_exit_setter() {
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let mut csg = CommonStateGetter::new(applet);
        let reply = call(
            &mut csg,
            csg_command::SET_REQUEST_EXIT_TO_LIBRARY_APPLET_AT_EXECUTE_NEXT_PROGRAM_ENABLED,
            &[],
        );
        assert_eq!(reply.result, 0, "the config setter succeeds");
        assert!(reply.output.is_empty(), "it returns no output");
    }

    #[test]
    fn common_state_getter_serves_init_query_table() {
        let applet = Arc::new(Mutex::new(AppletStateMachine::new()));
        let mut csg = CommonStateGetter::new(applet.clone());

        // GetBootMode -> 0 (Normal); GetHdcpAuthenticationState -> s32 0.
        assert_eq!(
            call(&mut csg, csg_command::GET_BOOT_MODE, &[]).output,
            vec![0]
        );
        assert_eq!(
            call(&mut csg, csg_command::GET_HDCP_AUTHENTICATION_STATE, &[]).output,
            0i32.to_le_bytes()
        );
        // GetSettingsPlatformRegion -> Global (1).
        assert_eq!(
            call(&mut csg, csg_command::GET_SETTINGS_PLATFORM_REGION, &[]).output,
            vec![1]
        );

        // Docked (the reference default) display resolution is 1920x1080.
        let res = call(&mut csg, csg_command::GET_DEFAULT_DISPLAY_RESOLUTION, &[]).output;
        assert_eq!(u32::from_le_bytes(res[0..4].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(res[4..8].try_into().unwrap()), 1080);
        // Handheld it is 1280x720 (then re-dock for the Boost assertions below).
        applet
            .lock()
            .unwrap()
            .set_operation_mode(OperationMode::Handheld);
        let res = call(&mut csg, csg_command::GET_DEFAULT_DISPLAY_RESOLUTION, &[]).output;
        assert_eq!(u32::from_le_bytes(res[0..4].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(res[4..8].try_into().unwrap()), 720);
        applet
            .lock()
            .unwrap()
            .set_operation_mode(OperationMode::Console);
        // Docked -> Boost -> PerformanceConfiguration8 (0x20004).
        assert_eq!(
            u32::from_le_bytes(
                call(
                    &mut csg,
                    csg_command::GET_CURRENT_PERFORMANCE_CONFIGURATION,
                    &[]
                )
                .output[0..4]
                    .try_into()
                    .unwrap()
            ),
            0x0002_0004
        );

        // VR mode round-trips through the setter and the Begin/End commands.
        assert_eq!(
            call(&mut csg, csg_command::IS_VR_MODE_ENABLED, &[]).output,
            vec![0]
        );
        call(&mut csg, csg_command::SET_VR_MODE_ENABLED, &[1]);
        assert_eq!(
            call(&mut csg, csg_command::IS_VR_MODE_ENABLED, &[]).output,
            vec![1]
        );
        call(&mut csg, csg_command::END_VR_MODE_EX, &[]);
        assert_eq!(
            call(&mut csg, csg_command::IS_VR_MODE_ENABLED, &[]).output,
            vec![0]
        );

        // SetCpuBoostMode accepts 0..=3 (Switch 1 + Switch 2 modes) and rejects > 3.
        assert_eq!(
            call(
                &mut csg,
                csg_command::SET_CPU_BOOST_MODE,
                &1u32.to_le_bytes()
            )
            .result,
            0
        );
        assert_eq!(
            call(
                &mut csg,
                csg_command::SET_CPU_BOOST_MODE,
                &4u32.to_le_bytes()
            )
            .result,
            super::rc::INVALID_PARAMETERS
        );

        // The two event getters each stage one unsignalled event.
        call(&mut csg, csg_command::GET_ACQUIRED_SLEEP_LOCK_EVENT, &[]);
        call(
            &mut csg,
            csg_command::GET_DEFAULT_DISPLAY_RESOLUTION_CHANGE_EVENT,
            &[],
        );
        let events = csg.take_pending_events();
        assert_eq!(events.len(), 2);
        assert!(events.iter().all(|e| !e.is_signaled()));
    }

    #[test]
    fn application_functions_pops_launch_parameter_storage() {
        // make_launch_params: magic, IsAccountSelected = 1, then the 128-bit user.
        let params = make_launch_params(0xABCD);
        assert_eq!(params.len(), 0x88);
        assert_eq!(
            u32::from_le_bytes(params[0..4].try_into().unwrap()),
            0xc794_97ca
        );
        assert_eq!(u32::from_le_bytes(params[4..8].try_into().unwrap()), 1);
        assert_eq!(
            u128::from_le_bytes(params[8..24].try_into().unwrap()),
            0xABCD
        );

        let mut af = app_functions(Some(params), 0x0102_0304, String::new());
        // PopLaunchParameter(PreselectedUser = 2) vends an IStorage sub-object (a
        // move handle), not raw bytes -- so the reply output is empty and one
        // object is staged.
        let reply = call(
            &mut af,
            af_command::POP_LAUNCH_PARAMETER,
            &2u32.to_le_bytes(),
        );
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, [] as [u8; 0]);
        assert_eq!(
            af.take_pending_objects().len(),
            1,
            "the launch-parameter IStorage is staged"
        );

        // UserChannel (1) has no pushed payload -> NotAvailable (C# pops the
        // empty UserChannelPersistence); an unknown kind is ObjectInvalid.
        assert_eq!(
            call(
                &mut af,
                af_command::POP_LAUNCH_PARAMETER,
                &1u32.to_le_bytes()
            )
            .result,
            super::rc::NOT_AVAILABLE
        );
        assert_eq!(
            call(
                &mut af,
                af_command::POP_LAUNCH_PARAMETER,
                &7u32.to_le_bytes()
            )
            .result,
            super::rc::OBJECT_INVALID
        );

        assert_eq!(
            call(&mut af, af_command::GET_DESIRED_LANGUAGE, &[]).output,
            0x0102_0304u64.to_le_bytes()
        );
        assert_eq!(
            call(&mut af, af_command::NOTIFY_RUNNING, &[]).output,
            vec![1]
        );

        // With no launch parameter, popping the preselected user is NotAvailable.
        let mut empty = app_functions(None, 0, String::new());
        assert_eq!(
            call(
                &mut empty,
                af_command::POP_LAUNCH_PARAMETER,
                &2u32.to_le_bytes()
            )
            .result,
            super::rc::NOT_AVAILABLE
        );
    }

    /// `GetGpuErrorDetectedSystemEvent` (command 130) succeeds and stages a single
    /// waitable event to be handed back as a copy handle, left **unsignalled** (it
    /// only fires on a real GPU error, which the SDK asserts on). A failure here
    /// aborts a real game's applet-application initialization.
    #[test]
    fn application_functions_vends_unsignalled_gpu_error_event() {
        use crate::sf::service::IpcService;
        let mut af = app_functions(None, 0, String::new());
        let reply = call(
            &mut af,
            af_command::GET_GPU_ERROR_DETECTED_SYSTEM_EVENT,
            &[],
        );
        assert_eq!(reply.result, 0, "the event fetch succeeds");
        let events = af.take_pending_events();
        assert_eq!(events.len(), 1, "one event is staged for a copy handle");
        assert!(
            !events[0].is_signaled(),
            "the GPU-error event stays unsignalled"
        );
    }

    #[test]
    fn application_functions_serves_app_init_command_table() {
        use crate::sf::service::IpcService;
        let mut af = app_functions(None, 0, "1.2.3".to_owned());

        // GetDisplayVersion returns the NACP display version as a 16-byte,
        // null-padded string; GetPseudoDeviceId a 16-byte zero UUID.
        let dv = call(&mut af, af_command::GET_DISPLAY_VERSION, &[]).output;
        assert_eq!(dv.len(), 16);
        let end = dv.iter().position(|&b| b == 0).unwrap_or(dv.len());
        assert_eq!(&dv[..end], b"1.2.3");
        let pid = call(&mut af, af_command::GET_PSEUDO_DEVICE_ID, &[]).output;
        assert_eq!(pid.len(), 16);
        assert_ne!(
            pid,
            vec![0u8; 16],
            "pseudo device id must be a valid non-zero UUID"
        );

        // Host-inert acks succeed with no payload.
        for id in [
            af_command::SET_MEDIA_PLAYBACK_STATE_FOR_APPLICATION,
            af_command::INITIALIZE_GAME_PLAY_RECORDING,
            af_command::ENABLE_APPLICATION_CRASH_REPORT,
        ] {
            let reply = call(&mut af, id, &[0]);
            assert_eq!(reply.result, 0);
            assert_eq!(reply.output, [] as [u8; 0]);
        }

        // Game-play recording state round-trips: set true, then read it back.
        assert_eq!(
            call(&mut af, af_command::IS_GAME_PLAY_RECORDING_SUPPORTED, &[]).output,
            vec![0]
        );
        assert_eq!(
            call(
                &mut af,
                af_command::SET_GAME_PLAY_RECORDING_STATE,
                &1u32.to_le_bytes()
            )
            .result,
            0
        );
        assert_eq!(
            call(&mut af, af_command::IS_GAME_PLAY_RECORDING_SUPPORTED, &[]).output,
            vec![1]
        );

        // The four channel/system event getters each stage one unsignalled event.
        for id in [
            af_command::GET_FRIEND_INVITATION_STORAGE_CHANNEL_EVENT,
            af_command::GET_NOTIFICATION_STORAGE_CHANNEL_EVENT,
            af_command::GET_HEALTH_WARNING_DISAPPEARED_SYSTEM_EVENT,
            af_command::GET_UNKNOWN_EVENT,
        ] {
            assert_eq!(call(&mut af, id, &[]).result, 0);
        }
        let events = af.take_pending_events();
        assert_eq!(events.len(), 4);
        assert!(events.iter().all(|e| !e.is_signaled()));

        // TryPopFromFriendInvitationStorageChannel has nothing queued -> NotAvailable.
        assert_eq!(
            call(
                &mut af,
                af_command::TRY_POP_FROM_FRIEND_INVITATION_STORAGE_CHANNEL,
                &[]
            )
            .result,
            super::rc::NOT_AVAILABLE
        );
    }

    /// The infra-adjacent `IApplicationFunctions` families (save-data sizing,
    /// home-button blocking, copyright framebuffer, play statistics, user channel,
    /// program execution, JIT) all route + return their faithful C# values (none
    /// falls through to `UnknownCommand`, which the SDK turns into a `svcBreak`).
    #[test]
    fn application_functions_serves_extended_command_families() {
        let mut af = app_functions(None, 0, String::new());

        // GetSaveDataSize(26)/GetSaveDataSizeMax(28) default to 200_000_000 for both
        // the save-data and journal sizes.
        for id in [26u32, 28] {
            let out = call(&mut af, id, &[0u8; 24]).output;
            assert_eq!(
                i64::from_le_bytes(out[0..8].try_into().unwrap()),
                200_000_000
            );
            assert_eq!(
                i64::from_le_bytes(out[8..16].try_into().unwrap()),
                200_000_000
            );
        }
        // ExtendSaveData(25) stores new sizes (saveSize@24, journalSize@32), writes
        // (u32)Success; GetSaveDataSize then echoes them.
        let mut ext = vec![0u8; 24]; // type(u64) + Uid(16)
        ext.extend_from_slice(&0x4000_0000i64.to_le_bytes()); // saveSize@24
        ext.extend_from_slice(&0x2000_0000i64.to_le_bytes()); // journalSize@32
        assert_eq!(call(&mut af, 25, &ext).output, 0u32.to_le_bytes());
        let out = call(&mut af, 26, &[0u8; 24]).output;
        assert_eq!(
            i64::from_le_bytes(out[0..8].try_into().unwrap()),
            0x4000_0000
        );
        assert_eq!(
            i64::from_le_bytes(out[8..16].try_into().unwrap()),
            0x2000_0000
        );

        // CreateCacheStorage(27) -> (Nand=1, requiredSize = 0 on success).
        let mut cs = vec![0u8; 8]; // index(u16, 8-byte aligned)
        cs.extend_from_slice(&0x1000i64.to_le_bytes()); // saveSize@8
        cs.extend_from_slice(&0x1000i64.to_le_bytes()); // journalSize@16
        let out = call(&mut af, 27, &cs).output;
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 1);
        assert_eq!(i64::from_le_bytes(out[8..16].try_into().unwrap()), 0);

        // Play statistics (110/111) -> 0 entries; GetPreviousProgramIndex(123) -> -1
        // before any ExecuteProgram call.
        assert_eq!(call(&mut af, 110, &[0u8; 16]).output, 0u32.to_le_bytes());
        assert_eq!(call(&mut af, 111, &[0u8; 24]).output, 0u32.to_le_bytes());
        assert_eq!(
            i32::from_le_bytes(call(&mut af, 123, &[]).output[0..4].try_into().unwrap()),
            -1
        );

        // Success no-ops (copyright overlay / home-button blocking / JIT).
        for id in [30u32, 31, 32, 33, 101, 102, 121, 122, 1001] {
            let reply = call(&mut af, id, &[0u8; 16]);
            assert_eq!(reply.result, 0, "cmd {id}");
            assert!(reply.output.is_empty(), "cmd {id} has no output");
        }

        // InitializeApplicationCopyrightFrameBuffer(100): valid dims + 0x40000-aligned
        // size -> Success; an unaligned size -> InvalidParameters.
        let mut fb = 1280i32.to_le_bytes().to_vec(); // width@0
        fb.extend_from_slice(&720i32.to_le_bytes()); // height@4
        fb.extend_from_slice(&0x40000u64.to_le_bytes()); // transferMemorySize@8
        assert_eq!(call(&mut af, 100, &fb).result, 0);
        let mut bad = 1280i32.to_le_bytes().to_vec();
        bad.extend_from_slice(&720i32.to_le_bytes());
        bad.extend_from_slice(&0x1234u64.to_le_bytes()); // unaligned
        assert_eq!(
            call(&mut af, 100, &bad).result,
            super::rc::INVALID_PARAMETERS
        );

        // GetCacheStorageMax(29): returns (s32 index_max @ 0, pad4, s64 max_size @ 8).
        let mut af_cache =
            app_functions(None, 0, String::new()).with_cache_storage_max(4, 0x0400_0000);
        let reply = call(&mut af_cache, af_command::GET_CACHE_STORAGE_MAX, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output.len(), 16);
        assert_eq!(
            i32::from_le_bytes(reply.output[0..4].try_into().unwrap()),
            4
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[4..8].try_into().unwrap()),
            0
        );
        assert_eq!(
            i64::from_le_bytes(reply.output[8..16].try_into().unwrap()),
            0x0400_0000
        );
    }

    #[test]
    fn execute_program_and_user_channel_round_trip() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let uc = Arc::new(Mutex::new(super::UserChannelPersistence::new()));
        let stop = Arc::new(AtomicBool::new(false));
        uc.lock()
            .unwrap()
            .set_restart_trigger(Some(Arc::clone(&stop)));

        let mut af = app_functions(None, 0, String::new()).with_user_channel(Arc::clone(&uc));

        // Initial GetPreviousProgramIndex -> -1, PopLaunchParameter(UserChannel) -> NotAvailable.
        assert_eq!(
            i32::from_le_bytes(call(&mut af, 123, &[]).output[0..4].try_into().unwrap()),
            -1
        );
        assert_eq!(
            call(
                &mut af,
                af_command::POP_LAUNCH_PARAMETER,
                &1u32.to_le_bytes()
            )
            .result,
            super::rc::NOT_AVAILABLE
        );

        // UnpopToUserChannel(122) pushes IStorage payload onto the persistent LIFO stack.
        let storage1 = super::IStorage::new(vec![1, 2, 3, 4], false);
        let storage2 = super::IStorage::new(vec![9, 8, 7], false);
        let req = HipcMessage::default();
        let ctx122 = ServiceContext {
            command_id: 122,
            input: &[],
            request: &req,
        };
        assert_eq!(af.dispatch_with_in_objects(&ctx122, &[&storage1]).result, 0);
        assert_eq!(af.dispatch_with_in_objects(&ctx122, &[&storage2]).result, 0);

        // ExecuteProgram(120): kind=ExecuteProgram(0), value=1 (sub-program 1).
        let mut exec_in = [0u8; 16];
        exec_in[0..4].copy_from_slice(&0u32.to_le_bytes());
        exec_in[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(call(&mut af, 120, &exec_in).result, 0);
        assert!(stop.load(Ordering::Acquire));

        // Host consumes the pending restart -> program_index = 1.
        assert_eq!(uc.lock().unwrap().take_pending_restart(), Some(1));
        assert_eq!(uc.lock().unwrap().take_pending_restart(), None);

        // Relaunched sub-program sees previous_index == 0 and pops LIFO payloads.
        let mut af2 = app_functions(None, 0, String::new()).with_user_channel(Arc::clone(&uc));
        assert_eq!(
            i32::from_le_bytes(call(&mut af2, 123, &[]).output[0..4].try_into().unwrap()),
            0
        );
        assert_eq!(
            call(
                &mut af2,
                af_command::POP_LAUNCH_PARAMETER,
                &1u32.to_le_bytes()
            )
            .result,
            0
        );
        let popped = af2.take_pending_objects().pop().expect("IStorage");
        assert_eq!(
            popped
                .as_any()
                .and_then(|a| a.downcast_ref::<super::IStorage>())
                .unwrap()
                .data(),
            vec![9, 8, 7]
        );

        // ClearUserChannel(121) empties the remaining item.
        assert_eq!(call(&mut af2, 121, &[]).result, 0);
        assert_eq!(
            call(
                &mut af2,
                af_command::POP_LAUNCH_PARAMETER,
                &1u32.to_le_bytes()
            )
            .result,
            super::rc::NOT_AVAILABLE
        );

        // CreateApplicationAndRequestToStart(12, title_id=0) triggers RestartProgram at index 1.
        assert_eq!(call(&mut af2, 12, &0u64.to_le_bytes()).result, 0);
        assert_eq!(uc.lock().unwrap().take_pending_restart(), Some(1));
        assert_eq!(uc.lock().unwrap().previous_index(), 1);
    }
}
