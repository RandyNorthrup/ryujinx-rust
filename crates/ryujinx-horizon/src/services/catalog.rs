//! The wider system-service catalog (M9.3).
//!
//! Stateful services modelled with their real behaviour -- [`Lbl`] (backlight
//! brightness), [`Ptm`] (thermal/temperature), [`Prepo`] (play-report capture),
//! [`Fatal`] (fatal-error capture) -- plus the lighter init-acknowledge services
//! `Bcat`, `Friends`, `Psc`, `Ovln` that complete their initialization
//! handshakes during boot. Mirrors the corresponding C#
//! `Ryujinx.HLE.HOS.Services.*` modules.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

// ---------------------------------------------------------------------------
// lbl -- backlight
// ---------------------------------------------------------------------------

/// `lbl` (backlight) command ids.
pub mod lbl_command {
    /// `SetCurrentBrightnessSetting(f32)`.
    pub const SET_BRIGHTNESS: u32 = 0;
    /// `GetCurrentBrightnessSetting() -> f32`.
    pub const GET_BRIGHTNESS: u32 = 1;
    /// `SwitchBacklightOn(u64)`.
    pub const SWITCH_ON: u32 = 6;
    /// `SwitchBacklightOff(u64)`.
    pub const SWITCH_OFF: u32 = 7;
}

/// The backlight service: tracks brightness (0.0..=1.0) and on/off state.
#[derive(Debug, Clone, Copy)]
pub struct Lbl {
    brightness: f32,
    on: bool,
}

impl Default for Lbl {
    fn default() -> Self {
        Self {
            brightness: 1.0,
            on: true,
        }
    }
}

impl IpcService for Lbl {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            lbl_command::SET_BRIGHTNESS => {
                if ctx.input.len() >= 4 {
                    let b = f32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                    self.brightness = b.clamp(0.0, 1.0);
                }
                ServiceReply::ok(vec![])
            }
            lbl_command::GET_BRIGHTNESS => ServiceReply::ok(self.brightness.to_le_bytes().to_vec()),
            lbl_command::SWITCH_ON => {
                self.on = true;
                ServiceReply::ok(vec![])
            }
            lbl_command::SWITCH_OFF => {
                self.on = false;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// ptm -- thermal / temperature sensor
// ---------------------------------------------------------------------------

/// `ts` (temperature) command ids.
pub mod ptm_command {
    /// `GetTemperature(location: u8) -> i32` (milli-degrees C).
    pub const GET_TEMPERATURE: u32 = 1;
}

/// The thermal service: reports a fixed nominal temperature.
#[derive(Debug, Clone, Copy)]
pub struct Ptm {
    milli_celsius: i32,
}

impl Default for Ptm {
    fn default() -> Self {
        Self {
            milli_celsius: 35_000,
        } // 35.0 C
    }
}

impl IpcService for Ptm {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            ptm_command::GET_TEMPERATURE => {
                ServiceReply::ok(self.milli_celsius.to_le_bytes().to_vec())
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// psm -- battery / power state
// ---------------------------------------------------------------------------

/// `psm` (battery, `IPsmServer`) command ids.
pub mod psm_command {
    /// `GetBatteryChargePercentage() -> u32`.
    pub const GET_BATTERY_CHARGE_PERCENTAGE: u32 = 0;
    /// `GetChargerType() -> u32`.
    pub const GET_CHARGER_TYPE: u32 = 1;
    /// `OpenSession() -> object<IPsmSession>`.
    pub const OPEN_SESSION: u32 = 7;
}

/// The battery service (`psm` / `IPsmServer`): a full, docked unit (matching C#,
/// which reports 100% on `ChargerOrDock`).
#[derive(Default)]
pub struct Psm {
    /// The `IPsmSession` `OpenSession` stages for the server to hand back.
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for Psm {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetBatteryChargePercentage() -> u32: C# reports a full 100%.
            psm_command::GET_BATTERY_CHARGE_PERCENTAGE => {
                ServiceReply::ok(100u32.to_le_bytes().to_vec())
            }
            // GetChargerType() -> u32: ChargerOrDock (1).
            psm_command::GET_CHARGER_TYPE => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // OpenSession() -> IPsmSession.
            psm_command::OPEN_SESSION => {
                self.pending.push(Box::new(PsmSession::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `IPsmSession` -- a per-client battery-state session. The state-change event is
/// handed back as a copy handle and stays unsignalled (the battery is steady).
pub struct PsmSession {
    state_change_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl PsmSession {
    fn new() -> Self {
        Self {
            state_change_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for PsmSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // BindStateChangeEvent() -> handle<copy>: the (unsignalled) battery
            // state-change event.
            0 => {
                self.pending_events.push(self.state_change_event.clone());
                ServiceReply::ok(vec![])
            }
            // UnbindStateChangeEvent(1) and the Set*ChangeEventEnabled setters
            // (2/3/4) are host-inert: the battery state never changes here.
            1..=4 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

// ---------------------------------------------------------------------------
// caps:su -- screenshot / album application service
// ---------------------------------------------------------------------------

/// `caps:su` (`IScreenShotApplicationService`) command ids.
pub mod caps_command {
    /// `SetShimLibraryVersion(pid, u64, aruid)` -- the init handshake.
    pub const SET_SHIM_LIBRARY_VERSION: u32 = 32;
    /// `SaveScreenShotEx0(...) -> ApplicationAlbumEntry`.
    pub const SAVE_SCREENSHOT_EX0: u32 = 203;
    /// `SaveScreenShotEx1(...) -> ApplicationAlbumEntry` (8.0.0+).
    pub const SAVE_SCREENSHOT_EX1: u32 = 205;
    /// `SaveScreenShotEx2(...) -> ApplicationAlbumEntry`.
    pub const SAVE_SCREENSHOT_EX2: u32 = 210;
}

/// The screenshot/album application service (`caps:su`).
///
/// Games register their shim library version with it during init; the
/// screenshot-save commands are host-inert (no album backing here) and return a
/// zeroed `ApplicationAlbumEntry`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Caps;

impl IpcService for Caps {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // SetShimLibraryVersion: the boot-time handshake; host-inert.
            caps_command::SET_SHIM_LIBRARY_VERSION => ServiceReply::ok(vec![]),
            // SaveScreenShotEx0/1/2 -> a 0x20-byte ApplicationAlbumEntry (zeroed:
            // no real album storage here).
            caps_command::SAVE_SCREENSHOT_EX0
            | caps_command::SAVE_SCREENSHOT_EX1
            | caps_command::SAVE_SCREENSHOT_EX2 => ServiceReply::ok(vec![0u8; 0x20]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// prepo -- play report
// ---------------------------------------------------------------------------

/// `prepo` (play report) command ids. Mirrors C# `PrepoService`.
pub mod prepo_command {
    /// `SaveReport` (1.0.0-5.1.0).
    pub const SAVE_REPORT_OLD: u32 = 10100;
    /// `SaveReportWithUser` (1.0.0-5.1.0).
    pub const SAVE_REPORT_WITH_USER_OLD: u32 = 10101;
    /// `SaveReport` (6.0.0-9.2.0).
    pub const SAVE_REPORT_V6: u32 = 10102;
    /// `SaveReportWithUser` (6.0.0-9.2.0).
    pub const SAVE_REPORT_WITH_USER_V6: u32 = 10103;
    /// `SaveReport` (10.0.0-20.x).
    pub const SAVE_REPORT_V10: u32 = 10104;
    /// `SaveReportWithUser` (10.0.0-20.x).
    pub const SAVE_REPORT_WITH_USER_V10: u32 = 10105;
    /// `SaveReport` (21.0.0+).
    pub const SAVE_REPORT_V21: u32 = 10106;
    /// `SaveReportWithUser` (21.0.0+).
    pub const SAVE_REPORT_WITH_USER_V21: u32 = 10107;
    /// Backwards-compatible alias for [`SAVE_REPORT_WITH_USER_OLD`].
    pub const SAVE_REPORT: u32 = 10101;
    /// Backwards-compatible alias for [`SAVE_REPORT_V6`].
    pub const SAVE_REPORT_WITH_USER: u32 = 10102;
    /// `RequestImmediateTransmission()`.
    pub const REQUEST_IMMEDIATE_TRANSMISSION: u32 = 10200;
    /// `GetTransmissionStatus() -> i32`.
    pub const GET_TRANSMISSION_STATUS: u32 = 10300;
    /// `GetSystemSessionId() -> u64` (9.0.0+).
    pub const GET_SYSTEM_SESSION_ID: u32 = 10400;
    /// `SaveSystemReport(...)`.
    pub const SAVE_SYSTEM_REPORT: u32 = 20100;
    /// `SaveSystemReportWithUser(...)`.
    pub const SAVE_SYSTEM_REPORT_WITH_USER: u32 = 20101;
    /// `IsUserAgreementCheckEnabled() -> bool` (2.0.0+).
    pub const IS_USER_AGREEMENT_CHECK_ENABLED: u32 = 40100;
    /// `SetUserAgreementCheckEnabled(bool)` (2.0.0+).
    pub const SET_USER_AGREEMENT_CHECK_ENABLED: u32 = 40101;
}

/// The play-report service (`prepo:a` / `prepo:a2` / `prepo:m` / `prepo:s` /
/// `prepo:u`): tracks submitted reports, immediate-transmission state,
/// user-agreement flag, and system session id.
#[derive(Debug, Clone, Copy)]
pub struct Prepo {
    reports: usize,
    immediate_transmission: bool,
    user_agreement_check_enabled: bool,
    system_session_id: u64,
}

impl Default for Prepo {
    fn default() -> Self {
        Self {
            reports: 0,
            immediate_transmission: false,
            user_agreement_check_enabled: true,
            system_session_id: 0x0123_4567_89AB_CDEF,
        }
    }
}

impl Prepo {
    /// Number of play reports submitted.
    #[must_use]
    pub const fn report_count(self) -> usize {
        self.reports
    }
}

impl IpcService for Prepo {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            prepo_command::SAVE_REPORT_OLD
            | prepo_command::SAVE_REPORT_WITH_USER_OLD
            | prepo_command::SAVE_REPORT_V6
            | prepo_command::SAVE_REPORT_WITH_USER_V6
            | prepo_command::SAVE_REPORT_V10
            | prepo_command::SAVE_REPORT_WITH_USER_V10
            | prepo_command::SAVE_REPORT_V21
            | prepo_command::SAVE_REPORT_WITH_USER_V21
            | prepo_command::SAVE_SYSTEM_REPORT
            | prepo_command::SAVE_SYSTEM_REPORT_WITH_USER => {
                self.reports += 1;
                ServiceReply::ok(vec![])
            }
            prepo_command::REQUEST_IMMEDIATE_TRANSMISSION => {
                self.immediate_transmission = true;
                ServiceReply::ok(vec![])
            }
            prepo_command::GET_TRANSMISSION_STATUS => {
                let status =
                    i32::from(self.immediate_transmission && self.user_agreement_check_enabled);
                ServiceReply::ok(status.to_le_bytes().to_vec())
            }
            prepo_command::GET_SYSTEM_SESSION_ID => {
                ServiceReply::ok(self.system_session_id.to_le_bytes().to_vec())
            }
            prepo_command::IS_USER_AGREEMENT_CHECK_ENABLED => {
                ServiceReply::ok(vec![u8::from(self.user_agreement_check_enabled)])
            }
            prepo_command::SET_USER_AGREEMENT_CHECK_ENABLED => {
                if let Some(&b) = ctx.input.first() {
                    self.user_agreement_check_enabled = b != 0;
                }
                ServiceReply::ok(vec![])
            }
            90100..=90300 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// fatal -- fatal error reporting
// ---------------------------------------------------------------------------

/// `fatal:u` command ids.
pub mod fatal_command {
    /// `ThrowFatal(result: u32)`.
    pub const THROW_FATAL: u32 = 0;
    /// `ThrowFatalWithCpuContext(u32 result, ...)`.
    pub const THROW_FATAL_WITH_CPU_CONTEXT: u32 = 2;
    /// `ThrowFatalWithPolicy(result: u32, policy: u32)`.
    pub const THROW_FATAL_WITH_POLICY: u32 = 1;
}

/// The fatal-error service: records the last reported fatal result.
#[derive(Debug, Default, Clone, Copy)]
pub struct Fatal {
    last: Option<u32>,
}

impl Fatal {
    /// The last fatal result code thrown, if any.
    #[must_use]
    pub const fn last_fatal(self) -> Option<u32> {
        self.last
    }
}

impl IpcService for Fatal {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            fatal_command::THROW_FATAL
            | fatal_command::THROW_FATAL_WITH_POLICY
            | fatal_command::THROW_FATAL_WITH_CPU_CONTEXT => {
                if ctx.input.len() >= 4 {
                    self.last = Some(u32::from_le_bytes(ctx.input[0..4].try_into().expect("4")));
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// Init-acknowledge services (bcat / friends / psc / ovln)
// ---------------------------------------------------------------------------

/// A service that acknowledges its initialization command.
///
/// Returns success for the named init command and rejects everything else.
/// These modules are not exercised further until their subsystem is used, so
/// acknowledging init is their real boot-time behaviour.
#[derive(Debug, Clone, Copy)]
pub struct InitAckService {
    init_command: u32,
}

impl InitAckService {
    /// Acknowledge `init_command`.
    #[must_use]
    pub const fn new(init_command: u32) -> Self {
        Self { init_command }
    }

    /// `bcat:u` -- `CreateBcatService` / `RequestSyncDeliveryCache`.
    #[must_use]
    pub const fn bcat() -> Self {
        Self::new(0)
    }
    /// `friend:u` -- `CreateFriendService`.
    #[must_use]
    pub const fn friends() -> Self {
        Self::new(0)
    }
    /// `psc:m` -- `Initialize`/`GetPmModule`.
    #[must_use]
    pub const fn psc() -> Self {
        Self::new(0)
    }
    /// `ovln:rcv` -- `OpenReceiver`.
    #[must_use]
    pub const fn ovln() -> Self {
        Self::new(0)
    }
}

impl IpcService for InitAckService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.command_id == self.init_command {
            ServiceReply::ok(vec![])
        } else {
            ServiceReply::err(UNKNOWN_COMMAND)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Caps, Fatal, InitAckService, Lbl, Prepo, Psm, Ptm, caps_command, fatal_command,
        lbl_command, prepo_command, psm_command, ptm_command,
    };
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

    fn call(svc: &mut dyn IpcService, id: u32, input: &[u8]) -> ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    #[test]
    fn lbl_tracks_brightness() {
        let mut lbl = Lbl::default();
        call(&mut lbl, lbl_command::SET_BRIGHTNESS, &0.5f32.to_le_bytes());
        let b = call(&mut lbl, lbl_command::GET_BRIGHTNESS, &[]).output;
        assert!((f32::from_le_bytes(b[0..4].try_into().unwrap()) - 0.5).abs() < f32::EPSILON);
        // Clamped.
        call(&mut lbl, lbl_command::SET_BRIGHTNESS, &2.0f32.to_le_bytes());
        let b = call(&mut lbl, lbl_command::GET_BRIGHTNESS, &[]).output;
        assert!((f32::from_le_bytes(b[0..4].try_into().unwrap()) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn ptm_reports_temperature() {
        let mut ptm = Ptm::default();
        let r = call(&mut ptm, ptm_command::GET_TEMPERATURE, &[0]);
        assert_eq!(
            i32::from_le_bytes(r.output[0..4].try_into().unwrap()),
            35_000
        );
    }

    #[test]
    fn psm_reports_full_battery_and_vends_a_session() {
        let mut psm = Psm::default();
        // 100% charge, ChargerOrDock (1).
        assert_eq!(
            u32::from_le_bytes(
                call(&mut psm, psm_command::GET_BATTERY_CHARGE_PERCENTAGE, &[]).output[0..4]
                    .try_into()
                    .unwrap()
            ),
            100
        );
        assert_eq!(
            u32::from_le_bytes(
                call(&mut psm, psm_command::GET_CHARGER_TYPE, &[]).output[0..4]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        // OpenSession vends an IPsmSession that binds an unsignalled state event
        // and acks the enable setters.
        assert_eq!(call(&mut psm, psm_command::OPEN_SESSION, &[]).result, 0);
        let mut session = psm.take_pending_objects().pop().expect("IPsmSession");
        assert_eq!(call(session.as_mut(), 0, &[]).result, 0); // BindStateChangeEvent
        let events = session.take_pending_events();
        assert_eq!(events.len(), 1);
        assert!(!events[0].is_signaled());
        for id in 1..=4 {
            assert_eq!(call(session.as_mut(), id, &[0]).result, 0);
        }
    }

    #[test]
    fn caps_handshake_and_screenshot_save() {
        let mut caps = Caps;
        // SetShimLibraryVersion acks the init handshake.
        let h = call(
            &mut caps,
            caps_command::SET_SHIM_LIBRARY_VERSION,
            &[0u8; 24],
        );
        assert_eq!(h.result, 0);
        assert!(h.output.is_empty());
        // SaveScreenShotEx0 returns a 0x20-byte ApplicationAlbumEntry.
        let s = call(&mut caps, caps_command::SAVE_SCREENSHOT_EX0, &[0u8; 0x48]);
        assert_eq!(s.result, 0);
        assert_eq!(s.output.len(), 0x20);
    }

    #[test]
    fn prepo_and_fatal_capture() {
        let mut prepo = Prepo::default();
        call(&mut prepo, prepo_command::SAVE_REPORT_OLD, b"report0");
        call(&mut prepo, prepo_command::SAVE_REPORT, b"report1");
        call(&mut prepo, prepo_command::SAVE_REPORT_V10, b"report2");
        call(
            &mut prepo,
            prepo_command::SAVE_REPORT_WITH_USER_V21,
            b"report3",
        );
        call(&mut prepo, prepo_command::SAVE_SYSTEM_REPORT, b"sys");
        assert_eq!(prepo.report_count(), 5);
        assert_eq!(
            call(
                &mut prepo,
                prepo_command::REQUEST_IMMEDIATE_TRANSMISSION,
                &[]
            )
            .result,
            0
        );
        let status = call(&mut prepo, prepo_command::GET_TRANSMISSION_STATUS, &[]);
        assert_eq!(status.result, 0);
        assert_eq!(
            i32::from_le_bytes(status.output[0..4].try_into().unwrap()),
            1
        );
        let sid = call(&mut prepo, prepo_command::GET_SYSTEM_SESSION_ID, &[]);
        assert_eq!(sid.result, 0);
        assert_ne!(u64::from_le_bytes(sid.output[0..8].try_into().unwrap()), 0);
        assert_eq!(
            call(
                &mut prepo,
                prepo_command::SET_USER_AGREEMENT_CHECK_ENABLED,
                &[0]
            )
            .result,
            0
        );
        assert_eq!(
            call(
                &mut prepo,
                prepo_command::IS_USER_AGREEMENT_CHECK_ENABLED,
                &[]
            )
            .output,
            vec![0]
        );

        let mut fatal = Fatal::default();
        call(
            &mut fatal,
            fatal_command::THROW_FATAL,
            &0xDEADu32.to_le_bytes(),
        );
        assert_eq!(fatal.last_fatal(), Some(0xDEAD));

        // ThrowFatalWithCpuContext (cmd 2, used by the home menu) is accepted too,
        // recording the result code from its first argument.
        let reply = call(
            &mut fatal,
            fatal_command::THROW_FATAL_WITH_CPU_CONTEXT,
            &0xBEEFu32.to_le_bytes(),
        );
        assert_eq!(reply.result, 0, "cmd 2 is handled, not rejected");
        assert_eq!(fatal.last_fatal(), Some(0xBEEF));
    }

    #[test]
    fn init_ack_services_acknowledge_init() {
        let mut bcat = InitAckService::bcat();
        assert_eq!(call(&mut bcat, 0, &[]).result, 0);
        assert_ne!(call(&mut bcat, 99, &[]).result, 0);
    }
}
