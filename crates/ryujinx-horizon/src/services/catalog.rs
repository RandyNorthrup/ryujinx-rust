// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The wider system-service catalog (M9.3).
//!
//! Stateful services modelled with their real behaviour -- [`Lbl`] (backlight
//! brightness), [`Ptm`] (thermal/temperature), [`Prepo`] (play-report capture),
//! [`Fatal`] (fatal-error capture) -- plus the lighter init-acknowledge services
//! `Bcat`, `Friends`, `Psc`, `Ovln` that complete their initialization
//! handshakes during boot. Mirrors the corresponding C#
//! `Ryujinx.HLE.HOS.Services.*` modules.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;
use parking_lot::Mutex;
use ryujinx_common::utilities::utc_time::UtcDateTime;
use sha2::{Digest as _, Sha256};

use crate::services::UNKNOWN_COMMAND;
use crate::services::fs_proxy::ProgramIdSlot;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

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

/// `ts` (temperature, `IMeasurementServer` / `TsManager`) command ids.
pub mod ptm_command {
    /// `GetTemperatureRange(location: u8) -> (i32 min, i32 max)`.
    pub const GET_TEMPERATURE_RANGE: u32 = 0;
    /// `GetTemperature(location: u8) -> i32`, in whole degrees Celsius (the unit
    /// of `GetTemperatureRange`).
    pub const GET_TEMPERATURE: u32 = 1;
    /// `SetMeasurementMode(location: u8, mode: u8)`.
    pub const SET_MEASUREMENT_MODE: u32 = 2;
    /// `GetTemperatureMilliC(location: u8) -> i32`.
    pub const GET_TEMPERATURE_MILLI_C: u32 = 3;
    /// `OpenSession(device_code: u32) -> object<ISession>` (8.0.0+).
    pub const OPEN_SESSION: u32 = 4;
    /// `GetTemperature(location: u8) -> f32` (14.0.0+, used by `libnx`/`hbmenu`).
    pub const GET_TEMPERATURE_F32: u32 = 7;
}

/// The thermal service (`ts`): reports a fixed nominal temperature (35.0 C)
/// across both legacy integer commands and FW 8.0.0+/14.0.0+ session/float APIs.
pub struct Ptm {
    milli_celsius: i32,
    pending: Vec<Box<dyn IpcService>>,
}

impl Default for Ptm {
    fn default() -> Self {
        Self {
            milli_celsius: 35_000, // 35.0 C
            pending: Vec::new(),
        }
    }
}

impl IpcService for Ptm {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            ptm_command::GET_TEMPERATURE_RANGE => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0i32.to_le_bytes());
                out.extend_from_slice(&100i32.to_le_bytes());
                ServiceReply::ok(out)
            }
            ptm_command::GET_TEMPERATURE => {
                ServiceReply::ok((self.milli_celsius / 1000).to_le_bytes().to_vec())
            }
            ptm_command::GET_TEMPERATURE_MILLI_C => {
                ServiceReply::ok(self.milli_celsius.to_le_bytes().to_vec())
            }
            ptm_command::SET_MEASUREMENT_MODE => ServiceReply::ok(vec![]),
            ptm_command::OPEN_SESSION => {
                #[allow(clippy::cast_possible_truncation)]
                let celsius = (f64::from(self.milli_celsius) / 1000.0) as f32;
                self.pending.push(Box::new(TsSession { celsius }));
                ServiceReply::ok(vec![])
            }
            ptm_command::GET_TEMPERATURE_F32 => {
                #[allow(clippy::cast_possible_truncation)]
                let celsius = (f64::from(self.milli_celsius) / 1000.0) as f32;
                ServiceReply::ok(celsius.to_le_bytes().to_vec())
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ts` `ISession` sub-object vended by `OpenSession` (cmd 4).
struct TsSession {
    celsius: f32,
}

impl IpcService for TsSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetTemperatureRange(0) -> (f32 min, f32 max)
            0 => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0.0f32.to_le_bytes());
                out.extend_from_slice(&100.0f32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // SetMeasurementMode(2)
            2 => ServiceReply::ok(vec![]),
            // GetTemperature(4) -> f32
            4 => ServiceReply::ok(self.celsius.to_le_bytes().to_vec()),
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

/// `caps` (`CaptureManager`) result codes (module 206).
pub mod caps_rc {
    use crate::services::result;
    /// Invalid argument or auxiliary metadata buffer size (`CapsResult.InvalidArgument`).
    pub const INVALID_ARGUMENT: u32 = result(206, 2);
    /// Missing or undersized screenshot input buffer (`CapsResult.NullInputBuffer`).
    pub const NULL_INPUT_BUFFER: u32 = result(206, 142);
}

/// Screenshot frame width in pixels (720p).
const CAPS_SCREENSHOT_WIDTH: u32 = 1280;
/// Screenshot frame height in pixels (720p).
const CAPS_SCREENSHOT_HEIGHT: u32 = 720;
/// Minimum valid RGBA8888 screenshot buffer size (`1280 * 720 * 4 = 0x384000`).
const CAPS_SCREENSHOT_DATA_SIZE: usize =
    (CAPS_SCREENSHOT_WIDTH as usize) * (CAPS_SCREENSHOT_HEIGHT as usize) * 4;
/// Required `ApplicationData` buffer size for `SaveScreenShotEx1`.
const CAPS_APPLICATION_DATA_SIZE: usize = 0x404;
/// Required `UserIdList` buffer size for `SaveScreenShotEx2`.
const CAPS_USER_ID_LIST_SIZE: usize = 0x88;

/// The screenshot/album application service (`caps:su` and siblings).
///
/// Matches real hardware buffer-size validation (Ryubing `#18` & `#44`):
/// rejects screenshot buffers smaller than `0x384000` with `NullInputBuffer`,
/// accepts buffers `>= 0x384000` (such as Tomodachi Life's padded `0x3C0000`
/// buffers) while encoding only the first `0x384000` RGBA8888 bytes into a
/// 1280x720 JPEG under `<sd_card>/Nintendo/Album/YYYY/MM/DD/`, and returns a
/// populated 0x20-byte `ApplicationAlbumEntry`.
#[derive(Debug, Clone)]
pub struct Caps {
    sd_card_root: Option<PathBuf>,
    program_id: ProgramIdSlot,
    shim_library_version: u64,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            sd_card_root: None,
            program_id: Arc::new(Mutex::new(0)),
            shim_library_version: 0,
        }
    }
}

impl Caps {
    /// Creates a `caps` service backed by `sd_card_root` (when `Some`) and the
    /// active application's `program_id` slot.
    #[must_use]
    pub const fn new(sd_card_root: Option<PathBuf>, program_id: ProgramIdSlot) -> Self {
        Self {
            sd_card_root,
            program_id,
            shim_library_version: 0,
        }
    }

    /// Reads the length (and optionally up to `max_copy` bytes) of send buffer `index`.
    fn inspect_send_buffer(
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        index: usize,
        max_copy: usize,
    ) -> (usize, Vec<u8>) {
        if let Some(inline) = ctx.request.send_data.get(index)
            && !inline.is_empty()
        {
            let copy_len = inline.len().min(max_copy);
            return (inline.len(), inline[..copy_len].to_vec());
        }
        if let Some(desc) = ctx.request.send_buffers.get(index) {
            let len = usize::try_from(desc.size).unwrap_or(0);
            let copy_len = len.min(max_copy);
            let data = if copy_len == 0 {
                Vec::new()
            } else if let Some(mem) = memory {
                mem.read(desc.address, copy_len)
            } else {
                vec![0u8; copy_len]
            };
            return (len, data);
        }
        (0, Vec::new())
    }

    /// Encodes `rgba` (at least `CAPS_SCREENSHOT_DATA_SIZE` bytes) as a 1280x720
    /// JPEG under `<sd_card>/Nintendo/Album/YYYY/MM/DD/` and builds the
    /// 0x20-byte `ApplicationAlbumEntry` response.
    fn save_screenshot(&self, rgba: &[u8]) -> [u8; 0x20] {
        let title_id = *self.program_id.lock();
        let now = UtcDateTime::now();
        let year = u16::try_from(now.year).unwrap_or(2026);
        let month = now.month;
        let day = now.day;
        let hour = now.hour;
        let minute = now.minute;
        let second = now.second;
        let mut unique_id: u8 = 0;

        if let Some(sd_root) = &self.sd_card_root {
            let digest = Sha256::digest(title_id.to_le_bytes());
            let mut hash = String::with_capacity(32);
            for byte in &digest[..16] {
                let _ = write!(&mut hash, "{byte:02X}");
            }
            let folder = sd_root
                .join("Nintendo")
                .join("Album")
                .join(format!("{year:04}"))
                .join(format!("{month:02}"))
                .join(format!("{day:02}"));

            let make_path = |uid: u8| {
                folder.join(format!(
                    "{year:04}{month:02}{day:02}{hour:02}{minute:02}{second:02}{uid:02}-{hash}.jpg"
                ))
            };

            let mut file_path = make_path(unique_id);
            while file_path.exists() && unique_id < u8::MAX {
                unique_id += 1;
                file_path = make_path(unique_id);
            }

            if std::fs::create_dir_all(&folder).is_ok() && rgba.len() >= CAPS_SCREENSHOT_DATA_SIZE {
                let mut rgb = Vec::with_capacity(
                    (CAPS_SCREENSHOT_WIDTH as usize) * (CAPS_SCREENSHOT_HEIGHT as usize) * 3,
                );
                for px in rgba[..CAPS_SCREENSHOT_DATA_SIZE].chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                if let Ok(mut file) = std::fs::File::create(&file_path) {
                    let mut encoder = JpegEncoder::new_with_quality(&mut file, 80);
                    let _ = encoder.encode(
                        &rgb,
                        CAPS_SCREENSHOT_WIDTH,
                        CAPS_SCREENSHOT_HEIGHT,
                        ExtendedColorType::Rgb8,
                    );
                }
            }
        }

        let mut entry = [0u8; 0x20];
        entry[0x00..0x08].copy_from_slice(&0x20u64.to_le_bytes());
        entry[0x08..0x10].copy_from_slice(&title_id.to_le_bytes());
        entry[0x10..0x12].copy_from_slice(&year.to_le_bytes());
        entry[0x12] = month;
        entry[0x13] = day;
        entry[0x14] = hour;
        entry[0x15] = minute;
        entry[0x16] = second;
        entry[0x17] = unique_id;
        entry[0x18] = 1; // AlbumStorage::Sd
        entry[0x19] = 0; // ContentType::Screenshot
        // 0x1A..0x1F: zero padding
        entry[0x1F] = 1; // Unknown0x1f (always 1)
        entry
    }
}

impl IpcService for Caps {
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
            // SetShimLibraryVersion(pid, u64 version, aruid)
            caps_command::SET_SHIM_LIBRARY_VERSION => {
                if let Some(bytes) = ctx.input.get(0..8).and_then(|b| b.try_into().ok()) {
                    self.shim_library_version = u64::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            // SaveScreenShotEx0: send_buf[0] = ScreenshotData (>= 0x384000)
            caps_command::SAVE_SCREENSHOT_EX0 => {
                let (size, data) =
                    Self::inspect_send_buffer(ctx, memory, 0, CAPS_SCREENSHOT_DATA_SIZE);
                if size < CAPS_SCREENSHOT_DATA_SIZE {
                    return ServiceReply::err(caps_rc::NULL_INPUT_BUFFER);
                }
                ServiceReply::ok(self.save_screenshot(&data).to_vec())
            }
            // SaveScreenShotEx1: send_buf[0] = ApplicationData (0x404), send_buf[1] = ScreenshotData (>= 0x384000)
            caps_command::SAVE_SCREENSHOT_EX1 => {
                let (app_size, _) = Self::inspect_send_buffer(ctx, memory, 0, 0);
                if app_size != CAPS_APPLICATION_DATA_SIZE {
                    return ServiceReply::err(caps_rc::INVALID_ARGUMENT);
                }
                let (size, data) =
                    Self::inspect_send_buffer(ctx, memory, 1, CAPS_SCREENSHOT_DATA_SIZE);
                if size < CAPS_SCREENSHOT_DATA_SIZE {
                    return ServiceReply::err(caps_rc::NULL_INPUT_BUFFER);
                }
                ServiceReply::ok(self.save_screenshot(&data).to_vec())
            }
            // SaveScreenShotEx2: send_buf[0] = UserIdList (0x88), send_buf[1] = ScreenshotData (>= 0x384000)
            caps_command::SAVE_SCREENSHOT_EX2 => {
                let (uid_size, _) = Self::inspect_send_buffer(ctx, memory, 0, 0);
                if uid_size != CAPS_USER_ID_LIST_SIZE {
                    return ServiceReply::err(caps_rc::INVALID_ARGUMENT);
                }
                let (size, data) =
                    Self::inspect_send_buffer(ctx, memory, 1, CAPS_SCREENSHOT_DATA_SIZE);
                if size < CAPS_SCREENSHOT_DATA_SIZE {
                    return ServiceReply::err(caps_rc::NULL_INPUT_BUFFER);
                }
                ServiceReply::ok(self.save_screenshot(&data).to_vec())
            }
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
    /// Switch 2 (`Ounce`) `SaveReportWithBuffer` (`22.0.0+`).
    pub const SAVE_REPORT_V22: u32 = 10500;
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
            | prepo_command::SAVE_REPORT_V22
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

/// The registers `ThrowFatalWithCpuContext` reports for a 64-bit guest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FatalCpuContext {
    pc: u64,
    lr: u64,
    sp: u64,
    far: u64,
}

impl FatalCpuContext {
    /// Byte offset of `is_aarch32`, which follows the register union.
    const IS_AARCH32_OFFSET: usize = 0x248;

    /// Parse the `nn::fatal::CpuContext` input buffer. `None` when it is too short
    /// or holds 32-bit registers.
    fn parse(data: &[u8]) -> Option<Self> {
        if *data.get(Self::IS_AARCH32_OFFSET)? != 0 {
            return None;
        }
        let register = |offset: usize| {
            data.get(offset..offset + 8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
        };
        Some(Self {
            lr: register(0xF0)?,
            sp: register(0xF8)?,
            pc: register(0x100)?,
            far: register(0x128)?,
        })
    }
}

/// Format a result the way the console shows it, e.g. `2168-0002`.
fn result_error_code(result: u32) -> String {
    format!(
        "{:04}-{:04}",
        2000 + (result & 0x1FF),
        (result >> 9) & 0x1FFF
    )
}

/// Log a guest-reported fatal error, so a crash log names its cause.
fn log_fatal(result: u32, ctx: &ServiceContext) {
    let registers = ctx
        .request
        .send_data
        .iter()
        .find_map(|data| FatalCpuContext::parse(data));
    tracing::error!(
        result = format_args!("{result:#010x}"),
        error_code = %result_error_code(result),
        policy = ?(ctx.command_id != fatal_command::THROW_FATAL)
            .then(|| ctx.input.get(4..8))
            .flatten()
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes),
        pid = ?ctx.request.send_pid,
        thread = std::thread::current().name().unwrap_or("<unnamed>"),
        registers = ?registers,
        "the guest reported a fatal error"
    );
}

/// The fatal-error service: logs and records the last reported fatal result.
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
                    let result = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4"));
                    log_fatal(result, ctx);
                    self.last = Some(result);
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
        Caps, Fatal, FatalCpuContext, InitAckService, Lbl, Prepo, Psm, Ptm, caps_command,
        fatal_command, lbl_command, prepo_command, psm_command, ptm_command, result_error_code,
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
        let mut read = |id: u32| {
            let r = call(&mut ptm, id, &[0]);
            assert_eq!(r.result, 0);
            <[u8; 4]>::try_from(&r.output[0..4]).unwrap()
        };
        // Whole degrees, inside the range the service itself reports.
        let celsius = i32::from_le_bytes(read(ptm_command::GET_TEMPERATURE));
        assert_eq!(celsius, 35);
        assert!((0..=100).contains(&celsius));
        // The millidegree and float variants keep their own units.
        assert_eq!(
            i32::from_le_bytes(read(ptm_command::GET_TEMPERATURE_MILLI_C)),
            35_000
        );
        let float = f32::from_le_bytes(read(ptm_command::GET_TEMPERATURE_F32));
        assert!((float - 35.0).abs() < f32::EPSILON);
    }

    #[test]
    fn fatal_reports_decode_the_error_code_and_registers() {
        // am NoMessages: module 128, description 3.
        assert_eq!(result_error_code(0x680), "2128-0003");
        assert_eq!(result_error_code(0), "2000-0000");

        let mut context = vec![0u8; 0x250];
        for (offset, value) in [(0xF0, 2u64), (0xF8, 3), (0x100, 1), (0x128, 4)] {
            context[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            FatalCpuContext::parse(&context),
            Some(FatalCpuContext {
                pc: 1,
                lr: 2,
                sp: 3,
                far: 4,
            })
        );
        // A truncated or 32-bit context is not decoded as 64-bit registers.
        assert_eq!(FatalCpuContext::parse(&context[..0x100]), None);
        context[FatalCpuContext::IS_AARCH32_OFFSET] = 1;
        assert_eq!(FatalCpuContext::parse(&context), None);

        // An undecodable context still records the result.
        let mut request = HipcMessage::default();
        request.send_data.push(vec![0u8; 8]);
        let mut fatal = Fatal::default();
        let reply = fatal.dispatch(&ServiceContext {
            command_id: fatal_command::THROW_FATAL_WITH_CPU_CONTEXT,
            input: &0x680u32.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(fatal.last_fatal(), Some(0x680));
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
        let temp_sd =
            std::env::temp_dir().join(format!("ryujinx-caps-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_sd);
        let pid = std::sync::Arc::new(parking_lot::Mutex::new(0x0100_0000_0000_1000_u64));
        let mut caps = Caps::new(Some(temp_sd.clone()), pid);

        // SetShimLibraryVersion acks the init handshake.
        let h = call(
            &mut caps,
            caps_command::SET_SHIM_LIBRARY_VERSION,
            &[0u8; 24],
        );
        assert_eq!(h.result, 0);
        assert_eq!(h.output, [] as [u8; 0]);

        // Rejects buffers smaller than 0x384000 with NullInputBuffer.
        let mut small_req = HipcMessage::default();
        small_req
            .send_data
            .push(vec![0u8; super::CAPS_SCREENSHOT_DATA_SIZE - 1]);
        let small = caps.dispatch(&ServiceContext {
            command_id: caps_command::SAVE_SCREENSHOT_EX0,
            input: &[0u8; 0x48],
            request: &small_req,
        });
        assert_eq!(small.result, super::caps_rc::NULL_INPUT_BUFFER);

        // Accepts exact 720p (0x384000) and padded (0x3C0000, Tomodachi Life) buffers,
        // writes distinct 1280x720 JPEGs, and populates ApplicationAlbumEntry.
        let mut padded_req = HipcMessage::default();
        padded_req.send_data.push(vec![0x7Fu8; 0x3C_0000]);
        let first = caps.dispatch(&ServiceContext {
            command_id: caps_command::SAVE_SCREENSHOT_EX0,
            input: &[0u8; 0x48],
            request: &padded_req,
        });
        assert_eq!(first.result, 0);
        assert_eq!(first.output.len(), 0x20);
        assert_eq!(
            u64::from_le_bytes(first.output[0..8].try_into().unwrap()),
            0x20
        );
        assert_eq!(
            u64::from_le_bytes(first.output[8..16].try_into().unwrap()),
            0x0100_0000_0000_1000
        );
        assert_eq!(first.output[0x18], 1); // AlbumStorage::Sd
        assert_eq!(first.output[0x19], 0); // ContentType::Screenshot
        assert_eq!(first.output[0x1F], 1); // Unknown0x1f

        // Second save succeeds and writes a second distinct JPEG (either incrementing
        // `unique_id` within the same second or starting a new second timestamp).
        let second = caps.dispatch(&ServiceContext {
            command_id: caps_command::SAVE_SCREENSHOT_EX0,
            input: &[0u8; 0x48],
            request: &padded_req,
        });
        assert_eq!(second.result, 0);
        let mut jpg_count = 0usize;
        let mut stack = vec![temp_sd.join("Nintendo").join("Album")];
        while let Some(dir) = stack.pop() {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.extension().and_then(|e| e.to_str()) == Some("jpg") {
                        jpg_count += 1;
                    }
                }
            }
        }
        assert_eq!(jpg_count, 2);

        // Ex1 rejects invalid ApplicationData size (!= 0x404) with InvalidArgument.
        let mut ex1_bad = HipcMessage::default();
        ex1_bad.send_data.push(vec![0u8; 0x400]);
        ex1_bad
            .send_data
            .push(vec![0u8; super::CAPS_SCREENSHOT_DATA_SIZE]);
        assert_eq!(
            caps.dispatch(&ServiceContext {
                command_id: caps_command::SAVE_SCREENSHOT_EX1,
                input: &[],
                request: &ex1_bad,
            })
            .result,
            super::caps_rc::INVALID_ARGUMENT
        );

        // Ex2 rejects invalid UserIdList size (!= 0x88) with InvalidArgument.
        let mut ex2_bad = HipcMessage::default();
        ex2_bad.send_data.push(vec![0u8; 0x80]);
        ex2_bad
            .send_data
            .push(vec![0u8; super::CAPS_SCREENSHOT_DATA_SIZE]);
        assert_eq!(
            caps.dispatch(&ServiceContext {
                command_id: caps_command::SAVE_SCREENSHOT_EX2,
                input: &[],
                request: &ex2_bad,
            })
            .result,
            super::caps_rc::INVALID_ARGUMENT
        );

        let _ = std::fs::remove_dir_all(&temp_sd);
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
