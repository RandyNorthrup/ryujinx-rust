// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `time` -- the time service (`IStaticService` + its clock / timezone sub-objects).
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Time`'s `IStaticServiceForGlue` /
//! `IStaticServiceForPsc` and the `StaticService::{ISystemClock, ISteadyClock,
//! ITimeZoneService}` sub-objects. A client opens `time:a`/`time:r`/`time:u`
//! (glue) or `time:s`/`time:su` (psc) through `sm`, then calls `GetStandardXxx`
//! to obtain a clock sub-object and reads the current time from it.
//!
//! The clocks here are always initialized (the host provides the time), so the
//! `UninitializedClock` guard upstream applies on every command is unnecessary;
//! the steady clock is a host-monotonic source sharing one clock-source id with
//! the system clocks so their `SteadyClockTimePoint`s compare.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Instant;

use crate::services::time_zone;
use crate::sf::event::ServiceEvent;
use crate::sf::memory::{MemorySource, ServiceMemory};
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// `time` result codes (module 116).
mod rc {
    use crate::services::result;

    /// The caller lacks write permission for this clock / resource.
    pub const PERMISSION_DENIED: u32 = result(116, 1);
    /// The supplied `SystemClockContext`'s clock-source id does not match the
    /// steady clock's (C# `ResultCode.TimeMismatch`).
    pub const TIME_MISMATCH: u32 = result(116, 102);
    /// The span between two snapshots cannot be determined from either the
    /// steady clock or the network clock (C# `TimeResult.TimeNotFound`).
    pub const TIME_NOT_FOUND: u32 = result(116, 200);
    /// An unmodelled command on a time interface.
    pub const UNKNOWN_COMMAND: u32 = crate::services::UNKNOWN_COMMAND;
}

/// `TimePermissions` (port of the C# `[Flags]` enum): which clocks / resources a
/// given service port may write. The read path is always permitted.
pub mod permission {
    /// The local system clock may be set.
    pub const LOCAL_SYSTEM_CLOCK_WRITABLE: u32 = 0x1;
    /// The user system clock may be set.
    pub const USER_SYSTEM_CLOCK_WRITABLE: u32 = 0x2;
    /// The network system clock may be set.
    pub const NETWORK_SYSTEM_CLOCK_WRITABLE: u32 = 0x4;
    /// The device time zone may be set.
    pub const TIMEZONE_WRITABLE: u32 = 0x8;
    /// The steady clock may be adjusted.
    pub const STEADY_CLOCK_WRITABLE: u32 = 0x10;
    /// Uninitialized clocks may be read.
    pub const BYPASS_UNINITIALIZED: u32 = 0x20;

    /// `time:u` -- the user port (read-only).
    pub const USER: u32 = 0;
    /// `time:a` -- the admin port.
    pub const ADMIN: u32 =
        LOCAL_SYSTEM_CLOCK_WRITABLE | USER_SYSTEM_CLOCK_WRITABLE | TIMEZONE_WRITABLE;
    /// `time:s` -- the system port.
    pub const SYSTEM: u32 = NETWORK_SYSTEM_CLOCK_WRITABLE;
    /// `time:su` -- the system-update port.
    pub const SYSTEM_UPDATE: u32 = BYPASS_UNINITIALIZED;
    /// `time:r` -- the repair port.
    pub const REPAIR: u32 = STEADY_CLOCK_WRITABLE;
}

/// `time` command ids (`IStaticService`).
pub mod command {
    /// `GetStandardUserSystemClock() -> object<ISystemClock>`.
    pub const GET_STANDARD_USER_SYSTEM_CLOCK: u32 = 0;
    /// `GetStandardNetworkSystemClock() -> object<ISystemClock>`.
    pub const GET_STANDARD_NETWORK_SYSTEM_CLOCK: u32 = 1;
    /// `GetStandardSteadyClock() -> object<ISteadyClock>`.
    pub const GET_STANDARD_STEADY_CLOCK: u32 = 2;
    /// `GetTimeZoneService() -> object<ITimeZoneService>`.
    pub const GET_TIME_ZONE_SERVICE: u32 = 3;
    /// `GetStandardLocalSystemClock() -> object<ISystemClock>`.
    pub const GET_STANDARD_LOCAL_SYSTEM_CLOCK: u32 = 4;
    /// `GetEphemeralNetworkSystemClock() -> object<ISystemClock>` (4.0.0+).
    pub const GET_EPHEMERAL_NETWORK_SYSTEM_CLOCK: u32 = 5;
    /// `GetSharedMemoryNativeHandle() -> handle<copy>` (the time shared memory).
    pub const GET_SHARED_MEMORY_NATIVE_HANDLE: u32 = 20;
    /// `SetStandardSteadyClockInternalOffset(nn::TimeSpanType)` (4.0.0+).
    pub const SET_STANDARD_STEADY_CLOCK_INTERNAL_OFFSET: u32 = 50;
    /// `GetStandardSteadyClockRtcValue() -> u64` (9.0.0+).
    pub const GET_STANDARD_STEADY_CLOCK_RTC_VALUE: u32 = 51;
    /// `IsStandardUserSystemClockAutomaticCorrectionEnabled() -> bool`.
    pub const IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED: u32 = 100;
    /// `SetStandardUserSystemClockAutomaticCorrectionEnabled(b8)`.
    pub const SET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED: u32 = 101;
    /// `GetStandardUserSystemClockInitialYear() -> u32` (5.0.0+).
    pub const GET_STANDARD_USER_SYSTEM_CLOCK_INITIAL_YEAR: u32 = 102;
    /// `IsStandardNetworkSystemClockAccuracySufficient() -> bool` (3.0.0+).
    pub const IS_STANDARD_NETWORK_SYSTEM_CLOCK_ACCURACY_SUFFICIENT: u32 = 200;
    /// `GetStandardUserSystemClockAutomaticCorrectionUpdatedTime() ->
    /// nn::time::SteadyClockTimePoint` (6.0.0+).
    pub const GET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_UPDATED_TIME: u32 = 201;
    /// `CalculateMonotonicSystemClockBaseTimePoint(nn::time::SystemClockContext)
    /// -> s64` (4.0.0+).
    pub const CALCULATE_MONOTONIC_SYSTEM_CLOCK_BASE_TIME_POINT: u32 = 300;
    /// `GetClockSnapshot(u8) -> buffer<nn::time::sf::ClockSnapshot, 0x1a>`
    /// (4.0.0+).
    pub const GET_CLOCK_SNAPSHOT: u32 = 400;
    /// `GetClockSnapshotFromSystemClockContext(u8, nn::time::SystemClockContext,
    /// nn::time::SystemClockContext) -> buffer<nn::time::sf::ClockSnapshot,
    /// 0x1a>` (4.0.0+).
    pub const GET_CLOCK_SNAPSHOT_FROM_SYSTEM_CLOCK_CONTEXT: u32 = 401;
    /// `CalculateStandardUserSystemClockDifferenceByUser(ClockSnapshot,
    /// ClockSnapshot) -> nn::TimeSpanType` (4.0.0+).
    pub const CALCULATE_STANDARD_USER_SYSTEM_CLOCK_DIFFERENCE_BY_USER: u32 = 500;
    /// `CalculateSpanBetween(ClockSnapshot, ClockSnapshot) -> nn::TimeSpanType`
    /// (4.0.0+).
    pub const CALCULATE_SPAN_BETWEEN: u32 = 501;
}

/// Source of the current POSIX time.
pub trait Clock: Send + Sync {
    /// Current time in POSIX seconds.
    fn posix(&self) -> u64;
}

/// A clock fixed at a given POSIX time (deterministic; for tests / a paused
/// system clock).
#[derive(Debug, Clone, Copy)]
pub struct FixedClock(pub u64);
impl Clock for FixedClock {
    fn posix(&self) -> u64 {
        self.0
    }
}

/// A clock backed by the host wall clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostClock;
impl Clock for HostClock {
    fn posix(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }
}

/// A fixed steady-clock identity, shared by the steady clock and every system
/// clock context so their time points are comparable (upstream randomizes this
/// per boot; a fixed value is deterministic and equally valid).
const CLOCK_SOURCE_ID: u128 = 0x5279_756A_696E_785F_436C_6B49_4400_0001;

/// Default `time!standard_user_clock_initial_year` system setting (matches C#
/// `NxSettings.Settings`).
const STANDARD_USER_CLOCK_INITIAL_YEAR: u32 = 2019;
/// Byte size of `nn::time::sf::ClockSnapshot`.
const CLOCK_SNAPSHOT_SIZE: usize = 0xD0;
/// Nanoseconds per second for `nn::TimeSpanType`.
const NANOS_PER_SECOND: i64 = 1_000_000_000;

/// The shared time state every `time` port and clock sub-object reads.
pub struct TimeShared {
    clock: Box<dyn Clock>,
    steady_origin: Instant,
    /// Whether automatic user-clock correction is enabled (defaults `false`,
    /// toggled by `SetStandardUserSystemClockAutomaticCorrectionEnabled`).
    automatic_correction_enabled: AtomicBool,
    /// Steady-clock time point (seconds) at which automatic correction was last
    /// updated.
    automatic_correction_updated_time: AtomicI64,
    /// Signed custom RTC offset (in seconds) added on top of the backing clock
    /// (`0` = match host system time).
    clock_offset_secs: AtomicI64,
    /// Device time-zone state (C# `TimeZoneManager` + the `TimeZoneContentManager`
    /// location cache).
    time_zone: parking_lot::Mutex<TimeZoneState>,
}

/// The device time zone: its location name, parsed rule, and the firmware
/// `TimeZoneBinary` database (location list + raw `TZif` per location).
///
/// Defaults mirror C#'s archive-missing fallback: location `"UTC"`, a zeroed
/// rule (which converts as UTC), and an empty location cache.
struct TimeZoneState {
    location: String,
    rule: time_zone::TimeZoneRule,
    location_names: Vec<String>,
    blobs: Vec<(String, Vec<u8>)>,
}

impl Default for TimeZoneState {
    fn default() -> Self {
        Self {
            location: "UTC".to_owned(),
            rule: time_zone::TimeZoneRule::new(),
            location_names: Vec::new(),
            blobs: Vec::new(),
        }
    }
}

impl TimeShared {
    /// Build the shared state over `clock`, anchoring the steady clock at now.
    #[must_use]
    pub fn new(clock: Box<dyn Clock>) -> Self {
        Self {
            clock,
            steady_origin: Instant::now(),
            automatic_correction_enabled: AtomicBool::new(false),
            automatic_correction_updated_time: AtomicI64::new(0),
            clock_offset_secs: AtomicI64::new(0),
            time_zone: parking_lot::Mutex::new(TimeZoneState::default()),
        }
    }

    /// Sets the signed custom RTC offset (in seconds) applied to all system,
    /// local, network, and RTC clocks (`0` = match host system time).
    pub fn set_clock_offset_secs(&self, offset_secs: i64) {
        self.clock_offset_secs.store(offset_secs, Ordering::Release);
    }

    /// Returns the active signed custom RTC offset in seconds.
    #[must_use]
    pub fn clock_offset_secs(&self) -> i64 {
        self.clock_offset_secs.load(Ordering::Acquire)
    }

    /// Install the firmware `TimeZoneBinary` database and set the device zone.
    ///
    /// The role of C# `TimeZoneContentManager.Initialize`: sanity-check the
    /// configured location against the list (falling back to `"UTC"`), then
    /// parse that location's `TZif` into the device rule. Returns `false` when
    /// the location's blob is missing or fails to parse (the device rule stays
    /// zeroed = UTC, like C#'s archive-missing fallback).
    pub fn set_time_zone_database(
        &self,
        location_names: Vec<String>,
        blobs: Vec<(String, Vec<u8>)>,
        config_location: &str,
    ) -> bool {
        let mut state = self.time_zone.lock();
        state.location_names = location_names;
        state.blobs = blobs;
        let location = if state.location_names.iter().any(|n| n == config_location) {
            config_location.to_owned()
        } else {
            "UTC".to_owned()
        };
        let Some((_, tzif)) = state.blobs.iter().find(|(n, _)| *n == location) else {
            return false;
        };
        let mut rule = time_zone::TimeZoneRule::new();
        if !time_zone::parse_time_zone_binary(&mut rule, tzif) {
            return false;
        }
        state.rule = rule;
        state.location = location;
        true
    }

    /// The current POSIX time, as the signed seconds the protocol uses,
    /// shifted by the configured custom RTC offset.
    fn posix(&self) -> i64 {
        let base = i64::try_from(self.clock.posix()).unwrap_or(i64::MAX);
        let offset = self.clock_offset_secs.load(Ordering::Acquire);
        base.saturating_add(offset).max(0)
    }

    /// The steady-clock current time point in seconds (host-monotonic since the
    /// state was created).
    fn steady_seconds(&self) -> i64 {
        i64::try_from(self.steady_origin.elapsed().as_secs()).unwrap_or(i64::MAX)
    }
}

/// Encode a `SteadyClockTimePoint` (24 bytes: `i64 time_point` + `u128
/// clock_source_id`).
fn steady_time_point(time_point: i64) -> [u8; 24] {
    let mut bytes = [0u8; 24];
    bytes[0..8].copy_from_slice(&time_point.to_le_bytes());
    bytes[8..24].copy_from_slice(&CLOCK_SOURCE_ID.to_le_bytes());
    bytes
}

/// Encode a `SystemClockContext` (32 bytes: `i64 offset` + `SteadyClockTimePoint`).
fn system_clock_context_bytes(offset: i64, steady_point: i64) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    bytes[0..8].copy_from_slice(&offset.to_le_bytes());
    bytes[8..32].copy_from_slice(&steady_time_point(steady_point));
    bytes
}

/// [`system_clock_context_bytes`] as an IPC reply payload.
fn system_clock_context(offset: i64, steady_point: i64) -> Vec<u8> {
    system_clock_context_bytes(offset, steady_point).to_vec()
}

/// Assemble the 0xD0-byte `nn::time::sf::ClockSnapshot` (C# `ClockSnapshot` /
/// `GetClockSnapshotFromSystemClockContextInternal`): both 32-byte
/// `SystemClockContext`s, each clock's POSIX time and UTC calendar breakdown,
/// the current `SteadyClockTimePoint`, the device location, the
/// automatic-correction flag (disabled here, matching the shared memory), and
/// the caller's type byte.
///
/// # Errors
///
/// `TimeMismatch` when the *user* context's clock-source id is not the steady
/// clock's (C# `ClockSnapshot.GetCurrentTime`); a network-context mismatch
/// only zeroes `NetworkTime`, as upstream.
fn clock_snapshot(
    shared: &TimeShared,
    user_context: &[u8],
    network_context: &[u8],
    steady_now: i64,
    snapshot_type: u8,
) -> Result<Vec<u8>, u32> {
    // `currentTime = steadyTimePoint.TimePoint + context.Offset`, valid only
    // when the context shares the steady clock's source id.
    let context_time = |context: &[u8]| -> Option<i64> {
        let offset = i64::from_le_bytes(context[0..8].try_into().expect("8-byte slice"));
        let source = u128::from_le_bytes(context[16..32].try_into().expect("16-byte slice"));
        (source == CLOCK_SOURCE_ID).then(|| steady_now + offset)
    };
    let user_time = context_time(user_context).ok_or(rc::TIME_MISMATCH)?;
    let network_time = context_time(network_context).unwrap_or(0);
    let (user_calendar, network_calendar, location) = {
        let tz = shared.time_zone.lock();
        let convert = |posix: i64| -> Vec<u8> {
            if tz.blobs.is_empty() {
                utc_calendar_info(posix)
            } else {
                time_zone::to_calendar_time(&tz.rule, posix).map_or_else(
                    |_| utc_calendar_info(posix),
                    |(cal, info)| encode_calendar_info(cal, &info),
                )
            }
        };
        (
            convert(user_time),
            convert(network_time),
            tz.location.clone(),
        )
    };

    let mut out = Vec::with_capacity(0xD0);
    out.extend_from_slice(user_context); // 0x00 UserContext
    out.extend_from_slice(network_context); // 0x20 NetworkContext
    out.extend_from_slice(&user_time.to_le_bytes()); // 0x40 UserTime
    out.extend_from_slice(&network_time.to_le_bytes()); // 0x48 NetworkTime
    out.extend_from_slice(&user_calendar[0..8]); // 0x50 UserCalendarTime
    out.extend_from_slice(&network_calendar[0..8]); // 0x58 NetworkCalendarTime
    out.extend_from_slice(&user_calendar[8..32]); // 0x60 UserCalendarAdditionalInfo
    out.extend_from_slice(&network_calendar[8..32]); // 0x78 NetworkCalendarAdditionalInfo
    out.extend_from_slice(&steady_time_point(steady_now)); // 0x90 SteadyClockTimePoint
    out.extend_from_slice(&location_name(&location)); // 0xA8 LocationName
    out.push(u8::from(
        shared.automatic_correction_enabled.load(Ordering::Relaxed),
    )); // 0xCC IsAutomaticCorrectionEnabled
    out.push(snapshot_type); // 0xCD Type
    out.extend_from_slice(&0u16.to_le_bytes()); // 0xCE Unknown
    debug_assert_eq!(out.len(), CLOCK_SNAPSHOT_SIZE);
    Ok(out)
}

/// Reads the two `ClockSnapshot` (`0xD0`-byte) pointer/send buffers for
/// commands `500` and `501` from guest memory.
fn read_two_clock_snapshots(
    ctx: &ServiceContext,
    memory: Option<&dyn RequestMemory>,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let mem = memory?;
    let (addr1, addr2) = if ctx.request.send_statics.len() >= 2 {
        (
            ctx.request.send_statics[0].address,
            ctx.request.send_statics[1].address,
        )
    } else if ctx.request.send_buffers.len() >= 2 {
        (
            ctx.request.send_buffers[0].address,
            ctx.request.send_buffers[1].address,
        )
    } else {
        return None;
    };
    let s1 = mem.read(addr1, CLOCK_SNAPSHOT_SIZE);
    let s2 = mem.read(addr2, CLOCK_SNAPSHOT_SIZE);
    if s1.len() < CLOCK_SNAPSHOT_SIZE || s2.len() < CLOCK_SNAPSHOT_SIZE {
        return None;
    }
    Some((s1, s2))
}

/// Computes `CalculateStandardUserSystemClockDifferenceByUser` (command 500)
/// from two `0xD0`-byte `ClockSnapshot` blobs (port of C# `StaticService`).
fn calculate_user_clock_difference_by_user(snap1: &[u8], snap2: &[u8]) -> i64 {
    let off1 = i64::from_le_bytes(snap1[0x00..0x08].try_into().expect("8-byte slice"));
    let off2 = i64::from_le_bytes(snap2[0x00..0x08].try_into().expect("8-byte slice"));
    let src1 = u128::from_le_bytes(snap1[0x10..0x20].try_into().expect("16-byte slice"));
    let src2 = u128::from_le_bytes(snap2[0x10..0x20].try_into().expect("16-byte slice"));
    let auto1 = snap1[0xCC] != 0;
    let auto2 = snap2[0xCC] != 0;
    if src1 != src2 || (auto1 && auto2) {
        return 0;
    }
    off1.wrapping_sub(off2).wrapping_mul(NANOS_PER_SECOND)
}

/// Computes `CalculateSpanBetween` (command 501) from two `0xD0`-byte
/// `ClockSnapshot` blobs (port of C# `StaticService`).
fn calculate_span_between(snap1: &[u8], snap2: &[u8]) -> Result<i64, u32> {
    let tp1 = i64::from_le_bytes(snap1[0x90..0x98].try_into().expect("8-byte slice"));
    let src1 = u128::from_le_bytes(snap1[0x98..0xA8].try_into().expect("16-byte slice"));
    let tp2 = i64::from_le_bytes(snap2[0x90..0x98].try_into().expect("8-byte slice"));
    let src2 = u128::from_le_bytes(snap2[0x98..0xA8].try_into().expect("16-byte slice"));
    if src1 == src2 {
        if let Some(span_secs) = tp2.checked_sub(tp1) {
            return Ok(span_secs.wrapping_mul(NANOS_PER_SECOND));
        }
    }
    let net1 = i64::from_le_bytes(snap1[0x48..0x50].try_into().expect("8-byte slice"));
    let net2 = i64::from_le_bytes(snap2[0x48..0x50].try_into().expect("8-byte slice"));
    if net1 != 0 && net2 != 0 {
        return Ok(net2.wrapping_sub(net1).wrapping_mul(NANOS_PER_SECOND));
    }
    Err(rc::TIME_NOT_FOUND)
}

/// The time shared memory size (C# `Horizon::TimeSize`).
const TIME_SHARED_MEMORY_SIZE: usize = 0x1000;

/// Field offsets in the time shared memory (port of C# `TimeSharedMemory`). Each
/// field is laid out as `{ u32 index; <padding>; T slot0; T slot1 }`; a reader
/// takes `index & 1` to pick the live slot. We publish slot 0 and leave the index
/// word zero so the reader always selects it.
mod shm {
    /// `SteadyClockContext` (padding 4).
    pub const STEADY_CLOCK_CONTEXT: usize = 0x00;
    /// `SystemClockContext` for the local clock (padding 4).
    pub const LOCAL_SYSTEM_CLOCK_CONTEXT: usize = 0x38;
    /// `SystemClockContext` for the network clock (padding 4).
    pub const NETWORK_SYSTEM_CLOCK_CONTEXT: usize = 0x80;
    /// The automatic-correction-enabled flag (`u8`, padding 0).
    pub const AUTOMATIC_CORRECTION_ENABLED: usize = 0xC8;
    /// `ContinuousAdjustmentTimePoint` (padding 4).
    pub const CONTINUOUS_ADJUSTMENT_TIME_POINT: usize = 0xD0;
    /// End of the last slot we publish; the rest of the region stays zero.
    pub const PUBLISHED_END: usize = CONTINUOUS_ADJUSTMENT_TIME_POINT + 8 + 56;
}

/// Write `value` into the slot-0 position (`base + 4 + padding`) of a
/// double-buffered field, leaving the index word at `base` zero so a reader
/// selects slot 0.
fn write_slot0(mem: &mut [u8], base: usize, padding: usize, value: &[u8]) {
    let off = base + 4 + padding;
    mem[off..off + value.len()].copy_from_slice(value);
}

/// The time shared memory region (port of C# `TimeSharedMemory`): the guest reads
/// the steady-clock and system-clock state directly from it (combined with its
/// own tick counter) instead of over IPC.
struct TimeSharedMemory {
    shared: Arc<TimeShared>,
}

impl TimeSharedMemory {
    /// The region's leading bytes, up to the last slot we publish.
    fn snapshot(&self) -> [u8; shm::PUBLISHED_END] {
        let mut mem = [0u8; shm::PUBLISHED_END];
        let steady = self.shared.steady_seconds();
        let offset = self.shared.posix() - steady;

        // SteadyClockContext { u64 InternalOffset = 0, u128 ClockSourceId }: the
        // steady clock is host-monotonic with no internal offset, so the guest's
        // steady time tracks its own tick counter.
        let mut steady_ctx = [0u8; 24];
        steady_ctx[8..24].copy_from_slice(&CLOCK_SOURCE_ID.to_le_bytes());
        write_slot0(&mut mem, shm::STEADY_CLOCK_CONTEXT, 4, &steady_ctx);

        // Local / network SystemClockContext { i64 Offset, SteadyClockTimePoint }:
        // current POSIX time = Offset + steady_now.
        let sys_ctx = system_clock_context_bytes(offset, steady);
        write_slot0(&mut mem, shm::LOCAL_SYSTEM_CLOCK_CONTEXT, 4, &sys_ctx);
        write_slot0(&mut mem, shm::NETWORK_SYSTEM_CLOCK_CONTEXT, 4, &sys_ctx);

        // AutomaticCorrectionEnabled (u8).
        write_slot0(
            &mut mem,
            shm::AUTOMATIC_CORRECTION_ENABLED,
            0,
            &[u8::from(
                self.shared
                    .automatic_correction_enabled
                    .load(Ordering::Relaxed),
            )],
        );

        // ContinuousAdjustmentTimePoint { u64 ClockOffset = 0, i64 Multiplier = 1,
        // i64 DivisorLog2 = 0, SystemClockContext }: an identity (1:1) adjustment
        // anchored at zero with the shared clock-source id.
        let mut adjustment = [0u8; 56];
        adjustment[8..16].copy_from_slice(&1i64.to_le_bytes());
        adjustment[24..56].copy_from_slice(&system_clock_context_bytes(0, 0));
        write_slot0(
            &mut mem,
            shm::CONTINUOUS_ADJUSTMENT_TIME_POINT,
            4,
            &adjustment,
        );

        mem
    }
}

impl MemorySource for TimeSharedMemory {
    fn read(&self) -> Vec<u8> {
        let mut mem = vec![0u8; TIME_SHARED_MEMORY_SIZE];
        mem[..shm::PUBLISHED_END].copy_from_slice(&self.snapshot());
        mem
    }

    fn copy_into(&self, dst: &mut [u8]) {
        let snapshot = self.snapshot();
        let len = dst.len().min(TIME_SHARED_MEMORY_SIZE);
        let (published, rest) = dst[..len].split_at_mut(len.min(shm::PUBLISHED_END));
        // `dst` is live guest memory and the clock state changes once a second
        // at most, so leave bytes that are already right alone.
        let current = &snapshot[..published.len()];
        if *published != *current {
            published.copy_from_slice(current);
        }
        if rest.iter().any(|&byte| byte != 0) {
            rest.fill(0);
        }
    }
}

/// Stage `object` as the command's output sub-object, replying success.
fn vend(pending: &mut Vec<Box<dyn IpcService>>, object: Box<dyn IpcService>) -> ServiceReply {
    pending.push(object);
    ServiceReply::ok(vec![])
}

/// The time static service (`IStaticService`), vended at every `time:*` port.
pub struct TimeService {
    shared: Arc<TimeShared>,
    permissions: u32,
    shared_memory: ServiceMemory,
    pending: Vec<Box<dyn IpcService>>,
    pending_memories: Vec<ServiceMemory>,
}

impl TimeService {
    /// Create the static service over the shared time state with `permissions`
    /// (the writable-resource mask for the port; see [`permission`]).
    #[must_use]
    pub fn new(shared: Arc<TimeShared>, permissions: u32) -> Self {
        let shared_memory = ServiceMemory::shared(Arc::new(TimeSharedMemory {
            shared: Arc::clone(&shared),
        }));
        Self {
            shared,
            permissions,
            shared_memory,
            pending: Vec::new(),
            pending_memories: Vec::new(),
        }
    }

    const fn writable(&self, mask: u32) -> bool {
        self.permissions & mask != 0
    }
}

impl IpcService for TimeService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // GetSharedMemoryNativeHandle (20) -> handle<copy>: the time shared memory
        // (the guest reads the steady / system clock state directly from it).
        if ctx.command_id == command::GET_SHARED_MEMORY_NATIVE_HANDLE {
            self.pending_memories.push(self.shared_memory.clone());
            return ServiceReply::ok(vec![]);
        }
        // SetStandardSteadyClockInternalOffset (50, 4.0.0+).
        if ctx.command_id == command::SET_STANDARD_STEADY_CLOCK_INTERNAL_OFFSET {
            if !self.writable(permission::STEADY_CLOCK_WRITABLE) {
                return ServiceReply::err(rc::PERMISSION_DENIED);
            }
            return ServiceReply::ok(vec![]);
        }
        // GetStandardSteadyClockRtcValue (51, 9.0.0+) -> u64.
        if ctx.command_id == command::GET_STANDARD_STEADY_CLOCK_RTC_VALUE {
            let rtc = u64::try_from(self.shared.posix()).unwrap_or(0);
            return ServiceReply::ok(rtc.to_le_bytes().to_vec());
        }
        // IsStandardUserSystemClockAutomaticCorrectionEnabled (100) -> bool.
        if ctx.command_id == command::IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED {
            let enabled = self
                .shared
                .automatic_correction_enabled
                .load(Ordering::Relaxed);
            return ServiceReply::ok(vec![u8::from(enabled)]);
        }
        // SetStandardUserSystemClockAutomaticCorrectionEnabled (101) (b8).
        if ctx.command_id == command::SET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED {
            if !self.writable(permission::USER_SYSTEM_CLOCK_WRITABLE) {
                return ServiceReply::err(rc::PERMISSION_DENIED);
            }
            let enabled = ctx.input.first().copied().unwrap_or(0) != 0;
            self.shared
                .automatic_correction_enabled
                .store(enabled, Ordering::Relaxed);
            self.shared
                .automatic_correction_updated_time
                .store(self.shared.steady_seconds(), Ordering::Relaxed);
            return ServiceReply::ok(vec![]);
        }
        // GetStandardUserSystemClockInitialYear (102, 5.0.0+) -> u32.
        if ctx.command_id == command::GET_STANDARD_USER_SYSTEM_CLOCK_INITIAL_YEAR {
            return ServiceReply::ok(STANDARD_USER_CLOCK_INITIAL_YEAR.to_le_bytes().to_vec());
        }
        // IsStandardNetworkSystemClockAccuracySufficient (200, 3.0.0+) -> bool.
        // The host-backed network clock is always initialized and synced.
        if ctx.command_id == command::IS_STANDARD_NETWORK_SYSTEM_CLOCK_ACCURACY_SUFFICIENT {
            return ServiceReply::ok(vec![1u8]);
        }
        // GetStandardUserSystemClockAutomaticCorrectionUpdatedTime (201, 6.0.0+)
        // -> nn::time::SteadyClockTimePoint.
        if ctx.command_id
            == command::GET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_UPDATED_TIME
        {
            let tp = self
                .shared
                .automatic_correction_updated_time
                .load(Ordering::Relaxed);
            return ServiceReply::ok(steady_time_point(tp).to_vec());
        }
        // CalculateMonotonicSystemClockBaseTimePoint (300, 4.0.0+) -> s64. C#
        // `IStaticServiceForPsc`: read a `SystemClockContext`; if its clock-source
        // id matches the steady clock's, reply `context.Offset + steadyTimePoint -
        // tickSeconds` (the POSIX time the system clock had at tick 0, which the
        // guest SDK's time library asserts on during init), else `TimeMismatch`.
        // (C#'s `UninitializedClock` guard cannot trigger here: this model's
        // steady clock is constructed initialized.) The steady clock here *is*
        // the tick source with a zero setup value (`steadyTimePoint ==
        // tickSeconds`), so the subtraction cancels and the base time point is
        // exactly the context's offset.
        if ctx.command_id == command::CALCULATE_MONOTONIC_SYSTEM_CLOCK_BASE_TIME_POINT {
            let Some(context_bytes) = ctx.input.get(0..32) else {
                return ServiceReply::err(crate::services::INVALID_REQUEST);
            };
            let offset = i64::from_le_bytes(context_bytes[0..8].try_into().expect("8-byte slice"));
            let source_id =
                u128::from_le_bytes(context_bytes[16..32].try_into().expect("16-byte slice"));
            if source_id != CLOCK_SOURCE_ID {
                return ServiceReply::err(rc::TIME_MISMATCH);
            }
            return ServiceReply::ok(offset.to_le_bytes().to_vec());
        }
        // GetClockSnapshot (400, 4.0.0+): build the snapshot from the service's
        // own user/network clock contexts (C# reads them off the standard
        // clocks; both share this model's single clock) and write it to the
        // request's type-0x1a receive buffer.
        if ctx.command_id == command::GET_CLOCK_SNAPSHOT {
            let Some(&snapshot_type) = ctx.input.first() else {
                return ServiceReply::err(crate::services::INVALID_REQUEST);
            };
            let steady = self.shared.steady_seconds();
            let context = system_clock_context(self.shared.posix() - steady, steady);
            return match clock_snapshot(&self.shared, &context, &context, steady, snapshot_type) {
                Ok(snapshot) => ServiceReply {
                    recv_data: snapshot,
                    ..ServiceReply::ok(vec![])
                },
                Err(code) => ServiceReply::err(code),
            };
        }
        // GetClockSnapshotFromSystemClockContext (401, 4.0.0+): as 400, but from
        // two caller-supplied contexts (`u8 type`, 7 alignment bytes, then the
        // two 32-byte `SystemClockContext`s -- C# skips 7 after the type byte).
        if ctx.command_id == command::GET_CLOCK_SNAPSHOT_FROM_SYSTEM_CLOCK_CONTEXT {
            let (Some(&snapshot_type), Some(user), Some(network)) = (
                ctx.input.first(),
                ctx.input.get(8..40),
                ctx.input.get(40..72),
            ) else {
                return ServiceReply::err(crate::services::INVALID_REQUEST);
            };
            let steady = self.shared.steady_seconds();
            return match clock_snapshot(&self.shared, user, network, steady, snapshot_type) {
                Ok(snapshot) => ServiceReply {
                    recv_data: snapshot,
                    ..ServiceReply::ok(vec![])
                },
                Err(code) => ServiceReply::err(code),
            };
        }
        // Each clock domain is built (borrowing the shared state) before it is
        // staged, so the `pending` push does not overlap the `self` reads.
        let system_clock = |this: &Self, mask: u32| -> Box<dyn IpcService> {
            Box::new(ISystemClock::new(
                Arc::clone(&this.shared),
                this.writable(mask),
            ))
        };
        let object: Box<dyn IpcService> = match ctx.command_id {
            // GetStandardUserSystemClock (0) / GetStandardNetworkSystemClock (1) /
            // GetStandardLocalSystemClock (4) / GetEphemeralNetworkSystemClock (5):
            // each vends an ISystemClock; only the matching writable mask permits
            // SetCurrentTime.
            0 => system_clock(self, permission::USER_SYSTEM_CLOCK_WRITABLE),
            1 | 5 => system_clock(self, permission::NETWORK_SYSTEM_CLOCK_WRITABLE),
            4 => system_clock(self, permission::LOCAL_SYSTEM_CLOCK_WRITABLE),
            // GetStandardSteadyClock (2) -> ISteadyClock.
            2 => Box::new(ISteadyClock::new(Arc::clone(&self.shared))),
            // GetTimeZoneService (3) -> ITimeZoneService.
            3 => Box::new(ITimeZoneService::new(
                Arc::clone(&self.shared),
                self.writable(permission::TIMEZONE_WRITABLE),
            )),
            _ => return ServiceReply::err(rc::UNKNOWN_COMMAND),
        };
        vend(&mut self.pending, object)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        if ctx.command_id == command::CALCULATE_STANDARD_USER_SYSTEM_CLOCK_DIFFERENCE_BY_USER {
            let Some((s1, s2)) = read_two_clock_snapshots(ctx, memory) else {
                return ServiceReply::err(crate::services::INVALID_REQUEST);
            };
            let diff = calculate_user_clock_difference_by_user(&s1, &s2);
            return ServiceReply::ok(diff.to_le_bytes().to_vec());
        }
        if ctx.command_id == command::CALCULATE_SPAN_BETWEEN {
            let Some((s1, s2)) = read_two_clock_snapshots(ctx, memory) else {
                return ServiceReply::err(crate::services::INVALID_REQUEST);
            };
            return match calculate_span_between(&s1, &s2) {
                Ok(span) => ServiceReply::ok(span.to_le_bytes().to_vec()),
                Err(code) => ServiceReply::err(code),
            };
        }
        self.dispatch_with_in_objects(ctx, in_objects)
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending_memories)
    }
}

/// `ISystemClock` -- a system clock domain (user / network / local). Reads the
/// current POSIX time and its `SystemClockContext`; setting it requires the
/// port's write permission.
struct ISystemClock {
    shared: Arc<TimeShared>,
    write_permission: bool,
    /// The clock-update event, created on first request (as upstream).
    operation_event: Option<ServiceEvent>,
    pending_events: Vec<ServiceEvent>,
}

impl ISystemClock {
    const fn new(shared: Arc<TimeShared>, write_permission: bool) -> Self {
        Self {
            shared,
            write_permission,
            operation_event: None,
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for ISystemClock {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetCurrentTime() -> nn::time::PosixTime (i64).
            0 => ServiceReply::ok(self.shared.posix().to_le_bytes().to_vec()),
            // SetCurrentTime (1) / SetSystemClockContext (3): a fixed host clock is
            // not settable here; accepted only with write permission, with no
            // observable effect.
            1 | 3 if self.write_permission => ServiceReply::ok(vec![]),
            1 | 3 => ServiceReply::err(rc::PERMISSION_DENIED),
            // GetSystemClockContext() -> nn::time::SystemClockContext.
            2 => {
                let steady = self.shared.steady_seconds();
                let offset = self.shared.posix() - steady;
                ServiceReply::ok(system_clock_context(offset, steady))
            }
            // GetOperationEventReadableHandle() -> handle<copy>: a clock-update
            // event (never signalled here -- the host clock does not jump).
            4 => {
                let event = self
                    .operation_event
                    .get_or_insert_with(ServiceEvent::new)
                    .clone();
                self.pending_events.push(event);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(rc::UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `ISteadyClock` -- the monotonic steady clock. Reads the current
/// `SteadyClockTimePoint`.
struct ISteadyClock {
    shared: Arc<TimeShared>,
}

impl ISteadyClock {
    const fn new(shared: Arc<TimeShared>) -> Self {
        Self { shared }
    }
}

impl IpcService for ISteadyClock {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetCurrentTimePoint() -> nn::time::SteadyClockTimePoint.
            0 => ServiceReply::ok(steady_time_point(self.shared.steady_seconds()).to_vec()),
            // GetTestOffset (2) / GetInternalOffset (200) -> nn::TimeSpanType (0).
            2 | 200 => ServiceReply::ok(0i64.to_le_bytes().to_vec()),
            // GetRtcValue(100) -> i64 current POSIX seconds.
            100 => ServiceReply::ok(self.shared.posix().to_le_bytes().to_vec()),
            // IsRtcResetDetected(101) -> bool (false).
            101 => ServiceReply::ok(vec![0]),
            // GetSetupResultValue(102) -> u32 (0 = Success).
            102 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(rc::UNKNOWN_COMMAND),
        }
    }
}

/// The device location-name field width (`nn::time::LocationName`, 0x24 bytes).
const LOCATION_NAME_LEN: usize = 0x24;

/// `ITimeZoneService` -- the device time zone (C# `ITimeZoneServiceForGlue`
/// over the shared `TimeZoneManager` state): the firmware-parsed device rule
/// drives the calendar conversions, and `LoadTimeZoneRule` parses any listed
/// location's `TZif` into the caller's buffer.
struct ITimeZoneService {
    shared: Arc<TimeShared>,
    write_permission: bool,
}

impl ITimeZoneService {
    const fn new(shared: Arc<TimeShared>, write_permission: bool) -> Self {
        Self {
            shared,
            write_permission,
        }
    }
}

/// Encode a `LocationName`: an ASCII name zero-padded to [`LOCATION_NAME_LEN`].
fn location_name(name: &str) -> Vec<u8> {
    let mut out = vec![0u8; LOCATION_NAME_LEN];
    let bytes = name.as_bytes();
    let len = bytes.len().min(LOCATION_NAME_LEN);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

/// Days since 1970-01-01 for a proleptic-Gregorian date (`month` 1..=12, `day`
/// 1-based). Howard Hinnant's `days_from_civil` -- exact for all dates.
const fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The proleptic-Gregorian date (`year`, `month` 1..=12, `day` 1-based) of a day
/// count since 1970-01-01. Inverse of [`days_from_civil`].
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (if month <= 2 { y + 1 } else { y }, month, day)
}

/// Encode `posix` (seconds since 1970-01-01 UTC) as a 32-byte `nn::time::sf`
/// `CalendarInfo` for a UTC device (no DST, GMT offset 0): an 8-byte
/// `CalendarTime` followed by a 24-byte `CalendarAdditionalInfo`. Matches C#
/// `TimeZone.cs` IPC wire field bases -- year is full, **month is 1-based**
/// (`1..=12`), day is 1-based (`1..=31`), and `DayOfWeek`/`DayOfYear` are
/// 0-based (`DayOfWeek` 0 = Sunday).
fn utc_calendar_info(posix: i64) -> Vec<u8> {
    let days = posix.div_euclid(86_400);
    let secs = posix.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let day_of_week = (days.rem_euclid(7) + 4).rem_euclid(7); // 1970-01-01 = Thursday (4)
    let day_of_year = days - days_from_civil(year, 1, 1);

    let byte = |v: i64| u8::try_from(v).unwrap_or(0);
    let mut out = Vec::with_capacity(32);
    // CalendarTime (8 bytes).
    out.extend_from_slice(&i16::try_from(year).unwrap_or(0).to_le_bytes());
    out.push(byte(month)); // 1-based month (Nintendo IPC wire range 1..=12)
    out.push(byte(day)); // 1-based day
    out.push(byte(secs / 3600));
    out.push(byte((secs % 3600) / 60));
    out.push(byte(secs % 60));
    out.push(0); // trailing pad
    // CalendarAdditionalInfo (24 bytes).
    out.extend_from_slice(&u32::try_from(day_of_week).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&u32::try_from(day_of_year).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(b"UTC\0\0\0\0\0"); // TimezoneName (8 bytes)
    out.push(0); // IsDaySavingTime
    out.extend_from_slice(&[0u8; 3]); // padding
    out.extend_from_slice(&0i32.to_le_bytes()); // GmtOffset
    out
}

impl ITimeZoneService {
    /// `LoadLocationNameList` (cmd 3): write `LocationName`s from `index` on into
    /// the receive buffer. C# quirk kept: entries below `index` still consume the
    /// `bufferSize / 0x24` budget.
    fn load_location_name_list(&self, ctx: &ServiceContext) -> ServiceReply {
        let index = ctx.input.get(0..4).map_or(0, |b| {
            usize::try_from(u32::from_le_bytes(b.try_into().unwrap_or([0; 4]))).unwrap_or(0)
        });
        let budget = ctx.request.recv_buffers.first().map_or(0, |d| {
            usize::try_from(d.size / LOCATION_NAME_LEN as u64).unwrap_or(0)
        });
        let mut out = Vec::new();
        let mut count = 0u32;
        for (i, name) in self
            .shared
            .time_zone
            .lock()
            .location_names
            .iter()
            .enumerate()
        {
            if i >= budget {
                break;
            }
            if i < index {
                continue;
            }
            if name.len() > LOCATION_NAME_LEN {
                return ServiceReply::err(time_zone::time_rc::LOCATION_NAME_TOO_LONG);
            }
            out.extend_from_slice(&location_name(name));
            count += 1;
        }
        ServiceReply {
            recv_data: out,
            ..ServiceReply::ok(count.to_le_bytes().to_vec())
        }
    }

    /// `LoadTimeZoneRule` (cmd 4): parse the named location's `TZif` into the
    /// caller's 0x4000 receive buffer. C# throws when the system archive is
    /// missing; with no database installed we answer `TimeZoneNotFound` instead
    /// (the run continues -- divergence documented over crashing the emulator).
    fn load_time_zone_rule(&self, ctx: &ServiceContext) -> ServiceReply {
        let name = inline_location_name(ctx.input);
        // Clone the blob out so the state lock drops before the parse.
        let Some(tzif) = self
            .shared
            .time_zone
            .lock()
            .blobs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, t)| t.clone())
        else {
            // Built-in UTC fallback when no firmware TimeZoneBinary archive is loaded.
            if name == "UTC" || name == "Etc/UTC" || name == "GMT" {
                let rule = time_zone::TimeZoneRule::new();
                return ServiceReply {
                    recv_data: rule.as_bytes().to_vec(),
                    ..ServiceReply::ok(vec![])
                };
            }
            return ServiceReply::err(time_zone::time_rc::TIME_ZONE_NOT_FOUND);
        };
        let mut rule = time_zone::TimeZoneRule::new();
        if !time_zone::parse_time_zone_binary(&mut rule, &tzif) {
            return ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED);
        }
        ServiceReply {
            recv_data: rule.as_bytes().to_vec(),
            ..ServiceReply::ok(vec![])
        }
    }

    /// `ToCalendarTime` (100, caller rule) / `ToCalendarTimeWithMyRule` (101).
    fn to_calendar(&self, ctx: &ServiceContext, my_rule: bool) -> ServiceReply {
        let posix = i64::from_le_bytes(
            ctx.input
                .get(0..8)
                .map_or([0; 8], |b| b.try_into().unwrap_or([0; 8])),
        );
        let convert =
            |rule: &time_zone::TimeZoneRule| match time_zone::to_calendar_time(rule, posix) {
                Ok((calendar, info)) => ServiceReply::ok(encode_calendar_info(calendar, &info)),
                Err(code) => ServiceReply::err(code),
            };
        if my_rule {
            convert(&self.shared.time_zone.lock().rule)
        } else {
            caller_rule(ctx).map_or_else(
                || ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED),
                |rule| convert(&rule),
            )
        }
    }

    /// `ToPosixTime` (201, caller rule) / `ToPosixTimeWithMyRule` (202): one
    /// result (no leap seconds) written to the receive-list buffer, count in the
    /// reply.
    fn to_posix(&self, ctx: &ServiceContext, my_rule: bool) -> ServiceReply {
        let calendar = decode_calendar_time(ctx.input);
        let convert =
            |rule: &time_zone::TimeZoneRule| match time_zone::to_posix_time(rule, calendar) {
                Ok(posix) => ServiceReply {
                    recv_data: posix.to_le_bytes().to_vec(),
                    ..ServiceReply::ok(1u32.to_le_bytes().to_vec())
                },
                Err(code) => ServiceReply::err(code),
            };
        if my_rule {
            convert(&self.shared.time_zone.lock().rule)
        } else {
            caller_rule(ctx).map_or_else(
                || ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED),
                |rule| convert(&rule),
            )
        }
    }
}

impl IpcService for ITimeZoneService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetDeviceLocationName() -> nn::time::LocationName.
            0 => ServiceReply::ok(location_name(&self.shared.time_zone.lock().location)),
            // SetDeviceLocationName(LocationName): write-gated; reparse the named
            // location's TZif and swap the device rule (C# `TimeZoneManager.
            // SetDeviceLocationNameWithTimeZoneRule`).
            1 if self.write_permission => {
                let name = inline_location_name(ctx.input);
                let mut state = self.shared.time_zone.lock();
                let Some(tzif) = state
                    .blobs
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, t)| t.clone())
                else {
                    return ServiceReply::err(time_zone::time_rc::TIME_ZONE_NOT_FOUND);
                };
                let mut rule = time_zone::TimeZoneRule::new();
                if !time_zone::parse_time_zone_binary(&mut rule, &tzif) {
                    return ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED);
                }
                state.rule = rule;
                state.location = name;
                drop(state);
                ServiceReply::ok(vec![])
            }
            1 => ServiceReply::err(rc::PERMISSION_DENIED),
            // GetTotalLocationNameCount() -> u32 (0 until the firmware database
            // is installed, mirroring C#'s never-set count without the archive).
            2 => {
                let count =
                    u32::try_from(self.shared.time_zone.lock().location_names.len()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            3 => self.load_location_name_list(ctx),
            4 => self.load_time_zone_rule(ctx),
            // GetTimeZoneRuleVersion(5) -> 0x10-byte version string ("2026a").
            5 => {
                let mut ver = [0u8; 0x10];
                ver[..5].copy_from_slice(b"2026a");
                ServiceReply::ok(ver.to_vec())
            }
            // GetDeviceLocationNameAndUpdatedTime(6) -> (LocationName 0x24 + pad4 + SteadyClockTimePoint 0x18).
            6 => {
                let mut out = location_name(&self.shared.time_zone.lock().location);
                out.extend_from_slice(&[0u8; 4]);
                out.extend_from_slice(&steady_time_point(0));
                ServiceReply::ok(out)
            }
            // ParseTimeZoneBinary(8): parses send_data[0] TZif into recv_data TimeZoneRule.
            8 => {
                let Some(tzif) = ctx.request.send_data.first() else {
                    return ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED);
                };
                let mut rule = time_zone::TimeZoneRule::new();
                if !time_zone::parse_time_zone_binary(&mut rule, tzif) {
                    return ServiceReply::err(time_zone::time_rc::TIME_ZONE_CONVERSION_FAILED);
                }
                ServiceReply {
                    recv_data: rule.as_bytes().to_vec(),
                    ..ServiceReply::ok(vec![])
                }
            }
            // GetDeviceLocationNameOperationEventReadableHandle(9) -> unsignalled event copy handle.
            9 => ServiceReply::ok(vec![]),
            100 => self.to_calendar(ctx, false),
            101 => self.to_calendar(ctx, true),
            201 => self.to_posix(ctx, false),
            202 => self.to_posix(ctx, true),
            _ => ServiceReply::err(rc::UNKNOWN_COMMAND),
        }
    }
}

/// Read the inline 0x24-byte `LocationName` argument (ASCII, NUL-truncated).
fn inline_location_name(input: &[u8]) -> String {
    let field = input.get(0..LOCATION_NAME_LEN).unwrap_or(input);
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// The caller-passed `TimeZoneRule` send buffer of cmds 100/201, `None` when it
/// is not exactly 0x4000 bytes. C# aborts on a mis-sized buffer; the callers
/// answer `TimeZoneConversionFailed` instead of crashing the emulator
/// (divergence documented).
fn caller_rule(ctx: &ServiceContext) -> Option<time_zone::TimeZoneRule> {
    ctx.request
        .send_data
        .first()
        .and_then(|bytes| time_zone::TimeZoneRule::from_bytes(bytes))
}

/// Encode the 0x20-byte `nn::time::sf::CalendarInfo` IPC reply: the 8-byte
/// `CalendarTime` (IPC month is 1-based; C# writes `internalMonth + 1`) then the
/// 0x18-byte `CalendarAdditionalInfo`.
fn encode_calendar_info(
    calendar: time_zone::CalendarTimeInternal,
    info: &time_zone::CalendarAdditionalInfo,
) -> Vec<u8> {
    let byte = |v: i8| v.to_le_bytes()[0];
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(&i16::try_from(calendar.year).unwrap_or(0).to_le_bytes());
    out.push(byte(calendar.month.wrapping_add(1)));
    out.push(byte(calendar.day));
    out.push(byte(calendar.hour));
    out.push(byte(calendar.minute));
    out.push(byte(calendar.second));
    out.push(0); // trailing pad
    out.extend_from_slice(&info.day_of_week.to_le_bytes());
    out.extend_from_slice(&info.day_of_year.to_le_bytes());
    out.extend_from_slice(&info.timezone_name);
    out.push(u8::from(info.is_dst));
    out.extend_from_slice(&[0u8; 3]); // padding
    out.extend_from_slice(&info.gmt_offset.to_le_bytes());
    out
}

/// Decode the 8-byte IPC `CalendarTime` argument of cmds 201/202 (IPC month is
/// 1-based; the internal month is 0-based, C# reads `ipcMonth - 1`).
fn decode_calendar_time(input: &[u8]) -> time_zone::CalendarTimeInternal {
    let field = |i: usize| input.get(i).copied().unwrap_or(0);
    #[allow(clippy::cast_possible_wrap)] // the wire bytes are the i8 encodings
    time_zone::CalendarTimeInternal {
        year: i64::from(i16::from_le_bytes([field(0), field(1)])),
        month: (field(2) as i8).wrapping_sub(1),
        day: field(3) as i8,
        hour: field(4) as i8,
        minute: field(5) as i8,
        second: field(6) as i8,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Arc, Clock, FixedClock, TimeService, TimeShared, command, permission, steady_time_point,
        system_clock_context,
    };
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn shared() -> Arc<TimeShared> {
        Arc::new(TimeShared::new(
            Box::new(FixedClock(1_700_000_000)) as Box<dyn Clock>
        ))
    }

    fn call(svc: &mut dyn IpcService, command_id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    /// Pop the sub-object the static service just vended.
    fn resolve(svc: &mut TimeService) -> Box<dyn IpcService> {
        svc.take_pending_objects().pop().expect("vended object")
    }

    /// The static service vends an `ISystemClock` whose `GetCurrentTime` reports
    /// the clock's POSIX time.
    #[test]
    fn user_system_clock_reports_the_current_time() {
        let mut svc = TimeService::new(shared(), permission::ADMIN);
        assert_eq!(
            call(&mut svc, command::GET_STANDARD_USER_SYSTEM_CLOCK, &[]).result,
            0
        );
        let mut clock = resolve(&mut svc);
        let reply = call(clock.as_mut(), 0, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(
            u64::from_le_bytes(reply.output[0..8].try_into().unwrap()),
            1_700_000_000
        );
    }

    /// The user port denies `SetCurrentTime`; the admin port accepts it.
    #[test]
    fn set_current_time_is_permission_gated() {
        let mut user = TimeService::new(shared(), permission::USER);
        assert_eq!(
            call(&mut user, command::GET_STANDARD_USER_SYSTEM_CLOCK, &[]).result,
            0
        );
        let mut user_clock = resolve(&mut user);
        assert_eq!(
            call(user_clock.as_mut(), 1, &0i64.to_le_bytes()).result,
            super::rc::PERMISSION_DENIED
        );

        let mut admin = TimeService::new(shared(), permission::ADMIN);
        assert_eq!(
            call(&mut admin, command::GET_STANDARD_USER_SYSTEM_CLOCK, &[]).result,
            0
        );
        let mut admin_clock = resolve(&mut admin);
        assert_eq!(call(admin_clock.as_mut(), 1, &0i64.to_le_bytes()).result, 0);
    }

    /// The steady clock vends a 24-byte time point; the system clock context is
    /// 32 bytes and embeds the same clock-source id, so they compare.
    #[test]
    fn steady_clock_and_context_share_the_clock_source_id() {
        let point = steady_time_point(5);
        assert_eq!(point.len(), 24);
        let context = system_clock_context(7, 5);
        assert_eq!(context.len(), 32);
        // The context's steady time point (bytes 8..32) matches a standalone one.
        assert_eq!(&context[8..32], &point);
    }

    /// The static service vends the steady clock (cmd 2) and the time-zone service
    /// (cmd 3); the time-zone service reports the UTC device location.
    #[test]
    fn vends_steady_clock_and_time_zone_service() {
        let mut svc = TimeService::new(shared(), permission::ADMIN);
        assert_eq!(
            call(&mut svc, command::GET_STANDARD_STEADY_CLOCK, &[]).result,
            0
        );
        let mut steady = resolve(&mut svc);
        assert_eq!(call(steady.as_mut(), 0, &[]).output.len(), 24);

        assert_eq!(
            call(&mut svc, command::GET_TIME_ZONE_SERVICE, &[]).result,
            0
        );
        let mut tz = resolve(&mut svc);
        let name = call(tz.as_mut(), 0, &[]);
        assert_eq!(name.result, 0);
        assert_eq!(&name.output[0..3], b"UTC");
        assert_eq!(name.output.len(), super::LOCATION_NAME_LEN);
    }

    /// The time-zone service converts POSIX <-> UTC calendar time. The game's
    /// time init drives `LoadTimeZoneRule` (4), `ToCalendarTimeWithMyRule` (101)
    /// and `ToPosixTime` (201); leaving them unimplemented aborted the boot.
    #[test]
    fn time_zone_service_converts_utc_calendar() {
        let state = shared();
        // A minimal Nintendo-"cooked" TZif: one type, no transitions, "UTC"
        // abbreviation, "\nUTC0\n" POSIX trailer -- the shape LoadTimeZoneRule
        // parses from the firmware TimeZoneBinary archive.
        let mut tzif = Vec::new();
        tzif.extend_from_slice(b"TZif2");
        tzif.extend_from_slice(&[0u8; 15]); // reserved
        for count in [1u32, 1, 0, 0, 1, 4] {
            // ttisGMT, ttisSTD, leap, time, type, char -- big-endian.
            tzif.extend_from_slice(&count.to_be_bytes());
        }
        tzif.extend_from_slice(&0i32.to_be_bytes()); // tti[0].gmtOffset
        tzif.push(0); // isdst
        tzif.push(0); // abbreviation index
        tzif.extend_from_slice(b"UTC\0"); // chars
        tzif.push(1); // isstd[0]
        tzif.push(1); // isgmt[0]
        tzif.extend_from_slice(b"\nUTC0\n"); // POSIX trailer
        assert!(state.set_time_zone_database(
            vec!["UTC".to_owned()],
            vec![("UTC".to_owned(), tzif)],
            "UTC"
        ));

        let mut svc = TimeService::new(state, permission::ADMIN);
        assert_eq!(
            call(&mut svc, command::GET_TIME_ZONE_SERVICE, &[]).result,
            0
        );
        let mut tz = resolve(&mut svc);

        // GetTotalLocationNameCount sees the installed database.
        let count = call(tz.as_mut(), 2, &[]);
        assert_eq!(
            u32::from_le_bytes(count.output[0..4].try_into().unwrap()),
            1
        );

        // LoadTimeZoneRule fills the guest's 0x4000 receive buffer with the
        // parsed rule (the guest reads it client-side).
        let rule = call(tz.as_mut(), 4, &super::location_name("UTC"));
        assert_eq!(rule.result, 0);
        assert_eq!(rule.recv_data.len(), 0x4000);
        assert_ne!(
            &rule.recv_data[..16],
            &[0u8; 16][..],
            "parsed rule is not all zeros"
        );

        // Epoch 0 -> 1970-01-01 00:00:00 UTC, a Thursday. IPC month is 1-based.
        let cal = call(tz.as_mut(), 101, &0i64.to_le_bytes());
        assert_eq!(cal.result, 0);
        assert_eq!(cal.output.len(), 32);
        assert_eq!(
            i16::from_le_bytes(cal.output[0..2].try_into().unwrap()),
            1970
        );
        assert_eq!(cal.output[2], 1, "January (IPC month is 1-based)");
        assert_eq!(cal.output[3], 1, "day 1");
        assert_eq!(
            u32::from_le_bytes(cal.output[8..12].try_into().unwrap()),
            4,
            "Thursday"
        );
        assert_eq!(&cal.output[16..19], b"UTC", "timezone name");

        // A known timestamp: 2023-11-14 22:13:20 UTC, a Tuesday.
        let cal = call(tz.as_mut(), 101, &1_700_000_000i64.to_le_bytes());
        assert_eq!(
            i16::from_le_bytes(cal.output[0..2].try_into().unwrap()),
            2023
        );
        assert_eq!(cal.output[2], 11, "November (IPC month is 1-based)");
        assert_eq!(cal.output[3], 14);
        assert_eq!(cal.output[4], 22, "hour");
        assert_eq!(cal.output[5], 13, "minute");
        assert_eq!(cal.output[6], 20, "second");
        assert_eq!(
            u32::from_le_bytes(cal.output[8..12].try_into().unwrap()),
            2,
            "Tuesday"
        );

        // ToPosixTimeWithMyRule round-trips the CalendarTime to the timestamp.
        let posix = call(tz.as_mut(), 202, &cal.output[0..8]);
        assert_eq!(posix.result, 0);
        assert_eq!(
            u32::from_le_bytes(posix.output[0..4].try_into().unwrap()),
            1,
            "one result"
        );
        assert_eq!(
            i64::from_le_bytes(posix.recv_data[0..8].try_into().unwrap()),
            1_700_000_000
        );
    }

    /// `GetSharedMemoryNativeHandle` (20) hands back the time shared memory, whose
    /// double-buffered fields carry the shared clock-source id and a 1:1 continuous
    /// adjustment so the guest's steady clock tracks its own tick counter.
    #[test]
    fn vends_the_time_shared_memory() {
        use super::shm;
        let mut svc = TimeService::new(shared(), permission::ADMIN);
        assert_eq!(
            call(&mut svc, command::GET_SHARED_MEMORY_NATIVE_HANDLE, &[]).result,
            0
        );
        let mem = svc.take_pending_memories().pop().expect("shared memory");
        let bytes = mem.read();
        assert_eq!(bytes.len(), super::TIME_SHARED_MEMORY_SIZE);

        // SteadyClockContext slot 0 (base + 4 + padding 4): InternalOffset then the
        // clock-source id.
        let steady = shm::STEADY_CLOCK_CONTEXT + 8;
        assert_eq!(
            u64::from_le_bytes(bytes[steady..steady + 8].try_into().unwrap()),
            0
        );
        assert_eq!(
            u128::from_le_bytes(bytes[steady + 8..steady + 24].try_into().unwrap()),
            super::CLOCK_SOURCE_ID
        );

        // ContinuousAdjustmentTimePoint slot 0: Multiplier = 1, DivisorLog2 = 0.
        let adj = shm::CONTINUOUS_ADJUSTMENT_TIME_POINT + 8;
        assert_eq!(
            i64::from_le_bytes(bytes[adj + 8..adj + 16].try_into().unwrap()),
            1
        );
        assert_eq!(
            i64::from_le_bytes(bytes[adj + 16..adj + 24].try_into().unwrap()),
            0
        );
    }

    /// `CalculateMonotonicSystemClockBaseTimePoint` (300) round-trips a context
    /// the service itself vended: the base time point is the context's offset
    /// (the POSIX time at tick 0). The guest SDK's time library calls this during
    /// init and aborts (`svcBreak`, module-162 assert) if it is unhandled --
    /// Pokémon Let's Go died on exactly that.
    #[test]
    fn monotonic_base_time_point_round_trips_a_vended_context() {
        let mut svc = TimeService::new(shared(), permission::USER);
        assert_eq!(
            call(&mut svc, command::GET_STANDARD_USER_SYSTEM_CLOCK, &[]).result,
            0
        );
        let mut clock = resolve(&mut svc);
        // GetSystemClockContext (2) -> the context whose offset satisfies
        // posix = offset + steady.
        let context = call(clock.as_mut(), 2, &[]);
        assert_eq!(context.result, 0);
        let offset = i64::from_le_bytes(context.output[0..8].try_into().unwrap());

        let reply = call(
            &mut svc,
            command::CALCULATE_MONOTONIC_SYSTEM_CLOCK_BASE_TIME_POINT,
            &context.output,
        );
        assert_eq!(reply.result, 0);
        let base = i64::from_le_bytes(reply.output[0..8].try_into().unwrap());
        assert_eq!(base, offset);
        // The base time point is the boot-time POSIX clock: with a fresh steady
        // clock (steady == 0) it equals the fixed clock's current time.
        assert_eq!(base, 1_700_000_000);
    }

    /// A context carrying a foreign clock-source id is rejected with
    /// `TimeMismatch` (C# compares against the steady clock's id); a truncated
    /// context is rejected as an invalid request.
    #[test]
    fn monotonic_base_time_point_rejects_foreign_or_short_contexts() {
        let mut svc = TimeService::new(shared(), permission::USER);

        let mut foreign = super::system_clock_context(123, 0);
        foreign[16..32].copy_from_slice(&0xDEAD_BEEFu128.to_le_bytes());
        let reply = call(
            &mut svc,
            command::CALCULATE_MONOTONIC_SYSTEM_CLOCK_BASE_TIME_POINT,
            &foreign,
        );
        assert_eq!(reply.result, super::rc::TIME_MISMATCH);

        let reply = call(
            &mut svc,
            command::CALCULATE_MONOTONIC_SYSTEM_CLOCK_BASE_TIME_POINT,
            &[0u8; 16],
        );
        assert_eq!(reply.result, crate::services::INVALID_REQUEST);
    }

    /// `GetClockSnapshot` (400) fills the 0xD0-byte `ClockSnapshot` in the
    /// receive buffer: contexts, POSIX times, UTC calendars, the steady time
    /// point, the UTC location and the caller's type byte. The game's SDK
    /// asserts on this call during init (Let's Go module 162).
    #[test]
    fn get_clock_snapshot_reports_both_clocks() {
        let mut svc = TimeService::new(shared(), permission::USER);
        let reply = call(&mut svc, command::GET_CLOCK_SNAPSHOT, &[1u8]);
        assert_eq!(reply.result, 0);
        assert!(
            reply.output.is_empty(),
            "the snapshot travels in the receive buffer"
        );
        let snap = &reply.recv_data;
        assert_eq!(snap.len(), 0xD0);

        // With a fresh steady clock (steady == 0) both POSIX times are the
        // fixed clock's value, and both contexts carry the shared source id.
        let user_time = i64::from_le_bytes(snap[0x40..0x48].try_into().unwrap());
        let network_time = i64::from_le_bytes(snap[0x48..0x50].try_into().unwrap());
        assert_eq!(user_time, 1_700_000_000);
        assert_eq!(network_time, 1_700_000_000);
        let source = u128::from_le_bytes(snap[0x10..0x20].try_into().unwrap());
        assert_eq!(source, super::CLOCK_SOURCE_ID);

        // 2023-11-14 22:13:20 UTC: CalendarTime is {year i16, month1 u8, day u8,
        // h, m, s, pad}; the additional info leads with day-of-week (Tuesday=2).
        assert_eq!(&snap[0x50..0x58], &[0xE7, 0x07, 11, 14, 22, 13, 20, 0]);
        assert_eq!(u32::from_le_bytes(snap[0x60..0x64].try_into().unwrap()), 2);
        // SteadyClockTimePoint at 0x90 carries the shared source id.
        let steady_source = u128::from_le_bytes(snap[0x98..0xA8].try_into().unwrap());
        assert_eq!(steady_source, super::CLOCK_SOURCE_ID);
        assert_eq!(&snap[0xA8..0xAB], b"UTC");
        assert_eq!(snap[0xCC], 0, "automatic correction is disabled");
        assert_eq!(snap[0xCD], 1, "the caller's type byte is echoed");
    }

    /// `GetClockSnapshotFromSystemClockContext` (401) builds the snapshot from
    /// caller-supplied contexts (type byte, 7 pad bytes, two 32-byte contexts):
    /// a foreign user context is `TimeMismatch`, a foreign network context only
    /// zeroes `NetworkTime` (C# `ClockSnapshot.GetCurrentTime`).
    #[test]
    fn get_clock_snapshot_from_contexts_handles_foreign_sources() {
        let mut svc = TimeService::new(shared(), permission::USER);
        let good = super::system_clock_context(100, 0);
        let mut foreign = good.clone();
        foreign[16..32].copy_from_slice(&0xDEAD_BEEFu128.to_le_bytes());

        let mut input = vec![2u8, 0, 0, 0, 0, 0, 0, 0];
        input.extend_from_slice(&good);
        input.extend_from_slice(&foreign);
        let reply = call(
            &mut svc,
            command::GET_CLOCK_SNAPSHOT_FROM_SYSTEM_CLOCK_CONTEXT,
            &input,
        );
        assert_eq!(reply.result, 0);
        let snap = &reply.recv_data;
        assert_eq!(
            i64::from_le_bytes(snap[0x40..0x48].try_into().unwrap()),
            100
        );
        assert_eq!(
            i64::from_le_bytes(snap[0x48..0x50].try_into().unwrap()),
            0,
            "foreign network context zeroes NetworkTime"
        );

        // A foreign *user* context fails the whole snapshot.
        let mut input = vec![2u8, 0, 0, 0, 0, 0, 0, 0];
        input.extend_from_slice(&foreign);
        input.extend_from_slice(&good);
        let reply = call(
            &mut svc,
            command::GET_CLOCK_SNAPSHOT_FROM_SYSTEM_CLOCK_CONTEXT,
            &input,
        );
        assert_eq!(reply.result, super::rc::TIME_MISMATCH);

        // Truncated input is an invalid request.
        let reply = call(
            &mut svc,
            command::GET_CLOCK_SNAPSHOT_FROM_SYSTEM_CLOCK_CONTEXT,
            &[2u8; 40],
        );
        assert_eq!(reply.result, crate::services::INVALID_REQUEST);
    }

    #[test]
    fn network_accuracy_and_additional_static_service_commands_succeed() {
        let mut user_svc = TimeService::new(shared(), permission::USER);
        let mut admin_svc = TimeService::new(shared(), permission::ADMIN);

        // Command 200: IsStandardNetworkSystemClockAccuracySufficient -> true (Splatoon 3).
        let acc = call(
            &mut user_svc,
            command::IS_STANDARD_NETWORK_SYSTEM_CLOCK_ACCURACY_SUFFICIENT,
            &[],
        );
        assert_eq!(acc.result, 0);
        assert_eq!(acc.output, vec![1]);

        // Command 5: GetEphemeralNetworkSystemClock -> ISystemClock.
        let eph = call(
            &mut user_svc,
            command::GET_EPHEMERAL_NETWORK_SYSTEM_CLOCK,
            &[],
        );
        assert_eq!(eph.result, 0);
        let _clock = resolve(&mut user_svc);

        // Command 102: GetStandardUserSystemClockInitialYear -> 2019.
        let year = call(
            &mut user_svc,
            command::GET_STANDARD_USER_SYSTEM_CLOCK_INITIAL_YEAR,
            &[],
        );
        assert_eq!(year.result, 0);
        assert_eq!(
            u32::from_le_bytes(year.output[0..4].try_into().unwrap()),
            2019
        );

        // Commands 100 / 101 / 201: automatic correction toggle + permission check.
        assert_eq!(
            call(
                &mut user_svc,
                command::IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED,
                &[]
            )
            .output,
            vec![0]
        );
        assert_eq!(
            call(
                &mut user_svc,
                command::SET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED,
                &[1]
            )
            .result,
            super::rc::PERMISSION_DENIED
        );
        assert_eq!(
            call(
                &mut admin_svc,
                command::SET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED,
                &[1]
            )
            .result,
            0
        );
        assert_eq!(
            call(
                &mut admin_svc,
                command::IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED,
                &[]
            )
            .output,
            vec![1]
        );
        let upd = call(
            &mut admin_svc,
            command::GET_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_UPDATED_TIME,
            &[],
        );
        assert_eq!(upd.result, 0);
        assert_eq!(upd.output.len(), 24);
    }

    #[test]
    fn calculate_clock_difference_and_span_between_snapshots() {
        let mut s1 = vec![0u8; 0xD0];
        let mut s2 = vec![0u8; 0xD0];
        // Same clock source id for UserContext and SteadyClockTimePoint.
        s1[0x00..0x08].copy_from_slice(&200i64.to_le_bytes());
        s1[0x10..0x20].copy_from_slice(&super::CLOCK_SOURCE_ID.to_le_bytes());
        s2[0x00..0x08].copy_from_slice(&150i64.to_le_bytes());
        s2[0x10..0x20].copy_from_slice(&super::CLOCK_SOURCE_ID.to_le_bytes());
        assert_eq!(
            super::calculate_user_clock_difference_by_user(&s1, &s2),
            50 * 1_000_000_000
        );

        s1[0x90..0x98].copy_from_slice(&10i64.to_le_bytes());
        s1[0x98..0xA8].copy_from_slice(&super::CLOCK_SOURCE_ID.to_le_bytes());
        s2[0x90..0x98].copy_from_slice(&42i64.to_le_bytes());
        s2[0x98..0xA8].copy_from_slice(&super::CLOCK_SOURCE_ID.to_le_bytes());
        assert_eq!(
            super::calculate_span_between(&s1, &s2),
            Ok(32 * 1_000_000_000)
        );
    }

    #[test]
    fn custom_rtc_clock_offset_shifts_posix_rtc_and_shared_memory() {
        let ts = shared();
        let base_posix = ts.posix();
        let day: i64 = 86_400;
        ts.set_clock_offset_secs(day);
        assert_eq!(ts.clock_offset_secs(), day);
        assert_eq!(ts.posix(), base_posix + day);

        let mut svc = TimeService::new(Arc::clone(&ts), permission::USER);
        let rtc = call(&mut svc, command::GET_STANDARD_STEADY_CLOCK_RTC_VALUE, &[]);
        assert_eq!(rtc.result, 0);
        let rtc_secs = u64::from_le_bytes(rtc.output[0..8].try_into().unwrap());
        assert_eq!(rtc_secs, u64::try_from(base_posix + day).unwrap());

        // Negative offsets are supported too (e.g. Animal Crossing time travel).
        ts.set_clock_offset_secs(-day);
        assert_eq!(ts.posix(), base_posix - day);
    }
}
