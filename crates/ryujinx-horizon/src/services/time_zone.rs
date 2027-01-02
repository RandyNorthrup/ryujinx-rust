// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `nn::time` time-zone rules: cooked `TZif` parsing and POSIX <-> calendar
//! conversion.
//!
//! Byte-exact port of C# `Ryujinx.HLE.HOS.Services.Time.TimeZone.TimeZone`
//! (`TimeZone.cs`): `ParseTimeZoneBinary`, `ParsePosixName`,
//! `ToCalendarTimeInternal` / `CreateCalendarTime` and `ToPosixTimeInternal`,
//! plus the `TimeZoneRule` wire struct (`TimeZoneRule.cs`). The wire encoding
//! is the C# **CLR layout** of `TimeZoneRule` -- an 0x4000-byte struct the
//! guest treats as opaque -- not the native HOS layout: the `Ats` array starts
//! at the unaligned offset 0xE, right after the two bool flags. Every quirk of
//! the C# port is reproduced deliberately, bug for bug; the comments cite the
//! C# method at each site. Rule fields are little-endian; `TZif` header/body
//! integers are big-endian (C# `Detzcode32`/`Detzcode64`).
//!
//! The one deliberate difference: rules and `TZif` blobs come from the guest, so
//! malformed ones are rejected where C#'s span indexers throw.

/// Byte length of the `nn::time::TimeZoneRule` wire struct.
pub const TIME_ZONE_RULE_SIZE: usize = 0x4000;

/// `nn::time` result codes (module 116): value = `(description << 9) | 116`.
///
/// Values follow C# `Ryujinx.HLE.HOS.Services.Time.ResultCode`.
pub mod time_rc {
    use crate::services::result;

    /// `TimeNotFound` (2116-0200): no POSIX time maps to the calendar time.
    pub const TIME_NOT_FOUND: u32 = result(116, 200);
    /// `Overflow` (2116-0201): a calendar component overflowed while normalizing.
    pub const OVERFLOW: u32 = result(116, 201);
    /// `LocationNameTooLong` (2116-0801).
    pub const LOCATION_NAME_TOO_LONG: u32 = result(116, 801);
    /// `OutOfRange` (2116-0902): the time is outside the representable years.
    pub const OUT_OF_RANGE: u32 = result(116, 902);
    /// `TimeZoneConversionFailed` (2116-0903).
    pub const TIME_ZONE_CONVERSION_FAILED: u32 = result(116, 903);
    /// `TimeZoneNotFound` (2116-0989).
    pub const TIME_ZONE_NOT_FOUND: u32 = result(116, 989);
}

// -- Array bounds (C# `TimeZoneRule` constants). --

/// C# `TimeZoneRule.TzMaxTypes`.
const TZ_MAX_TYPES: usize = 128;
/// C# `TimeZoneRule.TzMaxChars`.
const TZ_MAX_CHARS: usize = 50;
/// C# `TimeZoneRule.TzMaxLeaps`.
const TZ_MAX_LEAPS: usize = 50;
/// C# `TimeZoneRule.TzMaxTimes`.
const TZ_MAX_TIMES: usize = 1000;
/// C# `TimeZoneRule.TzNameMax`.
const TZ_NAME_MAX: usize = 255;
/// C# `TimeZoneRule.TzCharsArraySize` (`2 * (TzNameMax + 1)`).
const TZ_CHARS_ARRAY_SIZE: usize = 512;

// -- TimeZoneRule wire offsets (CLR sequential layout, little-endian). --

/// `TimeCount` (i32).
const OFF_TIME_COUNT: usize = 0x0000;
/// `TypeCount` (i32).
const OFF_TYPE_COUNT: usize = 0x0004;
/// `CharCount` (i32).
const OFF_CHAR_COUNT: usize = 0x0008;
/// `GoBack` (bool, 1 byte).
const OFF_GO_BACK: usize = 0x000C;
/// `GoAhead` (bool, 1 byte).
const OFF_GO_AHEAD: usize = 0x000D;
/// `Ats[1000]` (i64 each, **unaligned** -- the CLR packs it right after the bools).
const OFF_ATS: usize = 0x000E;
/// `Types[1000]` (u8 each).
const OFF_TYPES: usize = 0x1F4E;
/// `Ttis[128]` ([`TimeTypeInfo`], 16 bytes each).
const OFF_TTIS: usize = 0x2336;
/// `Chars[512]`.
const OFF_CHARS: usize = 0x2B36;
/// `DefaultType` (i32, after 2 bytes of padding).
const OFF_DEFAULT_TYPE: usize = 0x2D38;
/// Size of one serialized `TimeTypeInfo`.
const TTI_SIZE: usize = 0x10;

// -- Calendar constants (C# `TimeZone` private constants). --

/// C# `SecondsPerDay`.
const SECONDS_PER_DAY: i32 = 86_400;
/// C# `AverageSecondsPerYear`.
const AVERAGE_SECONDS_PER_YEAR: i64 = 31_556_952;
/// C# `SecondsPerRepeat` (`YearsPerRepeat * AverageSecondsPerYear`).
const SECONDS_PER_REPEAT: i64 = 400 * AVERAGE_SECONDS_PER_YEAR;
/// C# `_yearLengths` (indexed by [`is_leap`]).
const YEAR_LENGTHS: [i32; 2] = [365, 366];
/// C# `_monthsLengths` (indexed by [`is_leap`], then 0-based month).
const MONTH_LENGTHS: [[i32; 12]; 2] = [
    [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
    [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
];
/// Size of the cooked `TZif` header (C# `TzifHeader`, 0x2C bytes).
const TZIF_HEADER_SIZE: usize = 0x2C;
/// C# `TimeZoneDefaultRule` -- substituted when a POSIX name has a dest zone
/// but no explicit rule. 15 bytes with **no** trailing NUL, so rule parsing
/// runs off its end and fails (reproduced C# quirk).
const TIME_ZONE_DEFAULT_RULE: &[u8] = b",M4.1.0,M10.5.0";

/// An owned 0x4000-byte `TimeZoneRule` in the exact C# (CLR-layout) encoding.
///
/// The buffer is always exactly [`TIME_ZONE_RULE_SIZE`] bytes; the accessors
/// mirror the C# struct fields (`TimeCount`, `Ats`, `Ttis`, ...).
pub struct TimeZoneRule(Box<[u8]>);

impl TimeZoneRule {
    /// A zeroed rule.
    #[must_use]
    pub fn new() -> Self {
        Self(vec![0u8; TIME_ZONE_RULE_SIZE].into_boxed_slice())
    }

    /// Wrap a wire-encoded rule; `None` unless `bytes` is exactly 0x4000 bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        (bytes.len() == TIME_ZONE_RULE_SIZE).then(|| Self(Box::from(bytes)))
    }

    /// The raw 0x4000-byte CLR-layout encoding.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    fn read_i32(&self, offset: usize) -> i32 {
        let mut raw = [0u8; 4];
        raw.copy_from_slice(&self.0[offset..offset + 4]);
        i32::from_le_bytes(raw)
    }

    fn write_i32(&mut self, offset: usize, value: i32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn time_count(&self) -> i32 {
        self.read_i32(OFF_TIME_COUNT)
    }

    fn set_time_count(&mut self, value: i32) {
        self.write_i32(OFF_TIME_COUNT, value);
    }

    fn type_count(&self) -> i32 {
        self.read_i32(OFF_TYPE_COUNT)
    }

    fn set_type_count(&mut self, value: i32) {
        self.write_i32(OFF_TYPE_COUNT, value);
    }

    fn char_count(&self) -> i32 {
        self.read_i32(OFF_CHAR_COUNT)
    }

    fn set_char_count(&mut self, value: i32) {
        self.write_i32(OFF_CHAR_COUNT, value);
    }

    fn go_back(&self) -> bool {
        self.0[OFF_GO_BACK] != 0
    }

    fn set_go_back(&mut self, value: bool) {
        self.0[OFF_GO_BACK] = u8::from(value);
    }

    fn go_ahead(&self) -> bool {
        self.0[OFF_GO_AHEAD] != 0
    }

    fn set_go_ahead(&mut self, value: bool) {
        self.0[OFF_GO_AHEAD] = u8::from(value);
    }

    /// Whether the conversions can follow every count and index in the rule
    /// without leaving its fixed arrays. Always true of a parsed or zeroed rule.
    fn is_convertible(&self) -> bool {
        let Some(time_count) = usize::try_from(self.time_count())
            .ok()
            .filter(|&count| count <= TZ_MAX_TIMES)
        else {
            return false;
        };
        if time_count == 0 && (self.go_ahead() || self.go_back()) {
            return false;
        }
        // An abbreviation has to end inside the pool.
        let Some(last_nul) = self.chars().iter().rposition(|&byte| byte == 0) else {
            return false;
        };
        let usable = |ty: usize| {
            ty < TZ_MAX_TYPES
                && usize::try_from(self.tti(ty).abbr_index).is_ok_and(|index| index <= last_nul)
        };
        usize::try_from(self.default_type()).is_ok_and(usable)
            && self.0[OFF_TYPES..OFF_TYPES + time_count]
                .iter()
                .all(|&ty| usable(usize::from(ty)))
    }

    /// `Ats[index]`. Panics past 1000 entries, where C#'s span indexer throws.
    fn at(&self, index: usize) -> i64 {
        assert!(index < TZ_MAX_TIMES, "TimeZoneRule.Ats index out of range");
        let offset = OFF_ATS + index * 8;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&self.0[offset..offset + 8]);
        i64::from_le_bytes(raw)
    }

    fn set_at(&mut self, index: usize, value: i64) {
        assert!(index < TZ_MAX_TIMES, "TimeZoneRule.Ats index out of range");
        let offset = OFF_ATS + index * 8;
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// `Types[index]`. Panics past 1000 entries, where C#'s span indexer throws.
    fn type_at(&self, index: usize) -> u8 {
        assert!(
            index < TZ_MAX_TIMES,
            "TimeZoneRule.Types index out of range"
        );
        self.0[OFF_TYPES + index]
    }

    fn set_type_at(&mut self, index: usize, value: u8) {
        assert!(
            index < TZ_MAX_TIMES,
            "TimeZoneRule.Types index out of range"
        );
        self.0[OFF_TYPES + index] = value;
    }

    /// `Ttis[index]`. Panics past 128 entries, where C#'s span indexer throws.
    fn tti(&self, index: usize) -> TimeTypeInfo {
        assert!(index < TZ_MAX_TYPES, "TimeZoneRule.Ttis index out of range");
        let base = OFF_TTIS + index * TTI_SIZE;
        TimeTypeInfo {
            gmt_offset: self.read_i32(base),
            is_dst: self.0[base + 4] != 0,
            abbr_index: self.read_i32(base + 8),
            is_std: self.0[base + 0xC] != 0,
            is_gmt: self.0[base + 0xD] != 0,
        }
    }

    /// Write `Ttis[index]` fields (padding bytes are left untouched, as C#
    /// field assignments do).
    fn set_tti(&mut self, index: usize, tti: TimeTypeInfo) {
        assert!(index < TZ_MAX_TYPES, "TimeZoneRule.Ttis index out of range");
        let base = OFF_TTIS + index * TTI_SIZE;
        self.write_i32(base, tti.gmt_offset);
        self.0[base + 4] = u8::from(tti.is_dst);
        self.write_i32(base + 8, tti.abbr_index);
        self.0[base + 0xC] = u8::from(tti.is_std);
        self.0[base + 0xD] = u8::from(tti.is_gmt);
    }

    /// The 512-byte `Chars` abbreviation pool.
    fn chars(&self) -> &[u8] {
        &self.0[OFF_CHARS..OFF_CHARS + TZ_CHARS_ARRAY_SIZE]
    }

    fn chars_mut(&mut self) -> &mut [u8] {
        &mut self.0[OFF_CHARS..OFF_CHARS + TZ_CHARS_ARRAY_SIZE]
    }

    fn default_type(&self) -> i32 {
        self.read_i32(OFF_DEFAULT_TYPE)
    }

    fn set_default_type(&mut self, value: i32) {
        self.write_i32(OFF_DEFAULT_TYPE, value);
    }
}

impl Default for TimeZoneRule {
    fn default() -> Self {
        Self::new()
    }
}

/// One decoded `TimeTypeInfo` (C# `TimeTypeInfo.cs`, 16 wire bytes).
#[derive(Debug, Clone, Copy, Default)]
struct TimeTypeInfo {
    /// `GmtOffset` (i32 at +0x0).
    gmt_offset: i32,
    /// `IsDaySavingTime` (bool at +0x4).
    is_dst: bool,
    /// `AbbreviationListIndex` (i32 at +0x8).
    abbr_index: i32,
    /// `IsStandardTimeDaylight` (bool at +0xC).
    is_std: bool,
    /// `IsGMT` (bool at +0xD).
    is_gmt: bool,
}

/// Internal calendar time (C# `TimeZone.CalendarTimeInternal`).
///
/// `year` is the full 64-bit value (the IPC `CalendarTime` truncates it to
/// `i16` -- that is the caller's concern) and `month` is **0-based** (the IPC
/// side is 1-based).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CalendarTimeInternal {
    /// Full year (no 1900 base).
    pub year: i64,
    /// Month, 0-based (0 = January).
    pub month: i8,
    /// Day of month, 1-based.
    pub day: i8,
    /// Hour, 0..=23.
    pub hour: i8,
    /// Minute, 0..=59.
    pub minute: i8,
    /// Second, 0..=59.
    pub second: i8,
}

/// `CalendarAdditionalInfo` fields (C# `CalendarAdditionalInfo.cs`; the IPC
/// layout is the caller's concern).
#[derive(Debug, Clone, Copy, Default)]
pub struct CalendarAdditionalInfo {
    /// Day of the week, 0-based (0 = Sunday).
    pub day_of_week: u32,
    /// Day of the year, 0-based.
    pub day_of_year: u32,
    /// NUL-padded time-zone abbreviation (at most 8 bytes of it).
    pub timezone_name: [u8; 8],
    /// Whether daylight-saving time is in effect.
    pub is_dst: bool,
    /// The applied GMT offset in seconds.
    pub gmt_offset: i32,
}

// -- Small numeric helpers. --

/// C# `IsLeap`, returned as the `_yearLengths`/`_monthsLengths` index. 64-bit,
/// where C# truncates the year to `int`: the truncated leap status disagrees
/// with [`get_leap_days`], and the year walk of [`create_calendar_time`] then
/// never settles for some years past `i32::MAX`.
const fn is_leap(year: i64) -> usize {
    if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
        1
    } else {
        0
    }
}

/// C# unchecked `(sbyte)` cast of an `int`.
const fn truncate_i8_from_i32(value: i32) -> i8 {
    i8::from_le_bytes([value.to_le_bytes()[0]])
}

/// C# unchecked `(sbyte)` cast of a `long`.
const fn truncate_i8_from_i64(value: i64) -> i8 {
    i8::from_le_bytes([value.to_le_bytes()[0]])
}

/// C# unchecked `(byte)` cast of an `int`.
const fn truncate_u8(value: i32) -> u8 {
    value.to_le_bytes()[0]
}

/// C# unchecked `(uint)` cast of a `long`.
const fn truncate_u32(value: i64) -> u32 {
    let raw = value.to_le_bytes();
    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

/// Index cast for counts already validated as non-negative, by the parser or by
/// [`TimeZoneRule::is_convertible`].
fn idx(value: i32) -> usize {
    usize::try_from(value).expect("TimeZoneRule count/index went negative")
}

/// Index cast for a small non-negative `i8` field (C# uses `sbyte` directly).
fn idx8(value: i8) -> usize {
    usize::try_from(value).expect("calendar month went negative")
}

/// Narrow a validated in-range count back to the `i32` the wire struct stores.
fn to_i32(value: usize) -> i32 {
    i32::try_from(value).expect("count exceeds i32::MAX")
}

/// C# `IncrementOverflow32`: `time = checked(time + j)`, reporting overflow
/// and leaving `time` unchanged when it happens.
fn increment_overflow32(time: &mut i32, delta: i32) -> bool {
    time.checked_add(delta).is_none_or(|value| {
        *time = value;
        false
    })
}

/// C# `IncrementOverflow64`.
fn increment_overflow64(time: &mut i64, delta: i64) -> bool {
    time.checked_add(delta).is_none_or(|value| {
        *time = value;
        false
    })
}

/// C# `NormalizeOverflow32`: fold `unit` into `ip` in `base`-sized steps.
/// `delta * base` and the `unit` update are unchecked in C# (wrapping).
fn normalize_overflow32(ip: &mut i32, unit: &mut i32, base: i32) -> bool {
    let delta = if *unit >= 0 {
        *unit / base
    } else {
        -1 - (-1 - *unit) / base
    };
    *unit = unit.wrapping_sub(delta.wrapping_mul(base));
    increment_overflow32(ip, delta)
}

/// C# `NormalizeOverflow64`.
fn normalize_overflow64(ip: &mut i64, unit: &mut i64, base: i64) -> bool {
    let delta = if *unit >= 0 {
        *unit / base
    } else {
        -1 - (-1 - *unit) / base
    };
    *unit = unit.wrapping_sub(delta.wrapping_mul(base));
    increment_overflow64(ip, delta)
}

/// C# `StringUtils.CompareCStr`: compare NUL-terminated strings, returning
/// `s2[i] - s1[i]` at the first difference (0 when equal).
fn compare_cstr(s1: &[u8], s2: &[u8]) -> i32 {
    let mut i = 0;
    while s1[i] != 0 && s2[i] != 0 && s1[i] == s2[i] {
        i += 1;
    }
    i32::from(s2[i]) - i32::from(s1[i])
}

/// C# `StringUtils.LengthCstr`: index of the first NUL (panics if none, where
/// C#'s span indexer throws).
const fn length_cstr(s: &[u8]) -> usize {
    let mut i = 0;
    while s[i] != 0 {
        i += 1;
    }
    i
}

/// C# `GetLeapDays` (with `GetLeapDaysNotNeg`).
const fn get_leap_days(year: i64) -> i64 {
    if year < 0 {
        -1 - get_leap_days_not_neg(-1 - year)
    } else {
        get_leap_days_not_neg(year)
    }
}

const fn get_leap_days_not_neg(year: i64) -> i64 {
    year / 4 - year / 100 + year / 400
}

// -- POSIX TZ name parsing (C# `ParsePosixName` and its lexer helpers). --

/// C# `RuleType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleType {
    JulianDay,
    DayOfYear,
    MonthNthDayOfWeek,
}

/// C# `Rule`: one POSIX transition rule.
#[derive(Debug, Clone, Copy)]
struct PosixRule {
    rule_type: RuleType,
    day: i32,
    week: i32,
    month: i32,
    transition_time: i32,
}

/// C# `GetQZName`: advance to the closing delimiter (or NUL).
const fn get_qz_name(name: &[u8], mut position: usize, delimiter: u8) -> usize {
    while name[position] != 0 && name[position] != delimiter {
        position += 1;
    }
    position
}

/// C# `GetTZName`: advance while the byte is not NUL / digit / `,` / `-` / `+`.
const fn get_tz_name(name: &[u8], mut position: usize) -> usize {
    while name[position] != 0
        && !name[position].is_ascii_digit()
        && name[position] != b','
        && name[position] != b'-'
        && name[position] != b'+'
    {
        position += 1;
    }
    position
}

/// C# `GetNum`. Quirk kept: running off the end of the span right after the
/// digits fails, even though the number itself was complete.
fn get_num(name: &[u8], position: &mut usize, min: i32, max: i32) -> Option<i32> {
    if *position >= name.len() || !name[*position].is_ascii_digit() {
        return None;
    }
    let mut num = 0i32;
    loop {
        num = num * 10 + i32::from(name[*position] - b'0');
        if num > max {
            return None;
        }
        *position += 1;
        if *position >= name.len() {
            return None;
        }
        if !name[*position].is_ascii_digit() {
            break;
        }
    }
    (num >= min).then_some(num)
}

/// C# `GetSeconds`: `hh[:mm[:ss]]` as seconds.
fn get_seconds(name: &[u8], position: &mut usize) -> Option<i32> {
    // 24 * 7 - 1 = 167 hours max (C# `HoursPerDays * DaysPerWeek - 1`).
    let mut seconds = get_num(name, position, 0, 167)? * 3600;
    if *position >= name.len() {
        return None;
    }
    if name[*position] == b':' {
        *position += 1;
        seconds += get_num(name, position, 0, 59)? * 60;
        if *position >= name.len() {
            return None;
        }
        if name[*position] == b':' {
            *position += 1;
            // Max 60: a leap second is representable.
            seconds += get_num(name, position, 0, 60)?;
        }
    }
    Some(seconds)
}

/// C# `GetOffset`: signed `GetSeconds`.
fn get_offset(name: &[u8], position: &mut usize) -> Option<i32> {
    let mut negative = false;
    if *position >= name.len() {
        return None;
    }
    if name[*position] == b'-' {
        negative = true;
        *position += 1;
    } else if name[*position] == b'+' {
        *position += 1;
    }
    if *position >= name.len() {
        return None;
    }
    let seconds = get_seconds(name, position)?;
    Some(if negative { -seconds } else { seconds })
}

/// C# `GetRule`: `Jn`, `Mm.w.d` or `n`, with an optional `/offset` suffix.
fn get_rule(name: &[u8], position: &mut usize) -> Option<PosixRule> {
    let (rule_type, day, week, month) = if name[*position] == b'J' {
        *position += 1;
        (RuleType::JulianDay, get_num(name, position, 1, 365)?, 0, 0)
    } else if name[*position] == b'M' {
        *position += 1;
        let month = get_num(name, position, 1, 12)?;
        let separator = name[*position];
        *position += 1;
        if separator != b'.' {
            return None;
        }
        let week = get_num(name, position, 1, 5)?;
        let separator = name[*position];
        *position += 1;
        if separator != b'.' {
            return None;
        }
        let day = get_num(name, position, 0, 6)?;
        (RuleType::MonthNthDayOfWeek, day, week, month)
    } else if name[*position].is_ascii_digit() {
        (RuleType::DayOfYear, get_num(name, position, 0, 365)?, 0, 0)
    } else {
        return None;
    };
    let transition_time = if name[*position] == b'/' {
        *position += 1;
        get_offset(name, position)?
    } else {
        2 * 3600
    };
    Some(PosixRule {
        rule_type,
        day,
        week,
        month,
        transition_time,
    })
}

/// C# `TransitionTime`: seconds from Jan 1 of `year` to the rule's transition.
/// All divisions/modulo are C-truncating, which Rust's native ops already are.
fn transition_time(year: i32, rule: &PosixRule, offset: i32) -> i32 {
    let leap = is_leap(i64::from(year));
    let value = match rule.rule_type {
        RuleType::JulianDay => {
            let mut value = (rule.day - 1) * SECONDS_PER_DAY;
            if leap == 1 && rule.day >= 60 {
                value += SECONDS_PER_DAY;
            }
            value
        }
        RuleType::DayOfYear => rule.day * SECONDS_PER_DAY,
        RuleType::MonthNthDayOfWeek => {
            // Zeller's congruence for the weekday of the 1st of the month.
            let m1 = (rule.month + 9) % 12 + 1;
            let yy0 = if rule.month <= 2 { year - 1 } else { year };
            let yy1 = yy0 / 100;
            let yy2 = yy0 % 100;
            let mut day_of_week = ((26 * m1 - 2) / 10 + 1 + yy2 + yy2 / 4 + yy1 / 4 - 2 * yy1) % 7;
            if day_of_week < 0 {
                day_of_week += 7;
            }
            let mut day = rule.day - day_of_week;
            if day < 0 {
                day += 7;
            }
            for _ in 1..rule.week {
                if day + 7 >= MONTH_LENGTHS[leap][idx(rule.month - 1)] {
                    break;
                }
                day += 7;
            }
            let mut value = day * SECONDS_PER_DAY;
            for month_length in &MONTH_LENGTHS[leap][..idx(rule.month - 1)] {
                value += month_length * SECONDS_PER_DAY;
            }
            value
        }
    };
    value + rule.transition_time + offset
}

/// Lex one zone name at the cursor, returning the tail slice the C# code
/// captures and the *length value* it computes. Quirk kept: for an unquoted
/// name C# sets `destLen = namePosition` -- the **absolute** cursor position,
/// not the name length -- which is only correct for the std name (start 0).
fn parse_zone_name<'a>(name: &'a [u8], position: &mut usize) -> Option<(&'a [u8], usize)> {
    if name[*position] == b'<' {
        *position += 1;
        let start = *position;
        let tail = &name[start..];
        *position = get_qz_name(name, *position, b'>');
        if name[*position] != b'>' {
            return None;
        }
        let len = *position - start;
        *position += 1;
        Some((tail, len))
    } else {
        let tail = &name[*position..];
        *position = get_tz_name(name, *position);
        Some((tail, *position))
    }
}

/// One transition slot of the POSIX rule expansion (C# `ParsePosixName`).
/// C# stores `janFirst` into the slot first and only keeps it (with the added
/// offset) when the checked add does not overflow -- a failed slot leaves the
/// stale `janFirst` bytes behind in the wire buffer, which we reproduce.
/// Returns whether the slot was committed.
fn push_transition(
    out: &mut TimeZoneRule,
    time_count: &mut usize,
    jan_first: i64,
    jan_offset: i32,
    transition: i32,
    ty: u8,
) -> bool {
    out.set_at(*time_count, jan_first);
    let mut at = jan_first;
    if increment_overflow64(&mut at, i64::from(jan_offset) + i64::from(transition)) {
        if jan_offset != 0 {
            out.set_default_type(i32::from(ty));
        }
        false
    } else {
        out.set_at(*time_count, at);
        out.set_type_at(*time_count, ty);
        *time_count += 1;
        true
    }
}

/// The 400-year transition expansion of C# `ParsePosixName` (its inline
/// `do/while` + `for` loops after both rules parsed).
fn build_dst_transitions(
    out: &mut TimeZoneRule,
    start: &PosixRule,
    end: &PosixRule,
    std_offset: i32,
    dst_offset: i32,
) {
    let mut time_count = 0usize;
    let mut jan_first = 0i64;
    let mut jan_offset = 0i32;
    let mut year_beginning = 1970i32;
    loop {
        let year_seconds = YEAR_LENGTHS[is_leap(i64::from(year_beginning) - 1)] * SECONDS_PER_DAY;
        year_beginning -= 1;
        if increment_overflow64(&mut jan_first, -i64::from(year_seconds)) {
            jan_offset = -year_seconds;
            break;
        }
        // C#: do { .. } while (EpochYear - YearsPerRepeat / 2 < yearBegining);
        if 1970 - 400 / 2 >= year_beginning {
            break;
        }
    }
    let mut year_limit = year_beginning + 400 + 1;
    let mut year = year_beginning;
    while year < year_limit {
        let start_time = transition_time(year, start, std_offset);
        let end_time = transition_time(year, end, dst_offset);
        let year_seconds = YEAR_LENGTHS[is_leap(i64::from(year))] * SECONDS_PER_DAY;
        let reversed = end_time < start_time;
        let (first, second) = if reversed {
            (end_time, start_time)
        } else {
            (start_time, end_time)
        };
        if reversed || (first < second && second - first < year_seconds + (std_offset - dst_offset))
        {
            if TZ_MAX_TIMES - 2 < time_count {
                break;
            }
            push_transition(
                out,
                &mut time_count,
                jan_first,
                jan_offset,
                first,
                u8::from(reversed),
            );
            if push_transition(
                out,
                &mut time_count,
                jan_first,
                jan_offset,
                second,
                u8::from(!reversed),
            ) {
                year_limit = year + 400 + 1;
            }
        }
        if increment_overflow64(
            &mut jan_first,
            i64::from(jan_offset) + i64::from(year_seconds),
        ) {
            break;
        }
        jan_offset = 0;
        year += 1;
    }
    out.set_time_count(to_i32(time_count));
    if time_count == 0 {
        // No time variation: a perpetual DST rule.
        out.set_type_count(1);
    } else if year - year_beginning > 400 {
        out.set_go_back(true);
        out.set_go_ahead(true);
    }
}

/// The dest-zone half of C# `ParsePosixName` (everything under
/// `if (name[namePosition] != '\0')`). Returns the captured dest name slice
/// and its (quirky, see [`parse_zone_name`]) length.
fn parse_dst_zone<'a>(
    name: &'a [u8],
    position: &mut usize,
    out: &mut TimeZoneRule,
    std_len: usize,
    std_offset: i32,
    char_count: &mut usize,
) -> Option<(&'a [u8], usize)> {
    let (dest_name, dest_len) = parse_zone_name(name, position)?;
    // The quirky length can run past the name buffer, where C# throws.
    if dest_len == 0 || dest_len > dest_name.len() {
        return None;
    }
    *char_count += dest_len + 1;
    if TZ_CHARS_ARRAY_SIZE < *char_count {
        return None;
    }
    let dst_offset = if matches!(name[*position], 0 | b',' | b';') {
        std_offset - 3600
    } else {
        get_offset(name, position)?
    };
    let abbr_dst = to_i32(std_len + 1);
    // No explicit rule: substitute C#'s default (which then fails to parse --
    // the 15-byte constant has no trailing NUL for the last `GetNum`).
    let mut rule_name = name;
    if rule_name[*position] == 0 {
        rule_name = TIME_ZONE_DEFAULT_RULE;
        *position = 0;
    }
    if matches!(rule_name[*position], b',' | b';') {
        *position += 1;
        let start = get_rule(rule_name, position)?;
        let separator = rule_name[*position];
        *position += 1;
        if separator != b',' {
            return None;
        }
        let end = get_rule(rule_name, position)?;
        if rule_name[*position] != 0 {
            return None;
        }
        out.set_type_count(2);
        let dst_tti = TimeTypeInfo {
            gmt_offset: dst_offset.wrapping_neg(),
            is_dst: true,
            abbr_index: abbr_dst,
            ..Default::default()
        };
        out.set_tti(0, dst_tti);
        let std_tti = TimeTypeInfo {
            gmt_offset: std_offset.wrapping_neg(),
            is_dst: false,
            abbr_index: 0,
            ..Default::default()
        };
        out.set_tti(1, std_tti);
        out.set_default_type(0);
        build_dst_transitions(out, &start, &end, std_offset, dst_offset);
    } else {
        if rule_name[*position] == 0 {
            return None;
        }
        // C# re-projects the existing transitions onto the two new types here,
        // but `TimeCount` is always 0 on this freshly zeroed rule, so those
        // loops never run; only the type table below is observable.
        let std_tti = TimeTypeInfo {
            gmt_offset: std_offset.wrapping_neg(),
            is_dst: false,
            abbr_index: 0,
            ..Default::default()
        };
        out.set_tti(0, std_tti);
        let dst_tti = TimeTypeInfo {
            gmt_offset: dst_offset.wrapping_neg(),
            is_dst: true,
            abbr_index: abbr_dst,
            ..Default::default()
        };
        out.set_tti(1, dst_tti);
        out.set_type_count(2);
        out.set_default_type(0);
    }
    Some((dest_name, dest_len))
}

/// Write the std/dest abbreviations into `Chars` (tail of C# `ParsePosixName`).
fn write_zone_chars(
    out: &mut TimeZoneRule,
    std_name: &[u8],
    std_len: usize,
    dest_name: &[u8],
    dest_len: usize,
) {
    let chars = out.chars_mut();
    chars[..std_len].copy_from_slice(&std_name[..std_len]);
    chars[std_len] = 0;
    if dest_len != 0 {
        let base = std_len + 1;
        chars[base..base + dest_len].copy_from_slice(&dest_name[..dest_len]);
        chars[base + dest_len] = 0;
    }
}

/// C# `ParsePosixName`: parse a POSIX TZ string (e.g. `EST5EDT,M3.2.0,M11.1.0`)
/// into a fresh rule. Returns `false` on any malformed input.
fn parse_posix_name(name: &[u8], out: &mut TimeZoneRule, last_ditch: bool) -> bool {
    out.0.fill(0);
    let mut position = 0usize;
    let mut std_offset = 0i32;
    let std_name: &[u8];
    let std_len: usize;
    if last_ditch {
        std_name = name;
        std_len = 3;
        position += std_len;
    } else {
        let Some((tail, len)) = parse_zone_name(name, &mut position) else {
            return false;
        };
        std_name = tail;
        std_len = len;
        if std_len == 0 {
            return false;
        }
        let Some(offset) = get_offset(name, &mut position) else {
            return false;
        };
        std_offset = offset;
    }
    let mut char_count = std_len + 1;
    if TZ_CHARS_ARRAY_SIZE < char_count {
        return false;
    }
    let dest_name: &[u8];
    let dest_len: usize;
    if name[position] == 0 {
        // Default: perpetual standard time.
        dest_name = &[];
        dest_len = 0;
        out.set_type_count(1);
        out.set_time_count(0);
        out.set_default_type(0);
        let std_tti = TimeTypeInfo {
            gmt_offset: std_offset.wrapping_neg(),
            is_dst: false,
            abbr_index: 0,
            ..Default::default()
        };
        out.set_tti(0, std_tti);
    } else {
        let Some((tail, len)) = parse_dst_zone(
            name,
            &mut position,
            out,
            std_len,
            std_offset,
            &mut char_count,
        ) else {
            return false;
        };
        dest_name = tail;
        dest_len = len;
    }
    out.set_char_count(to_i32(char_count));
    write_zone_chars(out, std_name, std_len, dest_name, dest_len);
    true
}

// -- Cooked TZif parsing (C# `ParseTimeZoneBinary`). --

/// The validated counts of a cooked `TZif` header (C# `TzifHeader`; the magic
/// and version bytes are **never** validated, matching C#).
struct TzifCounts {
    ttis_std: usize,
    time: usize,
    types: usize,
    chars: usize,
}

/// Read a big-endian `i32` (C# `Detzcode32`).
fn read_i32_be(data: &[u8], offset: usize) -> i32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&data[offset..offset + 4]);
    i32::from_be_bytes(raw)
}

/// Read a big-endian `i64` (C# `Detzcode64`).
fn read_i64_be(data: &[u8], offset: usize) -> i64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&data[offset..offset + 8]);
    i64::from_be_bytes(raw)
}

/// Read and validate the header counts, including the body-size check. The
/// leap-second data is counted in the size check but never parsed or skipped
/// afterwards (C# quirk, kept).
fn read_tzif_counts(tzif: &[u8]) -> Option<TzifCounts> {
    if tzif.len() < TZIF_HEADER_SIZE {
        return None;
    }
    let ttis_gmt_raw = read_i32_be(tzif, 0x14);
    let ttis_std_raw = read_i32_be(tzif, 0x18);
    let leap_raw = read_i32_be(tzif, 0x1C);
    let time_raw = read_i32_be(tzif, 0x20);
    let types_raw = read_i32_be(tzif, 0x24);
    let chars_raw = read_i32_be(tzif, 0x28);
    let leap = usize::try_from(leap_raw)
        .ok()
        .filter(|&v| v < TZ_MAX_LEAPS)?;
    // Strictly positive, unlike the other counts.
    let types = usize::try_from(types_raw)
        .ok()
        .filter(|&v| v > 0 && v < TZ_MAX_TYPES)?;
    let time = usize::try_from(time_raw)
        .ok()
        .filter(|&v| v < TZ_MAX_TIMES)?;
    let chars = usize::try_from(chars_raw)
        .ok()
        .filter(|&v| v < TZ_MAX_CHARS)?;
    let ttis_std = usize::try_from(ttis_std_raw)
        .ok()
        .filter(|&v| v == types || v == 0)?;
    let ttis_gmt = usize::try_from(ttis_gmt_raw)
        .ok()
        .filter(|&v| v == types || v == 0)?;
    let required = time * 8 + time + types * 6 + chars + leap * 12 + ttis_std + ttis_gmt;
    (tzif.len() - TZIF_HEADER_SIZE >= required).then_some(TzifCounts {
        ttis_std,
        time,
        types,
        chars,
    })
}

/// Transition-time pass of C# `ParseTimeZoneBinary`: read big-endian i64
/// timestamps, collapsing equal neighbours and failing on regressions. The
/// `Types` array doubles as per-entry keep flags for the next pass.
fn parse_transition_times(
    out: &mut TimeZoneRule,
    work: &[u8],
    cursor: &mut usize,
    hdr_time_count: usize,
) -> bool {
    let mut time_count = 0usize;
    for i in 0..hdr_time_count {
        let at = read_i64_be(work, *cursor);
        out.set_type_at(i, 1);
        if time_count != 0 && at <= out.at(time_count - 1) {
            if at < out.at(time_count - 1) {
                return false;
            }
            out.set_type_at(i - 1, 0);
            time_count -= 1;
        }
        out.set_at(time_count, at);
        time_count += 1;
        *cursor += 8;
    }
    true
}

/// Transition-type pass: one type index per (pre-collapse) transition; kept
/// entries are compacted using the keep flags left in `Types`.
fn parse_transition_types(
    out: &mut TimeZoneRule,
    work: &[u8],
    cursor: &mut usize,
    hdr_time_count: usize,
) -> bool {
    let mut time_count = 0usize;
    for i in 0..hdr_time_count {
        let ty = work[*cursor];
        *cursor += 1;
        if i32::from(ty) >= out.type_count() {
            return false;
        }
        if out.type_at(i) != 0 {
            out.set_type_at(time_count, ty);
            time_count += 1;
        }
    }
    out.set_time_count(to_i32(time_count));
    true
}

/// `TimeTypeInfo` pass: gmt offset (BE), 0/1 DST flag, abbreviation index.
fn parse_time_type_infos(out: &mut TimeZoneRule, work: &[u8], cursor: &mut usize) -> bool {
    for i in 0..idx(out.type_count()) {
        let mut tti = out.tti(i);
        tti.gmt_offset = read_i32_be(work, *cursor);
        *cursor += 4;
        if work[*cursor] >= 2 {
            return false;
        }
        tti.is_dst = work[*cursor] != 0;
        *cursor += 1;
        let abbr_index = i32::from(work[*cursor]);
        *cursor += 1;
        if abbr_index >= out.char_count() {
            return false;
        }
        tti.abbr_index = abbr_index;
        out.set_tti(i, tti);
    }
    true
}

/// Abbreviation pool copy, with the extra NUL C# appends at `CharCount`.
fn parse_abbreviation_chars(out: &mut TimeZoneRule, work: &[u8], cursor: &mut usize) {
    let char_count = idx(out.char_count());
    out.chars_mut()[..char_count].copy_from_slice(&work[*cursor..*cursor + char_count]);
    *cursor += char_count;
    out.chars_mut()[char_count] = 0;
}

/// Read one 0/1 flag byte; `None` for any other value or when the data ends.
fn read_flag(work: &[u8], cursor: &mut usize) -> Option<bool> {
    let flag = *work.get(*cursor)?;
    *cursor += 1;
    (flag < 2).then_some(flag != 0)
}

/// isstd/isgmt flag passes. C# BUG, reproduced: **both** loops gate on
/// `ttisSTDCount` -- when it is zero the isgmt bytes are neither applied nor
/// consumed, and when it is non-zero the isgmt loop reads `typeCount` bytes
/// even if `ttisGMTCount` was zero (which fails when the file has no more data).
fn parse_std_gmt_flags(
    out: &mut TimeZoneRule,
    work: &[u8],
    cursor: &mut usize,
    ttis_std_count: usize,
) -> bool {
    for i in 0..idx(out.type_count()) {
        let mut tti = out.tti(i);
        if ttis_std_count == 0 {
            tti.is_std = false;
        } else {
            let Some(flag) = read_flag(work, cursor) else {
                return false;
            };
            tti.is_std = flag;
        }
        out.set_tti(i, tti);
    }
    for i in 0..idx(out.type_count()) {
        let mut tti = out.tti(i);
        if ttis_std_count == 0 {
            tti.is_gmt = false;
        } else {
            let Some(flag) = read_flag(work, cursor) else {
                return false;
            };
            tti.is_gmt = flag;
        }
        out.set_tti(i, tti);
    }
    true
}

/// Fold the parsed trailing POSIX rules into the binary rule: rewrite the
/// temp rule's abbreviation indexes against (or append to) the binary pool,
/// and only when *every* abbreviation was placed, append the temp transitions
/// and types (C# `ParseTimeZoneBinary` merge block).
fn merge_posix_rules(out: &mut TimeZoneRule, temp: &mut TimeZoneRule) {
    let mut abbreviation_count = 0i32;
    let mut char_count = idx(out.char_count());
    for i in 0..idx(temp.type_count()) {
        let abbr_start = idx(temp.tti(i).abbr_index);
        let mut j = 0usize;
        let mut matched = false;
        while j < char_count {
            if compare_cstr(&out.chars()[j..], &temp.chars()[abbr_start..]) == 0 {
                let mut tti = temp.tti(i);
                tti.abbr_index = to_i32(j);
                temp.set_tti(i, tti);
                abbreviation_count += 1;
                matched = true;
                break;
            }
            j += 1;
        }
        if !matched {
            let abbr_len = length_cstr(&temp.chars()[abbr_start..]);
            if j + abbr_len < TZ_MAX_CHARS {
                let abbreviation: Vec<u8> =
                    temp.chars()[abbr_start..abbr_start + abbr_len].to_vec();
                out.chars_mut()[j..j + abbr_len].copy_from_slice(&abbreviation);
                char_count = j + abbr_len + 1;
                let mut tti = temp.tti(i);
                tti.abbr_index = to_i32(j);
                temp.set_tti(i, tti);
                abbreviation_count += 1;
            }
        }
    }
    if abbreviation_count != temp.type_count() {
        return;
    }
    out.set_char_count(to_i32(char_count));
    // Remove trailing transitions that do not change the type.
    while out.time_count() > 1
        && out.type_at(idx(out.time_count() - 1)) == out.type_at(idx(out.time_count() - 2))
    {
        out.set_time_count(out.time_count() - 1);
    }
    let mut i = 0i32;
    while i < temp.time_count() {
        if out.time_count() == 0 || out.at(idx(out.time_count() - 1)) < temp.at(idx(i)) {
            break;
        }
        i += 1;
    }
    while i < temp.time_count() && idx(out.time_count()) < TZ_MAX_TIMES {
        let slot = idx(out.time_count());
        out.set_at(slot, temp.at(idx(i)));
        // C#: (byte)(outRules.TypeCount + (byte)tempRules.Types[i]).
        out.set_type_at(
            slot,
            truncate_u8(out.type_count() + i32::from(temp.type_at(idx(i)))),
        );
        out.set_time_count(out.time_count() + 1);
        i += 1;
    }
    for i in 0..idx(temp.type_count()) {
        let slot = idx(out.type_count());
        out.set_tti(slot, temp.tti(i));
        out.set_type_count(out.type_count() + 1);
    }
}

/// Handle the trailing `\n<posix name>\n` block of a cooked `TZif` file.
/// Returns `false` when it exceeds `TzNameMax + 1` bytes, where Nintendo aborts
/// and C# throws `InvalidOperationException`.
fn apply_posix_trailer(out: &mut TimeZoneRule, trailer: &[u8]) -> bool {
    let n_read = trailer.len();
    let mut temp_name = [0u8; TZ_NAME_MAX + 1];
    let Some(read) = temp_name.get_mut(..n_read) else {
        return false;
    };
    read.copy_from_slice(trailer);
    if n_read > 2
        && temp_name[0] == b'\n'
        && temp_name[n_read - 1] == b'\n'
        && idx(out.type_count()) + 2 <= TZ_MAX_TYPES
    {
        temp_name[n_read - 1] = 0;
        let mut name = [0u8; TZ_NAME_MAX];
        name[..n_read - 1].copy_from_slice(&temp_name[1..n_read]);
        let mut temp_rules = TimeZoneRule::new();
        if parse_posix_name(&name, &mut temp_rules, false) {
            merge_posix_rules(out, &mut temp_rules);
        }
    }
    true
}

/// C# `TimeTypeEquals`: two type indexes are equal when every field matches
/// and the abbreviations compare equal as C strings.
fn time_type_equals(rule: &TimeZoneRule, a: u8, b: u8) -> bool {
    if i32::from(a) >= rule.type_count() || i32::from(b) >= rule.type_count() {
        return false;
    }
    let ta = rule.tti(usize::from(a));
    let tb = rule.tti(usize::from(b));
    ta.gmt_offset == tb.gmt_offset
        && ta.is_dst == tb.is_dst
        && ta.is_std == tb.is_std
        && ta.is_gmt == tb.is_gmt
        && compare_cstr(
            &rule.chars()[idx(ta.abbr_index)..],
            &rule.chars()[idx(tb.abbr_index)..],
        ) == 0
}

/// Detect the 400-year repetition flags (C# `ParseTimeZoneBinary` tail,
/// using `TimeTypeEquals` + `DifferByRepeat`).
fn compute_repeat_flags(out: &mut TimeZoneRule) {
    if out.time_count() <= 1 {
        return;
    }
    let time_count = idx(out.time_count());
    for i in 1..time_count {
        if time_type_equals(out, out.type_at(i), out.type_at(0))
            && out.at(i).wrapping_sub(out.at(0)) == SECONDS_PER_REPEAT
        {
            out.set_go_back(true);
            break;
        }
    }
    for i in (0..time_count - 1).rev() {
        if time_type_equals(out, out.type_at(time_count - 1), out.type_at(i))
            && out.at(time_count - 1).wrapping_sub(out.at(i)) == SECONDS_PER_REPEAT
        {
            out.set_go_ahead(true);
            break;
        }
    }
}

/// Pick `DefaultType` (C# `ParseTimeZoneBinary` tail): 0 unless some
/// transition uses type 0, in which case prefer the nearest non-DST type
/// below the first transition's type, else the first non-DST type overall.
fn select_default_type(out: &TimeZoneRule) -> i32 {
    let time_count = out.time_count();
    let mut d = 0i32;
    while d < time_count {
        if out.type_at(idx(d)) == 0 {
            break;
        }
        d += 1;
    }
    let mut default_type = if d < time_count { -1 } else { 0 };
    if default_type < 0 && time_count > 0 && out.tti(usize::from(out.type_at(0))).is_dst {
        default_type = i32::from(out.type_at(0));
        // C#: while (--defaultType >= 0) if (!ttis[defaultType].IsDST) break;
        loop {
            default_type -= 1;
            if default_type < 0 || !out.tti(idx(default_type)).is_dst {
                break;
            }
        }
    }
    if default_type < 0 {
        default_type = 0;
        while out.tti(idx(default_type)).is_dst {
            default_type += 1;
            if default_type >= out.type_count() {
                default_type = 0;
                break;
            }
        }
    }
    default_type
}

/// Parse a cooked `TZif` blob into `out` (C# `TimeZone.ParseTimeZoneBinary`).
/// Returns `false` on malformed input.
///
/// The input is Nintendo's "cooked" single-header 64-bit `TZif`: one 0x2C-byte
/// header (magic/version never validated) followed by 64-bit transition data
/// and an optional trailing `\n<POSIX TZ name>\n` block.
pub fn parse_time_zone_binary(out: &mut TimeZoneRule, tzif: &[u8]) -> bool {
    out.0.fill(0);
    let Some(counts) = read_tzif_counts(tzif) else {
        return false;
    };
    out.set_time_count(to_i32(counts.time));
    out.set_type_count(to_i32(counts.types));
    out.set_char_count(to_i32(counts.chars));
    let work = &tzif[TZIF_HEADER_SIZE..];
    let mut cursor = 0usize;
    if !parse_transition_times(out, work, &mut cursor, counts.time)
        || !parse_transition_types(out, work, &mut cursor, counts.time)
        || !parse_time_type_infos(out, work, &mut cursor)
    {
        return false;
    }
    parse_abbreviation_chars(out, work, &mut cursor);
    if !parse_std_gmt_flags(out, work, &mut cursor, counts.ttis_std) {
        return false;
    }
    if !apply_posix_trailer(out, &work[cursor..]) || out.type_count() == 0 {
        return false;
    }
    compute_repeat_flags(out);
    out.set_default_type(select_default_type(out));
    true
}

// -- POSIX time -> calendar (C# `ToCalendarTimeInternal` / `CreateCalendarTime`). --

/// C# `CreateCalendarTime`: break a POSIX time plus GMT offset into calendar
/// fields. Arithmetic is unchecked in C# (wraps); only the year steps go
/// through `IncrementOverflow64`, which maps to [`time_rc::OUT_OF_RANGE`].
fn create_calendar_time(
    time: i64,
    gmt_offset: i32,
) -> Result<(CalendarTimeInternal, CalendarAdditionalInfo), u32> {
    let mut year = 1970i64;
    let mut time_days = time / i64::from(SECONDS_PER_DAY);
    let mut remaining_seconds = time % i64::from(SECONDS_PER_DAY);
    while time_days < 0 || time_days >= i64::from(YEAR_LENGTHS[is_leap(year)]) {
        let time_delta = time_days / 366;
        let mut delta = time_delta;
        if delta == 0 {
            delta = if time_days < 0 { -1 } else { 1 };
        }
        let mut new_year = year;
        if increment_overflow64(&mut new_year, delta) {
            return Err(time_rc::OUT_OF_RANGE);
        }
        let leap_days = get_leap_days(new_year.wrapping_sub(1))
            .wrapping_sub(get_leap_days(year.wrapping_sub(1)));
        time_days = time_days.wrapping_sub(new_year.wrapping_sub(year).wrapping_mul(365));
        time_days = time_days.wrapping_sub(leap_days);
        year = new_year;
    }
    let mut day_of_year = time_days;
    remaining_seconds += i64::from(gmt_offset);
    while remaining_seconds < 0 {
        remaining_seconds += i64::from(SECONDS_PER_DAY);
        day_of_year -= 1;
    }
    while remaining_seconds >= i64::from(SECONDS_PER_DAY) {
        remaining_seconds -= i64::from(SECONDS_PER_DAY);
        day_of_year += 1;
    }
    while day_of_year < 0 {
        if increment_overflow64(&mut year, -1) {
            return Err(time_rc::OUT_OF_RANGE);
        }
        day_of_year += i64::from(YEAR_LENGTHS[is_leap(year)]);
    }
    while day_of_year >= i64::from(YEAR_LENGTHS[is_leap(year)]) {
        day_of_year -= i64::from(YEAR_LENGTHS[is_leap(year)]);
        if increment_overflow64(&mut year, 1) {
            return Err(time_rc::OUT_OF_RANGE);
        }
    }
    let mut calendar = CalendarTimeInternal {
        year,
        ..Default::default()
    };
    let mut info = CalendarAdditionalInfo {
        day_of_year: truncate_u32(day_of_year),
        gmt_offset,
        ..Default::default()
    };
    // (EpochWeekDay + ((year - 1970) % 7) * (365 % 7) + leaps(year-1)
    //  - leaps(1969) + dayOfYear) % 7, with C# unchecked adds.
    let mut day_of_week = 4i64
        .wrapping_add((year.wrapping_sub(1970) % 7).wrapping_mul(365 % 7))
        .wrapping_add(get_leap_days(year.wrapping_sub(1)))
        .wrapping_sub(get_leap_days(1969))
        .wrapping_add(day_of_year)
        % 7;
    if day_of_week < 0 {
        day_of_week += 7;
    }
    info.day_of_week = truncate_u32(day_of_week);
    // C# quirk: hour is (rem / 3600) % 3600 -- the second modulus should be
    // 24 but the value already is < 24, so it is harmless.
    calendar.hour = truncate_i8_from_i64((remaining_seconds / 3600) % 3600);
    remaining_seconds %= 3600;
    calendar.minute = truncate_i8_from_i64(remaining_seconds / 60);
    calendar.second = truncate_i8_from_i64(remaining_seconds % 60);
    let month_lengths = &MONTH_LENGTHS[is_leap(year)];
    let mut month = 0i8;
    while day_of_year >= i64::from(month_lengths[idx8(month)]) {
        day_of_year -= i64::from(month_lengths[idx8(month)]);
        month += 1;
    }
    calendar.month = month;
    calendar.day = truncate_i8_from_i64(day_of_year + 1);
    Ok((calendar, info))
}

/// The repeating-rule adjustment of C# `ToCalendarTimeInternal`: move `time`
/// into the covered range by whole 400-year blocks, convert, then shift the
/// year back. Note the C# condition tests `GoAhead` for times *before* the
/// first transition and `GoBack` for times *after* the last one -- swapped
/// relative to tzcode -- and this port keeps that.
fn to_calendar_time_repeating(
    rule: &TimeZoneRule,
    time: i64,
) -> Result<(CalendarTimeInternal, CalendarAdditionalInfo), u32> {
    let first = rule.at(0);
    let last = rule.at(idx(rule.time_count() - 1));
    let mut seconds = if time < first {
        first.wrapping_sub(time)
    } else {
        time.wrapping_sub(last)
    };
    seconds = seconds.wrapping_sub(1);
    let years = (seconds / SECONDS_PER_REPEAT + 1).wrapping_mul(400);
    seconds = years.wrapping_mul(AVERAGE_SECONDS_PER_YEAR);
    let new_time = if time < first {
        time.wrapping_add(seconds)
    } else {
        time.wrapping_sub(seconds)
    };
    // C# tests `&&`, which never holds, and recurses; a guest rule claiming to
    // repeat over less than 400 years would then recurse without end.
    if new_time < first || new_time > last {
        return Err(time_rc::TIME_NOT_FOUND);
    }
    let (mut calendar, info) = to_calendar_time_covered(rule, new_time)?;
    calendar.year = if time < first {
        calendar.year.wrapping_sub(years)
    } else {
        calendar.year.wrapping_add(years)
    };
    Ok((calendar, info))
}

/// C# `TimeZone.ToCalendarTimeInternal` (the engine behind
/// `ToCalendarTimeWithMyRule` / `ToCalendarTime`): convert a POSIX time to a
/// calendar time plus [`CalendarAdditionalInfo`] under `rule`.
///
/// # Errors
///
/// [`time_rc::TIME_ZONE_CONVERSION_FAILED`] for a corrupt rule buffer whose
/// counts or indexes exceed the fixed arrays, [`time_rc::OUT_OF_RANGE`] when the
/// year walk overflows, and [`time_rc::TIME_NOT_FOUND`] when the repeating-rule
/// adjustment cannot land inside the rule's covered range.
pub fn to_calendar_time(
    rule: &TimeZoneRule,
    time: i64,
) -> Result<(CalendarTimeInternal, CalendarAdditionalInfo), u32> {
    if !rule.is_convertible() {
        return Err(time_rc::TIME_ZONE_CONVERSION_FAILED);
    }
    to_calendar_time_checked(rule, time)
}

/// [`to_calendar_time`] for a rule known to be convertible.
fn to_calendar_time_checked(
    rule: &TimeZoneRule,
    time: i64,
) -> Result<(CalendarTimeInternal, CalendarAdditionalInfo), u32> {
    if (rule.go_ahead() && time < rule.at(0))
        || (rule.go_back() && time > rule.at(idx(rule.time_count() - 1)))
    {
        return to_calendar_time_repeating(rule, time);
    }
    to_calendar_time_covered(rule, time)
}

/// Convert `time` with the type in effect at it, without the repeating-rule
/// adjustment.
fn to_calendar_time_covered(
    rule: &TimeZoneRule,
    time: i64,
) -> Result<(CalendarTimeInternal, CalendarAdditionalInfo), u32> {
    let tti_index = if rule.time_count() == 0 || time < rule.at(0) {
        idx(rule.default_type())
    } else {
        let mut low = 1i32;
        let mut high = rule.time_count();
        while low < high {
            let mid = low.wrapping_add(high) >> 1;
            if time < rule.at(idx(mid)) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        usize::from(rule.type_at(idx(low - 1)))
    };
    let tti = rule.tti(tti_index);
    let (calendar, mut info) = create_calendar_time(time, tti.gmt_offset)?;
    info.is_dst = tti.is_dst;
    let abbreviation = &rule.chars()[idx(tti.abbr_index)..];
    let name_len = length_cstr(abbreviation).min(8);
    info.timezone_name[..name_len].copy_from_slice(&abbreviation[..name_len]);
    Ok((calendar, info))
}

// -- Calendar -> POSIX time (C# `ToPosixTimeInternal`). --

/// C# `CalendarTimeInternal.CompareTo`: year sign-compare first, then the
/// raw field differences (only the sign is consumed).
fn compare_calendar(a: &CalendarTimeInternal, b: &CalendarTimeInternal) -> i32 {
    if a.year != b.year {
        return if a.year < b.year { -1 } else { 1 };
    }
    if a.month != b.month {
        return i32::from(a.month) - i32::from(b.month);
    }
    if a.day != b.day {
        return i32::from(a.day) - i32::from(b.day);
    }
    if a.hour != b.hour {
        return i32::from(a.hour) - i32::from(b.hour);
    }
    if a.minute != b.minute {
        return i32::from(a.minute) - i32::from(b.minute);
    }
    i32::from(a.second) - i32::from(b.second)
}

/// The normalization half of C# `ToPosixTimeInternal`: fold every field into
/// range (minute -> hour -> day -> month/year), returning the saved seconds
/// that get added to the searched time afterwards.
fn normalize_calendar(ct: &mut CalendarTimeInternal) -> Result<i32, u32> {
    let mut hour = i32::from(ct.hour);
    let mut minute = i32::from(ct.minute);
    if normalize_overflow32(&mut hour, &mut minute, 60) {
        return Err(time_rc::OVERFLOW);
    }
    ct.minute = truncate_i8_from_i32(minute);
    let mut day = i32::from(ct.day);
    if normalize_overflow32(&mut day, &mut hour, 24) {
        return Err(time_rc::OVERFLOW);
    }
    ct.day = truncate_i8_from_i32(day);
    ct.hour = truncate_i8_from_i32(hour);
    let mut year = ct.year;
    let mut month = i64::from(ct.month);
    if normalize_overflow64(&mut year, &mut month, 12) {
        return Err(time_rc::OVERFLOW);
    }
    ct.month = truncate_i8_from_i64(month);
    if increment_overflow64(&mut year, 1900) {
        return Err(time_rc::OVERFLOW);
    }
    while day <= 0 {
        if increment_overflow64(&mut year, -1) {
            return Err(time_rc::OVERFLOW);
        }
        let li = if ct.month > 1 {
            year.wrapping_add(1)
        } else {
            year
        };
        day += YEAR_LENGTHS[is_leap(li)];
    }
    while day > 366 {
        let li = if ct.month > 1 {
            year.wrapping_add(1)
        } else {
            year
        };
        day -= YEAR_LENGTHS[is_leap(li)];
        if increment_overflow64(&mut year, 1) {
            return Err(time_rc::OVERFLOW);
        }
    }
    loop {
        let month_length = MONTH_LENGTHS[is_leap(year)][idx8(ct.month)];
        if day <= month_length {
            break;
        }
        day -= month_length;
        ct.month += 1;
        if i32::from(ct.month) >= 12 {
            ct.month = 0;
            if increment_overflow64(&mut year, 1) {
                return Err(time_rc::OVERFLOW);
            }
        }
    }
    ct.day = truncate_i8_from_i32(day);
    if increment_overflow64(&mut year, -1900) {
        return Err(time_rc::OVERFLOW);
    }
    ct.year = year;
    if (0..60).contains(&i32::from(ct.second)) {
        return Ok(0);
    }
    if year.wrapping_add(1900) < 1970 {
        let mut second = i32::from(ct.second);
        if increment_overflow32(&mut second, 1 - 60) {
            return Err(time_rc::OVERFLOW);
        }
        ct.second = -59; // C#: (sbyte)(1 - SecondsPerMinute)
        Ok(second)
    } else {
        let saved = i32::from(ct.second);
        ct.second = 0;
        Ok(saved)
    }
}

/// The binary-search half of C# `ToPosixTimeInternal`: probe POSIX times,
/// converting each back to a calendar time, until one matches exactly.
fn posix_binary_search(
    rule: &TimeZoneRule,
    target: &CalendarTimeInternal,
    saved_seconds: i32,
) -> Result<i64, u32> {
    let mut low = i64::MIN;
    let mut high = i64::MAX;
    loop {
        let mut pivot = low / 2 + high / 2;
        if pivot < low {
            pivot = low;
        } else if pivot > high {
            pivot = high;
        }
        let direction = to_calendar_time_checked(rule, pivot).map_or_else(
            |_| if pivot > 0 { 1 } else { -1 },
            |(candidate, _)| compare_calendar(&candidate, target),
        );
        if direction == 0 {
            // C# adds unchecked and detects the wrap by sign.
            let result = pivot.wrapping_add(i64::from(saved_seconds));
            if (result < pivot) != (saved_seconds < 0) {
                return Err(time_rc::OVERFLOW);
            }
            return Ok(result);
        }
        if pivot == low {
            if pivot == i64::MAX {
                return Err(time_rc::TIME_NOT_FOUND);
            }
            pivot += 1;
            low += 1;
        } else if pivot == high {
            if pivot == i64::MIN {
                return Err(time_rc::TIME_NOT_FOUND);
            }
            pivot -= 1;
            high -= 1;
        }
        if low > high {
            return Err(time_rc::TIME_NOT_FOUND);
        }
        if direction > 0 {
            high = pivot;
        } else {
            low = pivot;
        }
    }
}

/// C# `TimeZone.ToPosixTimeInternal` (the engine behind
/// `ToPosixTimeWithMyRule` / `ToPosixTime`): convert an internal calendar time
/// (0-based month, full year) back to a POSIX time under `rule`.
///
/// # Errors
///
/// [`time_rc::TIME_ZONE_CONVERSION_FAILED`] for a corrupt rule buffer whose
/// counts or indexes exceed the fixed arrays, [`time_rc::OVERFLOW`] when
/// normalizing a field overflows, and [`time_rc::TIME_NOT_FOUND`] when no POSIX
/// time maps to the calendar time.
pub fn to_posix_time(rule: &TimeZoneRule, calendar: CalendarTimeInternal) -> Result<i64, u32> {
    if !rule.is_convertible() {
        return Err(time_rc::TIME_ZONE_CONVERSION_FAILED);
    }
    let mut ct = calendar;
    let saved_seconds = normalize_calendar(&mut ct)?;
    posix_binary_search(rule, &ct, saved_seconds)
}

#[cfg(test)]
mod tests {
    use super::{
        CalendarTimeInternal, TIME_ZONE_RULE_SIZE, TimeZoneRule, parse_time_zone_binary, time_rc,
        to_calendar_time, to_posix_time,
    };

    /// Little-endian i32 read from the raw rule bytes.
    fn le_i32(bytes: &[u8], offset: usize) -> i32 {
        let mut raw = [0u8; 4];
        raw.copy_from_slice(&bytes[offset..offset + 4]);
        i32::from_le_bytes(raw)
    }

    /// Little-endian i64 read from the raw rule bytes.
    fn le_i64(bytes: &[u8], offset: usize) -> i64 {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[offset..offset + 8]);
        i64::from_le_bytes(raw)
    }

    /// Build a cooked `TZif` blob: 0x14 ignored bytes (magic/version/reserved),
    /// six big-endian header counts, then the body.
    fn tzif(counts: [i32; 6], body: &[u8]) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"TZif2");
        file.resize(0x14, 0);
        for count in counts {
            file.extend_from_slice(&count.to_be_bytes());
        }
        file.extend_from_slice(body);
        file
    }

    /// A minimal UTC file: one type, "UTC" abbreviation, `\nUTC0\n` trailer
    /// (counts: ttisGMT=1, ttisSTD=1, leap=0, time=0, type=1, char=4).
    fn utc_tzif() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&0i32.to_be_bytes()); // tti[0].GmtOffset
        body.push(0); // tti[0].IsDST
        body.push(0); // tti[0].AbbreviationListIndex
        body.extend_from_slice(b"UTC\0");
        body.push(1); // isstd[0]
        body.push(1); // isgmt[0]
        body.extend_from_slice(b"\nUTC0\n");
        tzif([1, 1, 0, 0, 1, 4], &body)
    }

    /// An EST/EDT zone with two transitions and no POSIX trailer
    /// (counts: ttisGMT=0, ttisSTD=0, leap=0, time=2, type=2, char=8).
    fn dst_body() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&1_000_000i64.to_be_bytes());
        body.extend_from_slice(&2_000_000i64.to_be_bytes());
        body.extend_from_slice(&[1, 0]); // transition types: EDT then EST
        body.extend_from_slice(&(-18_000i32).to_be_bytes()); // EST
        body.push(0);
        body.push(0);
        body.extend_from_slice(&(-14_400i32).to_be_bytes()); // EDT
        body.push(1);
        body.push(4);
        body.extend_from_slice(b"EST\0EDT\0");
        body
    }

    fn dst_tzif() -> Vec<u8> {
        tzif([0, 0, 0, 2, 2, 8], &dst_body())
    }

    fn parsed(file: &[u8]) -> TimeZoneRule {
        let mut rule = TimeZoneRule::new();
        assert!(parse_time_zone_binary(&mut rule, file), "parse failed");
        rule
    }

    /// `rule` with `patch` written at `offset`.
    fn patched(rule: &TimeZoneRule, offset: usize, patch: &[u8]) -> TimeZoneRule {
        let mut bytes = rule.as_bytes().to_vec();
        bytes[offset..offset + patch.len()].copy_from_slice(patch);
        TimeZoneRule::from_bytes(&bytes).expect("exact size")
    }

    /// A deterministic xorshift generator for the malformed-input sweeps.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, limit: usize) -> usize {
            usize::try_from(self.next() % u64::try_from(limit).unwrap()).unwrap()
        }

        /// Mostly the values that sit on a bound, otherwise anything.
        fn byte(&mut self) -> u8 {
            let any = self.next().to_le_bytes()[0];
            [0, 1, 2, 0x7F, 0x80, 0xFF, any, any][self.below(8)]
        }
    }

    /// Every count and index a guest can corrupt is refused by both conversions.
    #[test]
    fn corrupt_rules_fail_the_conversion() {
        let valid = parsed(&dst_tzif());
        let epoch = CalendarTimeInternal {
            year: 1970,
            day: 1,
            ..Default::default()
        };
        assert!(to_calendar_time(&valid, 0).is_ok());
        assert!(to_calendar_time(&TimeZoneRule::new(), 0).is_ok());

        let corrupt = [
            ("negative TimeCount", 0x0000, (-1i32).to_le_bytes().to_vec()),
            ("large TimeCount", 0x0000, 1001i32.to_le_bytes().to_vec()),
            (
                "repeats without transitions",
                0x0000,
                [0i32, 2, 8, 0x0101].map(i32::to_le_bytes).concat()[..14].to_vec(),
            ),
            ("Types entry", 0x1F4E, vec![128]),
            ("negative index", 0x2336 + 8, (-1i32).to_le_bytes().to_vec()),
            ("large index", 0x2336 + 8, 512i32.to_le_bytes().to_vec()),
            ("unterminated Chars", 0x2B36, vec![b'A'; 512]),
            (
                "negative DefaultType",
                0x2D38,
                (-1i32).to_le_bytes().to_vec(),
            ),
            ("large DefaultType", 0x2D38, 128i32.to_le_bytes().to_vec()),
        ];
        for (what, offset, patch) in corrupt {
            let rule = patched(&valid, offset, &patch);
            for time in [i64::MIN, 0, 1_500_000, 3_000_000, i64::MAX] {
                assert_eq!(
                    to_calendar_time(&rule, time).err(),
                    Some(time_rc::TIME_ZONE_CONVERSION_FAILED),
                    "{what} at {time}"
                );
            }
            assert_eq!(
                to_posix_time(&rule, epoch),
                Err(time_rc::TIME_ZONE_CONVERSION_FAILED),
                "{what}"
            );
        }
    }

    /// A rule that claims to repeat but covers less than 400 years has no answer
    /// outside its range, and does not recurse looking for one.
    #[test]
    fn short_repeating_rule_finds_no_time() {
        let rule = patched(&parsed(&dst_tzif()), 0x000C, &[1, 1]);
        for time in [0, 3_000_000] {
            assert_eq!(
                to_calendar_time(&rule, time).err(),
                Some(time_rc::TIME_NOT_FOUND)
            );
        }
        assert!(to_calendar_time(&rule, 1_500_000).is_ok());
    }

    /// Flag bytes missing from the end of the file, and a trailer longer than
    /// the name buffer, fail the parse.
    #[test]
    fn short_flags_and_long_trailers_fail_the_parse() {
        let mut rule = TimeZoneRule::new();
        // ttisSTD = 1 with ttisGMT = 0: the size check covers one flag byte but
        // the passes read two.
        let mut body = vec![0; 6];
        body.extend_from_slice(b"UTC\0");
        body.push(1);
        assert!(!parse_time_zone_binary(
            &mut rule,
            &tzif([0, 1, 0, 0, 1, 4], &body)
        ));

        let mut file = dst_tzif();
        file.resize(file.len() + 256, b'A');
        assert!(parse_time_zone_binary(&mut rule, &file), "fills the buffer");
        file.push(b'A');
        assert!(!parse_time_zone_binary(&mut rule, &file));
    }

    /// The dest-name length counts from the start of the whole name (C# quirk),
    /// so a long std name pushes it past the buffer: the trailer is ignored.
    #[test]
    fn dest_name_past_the_buffer_ignores_the_trailer() {
        let without = parsed(&dst_tzif());
        let mut file = dst_tzif();
        file.extend_from_slice(b"\n<");
        file.extend_from_slice(&[b'A'; 130]);
        file.extend_from_slice(b">5BCD,M3.2.0,M11.1.0\n");
        assert_eq!(parsed(&file).as_bytes(), without.as_bytes());
    }

    /// The year walk settles for years whose low 32 bits have another leap
    /// status: December 31 of the leap year 2147483796.
    #[test]
    fn years_past_i32_convert() {
        let time = 67_767_980_935_507_200;
        let (calendar, info) = to_calendar_time(&TimeZoneRule::new(), time).expect("converts");
        assert_eq!(calendar.year, 2_147_483_796);
        assert_eq!((calendar.month, calendar.day), (11, 31));
        assert_eq!(info.day_of_year, 365);
    }

    /// No malformed rule or file panics, overflows or hangs.
    #[test]
    fn malformed_input_never_panics() {
        let mut random = Random(0x5EED_CAFE_F00D_1234);
        let rules = [parsed(&utc_tzif()), parsed(&dst_tzif())];
        for _ in 0..3000 {
            let mut bytes = rules[random.below(2)].as_bytes().to_vec();
            for _ in 0..=random.below(4) {
                // The counts and flags, the first transitions, types and time
                // type infos, the abbreviations, and the default type.
                let (start, len) = [
                    (0x0000, 0x0E),
                    (0x000E, 0x20),
                    (0x1F4E, 4),
                    (0x2336, 0x30),
                    (0x2B36, 0x10),
                    (0x2D38, 4),
                ][random.below(6)];
                bytes[start + random.below(len)] = random.byte();
            }
            let rule = TimeZoneRule::from_bytes(&bytes).expect("exact size");
            let time = i64::from_ne_bytes(random.next().to_ne_bytes()) >> random.below(64);
            let _ = to_calendar_time(&rule, time);
            let field = |random: &mut Random| i8::from_ne_bytes([random.byte()]);
            let calendar = CalendarTimeInternal {
                year: time >> 48,
                month: field(&mut random),
                day: field(&mut random),
                hour: field(&mut random),
                minute: field(&mut random),
                second: field(&mut random),
            };
            let _ = to_posix_time(&rule, calendar);
        }

        let mut posix_file = dst_tzif();
        posix_file.extend_from_slice(b"\nEST5EDT,M3.2.0,M11.1.0\n");
        let files = [utc_tzif(), dst_tzif(), posix_file];
        for _ in 0..3000 {
            let mut file = files[random.below(3)].clone();
            for _ in 0..random.below(5) {
                // Skip the 0x14 bytes that are never read.
                let index = 0x14 + random.below(file.len() - 0x14);
                file[index] = random.byte();
            }
            if random.below(4) == 0 {
                file.truncate(random.below(file.len() + 1));
            }
            let mut rule = TimeZoneRule::new();
            if parse_time_zone_binary(&mut rule, &file) {
                let time = i64::from_ne_bytes(random.next().to_ne_bytes()) >> random.below(64);
                assert_ne!(
                    to_calendar_time(&rule, time).err(),
                    Some(time_rc::TIME_ZONE_CONVERSION_FAILED),
                    "a parsed rule is always convertible"
                );
            }
        }
    }

    /// The result-code values match the contract's raw numbers.
    #[test]
    fn result_codes_match_contract() {
        assert_eq!(time_rc::TIME_NOT_FOUND, 0x19074);
        assert_eq!(time_rc::OVERFLOW, 0x19274);
        assert_eq!(time_rc::LOCATION_NAME_TOO_LONG, 0x64274);
        assert_eq!(time_rc::OUT_OF_RANGE, 0x70C74);
        assert_eq!(time_rc::TIME_ZONE_CONVERSION_FAILED, 0x70E74);
        assert_eq!(time_rc::TIME_ZONE_NOT_FOUND, 0x7BA74);
    }

    /// `TimeZoneRule` construction: zeroed by default, wraps only exact-size
    /// buffers, round-trips its bytes.
    #[test]
    fn rule_buffer_construction() {
        let rule = TimeZoneRule::default();
        assert_eq!(rule.as_bytes().len(), TIME_ZONE_RULE_SIZE);
        assert!(rule.as_bytes().iter().all(|&b| b == 0));
        assert!(TimeZoneRule::from_bytes(&[0u8; 10]).is_none());
        let copy = TimeZoneRule::from_bytes(rule.as_bytes()).expect("exact size");
        assert_eq!(copy.as_bytes(), rule.as_bytes());
    }

    /// The parsed rule lands each field at the CLR-layout wire offsets:
    /// TimeCount@0x0, Ats@0xE (unaligned, LE), Types@0x1F4E, Ttis@0x2336,
    /// Chars@0x2B36, DefaultType@0x2D38.
    #[test]
    fn parsed_rule_matches_clr_wire_offsets() {
        let rule = parsed(&dst_tzif());
        let bytes = rule.as_bytes();
        assert_eq!(le_i32(bytes, 0x0000), 2, "TimeCount");
        assert_eq!(le_i32(bytes, 0x0004), 2, "TypeCount");
        assert_eq!(le_i32(bytes, 0x0008), 8, "CharCount");
        assert_eq!(le_i64(bytes, 0x000E), 1_000_000, "Ats[0]");
        assert_eq!(le_i64(bytes, 0x0016), 2_000_000, "Ats[1]");
        assert_eq!(bytes[0x1F4E], 1, "Types[0]");
        assert_eq!(bytes[0x1F4F], 0, "Types[1]");
        assert_eq!(le_i32(bytes, 0x2336), -18_000, "Ttis[0].GmtOffset");
        assert_eq!(bytes[0x2336 + 4], 0, "Ttis[0].IsDaySavingTime");
        assert_eq!(le_i32(bytes, 0x2336 + 0x10), -14_400, "Ttis[1].GmtOffset");
        assert_eq!(bytes[0x2336 + 0x10 + 4], 1, "Ttis[1].IsDaySavingTime");
        assert_eq!(
            le_i32(bytes, 0x2336 + 0x10 + 8),
            4,
            "Ttis[1].AbbreviationListIndex"
        );
        assert_eq!(&bytes[0x2B36..0x2B3E], b"EST\0EDT\0", "Chars");
        assert_eq!(le_i32(bytes, 0x2D38), 0, "DefaultType");
    }

    /// The minimal UTC file parses (the `UTC0` trailer merges a second type)
    /// and time 0 converts to 1970-01-01 00:00:00 Thursday, day-of-year 0.
    #[test]
    fn parses_minimal_utc_tzif_and_converts_epoch() {
        let rule = parsed(&utc_tzif());
        let bytes = rule.as_bytes();
        assert_eq!(le_i32(bytes, 0x0004), 2, "TypeCount after POSIX merge");
        assert_eq!(bytes[0x2336 + 0xC], 1, "Ttis[0].IsStandardTimeDaylight");
        assert_eq!(
            bytes[0x2336 + 0xD],
            1,
            "Ttis[0].IsGMT (buggy gate on ttisSTD)"
        );
        let (calendar, info) = to_calendar_time(&rule, 0).expect("epoch converts");
        let expected = CalendarTimeInternal {
            year: 1970,
            month: 0,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
        };
        assert_eq!(calendar, expected);
        assert_eq!(info.day_of_week, 4, "Thursday");
        assert_eq!(info.day_of_year, 0);
        assert_eq!(info.gmt_offset, 0);
        assert!(!info.is_dst);
        assert_eq!(&info.timezone_name, b"UTC\0\0\0\0\0");
    }

    /// Type selection around the transitions: default EST before `Ats[0]`,
    /// EDT (DST) from the first transition, EST again from the second.
    #[test]
    fn dst_rule_selects_types_across_transitions() {
        let rule = parsed(&dst_tzif());
        let (_, info) = to_calendar_time(&rule, 999_999).expect("before first transition");
        assert!(!info.is_dst);
        assert_eq!(info.gmt_offset, -18_000);
        assert_eq!(&info.timezone_name[..4], b"EST\0");
        let (_, info) = to_calendar_time(&rule, 1_000_000).expect("at first transition");
        assert!(info.is_dst);
        assert_eq!(info.gmt_offset, -14_400);
        assert_eq!(&info.timezone_name[..4], b"EDT\0");
        let (_, info) = to_calendar_time(&rule, 2_000_000).expect("at second transition");
        assert!(!info.is_dst);
        assert_eq!(info.gmt_offset, -18_000);
        let (calendar, _) = to_calendar_time(&rule, 1_500_000).expect("mid-DST");
        let expected = CalendarTimeInternal {
            year: 1970,
            month: 0,
            day: 18,
            hour: 4,
            minute: 40,
            second: 0,
        };
        assert_eq!(calendar, expected, "1_500_000 - 4h = 1970-01-18 04:40 EDT");
    }

    /// `to_calendar_time` -> `to_posix_time` round-trips the original POSIX
    /// time on both a fixed-offset and a DST rule.
    #[test]
    fn calendar_round_trips_to_posix() {
        let utc = parsed(&utc_tzif());
        for time in [0i64, 1_700_000_000, -1_234_567] {
            let (calendar, _) = to_calendar_time(&utc, time).expect("to calendar");
            assert_eq!(
                to_posix_time(&utc, calendar),
                Ok(time),
                "utc round-trip of {time}"
            );
        }
        let dst = parsed(&dst_tzif());
        for time in [0i64, 1_500_000, 5_000_000] {
            let (calendar, _) = to_calendar_time(&dst, time).expect("to calendar");
            assert_eq!(
                to_posix_time(&dst, calendar),
                Ok(time),
                "dst round-trip of {time}"
            );
        }
    }

    /// An absurd year exhausts the search range: `TimeNotFound`, like C#.
    #[test]
    fn to_posix_time_rejects_absurd_year() {
        let rule = parsed(&utc_tzif());
        let calendar = CalendarTimeInternal {
            year: i64::MAX / 2,
            day: 1,
            ..Default::default()
        };
        assert_eq!(to_posix_time(&rule, calendar), Err(time_rc::TIME_NOT_FOUND));
    }

    /// The C# dest-name length quirk: for an unquoted dest zone the length is
    /// the absolute cursor position, so `EST5EDT,M3.2.0,M11.1.0` stores the
    /// DST abbreviation as `EDT,M3.` -- and the trailer merge appends it as a
    /// new pool entry. Conversions deep in the POSIX-rule range then report
    /// that quirky name.
    #[test]
    fn posix_trailer_merge_reproduces_dest_name_quirk() {
        let mut body = dst_body();
        body.extend_from_slice(b"\nEST5EDT,M3.2.0,M11.1.0\n");
        let rule = parsed(&tzif([0, 0, 0, 2, 2, 8], &body));
        let bytes = rule.as_bytes();
        assert_eq!(le_i32(bytes, 0x0004), 4, "TypeCount after merge");
        assert_eq!(le_i32(bytes, 0x0008), 16, "CharCount after merge");
        assert_eq!(&bytes[0x2B36..0x2B46], b"EST\0EDT\0EDT,M3.\0", "Chars pool");
        // 2100-07-01 00:00 UTC: deep in the merged POSIX transitions, DST on.
        let (calendar, info) = to_calendar_time(&rule, 4_118_083_200).expect("converts");
        let expected = CalendarTimeInternal {
            year: 2100,
            month: 5,
            day: 30,
            hour: 20,
            minute: 0,
            second: 0,
        };
        assert_eq!(calendar, expected, "2100-06-30 20:00 EDT");
        assert!(info.is_dst);
        assert_eq!(info.gmt_offset, -14_400);
        assert_eq!(&info.timezone_name, b"EDT,M3.\0", "quirky abbreviation");
        assert_eq!(info.day_of_week, 3, "Wednesday");
        assert_eq!(info.day_of_year, 180);
    }

    /// Malformed headers are rejected: short input, zero type count,
    /// out-of-range counts and truncated bodies.
    #[test]
    fn rejects_malformed_headers() {
        let mut rule = TimeZoneRule::new();
        assert!(
            !parse_time_zone_binary(&mut rule, &[0u8; 0x2B]),
            "short header"
        );
        assert!(
            !parse_time_zone_binary(&mut rule, &tzif([0, 0, 0, 0, 0, 4], &[])),
            "type=0"
        );
        assert!(
            !parse_time_zone_binary(&mut rule, &tzif([0, 0, 0, 1000, 1, 4], &[])),
            "time out of range"
        );
        let truncated = tzif([1, 1, 0, 0, 1, 4], &[0, 0, 0, 0, 0, 0]);
        assert!(
            !parse_time_zone_binary(&mut rule, &truncated),
            "body too short"
        );
        // Transition times must be non-decreasing (equal collapses, less fails).
        let mut body = Vec::new();
        body.extend_from_slice(&2_000_000i64.to_be_bytes());
        body.extend_from_slice(&1_000_000i64.to_be_bytes());
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&0i32.to_be_bytes());
        body.push(0);
        body.push(0);
        body.extend_from_slice(b"UTC\0");
        assert!(
            !parse_time_zone_binary(&mut rule, &tzif([0, 0, 0, 2, 1, 4], &body)),
            "regressing transition times"
        );
    }
}
