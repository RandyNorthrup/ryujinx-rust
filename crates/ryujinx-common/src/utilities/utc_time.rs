// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Zero-dependency UTC wall-clock formatting helpers.
//!
//! Replaces `chrono::Utc::now()` formatting calls in logging, crash dumps, and
//! compatibility reports using `std::time::SystemTime` and Howard Hinnant's
//! exact Gregorian `civil_from_days` calendar conversion (no `unsafe`, no
//! external date/time crate dependencies).

#![deny(unsafe_code)]

use std::time::{SystemTime, UNIX_EPOCH};

/// Decomposed UTC civil date and time components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UtcDateTime {
    /// Gregorian year (e.g. `2026`).
    pub year: i64,
    /// Month in `1..=12`.
    pub month: u8,
    /// Day of month in `1..=31`.
    pub day: u8,
    /// Hour in `0..=23`.
    pub hour: u8,
    /// Minute in `0..=59`.
    pub minute: u8,
    /// Second in `0..=59`.
    pub second: u8,
}

impl UtcDateTime {
    /// Returns the current host UTC date and time from [`SystemTime::now`].
    #[must_use]
    pub fn now() -> Self {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Self::from_unix_secs(secs)
    }

    /// Converts non-negative seconds since `1970-01-01T00:00:00Z` into a
    /// Gregorian UTC [`UtcDateTime`].
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub const fn from_unix_secs(unix_secs: u64) -> Self {
        // Bounds: `days <= u64::MAX / 86_400 (~2.13e14)`, `sod < 86_400`,
        // `m in 1..=12`, `d in 1..=31`, `year <= ~5.85e11 < i64::MAX`.
        let days = unix_secs / 86_400;
        let sod = (unix_secs % 86_400) as u32;
        let hour = (sod / 3_600) as u8;
        let minute = ((sod % 3_600) / 60) as u8;
        let second = (sod % 60) as u8;

        // Howard Hinnant's `civil_from_days` algorithm (public domain / exact
        // across all non-negative proleptic Gregorian dates).
        let z = days + 719_468;
        let era = z / 146_097;
        let doe = z % 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = (y + if m <= 2 { 1 } else { 0 }) as i64;

        Self {
            year,
            month: m as u8,
            day: d as u8,
            hour,
            minute,
            second,
        }
    }

    /// Formats as an RFC 3339 / ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
    #[must_use]
    pub fn to_rfc3339(self) -> String {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }

    /// Formats as `HH:MM:SS` in UTC.
    #[must_use]
    pub fn to_hms(self) -> String {
        format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second)
    }

    /// Formats as a filename-safe compact UTC stamp (`YYYYMMDD_HHMMSS`).
    #[must_use]
    pub fn to_compact_stamp(self) -> String {
        format!(
            "{:04}{:02}{:02}_{:02}{:02}{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// Returns the current UTC timestamp formatted as RFC 3339 (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn utc_now_rfc3339() -> String {
    UtcDateTime::now().to_rfc3339()
}

/// Returns the current UTC clock time formatted as `HH:MM:SS`.
#[must_use]
pub fn utc_now_hms() -> String {
    UtcDateTime::now().to_hms()
}

/// Returns a filename-safe current UTC timestamp formatted as `YYYYMMDD_HHMMSS`.
#[must_use]
pub fn utc_now_compact_stamp() -> String {
    UtcDateTime::now().to_compact_stamp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_unix_epoch_exact() {
        let dt = UtcDateTime::from_unix_secs(0);
        assert_eq!(dt.to_rfc3339(), "1970-01-01T00:00:00Z");
        assert_eq!(dt.to_hms(), "00:00:00");
        assert_eq!(dt.to_compact_stamp(), "19700101_000000");
    }

    #[test]
    fn converts_leap_year_and_century_boundaries() {
        // 2000-02-29T23:59:59Z (divisible by 400 -> leap year)
        let leap = UtcDateTime::from_unix_secs(951_868_799);
        assert_eq!(leap.to_rfc3339(), "2000-02-29T23:59:59Z");
        assert_eq!(leap.to_compact_stamp(), "20000229_235959");

        // 2000-03-01T00:00:00Z
        let next = UtcDateTime::from_unix_secs(951_868_800);
        assert_eq!(next.to_rfc3339(), "2000-03-01T00:00:00Z");

        // 2100-02-28T23:59:59Z -> 2100-03-01T00:00:00Z (non-leap century)
        let non_leap_end = UtcDateTime::from_unix_secs(4_107_542_399);
        assert_eq!(non_leap_end.to_rfc3339(), "2100-02-28T23:59:59Z");
        let non_leap_next = UtcDateTime::from_unix_secs(4_107_542_400);
        assert_eq!(non_leap_next.to_rfc3339(), "2100-03-01T00:00:00Z");
    }

    #[test]
    fn converts_modern_date_and_now_smoke() {
        // 2026-12-24T08:15:30Z = 1_798_099_? -> verify exact arithmetic:
        // 2026-01-01T00:00:00Z = 1_767_225_600; Dec 24 is day index 357 -> + 357 * 86400 = 1_798_070_400
        let xmas_eve = UtcDateTime::from_unix_secs(1_798_070_400 + 8 * 3_600 + 15 * 60 + 30);
        assert_eq!(xmas_eve.to_rfc3339(), "2026-12-24T08:15:30Z");
        assert_eq!(xmas_eve.to_hms(), "08:15:30");
        assert_eq!(xmas_eve.to_compact_stamp(), "20261224_081530");

        let now_rfc = utc_now_rfc3339();
        assert_eq!(now_rfc.len(), 20);
        assert!(now_rfc.ends_with('Z'));
        assert_eq!(utc_now_hms().len(), 8);
        assert_eq!(utc_now_compact_stamp().len(), 15);
    }
}
