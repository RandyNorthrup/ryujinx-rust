// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! How long the console's storage takes to deliver what the guest reads.
//!
//! The host serves reads from its page cache or an `NVMe` drive, faster than any
//! medium the guest was written for. Games that stream while they process what
//! they read before size their queues for the real thing: without a limit the data
//! arrives faster than their worker threads can finish the previous batch.
//!
//! The storage implementations report what they read with [`note_read`], on the
//! thread that serves the request. Once the request has been answered, that thread
//! collects the sum with [`take_read_bytes`] and asks [`StorageTiming::reply_delay`]
//! how much longer the guest thread has to wait for the reply.

use std::cell::Cell;
use std::sync::Mutex;

use ryujinx_common::performance_counter::PerformanceCounter;

/// Bytes per second that the emulated medium delivers.
///
/// This is about what a Switch 2 game card reaches according to press reports, as
/// there are no official figures. It is the slowest medium games for that console
/// come on, so all of them have to cope with it, and it leaves an emulated CPU the
/// most time to keep up. The internal storage and `microSD` Express cards are about
/// twice as fast; all media of the first Switch are slower.
pub const STORAGE_BYTES_PER_SECOND: u64 = 400_000_000;

/// Bytes per second that the internal storage of a Switch 2 delivers.
pub const SWITCH2_STORAGE_BYTES_PER_SECOND: u64 = 800_000_000;

/// Environment variable that overrides the speed of the medium, in MB/s. `0` lifts
/// the limit.
const LIMIT_VARIABLE: &str = "SWITCHEMU_STORAGE_LIMIT_MBPS";

/// Delays below this are carried over to the next read instead, as putting a thread
/// to sleep takes a similar time. Small scattered reads never wait this way unless
/// they add up.
const MIN_DELAY_NS: u64 = 250_000;

/// How far the medium may work ahead of a reader that asks for more only after a
/// pause, as with read-ahead. Makes up for threads waking later than they should.
const READ_AHEAD_NS: u64 = 500_000;

thread_local! {
    /// `(bytes_read, first_read_ns)` accumulated on this thread for the current
    /// request. `first_read_ns` is captured lazily on the first non-zero
    /// [`note_read`] so non-storage IPCs execute zero clock reads.
    static READ_STATE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Records that the request being served on this thread read `len` bytes of game data.
pub fn note_read(len: usize) {
    let len = u64::try_from(len).unwrap_or(u64::MAX);
    if len == 0 {
        return;
    }
    READ_STATE.with(|state| {
        let (bytes, first_ns) = state.get();
        let start_ns = if bytes == 0 {
            PerformanceCounter::guest_elapsed_nanoseconds()
        } else {
            first_ns
        };
        state.set((bytes.saturating_add(len), start_ns));
    });
}

/// Clears any per-thread storage read accounting recorded prior to a request.
pub fn clear_read_bytes() {
    READ_STATE.with(|state| {
        if state.get().0 != 0 {
            state.set((0, 0));
        }
    });
}

/// Takes what [`note_read`] recorded on this thread since the last call.
#[must_use]
pub fn take_read_bytes() -> u64 {
    READ_STATE.with(|state| state.replace((0, 0)).0)
}

/// Takes `(bytes, first_read_ns)` recorded on this thread since the last call,
/// returning `None` when zero bytes were read so callers skip all clock reads
/// on non-storage IPCs.
#[must_use]
pub fn take_read_span() -> Option<(u64, u64)> {
    READ_STATE.with(|state| {
        let (bytes, first_ns) = state.get();
        if bytes == 0 {
            return None;
        }
        state.set((0, 0));
        Some((bytes, first_ns))
    })
}

/// The bytes per second that `limit` (in MB/s) asks for, or `default` if it is not set
/// or not a number.
fn limit_or(limit: Option<&str>, default: u64) -> u64 {
    let Some(limit) = limit else {
        return default;
    };
    limit.trim().parse::<u64>().map_or_else(
        |_| {
            tracing::warn!(limit, "{LIMIT_VARIABLE} is not a number of MB/s; ignored");
            default
        },
        |mbps| mbps.saturating_mul(1_000_000),
    )
}

/// The emulated medium, which serves one read after the other.
#[derive(Debug)]
pub struct StorageTiming {
    bytes_per_second: u64,
    /// When it will have delivered everything requested so far.
    busy_until_ns: Mutex<u64>,
}

impl StorageTiming {
    /// A medium that delivers `bytes_per_second`, or everything at once if that is 0.
    /// The `SWITCHEMU_STORAGE_LIMIT_MBPS` environment variable takes precedence.
    #[must_use]
    pub fn new(bytes_per_second: u64) -> Self {
        let limit = std::env::var(LIMIT_VARIABLE).ok();
        Self::with_rate(limit_or(limit.as_deref(), bytes_per_second))
    }

    /// The internal storage of a Switch 2, subject to the same override as [`Self::new`].
    #[must_use]
    pub fn switch2() -> Self {
        Self::new(SWITCH2_STORAGE_BYTES_PER_SECOND)
    }

    const fn with_rate(bytes_per_second: u64) -> Self {
        Self {
            bytes_per_second,
            busy_until_ns: Mutex::new(0),
        }
    }

    /// How many nanoseconds after `now_ns` the reply to a request that was made at
    /// `requested_ns` and read `bytes` is due. 0 if the host was not faster.
    pub fn reply_delay(&self, requested_ns: u64, now_ns: u64, bytes: u64) -> u64 {
        if bytes == 0 || self.bytes_per_second == 0 {
            return 0;
        }
        let duration = u128::from(bytes) * 1_000_000_000 / u128::from(self.bytes_per_second);
        let duration = u64::try_from(duration).unwrap_or(u64::MAX);
        let done = {
            let mut busy_until = self
                .busy_until_ns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let start = requested_ns.saturating_sub(READ_AHEAD_NS).max(*busy_until);
            *busy_until = start.saturating_add(duration);
            *busy_until
        };
        let delay = done.saturating_sub(now_ns);
        if delay < MIN_DELAY_NS { 0 } else { delay }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// A medium that takes 1 ms for 100 kB.
    fn medium() -> StorageTiming {
        StorageTiming::with_rate(100_000_000)
    }

    #[test]
    fn reads_are_summed_per_thread_and_taken_once() {
        let _ = take_read_bytes();
        note_read(100);
        note_read(20);
        std::thread::spawn(|| {
            assert_eq!(take_read_bytes(), 0, "another thread serves other requests");
            note_read(7);
        })
        .join()
        .unwrap();
        assert_eq!(take_read_bytes(), 120);
        assert_eq!(take_read_bytes(), 0);
    }

    #[test]
    fn a_reply_is_due_once_the_medium_has_delivered() {
        // 10 ms worth of data, half a millisecond of it read ahead.
        let requested = 50 * MS;
        assert_eq!(
            medium().reply_delay(requested, requested + 2 * MS, 1_000_000),
            10 * MS - READ_AHEAD_NS - 2 * MS,
            "the time the host took counts"
        );
        assert_eq!(
            medium().reply_delay(requested, requested + 30 * MS, 1_000_000),
            0,
            "a host slower than the medium is not slowed down further"
        );
    }

    #[test]
    fn concurrent_reads_share_the_medium() {
        let medium = medium();
        let now = 50 * MS;
        let first = medium.reply_delay(now, now, 1_000_000);
        let second = medium.reply_delay(now, now, 1_000_000);
        assert_eq!(second - first, 10 * MS);
    }

    #[test]
    fn a_sequential_reader_gets_exactly_the_throughput() {
        // Threads wake up a little late, which must not add up.
        let medium = medium();
        let start = 50 * MS;
        let mut now = start;
        for _ in 0..100 {
            let requested = now;
            now += MS / 10;
            now += medium.reply_delay(requested, now, 200_000) + MS / 10;
        }
        let elapsed = now - start;
        assert!(
            (199 * MS..=201 * MS).contains(&elapsed),
            "20 MB took {elapsed} ns"
        );
    }

    #[test]
    fn idle_time_is_not_saved_up() {
        let medium = medium();
        let _ = medium.reply_delay(MS, MS, 1_000_000);
        let later = 5_000 * MS;
        assert_eq!(
            medium.reply_delay(later, later, 1_000_000),
            10 * MS - READ_AHEAD_NS
        );
    }

    #[test]
    fn small_reads_wait_only_once_they_add_up() {
        let medium = medium();
        let now = 50 * MS;
        // Each takes 0.1 ms. The read-ahead covers the first five.
        let delays: Vec<u64> = (0..8)
            .map(|_| medium.reply_delay(now, now, 10_000))
            .collect();
        assert_eq!(delays, [0, 0, 0, 0, 0, 0, 0, 3 * MS / 10]);
    }

    #[test]
    fn requests_without_reads_and_unlimited_media_do_not_wait() {
        let medium = medium();
        assert_eq!(medium.reply_delay(MS, MS, 0), 0);
        assert_eq!(
            medium.reply_delay(50 * MS, 50 * MS, 1_000_000),
            10 * MS - READ_AHEAD_NS,
            "requests without reads leave the medium idle"
        );
        assert_eq!(StorageTiming::with_rate(0).reply_delay(MS, MS, u64::MAX), 0);
    }

    #[test]
    fn absurd_sizes_saturate() {
        let medium = StorageTiming::with_rate(1);
        assert_eq!(medium.reply_delay(MS, 0, u64::MAX), u64::MAX);
        assert_eq!(medium.reply_delay(MS, 0, u64::MAX), u64::MAX);
    }

    #[test]
    fn the_limit_variable_overrides_the_default_rate() {
        let default = STORAGE_BYTES_PER_SECOND;
        assert_eq!(limit_or(None, default), default);
        assert_eq!(limit_or(Some("800"), default), 800_000_000);
        assert_eq!(limit_or(Some(" 95 "), default), 95_000_000);
        assert_eq!(limit_or(Some("0"), default), 0, "0 lifts the limit");
        for malformed in ["", "fast", "-1", "1.5"] {
            assert_eq!(limit_or(Some(malformed), default), default, "{malformed:?}");
        }
        assert_eq!(limit_or(Some("18446744073709551615"), default), u64::MAX);
    }

    #[test]
    fn switch2_storage_is_twice_as_fast() {
        let now = 50 * MS;
        let delay = |rate| StorageTiming::with_rate(rate).reply_delay(now, now, 8_000_000);
        assert_eq!(delay(STORAGE_BYTES_PER_SECOND), 20 * MS - READ_AHEAD_NS);
        assert_eq!(
            delay(SWITCH2_STORAGE_BYTES_PER_SECOND),
            10 * MS - READ_AHEAD_NS
        );
        if std::env::var_os(LIMIT_VARIABLE).is_none() {
            assert_eq!(
                StorageTiming::new(STORAGE_BYTES_PER_SECOND).bytes_per_second,
                STORAGE_BYTES_PER_SECOND
            );
            assert_eq!(
                StorageTiming::switch2().bytes_per_second,
                SWITCH2_STORAGE_BYTES_PER_SECOND
            );
        }
    }

    #[test]
    fn take_read_span_is_none_without_reads_and_captures_first_read_time() {
        clear_read_bytes();
        assert_eq!(take_read_span(), None);
        note_read(0);
        assert_eq!(take_read_span(), None);

        let before = PerformanceCounter::guest_elapsed_nanoseconds();
        note_read(512);
        note_read(256);
        let after = PerformanceCounter::guest_elapsed_nanoseconds();

        let (bytes, first_ns) = take_read_span().expect("recorded reads");
        assert_eq!(bytes, 768);
        assert!(
            (before..=after).contains(&first_ns),
            "first_read_ns={first_ns} outside [{before}, {after}]"
        );
        assert_eq!(take_read_span(), None);
    }
}
