//! Platform-specific system interop helpers.
//!
//! Corresponds to C# `Ryujinx.Common.SystemInterop`.

/// Prevent the display from sleeping or dimming.
///
/// On Linux, this is a no-op. macOS/Windows implementations can be added later.
pub const fn prevent_display_sleep(_prevent: bool) {
    // TODO: platform-specific implementation
    // Linux: inhibit via D-Bus (org.freedesktop.ScreenSaver)
    // macOS: IOPMAssertionCreateWithName
    // Windows: SetThreadExecutionState
}

/// Try to set DPI awareness on the current process.
///
/// Currently a no-op. Windows implementation can use `SetProcessDpiAwareness`.
pub const fn force_dpi_aware() {
    // No-op on platforms that handle DPI natively.
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// The analogue of C# `DriveInfo.AvailableFreeSpace` / `TotalSize` (used by
/// the fs services' `GetFreeSpaceSize` / `GetTotalSpaceSize`). `None` when the
/// path cannot be queried.
#[must_use]
#[cfg(unix)]
pub fn host_volume_space(path: &std::path::Path, free: bool) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt as _;
    let cpath = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` fills the zeroed out-param on success; the path pointer
    // is a valid NUL-terminated C string for the duration of the call.
    #[allow(unsafe_code)]
    let stat = unsafe {
        let mut stat: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(cpath.as_ptr(), std::ptr::from_mut(&mut stat)) != 0 {
            return None;
        }
        stat
    };
    // `f_frsize`/`f_bavail`/`f_blocks` are already u64 on LP64 Linux; keep the
    // lossless widening explicit for 32-bit hosts where they are narrower.
    #[allow(clippy::useless_conversion)]
    let (block, blocks) = (
        u64::from(stat.f_frsize),
        if free {
            u64::from(stat.f_bavail)
        } else {
            u64::from(stat.f_blocks)
        },
    );
    Some(block.saturating_mul(blocks))
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// The analogue of C# `DriveInfo.AvailableFreeSpace` / `TotalSize` (used by
/// the fs services' `GetFreeSpaceSize` / `GetTotalSpaceSize`). `None` when the
/// path cannot be queried.
#[must_use]
#[cfg(windows)]
pub fn host_volume_space(path: &std::path::Path, free: bool) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt as _;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_bytes_available: u64 = 0;
    let mut total_number_of_bytes: u64 = 0;
    let mut total_number_of_free_bytes: u64 = 0;

    // SAFETY: `wide` is a valid NUL-terminated UTF-16 path string and the three
    // output pointers reference initialized stack variables for the call.
    #[allow(unsafe_code)]
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut free_bytes_available,
            &raw mut total_number_of_bytes,
            &raw mut total_number_of_free_bytes,
        )
    };
    if ok == 0 {
        return None;
    }
    Some(if free {
        free_bytes_available
    } else {
        total_number_of_bytes
    })
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// Fallback for non-Unix/non-Windows targets.
#[must_use]
#[cfg(not(any(unix, windows)))]
pub fn host_volume_space(_path: &std::path::Path, _free: bool) -> Option<u64> {
    None
}

/// RAII guard raising the host OS sleep/wait timer resolution (e.g. `1 ms` on
/// Windows via `winmm.dll` `timeBeginPeriod` / `timeEndPeriod`, matching C#
/// `WindowsMultimediaTimerResolution`).
///
/// Without this on Windows, every `thread::sleep`, `thread::park_timeout`,
/// `Condvar::wait_timeout`, and `Receiver::recv_timeout` quantizes to the
/// 15.625 ms default OS clock tick — halving 60 Hz VSync to 32 Hz and slowing
/// 200 Hz (5 ms) `audren` ticks by 3x. On non-Windows hosts this is a zero-cost
/// no-op.
#[derive(Debug)]
pub struct TimerResolutionGuard {
    #[cfg(windows)]
    period_ms: Option<u32>,
}

impl TimerResolutionGuard {
    /// Request a host timer period of `target_ms` milliseconds (clamped to the
    /// OS-supported range on Windows) until this guard is dropped.
    #[must_use]
    pub fn new(target_ms: u32) -> Self {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Media::{
                TIMECAPS, TIMERR_NOERROR, timeBeginPeriod, timeGetDevCaps,
            };

            let requested = target_ms.max(1);
            let mut caps = TIMECAPS {
                wPeriodMin: 0,
                wPeriodMax: 0,
            };
            // SAFETY: `caps` is an initialized stack struct whose size fits `u32`.
            #[allow(unsafe_code, clippy::cast_possible_truncation)]
            let caps_res =
                unsafe { timeGetDevCaps(&raw mut caps, std::mem::size_of::<TIMECAPS>() as u32) };
            let period = if caps_res == TIMERR_NOERROR && caps.wPeriodMin > 0 {
                requested.clamp(caps.wPeriodMin, caps.wPeriodMax.max(caps.wPeriodMin))
            } else {
                requested
            };
            // SAFETY: `timeBeginPeriod` is thread-safe and matched by `timeEndPeriod` in `Drop`.
            #[allow(unsafe_code)]
            let active = unsafe { timeBeginPeriod(period) == TIMERR_NOERROR };
            Self {
                period_ms: active.then_some(period),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = target_ms;
            Self {}
        }
    }

    /// Returns the active timer period in milliseconds on Windows, or `None`
    /// if inactive / non-Windows.
    #[must_use]
    pub const fn active_period_ms(&self) -> Option<u32> {
        #[cfg(windows)]
        {
            self.period_ms
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

impl Drop for TimerResolutionGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(period) = self.period_ms.take() {
            use windows_sys::Win32::Media::timeEndPeriod;
            // SAFETY: Matches the successful `timeBeginPeriod(period)` call in `new`.
            #[allow(unsafe_code)]
            unsafe {
                let _ = timeEndPeriod(period);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TimerResolutionGuard;

    #[test]
    fn timer_resolution_guard_activates_and_drops() {
        let guard = TimerResolutionGuard::new(1);
        #[cfg(windows)]
        assert!(
            guard.active_period_ms().is_some(),
            "expected Windows timeBeginPeriod(1) to succeed"
        );
        #[cfg(not(windows))]
        assert_eq!(guard.active_period_ms(), None);
        drop(guard);
    }
}
