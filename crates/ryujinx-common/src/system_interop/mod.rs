// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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
/// 15.625 ms default OS clock tick — halving 60 Hz `VSync` to 32 Hz and slowing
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
    #[allow(clippy::missing_const_for_fn)]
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
    #[allow(clippy::unused_self)]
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

/// High-resolution waitable timer for sub-millisecond frame pacing.
///
/// Uses `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` on Windows (matching C#
/// `PreciseSleepHelper`), falling back to `std::thread::park_timeout` on other
/// platforms.
#[derive(Debug)]
pub struct HighResSleepTimer {
    #[cfg(windows)]
    handle: Option<windows_sys::Win32::Foundation::HANDLE>,
}

// SAFETY: `HANDLE` is a Win32 waitable timer owned solely by one pacing thread
// and closed on drop.
#[allow(unsafe_code)]
#[cfg(windows)]
unsafe impl Send for HighResSleepTimer {}

impl HighResSleepTimer {
    /// Allocate a reusable high-resolution waitable timer handle.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn new() -> Self {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW,
            };
            const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
            // SAFETY: null security attributes and unnamed timer; closed in `Drop`.
            #[allow(unsafe_code)]
            let handle = unsafe {
                CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            Self {
                handle: (!handle.is_null()).then_some(handle),
            }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }

    /// Sleep for approximately `duration` using the high-resolution timer.
    #[allow(clippy::unused_self)]
    pub fn sleep(&self, duration: std::time::Duration) {
        if duration.is_zero() {
            return;
        }
        #[cfg(windows)]
        if let Some(handle) = self.handle {
            use windows_sys::Win32::System::Threading::{
                INFINITE, SetWaitableTimer, WaitForSingleObject,
            };
            // Negative due time is relative in 100-nanosecond intervals.
            let ticks_100ns = i64::try_from(duration.as_nanos() / 100)
                .unwrap_or(i64::MAX)
                .max(1);
            let due_time = -ticks_100ns;
            // SAFETY: `handle` is a live waitable timer created in `new`.
            #[allow(unsafe_code)]
            let ok = unsafe {
                SetWaitableTimer(handle, &raw const due_time, 0, None, std::ptr::null(), 0)
            };
            if ok != 0 {
                // SAFETY: `handle` is live and armed above.
                #[allow(unsafe_code)]
                unsafe {
                    let _ = WaitForSingleObject(handle, INFINITE);
                }
                return;
            }
        }
        std::thread::park_timeout(duration);
    }
}

impl Default for HighResSleepTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for HighResSleepTimer {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(handle) = self.handle.take() {
            use windows_sys::Win32::Foundation::CloseHandle;
            // SAFETY: `handle` was created by `CreateWaitableTimerExW` and is closed once.
            #[allow(unsafe_code)]
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
    }
}

/// Raise the calling thread's scheduling priority slightly above normal.
///
/// Used by jitter-sensitive pacing threads such as the 60 Hz `SurfaceFlinger`
/// `VSync` compositor; a no-op on platforms without an unprivileged boost.
#[allow(clippy::missing_const_for_fn)]
pub fn boost_current_thread_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: `GetCurrentThread()` returns the pseudo-handle for the calling
        // thread, which is always valid for `SetThreadPriority`.
        #[allow(unsafe_code)]
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Nice value of background compile and cache workers on Linux: a tenth of a
/// default thread's CPU share when they compete, all of an otherwise idle core.
#[cfg(target_os = "linux")]
const BACKGROUND_THREAD_NICE: i32 = 10;

/// Lower the calling thread's OS scheduling priority below normal.
///
/// Used by non-critical background workers (shader/pipeline compilation, Tier-1
/// JIT, cache checkpoints) so they never steal CPU time from guest execution
/// cores or `gal-render`. Never raises the priority of a thread that already
/// runs lower, and cannot be undone without privileges, so call it only from a
/// dedicated thread.
///
/// On Linux only the calling thread is affected: the kernel keeps one nice value
/// per thread and reads `setpriority(PRIO_PROCESS, 0, ..)` as "the caller",
/// despite the constant's name and unlike POSIX. Threads it spawns inherit the
/// value.
#[allow(clippy::missing_const_for_fn)]
pub fn lower_current_thread_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: `GetCurrentThread()` returns the pseudo-handle for the calling
        // thread, which is always valid for `SetThreadPriority`.
        #[allow(unsafe_code)]
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: both calls take plain integers and only read or change the
        // calling thread's own nice value. `getpriority` cannot fail for it.
        #[allow(unsafe_code)]
        unsafe {
            if libc::getpriority(libc::PRIO_PROCESS, 0) < BACKGROUND_THREAD_NICE {
                let _ = libc::setpriority(libc::PRIO_PROCESS, 0, BACKGROUND_THREAD_NICE);
            }
        }
    }
}

/// Returns the current process's resident set size (working set) in MiB,
/// or `0` if unavailable on this platform.
#[must_use]
pub fn process_resident_memory_mib() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut counters = ProcessMemoryCounters {
            cb: u32::try_from(core::mem::size_of::<ProcessMemoryCounters>()).unwrap_or(0),
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the current process,
        // and `counters` has valid size `counters.cb`.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, counters.cb) };
        if ok != 0 {
            return (counters.working_set_size as u64) / (1024 * 1024);
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(rss_pages) = statm
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())
            {
                return rss_pages.saturating_mul(4096) / (1024 * 1024);
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// Prints a live breakdown of OS working set, commit charge, and top committed
/// virtual-memory reservations grouped by `allocation_base` (`RYUJINX_DIAG_STATS=1`).
#[allow(clippy::missing_const_for_fn)]
pub fn dump_process_memory_diag() {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[repr(C)]
        struct MemoryBasicInformation {
            base_address: usize,
            allocation_base: usize,
            allocation_protect: u32,
            partition_id: u16,
            _pad0: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            type_: u32,
            _pad1: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
            fn VirtualQuery(
                lp_address: *const core::ffi::c_void,
                lp_buffer: *mut MemoryBasicInformation,
                dw_length: usize,
            ) -> usize;
        }
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_PRIVATE: u32 = 0x20000;
        const MEM_MAPPED: u32 = 0x40000;
        const MEM_IMAGE: u32 = 0x100_0000;
        let mut counters = ProcessMemoryCounters {
            cb: u32::try_from(core::mem::size_of::<ProcessMemoryCounters>()).unwrap_or(0),
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        #[allow(unsafe_code)]
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, counters.cb) };
        if ok != 0 {
            eprintln!(
                "[diag-os-mem] ws={}MiB peak_ws={}MiB commit={}MiB peak_commit={}MiB",
                counters.working_set_size / (1024 * 1024),
                counters.peak_working_set_size / (1024 * 1024),
                counters.pagefile_usage / (1024 * 1024),
                counters.peak_pagefile_usage / (1024 * 1024),
            );
        }
        let mut by_base: std::collections::HashMap<usize, (u64, u32, u32)> =
            std::collections::HashMap::new();
        let mut priv_bytes = 0u64;
        let mut map_bytes = 0u64;
        let mut img_bytes = 0u64;
        let mut addr: usize = 0;
        let mbi_size = core::mem::size_of::<MemoryBasicInformation>();
        let mut iters = 0usize;
        while iters < 2_000_000 {
            iters += 1;
            let mut mbi = MemoryBasicInformation {
                base_address: 0,
                allocation_base: 0,
                allocation_protect: 0,
                partition_id: 0,
                _pad0: 0,
                region_size: 0,
                state: 0,
                protect: 0,
                type_: 0,
                _pad1: 0,
            };
            #[allow(unsafe_code)]
            let ret =
                unsafe { VirtualQuery(addr as *const core::ffi::c_void, &raw mut mbi, mbi_size) };
            if ret == 0 || mbi.region_size == 0 {
                break;
            }
            if mbi.state == MEM_COMMIT {
                let sz = mbi.region_size as u64;
                match mbi.type_ {
                    MEM_PRIVATE => priv_bytes = priv_bytes.saturating_add(sz),
                    MEM_MAPPED => map_bytes = map_bytes.saturating_add(sz),
                    MEM_IMAGE => img_bytes = img_bytes.saturating_add(sz),
                    _ => {}
                }
                let e = by_base
                    .entry(mbi.allocation_base)
                    .or_insert((0, mbi.type_, mbi.protect));
                e.0 = e.0.saturating_add(sz);
            }
            let Some(next) = mbi.base_address.checked_add(mbi.region_size) else {
                break;
            };
            if next <= addr {
                break;
            }
            addr = next;
        }
        let mut regions: Vec<(u64, usize, u32, u32)> = by_base
            .into_iter()
            .map(|(base, (sz, ty, prot))| (sz, base, ty, prot))
            .collect();
        regions.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let top: Vec<String> = regions
            .iter()
            .take(15)
            .map(|(sz, base, ty, prot)| {
                let kind = match *ty {
                    MEM_PRIVATE => "PRIV",
                    MEM_MAPPED => "MAP",
                    MEM_IMAGE => "IMG",
                    _ => "OTH",
                };
                format!("{base:#x}:{}MiB({kind},p={prot:#x})", sz / (1024 * 1024))
            })
            .collect();
        eprintln!(
            "[diag-os-vm] commit_priv={}MiB commit_map={}MiB commit_img={}MiB bases={} | top=[{}]",
            priv_bytes / (1024 * 1024),
            map_bytes / (1024 * 1024),
            img_bytes / (1024 * 1024),
            regions.len(),
            top.join(", "),
        );
    }
}

/// Returns the host system's total physical RAM in bytes (or `0` if unavailable).
#[must_use]
pub fn total_physical_memory_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        #[allow(unsafe_code)]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: u32::try_from(core::mem::size_of::<MemoryStatusEx>()).unwrap_or(0),
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: `status.dw_length` is initialized to `size_of::<MemoryStatusEx>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
        if ok != 0 {
            return status.ull_total_phys;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        return kib.saturating_mul(1024);
                    }
                }
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HighResSleepTimer, TimerResolutionGuard, process_resident_memory_mib,
        total_physical_memory_bytes,
    };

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

    #[test]
    fn high_res_sleep_timer_sleeps_accurately() {
        let timer = HighResSleepTimer::new();
        let start = std::time::Instant::now();
        timer.sleep(std::time::Duration::from_millis(5));
        let elapsed = start.elapsed();
        assert!(
            elapsed >= std::time::Duration::from_millis(3)
                && elapsed < std::time::Duration::from_millis(50),
            "unexpected sleep duration: {elapsed:?}"
        );
    }

    /// Lowering is per thread on Linux, never raises a priority, and is
    /// inherited by threads spawned afterwards.
    #[cfg(target_os = "linux")]
    #[test]
    fn lowering_priority_affects_only_the_calling_thread() {
        use super::{BACKGROUND_THREAD_NICE, lower_current_thread_priority};

        #[allow(unsafe_code)]
        fn nice() -> i32 {
            // SAFETY: plain integers; reads the calling thread's own nice value.
            unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
        }

        let before = nice();
        std::thread::spawn(move || {
            assert_eq!(nice(), before, "inherited from the spawning thread");
            lower_current_thread_priority();
            assert_eq!(nice(), before.max(BACKGROUND_THREAD_NICE));
            let child = std::thread::spawn(nice).join().expect("child thread");
            assert_eq!(child, nice(), "threads it spawns inherit the value");
        })
        .join()
        .expect("lowered thread");
        assert_eq!(nice(), before, "the rest of the process keeps its priority");

        std::thread::spawn(|| {
            // SAFETY: plain integers; lowers this thread below the helper's value.
            #[allow(unsafe_code)]
            let lowered = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 15) };
            assert_eq!(lowered, 0);
            let lowest = nice();
            lower_current_thread_priority();
            assert_eq!(nice(), lowest, "an already lower priority is kept");
        })
        .join()
        .expect("lowest thread");
    }

    #[test]
    fn process_resident_memory_reports_nonzero() {
        let mib = process_resident_memory_mib();
        #[cfg(any(windows, target_os = "linux"))]
        assert!(mib > 0, "expected resident memory > 0 MiB, got {mib}");
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = mib;
    }

    #[test]
    fn total_physical_memory_reports_nonzero() {
        let bytes = total_physical_memory_bytes();
        #[cfg(any(windows, target_os = "linux"))]
        assert!(
            bytes >= 512 * 1024 * 1024,
            "expected host RAM >= 512 MiB, got {bytes}"
        );
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = bytes;
    }
}
