// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Platform-specific system interop helpers.

/// Attaches to the parent console on Windows when launched with CLI arguments.
///
/// Only applies to GUI-subsystem binaries (`windows_subsystem = "windows"`)
/// when stdout/stderr are not already redirected to a pipe or file.
/// Double-clicking the executable in Windows Explorer passes zero arguments,
/// so no console window is ever created or attached. On non-Windows hosts
/// this is a no-op.
#[allow(clippy::missing_const_for_fn)]
pub fn attach_parent_console_if_cli() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Console::{
            ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
        };

        if std::env::args_os().len() <= 1 {
            return;
        }
        // SAFETY: `GetStdHandle` and `AttachConsole` are standard Win32 FFI
        // functions taking plain integer constants with no pointer aliasing.
        #[allow(unsafe_code)]
        unsafe {
            let out = GetStdHandle(STD_OUTPUT_HANDLE);
            let err = GetStdHandle(STD_ERROR_HANDLE);
            let has_out = !out.is_null() && out != INVALID_HANDLE_VALUE;
            let has_err = !err.is_null() && err != INVALID_HANDLE_VALUE;
            if !has_out && !has_err {
                let _ = AttachConsole(ATTACH_PARENT_PROCESS);
            }
        }
    }
}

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

/// Environment variable name NVIDIA's Linux driver uses for the shader disk cache folder.
#[cfg(any(test, target_os = "linux"))]
const NVIDIA_SHADER_CACHE_PATH_ENV: &str = "__GL_SHADER_DISK_CACHE_PATH";

/// Settings of NVIDIA's shader disk cache that [`configure_nvidia_shader_cache_env`] makes the
/// default.
///
/// The driver keeps `~/.cache/nvidia/GLCache` below 1 GiB for all programs together and evicts
/// what does not fit without a word — and other desktop processes (Xorg, browsers) sharing that
/// directory still trigger the 1 GiB cleanup unless `SwitchEmu` isolates its own path. The shaders
/// of a single game can need more than that: with 4 GiB and no cleanup, Kirby Air Riders went
/// from 2.4 to 6.8 FPS, and its 95th percentile frame time from 2,608 to 304 ms.
#[cfg(any(test, target_os = "linux"))]
const NVIDIA_SHADER_CACHE_DEFAULTS: [(&str, &str); 2] = [
    // Bytes the cache may take (8 GiB).
    ("__GL_SHADER_DISK_CACHE_SIZE", "8589934592"),
    // Keeps the driver from evicting anything. Without this, it cleans up to its own limit.
    ("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1"),
];

/// Dedicated `SwitchEmu` shader disk cache directory for NVIDIA's Linux driver, derived from
/// `XDG_CACHE_HOME` (falling back to `$HOME/.cache`), or `None` if neither is set.
#[cfg(any(test, target_os = "linux"))]
fn default_nvidia_shader_cache_path(
    get_var: &impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    let base = get_var("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            get_var("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| std::path::PathBuf::from(home).join(".cache"))
        })?;
    Some(base.join("switchemu").join("nvidia_glcache"))
}

/// The NVIDIA shader cache environment variables that are not set according to `get_var`,
/// paired with their default values.
///
/// Each variable is only included when `get_var(name)` returns `None`, so even an empty user
/// override is preserved.
#[cfg(any(test, target_os = "linux"))]
fn missing_nvidia_shader_cache_defaults(
    get_var: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Vec<(&'static str, std::ffi::OsString)> {
    let mut missing: Vec<(&'static str, std::ffi::OsString)> = NVIDIA_SHADER_CACHE_DEFAULTS
        .into_iter()
        .filter(|(name, _)| get_var(name).is_none())
        .map(|(name, value)| (name, std::ffi::OsString::from(value)))
        .collect();
    if get_var(NVIDIA_SHADER_CACHE_PATH_ENV).is_none() {
        if let Some(dir) = default_nvidia_shader_cache_path(&get_var) {
            missing.push((NVIDIA_SHADER_CACHE_PATH_ENV, dir.into_os_string()));
        }
    }
    missing
}

/// Configure NVIDIA's Linux shader disk cache defaults (8 GiB, no cleanup, dedicated directory).
///
/// Isolating the cache path avoids sharing `~/.cache/nvidia/GLCache` with desktop processes that
/// trigger NVIDIA's 1 GiB cleanup. Does nothing on non-Linux systems.
///
/// Each variable is only set if the environment does not have it yet, not even with an empty
/// value, so whatever the user has configured stays as it is. Other drivers ignore them.
///
/// The driver reads them when it is loaded, and the environment must not change while other
/// threads may read it. Call this first thing in the process. Once there are other threads,
/// it leaves the environment alone and returns `false`.
#[must_use]
#[allow(clippy::missing_const_for_fn)] // Only `const` where it does nothing.
pub fn configure_nvidia_shader_cache_env() -> bool {
    #[cfg(target_os = "linux")]
    {
        let single_threaded =
            std::fs::read_dir("/proc/self/task").is_ok_and(|threads| threads.count() == 1);
        if single_threaded {
            // SAFETY: this is the only thread, and it does not start any meanwhile.
            #[allow(unsafe_code)]
            unsafe {
                set_nvidia_shader_cache_defaults();
            }
        }
        single_threaded
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// Set missing NVIDIA shader cache defaults and create the dedicated cache dir best-effort.
///
/// # Safety
///
/// No other thread may read or change the environment meanwhile, not even through a C
/// library.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
unsafe fn set_nvidia_shader_cache_defaults() {
    for (name, value) in missing_nvidia_shader_cache_defaults(|name| std::env::var_os(name)) {
        if name == NVIDIA_SHADER_CACHE_PATH_ENV {
            let _ = std::fs::create_dir_all(std::path::Path::new(&value));
        }
        // SAFETY: the caller guarantees that nothing else uses the environment.
        unsafe { std::env::set_var(name, value) };
    }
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

/// Nice value of background compile and cache workers on Linux: lowest CFS
/// share (~1.5% weight vs nice 0) when competing, all of an otherwise idle core.
#[cfg(target_os = "linux")]
const BACKGROUND_THREAD_NICE: i32 = 19;

/// Nice value for guest CPU host threads on constrained Linux hosts (`<= 8`
/// hardware threads): gives `GPU.MainThread`, `gal-render`, `run_coordinator`,
/// and `vsync-compositor` at nice 0 ~1.25x higher CFS weight and prompt wakeup
/// preemption without starving guest worker pools or requiring root privileges.
#[cfg(target_os = "linux")]
const GUEST_CORE_OVERSUBSCRIBED_NICE: i32 = 1;

/// Lower the calling thread's OS scheduling priority below normal.
///
/// Used by non-critical background workers (shader/pipeline compilation, Tier-1
/// JIT, cache checkpoints, texture workers) so they never steal CPU time from
/// guest execution cores or `gal-render`. Never raises the priority of a thread
/// that already runs lower, and cannot be undone without privileges, so call it
/// only from a dedicated thread.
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

/// Lower the calling background Tier-1 JIT compiler thread to OS idle priority.
///
/// On Linux, tries `SCHED_IDLE` via `sched_setscheduler` first so Tier-1 compiles
/// only run when no normal-priority guest core or GPU thread is runnable, falling
/// back to `nice +19` ([`lower_current_thread_priority`]) if rejected. On Windows,
/// lowers the thread to `THREAD_PRIORITY_LOWEST`; on macOS and other targets,
/// preserves [`lower_current_thread_priority`].
#[allow(clippy::missing_const_for_fn)]
pub fn lower_tier1_thread_priority() {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `pid == 0` targets only the calling thread, and `SCHED_IDLE`
        // requires `sched_priority == 0`. `zeroed` initializes any libc-private
        // padding fields portably across glibc and musl.
        #[allow(unsafe_code)]
        let ok = unsafe {
            let mut param: libc::sched_param = std::mem::zeroed();
            param.sched_priority = 0;
            libc::sched_setscheduler(0, libc::SCHED_IDLE, &raw const param) == 0
        };
        if !ok {
            lower_current_thread_priority();
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        const THREAD_PRIORITY_LOWEST: i32 = -2;
        lower_current_thread_priority();
        // SAFETY: `GetCurrentThread()` returns the pseudo-handle for the calling
        // thread, which is always valid for `SetThreadPriority`.
        #[allow(unsafe_code)]
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        lower_current_thread_priority();
    }
}

/// Set the calling guest CPU host thread's scheduling priority slightly below
/// host GPU/compositor threads on constrained hosts (`<= 8` hardware threads).
///
/// On such hosts the guest cores alone can keep every hardware thread busy, so
/// `GPU.MainThread`, `gal-render`, `run_coordinator`, and `vsync-compositor`,
/// which stay at normal priority, need to preempt them as soon as they wake up. On
/// Linux the calling thread is lowered to `nice +1` (~1.25x lower CFS weight)
/// without requiring root privileges, on Windows to `THREAD_PRIORITY_BELOW_NORMAL`.
/// Never raises a thread that already runs lower. No-op on hosts with more than 8
/// hardware threads and on other platforms.
#[allow(clippy::missing_const_for_fn)]
pub fn set_guest_core_priority() {
    #[cfg(any(target_os = "linux", windows))]
    {
        static CONSTRAINED_HOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let constrained = *CONSTRAINED_HOST.get_or_init(|| {
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get) <= 8
        });
        if constrained {
            lower_guest_core_priority();
        }
    }
}

/// Lower the calling thread to the priority of guest cores on constrained hosts
/// (see [`set_guest_core_priority`]), unless it already runs at it or below.
#[cfg(target_os = "linux")]
fn lower_guest_core_priority() {
    // SAFETY: both calls take plain integers and only read or change the
    // calling thread's own nice value. `getpriority` cannot fail for it.
    #[allow(unsafe_code)]
    unsafe {
        if libc::getpriority(libc::PRIO_PROCESS, 0) < GUEST_CORE_OVERSUBSCRIBED_NICE {
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, GUEST_CORE_OVERSUBSCRIBED_NICE);
        }
    }
}

/// Lower the calling thread to the priority of guest cores on constrained hosts
/// (see [`set_guest_core_priority`]), unless it already runs at it or below.
#[cfg(windows)]
fn lower_guest_core_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
    };
    // SAFETY: `GetCurrentThread()` returns the pseudo-handle for the calling
    // thread, which is always valid for both calls.
    #[allow(unsafe_code)]
    unsafe {
        // A failed query returns `i32::MAX`, which is no valid priority.
        let current = GetThreadPriority(GetCurrentThread());
        if (THREAD_PRIORITY_NORMAL..=THREAD_PRIORITY_TIME_CRITICAL).contains(&current) {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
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
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: [u32; 2],
            system_time: [u32; 2],
            policy: i32,
            suspend_count: i32,
        }
        const MACH_TASK_BASIC_INFO: u32 = 20;
        const KERN_SUCCESS: i32 = 0;
        #[allow(unsafe_code)]
        unsafe extern "C" {
            fn mach_task_self() -> u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut MachTaskBasicInfo,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        let mut info = MachTaskBasicInfo {
            virtual_size: 0,
            resident_size: 0,
            resident_size_max: 0,
            user_time: [0; 2],
            system_time: [0; 2],
            policy: 0,
            suspend_count: 0,
        };
        let mut count =
            u32::try_from(core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<u32>())
                .unwrap_or(0);
        #[allow(unsafe_code)]
        // SAFETY: `mach_task_self()` is the current task port and `info` has size `count` u32s.
        let kr = unsafe {
            task_info(
                mach_task_self(),
                MACH_TASK_BASIC_INFO,
                &raw mut info,
                &raw mut count,
            )
        };
        if kr == KERN_SUCCESS {
            return info.resident_size / (1024 * 1024);
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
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

/// Give memory that was freed, but that the allocator still holds on to, back
/// to the OS.
///
/// On GNU/Linux (`glibc`), calls `malloc_trim(0)` so freed heap pages (e.g.
/// after shader compilation or PPTC cache loading) are returned promptly. Other
/// allocators and platforms cannot do this, or do not need it, so this is a
/// no-op there.
#[allow(clippy::missing_const_for_fn)]
pub fn trim_process_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        #[allow(unsafe_code)]
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }

        // SAFETY: `malloc_trim(0)` may be called at any time and by any thread.
        // It only touches memory that is not allocated.
        #[allow(unsafe_code)]
        unsafe {
            let _ = malloc_trim(0);
        }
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
    #[cfg(target_os = "macos")]
    {
        let mib: [libc::c_int; 2] = [libc::CTL_HW, libc::HW_MEMSIZE];
        let mut mem_bytes: u64 = 0;
        let mut len = core::mem::size_of::<u64>();
        #[allow(unsafe_code)]
        // SAFETY: `mib` is a valid 2-element sysctl query writing into `mem_bytes` of size `len`.
        let rc = unsafe {
            libc::sysctl(
                mib.as_ptr().cast_mut(),
                2,
                (&raw mut mem_bytes).cast::<libc::c_void>(),
                &raw mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            return mem_bytes;
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

/// Returns the host system's currently available physical RAM in bytes
/// (`MemAvailable` from `/proc/meminfo` on Linux, `ullAvailPhys` from
/// `GlobalMemoryStatusEx` on Windows, or `0` if unavailable).
///
/// Unlike [`process_resident_memory_mib`], this accounts for memory consumed
/// by other processes, OS caches, `zram`, and unswappable GPU-driver pinned
/// DMA allocations that do not appear in process `VmRSS`.
#[must_use]
#[cfg_attr(
    not(any(windows, target_os = "linux")),
    allow(clippy::missing_const_for_fn)
)]
pub fn available_physical_memory_bytes() -> u64 {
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
            return status.ull_avail_phys;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:")
                    && let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    return kib.saturating_mul(1024);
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
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{
        HighResSleepTimer, TimerResolutionGuard, available_physical_memory_bytes,
        missing_nvidia_shader_cache_defaults, process_resident_memory_mib,
        total_physical_memory_bytes,
    };
    #[cfg(target_os = "linux")]
    use super::{NVIDIA_SHADER_CACHE_DEFAULTS, NVIDIA_SHADER_CACHE_PATH_ENV};

    #[test]
    fn nvidia_shader_cache_defaults_only_fill_gaps() {
        const SIZE: &str = "__GL_SHADER_DISK_CACHE_SIZE";
        const SKIP_CLEANUP: &str = "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP";
        const PATH: &str = "__GL_SHADER_DISK_CACHE_PATH";
        let missing = |env: &[(&str, &str)]| -> Vec<(&'static str, OsString)> {
            missing_nvidia_shader_cache_defaults(|name| {
                env.iter()
                    .find_map(|&(key, value)| (key == name).then(|| OsString::from(value)))
            })
        };
        let size = (SIZE, OsString::from("8589934592"));
        let skip_cleanup = (SKIP_CLEANUP, OsString::from("1"));
        let xdg_path = (
            PATH,
            PathBuf::from("/xdg_cache")
                .join("switchemu")
                .join("nvidia_glcache")
                .into_os_string(),
        );
        let home_path = (
            PATH,
            PathBuf::from("/home/tester")
                .join(".cache")
                .join("switchemu")
                .join("nvidia_glcache")
                .into_os_string(),
        );

        assert_eq!(
            missing(&[("XDG_CACHE_HOME", "/xdg_cache"), ("HOME", "/home/tester")]),
            vec![size.clone(), skip_cleanup.clone(), xdg_path.clone()]
        );
        assert_eq!(
            missing(&[("XDG_CACHE_HOME", ""), ("HOME", "/home/tester")]),
            vec![size.clone(), skip_cleanup.clone(), home_path.clone()]
        );
        assert_eq!(
            missing(&[("HOME", "/home/tester")]),
            vec![size.clone(), skip_cleanup.clone(), home_path]
        );
        assert_eq!(missing(&[]), vec![size.clone(), skip_cleanup.clone()]);
        assert_eq!(
            missing(&[("XDG_CACHE_HOME", "/xdg_cache"), (SIZE, "1000")]),
            vec![skip_cleanup.clone(), xdg_path.clone()]
        );
        assert_eq!(
            missing(&[("XDG_CACHE_HOME", "/xdg_cache"), (SKIP_CLEANUP, "0")]),
            vec![size.clone(), xdg_path.clone()]
        );
        assert_eq!(
            missing(&[("XDG_CACHE_HOME", "/xdg_cache"), (PATH, "/custom/glcache")]),
            vec![size.clone(), skip_cleanup.clone()]
        );
        assert_eq!(
            missing(&[("XDG_CACHE_HOME", "/xdg_cache"), (PATH, "")]),
            vec![size, skip_cleanup]
        );
        assert_eq!(
            missing(&[
                ("XDG_CACHE_HOME", "/xdg_cache"),
                (SIZE, "1000"),
                (SKIP_CLEANUP, "0"),
                (PATH, "/custom/glcache"),
            ]),
            Vec::new()
        );
    }

    /// Runs in a process of its own for the test below, because the environment is shared by
    /// all tests of this one.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "helper process of nvidia_shader_cache_env_is_populated_or_preserved"]
    fn nvidia_shader_cache_env_helper() {
        // SAFETY: the only other thread of this process waits for the test to end.
        #[allow(unsafe_code)]
        unsafe {
            super::set_nvidia_shader_cache_defaults();
        }
        for name in NVIDIA_SHADER_CACHE_DEFAULTS
            .into_iter()
            .map(|(name, _)| name)
            .chain([NVIDIA_SHADER_CACHE_PATH_ENV])
        {
            println!("<{name}={}>", std::env::var(name).expect("set"));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nvidia_shader_cache_env_is_populated_or_preserved() {
        let temp_cache = std::env::temp_dir().join(format!(
            "switchemu_nvidia_glcache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_cache);
        let expected_dir = temp_cache.join("switchemu").join("nvidia_glcache");
        let expected_path = expected_dir.to_string_lossy().into_owned();
        let vars = [
            NVIDIA_SHADER_CACHE_DEFAULTS[0].0,
            NVIDIA_SHADER_CACHE_DEFAULTS[1].0,
            NVIDIA_SHADER_CACHE_PATH_ENV,
        ];
        let environment_after = |before: [Option<&str>; 3]| -> [String; 3] {
            let mut helper =
                std::process::Command::new(std::env::current_exe().expect("test binary"));
            helper.args(["--ignored", "--nocapture", "--exact"]);
            helper.arg("system_interop::tests::nvidia_shader_cache_env_helper");
            helper.env("XDG_CACHE_HOME", &temp_cache);
            for (name, value) in vars.into_iter().zip(before) {
                match value {
                    Some(value) => helper.env(name, value),
                    None => helper.env_remove(name),
                };
            }
            let output = helper.output().expect("helper runs");
            assert!(output.status.success(), "{output:?}");
            let output = String::from_utf8(output.stdout).expect("UTF-8");
            vars.map(|name| {
                let value = output.split(&format!("<{name}=")).nth(1);
                let value = value.and_then(|rest| rest.split('>').next());
                value.expect("printed").to_owned()
            })
        };
        assert_eq!(
            environment_after([None, None, None]),
            ["8589934592", "1", expected_path.as_str()]
        );
        assert!(
            expected_dir.is_dir(),
            "dedicated NVIDIA cache directory should be created"
        );
        assert_eq!(
            environment_after([Some("1000"), Some("0"), Some("/custom/glcache")]),
            ["1000", "0", "/custom/glcache"]
        );
        assert_eq!(
            environment_after([Some("1000"), None, None]),
            ["1000", "1", expected_path.as_str()]
        );
        assert_eq!(
            environment_after([None, Some(""), Some("")]),
            ["8589934592", "", ""]
        );
        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    /// Changing the environment would be undefined behavior then.
    #[cfg(target_os = "linux")]
    #[test]
    fn nvidia_shader_cache_env_is_left_alone_once_there_are_threads() {
        let vars = [
            NVIDIA_SHADER_CACHE_DEFAULTS[0].0,
            NVIDIA_SHADER_CACHE_DEFAULTS[1].0,
            NVIDIA_SHADER_CACHE_PATH_ENV,
        ];
        let read = || vars.map(std::env::var_os);
        let before = read();
        let configured = std::thread::spawn(super::configure_nvidia_shader_cache_env).join();
        assert!(!configured.expect("no panic"));
        assert_eq!(read(), before);
    }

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
            super::lower_tier1_thread_priority();
            // SAFETY: `pid == 0` queries only the calling thread's scheduling policy.
            #[allow(unsafe_code)]
            let policy = unsafe { libc::sched_getscheduler(0) };
            assert!(
                policy == libc::SCHED_IDLE || nice() >= BACKGROUND_THREAD_NICE,
                "expected SCHED_IDLE or nice >= {BACKGROUND_THREAD_NICE}, got policy={policy} nice={}",
                nice()
            );
        })
        .join()
        .expect("tier1 idle thread");

        std::thread::spawn(|| {
            // SAFETY: plain integers; lowers this thread to at least the helper's value.
            #[allow(unsafe_code)]
            let lowered =
                unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, BACKGROUND_THREAD_NICE) };
            assert_eq!(lowered, 0);
            let lowest = nice();
            lower_current_thread_priority();
            assert_eq!(nice(), lowest, "an already lower priority is kept");
        })
        .join()
        .expect("lowest thread");
    }

    /// Guest cores step below normal once, never raise a thread that already runs
    /// lower, and leave the rest of the process alone.
    #[cfg(windows)]
    #[test]
    fn guest_core_priority_lowers_only_the_calling_thread() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
        };

        #[allow(unsafe_code)]
        fn priority() -> i32 {
            // SAFETY: reads the calling thread's own priority through its pseudo-handle.
            unsafe { GetThreadPriority(GetCurrentThread()) }
        }

        let before = priority();
        for (initial, expected) in [
            (THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_BELOW_NORMAL),
            (THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL),
            (THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_BELOW_NORMAL),
            (THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_LOWEST),
        ] {
            std::thread::spawn(move || {
                // SAFETY: changes only the calling thread, through its pseudo-handle.
                #[allow(unsafe_code)]
                let set = unsafe { SetThreadPriority(GetCurrentThread(), initial) };
                assert_ne!(set, 0);
                super::lower_guest_core_priority();
                assert_eq!(priority(), expected, "starting from {initial}");
            })
            .join()
            .expect("guest core thread");
        }
        assert_eq!(
            priority(),
            before,
            "the rest of the process keeps its priority"
        );

        std::thread::spawn(|| {
            let constrained =
                std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get) <= 8;
            let before = priority();
            super::set_guest_core_priority();
            let expected = if constrained {
                before.min(THREAD_PRIORITY_BELOW_NORMAL)
            } else {
                before
            };
            assert_eq!(priority(), expected, "constrained host: {constrained}");
        })
        .join()
        .expect("guest core thread");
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

    #[test]
    fn available_physical_memory_reports_within_total() {
        let total = total_physical_memory_bytes();
        let avail = available_physical_memory_bytes();
        #[cfg(any(windows, target_os = "linux"))]
        {
            assert!(avail > 0, "expected available host RAM > 0, got {avail}");
            assert!(
                avail <= total,
                "expected available RAM ({avail}) <= total RAM ({total})"
            );
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = (total, avail);
    }

    #[test]
    fn trim_process_heap_is_callable() {
        super::trim_process_heap();
    }
}
