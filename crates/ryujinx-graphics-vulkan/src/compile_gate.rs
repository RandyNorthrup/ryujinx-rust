// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! How many pipelines small CPUs compile in the background at once, and other hosts whose
//! driver compiles slowly.
//!
//! All prewarmers share one [`CompileGate`]. Normally it lets a single worker compile, so
//! that the rest of the CPU stays free for the game. Up to [`MAX_TURNS`] get their turn
//! while the host has hardware threads and RAM to spare, e.g. in menus: a game with
//! thousands of missing pipelines otherwise takes many sessions to warm up.
//!
//! What a prewarmer puts off at startup only needs RAM, not spare hardware threads, which
//! a small CPU rarely has while a game runs. Its workers have a low priority, and take a
//! break between two pipelines while the CPU is busy.
//!
//! Nothing that can wait is compiled while the host is short of RAM or this process takes
//! too much of it. A driver's compiler keeps what it allocated for later compiles, so
//! thousands of them in a row could otherwise push the game into swap.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};

/// Most background workers that compile at once.
pub const MAX_TURNS: usize = 4;

/// Hardware threads that have to be idle or used by the background workers themselves for
/// a second worker.
const MIN_SPARE_THREADS: f64 = 2.0;

/// Like [`MIN_SPARE_THREADS`], for up to [`MAX_TURNS`] workers.
const MIN_SPARE_THREADS_FOR_ALL: f64 = 3.0;

/// Like [`MIN_SPARE_THREADS`], for a second, third, and fourth worker to go on once several
/// run: one for each, and some headroom for the game. They count as spare themselves, so
/// they would never make way for the game otherwise.
const MIN_SPARE_THREADS_TO_GO_ON: [f64; MAX_TURNS - 1] = [2.5, 3.5, 4.5];

/// Hardware threads that have to be idle or used by the background workers themselves for
/// a worker to compile without breaks: its own, and some headroom for the game.
const MIN_UNPAUSED_THREADS: f64 = 1.5;

/// RAM that has to be available for more than one worker. The driver's compiler can take
/// several hundred MiB for a large shader.
const MIN_AVAILABLE_KIB: u64 = 2_560 * 1024;

/// RAM that has to stay available while a single worker compiles what can wait.
const MIN_LEFTOVER_KIB: u64 = 1_536 * 1024;

/// RAM that has to be available before that worker starts, or goes on after there was less
/// than [`MIN_LEFTOVER_KIB`]. What a few compiles take must not stop it again at once.
const RESUME_LEFTOVER_KIB: u64 = 2_048 * 1024;

/// Largest part of the host's RAM, as one in this many, that this process may take for
/// itself before all workers but one stay away. That is the same share as in
/// [`bg_compile_rss_limit_kib`].
const MAX_PRIVATE_SHARE: u64 = 2;

/// Hosts with up to this much RAM are short of it. That includes all with nominally
/// 16 GiB, no matter how much of it the firmware keeps to itself.
const SMALL_HOST_RAM_KIB: u64 = 18 * 1024 * 1024;

/// Bounds of [`bg_compile_rss_limit_kib`]. Large games take more than 5 GiB, which must not
/// keep a host with nominally 16 GiB from ever compiling their pipelines.
const MIN_RSS_LIMIT_KIB: u64 = 4_096 * 1024;
const MAX_RSS_LIMIT_KIB: u64 = 8_192 * 1024;

/// Shortest time between two attempts to get out of a shortage of RAM with
/// [`trim_process_heap`].
const TRIM_INTERVAL: Duration = Duration::from_secs(2);

/// Longest time between two such attempts. It doubles up to this while the shortage lasts:
/// what one attempt could not give back, the next one a moment later cannot either, and
/// each holds up all threads that allocate meanwhile.
const MAX_TRIM_INTERVAL: Duration = Duration::from_secs(64);

/// Background compiles after which the heap is trimmed.
const COMPILES_PER_TRIM: u32 = 16;

/// Break between two pipelines that can wait, while the CPU is busy.
/// Workers wait for as long as it takes while the render thread compiles, so this only
/// has to let other threads in.
const LEFTOVER_PAUSE: Duration = Duration::from_millis(2);

/// CPUs with up to this many hardware threads are small.
pub const SMALL_CPU_THREADS: usize = 6;

/// How long the load of the host is measured for before it is looked at again.
const LOAD_INTERVAL: Duration = Duration::from_secs(1);

/// What the host had to spare during a measurement.
#[derive(Clone, Copy, Default)]
struct HostLoad {
    /// Hardware threads that were idle or used by the background workers, if known.
    spare_threads: Option<f64>,
    /// See [`available_memory_kib`].
    available_kib: Option<u64>,
    /// See [`process_rss_kib`].
    rss_kib: Option<u64>,
    /// See [`total_host_ram_kib`].
    total_kib: Option<u64>,
}

impl HostLoad {
    fn has_spare_threads(self, threads: f64) -> bool {
        self.spare_threads.is_some_and(|spare| spare >= threads)
    }

    /// Whether more than one worker may compile.
    fn has_room(self) -> bool {
        self.has_spare_threads(MIN_SPARE_THREADS)
            && !is_process_large(self.rss_kib, self.total_kib)
            && self
                .available_kib
                .is_some_and(|kib| kib >= MIN_AVAILABLE_KIB)
    }

    /// Whether enough RAM is available for what can wait, given whether there `was` when
    /// the load was measured before. Always if that is not known on this OS.
    fn has_available_ram(self, was: bool) -> bool {
        let needed = if was {
            MIN_LEFTOVER_KIB
        } else {
            RESUME_LEFTOVER_KIB
        };
        self.available_kib.is_none_or(|kib| kib >= needed)
    }

    /// Whether this process takes less RAM than it may while something is compiled that
    /// can wait. Always if that is not known on this OS.
    fn is_below_rss_limit(self) -> bool {
        let limit = bg_compile_rss_limit_kib(self.total_kib);
        self.rss_kib.is_none_or(|kib| kib < limit)
    }

    /// See [`CompileGate::leftover_pause`].
    fn leftover_pause(self) -> Duration {
        if self.has_spare_threads(MIN_UNPAUSED_THREADS) {
            Duration::ZERO
        } else {
            LEFTOVER_PAUSE
        }
    }
}

/// The load of the host when it was last measured.
#[derive(Clone, Copy, Default)]
struct Load {
    measured: Option<Instant>,
    host: HostLoad,
    /// See [`HostLoad::has_available_ram`].
    has_available_ram: bool,
    /// Most workers that compiled at once during the measurement.
    running: u32,
}

impl Load {
    fn update(&mut self, host: HostLoad, running: u32) {
        self.host = host;
        self.running = running;
        self.has_available_ram = host.has_available_ram(self.has_available_ram);
        self.measured = Some(Instant::now());
    }

    /// See [`CompileGate::has_bg_ram_room`].
    fn has_bg_ram_room(self) -> bool {
        self.has_available_ram && self.host.is_below_rss_limit()
    }

    /// Number of workers that may compile at once, however small the CPU is.
    fn turns(self) -> usize {
        if !self.host.has_room() || !self.has_bg_ram_room() {
            return 1;
        }
        let most = if self.host.has_spare_threads(MIN_SPARE_THREADS_FOR_ALL) {
            MAX_TURNS
        } else {
            2
        };
        if self.running < 2 {
            return most;
        }
        let others = MIN_SPARE_THREADS_TO_GO_ON
            .iter()
            .filter(|&&threads| self.host.has_spare_threads(threads))
            .count();
        most.min(1 + others)
    }
}

/// When the heap was trimmed because RAM was short.
#[derive(Default)]
struct HeapTrims {
    last: Option<Instant>,
    /// How long after `last` the next one is due.
    interval: Duration,
}

impl HeapTrims {
    /// Whether the heap should be trimmed `now` that RAM is short. The caller has to do it
    /// then.
    fn is_due(&mut self, now: Instant) -> bool {
        if self
            .last
            .is_some_and(|last| now.saturating_duration_since(last) < self.interval)
        {
            return false;
        }
        self.last = Some(now);
        self.interval = (self.interval * 2).clamp(TRIM_INTERVAL, MAX_TRIM_INTERVAL);
        true
    }

    /// Note that there is enough RAM, so the next shortage is a new one.
    const fn end_shortage(&mut self) {
        self.interval = TRIM_INTERVAL;
    }
}

/// Lets one background worker compile at a time, or more while the host has room.
pub struct CompileGate {
    /// All but the first are only handed out while there is room.
    turns: [Mutex<()>; MAX_TURNS],
    /// How many of `turns` are handed out at most, no matter how much room there is.
    max_turns: usize,
    /// Most workers that compiled at once since the last measurement. Asking how many do
    /// right now would miss the one that asks, which is between two jobs.
    peak: AtomicU32,
    load: Mutex<Load>,
    trims: Mutex<HeapTrims>,
    interval: Duration,
    /// What the host had to spare since the last call, given how many workers compiled
    /// meanwhile.
    measure: Box<dyn Fn(u32) -> HostLoad + Send + Sync>,
    /// See [`Self::limits_storms`].
    limits_storms: bool,
    /// See [`Self::is_small_cpu`].
    is_small_cpu: bool,
}

impl CompileGate {
    /// A gate that opens for more workers depending on the load of the host. Beyond the
    /// first, they leave two hardware threads to the game.
    pub fn new() -> Self {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Self {
            max_turns: threads.saturating_sub(2).clamp(1, MAX_TURNS),
            ..Self::with_measure(threads <= SMALL_CPU_THREADS, LOAD_INTERVAL, load_meter())
        }
    }

    /// Like [`Self::new`], for a driver whose compiler needs so much time and RAM that
    /// more than two workers are too many even while the game waits for them.
    pub fn for_slow_compiler() -> Self {
        let gate = Self::new();
        Self {
            limits_storms: true,
            max_turns: gate.max_turns.min(2),
            ..gate
        }
    }

    /// Whether at most two workers may compile what the game is waiting for. They do not
    /// need a turn for that.
    pub const fn limits_storms(&self) -> bool {
        self.limits_storms
    }

    /// Whether the CPU has so few hardware threads that a long queue of background work
    /// gets in the way of the game. A slow driver alone does not make a CPU small.
    pub const fn is_small_cpu(&self) -> bool {
        self.is_small_cpu
    }

    fn with_measure(
        is_small_cpu: bool,
        interval: Duration,
        measure: impl Fn(u32) -> HostLoad + Send + Sync + 'static,
    ) -> Self {
        Self {
            turns: std::array::from_fn(|_| Mutex::new(())),
            max_turns: MAX_TURNS,
            peak: AtomicU32::new(0),
            load: Mutex::default(),
            trims: Mutex::default(),
            interval,
            measure: Box::new(measure),
            limits_storms: false,
            is_small_cpu,
        }
    }

    /// A gate of a small CPU that opens for a second worker while `has_room` returns
    /// `true`. There is always enough RAM for a single one.
    #[cfg(test)]
    pub fn with_room(has_room: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self::with_measure(true, Duration::ZERO, move |_| {
            let (spare_threads, available_kib) = if has_room() {
                (MIN_SPARE_THREADS, MIN_AVAILABLE_KIB)
            } else {
                (0.0, RESUME_LEFTOVER_KIB)
            };
            HostLoad {
                spare_threads: Some(spare_threads),
                available_kib: Some(available_kib),
                ..HostLoad::default()
            }
        })
    }

    /// A gate of a busy CPU that only has the RAM for what can wait while `has_memory`
    /// returns `true`.
    #[cfg(test)]
    pub fn with_memory(
        is_small_cpu: bool,
        has_memory: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Self {
        Self::with_measure(is_small_cpu, Duration::ZERO, move |_| HostLoad {
            spare_threads: Some(0.0),
            available_kib: Some(if has_memory() {
                RESUME_LEFTOVER_KIB
            } else {
                MIN_LEFTOVER_KIB - 1
            }),
            ..HostLoad::default()
        })
    }

    /// Whether the host has room for a second worker.
    #[cfg(test)]
    pub fn has_room(&self) -> bool {
        self.load().host.has_room()
    }

    /// Number of workers that may compile what can wait right now, which is only one with
    /// `single` set. Goes back to one, a worker at a time, once the game needs the CPU, and
    /// at once if RAM gets short.
    pub fn target_workers(&self, single: bool) -> usize {
        if single {
            1
        } else {
            self.load().turns().min(self.max_turns)
        }
    }

    /// Whether a single worker may compile what can wait. That only takes RAM: waiting for
    /// spare hardware threads would put it off until the game is closed.
    ///
    /// This is [`Self::has_bg_ram_room`] for threads that the game waits for, which must
    /// not spend time on the heap.
    pub fn has_leftover_room(&self) -> bool {
        self.load().has_bg_ram_room()
    }

    /// Whether a background worker may compile anything that the game is not waiting for:
    /// the host has RAM available, and this process takes less than
    /// [`bg_compile_rss_limit_kib`]. What is not known on this OS does not count.
    ///
    /// Once less than 1.5 GiB are available, this takes 2 GiB to become `true` again.
    ///
    /// If not, this gives unused memory back to the OS now and then, so that the shortage
    /// can end while all workers wait.
    pub fn has_bg_ram_room(&self) -> bool {
        let has_room = self.load().has_bg_ram_room();
        if has_room {
            self.trims.lock().end_shortage();
        } else {
            let is_due = self.trims.lock().is_due(Instant::now());
            if is_due {
                trim_process_heap();
            }
        }
        has_room
    }

    /// How long a worker should leave the CPU alone between two pipelines that can wait.
    pub fn leftover_pause(&self) -> Duration {
        self.load().host.leftover_pause()
    }

    /// The load of the host, measured again if the last time was long ago.
    fn load(&self) -> Load {
        let mut load = self.load.lock();
        if load
            .measured
            .is_none_or(|measured| measured.elapsed() >= self.interval)
        {
            let running = self.running();
            let running = self.peak.swap(running, Ordering::Relaxed).max(running);
            load.update((self.measure)(running), running);
        }
        *load
    }

    /// Number of workers that are compiling.
    fn running(&self) -> u32 {
        self.turns
            .iter()
            .map(|turn| u32::from(turn.is_locked()))
            .sum()
    }

    /// Wait up to `timeout` for a turn, which lasts until the guard is dropped. With
    /// `single` set, this only takes the turn of the first worker.
    pub fn try_turn(&self, timeout: Duration, single: bool) -> Option<MutexGuard<'_, ()>> {
        let [first, others @ ..] = &self.turns;
        let turn = first
            .try_lock()
            .or_else(|| {
                let target = self.target_workers(single);
                // Some may still have a turn from when there was more room.
                if self.running() as usize >= target {
                    return None;
                }
                others.iter().take(target - 1).find_map(Mutex::try_lock)
            })
            .or_else(|| first.try_lock_for(timeout))?;
        self.peak.fetch_max(self.running(), Ordering::Relaxed);
        Some(turn)
    }

    /// Whether any worker is compiling.
    #[cfg(test)]
    pub fn is_locked(&self) -> bool {
        self.running() > 0
    }

    /// Take the turn of the first worker, however long that takes.
    #[cfg(test)]
    pub fn lock(&self) -> MutexGuard<'_, ()> {
        self.turns[0].lock()
    }
}

/// RAM in KiB that the host can still hand out without swapping, if known.
#[allow(clippy::missing_const_for_fn)]
pub fn available_memory_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_mem_available(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(target_os = "windows")]
    {
        memory_status().map(|status| status.ullAvailPhys / 1024)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// RAM in KiB that the host has in total, if known.
#[allow(clippy::missing_const_for_fn)]
pub fn total_host_ram_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_mem_total(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(target_os = "windows")]
    {
        memory_status().map(|status| status.ullTotalPhys / 1024)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Whether a host with this much RAM is short of it. One whose RAM is not known is not.
pub const fn is_small_host_ram(total_ram_kib: Option<u64>) -> bool {
    matches!(total_ram_kib, Some(total) if total <= SMALL_HOST_RAM_KIB)
}

/// Memory of this process in KiB, see [`process_rss_kib`], from which on nothing is
/// compiled that can wait: half of the RAM of the host, but 4 GiB at least and 8 GiB at
/// most.
pub fn bg_compile_rss_limit_kib(total_ram_kib: Option<u64>) -> u64 {
    total_ram_kib.map_or(MAX_RSS_LIMIT_KIB, |total| {
        (total / 2).clamp(MIN_RSS_LIMIT_KIB, MAX_RSS_LIMIT_KIB)
    })
}

/// RAM in KiB that this process takes right now, if known.
///
/// On Linux this prefers `RssAnon + VmSwap` from `/proc/self/status` so `MAP_SHARED`
/// guest DRAM is excluded while private heap pushed into zram/swap still counts, falling
/// back to `resident - shared` from `/proc/self/statm`.
///
/// On Windows this is the private working set, or `PrivateUsage` if Windows is too old to
/// tell. Guest DRAM is a section and does not count, unlike in the whole working set.
#[allow(clippy::missing_const_for_fn)]
pub fn process_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        const SC_PAGESIZE: std::ffi::c_int = 30;
        unsafe extern "C" {
            fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
        }

        if let Some(private) = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| parse_private_memory(&status))
        {
            return Some(private);
        }

        let pages = parse_resident_pages(&std::fs::read_to_string("/proc/self/statm").ok()?)?;
        // SAFETY: takes a plain integer, and may be called at any time.
        let page_size = u64::try_from(unsafe { sysconf(SC_PAGESIZE) })
            .ok()
            .filter(|&size| size > 0)
            .unwrap_or(4096);
        Some(pages.saturating_mul(page_size) / 1024)
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }

        let bytes = private_memory_bytes(|counters| {
            let size = counters.cb;
            // SAFETY: the pseudo-handle of this process is always valid, and `counters` is
            // writable and at least as large as `size` says.
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), counters, size) != 0 }
        });
        bytes.map(|bytes| bytes as u64 / 1024)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// `PROCESS_MEMORY_COUNTERS_EX2`. What `PROCESS_MEMORY_COUNTERS_EX` has ends with
/// `private_usage`.
#[cfg(any(test, target_os = "windows"))]
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    /// Size of what Windows shall fill in.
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
    private_usage: usize,
    private_working_set_size: usize,
    shared_commit_usage: u64,
}

/// `PrivateWorkingSetSize` of a process: the RAM that it uses for itself alone. `query`
/// fills in the counters and returns whether that succeeded.
///
/// Older versions of Windows and Wine only know `PrivateUsage`, the memory committed for
/// the process alone. That also has what was paged out or never used, like most of what a
/// Vulkan driver reserves.
#[cfg(any(test, target_os = "windows"))]
fn private_memory_bytes(query: impl Fn(&mut ProcessMemoryCounters) -> bool) -> Option<usize> {
    let sizes = [
        std::mem::size_of::<ProcessMemoryCounters>(),
        std::mem::offset_of!(ProcessMemoryCounters, private_working_set_size),
    ];
    sizes.into_iter().find_map(|size| {
        let mut counters = ProcessMemoryCounters {
            cb: u32::try_from(size).ok()?,
            ..ProcessMemoryCounters::default()
        };
        query(&mut counters).then_some(match counters.private_working_set_size {
            0 => counters.private_usage,
            bytes => bytes,
        })
    })
}

/// Give memory that was freed, but that the allocator still holds on to, back to the OS.
///
/// The threads of a driver's compiler each leave such memory behind with glibc. Other
/// allocators cannot do this, or do not need it.
#[allow(clippy::missing_const_for_fn)]
pub fn trim_process_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }

        // SAFETY: may be called at any time and by any thread. It only touches memory that
        // is not allocated.
        unsafe { malloc_trim(0) };
    }
}

/// Count a background compile that has just finished, and trim the heap after every
/// [`COMPILES_PER_TRIM`]th one.
pub fn trim_heap_after_compile() {
    static COMPILES: AtomicU32 = AtomicU32::new(0);

    if COMPILES.fetch_add(1, Ordering::Relaxed) % COMPILES_PER_TRIM == COMPILES_PER_TRIM - 1 {
        trim_process_heap();
    }
}

/// What Windows says about the RAM of the host.
#[cfg(target_os = "windows")]
fn memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()).ok()?,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `status` is writable, and `dwLength` is its size as required.
    let succeeded = unsafe { GlobalMemoryStatusEx(&raw mut status) } != 0;
    succeeded.then_some(status)
}

/// The `MemAvailable` line of `/proc/meminfo`, in KiB.
#[cfg(any(test, target_os = "linux"))]
fn parse_mem_available(meminfo: &str) -> Option<u64> {
    parse_meminfo(meminfo, "MemAvailable:")
}

/// The `MemTotal` line of `/proc/meminfo`, in KiB.
#[cfg(any(test, target_os = "linux"))]
fn parse_mem_total(meminfo: &str) -> Option<u64> {
    parse_meminfo(meminfo, "MemTotal:")
}

/// Swap space in use according to `/proc/meminfo`, in KiB.
#[cfg(any(test, target_os = "linux"))]
fn parse_swap_used(meminfo: &str) -> Option<u64> {
    parse_meminfo(meminfo, "SwapTotal:")?.checked_sub(parse_meminfo(meminfo, "SwapFree:")?)
}

/// Swap space currently in use on the host in KiB, if known.
#[allow(clippy::missing_const_for_fn)]
fn swap_used_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_swap_used(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// What would be available if nothing had been swapped out since `swap_used_before`.
/// With zram on Linux, `MemAvailable` grows while the game is pushed into swap.
fn available_without_swapping(
    available_kib: Option<u64>,
    swap_used_now: Option<u64>,
    swap_used_before: Option<u64>,
) -> Option<u64> {
    let swapped = swap_used_now
        .zip(swap_used_before)
        .map_or(0, |(now, before)| now.saturating_sub(before));
    available_kib.map(|kib| kib.saturating_sub(swapped))
}

/// Memory in KiB that only this process uses according to `/proc/self/status`, be it in RAM
/// or swapped out. Leaves out the RAM of the guest (`RssShmem`), which is shared memory.
#[cfg(any(test, target_os = "linux"))]
fn parse_private_memory(status: &str) -> Option<u64> {
    Some(parse_meminfo(status, "RssAnon:")? + parse_meminfo(status, "VmSwap:").unwrap_or(0))
}

/// Whether a process with `private_kib` for itself has more than its share of `total_kib`
/// of RAM. Not if either is unknown.
const fn is_process_large(private_kib: Option<u64>, total_kib: Option<u64>) -> bool {
    match (private_kib, total_kib) {
        (Some(kib), Some(total)) => total != 0 && kib > total / MAX_PRIVATE_SHARE,
        _ => false,
    }
}

/// The number in the line of `/proc/meminfo` that starts with `name`.
#[cfg(any(test, target_os = "linux"))]
fn parse_meminfo(meminfo: &str, name: &str) -> Option<u64> {
    let line = meminfo.lines().find_map(|line| line.strip_prefix(name))?;
    line.split_whitespace().next()?.parse().ok()
}

/// Private resident pages in `/proc/self/statm` (`resident - shared`), excluding
/// `MAP_SHARED` guest DRAM so the background compile ceiling tracks Rust heap,
/// shader caches, and driver compiler arenas rather than guest memory.
#[cfg(any(test, target_os = "linux"))]
fn parse_resident_pages(statm: &str) -> Option<u64> {
    let mut fields = statm.split_whitespace();
    let _size = fields.next()?;
    let resident: u64 = fields.next()?.parse().ok()?;
    let shared: u64 = fields.next().and_then(|f| f.parse().ok()).unwrap_or(0);
    Some(resident.saturating_sub(shared))
}

/// Idle and total ticks of all CPUs since boot, from the first line of `/proc/stat`.
#[cfg(any(test, target_os = "linux"))]
fn parse_cpu_ticks(stat: &str) -> Option<(u64, u64)> {
    let line = stat.lines().find_map(|line| line.strip_prefix("cpu "))?;
    // user nice system idle iowait irq softirq steal; guest time is part of user.
    let ticks: Vec<u64> = line
        .split_whitespace()
        .take(8)
        .map_while(|field| field.parse().ok())
        .collect();
    let idle = ticks.get(3)? + ticks.get(4)?;
    Some((idle, ticks.iter().sum()))
}

/// The value of a Windows `FILETIME`, in units of 100 ns.
#[cfg(any(test, target_os = "windows"))]
fn file_time(low: u32, high: u32) -> u64 {
    (u64::from(high) << 32) | u64::from(low)
}

/// Idle and total time of all CPUs from what `GetSystemTimes` returns, which counts the
/// idle time as kernel time too.
#[cfg(any(test, target_os = "windows"))]
const fn cpu_times(idle: u64, kernel: u64, user: u64) -> (u64, u64) {
    (idle, kernel + user)
}

/// Idle and total time of all CPUs since boot, if known. Only its growth has a meaning.
#[allow(clippy::missing_const_for_fn)]
fn cpu_ticks() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        parse_cpu_ticks(&std::fs::read_to_string("/proc/stat").ok()?)
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::GetSystemTimes;

        const ZERO: FILETIME = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut idle, mut kernel, mut user) = (ZERO, ZERO, ZERO);
        // SAFETY: all three are writable.
        let succeeded =
            unsafe { GetSystemTimes(&raw mut idle, &raw mut kernel, &raw mut user) } != 0;
        let [idle, kernel, user] =
            [idle, kernel, user].map(|time| file_time(time.dwLowDateTime, time.dwHighDateTime));
        succeeded.then(|| cpu_times(idle, kernel, user))
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// How many of `threads` hardware threads were idle or used by the `running` background
/// workers, if the CPU was idle for `idle` out of `total` ticks meanwhile. `None` if no
/// time has passed.
#[allow(clippy::cast_precision_loss)]
fn spare_threads(idle: u64, total: u64, threads: usize, running: u32) -> Option<f64> {
    if total == 0 {
        return None;
    }
    let idle_threads = idle as f64 / total as f64 * threads as f64;
    Some(idle_threads + f64::from(running))
}

/// Measures what the host had to spare since the last call. The spare hardware threads are
/// not known yet at the first call.
fn load_meter() -> impl Fn(u32) -> HostLoad + Send + Sync {
    let last: Mutex<Option<(u64, u64)>> = Mutex::new(None);
    let total_kib = total_host_ram_kib();
    let swap_used_before = swap_used_kib();
    move |running| {
        let ticks = cpu_ticks();
        let before = std::mem::replace(&mut *last.lock(), ticks);
        let spare_threads =
            ticks
                .zip(before)
                .and_then(|((idle, total), (idle_before, total_before))| {
                    spare_threads(
                        idle.saturating_sub(idle_before),
                        total.saturating_sub(total_before),
                        std::thread::available_parallelism().map_or(1, usize::from),
                        running,
                    )
                });
        HostLoad {
            spare_threads,
            available_kib: available_without_swapping(
                available_memory_kib(),
                swap_used_kib(),
                swap_used_before,
            ),
            rss_kib: process_rss_kib(),
            total_kib,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    use parking_lot::Mutex;

    use super::{
        CompileGate, HeapTrims, HostLoad, LEFTOVER_PAUSE, MAX_PRIVATE_SHARE, MAX_TRIM_INTERVAL,
        MIN_AVAILABLE_KIB, MIN_LEFTOVER_KIB, MIN_SPARE_THREADS, ProcessMemoryCounters,
        RESUME_LEFTOVER_KIB, SMALL_CPU_THREADS, TRIM_INTERVAL, available_without_swapping,
        bg_compile_rss_limit_kib, cpu_times, file_time, is_process_large, is_small_host_ram,
        parse_cpu_ticks, parse_mem_available, parse_mem_total, parse_private_memory,
        parse_resident_pages, parse_swap_used, private_memory_bytes, spare_threads,
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    use super::{available_memory_kib, process_rss_kib, total_host_ram_kib};

    const MOMENT: Duration = Duration::from_millis(1);

    const GIB_IN_KIB: u64 = 1024 * 1024;

    /// A host with room for a second worker.
    const IDLE_HOST: HostLoad = HostLoad {
        spare_threads: Some(MIN_SPARE_THREADS),
        available_kib: Some(MIN_AVAILABLE_KIB),
        rss_kib: Some(GIB_IN_KIB),
        total_kib: Some(16 * GIB_IN_KIB),
    };

    #[test]
    fn a_second_worker_gets_a_turn_only_while_there_is_room() {
        let room = Arc::new(AtomicBool::new(false));
        let gate = {
            let room = Arc::clone(&room);
            CompileGate::with_room(move || room.load(Ordering::Relaxed))
        };
        let first = gate.try_turn(MOMENT, false).expect("free");
        assert!(gate.try_turn(MOMENT, false).is_none(), "no room");

        room.store(true, Ordering::Relaxed);
        assert!(gate.try_turn(MOMENT, true).is_none(), "wants to be alone");
        let second = gate.try_turn(MOMENT, false).expect("room for two");
        assert!(gate.try_turn(MOMENT, false).is_none(), "never three");
        drop(first);
        assert!(gate.try_turn(MOMENT, true).is_some());
        drop(second);
    }

    #[test]
    fn workers_between_two_jobs_do_not_count_as_load_of_the_game() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let gate = {
            let seen = Arc::clone(&seen);
            CompileGate::with_measure(true, Duration::ZERO, move |running| {
                seen.lock().push(running);
                IDLE_HOST
            })
        };
        assert!(gate.has_room());
        let first = gate.try_turn(MOMENT, false);
        let second = gate.try_turn(MOMENT, false);
        assert!(first.is_some() && second.is_some());
        drop((first, second));
        // Asked by a worker that has just finished its job, and once more much later.
        assert!(gate.has_room());
        assert!(gate.has_room());
        assert_eq!(*seen.lock(), [0, 1, 2, 0]);
    }

    #[test]
    fn the_load_is_not_measured_for_every_job() {
        let gate = CompileGate::with_measure(true, Duration::from_secs(600), {
            let calls = AtomicU32::new(0);
            move |_| {
                if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                    IDLE_HOST
                } else {
                    HostLoad::default()
                }
            }
        });
        assert!(gate.has_room());
        assert!(gate.has_room(), "still what the first measurement said");
        assert_eq!(gate.leftover_pause(), Duration::ZERO, "the same one");
    }

    #[test]
    fn two_workers_leave_a_hardware_thread_free() {
        let has_room = |idle, total, threads, running| {
            let load = HostLoad {
                spare_threads: spare_threads(idle, total, threads, running),
                ..IDLE_HOST
            };
            load.has_room()
        };
        // `MIN_SPARE_THREADS = 2.0`: one running worker plus >= 1 idle thread on 6 cores.
        assert!(has_room(200, 600, 6, 1));
        assert!(has_room(100, 600, 6, 1));
        assert!(!has_room(90, 600, 6, 1));
        assert!(has_room(200, 600, 6, 0));
        assert!(!has_room(190, 600, 6, 0));
        // Running workers count as spare so they do not starve themselves out;
        // `MIN_SPARE_THREADS_TO_GO_ON[0] = 2.5` governs keeping a second turn going.
        assert!(has_room(0, 600, 6, 2));
        let turns_for = |idle| {
            super::Load {
                measured: None,
                host: HostLoad {
                    spare_threads: spare_threads(idle, 600, 6, 2),
                    ..IDLE_HOST
                },
                has_available_ram: true,
                running: 2,
            }
            .turns()
        };
        assert_eq!(turns_for(50), 2);
        assert_eq!(turns_for(40), 1);
        assert!(!has_room(0, 0, 6, 2), "no time has passed");
        assert!(!has_room(100, 100, 1, 0), "too small a CPU");
    }

    #[test]
    fn background_compiles_need_available_ram() {
        let with_kib = |available_kib| HostLoad {
            available_kib,
            ..IDLE_HOST
        };
        assert!(with_kib(Some(MIN_AVAILABLE_KIB)).has_room());
        assert!(!with_kib(Some(MIN_AVAILABLE_KIB - 1)).has_room());
        assert!(!with_kib(None).has_room());

        for was in [false, true] {
            assert!(with_kib(Some(RESUME_LEFTOVER_KIB)).has_available_ram(was));
            assert!(!with_kib(Some(MIN_LEFTOVER_KIB - 1)).has_available_ram(was));
            assert!(with_kib(None).has_available_ram(was), "unknown on this OS");
        }
    }

    #[test]
    fn background_compiles_resume_with_more_ram_than_they_stop_at() {
        const MIB_IN_KIB: u64 = 1024;

        let available_mib = Arc::new(AtomicU32::new(0));
        let gate = {
            let available_mib = Arc::clone(&available_mib);
            CompileGate::with_measure(true, Duration::ZERO, move |_| HostLoad {
                available_kib: Some(u64::from(available_mib.load(Ordering::Relaxed)) * MIB_IN_KIB),
                ..IDLE_HOST
            })
        };
        // What happens at 1.5 and 2 GiB, and in between.
        for (mib, expected) in [
            (2047, false),
            (2048, true),
            (1700, true),
            (1536, true),
            (1535, false),
            (1536, false),
            (2047, false),
            (2048, true),
        ] {
            available_mib.store(mib, Ordering::Relaxed);
            assert_eq!(gate.has_bg_ram_room(), expected, "{mib} MiB");
            assert_eq!(gate.has_leftover_room(), expected, "{mib} MiB");
        }
    }

    #[test]
    fn the_rss_limit_depends_on_the_ram_of_the_host() {
        let limit = |total_gib: u64| bg_compile_rss_limit_kib(Some(total_gib * GIB_IN_KIB));
        assert_eq!([4, 6, 8].map(limit), [4 * GIB_IN_KIB; 3]);
        assert_eq!([10, 12].map(limit), [5 * GIB_IN_KIB, 6 * GIB_IN_KIB]);
        assert_eq!(limit(15), 7_680 * 1024);
        assert_eq!([16, 32, 64].map(limit), [8 * GIB_IN_KIB; 3]);
        assert_eq!(bg_compile_rss_limit_kib(None), 8 * GIB_IN_KIB, "unknown");
        assert!(is_small_host_ram(Some(16 * GIB_IN_KIB)));
        assert!(!is_small_host_ram(Some(32 * GIB_IN_KIB)));
        assert!(!is_small_host_ram(None));
    }

    #[test]
    fn background_compiles_stop_at_the_rss_limit() {
        let has_room = |available_gib: u64, rss_kib, total_gib: u64| {
            let gate = CompileGate::with_measure(true, Duration::ZERO, move |_| HostLoad {
                spare_threads: Some(0.0),
                available_kib: Some(available_gib * GIB_IN_KIB),
                rss_kib,
                total_kib: Some(total_gib * GIB_IN_KIB),
            });
            let has_room = gate.has_bg_ram_room();
            assert_eq!(gate.has_leftover_room(), has_room, "the same rule");
            has_room
        };
        assert!(has_room(8, Some(2 * GIB_IN_KIB), 16));
        assert!(has_room(2, Some(8 * GIB_IN_KIB - 1), 16), "just enough");
        assert!(!has_room(8, Some(8 * GIB_IN_KIB), 16), "the process");
        assert!(!has_room(1, Some(2 * GIB_IN_KIB), 16), "the host");
        assert!(!has_room(1, Some(8 * GIB_IN_KIB), 16), "both");

        // A large game on nominally 16 GiB, some of which the firmware keeps to itself.
        let large_game_kib = 5_195 * 1024;
        assert!(has_room(4, Some(large_game_kib), 15));
        assert!(!has_room(4, Some(7_680 * 1024), 15));
        assert!(!has_room(4, Some(large_game_kib), 8), "too little for it");

        assert!(has_room(8, Some(7 * GIB_IN_KIB), 32));
        assert!(!has_room(8, Some(8 * GIB_IN_KIB), 32));
        assert!(!has_room(1, Some(GIB_IN_KIB), 32));
        assert!(has_room(8, None, 16), "unknown on this OS");
    }

    #[test]
    fn the_heap_is_trimmed_less_often_while_a_shortage_lasts() {
        let start = Instant::now();
        let mut trims = HeapTrims::default();
        assert!(trims.is_due(start), "a shortage begins");
        assert!(!trims.is_due(start));
        assert!(!trims.is_due(start + TRIM_INTERVAL.saturating_sub(MOMENT)));
        let second = start + TRIM_INTERVAL;
        assert!(trims.is_due(second));
        assert!(!trims.is_due(second + TRIM_INTERVAL), "it did not help");
        let mut now = second + TRIM_INTERVAL * 2;
        assert!(trims.is_due(now));
        for _ in 0..10 {
            now += MAX_TRIM_INTERVAL;
            assert!(trims.is_due(now), "never longer than that");
        }

        trims.end_shortage();
        assert!(!trims.is_due(now + TRIM_INTERVAL.saturating_sub(MOMENT)));
        assert!(trims.is_due(now + TRIM_INTERVAL), "a new shortage");
    }

    #[test]
    fn what_can_wait_does_not_need_spare_threads() {
        let has_memory = Arc::new(AtomicBool::new(true));
        let gate = {
            let has_memory = Arc::clone(&has_memory);
            CompileGate::with_memory(true, move || has_memory.load(Ordering::Relaxed))
        };
        assert!(!gate.has_room(), "the CPU is busy");
        assert!(gate.has_leftover_room());
        has_memory.store(false, Ordering::Relaxed);
        assert!(!gate.has_leftover_room());
    }

    #[test]
    fn workers_take_breaks_while_the_cpu_is_busy() {
        let pause = |spare_threads| {
            let gate = CompileGate::with_measure(true, Duration::ZERO, move |_| HostLoad {
                spare_threads,
                ..IDLE_HOST
            });
            gate.leftover_pause()
        };
        assert_eq!(pause(None), LEFTOVER_PAUSE, "not measured yet");
        // The worker keeps one of six hardware threads busy, and the game all others.
        assert_eq!(pause(spare_threads(0, 600, 6, 1)), LEFTOVER_PAUSE);
        assert_eq!(pause(spare_threads(45, 600, 6, 1)), LEFTOVER_PAUSE);
        assert_eq!(pause(spare_threads(55, 600, 6, 1)), Duration::ZERO);
        assert_eq!(pause(spare_threads(150, 600, 6, 0)), Duration::ZERO);
    }

    #[test]
    fn a_slow_driver_does_not_make_a_cpu_small() {
        let is_small =
            std::thread::available_parallelism().map_or(true, |n| n.get() <= SMALL_CPU_THREADS);
        assert_eq!(CompileGate::new().is_small_cpu(), is_small);
        let slow = CompileGate::for_slow_compiler();
        assert_eq!(slow.is_small_cpu(), is_small);
        assert!(slow.limits_storms());
        assert!(!CompileGate::with_memory(false, || true).is_small_cpu());
        assert!(CompileGate::with_memory(true, || true).is_small_cpu());
    }

    #[test]
    fn windows_counts_idle_time_as_kernel_time() {
        const SECOND: u64 = 10_000_000;

        assert_eq!(file_time(7, 0), 7);
        assert_eq!(file_time(1, 2), 0x2_0000_0001);
        assert_eq!(file_time(u32::MAX, u32::MAX), u64::MAX);

        // One second on six hardware threads, two of them idle. The low half of the idle
        // time overflows meanwhile.
        let before = cpu_times(file_time(u32::MAX, 0), 900 * SECOND, 500 * SECOND);
        let low = u32::try_from(2 * SECOND - 1).expect("fits");
        let after = cpu_times(file_time(low, 1), 903 * SECOND, 503 * SECOND);
        let (idle, total) = (after.0 - before.0, after.1 - before.1);
        assert_eq!((idle, total), (2 * SECOND, 6 * SECOND));
        let spare = spare_threads(idle, total, 6, 1).expect("time has passed");
        assert!((spare - 3.0).abs() < 1e-9, "{spare}");
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn cpu_time_only_grows() {
        let before = super::cpu_ticks().expect("known");
        std::thread::sleep(Duration::from_millis(50));
        let after = super::cpu_ticks().expect("known");
        assert!(before.1 > 0 && before.0 <= before.1, "{before:?}");
        assert!(after.1 >= before.1, "{before:?} {after:?}");
        assert!(after.0 <= after.1, "{after:?}");
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn available_memory_is_known() {
        let available = available_memory_kib().expect("known");
        assert!(available > 0);
        let total = ryujinx_common::system_interop::total_physical_memory_bytes() / 1024;
        assert!(available <= total, "{available} of {total} KiB");
        assert_eq!(total_host_ram_kib(), Some(total));
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn the_ram_this_process_takes_is_known() {
        let rss = process_rss_kib().expect("known");
        assert!(rss > 0);
        let total = total_host_ram_kib().expect("known");
        assert!(rss < total, "{rss} of {total} KiB");
        super::trim_process_heap();
        assert!(process_rss_kib().is_some_and(|rss| rss > 0));
    }

    #[test]
    fn old_versions_of_windows_only_know_the_committed_memory() {
        let new_size = u32::try_from(size_of::<ProcessMemoryCounters>()).expect("small");

        // What Windows does if it knows counters of up to `known` bytes. The fields after
        // that stay as they are.
        let query = |private_working_set_size, known| {
            private_memory_bytes(move |counters| {
                if counters.cb > known {
                    return false;
                }
                counters.private_usage = 9000;
                if counters.cb == new_size {
                    counters.private_working_set_size = private_working_set_size;
                }
                true
            })
        };
        assert_eq!(query(3000, new_size), Some(3000));
        assert_eq!(query(3000, new_size - 1), Some(9000), "refused");
        assert_eq!(query(0, new_size), Some(9000), "accepted but not filled in");
        assert_eq!(query(3000, 0), None);
        // Sizes of both versions on 64-bit Windows.
        #[cfg(target_pointer_width = "64")]
        {
            let sizes = Mutex::new(Vec::new());
            let nothing = private_memory_bytes(|counters| {
                sizes.lock().push(counters.cb);
                false
            });
            assert_eq!(nothing, None);
            assert_eq!(*sizes.lock(), [96, 80]);
        }
    }

    /// The driver of the GPU commits much more memory than it uses.
    #[test]
    #[cfg(target_os = "windows")]
    fn memory_that_was_never_used_does_not_count_on_windows() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const SIZE: usize = 512 * 1024 * 1024;

        let private_kib = || process_rss_kib().expect("known");
        let before = private_kib();
        // SAFETY: reserves new address space.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null(), "{}", std::io::Error::last_os_error());
        let after = private_kib();
        // SAFETY: nothing uses this memory.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
        // Other tests may allocate something meanwhile.
        assert!(
            after < before + SIZE as u64 / 1024 / 2,
            "{before} to {after} KiB"
        );
    }

    /// Maps sections like the one that holds guest DRAM.
    #[test]
    #[cfg(target_os = "windows")]
    fn mapped_sections_do_not_count_as_ram_of_this_process_on_windows() {
        use ryujinx_common::system_interop::process_resident_memory_mib;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MapViewOfFile, PAGE_READWRITE,
            SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile, VirtualAlloc,
        };

        const SIZE: usize = 512 * 1024 * 1024;
        // Leaves room for what other tests allocate and free meanwhile.
        const HALF_KIB: u64 = SIZE as u64 / 1024 / 2;

        let private_kib = || process_rss_kib().expect("known");
        for kind in [SEC_COMMIT, SEC_RESERVE] {
            let (private_before, resident_before) = (private_kib(), process_resident_memory_mib());
            assert!(private_before > 0);
            // SAFETY: creates a section without a file or a name.
            let section = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | kind,
                    0,
                    u32::try_from(SIZE).expect("fits"),
                    std::ptr::null(),
                )
            };
            assert!(!section.is_null(), "{}", std::io::Error::last_os_error());
            // SAFETY: `section` is valid and has `SIZE` bytes.
            let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE) };
            assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
            // SAFETY: the view has `SIZE` bytes. This changes nothing for `SEC_COMMIT`.
            let committed = unsafe { VirtualAlloc(view.Value, SIZE, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!committed.is_null(), "{}", std::io::Error::last_os_error());
            // SAFETY: all `SIZE` bytes are committed and writable, and nobody else uses them.
            unsafe { view.Value.cast::<u8>().write_bytes(1, SIZE) };

            let (private, resident) = (private_kib(), process_resident_memory_mib());
            // SAFETY: both are valid, and nothing uses the view any more.
            unsafe {
                UnmapViewOfFile(view);
                CloseHandle(section);
            }
            assert!(
                resident * 1024 >= resident_before * 1024 + HALF_KIB,
                "in the working set: {resident_before} to {resident} MiB"
            );
            assert!(
                private < private_before + HALF_KIB,
                "{private_before} to {private} KiB"
            );
        }

        let before = private_kib();
        let heap = std::hint::black_box(vec![1u8; SIZE]);
        let after = private_kib();
        drop(heap);
        assert!(after >= before + HALF_KIB, "{before} to {after} KiB");
    }

    #[test]
    fn proc_files_are_parsed() {
        let stat = "cpu  100 20 30 400 50 6 7 8 90 0\ncpu0 1 2 3 4 5 6 7 8 9 0\n";
        assert_eq!(parse_cpu_ticks(stat), Some((450, 621)));
        assert_eq!(parse_cpu_ticks("cpu  1 2 3\n"), None);
        assert_eq!(parse_cpu_ticks(""), None);
        let meminfo = "MemTotal:       16000000 kB\nMemAvailable:    5123456 kB\n";
        assert_eq!(parse_mem_available(meminfo), Some(5_123_456));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_total(meminfo), Some(16_000_000));
        assert_eq!(parse_mem_total("MemAvailable: 1 kB\n"), None);
        assert_eq!(
            parse_resident_pages("90000 1234 500 1 0 800 0\n"),
            Some(734)
        );
        assert_eq!(parse_resident_pages("90000 1234\n"), Some(1234));
        assert_eq!(parse_resident_pages("90000\n"), None);
        assert_eq!(parse_resident_pages(""), None);
        let swap = "SwapCached: 7 kB\nSwapTotal:  9000 kB\nSwapFree:   2000 kB\n";
        assert_eq!(parse_swap_used(swap), Some(7000));
        assert_eq!(
            parse_swap_used("SwapTotal: 0 kB\nSwapFree: 0 kB\n"),
            Some(0)
        );
        assert_eq!(parse_swap_used("SwapTotal: 9000 kB\n"), None);
        let status = "VmRSS:\t 9000 kB\nRssAnon:\t 3000 kB\nRssShmem:\t 6000 kB\n";
        assert_eq!(parse_private_memory(status), Some(3000));
        assert_eq!(
            parse_private_memory(&format!("{status}VmSwap:\t 500 kB\n")),
            Some(3500)
        );
        assert_eq!(parse_private_memory("VmRSS: 9000 kB\n"), None);
        assert_eq!(
            available_without_swapping(
                Some(4 * GIB_IN_KIB),
                Some(3 * GIB_IN_KIB),
                Some(GIB_IN_KIB)
            ),
            Some(2 * GIB_IN_KIB)
        );
        assert_eq!(
            available_without_swapping(Some(GIB_IN_KIB), Some(9 * GIB_IN_KIB), Some(0)),
            Some(0)
        );
        assert!(!is_process_large(
            Some(16 * GIB_IN_KIB / MAX_PRIVATE_SHARE),
            Some(16 * GIB_IN_KIB)
        ));
        assert!(is_process_large(
            Some(16 * GIB_IN_KIB / MAX_PRIVATE_SHARE + 1),
            Some(16 * GIB_IN_KIB)
        ));
    }
}
