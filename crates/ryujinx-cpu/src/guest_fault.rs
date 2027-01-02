// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A guest-fault signal handler that reports guest memory faults instead of
//! crashing the host opaquely.
//!
//! A guest memory fault is a null or out-of-bounds guest-pointer dereference
//! executed by JIT-compiled code; this turns it into a precise, actionable
//! report.
//!
//! On real hardware a guest access to an unmapped or null address raises a
//! synchronous data abort the guest kernel handles. In this executor the JIT
//! reads and writes guest memory directly through the host reservation (guest VA
//! `v` lives at `native_memory_base + v`), so such an access arrives as a host
//! `SIGSEGV`/`SIGBUS`. Without a handler the host process dies with no clue
//! *where in the guest* it faulted -- only a host address. This module installs
//! a handler that, for a fault inside the guest address-space window, reports the
//! faulting guest virtual address, the access direction, and the guest PC of the
//! block currently running on the faulting thread, then lets the process
//! terminate with the signal (an unhandled guest data abort is fatal, exactly as
//! on hardware). A fault *outside* the window is a genuine host bug and is left
//! to terminate unchanged -- it is never masked.
//!
//! Mirrors the role of C# `Ryujinx.Cpu`'s `NativeSignalHandler`, which likewise
//! distinguishes managed-address-space faults from host faults.
//!
//! The handler runs the only safe operations for a signal context: it reads
//! process/thread-local state through plain loads, formats into a stack buffer
//! with no allocation, and emits with a single `write(2)`.

#[cfg(windows)]
use core::ffi::c_void;
#[cfg(unix)]
use core::ffi::{c_int, c_void};
#[cfg(windows)]
use core::sync::atomic::AtomicBool;
#[cfg(unix)]
use core::sync::atomic::AtomicI32;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::cell::Cell;
use std::sync::{Once, RwLock, Weak};

/// Host base address of the guest address-space reservation (where guest VA `0`
/// lives); `0` until an executor run records its window.
static GUEST_BASE: AtomicU64 = AtomicU64::new(0);
/// Byte span of the guest address-space reservation.
static GUEST_SPAN: AtomicU64 = AtomicU64::new(0);
/// Installs the OS exception/signal handler exactly once per process.
static INSTALL: Once = Once::new();
/// Chunk size (bytes) written into the Unix readability probe pipe per
/// `write(2)` syscall. Kept well below `PIPE_BUF` (4096) and small enough for
/// a signal-handler stack frame.
#[cfg(unix)]
const PROBE_CHUNK_LEN: usize = 256;
/// Read end of the pre-created non-blocking `O_CLOEXEC | O_NONBLOCK` probe
/// pipe used by [`is_host_readable`] on Unix (`-1` until initialized).
#[cfg(unix)]
static PROBE_PIPE_RD: AtomicI32 = AtomicI32::new(-1);
/// Write end of the [`is_host_readable`] probe pipe (`-1` until initialized).
#[cfg(unix)]
static PROBE_PIPE_WR: AtomicI32 = AtomicI32::new(-1);
/// Registered Windows Vectored Exception Handler handle (for one-shot removal
/// before diagnostic dumps on fatal guest faults).
#[cfg(windows)]
static VEH_HANDLE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
/// Re-entrancy guard for fatal guest-fault reporting on Windows (Windows
/// keeps an in-flight VEH node referenced until the callback returns, so
/// `RemoveVectoredExceptionHandler` alone cannot stop a nested fault inside the
/// same handler from re-entering `veh_handler`).
#[cfg(windows)]
static FATAL_FAULT_REPORTING: AtomicBool = AtomicBool::new(false);
/// Maximum guest ranges `RYUJINX_FAULT_DUMP` may watch.
const FAULT_DUMP_SLOTS: usize = 4;
/// Guest ranges to hex-dump when a guest fault is reported, packed as
/// `addr << 16 | word_count` (0 = unused slot). Parsed from the
/// `RYUJINX_FAULT_DUMP` env (`addr[:words][,addr[:words]]…`, hex addresses) at
/// [`install`] time -- `getenv` is not async-signal-safe, so the handler only
/// reads these atomics.
static FAULT_DUMP: [AtomicU64; FAULT_DUMP_SLOTS] = [const { AtomicU64::new(0) }; FAULT_DUMP_SLOTS];

/// A tracked-memory fault consultant: `(guest_va, size, is_write) -> consumed`.
///
/// Returning `true` means a tracked region claimed the fault -- its handles were
/// dirtied and the page protection lifted -- so the faulting instruction can
/// simply retry (the C# `NativeSignalHandler` tracked-region path).
pub type TrackingConsult = dyn Fn(u64, u64, bool) -> bool + Send + Sync;

/// Registered tracked-memory windows: `(host_base, span, consultant)`.
///
/// One entry per live tracked address space (executor runs and tests may hold
/// several in one process); `Weak` so a dropped owner unregisters itself.
/// Uses an `RwLock` and clones matching `Arc`s BEFORE invoking `consult`, so
/// multiple guest threads faulting concurrently on GPU-tracked pages never
/// contend on the registry lock or spuriously fail with `SIGSEGV`.
static TRACKING_CONSULTS: RwLock<Vec<(u64, u64, Weak<TrackingConsult>)>> = RwLock::new(Vec::new());

/// Handler registered for a guest address-space window to attempt
/// instruction-level sub-page emulation on read+write-protected (`NONE`) pages
/// without lifting page protection or stalling on GPU readbacks.
pub trait SubPageConsult: Send + Sync {
    /// Fast lock-free check of whether the 4 KiB page containing `guest_va` is
    /// currently read+write-protected (`NONE`).
    ///
    /// Returns `false` for ordinary write-tracked (`READ`) pages so clean write
    /// faults skip instruction decoding completely.
    fn is_read_protected(&self, guest_va: u64) -> bool;

    /// Attempt to serve a single-instruction access to
    /// `[guest_va, guest_va + buf.len())` through the unprotected backing alias
    /// while holding `MemoryTracking`'s lock.
    ///
    /// On writes (`is_write == true`), `buf` holds the bytes to store; on reads
    /// (`is_write == false`), `buf` receives the loaded bytes when
    /// [`ryujinx_memory::tracking::SubPageEmulateOutcome::EmulatedRead`] is
    /// returned.
    fn emulate(
        &self,
        guest_va: u64,
        is_write: bool,
        buf: &mut [u8],
    ) -> ryujinx_memory::tracking::SubPageEmulateOutcome;
}

/// One registered sub-page window, published for lock-free lookup.
#[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
struct PrimarySubPageWindow {
    base: u64,
    span: u64,
    consult: Weak<dyn SubPageConsult>,
}

/// Most recently registered sub-page emulation window (leaked on replacement so
/// signal handlers can dereference it without locking).
#[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
static PRIMARY_SUBPAGE_WINDOW: AtomicPtr<PrimarySubPageWindow> =
    AtomicPtr::new(core::ptr::null_mut());

/// Registered `(base, span, consult)` entry in [`SUBPAGE_CONSULTS`].
#[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
type SubPageConsultEntry = (u64, u64, Weak<dyn SubPageConsult>);

/// All registered sub-page emulation windows (`Weak` so dropped owners prune).
#[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
static SUBPAGE_CONSULTS: RwLock<Vec<SubPageConsultEntry>> = RwLock::new(Vec::new());

/// Sub-page emulation diagnostic counters (`RYUJINX_DIAG_STATS=1`).
static SUBPAGE_EMU_READ: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_EMU_WRITE: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_EMU_WRITE_HIT: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_ALREADY_DONE: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_MUST_FLUSH: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_CAP: AtomicU64 = AtomicU64::new(0);
static SUBPAGE_DECODE_MISS: AtomicU64 = AtomicU64::new(0);
/// Lock-free 8-slot histogram of the first 8 instruction bytes (big-endian)
/// observed on `decode_miss` faults (`0` = empty slot).
const SUBPAGE_MISS_SLOTS: usize = 8;
static SUBPAGE_MISS_OPS: [AtomicU64; SUBPAGE_MISS_SLOTS] =
    [const { AtomicU64::new(0) }; SUBPAGE_MISS_SLOTS];
static SUBPAGE_MISS_CNT: [AtomicU64; SUBPAGE_MISS_SLOTS] =
    [const { AtomicU64::new(0) }; SUBPAGE_MISS_SLOTS];

/// Record the leading opcode bytes of a `decode_miss` instruction into the
/// lock-free diagnostic histogram.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn record_subpage_decode_miss(insn_bytes: &[u8]) {
    let mut raw = [0u8; 8];
    let n = insn_bytes.len().min(8);
    raw[..n].copy_from_slice(&insn_bytes[..n]);
    let mut key = u64::from_be_bytes(raw);
    if key == 0 {
        key = 1;
    }
    for (op_slot, cnt_slot) in SUBPAGE_MISS_OPS.iter().zip(&SUBPAGE_MISS_CNT) {
        let cur = op_slot.load(Ordering::Relaxed);
        if cur == key {
            cnt_slot.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if cur == 0
            && (op_slot
                .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || op_slot.load(Ordering::Relaxed) == key)
        {
            cnt_slot.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
}

/// Maximum consecutive sub-page emulated faults on the same 4 KiB page on one
/// thread before falling through to full-page tracking (so bulk `memcpy` loops
/// never take hundreds of faults on one page).
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_STREAK_LIMIT: u32 = 64;

/// Maximum consecutive disjoint sub-page emulated writes (`EmulatedWrite`) on
/// the same 4 KiB page before falling through to full-page tracking, avoiding
/// premature `guest_write[shared_page]` stalls during dense guest writes beside
/// GPU-written bytes.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT: u32 = 1024;

/// Maximum consecutive disjoint/completed sub-page emulated reads
/// (`EmulatedRead`) on the same 4 KiB page before falling through to full-page
/// tracking, preventing >64-word ring reads beside an in-flight sibling GPU
/// write from dragging the sibling's `sync_number` into `Buffer::external_flush`.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_DISJOINT_READ_STREAK_LIMIT: u32 = 1024;

/// Streak kind tag: previous fault on the same page was neither a disjoint
/// write nor a disjoint/completed read (e.g. `EmulatedWriteHit`).
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_STREAK_KIND_OTHER: u8 = 0;

/// Streak kind tag: previous fault on the same page was `EmulatedWrite`.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_STREAK_KIND_DISJOINT_WRITE: u8 = 1;

/// Streak kind tag: previous fault on the same page was `EmulatedRead`.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
const SUBPAGE_STREAK_KIND_DISJOINT_READ: u8 = 2;

/// Print accumulated sub-page emulation statistics (`RYUJINX_DIAG_STATS=1`).
pub fn dump_subpage_diag() {
    let emu_read = SUBPAGE_EMU_READ.load(Ordering::Relaxed);
    let emu_write = SUBPAGE_EMU_WRITE.load(Ordering::Relaxed);
    let emu_write_hit = SUBPAGE_EMU_WRITE_HIT.load(Ordering::Relaxed);
    let already_done = SUBPAGE_ALREADY_DONE.load(Ordering::Relaxed);
    let must_flush = SUBPAGE_MUST_FLUSH.load(Ordering::Relaxed);
    let cap = SUBPAGE_CAP.load(Ordering::Relaxed);
    let decode_miss = SUBPAGE_DECODE_MISS.load(Ordering::Relaxed);
    let mut miss_parts = Vec::new();
    for (op_slot, cnt_slot) in SUBPAGE_MISS_OPS.iter().zip(&SUBPAGE_MISS_CNT) {
        let op = op_slot.load(Ordering::Acquire);
        let cnt = cnt_slot.load(Ordering::Relaxed);
        if op != 0 && cnt != 0 {
            miss_parts.push(format!("{op:016x}:{cnt}"));
        }
    }
    eprintln!(
        "[diag-subpage] emu_read={emu_read} emu_write={emu_write} \
         emu_write_hit={emu_write_hit} already_done={already_done} \
         must_flush={must_flush} cap={cap} decode_miss={decode_miss} \
         miss_ops=[{}]",
        miss_parts.join(",")
    );
}

/// Register a sub-page fault emulation consultant for the guest window at host
/// `base` spanning `span` bytes.
///
/// The registration lives as long as the caller keeps the `Arc` alive; dropped
/// entries are pruned on the next registration. On platforms without
/// instruction-level sub-page emulation, this is a no-op.
///
/// # Panics
///
/// Panics if the sub-page consult registry lock was poisoned.
pub fn register_subpage_consult(
    base: u64,
    span: u64,
    consult: &std::sync::Arc<dyn SubPageConsult>,
) {
    #[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
    {
        let mut slots = SUBPAGE_CONSULTS
            .write()
            .expect("subpage consult registry poisoned");
        slots.retain(|(_, _, weak)| weak.strong_count() > 0);
        slots.push((base, span, std::sync::Arc::downgrade(consult)));
        drop(slots);
        let primary = Box::leak(Box::new(PrimarySubPageWindow {
            base,
            span,
            consult: std::sync::Arc::downgrade(consult),
        }));
        PRIMARY_SUBPAGE_WINDOW.store(primary, Ordering::Release);
    }
    #[cfg(not(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test)))]
    {
        let _ = (base, span, consult);
    }
}

/// Find the registered [`SubPageConsult`] covering `fault_host`, returning
/// `(window_base, window_span, fault_guest_va, consultant)`.
#[cfg(any(all(target_arch = "x86_64", any(target_os = "linux", windows)), test))]
fn lookup_subpage_consult(
    fault_host: u64,
) -> Option<(u64, u64, u64, std::sync::Arc<dyn SubPageConsult>)> {
    // SAFETY: a non-null `PRIMARY_SUBPAGE_WINDOW` points to a leaked, immutable
    // `PrimarySubPageWindow`.
    if let Some(primary) = unsafe { PRIMARY_SUBPAGE_WINDOW.load(Ordering::Acquire).as_ref() } {
        if let Some(guest_va) = classify_guest_fault(fault_host, primary.base, primary.span) {
            if let Some(consult) = primary.consult.upgrade() {
                return Some((primary.base, primary.span, guest_va, consult));
            }
        }
    }
    let slots = SUBPAGE_CONSULTS.read().ok()?;
    slots.iter().find_map(|&(base, span, ref weak)| {
        if fault_host >= base && fault_host - base < span {
            weak.upgrade()
                .map(|consult| (base, span, fault_host - base, consult))
        } else {
            None
        }
    })
}

/// One registered window, published for lock-free lookup.
struct PrimaryWindow {
    base: u64,
    span: u64,
    consult: Weak<TrackingConsult>,
}

/// The most recently registered window: the running guest process's, unless
/// several are live at once. Faults inside it skip [`TRACKING_CONSULTS`].
///
/// A handler may be reading the pointee at any time, so replaced entries are
/// never freed; that leaks a few dozen bytes per guest process started.
static PRIMARY_WINDOW: AtomicPtr<PrimaryWindow> = AtomicPtr::new(core::ptr::null_mut());

/// Register a memory-tracking consultant for the guest window at host `base`.
///
/// The window spans `span` bytes; faults inside it are offered to `consult`
/// before being treated as fatal guest data aborts. The registration lives as
/// long as the caller keeps the `Arc` alive; dropped entries are pruned on the
/// next registration.
///
/// # Panics
///
/// Panics if the registry lock was poisoned by a panicking registrant.
pub fn register_tracking_consult(base: u64, span: u64, consult: &std::sync::Arc<TrackingConsult>) {
    let mut slots = TRACKING_CONSULTS
        .write()
        .expect("tracking consult registry poisoned");
    slots.retain(|(_, _, weak)| weak.strong_count() > 0);
    slots.push((base, span, std::sync::Arc::downgrade(consult)));
    drop(slots);
    let primary = Box::leak(Box::new(PrimaryWindow {
        base,
        span,
        consult: std::sync::Arc::downgrade(consult),
    }));
    PRIMARY_WINDOW.store(primary, Ordering::Release);
}

/// Offer a guest-window fault to the registered tracking consultants.
///
/// Runs in signal context: acquires a shared read lock only long enough to
/// find the matching window and upgrade its `Weak` into an `Arc`, then drops
/// the lock BEFORE invoking `consult` (which acquires `MemoryTracking`'s
/// `tracking_lock` and calls `mprotect`). Multiple guest threads faulting
/// concurrently on tracked pages therefore serialize cleanly inside
/// `MemoryTracking` instead of failing `try_lock` and crashing with `SIGSEGV`.
///
/// The usual case, a fault in the running process's own window, takes no lock at
/// all. The `Weak` upgrade stays even there: owners unregister by dropping their
/// `Arc`, so holding a strong reference is what keeps the consultant alive for
/// the duration of the call.
fn consult_tracking(fault_host: u64, is_write: bool) -> bool {
    // SAFETY: a non-null `PRIMARY_WINDOW` points to a leaked, never mutated
    // `PrimaryWindow`.
    if let Some(primary) = unsafe { PRIMARY_WINDOW.load(Ordering::Acquire).as_ref() } {
        if let Some(guest_va) = classify_guest_fault(fault_host, primary.base, primary.span) {
            if let Some(consult) = primary.consult.upgrade() {
                return consult(guest_va, 1, is_write);
            }
        }
    }
    let matched: Option<(u64, std::sync::Arc<TrackingConsult>)> = {
        let Ok(slots) = TRACKING_CONSULTS.read() else {
            return false;
        };
        slots.iter().find_map(|(base, span, weak)| {
            if fault_host >= *base && fault_host - *base < *span {
                weak.upgrade().map(|consult| (fault_host - *base, consult))
            } else {
                None
            }
        })
    };
    if let Some((guest_va, consult)) = matched {
        return consult(guest_va, 1, is_write);
    }
    false
}

thread_local! {
    /// The guest PC of the block currently executing on this thread, published
    /// before each block so a fault inside it can be named. `const`-initialised
    /// so reading it from the signal handler is a plain thread-local load with no
    /// lazy-init guard, no destructor registration, and no allocation -- the
    /// faulting thread has already run guest code, so its TLS is resident.
    static CURRENT_GUEST_PC: Cell<u64> = const { Cell::new(0) };
    /// The JIT `NativeContext` base pointer of the block currently executing on
    /// this thread (where the memory-backed guest register file lives: `x[i]` at
    /// byte offset `i*8`). Published with the PC so the fault handler can name the
    /// faulting block's register state -- the null base register of a null-pointer
    /// dereference is then read straight out of the context. `0` until set.
    static CURRENT_GUEST_CTX: Cell<u64> = const { Cell::new(0) };
    /// Consecutive sub-page emulated faults `(guest_page_addr, count, prev_kind)`
    /// on this thread so hot bulk-copy loops fall through to full-page tracking after
    /// [`SUBPAGE_STREAK_LIMIT`] write-hit faults,
    /// [`SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT`] disjoint write faults, or
    /// [`SUBPAGE_DISJOINT_READ_STREAK_LIMIT`] disjoint/completed read faults on one
    /// 4 KiB page.
    #[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
    static SUBPAGE_STREAK: Cell<(u64, u32, u8)> = const { Cell::new((0, 0, 0)) };
}

/// Publish the guest PC of the block about to execute on this thread.
///
/// A fault inside it is then reported against the right guest code. A single
/// thread-local store -- cheap enough to run unconditionally on the dispatch
/// hot path.
#[inline]
pub fn set_current_guest_pc(pc: u64) {
    CURRENT_GUEST_PC.with(|c| c.set(pc));
}

/// Publish the JIT `NativeContext` base pointer of the block about to execute on
/// this thread, so a fault can dump the guest register file. A single
/// thread-local store on the dispatch hot path.
#[inline]
pub fn set_current_guest_ctx(ctx_base: u64) {
    CURRENT_GUEST_CTX.with(|c| c.set(ctx_base));
}

/// Record the guest address-space window (`base = native_memory_base`,
/// `span = address_space_size`) the handler classifies faults against.
fn record_window(base: u64, span: u64) {
    GUEST_BASE.store(base, Ordering::Relaxed);
    GUEST_SPAN.store(span, Ordering::Relaxed);
}

/// Pre-create the non-blocking, close-on-exec probe pipe used by
/// [`is_host_readable`] on Unix.
///
/// Uses portable POSIX `pipe(2)` + `fcntl(F_SETFD, FD_CLOEXEC)` +
/// `fcntl(F_SETFL, O_NONBLOCK)` so it works identically on Linux and macOS.
/// If setup fails, both descriptors are closed and the atomics remain `-1`,
/// causing [`is_host_readable`] to fail closed (`false`).
#[cfg(unix)]
fn init_probe_pipe() {
    static PIPE_INIT: Once = Once::new();
    PIPE_INIT.call_once(|| {
        let mut fds: [c_int; 2] = [-1, -1];
        // SAFETY: `fds` is a valid 2-element `c_int` array for `pipe(2)`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return;
        }
        let rd = fds[0];
        let wr = fds[1];
        let mut ok = true;
        for fd in [rd, wr] {
            // SAFETY: `fd` is an open pipe descriptor returned by `pipe(2)`.
            let desc_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            // SAFETY: `fd` is open; `FD_CLOEXEC` is a valid `F_SETFD` flag.
            if desc_flags < 0
                || unsafe { libc::fcntl(fd, libc::F_SETFD, desc_flags | libc::FD_CLOEXEC) } < 0
            {
                ok = false;
                break;
            }
            // SAFETY: `fd` is an open pipe descriptor returned by `pipe(2)`.
            let status_flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            // SAFETY: `fd` is open; `O_NONBLOCK` is a valid `F_SETFL` flag.
            if status_flags < 0
                || unsafe { libc::fcntl(fd, libc::F_SETFL, status_flags | libc::O_NONBLOCK) } < 0
            {
                ok = false;
                break;
            }
        }
        if ok {
            PROBE_PIPE_RD.store(rd, Ordering::Release);
            PROBE_PIPE_WR.store(wr, Ordering::Release);
        } else {
            // SAFETY: `rd` and `wr` are open descriptors owned exclusively here.
            unsafe {
                libc::close(rd);
                libc::close(wr);
            }
        }
    });
}

/// Install the guest-fault handler and record the guest address-space window.
///
/// Idempotent: the OS handler (`sigaction` on Unix, Vectored Exception Handler
/// on Windows) is installed once per process; later calls just refresh the
/// window (each executor run rebases the reservation).
pub fn install(base: u64, span: u64) {
    record_window(base, span);
    parse_fault_dump_env();
    INSTALL.call_once(|| {
        #[cfg(unix)]
        {
            init_probe_pipe();
            // SAFETY: `handler` is an `extern "C"` SA_SIGINFO handler that performs
            // only async-signal-safe work; `sigaction` for a valid signal with a
            // zeroed-then-populated struct cannot fail.
            unsafe {
                let mut action: libc::sigaction = core::mem::zeroed();
                action.sa_sigaction = handler as *const () as usize;
                action.sa_flags = libc::SA_SIGINFO;
                libc::sigemptyset(&raw mut action.sa_mask);
                for sig in [libc::SIGSEGV, libc::SIGBUS] {
                    libc::sigaction(sig, &raw const action, core::ptr::null_mut());
                }
            }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
            // SAFETY: `veh_handler` is a valid `extern "system"` VEH callback.
            let handle = unsafe { AddVectoredExceptionHandler(1, Some(veh_handler)) };
            VEH_HANDLE.store(handle, Ordering::Release);
        }
    });
}

/// Parse `RYUJINX_FAULT_DUMP` (`addr[:words][,addr[:words]]…`, hex addresses,
/// default 8 words) into the [`FAULT_DUMP`] slots. Runs at [`install`] time
/// because `getenv` is not async-signal-safe.
fn parse_fault_dump_env() {
    let Ok(spec) = std::env::var("RYUJINX_FAULT_DUMP") else {
        return;
    };
    for (slot, entry) in FAULT_DUMP.iter().zip(spec.split(',')) {
        let (addr_str, words_str) = entry.split_once(':').unwrap_or((entry, "8"));
        let addr = u64::from_str_radix(addr_str.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        let words = words_str.trim().parse::<u64>().unwrap_or(8).min(0xFFFF);
        if addr != 0 {
            slot.store((addr << 16) | words, Ordering::Relaxed);
        }
    }
}

/// Hex-dump the guest ranges requested via `RYUJINX_FAULT_DUMP` (already parsed
/// into [`FAULT_DUMP`]). Best-effort and async-signal-safe: plain loads from the
/// guest window; the signal disposition was already reset to default, so a stale
/// range faults the process instead of re-entering the handler.
fn report_fault_dump(base: u64, span: u64) {
    if base == 0 {
        return;
    }
    for slot in &FAULT_DUMP {
        let packed = slot.load(Ordering::Relaxed);
        if packed == 0 {
            continue;
        }
        let addr = packed >> 16;
        let words = packed & 0xFFFF;
        if addr.saturating_add(words * 8) > span {
            continue;
        }
        let mut i = 0;
        while i < words {
            let mut buf = SigBuf::new();
            buf.push(b"[guest-fault] dump ");
            buf.push_hex(addr + i * 8);
            buf.push(b":");
            let mut col = 0;
            while col < 4 && i < words {
                buf.push(b" ");
                // SAFETY: `base + addr` was bounds-checked against the guest
                // window span above; the reservation is mapped.
                let w = unsafe { core::ptr::read_unaligned((base + addr + i * 8) as *const u64) };
                buf.push_hex(w);
                i += 1;
                col += 1;
            }
            buf.push(b"\n");
            buf.flush();
        }
    }
}

/// Classify a host fault address against a guest window.
///
/// Returns the guest virtual address when the fault fell inside
/// `[base, base + span)`, else `None` (a host bug, or no window recorded). Pure
/// -- the testable core of the handler.
#[must_use]
pub fn classify_guest_fault(fault: u64, base: u64, span: u64) -> Option<u64> {
    if base == 0 {
        return None;
    }
    let end = base.checked_add(span)?;
    (fault >= base && fault < end).then(|| fault - base)
}

/// The SIGSEGV/SIGBUS handler. Reports a guest-window fault, then restores the
/// default disposition and returns so the faulting instruction re-executes and
/// terminates the process with the signal -- faithful for an unhandled guest
/// data abort, and a host fault we never claimed crashes unchanged.
#[cfg(unix)]
extern "C" fn handler(sig: c_int, info: *mut libc::siginfo_t, ctx: *mut c_void) {
    let fault = if info.is_null() {
        0
    } else {
        // SAFETY: the kernel delivers a valid `siginfo_t` for SIGSEGV/SIGBUS.
        unsafe { (*info).si_addr() }.addr() as u64
    };
    let is_write = fault_is_write(ctx);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(write) = is_write {
        if try_emulate_subpage_linux(fault, write, ctx) {
            return;
        }
    }
    // Memory-tracking write interception, before window classification so any
    // registered tracked window can claim its fault (several live at once in
    // tests): a fault on a tracked, clean page dirties its handles and lifts
    // the protection; returning from the handler then retries the faulting
    // instruction against the now-writable page (C# NativeSignalHandler
    // tracked-region path). A fault with an undecodable direction is treated
    // as a write -- the conservative direction for tracking.
    if consult_tracking(fault, is_write.unwrap_or(true)) {
        return;
    }
    let base = GUEST_BASE.load(Ordering::Relaxed);
    let span = GUEST_SPAN.load(Ordering::Relaxed);
    if let Some(guest_va) = classify_guest_fault(fault, base, span) {
        let pc = CURRENT_GUEST_PC.try_with(Cell::get).unwrap_or(0);
        let ctx_base = CURRENT_GUEST_CTX.try_with(Cell::get).unwrap_or(0);
        report(
            sig == libc::SIGBUS,
            guest_va,
            fault,
            pc,
            fault_is_write(ctx),
        );
        // Best-effort, async-signal-safe dump of the faulting instruction word
        // and the guest register file (so the null base register is identifiable).
        // Reset the disposition to default FIRST so a fault while reading a stale
        // pointer terminates cleanly instead of re-entering this handler.
        // SAFETY: resetting a signal to its default disposition is async-signal-safe.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
        }
        report_faulting_insn(base, pc);
        report_block_words(base, pc);
        report_registers(ctx_base);
        report_backtrace(base, span, ctx_base);
        report_caller_code(base, span, ctx_base);
        report_pointed_memory(base, span, ctx_base);
        report_fault_dump(base, span);
        return;
    }
    // SAFETY: resetting a signal to its default disposition is async-signal-safe.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
    }
}

/// Windows Vectored Exception Handler mirroring [`handler`] on Unix.
///
/// Handles `EXCEPTION_ACCESS_VIOLATION`: offers the fault to memory-tracking
/// consultants first (returning `EXCEPTION_CONTINUE_EXECUTION` when consumed so
/// the faulting guest store retries), and otherwise reports an unhandled guest
/// window fault before chaining to the default crash handler.
#[cfg(windows)]
unsafe extern "system" fn veh_handler(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, RemoveVectoredExceptionHandler,
    };

    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Windows passes a valid `EXCEPTION_POINTERS` to VEH callbacks.
    let record = unsafe { (*info).ExceptionRecord };
    if record.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: `record` was checked non-null.
    let rec = unsafe { &*record };
    if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let access_kind = rec.ExceptionInformation[0];
    let is_write = match access_kind {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let fault = rec.ExceptionInformation[1] as u64;

    #[cfg(target_arch = "x86_64")]
    if let Some(write) = is_write {
        // SAFETY: Windows passes a valid `ContextRecord` inside `EXCEPTION_POINTERS`.
        let ctx_ptr = unsafe { (*info).ContextRecord };
        if try_emulate_subpage_windows(fault, write, ctx_ptr) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }

    if consult_tracking(fault, is_write.unwrap_or(true)) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    let base = GUEST_BASE.load(Ordering::Relaxed);
    let span = GUEST_SPAN.load(Ordering::Relaxed);
    if let Some(guest_va) = classify_guest_fault(fault, base, span) {
        if FATAL_FAULT_REPORTING.swap(true, Ordering::AcqRel) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let pc = CURRENT_GUEST_PC.try_with(Cell::get).unwrap_or(0);
        let ctx_base = CURRENT_GUEST_CTX.try_with(Cell::get).unwrap_or(0);
        report(false, guest_va, fault, pc, is_write);
        let handle = VEH_HANDLE.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if !handle.is_null() {
            // SAFETY: removes this one-shot handler before diagnostic reads.
            unsafe {
                RemoveVectoredExceptionHandler(handle);
            }
        }
        report_faulting_insn(base, pc);
        report_block_words(base, pc);
        report_registers(ctx_base);
        report_backtrace(base, span, ctx_base);
        report_caller_code(base, span, ctx_base);
        report_pointed_memory(base, span, ctx_base);
        report_fault_dump(base, span);
    } else if !FATAL_FAULT_REPORTING.swap(true, Ordering::AcqRel) {
        let pc = CURRENT_GUEST_PC.try_with(Cell::get).unwrap_or(0);
        let ctx_base = CURRENT_GUEST_CTX.try_with(Cell::get).unwrap_or(0);
        let mut buf = SigBuf::new();
        buf.push(b"\n[host-fault] AV addr=");
        buf.push_hex(fault);
        buf.push(b" ex_addr=");
        buf.push_hex(rec.ExceptionAddress as u64);
        buf.push(b" guest_base=");
        buf.push_hex(base);
        buf.push(b" guest_pc=");
        buf.push_hex(pc);
        buf.push(b"\n");
        buf.flush();
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Windows passes a valid `ContextRecord` inside `EXCEPTION_POINTERS`.
        unsafe {
            report_host_x86_64(
                (*info).ContextRecord,
                rec.ExceptionAddress as u64,
                base,
                span,
            );
        }
        report_registers(ctx_base);
        report_backtrace(base, span, ctx_base);
        report_caller_code(base, span, ctx_base);
        report_pointed_memory(base, span, ctx_base);
        report_fault_dump(base, span);
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// Dump host `x86_64` GPRs and 16 instruction bytes at `rip` for non-window AVs
/// (e.g. non-canonical pointer dereferences inside JIT code).
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn report_host_x86_64(
    ctx: *const windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
    rip: u64,
    guest_base: u64,
    guest_span: u64,
) {
    if !ctx.is_null() {
        // SAFETY: `ctx` was checked non-null and comes from Windows VEH.
        let c = unsafe { &*ctx };
        let regs: [(&[u8], u64); 16] = [
            (b"rax=", c.Rax),
            (b"rbx=", c.Rbx),
            (b"rcx=", c.Rcx),
            (b"rdx=", c.Rdx),
            (b"rsi=", c.Rsi),
            (b"rdi=", c.Rdi),
            (b"rbp=", c.Rbp),
            (b"rsp=", c.Rsp),
            (b"r8=", c.R8),
            (b"r9=", c.R9),
            (b"r10=", c.R10),
            (b"r11=", c.R11),
            (b"r12=", c.R12),
            (b"r13=", c.R13),
            (b"r14=", c.R14),
            (b"r15=", c.R15),
        ];
        for chunk in regs.chunks(4) {
            let mut buf = SigBuf::new();
            buf.push(b"[host-fault] ");
            for (name, val) in chunk {
                buf.push(name);
                buf.push_hex(*val);
                buf.push(b" ");
            }
            buf.push(b"\n");
            buf.flush();
        }
        // Dump guest memory at any host GPR holding a live mapped guest VA.
        if guest_base != 0 && guest_span > 64 {
            for (name, val) in [
                (b"rbx" as &[u8], c.Rbx),
                (b"r8", c.R8),
                (b"r15", c.R15),
                (b"rdi", c.Rdi),
            ] {
                if val >= 0x800_0000
                    && val.saturating_add(64) <= guest_span
                    && val.trailing_zeros() >= 3
                    && is_host_readable(guest_base.wrapping_add(val), 64)
                {
                    let mut buf = SigBuf::new();
                    buf.push(b"[host-fault] [");
                    buf.push(name);
                    buf.push(b"=");
                    buf.push_hex(val);
                    buf.push(b"]:");
                    let mut off = 0u64;
                    while off < 64 {
                        // SAFETY: `is_host_readable` verified all 64 bytes.
                        let q = unsafe {
                            core::ptr::read_unaligned(
                                guest_base.wrapping_add(val + off) as *const u64
                            )
                        };
                        buf.push(b" ");
                        buf.push_hex(q);
                        off += 8;
                    }
                    buf.push(b"\n");
                    buf.flush();
                }
            }
        }
    }
    if rip != 0 && is_host_readable(rip, 16) {
        let mut buf = SigBuf::new();
        buf.push(b"[host-fault] rip_bytes=");
        let mut i = 0u64;
        while i < 16 {
            // SAFETY: `is_host_readable(rip, 16)` verified all 16 bytes.
            let b = unsafe { core::ptr::read_unaligned((rip + i) as *const u8) };
            let hi = b >> 4;
            let lo = b & 0xf;
            let hex = [
                if hi < 10 { b'0' + hi } else { b'a' + (hi - 10) },
                if lo < 10 { b'0' + lo } else { b'a' + (lo - 10) },
            ];
            buf.push(&hex);
            buf.push(b" ");
            i += 1;
        }
        buf.push(b"\n");
        buf.flush();
    }
}

/// Checks whether `[addr, addr + len)` is backed by readable committed host
/// memory so diagnostic dumps skip unmapped guest pointers (e.g. small integer
/// registers like `x2 = 0x1448`) instead of aborting before printing the
/// backtrace and caller code.
#[cfg(windows)]
fn is_host_readable(addr: u64, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };

    if len == 0 {
        return true;
    }
    if addr == 0 {
        return false;
    }
    let Ok(len_u64) = u64::try_from(len) else {
        return false;
    };
    let Some(end) = addr.checked_add(len_u64) else {
        return false;
    };
    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: `VirtualQuery` is read-only and never faults on arbitrary addresses.
        let queried = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &raw mut mbi,
                core::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        let prot = mbi.Protect;
        if (prot & PAGE_GUARD) != 0 || prot == PAGE_NOACCESS {
            return false;
        }
        let base_prot = prot & 0xFF;
        let readable = matches!(
            base_prot,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY
        );
        if !readable {
            return false;
        }
        let region_end = (mbi.BaseAddress as u64).saturating_add(mbi.RegionSize as u64);
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

/// Read the current thread's `errno` without allocating.
#[cfg(unix)]
fn last_errno() -> c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Async-signal-safe Unix readability probe using a pre-created non-blocking
/// pipe `(rd, wr)`.
///
/// The kernel performs the user-memory read inside `write(2)` and returns
/// `EFAULT` on unmapped or `PROT_NONE` pages instead of raising a nested
/// `SIGSEGV`. Any bytes written are immediately drained from `rd` into a small
/// stack buffer so the pipe never fills up.
#[cfg(unix)]
fn is_host_readable_with_pipe(rd: c_int, wr: c_int, addr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if addr == 0 || rd < 0 || wr < 0 {
        return false;
    }
    let Ok(len_u64) = u64::try_from(len) else {
        return false;
    };
    if addr.checked_add(len_u64).is_none() {
        return false;
    }

    let mut drain_buf = [0u8; PROBE_CHUNK_LEN];
    let mut offset: usize = 0;
    while offset < len {
        let chunk = (len - offset).min(PROBE_CHUNK_LEN);
        let Some(cur_addr) = u64::try_from(offset).ok().and_then(|o| addr.checked_add(o)) else {
            return false;
        };
        let Ok(ptr_addr) = usize::try_from(cur_addr) else {
            return false;
        };
        let ptr = ptr_addr as *const c_void;
        let written = loop {
            // SAFETY: `write(2)` is async-signal-safe; the kernel validates
            // `[ptr, ptr + chunk)` and returns `-1` (`EFAULT`) rather than
            // delivering `SIGSEGV` if any page is unmapped or `PROT_NONE`.
            let n = unsafe { libc::write(wr, ptr, chunk) };
            if n < 0 && last_errno() == libc::EINTR {
                continue;
            }
            break n;
        };
        if written <= 0 {
            return false;
        }
        let Ok(written_usize) = usize::try_from(written) else {
            return false;
        };
        // Immediately drain the written bytes so the non-blocking pipe stays empty.
        let mut remaining = written_usize;
        while remaining > 0 {
            let drain_len = remaining.min(drain_buf.len());
            // SAFETY: `read(2)` is async-signal-safe and `drain_buf` is a valid
            // writable stack buffer of at least `drain_len` bytes.
            let r = unsafe { libc::read(rd, drain_buf.as_mut_ptr().cast::<c_void>(), drain_len) };
            if r > 0 {
                let Ok(drained) = usize::try_from(r) else {
                    break;
                };
                remaining = remaining.saturating_sub(drained);
            } else if r >= 0 || last_errno() != libc::EINTR {
                break;
            }
        }
        offset = offset.saturating_add(written_usize);
    }
    true
}

/// Checks whether `[addr, addr + len)` is backed by readable host memory using
/// only async-signal-safe syscalls (`write(2)`/`read(2)` against the
/// pre-created non-blocking probe pipe).
///
/// Fails closed (`false`) if the probe pipe has not been initialized yet or if
/// any page in `[addr, addr + len)` is `PROT_NONE` or unmapped.
#[cfg(unix)]
fn is_host_readable(addr: u64, len: usize) -> bool {
    let wr = PROBE_PIPE_WR.load(Ordering::Acquire);
    let rd = PROBE_PIPE_RD.load(Ordering::Acquire);
    is_host_readable_with_pipe(rd, wr, addr, len)
}

#[cfg(not(any(windows, unix)))]
const fn is_host_readable(_addr: u64, _len: usize) -> bool {
    false
}

/// Dump the faulting instruction word (read from the executing guest code page
/// at `base + pc`). Best-effort: only when a window base is known.
fn report_faulting_insn(base: u64, pc: u64) {
    if base == 0 || pc == 0 {
        return;
    }
    let Some(host_pc) = base.checked_add(pc) else {
        return;
    };
    if !is_host_readable(host_pc, 4) {
        return;
    }
    let mut buf = SigBuf::new();
    buf.push(b"[guest-fault] insn@pc = ");
    // SAFETY: `is_host_readable(host_pc, 4)` verified all 4 bytes are readable.
    let word = unsafe { core::ptr::read_unaligned(host_pc as *const u32) };
    buf.push_hex(u64::from(word));
    buf.push(b"\n");
    buf.flush();
}

/// Dump the first few instruction words of the faulting block (from `base + pc`)
/// so the precise faulting instruction (the published PC is the block entry) can
/// be decoded offline -- e.g. the `LDR Wt, [Xn, #imm]` whose `Xn` is null.
fn report_block_words(base: u64, pc: u64) {
    if base == 0 || pc == 0 {
        return;
    }
    let Some(host_pc) = base.checked_add(pc) else {
        return;
    };
    if !is_host_readable(host_pc, 64) {
        return;
    }
    let mut i: u64 = 0;
    while i < 16 {
        let mut buf = SigBuf::new();
        buf.push(b"[guest-fault]  ");
        let mut col = 0;
        while col < 4 && i < 16 {
            let a = pc + i * 4;
            buf.push_hex(a);
            buf.push(b":");
            // SAFETY: `is_host_readable(host_pc, 64)` verified all 16 words.
            let w = unsafe { core::ptr::read_unaligned((host_pc + i * 4) as *const u32) };
            buf.push_hex(u64::from(w));
            buf.push(b" ");
            i += 1;
            col += 1;
        }
        buf.push(b"\n");
        buf.flush();
    }
}

/// Dump the instruction words of the *caller* around its return address (`x30`),
/// i.e. the call site that invoked the faulting function -- to show how the
/// argument register (e.g. a null `this` in `x0`) was set up before the `BL`.
/// Twelve words ending at the return address.
fn report_caller_code(base: u64, span: u64, ctx_base: u64) {
    if base == 0 || ctx_base == 0 {
        return;
    }
    // SAFETY: `x30` lives at offset 30*8 in the resident context.
    let lr = unsafe { core::ptr::read_unaligned((ctx_base + 30 * 8) as *const u64) };
    if lr < 0x2c {
        return;
    }
    let start = lr - 0x2c; // 11 words before the return address, then the BL site
    if start.saturating_add(48) > span {
        return;
    }
    let Some(host_start) = base.checked_add(start) else {
        return;
    };
    if !is_host_readable(host_start, 48) {
        return;
    }
    let mut i: u64 = 0;
    while i < 12 {
        let mut buf = SigBuf::new();
        buf.push(b"[guest-fault] caller ");
        let mut col = 0;
        while col < 4 && i < 12 {
            let a = start + i * 4;
            buf.push_hex(a);
            buf.push(b":");
            // SAFETY: `is_host_readable(host_start, 48)` verified all 12 words.
            let w = unsafe { core::ptr::read_unaligned((host_start + i * 4) as *const u32) };
            buf.push_hex(u64::from(w));
            buf.push(b" ");
            i += 1;
            col += 1;
        }
        buf.push(b"\n");
        buf.flush();
    }
}

/// Walk the `AArch64` frame-pointer chain (`x29` -> saved `{fp, lr}` pairs) to
/// print the guest call stack (return addresses), so the caller that passed the
/// null pointer can be located. Bounded to the guest window and a frame cap; a
/// frame that does not ascend (or leaves the window) stops the walk.
fn report_backtrace(base: u64, span: u64, ctx_base: u64) {
    if base == 0 || ctx_base == 0 {
        return;
    }
    // SAFETY: `x29`/`x30` live at offsets 29*8/30*8 in the resident context.
    let mut fp = unsafe { core::ptr::read_unaligned((ctx_base + 29 * 8) as *const u64) };
    let lr = unsafe { core::ptr::read_unaligned((ctx_base + 30 * 8) as *const u64) };
    let mut buf = SigBuf::new();
    buf.push(b"[guest-fault] backtrace: lr=");
    buf.push_hex(lr);
    let mut depth = 0;
    while depth < 16 && fp != 0 && fp.saturating_add(16) <= span && fp % 8 == 0 {
        let Some(host_fp) = base.checked_add(fp) else {
            break;
        };
        if !is_host_readable(host_fp, 16) {
            break;
        }
        // SAFETY: `is_host_readable(host_fp, 16)` verified all 16 bytes.
        let next_fp = unsafe { core::ptr::read_unaligned(host_fp as *const u64) };
        let ret = unsafe { core::ptr::read_unaligned((host_fp + 8) as *const u64) };
        buf.push(b" <- ");
        buf.push_hex(ret);
        if buf.len > 150 {
            buf.flush();
            buf = SigBuf::new();
            buf.push(b"[guest-fault]  ");
        }
        if next_fp <= fp {
            break; // frames must ascend (stack grows down)
        }
        fp = next_fp;
        depth += 1;
    }
    buf.push(b"\n");
    buf.flush();
}

/// Dump the guest integer register file (`x0..x30`, then `sp`) from the
/// memory-backed JIT context at `ctx_base` (`x[i]` at byte offset `i*8`), four
/// per line. Reveals the null base register of a null-pointer dereference.
fn report_registers(ctx_base: u64) {
    if ctx_base == 0 {
        return;
    }
    let mut i: u64 = 0;
    while i < 32 {
        let mut buf = SigBuf::new();
        buf.push(b"[guest-fault]  ");
        let mut col = 0;
        while col < 4 && i < 32 {
            if i == 31 {
                buf.push(b"sp=");
            } else {
                buf.push(b"x");
                buf.push_dec(i);
                buf.push(b"=");
            }
            // SAFETY: `ctx_base + i*8` indexes the resident NativeContext integer
            // register array (`x: [u64; 32]` is its first field).
            let v = unsafe { core::ptr::read_unaligned((ctx_base + i * 8) as *const u64) };
            buf.push_hex(v);
            buf.push(b" ");
            i += 1;
            col += 1;
        }
        buf.push(b"\n");
        buf.flush();
    }
}

/// Dump the guest memory each pointer-holding register points at (8 u64s per
/// register, first 10 unique pointers). The word a crashed dereference was
/// walking -- the descriptor whose field was null -- becomes readable offline
/// without reproducing the fault under a debugger.
fn report_pointed_memory(base: u64, span: u64, ctx_base: u64) {
    if base == 0 || ctx_base == 0 {
        return;
    }
    let mut seen = [0u64; 10];
    let mut seen_count = 0;
    let mut reg: u64 = 0;
    while reg < 31 && seen_count < seen.len() {
        // SAFETY: as `report_registers` -- the resident context register array.
        let value = unsafe { core::ptr::read_unaligned((ctx_base + reg * 8) as *const u64) };
        reg += 1;
        // A plausible guest data pointer: inside the window, off the first page
        // (nulls), and 8-aligned enough to read u64s.
        if value < 0x1000 || value.saturating_add(0x40) >= span || value % 8 != 0 {
            continue;
        }
        let Some(host_addr) = base.checked_add(value) else {
            continue;
        };
        if !is_host_readable(host_addr, 0x40) {
            continue;
        }
        let mut duplicate = false;
        let mut s = 0;
        while s < seen_count {
            if seen[s] == value {
                duplicate = true;
            }
            s += 1;
        }
        if duplicate {
            continue;
        }
        seen[seen_count] = value;
        seen_count += 1;
        let mut buf = SigBuf::new();
        buf.push(b"[guest-fault] [x");
        buf.push_dec(reg - 1);
        buf.push(b"=");
        buf.push_hex(value);
        buf.push(b"]:");
        let mut w: u64 = 0;
        while w < 8 {
            buf.push(b" ");
            // SAFETY: `is_host_readable(host_addr, 0x40)` verified all 8 words
            // are mapped and readable.
            let word = unsafe { core::ptr::read_unaligned((host_addr + w * 8) as *const u64) };
            buf.push_hex(word);
            w += 1;
        }
        buf.push(b"\n");
        buf.flush();
    }
}

/// Whether the fault was a write, decoded from the machine context's page-fault
/// error code where the platform exposes it (`None` if unknown).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn fault_is_write(ctx: *mut c_void) -> Option<bool> {
    if ctx.is_null() {
        return None;
    }
    // SAFETY: Linux delivers a `ucontext_t*` as the third SA_SIGINFO argument;
    // `REG_ERR` holds the page-fault error code, whose bit 1 marks a write.
    let uc = ctx.cast::<libc::ucontext_t>();
    let idx = usize::try_from(libc::REG_ERR).unwrap_or(usize::MAX);
    let err = unsafe { (*uc).uc_mcontext.gregs.get(idx).copied() }?;
    Some(err & 0x2 != 0)
}

/// Fallback when the machine context's fault direction is not decoded for this
/// platform.
#[cfg(all(unix, not(all(target_os = "linux", target_arch = "x86_64"))))]
const fn fault_is_write(_ctx: *mut c_void) -> Option<bool> {
    None
}

/// Minimal `x86_64` single-instruction decoder and register-transfer helpers for
/// sub-page guest-fault emulation.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows, test)))]
mod x86_64_subpage {
    /// Legacy prefix bitflags packed into a single `u8`.
    const LEGACY_66: u8 = 1 << 0;
    const LEGACY_F2: u8 = 1 << 1;
    const LEGACY_F3: u8 = 1 << 2;

    /// VEX opcode map selectors (`MAP_NONE` for legacy non-VEX encodings).
    const MAP_NONE: u8 = 0;
    const MAP_0F: u8 = 1;
    const MAP_0F38: u8 = 2;
    const MAP_0F3A: u8 = 3;

    /// Decoded legacy + REX or 128-bit VEX prefix summary.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Prefixes {
        legacy: u8,
        /// `0` when neither REX nor VEX is present; `0x40..=0x4F` for legacy
        /// REX; `0x80 | (W<<3) | (R<<2) | (X<<1) | B` for 128-bit VEX.
        rex_byte: u8,
        /// `MAP_NONE` for legacy encodings; `MAP_0F`/`MAP_0F38`/`MAP_0F3A` for VEX.
        vex_map: u8,
        /// VEX `vvvv` source register (`0..=15`); `0` for non-VEX.
        vex_vvvv: u8,
    }

    impl Prefixes {
        #[inline]
        const fn has_66(self) -> bool {
            (self.legacy & LEGACY_66) != 0
        }

        #[inline]
        const fn has_f2(self) -> bool {
            (self.legacy & LEGACY_F2) != 0
        }

        #[inline]
        const fn has_f3(self) -> bool {
            (self.legacy & LEGACY_F3) != 0
        }

        #[inline]
        const fn has_rex(self) -> bool {
            (self.rex_byte & 0x40) != 0
        }

        #[inline]
        const fn is_vex(self) -> bool {
            self.vex_map != MAP_NONE
        }

        #[inline]
        const fn rex_w(self) -> bool {
            (self.rex_byte & 0x08) != 0
        }

        #[inline]
        const fn rex_r(self) -> bool {
            (self.rex_byte & 0x04) != 0
        }

        #[inline]
        const fn rex_x(self) -> bool {
            (self.rex_byte & 0x02) != 0
        }

        #[inline]
        const fn rex_b(self) -> bool {
            (self.rex_byte & 0x01) != 0
        }
    }

    /// Sign-extend an 8-bit raw byte to a 64-bit unsigned bit pattern.
    #[inline]
    fn sign_ext_i8_to_u64(b: u8) -> u64 {
        u64::from_ne_bytes(i64::from(i8::from_ne_bytes([b])).to_ne_bytes())
    }

    /// Sign-extend an 8-bit raw byte to a 16-bit unsigned bit pattern.
    #[inline]
    fn sign_ext_i8_to_u16(b: u8) -> u16 {
        u16::from_ne_bytes(i16::from(i8::from_ne_bytes([b])).to_ne_bytes())
    }

    /// Sign-extend an 8-bit raw byte to 32 bits, then zero-extend to 64 bits
    /// (`MOVSX r32, m8` architectural semantics).
    #[inline]
    fn sign_ext_i8_to_u32_zext64(b: u8) -> u64 {
        u64::from(u32::from_ne_bytes(
            i32::from(i8::from_ne_bytes([b])).to_ne_bytes(),
        ))
    }

    /// Sign-extend a 16-bit LE pair to a 64-bit unsigned bit pattern.
    #[inline]
    fn sign_ext_i16_to_u64(lo: u8, hi: u8) -> u64 {
        u64::from_ne_bytes(i64::from(i16::from_le_bytes([lo, hi])).to_ne_bytes())
    }

    /// Sign-extend a 16-bit LE pair to 32 bits, then zero-extend to 64 bits
    /// (`MOVSX r32, m16` architectural semantics).
    #[inline]
    fn sign_ext_i16_to_u32_zext64(lo: u8, hi: u8) -> u64 {
        u64::from(u32::from_ne_bytes(
            i32::from(i16::from_le_bytes([lo, hi])).to_ne_bytes(),
        ))
    }

    /// Sign-extend a 32-bit LE word to a 64-bit unsigned bit pattern.
    #[inline]
    fn sign_ext_i32_to_u64(b: [u8; 4]) -> u64 {
        u64::from_ne_bytes(i64::from(i32::from_le_bytes(b)).to_ne_bytes())
    }

    /// Semantic operation of a decoded `x86_64` single memory instruction.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum X86MemOp {
        /// `MOV r8, m8` (`8A`).
        LoadGpr8 { gpr: u8, high_byte: bool },
        /// `MOV r16, m16` (`66 8B`), `MOVZX r16, m16` (`66 0F B7`), `MOVSX r16, m16` (`66 0F BF`).
        LoadGpr16 { gpr: u8 },
        /// `MOV r32, m32` (`8B`), zero-extending to 64 bits.
        LoadGpr32 { gpr: u8 },
        /// `MOV r64, m64` (`REX.W 8B`).
        LoadGpr64 { gpr: u8 },
        /// `MOVZX r16, m8` (`66 0F B6`), preserving upper 48 bits.
        LoadGpr16ZeroExt8 { gpr: u8 },
        /// `MOVZX r32/r64, m8` (`0F B6`), zero-extending to 64 bits.
        LoadGpr64ZeroExt8 { gpr: u8 },
        /// `MOVZX r32/r64, m16` (`0F B7`), zero-extending to 64 bits.
        LoadGpr64ZeroExt16 { gpr: u8 },
        /// `MOVSX r16, m8` (`66 0F BE`), preserving upper 48 bits.
        LoadGpr16SignExt8 { gpr: u8 },
        /// `MOVSX r32, m8` (`0F BE`), sign-extending to 32 bits then zero-extending to 64 bits.
        LoadGpr32SignExt8 { gpr: u8 },
        /// `MOVSX r64, m8` (`REX.W 0F BE`).
        LoadGpr64SignExt8 { gpr: u8 },
        /// `MOVSX r32, m16` (`0F BF`), sign-extending to 32 bits then zero-extending to 64 bits.
        LoadGpr32SignExt16 { gpr: u8 },
        /// `MOVSX r64, m16` (`REX.W 0F BF`).
        LoadGpr64SignExt16 { gpr: u8 },
        /// `MOVSXD r64, m32` (`REX.W 63`).
        LoadGpr64SignExt32 { gpr: u8 },
        /// `MOV m8, r8` (`88`).
        StoreGpr8 { gpr: u8, high_byte: bool },
        /// `MOV m16/m32/m64, r16/r32/r64` (`66 89` / `89` / `REX.W 89`).
        StoreGpr { gpr: u8 },
        /// `MOV m8/m16/m32/m64, imm` (`C6 /0`, `66 C7 /0`, `C7 /0`, `REX.W C7 /0`).
        StoreImm { value: u64 },
        /// SSE / 128-bit VEX load into `xmm` (4/8-byte loads zero upper XMM lanes;
        /// `zero_upper_ymm` is `true` for VEX loads and `false` for legacy SSE).
        LoadXmm { xmm: u8, zero_upper_ymm: bool },
        /// 128-bit VEX broadcast load (`VBROADCASTSS`/`VPBROADCASTB/W/D/Q`) tiling
        /// `access_size` bytes across `xmm[127:0]` and zeroing `YMM[255:128]`.
        BroadcastXmm { xmm: u8 },
        /// SSE / 128-bit VEX lane insert (`(V)PINSRB/W/D/Q`): copies `src_xmm`,
        /// replaces `[byte_offset..byte_offset + access_size]`, writes `dst_xmm`.
        InsertXmmLane {
            dst_xmm: u8,
            src_xmm: u8,
            byte_offset: u8,
            zero_upper_ymm: bool,
        },
        /// SSE / 128-bit VEX store from `xmm[byte_offset..byte_offset + access_size]`
        /// (`MOV*`/`VMOV*` with `byte_offset == 0`, `(V)PEXTR*`/`(V)EXTRACTPS` with
        /// lane-scaled `byte_offset`).
        StoreXmm { xmm: u8, byte_offset: u8 },
    }

    impl X86MemOp {
        /// Whether this decoded instruction writes to memory.
        #[inline]
        pub(super) const fn is_write(self) -> bool {
            matches!(
                self,
                Self::StoreGpr8 { .. }
                    | Self::StoreGpr { .. }
                    | Self::StoreImm { .. }
                    | Self::StoreXmm { .. }
            )
        }

        /// Whether this decoded instruction accesses an XMM register.
        #[cfg(any(windows, target_os = "linux"))]
        #[inline]
        pub(super) const fn uses_xmm(self) -> bool {
            matches!(
                self,
                Self::LoadXmm { .. }
                    | Self::BroadcastXmm { .. }
                    | Self::InsertXmmLane { .. }
                    | Self::StoreXmm { .. }
            )
        }
    }

    /// Validated single-instruction memory access decoded at `RIP`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct DecodedMemInsn {
        pub(super) insn_len: u8,
        pub(super) access_size: u8,
        pub(super) op: X86MemOp,
        pub(super) computed_ea: u64,
    }

    /// Opcode classification before resolving the `ModRM` `reg` operand and
    /// optional trailing immediate.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum OpTemplate {
        LoadGpr8,
        LoadGpr16,
        LoadGpr32,
        LoadGpr64,
        LoadGpr16ZeroExt8,
        LoadGpr64ZeroExt8,
        LoadGpr64ZeroExt16,
        LoadGpr16SignExt8,
        LoadGpr32SignExt8,
        LoadGpr64SignExt8,
        LoadGpr32SignExt16,
        LoadGpr64SignExt16,
        LoadGpr64SignExt32,
        StoreGpr8,
        StoreGpr,
        StoreImm,
        LoadXmm,
        BroadcastXmm,
        InsertXmmLane,
        StoreXmm,
        ExtractXmmLane,
    }

    /// Intermediate opcode decode result.
    #[derive(Debug, Clone, Copy)]
    struct OpcodeSpec {
        template: OpTemplate,
        access_size: u8,
        imm_bytes: u8,
        align16: bool,
    }

    impl OpcodeSpec {
        #[inline]
        const fn new(template: OpTemplate, access_size: u8) -> Self {
            Self {
                template,
                access_size,
                imm_bytes: 0,
                align16: false,
            }
        }

        #[inline]
        const fn aligned16(template: OpTemplate, access_size: u8, align16: bool) -> Self {
            Self {
                template,
                access_size,
                imm_bytes: 0,
                align16,
            }
        }

        #[inline]
        const fn imm(access_size: u8, imm_bytes: u8) -> Self {
            Self {
                template: OpTemplate::StoreImm,
                access_size,
                imm_bytes,
                align16: false,
            }
        }

        #[inline]
        const fn lane_imm(template: OpTemplate, access_size: u8) -> Self {
            Self {
                template,
                access_size,
                imm_bytes: 1,
                align16: false,
            }
        }
    }

    /// Convert VEX 2-bit `pp` field into [`Prefixes::legacy`] bitflags.
    #[inline]
    const fn vex_pp_to_legacy(pp: u8) -> u8 {
        match pp {
            1 => LEGACY_66,
            2 => LEGACY_F3,
            3 => LEGACY_F2,
            _ => 0,
        }
    }

    /// Decode a 2-byte (`C5`) or 3-byte (`C4`) 128-bit VEX prefix (`L == 0`).
    fn parse_vex(bytes: &[u8], pos: usize, lead: u8) -> Option<(Prefixes, usize)> {
        if lead == 0xC5 {
            let b1 = *bytes.get(pos + 1)?;
            // Reject 256-bit VEX (`L == 1`).
            if (b1 & 0x04) != 0 {
                return None;
            }
            let r = u8::from((b1 & 0x80) == 0);
            let vvvv = (!b1 >> 3) & 0x0F;
            return Some((
                Prefixes {
                    legacy: vex_pp_to_legacy(b1 & 0x03),
                    rex_byte: 0x80 | (r << 2),
                    vex_map: MAP_0F,
                    vex_vvvv: vvvv,
                },
                pos + 2,
            ));
        }
        let b1 = *bytes.get(pos + 1)?;
        let b2 = *bytes.get(pos + 2)?;
        // Reject 256-bit VEX (`L == 1`).
        if (b2 & 0x04) != 0 {
            return None;
        }
        let map = b1 & 0x1F;
        if map != MAP_0F && map != MAP_0F38 && map != MAP_0F3A {
            return None;
        }
        let r = u8::from((b1 & 0x80) == 0);
        let x = u8::from((b1 & 0x40) == 0);
        let b = u8::from((b1 & 0x20) == 0);
        let w = u8::from((b2 & 0x80) != 0);
        let vvvv = (!b2 >> 3) & 0x0F;
        Some((
            Prefixes {
                legacy: vex_pp_to_legacy(b2 & 0x03),
                rex_byte: 0x80 | (w << 3) | (r << 2) | (x << 1) | b,
                vex_map: map,
                vex_vvvv: vvvv,
            },
            pos + 3,
        ))
    }

    /// Parse legacy prefixes (`66`, `F2`, `F3`) + optional `REX` (`40..=4F`),
    /// OR a standalone 128-bit `VEX` prefix (`C5`/`C4`, `L == 0`), rejecting
    /// `LOCK`, segment overrides, address-size overrides, and conflicting
    /// legacy/REX+VEX combinations.
    fn parse_prefixes(bytes: &[u8]) -> Option<(Prefixes, usize)> {
        let mut legacy = 0u8;
        let mut pos = 0usize;
        let limit = bytes.len().min(15);
        while pos < limit {
            match bytes[pos] {
                0x66 => {
                    legacy |= LEGACY_66;
                    pos += 1;
                }
                0xF2 => {
                    legacy |= LEGACY_F2;
                    pos += 1;
                }
                0xF3 => {
                    legacy |= LEGACY_F3;
                    pos += 1;
                }
                // Reject LOCK (`F0`), segment overrides (`26/2E/36/3E/64/65`),
                // and 32-bit address-size override (`67`).
                0xF0 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67 => return None,
                _ => break,
            }
        }
        if (legacy & LEGACY_F2) != 0 && (legacy & LEGACY_F3) != 0 {
            return None;
        }
        let first = *bytes.get(pos)?;
        if first == 0xC5 || first == 0xC4 {
            if legacy != 0 {
                return None;
            }
            return parse_vex(bytes, pos, first);
        }
        let mut rex_byte = 0u8;
        if (first & 0xF0) == 0x40 {
            rex_byte = first;
            pos += 1;
        }
        Some((
            Prefixes {
                legacy,
                rex_byte,
                vex_map: MAP_NONE,
                vex_vvvv: 0,
            },
            pos,
        ))
    }

    /// Decode a 1-byte, `0F`, `0F 3A`, or VEX-mapped opcode from our supported
    /// single-load / single-store subset.
    fn decode_opcode(bytes: &[u8], pos: usize, prefixes: Prefixes) -> Option<(OpcodeSpec, usize)> {
        let op1 = *bytes.get(pos)?;
        if prefixes.is_vex() {
            let spec = match prefixes.vex_map {
                MAP_0F => decode_0f_opcode(op1, prefixes)?,
                MAP_0F38 => decode_0f38_opcode(op1, prefixes)?,
                MAP_0F3A => decode_0f3a_opcode(op1, prefixes)?,
                _ => return None,
            };
            return Some((spec, pos + 1));
        }
        if op1 == 0x0F {
            let op2 = *bytes.get(pos + 1)?;
            if op2 == 0x3A {
                let op3 = *bytes.get(pos + 2)?;
                return Some((decode_0f3a_opcode(op3, prefixes)?, pos + 3));
            }
            return Some((decode_0f_opcode(op2, prefixes)?, pos + 2));
        }
        if prefixes.has_f2() || prefixes.has_f3() {
            return None;
        }
        let has_66 = prefixes.has_66();
        let rex_w = prefixes.rex_w();
        let spec = match op1 {
            0x8A if !has_66 => OpcodeSpec::new(OpTemplate::LoadGpr8, 1),
            0x8B if !(has_66 && rex_w) => {
                if rex_w {
                    OpcodeSpec::new(OpTemplate::LoadGpr64, 8)
                } else if has_66 {
                    OpcodeSpec::new(OpTemplate::LoadGpr16, 2)
                } else {
                    OpcodeSpec::new(OpTemplate::LoadGpr32, 4)
                }
            }
            0x63 if rex_w && !has_66 => OpcodeSpec::new(OpTemplate::LoadGpr64SignExt32, 4),
            0x88 if !has_66 => OpcodeSpec::new(OpTemplate::StoreGpr8, 1),
            0x89 if !(has_66 && rex_w) => {
                let size = if rex_w {
                    8
                } else if has_66 {
                    2
                } else {
                    4
                };
                OpcodeSpec::new(OpTemplate::StoreGpr, size)
            }
            0xC6 if !has_66 => OpcodeSpec::imm(1, 1),
            0xC7 if !(has_66 && rex_w) => {
                if rex_w {
                    OpcodeSpec::imm(8, 4)
                } else if has_66 {
                    OpcodeSpec::imm(2, 2)
                } else {
                    OpcodeSpec::imm(4, 4)
                }
            }
            _ => return None,
        };
        Some((spec, pos + 1))
    }

    /// Decode legacy `0F B6/B7/BE/BF` (`MOVZX` / `MOVSX`) GPR extension loads.
    const fn decode_0f_gpr_ext_opcode(op2: u8, prefixes: Prefixes) -> Option<OpcodeSpec> {
        let has_66 = prefixes.has_66();
        let rex_w = prefixes.rex_w();
        if prefixes.is_vex() || prefixes.has_f2() || prefixes.has_f3() || (has_66 && rex_w) {
            return None;
        }
        match op2 {
            0xB6 => Some(OpcodeSpec::new(
                if has_66 {
                    OpTemplate::LoadGpr16ZeroExt8
                } else {
                    OpTemplate::LoadGpr64ZeroExt8
                },
                1,
            )),
            0xB7 => Some(OpcodeSpec::new(
                if has_66 {
                    OpTemplate::LoadGpr16
                } else {
                    OpTemplate::LoadGpr64ZeroExt16
                },
                2,
            )),
            0xBE => Some(OpcodeSpec::new(
                if rex_w {
                    OpTemplate::LoadGpr64SignExt8
                } else if has_66 {
                    OpTemplate::LoadGpr16SignExt8
                } else {
                    OpTemplate::LoadGpr32SignExt8
                },
                1,
            )),
            0xBF => Some(OpcodeSpec::new(
                if rex_w {
                    OpTemplate::LoadGpr64SignExt16
                } else if has_66 {
                    OpTemplate::LoadGpr16
                } else {
                    OpTemplate::LoadGpr32SignExt16
                },
                2,
            )),
            _ => None,
        }
    }

    /// Decode `0F <op2>` GPR extension loads (legacy only) and SSE / 128-bit
    /// VEX XMM loads, stores, and `(V)PINSRW`.
    const fn decode_0f_opcode(op2: u8, prefixes: Prefixes) -> Option<OpcodeSpec> {
        let is_vex = prefixes.is_vex();
        let no_rep = !prefixes.has_f2() && !prefixes.has_f3();
        let has_66 = prefixes.has_66();
        let repne_f2 = prefixes.has_f2();
        let repe_f3 = prefixes.has_f3();
        let rex_w = prefixes.rex_w();
        let vvvv_zero = !is_vex || prefixes.vex_vvvv == 0;

        // Reject ambiguous `66` combined with `F2`/`F3`.
        if has_66 && (repne_f2 || repe_f3) {
            return None;
        }

        // `(V)PINSRW` (`66 0F C4 /r ib` / `VEX.128.66.0F.W0 C4 /r ib`) uses `vvvv`.
        if op2 == 0xC4 {
            if has_66 && no_rep && (!is_vex || !rex_w) {
                return Some(OpcodeSpec::lane_imm(OpTemplate::InsertXmmLane, 2));
            }
            return None;
        }

        if !vvvv_zero {
            return None;
        }

        match op2 {
            0xB6 | 0xB7 | 0xBE | 0xBF => decode_0f_gpr_ext_opcode(op2, prefixes),
            // (V)MOVSS (`F3 0F 10/11`), (V)MOVSD (`F2 0F 10/11`), (V)MOVUPS/D (`[66] 0F 10/11`).
            0x10 => Some(OpcodeSpec::new(
                OpTemplate::LoadXmm,
                if repe_f3 {
                    4
                } else if repne_f2 {
                    8
                } else {
                    16
                },
            )),
            0x11 => Some(OpcodeSpec::new(
                OpTemplate::StoreXmm,
                if repe_f3 {
                    4
                } else if repne_f2 {
                    8
                } else {
                    16
                },
            )),
            // (V)MOVAPS / (V)MOVAPD (`[66] 0F 28/29`).
            0x28 if no_rep => Some(OpcodeSpec::aligned16(OpTemplate::LoadXmm, 16, true)),
            0x29 if no_rep => Some(OpcodeSpec::aligned16(OpTemplate::StoreXmm, 16, true)),
            // (V)MOVDQU (`F3 0F 6F/7F`) / (V)MOVDQA (`66 0F 6F/7F`).
            0x6F if repe_f3 || has_66 => {
                Some(OpcodeSpec::aligned16(OpTemplate::LoadXmm, 16, has_66))
            }
            0x7F if repe_f3 || has_66 => {
                Some(OpcodeSpec::aligned16(OpTemplate::StoreXmm, 16, has_66))
            }
            // (V)MOVD (`66 0F 6E`) / (V)MOVQ (`66 W1 0F 6E`) load.
            0x6E if has_66 => Some(OpcodeSpec::new(
                OpTemplate::LoadXmm,
                if rex_w { 8 } else { 4 },
            )),
            // (V)MOVQ (`F3 0F 7E`) load; (V)MOVD (`66 0F 7E`) / (V)MOVQ (`66 W1 0F 7E`) store.
            0x7E if repe_f3 => Some(OpcodeSpec::new(OpTemplate::LoadXmm, 8)),
            0x7E if has_66 => Some(OpcodeSpec::new(
                OpTemplate::StoreXmm,
                if rex_w { 8 } else { 4 },
            )),
            // (V)MOVQ (`66 0F D6`) store.
            0xD6 if has_66 => Some(OpcodeSpec::new(OpTemplate::StoreXmm, 8)),
            _ => None,
        }
    }

    /// Decode `VEX.128.66.0F38.W0` broadcast loads (`VBROADCASTSS` / `VPBROADCAST*`).
    const fn decode_0f38_opcode(op: u8, prefixes: Prefixes) -> Option<OpcodeSpec> {
        if !prefixes.is_vex()
            || !prefixes.has_66()
            || prefixes.has_f2()
            || prefixes.has_f3()
            || prefixes.vex_vvvv != 0
            || prefixes.rex_w()
        {
            return None;
        }
        match op {
            0x78 => Some(OpcodeSpec::new(OpTemplate::BroadcastXmm, 1)),
            0x79 => Some(OpcodeSpec::new(OpTemplate::BroadcastXmm, 2)),
            0x18 | 0x58 => Some(OpcodeSpec::new(OpTemplate::BroadcastXmm, 4)),
            0x59 => Some(OpcodeSpec::new(OpTemplate::BroadcastXmm, 8)),
            _ => None,
        }
    }

    /// Decode `66 0F 3A` (legacy SSE4.1 and 128-bit VEX) lane extracts and inserts:
    /// `(V)PEXTRB/W/D/Q`, `(V)EXTRACTPS`, `(V)PINSRB/D/Q`.
    const fn decode_0f3a_opcode(op: u8, prefixes: Prefixes) -> Option<OpcodeSpec> {
        if !prefixes.has_66() || prefixes.has_f2() || prefixes.has_f3() {
            return None;
        }
        let is_vex = prefixes.is_vex();
        let rex_w = prefixes.rex_w();
        let vvvv_zero = !is_vex || prefixes.vex_vvvv == 0;
        match op {
            // (V)PEXTRB m8, xmm, imm8
            0x14 if vvvv_zero && (!is_vex || !rex_w) => {
                Some(OpcodeSpec::lane_imm(OpTemplate::ExtractXmmLane, 1))
            }
            // (V)PEXTRW m16, xmm, imm8
            0x15 if vvvv_zero && (!is_vex || !rex_w) => {
                Some(OpcodeSpec::lane_imm(OpTemplate::ExtractXmmLane, 2))
            }
            // (V)PEXTRD (`W=0`) / (V)PEXTRQ (`W=1`)
            0x16 if vvvv_zero => Some(OpcodeSpec::lane_imm(
                OpTemplate::ExtractXmmLane,
                if rex_w { 8 } else { 4 },
            )),
            // (V)EXTRACTPS m32, xmm, imm8
            0x17 if vvvv_zero => Some(OpcodeSpec::lane_imm(OpTemplate::ExtractXmmLane, 4)),
            // (V)PINSRB xmm, (xmm,) m8, imm8
            0x20 if !is_vex || !rex_w => Some(OpcodeSpec::lane_imm(OpTemplate::InsertXmmLane, 1)),
            // (V)PINSRD (`W=0`) / (V)PINSRQ (`W=1`)
            0x22 => Some(OpcodeSpec::lane_imm(
                OpTemplate::InsertXmmLane,
                if rex_w { 8 } else { 4 },
            )),
            _ => None,
        }
    }

    /// Parse `ModRM` + optional SIB + displacement, returning
    /// `(effective_address, raw_modrm_reg_3bit, next_pos)`.
    ///
    /// Rejects register-direct (`mod == 0b11`) and `RIP`-relative
    /// (`mod == 0b00 && rm_low == 0b101`) encodings.
    fn decode_modrm_ea(
        bytes: &[u8],
        mut pos: usize,
        prefixes: Prefixes,
        gprs: &[u64; 16],
    ) -> Option<(u64, u8, usize)> {
        let modrm = *bytes.get(pos)?;
        pos += 1;
        let mod_bits = modrm >> 6;
        let raw_reg = (modrm >> 3) & 7;
        let rm_low = modrm & 7;

        if mod_bits == 0b11 {
            return None;
        }

        let (base_sum, disp_kind) = if rm_low == 0b100 {
            // SIB byte follows.
            let sib = *bytes.get(pos)?;
            pos += 1;
            let scale_shift = u32::from(sib >> 6);
            let index_reg = ((sib >> 3) & 7) | (u8::from(prefixes.rex_x()) << 3);
            let base_low = sib & 7;
            let base_reg = base_low | (u8::from(prefixes.rex_b()) << 3);

            // `index_reg == 4` (RSP encoding with REX.X == 0) means no index.
            let index_val = if index_reg == 4 {
                0
            } else {
                gprs[usize::from(index_reg)].wrapping_shl(scale_shift)
            };

            if mod_bits == 0b00 && base_low == 0b101 {
                // No base register; 32-bit displacement follows.
                (index_val, 4u8)
            } else {
                let base_val = gprs[usize::from(base_reg)];
                let disp = match mod_bits {
                    0b00 => 0u8,
                    0b01 => 1u8,
                    _ => 4u8,
                };
                (base_val.wrapping_add(index_val), disp)
            }
        } else if mod_bits == 0b00 && rm_low == 0b101 {
            // RIP-relative addressing is declined.
            return None;
        } else {
            let base_reg = rm_low | (u8::from(prefixes.rex_b()) << 3);
            let base_val = gprs[usize::from(base_reg)];
            let disp = match mod_bits {
                0b00 => 0u8,
                0b01 => 1u8,
                _ => 4u8,
            };
            (base_val, disp)
        };

        let disp_val = match disp_kind {
            0 => 0u64,
            1 => {
                let d8 = *bytes.get(pos)?;
                pos += 1;
                sign_ext_i8_to_u64(d8)
            }
            4 => {
                let d32 = [
                    *bytes.get(pos)?,
                    *bytes.get(pos + 1)?,
                    *bytes.get(pos + 2)?,
                    *bytes.get(pos + 3)?,
                ];
                pos += 4;
                sign_ext_i32_to_u64(d32)
            }
            _ => return None,
        };

        Some((base_sum.wrapping_add(disp_val), raw_reg, pos))
    }

    /// Resolve a byte GPR operand, honoring `x86_64` `AH/CH/DH/BH` (without
    /// REX) vs `SPL/BPL/SIL/DIL` (with REX) and `R8B..R15B` (with `REX.R`).
    #[inline]
    const fn decode_gpr8(raw_reg: u8, prefixes: Prefixes) -> (u8, bool) {
        if prefixes.has_rex() || raw_reg < 4 {
            let ext = if prefixes.rex_r() { 8 } else { 0 };
            (raw_reg | ext, false)
        } else {
            (raw_reg - 4, true)
        }
    }

    /// Decode the trailing immediate operand for `C6 /0` and `C7 /0`.
    fn read_store_imm(bytes: &[u8], pos: usize, spec: OpcodeSpec) -> Option<(u64, usize)> {
        match (spec.access_size, spec.imm_bytes) {
            (1, 1) => Some((u64::from(*bytes.get(pos)?), pos + 1)),
            (2, 2) => {
                let b = [*bytes.get(pos)?, *bytes.get(pos + 1)?];
                Some((u64::from(u16::from_le_bytes(b)), pos + 2))
            }
            (4, 4) => {
                let b = [
                    *bytes.get(pos)?,
                    *bytes.get(pos + 1)?,
                    *bytes.get(pos + 2)?,
                    *bytes.get(pos + 3)?,
                ];
                Some((u64::from(u32::from_le_bytes(b)), pos + 4))
            }
            (8, 4) => {
                let b = [
                    *bytes.get(pos)?,
                    *bytes.get(pos + 1)?,
                    *bytes.get(pos + 2)?,
                    *bytes.get(pos + 3)?,
                ];
                Some((sign_ext_i32_to_u64(b), pos + 4))
            }
            _ => None,
        }
    }

    /// Decode and validate a single `x86_64` load/store instruction at `RIP`.
    ///
    /// Enforces all safety invariants:
    /// - `computed_ea <= fault_host && fault_host < computed_ea + access_size`
    ///   (supports both single-page accesses and 2-page-straddling accesses
    ///   faulting on either half)
    /// - `op.is_write() == fault_is_write`
    /// - `computed_ea >= window_base` and access spans at most 2 adjacent 4 KiB pages
    /// - 16-byte alignment for `MOVAPS`/`MOVAPD`/`MOVDQA`
    /// - instruction length `<= 15` bytes
    pub(super) fn decode_x86_64_mem_insn(
        bytes: &[u8],
        gprs: &[u64; 16],
        fault_host: u64,
        fault_is_write: bool,
        guest_va: u64,
    ) -> Option<DecodedMemInsn> {
        let (prefixes, pos) = parse_prefixes(bytes)?;
        let (spec, pos) = decode_opcode(bytes, pos, prefixes)?;
        let (computed_ea, raw_reg, mut pos) = decode_modrm_ea(bytes, pos, prefixes, gprs)?;

        let full_reg = raw_reg | (u8::from(prefixes.rex_r()) << 3);
        let op = match spec.template {
            OpTemplate::LoadGpr8 => {
                let (gpr, high_byte) = decode_gpr8(raw_reg, prefixes);
                X86MemOp::LoadGpr8 { gpr, high_byte }
            }
            OpTemplate::LoadGpr16 => X86MemOp::LoadGpr16 { gpr: full_reg },
            OpTemplate::LoadGpr32 => X86MemOp::LoadGpr32 { gpr: full_reg },
            OpTemplate::LoadGpr64 => X86MemOp::LoadGpr64 { gpr: full_reg },
            OpTemplate::LoadGpr16ZeroExt8 => X86MemOp::LoadGpr16ZeroExt8 { gpr: full_reg },
            OpTemplate::LoadGpr64ZeroExt8 => X86MemOp::LoadGpr64ZeroExt8 { gpr: full_reg },
            OpTemplate::LoadGpr64ZeroExt16 => X86MemOp::LoadGpr64ZeroExt16 { gpr: full_reg },
            OpTemplate::LoadGpr16SignExt8 => X86MemOp::LoadGpr16SignExt8 { gpr: full_reg },
            OpTemplate::LoadGpr32SignExt8 => X86MemOp::LoadGpr32SignExt8 { gpr: full_reg },
            OpTemplate::LoadGpr64SignExt8 => X86MemOp::LoadGpr64SignExt8 { gpr: full_reg },
            OpTemplate::LoadGpr32SignExt16 => X86MemOp::LoadGpr32SignExt16 { gpr: full_reg },
            OpTemplate::LoadGpr64SignExt16 => X86MemOp::LoadGpr64SignExt16 { gpr: full_reg },
            OpTemplate::LoadGpr64SignExt32 => X86MemOp::LoadGpr64SignExt32 { gpr: full_reg },
            OpTemplate::StoreGpr8 => {
                let (gpr, high_byte) = decode_gpr8(raw_reg, prefixes);
                X86MemOp::StoreGpr8 { gpr, high_byte }
            }
            OpTemplate::StoreGpr => X86MemOp::StoreGpr { gpr: full_reg },
            OpTemplate::StoreImm => {
                // `C6 /0` and `C7 /0` require `ModRM.reg == 0`.
                if raw_reg != 0 {
                    return None;
                }
                let (value, next_pos) = read_store_imm(bytes, pos, spec)?;
                pos = next_pos;
                X86MemOp::StoreImm { value }
            }
            OpTemplate::LoadXmm => X86MemOp::LoadXmm {
                xmm: full_reg,
                zero_upper_ymm: prefixes.is_vex(),
            },
            OpTemplate::BroadcastXmm => X86MemOp::BroadcastXmm { xmm: full_reg },
            OpTemplate::InsertXmmLane => {
                let imm8 = *bytes.get(pos)?;
                pos += 1;
                let byte_offset = lane_byte_offset(imm8, spec.access_size)?;
                let src_xmm = if prefixes.is_vex() {
                    prefixes.vex_vvvv
                } else {
                    full_reg
                };
                X86MemOp::InsertXmmLane {
                    dst_xmm: full_reg,
                    src_xmm,
                    byte_offset,
                    zero_upper_ymm: prefixes.is_vex(),
                }
            }
            OpTemplate::StoreXmm => X86MemOp::StoreXmm {
                xmm: full_reg,
                byte_offset: 0,
            },
            OpTemplate::ExtractXmmLane => {
                let imm8 = *bytes.get(pos)?;
                pos += 1;
                let byte_offset = lane_byte_offset(imm8, spec.access_size)?;
                X86MemOp::StoreXmm {
                    xmm: full_reg,
                    byte_offset,
                }
            }
        };

        let access_size = u64::from(spec.access_size);
        let access_end = computed_ea.checked_add(access_size)?;
        let window_base = fault_host.checked_sub(guest_va)?;
        let access_guest_va = computed_ea.checked_sub(window_base)?;
        let access_guest_last = access_guest_va.checked_add(access_size - 1)?;
        let spans_at_most_two_pages = (access_guest_last >> 12) - (access_guest_va >> 12) <= 1;

        if pos > 15
            || computed_ea > fault_host
            || fault_host >= access_end
            || op.is_write() != fault_is_write
            || (spec.align16 && (computed_ea & 15) != 0)
            || !spans_at_most_two_pages
        {
            return None;
        }

        Some(DecodedMemInsn {
            insn_len: pos as u8,
            access_size: spec.access_size,
            op,
            computed_ea,
        })
    }

    /// Compute the lane byte offset (`0..16`) inside a 128-bit XMM register
    /// from an `imm8` lane selector and element width (`1`, `2`, `4`, or `8`).
    #[inline]
    const fn lane_byte_offset(imm8: u8, elem_size: u8) -> Option<u8> {
        match elem_size {
            1 => Some(imm8 & 15),
            2 => Some((imm8 & 7) * 2),
            4 => Some((imm8 & 3) * 4),
            8 => Some((imm8 & 1) * 8),
            _ => None,
        }
    }

    /// Populate `out[..insn.access_size]` with the bytes to write for a decoded
    /// store instruction. Returns `None` if an XMM source register is required
    /// but unavailable.
    pub(super) fn prepare_decoded_store(
        insn: DecodedMemInsn,
        gprs: &[u64; 16],
        read_xmm: impl FnOnce(u8) -> Option<[u8; 16]>,
        out: &mut [u8; 16],
    ) -> Option<()> {
        let len = usize::from(insn.access_size);
        match insn.op {
            X86MemOp::StoreGpr8 { gpr, high_byte } => {
                let v = gprs[usize::from(gpr)];
                out[0] = if high_byte {
                    ((v >> 8) & 0xFF) as u8
                } else {
                    (v & 0xFF) as u8
                };
                Some(())
            }
            X86MemOp::StoreGpr { gpr } => {
                let raw = gprs[usize::from(gpr)].to_le_bytes();
                out[..len].copy_from_slice(&raw[..len]);
                Some(())
            }
            X86MemOp::StoreImm { value } => {
                let raw = value.to_le_bytes();
                out[..len].copy_from_slice(&raw[..len]);
                Some(())
            }
            X86MemOp::StoreXmm { xmm, byte_offset } => {
                let off = usize::from(byte_offset);
                let v = read_xmm(xmm)?;
                out[..len].copy_from_slice(&v[off..off + len]);
                Some(())
            }
            _ => None,
        }
    }

    /// Apply a decoded GPR load (`MOV`/`MOVZX`/`MOVSX`/`MOVSXD`) to `gprs`.
    fn apply_decoded_gpr_load(op: X86MemOp, loaded: &[u8; 16], gprs: &mut [u64; 16]) -> bool {
        match op {
            X86MemOp::LoadGpr8 { gpr, high_byte } => {
                let idx = usize::from(gpr);
                let byte = loaded[0];
                if high_byte {
                    gprs[idx] = (gprs[idx] & !0xFF00) | (u64::from(byte) << 8);
                } else {
                    gprs[idx] = (gprs[idx] & !0x00FF) | u64::from(byte);
                }
                true
            }
            X86MemOp::LoadGpr16 { gpr } => {
                let idx = usize::from(gpr);
                let val = u16::from_le_bytes([loaded[0], loaded[1]]);
                gprs[idx] = (gprs[idx] & !0xFFFF) | u64::from(val);
                true
            }
            X86MemOp::LoadGpr32 { gpr } => {
                let val = u32::from_le_bytes([loaded[0], loaded[1], loaded[2], loaded[3]]);
                gprs[usize::from(gpr)] = u64::from(val);
                true
            }
            X86MemOp::LoadGpr64 { gpr } => {
                let val = u64::from_le_bytes([
                    loaded[0], loaded[1], loaded[2], loaded[3], loaded[4], loaded[5], loaded[6],
                    loaded[7],
                ]);
                gprs[usize::from(gpr)] = val;
                true
            }
            X86MemOp::LoadGpr16ZeroExt8 { gpr } => {
                let idx = usize::from(gpr);
                gprs[idx] = (gprs[idx] & !0xFFFF) | u64::from(loaded[0]);
                true
            }
            X86MemOp::LoadGpr64ZeroExt8 { gpr } => {
                gprs[usize::from(gpr)] = u64::from(loaded[0]);
                true
            }
            X86MemOp::LoadGpr64ZeroExt16 { gpr } => {
                let val = u16::from_le_bytes([loaded[0], loaded[1]]);
                gprs[usize::from(gpr)] = u64::from(val);
                true
            }
            X86MemOp::LoadGpr16SignExt8 { gpr } => {
                let idx = usize::from(gpr);
                gprs[idx] = (gprs[idx] & !0xFFFF) | u64::from(sign_ext_i8_to_u16(loaded[0]));
                true
            }
            X86MemOp::LoadGpr32SignExt8 { gpr } => {
                gprs[usize::from(gpr)] = sign_ext_i8_to_u32_zext64(loaded[0]);
                true
            }
            X86MemOp::LoadGpr64SignExt8 { gpr } => {
                gprs[usize::from(gpr)] = sign_ext_i8_to_u64(loaded[0]);
                true
            }
            X86MemOp::LoadGpr32SignExt16 { gpr } => {
                gprs[usize::from(gpr)] = sign_ext_i16_to_u32_zext64(loaded[0], loaded[1]);
                true
            }
            X86MemOp::LoadGpr64SignExt16 { gpr } => {
                gprs[usize::from(gpr)] = sign_ext_i16_to_u64(loaded[0], loaded[1]);
                true
            }
            X86MemOp::LoadGpr64SignExt32 { gpr } => {
                let raw = [loaded[0], loaded[1], loaded[2], loaded[3]];
                gprs[usize::from(gpr)] = sign_ext_i32_to_u64(raw);
                true
            }
            _ => false,
        }
    }

    /// Apply loaded bytes `loaded[..insn.access_size]` to the destination GPR
    /// or XMM register according to `x86_64` architectural semantics.
    pub(super) fn apply_decoded_load(
        insn: DecodedMemInsn,
        loaded: &[u8; 16],
        gprs: &mut [u64; 16],
        read_xmm: impl FnOnce(u8) -> Option<[u8; 16]>,
        write_xmm: impl FnOnce(u8, [u8; 16], bool) -> bool,
    ) -> bool {
        match insn.op {
            X86MemOp::LoadXmm {
                xmm,
                zero_upper_ymm,
            } => {
                // Memory loads of 4 bytes (`(V)MOVSS`/`(V)MOVD`) and 8 bytes
                // (`(V)MOVSD`/`(V)MOVQ`) zero upper XMM lanes; VEX also zeroes YMM[255:128].
                let mut val = [0u8; 16];
                let len = usize::from(insn.access_size);
                val[..len].copy_from_slice(&loaded[..len]);
                write_xmm(xmm, val, zero_upper_ymm)
            }
            X86MemOp::BroadcastXmm { xmm } => {
                let mut val = [0u8; 16];
                let step = usize::from(insn.access_size);
                for chunk in val.chunks_exact_mut(step) {
                    chunk.copy_from_slice(&loaded[..step]);
                }
                write_xmm(xmm, val, true)
            }
            X86MemOp::InsertXmmLane {
                dst_xmm,
                src_xmm,
                byte_offset,
                zero_upper_ymm,
            } => {
                let Some(mut val) = read_xmm(src_xmm) else {
                    return false;
                };
                let off = usize::from(byte_offset);
                let len = usize::from(insn.access_size);
                val[off..off + len].copy_from_slice(&loaded[..len]);
                write_xmm(dst_xmm, val, zero_upper_ymm)
            }
            op => apply_decoded_gpr_load(op, loaded, gprs),
        }
    }
}

/// Read up to 15 instruction bytes starting at `rip` without risking a fault
/// when `rip` sits within 14 bytes of a page boundary.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn read_insn_bytes_at_rip(rip: u64, out: &mut [u8; 15]) -> usize {
    if rip == 0 {
        return 0;
    }
    let page_rem = (4096 - (rip & 0xFFF)) as usize;
    if page_rem >= 15 {
        // SAFETY: `rip` is the currently-executing instruction that just
        // faulted, so its enclosing 4 KiB page is mapped and readable.
        unsafe {
            core::ptr::copy_nonoverlapping(rip as *const u8, out.as_mut_ptr(), 15);
        }
        return 15;
    }
    // SAFETY: `[rip, rip + page_rem)` lies strictly inside `rip`'s executing page.
    unsafe {
        core::ptr::copy_nonoverlapping(rip as *const u8, out.as_mut_ptr(), page_rem);
    }
    let tail = 15 - page_rem;
    if let Some(next_page) = rip.checked_add(page_rem as u64) {
        if is_host_readable(next_page, tail) {
            // SAFETY: `is_host_readable` verified `[next_page, next_page + tail)`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    next_page as *const u8,
                    out.as_mut_ptr().add(page_rem),
                    tail,
                );
            }
            return 15;
        }
    }
    page_rem
}

/// Reset the per-thread sub-page streak if it is currently tracking `page`.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
#[inline]
fn reset_subpage_streak(page: u64, last_page: u64) {
    if last_page == page {
        let _ = SUBPAGE_STREAK.try_with(|c| c.set((0, 0, SUBPAGE_STREAK_KIND_OTHER)));
    }
}

/// Streak limit for an incoming fault given whether the current fault is a
/// write and the kind of the previous emulated fault on the same page.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
#[inline]
const fn subpage_streak_limit(is_write: bool, prev_kind: u8) -> u32 {
    if is_write && prev_kind == SUBPAGE_STREAK_KIND_DISJOINT_WRITE {
        SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT
    } else if !is_write && prev_kind == SUBPAGE_STREAK_KIND_DISJOINT_READ {
        SUBPAGE_DISJOINT_READ_STREAK_LIMIT
    } else {
        SUBPAGE_STREAK_LIMIT
    }
}

/// Advance the per-thread sub-page streak for `page`.
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
#[inline]
fn bump_subpage_streak(page: u64, last_page: u64, streak: u32, kind: u8) {
    let next_streak = if last_page == page {
        streak.saturating_add(1)
    } else {
        1
    };
    let _ = SUBPAGE_STREAK.try_with(|c| c.set((page, next_streak, kind)));
}

/// Shared sub-page emulation driver invoked from the OS fault handler on
/// `x86_64` (Linux and Windows).
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
#[allow(clippy::too_many_arguments)]
fn try_emulate_subpage_common(
    fault_host: u64,
    is_write: bool,
    rip: u64,
    gprs: &mut [u64; 16],
    has_xmm: bool,
    read_xmm: impl Fn(u8) -> Option<[u8; 16]>,
    write_xmm: impl FnOnce(u8, [u8; 16], bool) -> bool,
) -> Option<u8> {
    use ryujinx_memory::tracking::SubPageEmulateOutcome;
    use x86_64_subpage::{apply_decoded_load, decode_x86_64_mem_insn, prepare_decoded_store};

    let (window_base, window_span, fault_guest_va, consult) = lookup_subpage_consult(fault_host)?;
    if !consult.is_read_protected(fault_guest_va) {
        return None;
    }

    let page = fault_guest_va & !0xFFF;
    let (last_page, streak, prev_kind) =
        SUBPAGE_STREAK
            .try_with(Cell::get)
            .unwrap_or((0, 0, SUBPAGE_STREAK_KIND_OTHER));
    if last_page == page && streak >= subpage_streak_limit(is_write, prev_kind) {
        let _ = SUBPAGE_STREAK.try_with(|c| c.set((0, 0, SUBPAGE_STREAK_KIND_OTHER)));
        SUBPAGE_CAP.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let mut insn_buf = [0u8; 15];
    let insn_avail = read_insn_bytes_at_rip(rip, &mut insn_buf);
    let insn_slice = &insn_buf[..insn_avail];
    let note_miss = || {
        reset_subpage_streak(page, last_page);
        record_subpage_decode_miss(insn_slice);
        SUBPAGE_DECODE_MISS.fetch_add(1, Ordering::Relaxed);
    };
    let Some(insn) = decode_x86_64_mem_insn(insn_slice, gprs, fault_host, is_write, fault_guest_va)
    else {
        note_miss();
        return None;
    };

    let Some(access_guest_va) = insn.computed_ea.checked_sub(window_base) else {
        note_miss();
        return None;
    };
    if access_guest_va
        .checked_add(u64::from(insn.access_size))
        .is_none_or(|end| end > window_span)
        || (insn.op.uses_xmm() && !has_xmm)
    {
        note_miss();
        return None;
    }

    let mut io_buf = [0u8; 16];
    let access_len = usize::from(insn.access_size);
    if is_write && prepare_decoded_store(insn, gprs, &read_xmm, &mut io_buf).is_none() {
        note_miss();
        return None;
    }

    match consult.emulate(access_guest_va, is_write, &mut io_buf[..access_len]) {
        SubPageEmulateOutcome::EmulatedRead => {
            if !apply_decoded_load(insn, &io_buf, gprs, &read_xmm, write_xmm) {
                record_subpage_decode_miss(insn_slice);
                SUBPAGE_DECODE_MISS.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            bump_subpage_streak(page, last_page, streak, SUBPAGE_STREAK_KIND_DISJOINT_READ);
            SUBPAGE_EMU_READ.fetch_add(1, Ordering::Relaxed);
            Some(insn.insn_len)
        }
        SubPageEmulateOutcome::EmulatedWrite => {
            bump_subpage_streak(page, last_page, streak, SUBPAGE_STREAK_KIND_DISJOINT_WRITE);
            SUBPAGE_EMU_WRITE.fetch_add(1, Ordering::Relaxed);
            Some(insn.insn_len)
        }
        SubPageEmulateOutcome::EmulatedWriteHit => {
            bump_subpage_streak(page, last_page, streak, SUBPAGE_STREAK_KIND_OTHER);
            SUBPAGE_EMU_WRITE_HIT.fetch_add(1, Ordering::Relaxed);
            Some(insn.insn_len)
        }
        SubPageEmulateOutcome::AlreadyCompleted => {
            reset_subpage_streak(page, last_page);
            SUBPAGE_ALREADY_DONE.fetch_add(1, Ordering::Relaxed);
            None
        }
        SubPageEmulateOutcome::MustFlush => {
            reset_subpage_streak(page, last_page);
            SUBPAGE_MUST_FLUSH.fetch_add(1, Ordering::Relaxed);
            None
        }
        SubPageEmulateOutcome::NotApplicable => None,
    }
}

/// Convert a non-negative Linux `libc::REG_*` constant to a `gregs` array index.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::cast_sign_loss)]
const fn linux_reg_idx(reg: c_int) -> usize {
    reg as usize
}

/// Linux `x86_64` `ucontext_t` architectural GPR mapping (`0..16` = `RAX..R15`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LINUX_GREG_MAP: [usize; 16] = [
    linux_reg_idx(libc::REG_RAX),
    linux_reg_idx(libc::REG_RCX),
    linux_reg_idx(libc::REG_RDX),
    linux_reg_idx(libc::REG_RBX),
    linux_reg_idx(libc::REG_RSP),
    linux_reg_idx(libc::REG_RBP),
    linux_reg_idx(libc::REG_RSI),
    linux_reg_idx(libc::REG_RDI),
    linux_reg_idx(libc::REG_R8),
    linux_reg_idx(libc::REG_R9),
    linux_reg_idx(libc::REG_R10),
    linux_reg_idx(libc::REG_R11),
    linux_reg_idx(libc::REG_R12),
    linux_reg_idx(libc::REG_R13),
    linux_reg_idx(libc::REG_R14),
    linux_reg_idx(libc::REG_R15),
];

/// Return `(xstate_bv_ptr, extended_size)` inside a Linux glibc `_libc_fpstate`
/// signal frame when XSAVE metadata (`FP_XSTATE_MAGIC1`) is present.
#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[allow(clippy::cast_ptr_alignment)]
const unsafe fn linux_xstate_info(fp: *mut libc::_libc_fpstate) -> Option<(*mut u64, u32)> {
    const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
    const SW_RESERVED_OFF: usize = 464;
    const XSTATE_HEADER_OFF: usize = 512;

    let base = fp.cast::<u8>();
    // SAFETY: `_libc_fpstate` is 512 bytes; `sw_reserved` occupies offsets 464..512.
    let magic1 = unsafe { base.add(SW_RESERVED_OFF).cast::<u32>().read_unaligned() };
    if magic1 != FP_XSTATE_MAGIC1 {
        return None;
    }
    // SAFETY: `sw_reserved.extended_size` sits at offset 468 within the 512-byte header.
    let ext_size = unsafe { base.add(SW_RESERVED_OFF + 4).cast::<u32>().read_unaligned() };
    if ext_size < 520 {
        return None;
    }
    // SAFETY: `ext_size >= 520` guarantees `xstate_header.xfeatures` at offset 512..520.
    Some((
        unsafe { base.add(XSTATE_HEADER_OFF).cast::<u64>() },
        ext_size,
    ))
}

/// Read `xmm[idx]` from a Linux glibc `_libc_fpstate` signal frame, honoring
/// `xstate_bv` SSE init-state elision.
#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
unsafe fn linux_read_xmm(fp_ptr: *mut libc::_libc_fpstate, idx: u8) -> Option<[u8; 16]> {
    const XFEATURE_MASK_SSE: u64 = 1 << 1;
    if fp_ptr.is_null() || idx >= 16 {
        return None;
    }
    // SAFETY: `fp_ptr` is non-null; `linux_xstate_info` validates size.
    if let Some((bv_ptr, _)) = unsafe { linux_xstate_info(fp_ptr) } {
        // SAFETY: `bv_ptr` points to `xstate_header.xfeatures` in the sigframe.
        if (unsafe { bv_ptr.read_unaligned() } & XFEATURE_MASK_SSE) == 0 {
            return Some([0u8; 16]);
        }
    }
    // SAFETY: `idx < 16` indexes `_libc_fpstate._xmm: [_libc_xmmreg; 16]`.
    let elem = unsafe { (*fp_ptr)._xmm[usize::from(idx)].element };
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&elem[0].to_le_bytes());
    out[4..8].copy_from_slice(&elem[1].to_le_bytes());
    out[8..12].copy_from_slice(&elem[2].to_le_bytes());
    out[12..16].copy_from_slice(&elem[3].to_le_bytes());
    Some(out)
}

/// Write `xmm[idx]` into a Linux glibc `_libc_fpstate` signal frame, setting
/// `xstate_bv`'s SSE bit (after zeroing the other 15 slots if previously
/// elided) and, when `zero_upper_ymm` is `true` (128-bit VEX loads), zeroing
/// `YMM[idx][255:128]` in the standard uncompacted `_ymmh_state` area at
/// offset `576 + idx * 16`.
#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
unsafe fn linux_write_xmm(
    fp_ptr: *mut libc::_libc_fpstate,
    idx: u8,
    val: [u8; 16],
    zero_upper_ymm: bool,
) -> bool {
    const XFEATURE_MASK_SSE: u64 = 1 << 1;
    const XFEATURE_MASK_AVX: u64 = 1 << 2;
    const XCOMP_BV_OFF: usize = 520;
    const YMMH_OFF: usize = 576;
    const YMMH_MIN_EXT_SIZE: u32 = 576 + 256;

    if fp_ptr.is_null() || idx >= 16 {
        return false;
    }
    // SAFETY: `fp_ptr` is non-null; validate AVX upper-half layout before any mutation.
    if let Some((bv_ptr, ext_size)) = unsafe { linux_xstate_info(fp_ptr) } {
        // SAFETY: `bv_ptr` points to `xstate_header.xfeatures` in the sigframe.
        let mut bv = unsafe { bv_ptr.read_unaligned() };
        let clear_upper_ymm = zero_upper_ymm && (bv & XFEATURE_MASK_AVX) != 0;
        if clear_upper_ymm {
            if ext_size < YMMH_MIN_EXT_SIZE {
                return false;
            }
            let base = fp_ptr.cast::<u8>();
            // SAFETY: `ext_size >= 832` covers `xcomp_bv` (520..528) and `_ymmh_state`
            // (576..832) in Linux's standard uncompacted XSAVE signal frame.
            let xcomp_bv = unsafe { base.add(XCOMP_BV_OFF).cast::<u64>().read_unaligned() };
            if (xcomp_bv & (1u64 << 63)) != 0 {
                return false;
            }
            // SAFETY: `idx < 16`, so `576 + idx * 16 + 16 <= 832 <= ext_size`.
            unsafe {
                core::ptr::write_bytes(base.add(YMMH_OFF + usize::from(idx) * 16), 0, 16);
            }
        }
        if (bv & XFEATURE_MASK_SSE) == 0 {
            bv |= XFEATURE_MASK_SSE;
            // SAFETY: `_xmm` is a 16-element array in `fp_ptr`.
            unsafe {
                for reg in &mut (*fp_ptr)._xmm {
                    reg.element = [0; 4];
                }
                bv_ptr.write_unaligned(bv);
            }
        }
    }
    let elem = [
        u32::from_le_bytes([val[0], val[1], val[2], val[3]]),
        u32::from_le_bytes([val[4], val[5], val[6], val[7]]),
        u32::from_le_bytes([val[8], val[9], val[10], val[11]]),
        u32::from_le_bytes([val[12], val[13], val[14], val[15]]),
    ];
    // SAFETY: `idx < 16` indexes `_libc_fpstate._xmm`.
    unsafe {
        (*fp_ptr)._xmm[usize::from(idx)].element = elem;
    }
    true
}

/// Attempt sub-page fault emulation on Linux `x86_64`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn try_emulate_subpage_linux(fault_host: u64, is_write: bool, ctx: *mut c_void) -> bool {
    if ctx.is_null() {
        return false;
    }
    let uc = ctx.cast::<libc::ucontext_t>();
    let mut gprs = [0u64; 16];
    let rip = {
        // SAFETY: Linux delivers a valid `ucontext_t*` to SA_SIGINFO handlers.
        let gregs = unsafe { &(*uc).uc_mcontext.gregs };
        for (dst, &slot) in gprs.iter_mut().zip(&LINUX_GREG_MAP) {
            *dst = u64::from_ne_bytes(gregs[slot].to_ne_bytes());
        }
        u64::from_ne_bytes(gregs[linux_reg_idx(libc::REG_RIP)].to_ne_bytes())
    };
    let saved_gprs = gprs;

    #[cfg(target_env = "gnu")]
    let fp_ptr = {
        // SAFETY: `uc` is valid for the duration of the signal handler.
        unsafe { (*uc).uc_mcontext.fpregs }
    };
    #[cfg(target_env = "gnu")]
    let has_xmm = !fp_ptr.is_null();
    #[cfg(not(target_env = "gnu"))]
    let has_xmm = false;

    let read_xmm = |idx: u8| -> Option<[u8; 16]> {
        #[cfg(target_env = "gnu")]
        {
            // SAFETY: `fp_ptr` came from the current signal frame's `ucontext_t`.
            unsafe { linux_read_xmm(fp_ptr, idx) }
        }
        #[cfg(not(target_env = "gnu"))]
        {
            let _ = idx;
            None
        }
    };

    let write_xmm = |idx: u8, val: [u8; 16], zero_upper_ymm: bool| -> bool {
        #[cfg(target_env = "gnu")]
        {
            // SAFETY: `fp_ptr` came from the current signal frame's `ucontext_t`.
            unsafe { linux_write_xmm(fp_ptr, idx, val, zero_upper_ymm) }
        }
        #[cfg(not(target_env = "gnu"))]
        {
            let _ = (idx, val, zero_upper_ymm);
            false
        }
    };

    let Some(insn_len) = try_emulate_subpage_common(
        fault_host, is_write, rip, &mut gprs, has_xmm, read_xmm, write_xmm,
    ) else {
        return false;
    };

    // Commit any updated GPR and advance RIP past the emulated instruction.
    // SAFETY: `uc` is a valid mutable `ucontext_t*` owned by this signal frame.
    let gregs = unsafe { &mut (*uc).uc_mcontext.gregs };
    for ((&cur, &saved), &slot) in gprs.iter().zip(&saved_gprs).zip(&LINUX_GREG_MAP) {
        if cur != saved {
            gregs[slot] = i64::from_ne_bytes(cur.to_ne_bytes());
        }
    }
    let next_rip = rip.wrapping_add(u64::from(insn_len));
    gregs[linux_reg_idx(libc::REG_RIP)] = i64::from_ne_bytes(next_rip.to_ne_bytes());
    true
}

/// Read `xmm[idx]` from a Windows `x86_64` `CONTEXT` when floating-point state
/// is populated.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn windows_read_xmm(
    ctx_ptr: *const windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
    has_xmm: bool,
    idx: u8,
) -> Option<[u8; 16]> {
    if ctx_ptr.is_null() || !has_xmm || idx >= 16 {
        return None;
    }
    // SAFETY: `ctx_ptr` is a valid VEH `CONTEXT`, `CONTEXT_0` overlays
    // `FltSave` and `Anonymous` (`Xmm0..Xmm15`) at identical offsets on
    // `x86_64`, and `CONTEXT_FLOATING_POINT_BIT` is set.
    let m = unsafe {
        let regs = &(*ctx_ptr).Anonymous.Anonymous;
        match idx {
            0 => regs.Xmm0,
            1 => regs.Xmm1,
            2 => regs.Xmm2,
            3 => regs.Xmm3,
            4 => regs.Xmm4,
            5 => regs.Xmm5,
            6 => regs.Xmm6,
            7 => regs.Xmm7,
            8 => regs.Xmm8,
            9 => regs.Xmm9,
            10 => regs.Xmm10,
            11 => regs.Xmm11,
            12 => regs.Xmm12,
            13 => regs.Xmm13,
            14 => regs.Xmm14,
            _ => regs.Xmm15,
        }
    };
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&m.Low.to_le_bytes());
    out[8..16].copy_from_slice(&u64::from_ne_bytes(m.High.to_ne_bytes()).to_le_bytes());
    Some(out)
}

/// Write `xmm[idx]` into a Windows `x86_64` `CONTEXT`.
///
/// Standard Windows `CONTEXT` (without `CONTEXT_EX` / `LocateXStateFeature`)
/// exposes only the 128-bit `Xmm0..Xmm15` view; guest `AArch64` NEON code uses
/// 128-bit vectors exclusively, so `zero_upper_ymm` is a documented no-op here.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn windows_write_xmm(
    ctx_ptr: *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
    has_xmm: bool,
    idx: u8,
    val: [u8; 16],
    zero_upper_ymm: bool,
) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::M128A;
    let _ = zero_upper_ymm;
    if ctx_ptr.is_null() || !has_xmm || idx >= 16 {
        return false;
    }
    let low = u64::from_le_bytes([
        val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
    ]);
    let high_u64 = u64::from_le_bytes([
        val[8], val[9], val[10], val[11], val[12], val[13], val[14], val[15],
    ]);
    let m = M128A {
        Low: low,
        High: i64::from_ne_bytes(high_u64.to_ne_bytes()),
    };
    // SAFETY: `CONTEXT_FLOATING_POINT_BIT` is set and `ctx_ptr` is exclusively
    // owned by this VEH callback with no live references across this call.
    unsafe {
        let regs = &mut (*ctx_ptr).Anonymous.Anonymous;
        match idx {
            0 => regs.Xmm0 = m,
            1 => regs.Xmm1 = m,
            2 => regs.Xmm2 = m,
            3 => regs.Xmm3 = m,
            4 => regs.Xmm4 = m,
            5 => regs.Xmm5 = m,
            6 => regs.Xmm6 = m,
            7 => regs.Xmm7 = m,
            8 => regs.Xmm8 = m,
            9 => regs.Xmm9 = m,
            10 => regs.Xmm10 = m,
            11 => regs.Xmm11 = m,
            12 => regs.Xmm12 = m,
            13 => regs.Xmm13 = m,
            14 => regs.Xmm14 = m,
            _ => regs.Xmm15 = m,
        }
    }
    true
}

/// Attempt sub-page fault emulation on Windows `x86_64`.
#[cfg(all(windows, target_arch = "x86_64"))]
fn try_emulate_subpage_windows(
    fault_host: u64,
    is_write: bool,
    ctx_ptr: *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
) -> bool {
    const CONTEXT_FLOATING_POINT_BIT: u32 = 0x0000_0008;

    if ctx_ptr.is_null() {
        return false;
    }
    let (mut gprs, rip, has_xmm) = {
        // SAFETY: Windows passes a valid `CONTEXT*` to VEH callbacks; this
        // shared borrow ends before `try_emulate_subpage_common` runs.
        let ctx = unsafe { &*ctx_ptr };
        let gprs: [u64; 16] = [
            ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9,
            ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
        ];
        let has_xmm = (ctx.ContextFlags & CONTEXT_FLOATING_POINT_BIT) != 0;
        (gprs, ctx.Rip, has_xmm)
    };
    let saved_gprs = gprs;

    let Some(insn_len) = try_emulate_subpage_common(
        fault_host,
        is_write,
        rip,
        &mut gprs,
        has_xmm,
        // SAFETY: `ctx_ptr` is valid for the duration of the VEH callback and
        // no Rust references to `*ctx_ptr` are live while this runs.
        |idx| unsafe { windows_read_xmm(ctx_ptr, has_xmm, idx) },
        // SAFETY: same as above; `read_xmm` and `write_xmm` do not overlap.
        |idx, val, zero_upper_ymm| unsafe {
            windows_write_xmm(ctx_ptr, has_xmm, idx, val, zero_upper_ymm)
        },
    ) else {
        return false;
    };

    // SAFETY: `try_emulate_subpage_common` has returned; commit updated GPRs
    // and advance `Rip` on the unique VEH `CONTEXT`.
    let ctx = unsafe { &mut *ctx_ptr };
    if gprs != saved_gprs {
        ctx.Rax = gprs[0];
        ctx.Rcx = gprs[1];
        ctx.Rdx = gprs[2];
        ctx.Rbx = gprs[3];
        ctx.Rsp = gprs[4];
        ctx.Rbp = gprs[5];
        ctx.Rsi = gprs[6];
        ctx.Rdi = gprs[7];
        ctx.R8 = gprs[8];
        ctx.R9 = gprs[9];
        ctx.R10 = gprs[10];
        ctx.R11 = gprs[11];
        ctx.R12 = gprs[12];
        ctx.R13 = gprs[13];
        ctx.R14 = gprs[14];
        ctx.R15 = gprs[15];
    }
    ctx.Rip = rip.wrapping_add(u64::from(insn_len));
    true
}

/// Emit the guest-fault report with a single low-level stderr write.
fn report(is_sigbus: bool, guest_va: u64, host_addr: u64, pc: u64, write: Option<bool>) {
    let mut buf = SigBuf::new();
    buf.push(b"\n[guest-fault] ");
    buf.push(if is_sigbus { b"SIGBUS " } else { b"SIGSEGV " });
    buf.push(match write {
        Some(true) => b"write",
        Some(false) => b"read",
        None => b"access",
    });
    buf.push(b" at guest VA ");
    buf.push_hex(guest_va);
    buf.push(b" (host ");
    buf.push_hex(host_addr);
    buf.push(b") while executing block at guest PC ");
    buf.push_hex(pc);
    buf.push(b"\n");
    buf.flush();
}

/// A fixed-capacity, allocation-free byte buffer for assembling the report in a
/// signal handler. Overflowing bytes are dropped rather than allocating.
struct SigBuf {
    bytes: [u8; 192],
    len: usize,
}

impl SigBuf {
    const fn new() -> Self {
        Self {
            bytes: [0; 192],
            len: 0,
        }
    }

    /// Append a byte slice, truncating at capacity.
    fn push(&mut self, s: &[u8]) {
        for &b in s {
            if self.len < self.bytes.len() {
                self.bytes[self.len] = b;
                self.len += 1;
            }
        }
    }

    /// Append `value` as decimal (used for register indices `0..=31`).
    fn push_dec(&mut self, value: u64) {
        if value >= 10 {
            self.push_dec(value / 10);
        }
        let digit = (value % 10) as u8;
        self.push(&[b'0' + digit]);
    }

    /// Append `value` as `0x`-prefixed lowercase hex (leading zeros trimmed).
    fn push_hex(&mut self, value: u64) {
        self.push(b"0x");
        let mut started = false;
        for shift in (0..16).rev() {
            let nibble = ((value >> (shift * 4)) & 0xf) as u8;
            if nibble != 0 || started || shift == 0 {
                started = true;
                let c = if nibble < 10 {
                    b'0' + nibble
                } else {
                    b'a' + (nibble - 10)
                };
                self.push(&[c]);
            }
        }
    }

    /// Write the assembled bytes to stderr.
    fn flush(&self) {
        #[cfg(unix)]
        // SAFETY: `write(2)` of a valid pointer/length to stderr (fd 2) is
        // async-signal-safe.
        unsafe {
            libc::write(2, self.bytes.as_ptr().cast(), self.len);
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::Storage::FileSystem::WriteFile;
            use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
            // SAFETY: writes directly to the stderr Win32 handle with no heap allocation.
            unsafe {
                let handle = GetStdHandle(STD_ERROR_HANDLE);
                if !handle.is_null() && handle != INVALID_HANDLE_VALUE {
                    let mut written: u32 = 0;
                    WriteFile(
                        handle,
                        self.bytes.as_ptr(),
                        self.len as u32,
                        &raw mut written,
                        core::ptr::null_mut(),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GUEST_BASE, GUEST_SPAN};
    use super::{
        SigBuf, TrackingConsult, classify_guest_fault, consult_tracking, is_host_readable,
        record_window, register_tracking_consult, set_current_guest_pc,
    };
    use core::sync::atomic::Ordering;

    /// Every live window is consulted whether or not it is the primary one, and
    /// a dropped owner stops claiming faults immediately.
    #[test]
    fn faults_reach_the_owning_window_until_it_is_dropped() {
        use std::sync::Arc;

        // Address ranges no real reservation in this process occupies.
        const OLDER: u64 = 0xFFFF_1000_0000_0000;
        const NEWER: u64 = 0xFFFF_2000_0000_0000;
        const SPAN: u64 = 0x10_0000;
        let claims = |expected_va: u64| -> Arc<TrackingConsult> {
            Arc::new(move |va, size, write| va == expected_va && size == 1 && write)
        };
        let older = claims(0x1234);
        let newer = claims(0x5678);
        register_tracking_consult(OLDER, SPAN, &older);
        register_tracking_consult(NEWER, SPAN, &newer);

        assert!(consult_tracking(NEWER + 0x5678, true));
        assert!(!consult_tracking(NEWER + 0x5678, false), "not claimed");
        assert!(consult_tracking(OLDER + 0x1234, true));
        assert!(!consult_tracking(NEWER + SPAN, true), "past the window");

        drop(newer);
        assert!(!consult_tracking(NEWER + 0x5678, true));
        assert!(consult_tracking(OLDER + 0x1234, true));
    }

    #[test]
    fn classifies_a_null_dereference_as_guest_va_zero() {
        let base = 0x7f00_0000_0000;
        let span = 0x80_0000_0000;
        // A guest null deref reads near host `base` -- e.g. `[null + 4]`.
        assert_eq!(classify_guest_fault(base + 4, base, span), Some(4));
        assert_eq!(classify_guest_fault(base, base, span), Some(0));
    }

    #[test]
    fn classifies_an_in_window_fault_to_its_guest_va() {
        let base = 0x7f00_0000_0000;
        let span = 0x80_0000_0000;
        let va = 0x1234_5678;
        assert_eq!(classify_guest_fault(base + va, base, span), Some(va));
        // The last byte of the window is in range; one past the end is not.
        assert_eq!(
            classify_guest_fault(base + span - 1, base, span),
            Some(span - 1)
        );
        assert_eq!(classify_guest_fault(base + span, base, span), None);
    }

    #[test]
    fn rejects_faults_outside_the_window() {
        let base = 0x7f00_0000_0000;
        let span = 0x80_0000_0000;
        // Below the base (a genuine host bug -- small/null host pointer).
        assert_eq!(classify_guest_fault(0x40, base, span), None);
        assert_eq!(classify_guest_fault(base - 1, base, span), None);
        // No window recorded yet.
        assert_eq!(classify_guest_fault(0x40, 0, 0), None);
    }

    #[test]
    fn span_overflow_does_not_panic_and_rejects() {
        // A base+span that overflows u64 must not wrap into a false positive.
        assert_eq!(classify_guest_fault(0, u64::MAX, u64::MAX), None);
    }

    #[test]
    fn record_window_stores_the_classification_bounds() {
        record_window(0xdead_0000, 0x1000);
        assert_eq!(GUEST_BASE.load(Ordering::Relaxed), 0xdead_0000);
        assert_eq!(GUEST_SPAN.load(Ordering::Relaxed), 0x1000);
        assert_eq!(
            classify_guest_fault(0xdead_0004, 0xdead_0000, 0x1000),
            Some(4)
        );
    }

    #[test]
    fn current_guest_pc_round_trips_on_this_thread() {
        set_current_guest_pc(0x0cf1_a3b0);
        super::CURRENT_GUEST_PC.with(|c| assert_eq!(c.get(), 0x0cf1_a3b0));
    }

    #[test]
    fn hex_formatting_trims_leading_zeros_but_keeps_zero() {
        let mut buf = SigBuf::new();
        buf.push_hex(0);
        assert_eq!(&buf.bytes[..buf.len], b"0x0");

        let mut buf = SigBuf::new();
        buf.push_hex(0x0cf1_a3b0);
        assert_eq!(&buf.bytes[..buf.len], b"0xcf1a3b0");

        let mut buf = SigBuf::new();
        buf.push_hex(u64::MAX);
        assert_eq!(&buf.bytes[..buf.len], b"0xffffffffffffffff");
    }

    #[test]
    fn sigbuf_truncates_at_capacity_without_panicking() {
        let mut buf = SigBuf::new();
        for _ in 0..100 {
            buf.push(b"0123456789");
        }
        assert_eq!(buf.len, buf.bytes.len());
    }

    #[test]
    fn is_host_readable_accepts_stack_and_heap_and_rejects_null_and_inaccessible_pages() {
        #[cfg(unix)]
        {
            let stack_probe = 0x1234_5678u64;
            // Before pipe initialization (or with invalid fds), fails closed.
            assert!(!super::is_host_readable_with_pipe(
                -1,
                -1,
                (&raw const stack_probe) as u64,
                8
            ));
            super::init_probe_pipe();
        }

        // Readable stack memory.
        let stack_buf: [u64; 8] = [0x1122_3344_5566_7788; 8];
        let stack_addr = stack_buf.as_ptr() as u64;
        assert!(is_host_readable(
            stack_addr,
            core::mem::size_of_val(&stack_buf)
        ));
        assert!(is_host_readable(stack_addr, 0));

        // Readable heap memory larger than a single Unix probe chunk (256 B).
        let heap_buf = vec![0xA5u8; 1024];
        let heap_addr = heap_buf.as_ptr() as u64;
        assert!(is_host_readable(heap_addr, heap_buf.len()));
        assert!(is_host_readable(heap_addr, 600));

        // Repeated probes must drain the Unix pipe so it never fills up (> 64 KiB).
        for _ in 0..512 {
            assert!(is_host_readable(heap_addr, 256));
        }

        // Null, low unmapped page, and overflowing ranges must be rejected.
        assert!(!is_host_readable(0, 8));
        assert!(!is_host_readable(0x1000, 8));
        assert!(!is_host_readable(u64::MAX - 4, 16));

        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
                VirtualFree,
            };

            const PAGE_SIZE: usize = 0x1000;

            // Reserved-only (uncommitted) hole -- mirrors HostReservation holes.
            // SAFETY: allocates a private reserved region and frees it below.
            let reserved = unsafe {
                VirtualAlloc(core::ptr::null(), PAGE_SIZE * 2, MEM_RESERVE, PAGE_NOACCESS)
            };
            assert!(!reserved.is_null(), "VirtualAlloc(MEM_RESERVE) failed");
            assert!(!is_host_readable(reserved as u64, 64));

            // Commit only the first page as RW; the second remains uncommitted.
            // SAFETY: commits the first page inside our owned reservation.
            let committed =
                unsafe { VirtualAlloc(reserved, PAGE_SIZE, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!committed.is_null(), "VirtualAlloc(MEM_COMMIT) failed");
            let base = reserved as u64;
            assert!(is_host_readable(base, 64));
            assert!(is_host_readable(base + (PAGE_SIZE as u64) - 16, 16));
            // Straddling readable -> reserved page boundary must fail cleanly.
            assert!(!is_host_readable(base + (PAGE_SIZE as u64) - 16, 32));
            assert!(!is_host_readable(base + (PAGE_SIZE as u64), 64));
            // SAFETY: frees the entire reservation allocated above.
            let freed = unsafe { VirtualFree(reserved, 0, MEM_RELEASE) };
            assert_ne!(freed, 0);

            // Committed PAGE_NOACCESS page must also be rejected without crashing.
            // SAFETY: allocates a private PAGE_NOACCESS page and frees it below.
            let noaccess = unsafe {
                VirtualAlloc(
                    core::ptr::null(),
                    PAGE_SIZE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_NOACCESS,
                )
            };
            assert!(!noaccess.is_null(), "VirtualAlloc(PAGE_NOACCESS) failed");
            assert!(!is_host_readable(noaccess as u64, 64));
            // SAFETY: frees the allocation created above.
            let freed = unsafe { VirtualFree(noaccess, 0, MEM_RELEASE) };
            assert_ne!(freed, 0);
        }

        #[cfg(unix)]
        {
            // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard POSIX query.
            let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = usize::try_from(raw_ps).unwrap_or(4096).max(4096);
            let total = page_size * 2;

            // Map two PROT_NONE pages -- mirrors HostReservation holes on Unix.
            // SAFETY: anonymous private mapping, unmapped before returning.
            let mapped = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    total,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            assert_ne!(mapped, libc::MAP_FAILED, "mmap(PROT_NONE) failed");
            let base = mapped as usize as u64;
            assert!(!is_host_readable(base, 64));
            assert!(!is_host_readable(base + (page_size as u64), 64));

            // Make only the first page readable; the second remains PROT_NONE.
            // SAFETY: `mapped` is page-aligned and owned for `total` bytes.
            let rc =
                unsafe { libc::mprotect(mapped, page_size, libc::PROT_READ | libc::PROT_WRITE) };
            assert_eq!(rc, 0, "mprotect(PROT_READ | PROT_WRITE) failed");
            assert!(is_host_readable(base, 64));
            assert!(is_host_readable(base + (page_size as u64) - 16, 16));
            // Straddling readable -> PROT_NONE page boundary must fail cleanly.
            assert!(!is_host_readable(base + (page_size as u64) - 16, 32));
            assert!(!is_host_readable(base + (page_size as u64), 64));

            // SAFETY: unmaps the exact region created by `mmap` above.
            let unmapped = unsafe { libc::munmap(mapped, total) };
            assert_eq!(unmapped, 0, "munmap failed");
        }
    }

    #[test]
    fn subpage_consult_registration_and_drop_lookup() {
        use std::sync::Arc;

        struct DummyConsult;
        impl super::SubPageConsult for DummyConsult {
            fn is_read_protected(&self, _guest_va: u64) -> bool {
                true
            }
            fn emulate(
                &self,
                _guest_va: u64,
                _is_write: bool,
                _buf: &mut [u8],
            ) -> ryujinx_memory::tracking::SubPageEmulateOutcome {
                ryujinx_memory::tracking::SubPageEmulateOutcome::NotApplicable
            }
        }

        const WIN: u64 = 0xFFFF_3000_0000_0000;
        const SPAN: u64 = 0x10_0000;
        let consult: Arc<dyn super::SubPageConsult> = Arc::new(DummyConsult);
        super::register_subpage_consult(WIN, SPAN, &consult);
        let (base, span, va, found) =
            super::lookup_subpage_consult(WIN + 0x1234).expect("registered");
        assert_eq!(base, WIN);
        assert_eq!(span, SPAN);
        assert_eq!(va, 0x1234);
        assert!(found.is_read_protected(va));
        drop(found);
        drop(consult);
        assert!(super::lookup_subpage_consult(WIN + 0x1234).is_none());
    }

    #[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
    #[test]
    fn subpage_disjoint_write_streak_limit_is_1024_while_reads_and_hits_stay_64() {
        use ryujinx_memory::tracking::SubPageEmulateOutcome;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU8, Ordering};

        struct OutcomeConsult(AtomicU8);
        impl super::SubPageConsult for OutcomeConsult {
            fn is_read_protected(&self, _guest_va: u64) -> bool {
                true
            }
            fn emulate(
                &self,
                _guest_va: u64,
                _is_write: bool,
                buf: &mut [u8],
            ) -> SubPageEmulateOutcome {
                match self.0.load(Ordering::Relaxed) {
                    0 => {
                        buf.fill(0x5A);
                        SubPageEmulateOutcome::EmulatedRead
                    }
                    1 => SubPageEmulateOutcome::EmulatedWrite,
                    2 => SubPageEmulateOutcome::EmulatedWriteHit,
                    _ => SubPageEmulateOutcome::AlreadyCompleted,
                }
            }
        }

        const WIN: u64 = 0xFFFF_3100_0000_0000;
        const SPAN: u64 = 0x10_0000;
        const {
            assert!(super::SUBPAGE_STREAK_LIMIT == 64);
            assert!(super::SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT == 1024);
            assert!(super::SUBPAGE_DISJOINT_READ_STREAK_LIMIT == 1024);
        }
        let consult = Arc::new(OutcomeConsult(AtomicU8::new(0)));
        let dyn_consult: Arc<dyn super::SubPageConsult> = Arc::clone(&consult) as _;
        super::register_subpage_consult(WIN, SPAN, &dyn_consult);

        // `mov eax, [rsi]` (8B 06) and `mov [rsi], eax` (89 06).
        let load_insn: [u8; 2] = [0x8B, 0x06];
        let store_insn: [u8; 2] = [0x89, 0x06];
        let fault_host = WIN + 0x2000;
        let mut gprs = [0u64; 16];
        gprs[6] = fault_host; // RSI
        let _ = super::SUBPAGE_STREAK.try_with(|c| c.set((0, 0, 0)));

        // 1) Disjoint/completed reads allow up to `SUBPAGE_DISJOINT_READ_STREAK_LIMIT` (1024).
        consult.0.store(0, Ordering::Relaxed);
        for i in 0..super::SUBPAGE_DISJOINT_READ_STREAK_LIMIT {
            assert_eq!(
                super::try_emulate_subpage_common(
                    fault_host,
                    false,
                    load_insn.as_ptr() as u64,
                    &mut gprs,
                    false,
                    |_| None,
                    |_, _, _| false,
                ),
                Some(2),
                "disjoint read {i} must emulate"
            );
        }
        assert_eq!(
            super::try_emulate_subpage_common(
                fault_host,
                false,
                load_insn.as_ptr() as u64,
                &mut gprs,
                false,
                |_| None,
                |_, _, _| false,
            ),
            None,
            "disjoint read 1025 must hit SUBPAGE_DISJOINT_READ_STREAK_LIMIT"
        );

        // 1b) `AlreadyCompleted` still returns `None` immediately so idle pages lift on fault #1.
        consult.0.store(3, Ordering::Relaxed);
        assert_eq!(
            super::try_emulate_subpage_common(
                fault_host,
                false,
                load_insn.as_ptr() as u64,
                &mut gprs,
                false,
                |_| None,
                |_, _, _| false,
            ),
            None,
            "AlreadyCompleted must return None immediately on fault #1"
        );

        // 2) Write hits cap at `SUBPAGE_STREAK_LIMIT` (64).
        consult.0.store(2, Ordering::Relaxed);
        for i in 0..super::SUBPAGE_STREAK_LIMIT {
            assert_eq!(
                super::try_emulate_subpage_common(
                    fault_host,
                    true,
                    store_insn.as_ptr() as u64,
                    &mut gprs,
                    false,
                    |_| None,
                    |_, _, _| false,
                ),
                Some(2),
                "write hit {i} must emulate"
            );
        }
        assert_eq!(
            super::try_emulate_subpage_common(
                fault_host,
                true,
                store_insn.as_ptr() as u64,
                &mut gprs,
                false,
                |_| None,
                |_, _, _| false,
            ),
            None,
            "write hit 65 must hit SUBPAGE_STREAK_LIMIT"
        );

        // 3) Disjoint writes allow up to `SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT` (1024).
        consult.0.store(1, Ordering::Relaxed);
        for i in 0..super::SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT {
            assert_eq!(
                super::try_emulate_subpage_common(
                    fault_host,
                    true,
                    store_insn.as_ptr() as u64,
                    &mut gprs,
                    false,
                    |_| None,
                    |_, _, _| false,
                ),
                Some(2),
                "disjoint write {i} must emulate"
            );
        }
        assert_eq!(
            super::try_emulate_subpage_common(
                fault_host,
                true,
                store_insn.as_ptr() as u64,
                &mut gprs,
                false,
                |_| None,
                |_, _, _| false,
            ),
            None,
            "disjoint write 1025 must hit SUBPAGE_DISJOINT_WRITE_STREAK_LIMIT"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_gpr_loads_and_ah_vs_spl() {
        use super::x86_64_subpage::{X86MemOp, apply_decoded_load, decode_x86_64_mem_insn};

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[0] = 0x1122_3344_5566_7788; // RAX
        gprs[4] = 0xDEAD_BEEF_CAFE_BABE; // RSP
        gprs[6] = BASE + 0x1000; // RSI
        gprs[12] = 0x40; // R12

        // `8A 26` -> `mov ah, [rsi]` (no REX: high byte of RAX).
        let insn = decode_x86_64_mem_insn(&[0x8A, 0x26], &gprs, BASE + 0x1000, false, 0x1000)
            .expect("mov ah, [rsi]");
        assert_eq!(
            insn.op,
            X86MemOp::LoadGpr8 {
                gpr: 0,
                high_byte: true
            }
        );
        let mut regs = gprs;
        let mut loaded = [0u8; 16];
        loaded[0] = 0x99;
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[0], 0x1122_3344_5566_9988);

        // `40 8A 26` -> `mov spl, [rsi]` (with REX: low byte of RSP).
        let insn = decode_x86_64_mem_insn(&[0x40, 0x8A, 0x26], &gprs, BASE + 0x1000, false, 0x1000)
            .expect("mov spl, [rsi]");
        assert_eq!(
            insn.op,
            X86MemOp::LoadGpr8 {
                gpr: 4,
                high_byte: false
            }
        );
        let mut regs = gprs;
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[4], 0xDEAD_BEEF_CAFE_BA99);

        // `66 8B 06` (`mov ax, [rsi]`) preserves upper 48 bits.
        let insn = decode_x86_64_mem_insn(&[0x66, 0x8B, 0x06], &gprs, BASE + 0x1000, false, 0x1000)
            .expect("mov ax, [rsi]");
        let mut regs = gprs;
        loaded[0..2].copy_from_slice(&0xBEEFu16.to_le_bytes());
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[0], 0x1122_3344_5566_BEEF);

        // `8B 06` (`mov eax, [rsi]`) zero-extends to 64 bits.
        let insn = decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE + 0x1000, false, 0x1000)
            .expect("mov eax, [rsi]");
        let mut regs = gprs;
        loaded[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[0], 0x0000_0000_DEAD_BEEF);

        // `4E 8B 44 A6 10` (`mov r8, [rsi + r12*4 + 0x10]`): REX.W + REX.R + REX.X + SIB + disp8.
        let ea = BASE + 0x1000 + (0x40 * 4) + 0x10;
        let insn =
            decode_x86_64_mem_insn(&[0x4E, 0x8B, 0x44, 0xA6, 0x10], &gprs, ea, false, ea - BASE)
                .expect("mov r8, [rsi + r12*4 + 0x10]");
        assert_eq!(insn.insn_len, 5);
        assert_eq!(insn.op, X86MemOp::LoadGpr64 { gpr: 8 });
        let mut regs = gprs;
        loaded[0..8].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[8], 0x0123_4567_89AB_CDEF);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_movzx_movsx_movsxd_and_gpr_stores() {
        use super::x86_64_subpage::{
            apply_decoded_load, decode_x86_64_mem_insn, prepare_decoded_store,
        };

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[0] = 0x1122_3344_5566_7788;
        gprs[1] = 0xAABB_CCDD_EEFF_0011;
        gprs[6] = BASE + 0x1000;

        let mut loaded = [0u8; 16];
        loaded[0] = 0xFE;
        for &(bytes, want) in &[
            (&[0x0F, 0xB6, 0x06][..], 0xFEu64),
            (&[0x0F, 0xBE, 0x06][..], 0x0000_0000_FFFF_FFFE),
            (&[0x48, 0x0F, 0xBE, 0x06][..], 0xFFFF_FFFF_FFFF_FFFE),
        ] {
            let insn = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, false, 0x1000)
                .expect("decode byte ext");
            let mut regs = gprs;
            assert!(apply_decoded_load(
                insn,
                &loaded,
                &mut regs,
                |_| None,
                |_, _, _| false
            ));
            assert_eq!(regs[0], want);
        }

        loaded[0..2].copy_from_slice(&0xFF80u16.to_le_bytes());
        for &(bytes, want) in &[
            (&[0x0F, 0xB7, 0x06][..], 0xFF80u64),
            (&[0x0F, 0xBF, 0x06][..], 0x0000_0000_FFFF_FF80),
            (&[0x48, 0x0F, 0xBF, 0x06][..], 0xFFFF_FFFF_FFFF_FF80),
        ] {
            let insn = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, false, 0x1000)
                .expect("decode word ext");
            let mut regs = gprs;
            assert!(apply_decoded_load(
                insn,
                &loaded,
                &mut regs,
                |_| None,
                |_, _, _| false
            ));
            assert_eq!(regs[0], want);
        }

        loaded[0..4].copy_from_slice(&0x8000_0004u32.to_le_bytes());
        let insn = decode_x86_64_mem_insn(&[0x48, 0x63, 0x06], &gprs, BASE + 0x1000, false, 0x1000)
            .expect("movsxd");
        let mut regs = gprs;
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |_, _, _| false
        ));
        assert_eq!(regs[0], 0xFFFF_FFFF_8000_0004);

        let store_cases: &[(&[u8], &[u8])] = &[
            (&[0x88, 0x26], &[0x77]),
            (&[0x66, 0x89, 0x0E], &[0x11, 0x00]),
            (&[0x89, 0x0E], &[0x11, 0x00, 0xFF, 0xEE]),
            (&[0x48, 0x89, 0x0E], &gprs[1].to_le_bytes()),
            (&[0xC6, 0x06, 0x5A], &[0x5A]),
            (&[0x66, 0xC7, 0x06, 0x34, 0x12], &[0x34, 0x12]),
            (
                &[0xC7, 0x06, 0x78, 0x56, 0x34, 0x12],
                &[0x78, 0x56, 0x34, 0x12],
            ),
            (
                &[0x48, 0xC7, 0x06, 0xFE, 0xFF, 0xFF, 0xFF],
                &(-2i64).to_le_bytes(),
            ),
        ];
        for &(bytes, want) in store_cases {
            let insn = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, true, 0x1000)
                .expect("decode store");
            let mut out = [0u8; 16];
            assert!(prepare_decoded_store(insn, &gprs, |_| None, &mut out).is_some());
            assert_eq!(&out[..want.len()], want);
        }
        assert!(
            decode_x86_64_mem_insn(
                &[0xC7, 0x0E, 0, 0, 0, 0],
                &gprs,
                BASE + 0x1000,
                true,
                0x1000
            )
            .is_none()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_sse_scalar_zero_ext_semantics() {
        use super::x86_64_subpage::{X86MemOp, apply_decoded_load, decode_x86_64_mem_insn};

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;

        // Legacy SSE MOVSS (`F3 44 0F 10 06`) zeroes upper 96 XMM bits, preserves YMM[255:128].
        let insn = decode_x86_64_mem_insn(
            &[0xF3, 0x44, 0x0F, 0x10, 0x06],
            &gprs,
            BASE + 0x1000,
            false,
            0x1000,
        )
        .expect("movss xmm8, [rsi]");
        assert_eq!(
            insn.op,
            X86MemOp::LoadXmm {
                xmm: 8,
                zero_upper_ymm: false
            }
        );
        let mut regs = gprs;
        let loaded = [
            0x11, 0x22, 0x33, 0x44, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF,
        ];
        let mut xmm_written = [0xAAu8; 16];
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |idx, val, zero_ymm| {
                assert_eq!(idx, 8);
                assert!(!zero_ymm);
                xmm_written = val;
                true
            }
        ));
        assert_eq!(
            xmm_written,
            [0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        // Legacy SSE MOVSD (`F2 0F 10 0E`) zeroes upper 64 XMM bits, preserves YMM[255:128].
        let insn = decode_x86_64_mem_insn(
            &[0xF2, 0x0F, 0x10, 0x0E],
            &gprs,
            BASE + 0x1000,
            false,
            0x1000,
        )
        .expect("movsd xmm1, [rsi]");
        assert!(apply_decoded_load(
            insn,
            &loaded,
            &mut regs,
            |_| None,
            |idx, val, zero_ymm| {
                assert_eq!(idx, 1);
                assert!(!zero_ymm);
                xmm_written = val;
                true
            }
        ));
        assert_eq!(&xmm_written[..8], &loaded[..8]);
        assert_eq!(&xmm_written[8..16], &[0u8; 8]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_sse_xmm_loads_and_stores() {
        use super::x86_64_subpage::{decode_x86_64_mem_insn, prepare_decoded_store};

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;

        let cases: &[(&[u8], u8, bool)] = &[
            (&[0xF3, 0x0F, 0x11, 0x06], 4, true),
            (&[0xF2, 0x0F, 0x11, 0x06], 8, true),
            (&[0x0F, 0x10, 0x06], 16, false),
            (&[0x0F, 0x11, 0x06], 16, true),
            (&[0x66, 0x0F, 0x10, 0x06], 16, false),
            (&[0x66, 0x0F, 0x11, 0x06], 16, true),
            (&[0x0F, 0x28, 0x06], 16, false),
            (&[0x0F, 0x29, 0x06], 16, true),
            (&[0x66, 0x0F, 0x28, 0x06], 16, false),
            (&[0x66, 0x0F, 0x29, 0x06], 16, true),
            (&[0xF3, 0x0F, 0x6F, 0x06], 16, false),
            (&[0xF3, 0x0F, 0x7F, 0x06], 16, true),
            (&[0x66, 0x0F, 0x6F, 0x06], 16, false),
            (&[0x66, 0x0F, 0x7F, 0x06], 16, true),
            (&[0x66, 0x0F, 0x6E, 0x06], 4, false),
            (&[0x66, 0x48, 0x0F, 0x6E, 0x06], 8, false),
            (&[0x66, 0x0F, 0x7E, 0x06], 4, true),
            (&[0x66, 0x48, 0x0F, 0x7E, 0x06], 8, true),
            (&[0xF3, 0x0F, 0x7E, 0x06], 8, false),
            (&[0x66, 0x0F, 0xD6, 0x06], 8, true),
        ];
        for &(bytes, want_size, want_write) in cases {
            let d = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, want_write, 0x1000)
                .unwrap_or_else(|| panic!("expected decode for {bytes:02x?}"));
            assert_eq!(d.access_size, want_size);
            assert_eq!(d.op.is_write(), want_write);
            assert_eq!(usize::from(d.insn_len), bytes.len());
            if want_write {
                let mut out = [0u8; 16];
                let src = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
                assert!(prepare_decoded_store(d, &gprs, |_| Some(src), &mut out).is_some());
                assert_eq!(
                    &out[..usize::from(want_size)],
                    &src[..usize::from(want_size)]
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_vex_128_moves() {
        use super::x86_64_subpage::{
            X86MemOp, apply_decoded_load, decode_x86_64_mem_insn, prepare_decoded_store,
        };

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000; // RSI
        gprs[15] = BASE + 0x1000; // R15

        let vex_cases: &[(&[u8], u8, bool, u8)] = &[
            (&[0xC5, 0xFA, 0x10, 0x06], 4, false, 0), // vmovss xmm0, [rsi]
            (&[0xC5, 0x7A, 0x10, 0x06], 4, false, 8), // vmovss xmm8, [rsi]
            (&[0xC5, 0xFA, 0x11, 0x06], 4, true, 0),  // vmovss [rsi], xmm0
            (&[0xC5, 0xFB, 0x10, 0x0E], 8, false, 1), // vmovsd xmm1, [rsi]
            (&[0xC5, 0xFB, 0x11, 0x0E], 8, true, 1),  // vmovsd [rsi], xmm1
            (&[0xC5, 0xF8, 0x10, 0x06], 16, false, 0), // vmovups xmm0, [rsi]
            (&[0xC5, 0xFA, 0x6F, 0x06], 16, false, 0), // vmovdqu xmm0, [rsi]
            (&[0xC5, 0xFA, 0x7F, 0x06], 16, true, 0), // vmovdqu [rsi], xmm0
            (&[0xC5, 0xF9, 0x6E, 0x06], 4, false, 0), // vmovd xmm0, [rsi]
            (&[0xC4, 0xE1, 0xF9, 0x6E, 0x06], 8, false, 0), // vmovq xmm0, [rsi] (W=1)
            (&[0xC5, 0xF9, 0x7E, 0x06], 4, true, 0),  // vmovd [rsi], xmm0
            (&[0xC4, 0xE1, 0xF9, 0x7E, 0x06], 8, true, 0), // vmovq [rsi], xmm0 (W=1)
            (&[0xC5, 0xFA, 0x7E, 0x06], 8, false, 0), // vmovq xmm0, [rsi] (F3 7E)
            (&[0xC5, 0xF9, 0xD6, 0x06], 8, true, 0),  // vmovq [rsi], xmm0 (66 D6)
            (&[0xC4, 0xC1, 0x7A, 0x10, 0x07], 4, false, 0), // vmovss xmm0, [r15] (B=1)
        ];
        let pattern = [0x33u8; 16];
        for &(bytes, want_size, want_write, want_xmm) in vex_cases {
            let d = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, want_write, 0x1000)
                .unwrap_or_else(|| panic!("expected VEX decode for {bytes:02x?}"));
            assert_eq!(d.access_size, want_size);
            assert_eq!(usize::from(d.insn_len), bytes.len());
            if want_write {
                assert_eq!(
                    d.op,
                    X86MemOp::StoreXmm {
                        xmm: want_xmm,
                        byte_offset: 0
                    }
                );
                let mut out = [0u8; 16];
                assert!(prepare_decoded_store(d, &gprs, |_| Some(pattern), &mut out).is_some());
                assert_eq!(
                    &out[..usize::from(want_size)],
                    &pattern[..usize::from(want_size)]
                );
            } else {
                assert_eq!(
                    d.op,
                    X86MemOp::LoadXmm {
                        xmm: want_xmm,
                        zero_upper_ymm: true
                    }
                );
                let mut regs = gprs;
                let mut got_zero_ymm = false;
                assert!(apply_decoded_load(
                    d,
                    &[0x77; 16],
                    &mut regs,
                    |_| None,
                    |idx, _val, zero_ymm| {
                        assert_eq!(idx, want_xmm);
                        got_zero_ymm = zero_ymm;
                        true
                    }
                ));
                assert!(got_zero_ymm);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_vex_128_broadcasts() {
        use super::x86_64_subpage::{apply_decoded_load, decode_x86_64_mem_insn};

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;

        let bcast_cases: &[(&[u8], u8, [u8; 16])] = &[
            (&[0xC4, 0xE2, 0x79, 0x78, 0x06], 1, [0x11; 16]),
            (
                &[0xC4, 0xE2, 0x79, 0x79, 0x06],
                2,
                [
                    0x11, 0x22, 0x11, 0x22, 0x11, 0x22, 0x11, 0x22, 0x11, 0x22, 0x11, 0x22, 0x11,
                    0x22, 0x11, 0x22,
                ],
            ),
            (
                &[0xC4, 0xE2, 0x79, 0x18, 0x06],
                4,
                [
                    0x11, 0x22, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x11,
                    0x22, 0x33, 0x44,
                ],
            ),
            (
                &[0xC4, 0xE2, 0x79, 0x58, 0x06],
                4,
                [
                    0x11, 0x22, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x11,
                    0x22, 0x33, 0x44,
                ],
            ),
            (
                &[0xC4, 0xE2, 0x79, 0x59, 0x06],
                8,
                [
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x11, 0x22, 0x33, 0x44, 0x55,
                    0x66, 0x77, 0x88,
                ],
            ),
        ];
        let src_mem = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        for &(bytes, want_size, want_vec) in bcast_cases {
            let d = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, false, 0x1000)
                .unwrap_or_else(|| panic!("expected broadcast decode for {bytes:02x?}"));
            assert_eq!(d.access_size, want_size);
            let mut regs = gprs;
            let mut out_xmm = [0u8; 16];
            assert!(apply_decoded_load(
                d,
                &src_mem,
                &mut regs,
                |_| None,
                |_, val, zero_ymm| {
                    assert!(zero_ymm);
                    out_xmm = val;
                    true
                }
            ));
            assert_eq!(out_xmm, want_vec);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_pextr_and_extractps() {
        use super::x86_64_subpage::{decode_x86_64_mem_insn, prepare_decoded_store};

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;
        let xmm_src: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD,
            0xEE, 0xFF,
        ];

        let extract_cases: &[(&[u8], &[u8])] = &[
            (&[0x66, 0x0F, 0x3A, 0x14, 0x06, 0x05], &[0x55]), // pextrb [rsi], xmm0, 5
            (&[0xC4, 0xE3, 0x79, 0x14, 0x06, 0x0D], &[0xDD]), // vpextrb [rsi], xmm0, 13
            (&[0x66, 0x0F, 0x3A, 0x15, 0x06, 0x03], &[0x66, 0x77]), // pextrw [rsi], xmm0, 3
            (&[0xC4, 0xE3, 0x79, 0x15, 0x06, 0x06], &[0xCC, 0xDD]), // vpextrw [rsi], xmm0, 6
            (
                &[0x66, 0x0F, 0x3A, 0x16, 0x06, 0x02],
                &[0x88, 0x99, 0xAA, 0xBB],
            ),
            (
                &[0xC4, 0xE3, 0x79, 0x16, 0x06, 0x01],
                &[0x44, 0x55, 0x66, 0x77],
            ),
            (
                &[0x66, 0x48, 0x0F, 0x3A, 0x16, 0x06, 0x01],
                &[0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF],
            ),
            (
                &[0xC4, 0xE3, 0xF9, 0x16, 0x06, 0x01],
                &[0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF],
            ),
            (
                &[0x66, 0x0F, 0x3A, 0x17, 0x06, 0x03],
                &[0xCC, 0xDD, 0xEE, 0xFF],
            ),
            (
                &[0xC4, 0xE3, 0x79, 0x17, 0x06, 0x00],
                &[0x00, 0x11, 0x22, 0x33],
            ),
        ];
        for &(bytes, want) in extract_cases {
            let d = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, true, 0x1000)
                .unwrap_or_else(|| panic!("expected extract decode for {bytes:02x?}"));
            assert_eq!(usize::from(d.insn_len), bytes.len());
            assert_eq!(usize::from(d.access_size), want.len());
            let mut out = [0u8; 16];
            assert!(prepare_decoded_store(d, &gprs, |_| Some(xmm_src), &mut out).is_some());
            assert_eq!(&out[..want.len()], want);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_pinsr_legacy_and_vex() {
        use super::x86_64_subpage::{apply_decoded_load, decode_x86_64_mem_insn};

        type InsertCase<'a> = (&'a [u8], u8, u8, usize, usize, bool);

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;
        let xmm_src: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD,
            0xEE, 0xFF,
        ];
        let loaded = [
            0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let insert_cases: &[InsertCase<'_>] = &[
            (&[0x66, 0x0F, 0xC4, 0x0E, 0x02], 1, 1, 4, 2, false), // pinsrw xmm1, [rsi], 2
            (&[0xC5, 0xE1, 0xC4, 0x0E, 0x03], 1, 3, 6, 2, true),  // vpinsrw xmm1, xmm3, [rsi], 3
            (&[0x66, 0x0F, 0x3A, 0x20, 0x0E, 0x09], 1, 1, 9, 1, false), // pinsrb
            (&[0xC4, 0xE3, 0x61, 0x20, 0x0E, 0x05], 1, 3, 5, 1, true), // vpinsrb
            (&[0x66, 0x0F, 0x3A, 0x22, 0x0E, 0x02], 1, 1, 8, 4, false), // pinsrd
            (&[0xC4, 0xE3, 0x61, 0x22, 0x0E, 0x03], 1, 3, 12, 4, true), // vpinsrd
            (
                &[0x66, 0x48, 0x0F, 0x3A, 0x22, 0x0E, 0x01],
                1,
                1,
                8,
                8,
                false,
            ),
            (&[0xC4, 0xE3, 0xE1, 0x22, 0x0E, 0x01], 1, 3, 8, 8, true), // vpinsrq
        ];
        for &(bytes, want_dst, want_src, byte_off, len, want_zero_ymm) in insert_cases {
            let d = decode_x86_64_mem_insn(bytes, &gprs, BASE + 0x1000, false, 0x1000)
                .unwrap_or_else(|| panic!("expected insert decode for {bytes:02x?}"));
            assert_eq!(usize::from(d.insn_len), bytes.len());
            assert_eq!(usize::from(d.access_size), len);
            let mut regs = gprs;
            let mut written = [0u8; 16];
            assert!(apply_decoded_load(
                d,
                &loaded,
                &mut regs,
                |src_idx| {
                    assert_eq!(src_idx, want_src);
                    Some(xmm_src)
                },
                |dst_idx, val, zero_ymm| {
                    assert_eq!(dst_idx, want_dst);
                    assert_eq!(zero_ymm, want_zero_ymm);
                    written = val;
                    true
                }
            ));
            let mut expected = xmm_src;
            expected[byte_off..byte_off + len].copy_from_slice(&loaded[..len]);
            assert_eq!(written, expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_safety_rejects() {
        use super::x86_64_subpage::decode_x86_64_mem_insn;

        const BASE: u64 = 0x7F00_0000_0000;
        let mut gprs = [0u64; 16];
        gprs[6] = BASE + 0x1000;
        gprs[7] = BASE + 0x1004;

        // Unaligned MOVAPS / MOVDQA / VMOVAPS, EA/dir mismatch, LOCK, segment,
        // 256-bit VEX (`L == 1`), legacy+VEX, REX+VEX, and RIP-relative.
        let rejects: &[(&[u8], u64, bool)] = &[
            (&[0x0F, 0x28, 0x07], 0x1004, false),
            (&[0x66, 0x0F, 0x6F, 0x07], 0x1004, false),
            (&[0xC5, 0xF8, 0x28, 0x07], 0x1004, false),
            (&[0x8B, 0x06], 0x1008, false),
            (&[0x8B, 0x06], 0x1000, true),
            (&[0xF0, 0x89, 0x06], 0x1000, true),
            (&[0x64, 0x8B, 0x06], 0x1000, false),
            (&[0xC5, 0xFE, 0x6F, 0x06], 0x1000, false),
            (&[0xC4, 0xE2, 0x7D, 0x18, 0x06], 0x1000, false),
            (&[0x66, 0xC5, 0xFA, 0x10, 0x06], 0x1000, false),
            (&[0x48, 0xC5, 0xFA, 0x10, 0x06], 0x1000, false),
            (&[0x8B, 0x05, 0, 0, 0, 0], 0x1000, false),
        ];
        for &(bytes, va, is_write) in rejects {
            assert!(
                decode_x86_64_mem_insn(bytes, &gprs, BASE + va, is_write, va).is_none(),
                "expected reject for {bytes:02x?}"
            );
        }
        // 2-page-straddling access accepted (both page-1 and page-2 faults),
        // exact page-end fit accepted, and below-window or out-of-range fault rejected.
        gprs[6] = BASE + 0x1FFE;
        let straddle_p1 =
            decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE + 0x1FFE, false, 0x1FFE)
                .expect("2-page straddle faulting on page 1");
        assert_eq!(straddle_p1.computed_ea, BASE + 0x1FFE);
        let straddle_p2 =
            decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE + 0x2000, false, 0x2000)
                .expect("2-page straddle faulting on page 2");
        assert_eq!(straddle_p2.computed_ea, BASE + 0x1FFE);
        assert!(
            decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE + 0x2002, false, 0x2002).is_none()
        );
        gprs[6] = BASE - 2;
        assert!(decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE, false, 0).is_none());
        gprs[6] = BASE + 0x1FFC;
        assert!(
            decode_x86_64_mem_insn(&[0x8B, 0x06], &gprs, BASE + 0x1FFC, false, 0x1FFC).is_some()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_64_decoder_accepts_two_page_straddling_mov_and_vmovdqu() {
        use super::x86_64_subpage::{decode_x86_64_mem_insn, prepare_decoded_store};

        const BASE: u64 = 0x7F00_0000_0000;

        // 1. `mov [r15 + r13 - 8], r8` (`4F 89 44 2F F8`, 8-byte store)
        //    straddling `[0x1FFC, 0x2004)`: fault on page 1 (`0x1FFC`) and page 2 (`0x2000`).
        let mov_bytes = [0x4F_u8, 0x89, 0x44, 0x2F, 0xF8];
        let mut gprs = [0u64; 16];
        gprs[8] = 0x1122_3344_5566_7788; // R8
        gprs[13] = 0x2004; // R13
        gprs[15] = BASE; // R15 -> EA = BASE + 0x2004 - 8 = BASE + 0x1FFC
        for (fault_va, expected_ea) in [(0x1FFC_u64, BASE + 0x1FFC), (0x2000_u64, BASE + 0x1FFC)] {
            let insn = decode_x86_64_mem_insn(&mov_bytes, &gprs, BASE + fault_va, true, fault_va)
                .expect("decode mov [r15+r13-8], r8");
            assert_eq!(insn.insn_len, 5);
            assert_eq!(insn.access_size, 8);
            assert_eq!(insn.computed_ea, expected_ea);
            assert_eq!(insn.computed_ea - BASE, 0x1FFC);
            let mut out = [0u8; 16];
            prepare_decoded_store(insn, &gprs, |_| None, &mut out).expect("store payload");
            assert_eq!(&out[..8], &0x1122_3344_5566_7788_u64.to_le_bytes());
        }

        // 2. `vmovdqu [r14 + rax], xmm0` (`C4 C1 7A 7F 04 06`, 16-byte store)
        //    straddling `[0x1FF8, 0x2008)`: fault on page 1 (`0x1FF8`) and page 2 (`0x2000`).
        let vmovdqu_bytes = [0xC4_u8, 0xC1, 0x7A, 0x7F, 0x04, 0x06];
        let mut gprs2 = [0u64; 16];
        gprs2[0] = 0x1FF8; // RAX
        gprs2[14] = BASE; // R14 -> EA = BASE + 0x1FF8
        let xmm0 = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E,
            0x0F, 0x10,
        ];
        for fault_va in [0x1FF8_u64, 0x2000_u64] {
            let insn =
                decode_x86_64_mem_insn(&vmovdqu_bytes, &gprs2, BASE + fault_va, true, fault_va)
                    .expect("decode vmovdqu [r14+rax], xmm0");
            assert_eq!(insn.insn_len, 6);
            assert_eq!(insn.access_size, 16);
            assert_eq!(insn.computed_ea, BASE + 0x1FF8);
            assert_eq!(insn.computed_ea - BASE, 0x1FF8);
            let mut out = [0u8; 16];
            prepare_decoded_store(insn, &gprs2, |idx| (idx == 0).then_some(xmm0), &mut out)
                .expect("xmm0 payload");
            assert_eq!(out, xmm0);
        }
        assert!(
            decode_x86_64_mem_insn(&vmovdqu_bytes, &gprs2, BASE + 0x2008, true, 0x2008).is_none()
        );
    }
}
