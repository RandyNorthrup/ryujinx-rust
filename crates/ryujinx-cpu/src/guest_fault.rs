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
    // Memory-tracking write interception, before window classification so any
    // registered tracked window can claim its fault (several live at once in
    // tests): a fault on a tracked, clean page dirties its handles and lifts
    // the protection; returning from the handler then retries the faulting
    // instruction against the now-writable page (C# NativeSignalHandler
    // tracked-region path). A fault with an undecodable direction is treated
    // as a write -- the conservative direction for tracking.
    if consult_tracking(fault, fault_is_write(ctx).unwrap_or(true)) {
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
        report_pointed_memory(base, span, ctx_base);
        report_backtrace(base, span, ctx_base);
        report_caller_code(base, ctx_base);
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
        report_pointed_memory(base, span, ctx_base);
        report_backtrace(base, span, ctx_base);
        report_caller_code(base, ctx_base);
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
        report_pointed_memory(base, span, ctx_base);
        report_backtrace(base, span, ctx_base);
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

    if addr == 0 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len as u64) else {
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

#[cfg(not(windows))]
const fn is_host_readable(_addr: u64, _len: usize) -> bool {
    true
}

/// Dump the faulting instruction word (read from the executing guest code page
/// at `base + pc`). Best-effort: only when a window base is known.
fn report_faulting_insn(base: u64, pc: u64) {
    if base == 0 || pc == 0 || !is_host_readable(base + pc, 4) {
        return;
    }
    let mut buf = SigBuf::new();
    buf.push(b"[guest-fault] insn@pc = ");
    // SAFETY: `base + pc` is the host address of the currently-executing guest
    // instruction; its code page is mapped and readable (it just ran).
    let word = unsafe { core::ptr::read_unaligned((base + pc) as *const u32) };
    buf.push_hex(u64::from(word));
    buf.push(b"\n");
    buf.flush();
}

/// Dump the first few instruction words of the faulting block (from `base + pc`)
/// so the precise faulting instruction (the published PC is the block entry) can
/// be decoded offline -- e.g. the `LDR Wt, [Xn, #imm]` whose `Xn` is null.
fn report_block_words(base: u64, pc: u64) {
    if base == 0 || pc == 0 || !is_host_readable(base + pc, 64) {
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
            // SAFETY: `base + a` is in the executing block's mapped code page.
            let w = unsafe { core::ptr::read_unaligned((base + a) as *const u32) };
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
fn report_caller_code(base: u64, ctx_base: u64) {
    if base == 0 || ctx_base == 0 {
        return;
    }
    // SAFETY: `x30` lives at offset 30*8 in the resident context.
    let lr = unsafe { core::ptr::read_unaligned((ctx_base + 30 * 8) as *const u64) };
    if lr < 0x2c {
        return;
    }
    let start = lr - 0x2c; // 11 words before the return address, then the BL site
    if !is_host_readable(base + start, 48) {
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
            // SAFETY: `base + a` is in the caller's mapped code page (it is on the
            // active call stack, just below the faulting frame).
            let w = unsafe { core::ptr::read_unaligned((base + a) as *const u32) };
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
    while depth < 16 && fp != 0 && fp < span && fp % 8 == 0 && is_host_readable(base + fp, 16) {
        // SAFETY: `base + fp` is an in-window, 8-aligned guest stack address; its
        // page is mapped (the faulting thread's live stack). Bounds checked above.
        let next_fp = unsafe { core::ptr::read_unaligned((base + fp) as *const u64) };
        let ret = unsafe { core::ptr::read_unaligned((base + fp + 8) as *const u64) };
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
        if value < 0x1000
            || value.saturating_add(0x40) >= span
            || value % 8 != 0
            || !is_host_readable(base + value, 0x40)
        {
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
            // SAFETY: `base + value + w*8` lies inside the reserved guest window
            // (checked above); an unmapped page faults, but the disposition was
            // already reset to default so the process terminates cleanly.
            let word = unsafe { core::ptr::read_unaligned((base + value + w * 8) as *const u64) };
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
fn fault_is_write(_ctx: *mut c_void) -> Option<bool> {
    None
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
        SigBuf, TrackingConsult, classify_guest_fault, consult_tracking, record_window,
        register_tracking_consult, set_current_guest_pc,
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
}
