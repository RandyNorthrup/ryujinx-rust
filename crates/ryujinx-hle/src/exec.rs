// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The sysmodule executor: map a [`ProgramImage`] into a guest address space and
//! run its guest code on the JIT, servicing supervisor calls against the HLE
//! [`ServerManager`].
//!
//! This closes the boot/exec chain begun in Phase 6 (JIT + host-mapped memory) and
//! Phase 7 (IPC services): given a loaded program, [`SysmoduleExecutor::run_threaded`]
//! runs the guest on the **faithful host-thread model** -- each guest thread on its
//! own OS thread, driven by the real kernel. Per thread it drives a dispatch loop:
//! translate the block at the current guest PC, execute it, handle any supervisor
//! call, then continue at the returned PC. `svcCreateThread` + `svcStartThread` spawn
//! a new host thread; a thread that blocks (mutex / condition variable / wait) parks
//! its host thread until the kernel makes it runnable again -- so concurrent
//! producer/consumer relationships make real progress instead of deadlocking. This is
//! how a real firmware sysmodule's guest code is brought to life on the kernel and
//! service layer.
//!
//! Supervisor calls are serviced by the **real kernel**: the executor owns a
//! [`KernelContext`] with a process bound to the JIT's backing store (so memory
//! syscalls operate on the actual guest pages), and routes every SVC through
//! [`KernelContext::handle_svc`] via the [`NativeGuestContext`] bridge -- except
//! `svcSendSyncRequest`, which the kernel does not model and which is dispatched
//! to the HLE [`ServerManager`], and `svcExitProcess`, which stops the run. An
//! SVC the kernel cannot service stops the run with [`ExitReason::SvcError`]
//! rather than being silently faked.
//!
//! Guest code is *recompiled* (the JIT reads instruction words through a fetch
//! closure and emits host code); guest pages therefore need only be readable,
//! not host-executable.

#![allow(unsafe_code)] // JIT execution + the synchronous supervisor-call handler.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use armeilleure::instructions::{
    clear_break_handler, clear_cache_invalidation_handler, clear_supervisor_call_handler,
    clear_synchronization_handler, clear_undefined_handler, set_break_handler,
    set_cache_invalidation_handler, set_supervisor_call_handler, set_synchronization_handler,
    set_undefined_handler,
};
use armeilleure::memory::MemoryManager;
use armeilleure::state::{NativeContext, PState};
use armeilleure::translation::{GuestFunction, TranslatedFunction, Translator};
use parking_lot::FairMutex;
use ryujinx_cpu::{HostMappedAddressSpace, HostSharedMemoryView, NativeGuestContext};
use ryujinx_horizon::sf::memory::ServiceMemory;
use ryujinx_horizon::sf::server::ServerManager;
use ryujinx_kernel::kernel::{GuestContext, KernelContext};
use ryujinx_kernel::memory::{
    KMemoryPermission, MemoryState, PAGE_SIZE, program_address_space_layout_32,
    program_address_space_layout_64_deprecated_with_dram, program_address_space_layout_switch2,
    program_address_space_layout_with_dram,
};
use ryujinx_kernel::process::KProcessCapabilities;
use ryujinx_kernel::threading::{KThread, KTimeManager, ThreadId};

use crate::ipc_bridge::{
    DynamicCodeRanges, SVC_CONNECT_TO_NAMED_PORT, SVC_SEND_SYNC_REQUEST, cmif_in_command,
    dispatch_connect_to_named_port, dispatch_send_sync_request_ex,
};
use crate::loader::{ProgramImage, SegmentKind};

/// `svcExitProcess`.
pub const SVC_EXIT_PROCESS: u32 = 0x07;
/// `svcMapSharedMemory(W0 handle, X1 address, X2 size, W3 permission)`.
pub const SVC_MAP_SHARED_MEMORY: u32 = 0x13;
/// `svcUnmapSharedMemory(W0 handle, X1 address, X2 size)`.
pub const SVC_UNMAP_SHARED_MEMORY: u32 = 0x14;
/// `svcSendSyncRequestWithUserBuffer(X0 user_buffer, X1 size, W2 handle)`.
pub const SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER: u32 = 0x22;
/// `svcBreak`: the guest requests a debug break / process termination.
pub const SVC_BREAK: u32 = 0x26;
/// Bit set in a `svcBreak` reason to mean "notify the debugger only, do not
/// terminate". When clear (the usual panic/assert case) the break ends the
/// process. Mirrors Horizon's `BreakReason` notification flag.
const BREAK_NOTIFICATION_FLAG: u64 = 0x8000_0000;

/// Result a guest receives from `svcConnectToNamedPort` for an unknown port
/// (the kernel `NotFound` code, matching hardware). A lossless reinterpret of the
/// result's `i32` error code (the packed code is non-negative).
const NAMED_PORT_NOT_FOUND: u32 = u32::from_ne_bytes(
    ryujinx_horizon_common::kernel_result::NOT_FOUND
        .error_code()
        .to_ne_bytes(),
);

/// Title id reported for the loaded sysmodule's kernel process (a generic program
/// id; a real multi-process boot uses each title's own id).
const SYSMODULE_TITLE_ID: u64 = 0x0100_0000_0000_8000;
/// CPU cores the kernel schedules the sysmodule's threads across (Switch 1 has
/// four cores; Switch 2 `Ounce` exposes six application cores `0..=5`).
const GUEST_CORES: usize = 4;
const SWITCH2_GUEST_CORES: usize = 6;
const MAX_GUEST_CORES: usize = ryujinx_kernel::constants::MAX_CPU_CORES_COUNT;
/// Lower bound of Switch 2 (`Ounce`) application title IDs (`0x0400_0000_0000_0000`).
const SWITCH2_TITLE_ID_BASE: u64 = 0x0400_0000_0000_0000;
/// Default scheduling priority for the sysmodule's main thread.
const MAIN_THREAD_PRIORITY: usize = 44;

/// Guest main-thread stack size (pages), mapped in the stack region.
const STACK_PAGES: u64 = 16;
/// Offset in a thread's TLS where the Switch kernel seeds the thread's **tag**
/// (its handle). The nnSDK userspace mutex reads it (`MRS x,TPIDRRO_EL0; LDR
/// w,[x,#0x110]`) to detect lock ownership: a locked mutex word holds the
/// owner's tag, and a thread compares its own tag against it. Left zero, the tag
/// matches a *free* mutex's owner field (also 0), so the first uncontended
/// acquire mis-detects recursive ownership and aborts (`__cxa_guard_acquire`).
/// The kernel populates this on hardware; the executor must too.
const TLS_THREAD_TAG_OFFSET: u64 = 0x110;
/// Thread-local-storage size (pages) mapped in the TLS/IO region. The first
/// 0x100 bytes of the thread's TLS slot are its IPC message buffer.
const TLS_PAGES: u64 = 1;
/// Sentinel return address loaded into `LR` for 64-bit processes: when the
/// entry function returns to it, the dispatch loop stops. Must be non-zero so
/// normal return is distinct from a synchronization-point stop (`next == 0`).
const RETURN_SENTINEL_64: u64 = 0xFFFF_FFFF_FFFF_FFF0;
/// Sentinel return address loaded into `LR` (R14) for 32-bit processes
/// (4-byte aligned, bit 0 clear so `BX LR` preserves ARM state cleanly).
const RETURN_SENTINEL_32: u64 = 0xFFFF_FFF0;

/// Select the non-zero return sentinel for a 64-bit or 32-bit process.
const fn return_sentinel(is_64bit: bool) -> u64 {
    if is_64bit {
        RETURN_SENTINEL_64
    } else {
        RETURN_SENTINEL_32
    }
}

/// Derives the `AArch64` stack/pointer guard the kernel seeds in `X18` at process
/// entry (`KSystemControl.GenerateRandom() | 1`). A real kernel uses a CSPRNG;
/// we derive a deterministic odd value from the title id so a given program
/// always starts identically (reproducible bring-up) while still being nonzero
/// and odd, as the guest's `__stack_chk_guard` setup expects.
const fn pointer_guard(title_id: u64) -> u64 {
    // Multiply by the 64-bit golden ratio (splitmix64 increment) to scramble,
    // then force the low bit so the guard is always odd.
    title_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

/// Why the dispatch loop stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    /// The guest executed `svcExitProcess` (carrying the exit code in `X0`).
    ProcessExited(u64),
    /// The entry function returned to the return sentinel.
    Returned,
    /// A block could not be translated (guest PC + the JIT error text).
    TranslateError(u64, String),
    /// The kernel could not service a supervisor call (the SVC number + the
    /// kernel error). Surfaced instead of faking success, so an unmodelled SVC
    /// reached during bring-up is visible rather than silently swallowed.
    SvcError(u32, String),
    /// The guest executed a terminating `svcBreak` (carrying the break reason
    /// from `X0`) -- it hit an assertion/panic and asked to abort. Surfaced so a
    /// guest abort stops the run cleanly instead of executing past the break.
    Break(u64),
    /// The block budget was exhausted without the guest exiting.
    BudgetExhausted,
}

/// Mutable state the supervisor-call handler updates during a run.
#[derive(Default)]
struct ExitState {
    exited: bool,
    code: u64,
    /// Set when the kernel rejected an SVC (number + rendered error).
    svc_error: Option<(u32, String)>,
    /// Set (to the break reason) when the guest executed a terminating
    /// `svcBreak`.
    broke: Option<u64>,
    /// Set when the *main* guest thread reached the return sentinel (threaded run).
    returned: bool,
    /// Set when a guest block failed to translate (threaded run): PC + error text.
    translate_error: Option<(u64, String)>,
}

impl ExitState {
    /// Whether any terminal condition has been recorded (threaded run).
    const fn is_terminal(&self) -> bool {
        self.exited
            || self.returned
            || self.broke.is_some()
            || self.svc_error.is_some()
            || self.translate_error.is_some()
    }

    /// The [`ExitReason`] for a finished threaded run.
    fn reason(&self) -> ExitReason {
        if let Some((pc, err)) = &self.translate_error {
            ExitReason::TranslateError(*pc, err.clone())
        } else if let Some(reason) = self.broke {
            ExitReason::Break(reason)
        } else if let Some((svc, err)) = &self.svc_error {
            ExitReason::SvcError(*svc, err.clone())
        } else if self.exited {
            ExitReason::ProcessExited(self.code)
        } else {
            ExitReason::Returned
        }
    }
}

/// The loaded main guest thread: its JIT register context, the guest PC to resume
/// at, and its TLS / IPC-message-buffer address. `run_threaded` snapshots this to
/// seed the main host thread.
struct GuestThread {
    tid: ThreadId,
    ctx: NativeContext,
    pc: u64,
    /// This thread's IPC message buffer (the first `0x100` bytes of its TLS).
    ipc_buffer: u64,
}

/// A guest process loaded into a host-mapped address space, executable on the
/// JIT and serviced by a real [`KernelContext`].
pub struct SysmoduleExecutor {
    space: HostMappedAddressSpace,
    entry: u64,
    image_base: u64,
    image_end: u64,
    /// Whether this process runs `AArch64` (`true`) or `AArch32`/Thumb (`false`).
    is_64bit: bool,
    /// Loaded process title id (from `main.npdm` `ACI0`, or `SYSMODULE_TITLE_ID`).
    title_id: u64,
    /// The kernel servicing this process's supervisor calls.
    kernel: KernelContext,
    /// The owning process id (the main thread's process).
    pid: u64,
    /// Virtual address space layout (code, heap, alias, stack, TLS, ASLR bounds).
    layout: ryujinx_kernel::memory::AddressSpaceLayout,
    /// The guest threads the executor schedules; `threads[0]` is the main thread.
    threads: Vec<GuestThread>,
    /// Next per-thread TLS page to hand out (the main thread took the first slot).
    next_tls: u64,
    /// End of the TLS/IO region: the ceiling for per-thread TLS allocation.
    tls_region_end: u64,
    /// Shared cooperative stop flag so external callers (window close, GUI stop,
    /// headless cap) can cleanly halt all guest CPU threads.
    stop: Arc<AtomicBool>,
    /// Shared cooperative pause flag (`F5`) parking guest CPU threads until resumed.
    pause: Arc<AtomicBool>,
    /// Deterministic fingerprint of the loaded program image bytes (used to
    /// validate on-disk PPTC hot-function profiles across game updates).
    image_fingerprint: u64,
    /// Optional on-disk path for the Persistent Translation Cache (`pptc.bin`).
    pptc_cache_path: Option<std::path::PathBuf>,
    /// Live JIT range invalidation callback bound once `run_threaded` starts
    /// so external callers (e.g. Atmosphère cheat engine toggling `.text` patches
    /// mid-game on Switch 1 or Switch 2) evict stale translations immediately.
    external_jit_invalidator: Arc<Mutex<Option<crate::cheats::CodeInvalidationCallback>>>,
}

impl SysmoduleExecutor {
    /// Lay `image` out into a proper guest process address space and prepare a
    /// [`NativeContext`] ready to run from the program entry point.
    ///
    /// The address-space layout is sized to the image (code region) and lays the
    /// alias/heap/stack/TLS regions out after it; the image is mapped into the
    /// **code region** (not over the heap the kernel later grows via
    /// `svcSetHeapSize`), the main-thread stack into the **stack region**, and a
    /// zeroed thread-local page into the **TLS region**. The entry register state
    /// matches what the Switch kernel hands a freshly started process: `X0 = 0`
    /// (no args), `X1 =` the main-thread handle, `X18 =` the pointer guard,
    /// `SP =` the stack top, `LR =` the return sentinel, and `TPIDRRO_EL0 =` the
    /// thread's TLS address -- the state an NSO `_start` / crt0 prologue reads.
    ///
    /// The kernel process servicing this guest's syscalls owns the authoritative
    /// page table: the loader maps the code/stack/TLS *through it* (over the same
    /// backing store the JIT executes against), so the memory syscalls
    /// (`svcQueryMemory`, ...) report the real layout and the JIT still reads the
    /// committed pages directly.
    ///
    /// # Panics
    ///
    /// Panics if the address space cannot be mapped or the kernel process cannot
    /// be created (internal invariants).
    #[must_use]
    pub fn load(image: &ProgramImage) -> Self {
        Self::load_with_dram_gib(image, 8)
    }

    /// Lay `image` out into a guest process address space with an explicit
    /// Switch DRAM size (`4`, `6`, `8`, or `12` GiB).
    ///
    /// # Panics
    ///
    /// Panics if the address space cannot be mapped or the kernel process cannot
    /// be created (internal invariants).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn load_with_dram_gib(image: &ProgramImage, dram_gib: u32) -> Self {
        let is_64bit = image.is_64bit;
        let title_id = if image.title_id != 0 {
            image.title_id
        } else {
            SYSMODULE_TITLE_ID
        };
        let is_switch2 = title_id >= SWITCH2_TITLE_ID_BASE;
        ryujinx_common::performance_counter::PerformanceCounter::set_system_tick_frequency(
            if is_switch2 {
                ryujinx_common::performance_counter::SWITCH2_CNTFRQ_HZ
            } else {
                ryujinx_common::performance_counter::SWITCH_CNTFRQ_HZ
            },
        );
        let effective_dram_gib = if is_switch2 {
            dram_gib.max(12)
        } else {
            dram_gib
        };
        let memory_12gib = effective_dram_gib >= 12;
        let guest_cores = if is_switch2 {
            SWITCH2_GUEST_CORES
        } else {
            GUEST_CORES
        };
        // A layout whose code region is sized to the image; the JIT space (raw
        // backing access) and the kernel process (the page table) share it.
        // Honour NPDM `address_space_type == 1` (`Addr64BitDeprecated`, 36-bit)
        // for early 64-bit games (e.g. BotW v1.0.0) whose SDK truncates HIPC
        // buffer descriptor addresses to 36 bits.
        let is_64bit_deprecated = is_64bit && image.address_space_type == 1;
        let layout = if is_switch2 && is_64bit {
            program_address_space_layout_switch2(image.size())
        } else if is_64bit_deprecated {
            program_address_space_layout_64_deprecated_with_dram(image.size(), memory_12gib)
        } else if is_64bit {
            program_address_space_layout_with_dram(image.size(), memory_12gib)
        } else {
            let has_alias = image.address_space_type != 2;
            program_address_space_layout_32(image.size(), has_alias)
        };
        let code_base = layout.code_region_start;
        let mut space = HostMappedAddressSpace::with_layout(layout);

        let image_pages = image.size() / PAGE_SIZE;
        // The main thread's stack size + priority come from the program's
        // `main.npdm` (`meta.MainThreadStackSize`/`MainThreadPriority`), exactly as
        // C# maps them; a bare-`NSO` image (no manifest) falls back to defaults. A
        // too-small stack would silently overflow into adjacent memory (the flat
        // host mapping enforces no guard page), so honouring the real size matters.
        let stack_pages = if image.main_thread_stack_size == 0 {
            STACK_PAGES
        } else {
            u64::from(image.main_thread_stack_size).div_ceil(PAGE_SIZE)
        };
        let main_priority = if image.main_thread_priority == 0 {
            MAIN_THREAD_PRIORITY
        } else {
            usize::from(image.main_thread_priority)
        };
        let default_core = usize::from(image.main_thread_core).min(guest_cores - 1);
        tracing::debug!(
            title_id = format_args!("{title_id:016x}"),
            main_priority,
            default_core,
            "configured process main thread scheduling from NPDM"
        );
        // In 32-bit and 36-bit deprecated Horizon layouts, code, stack, and TLS
        // share the initial region (`[0x20_0000, 0x4000_0000)` / `[0x800_0000,
        // 0x8000_0000)`). Place stack and TLS cleanly past the laid-out code
        // image so they never overlap code pages.
        let (stack_bottom, tls_addr) = if is_64bit && !is_64bit_deprecated {
            (layout.stack_region_start, layout.tls_io_region_start)
        } else {
            let after_image = (code_base + image_pages * PAGE_SIZE + 0x10_0000) & !(PAGE_SIZE - 1);
            let stack_end = after_image + stack_pages * PAGE_SIZE;
            let tls_start = (stack_end + PAGE_SIZE) & !(PAGE_SIZE - 1);
            (after_image, tls_start)
        };
        let stack_top = (stack_bottom + stack_pages * PAGE_SIZE) & !0xF;
        // The thread-local page; its first 0x100 bytes are the IPC message buffer.
        let ipc_buffer = tls_addr;
        let entry = code_base + (image.entry - image.base);
        let image_end = code_base + image.bytes.len() as u64;

        // A kernel process for this guest, its page table bound to the same
        // backing store the JIT executes against (and the same layout). Its main
        // thread is the context SVCs run under, and its handle is what X1 holds.
        let mut kernel = KernelContext::with_dram_gib(guest_cores, effective_dram_gib);
        let capabilities = parse_process_capabilities(image, is_switch2);
        let pid = kernel
            .create_process_with_backend_and_layout(
                title_id,
                "sysmodule",
                capabilities,
                space.shared_backend(),
                layout,
            )
            .expect("create kernel process");
        // The NPDM's system-resource (personal mm heap) size, reported by
        // `svcGetInfo` `SystemResourceSizeTotal`; the runtime's memory setup reads
        // it and aborts if it is wrong for a program that declares one.
        kernel.set_process_system_resource_size(pid, u64::from(image.system_resource_size));

        // Map the program's regions through the process page table (committing
        // the shared backing pages the JIT reads): the image per NSO segment, the
        // stack, and a zeroed TLS page. Segments map read-write so the image write
        // and crt0's RELRO relocations succeed; text is hardened to R-X afterwards
        // (`apply_text_permissions`), which the guest rtld needs to enumerate
        // modules. Stack and TLS follow.
        let image_end_offset = image_pages * PAGE_SIZE;
        map_image_segments(&mut kernel, pid, image, code_base, image_end_offset);
        kernel
            .map_process_region(
                pid,
                stack_bottom,
                stack_pages,
                MemoryState::STACK,
                KMemoryPermission::READ_AND_WRITE,
            )
            .expect("map stack");
        // The non-heap committed memory (image + main-thread stack) `svcGetInfo`
        // `UsedMemorySize` reports together with the heap.
        kernel.set_process_image_and_stack_size(pid, image_end_offset + stack_pages * PAGE_SIZE);
        // `svcGetInfo` `IsApplication`: a full program image (the booted title) is
        // the application; bare test `NSO`s are not. C# sets the equivalent flag
        // when the application loader creates the process.
        kernel.set_process_is_application(pid, image.is_application);
        kernel.set_process_default_cpu_core(pid, default_core);
        let user_exception_context = map_thread_local_pages(&mut kernel, pid, tls_addr);

        // The image bytes now have backing pages committed (the memfd pages start
        // zeroed, so `.bss` is already clear).
        for (i, &byte) in image.bytes.iter().enumerate() {
            space.write_u8(code_base + i as u64, byte);
        }

        // Now that the image is written, apply faithful executable permission to
        // each module's text (C#'s `LoadIntoMemory` order: Write, then
        // SetProcessMemoryPermission).
        apply_text_permissions(&mut kernel, pid, image, code_base, image_end_offset);

        let tid = kernel.create_thread(
            pid,
            "main",
            entry,
            0,
            stack_top,
            main_priority,
            default_core,
        );
        let thread_handle = kernel
            .generate_thread_handle(pid, tid)
            .expect("main thread handle");
        kernel.start_thread(tid);
        let tag = u32::from_ne_bytes(thread_handle.to_ne_bytes());
        // Seed the thread's mutex tag in its TLS on 64-bit processes (some
        // 64-bit nnSDK builds read `TPIDRRO_EL0 + 0x110`). On AArch32, `0x108..0x1FC`
        // are zero-initialized `nn::os` user TLS slots (`0x110` is slot 2) and must
        // remain zero on thread start.
        if is_64bit {
            space.write_u32(tls_addr + TLS_THREAD_TAG_OFFSET, tag);
        }

        let ctx = seed_main_context(
            space.native_memory_base(),
            is_64bit,
            title_id,
            tag,
            stack_top,
            entry,
            tls_addr,
        );

        let main_thread = GuestThread {
            tid,
            ctx,
            pc: if is_64bit { entry } else { entry & !1 },
            ipc_buffer,
        };

        let image_fingerprint = compute_image_fingerprint(title_id, &image.bytes);
        Self {
            space,
            entry,
            image_base: code_base,
            image_end,
            is_64bit,
            title_id,
            kernel,
            pid,
            layout,
            threads: vec![main_thread],
            // The main thread took the first TLS slot and the user
            // exception-context page the one after it; the next thread takes the
            // page after those.
            next_tls: user_exception_context + TLS_PAGES * PAGE_SIZE,
            tls_region_end: layout.tls_io_region_end,
            stop: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            image_fingerprint,
            pptc_cache_path: None,
            external_jit_invalidator: Arc::new(Mutex::new(None)),
        }
    }

    /// Configure the on-disk Persistent Translation Cache (`pptc.bin`) file
    /// path. When set, hot Tier-1 PCs discovered in prior sessions are
    /// pre-compiled across background worker threads on boot and updated
    /// atomically on exit.
    pub fn set_pptc_cache_path(&mut self, path: Option<std::path::PathBuf>) {
        self.pptc_cache_path = path;
    }

    /// Shared cooperative stop flag for halting all guest threads cleanly from
    /// outside [`run_threaded`](Self::run_threaded) (e.g. window close or timeout).
    #[must_use]
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Shared cooperative pause flag (`F5`) suspending all guest CPU threads
    /// until cleared.
    #[must_use]
    pub fn pause_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.pause)
    }

    /// Returns a live JIT range-invalidation callback that safely evicts stale
    /// L1/L2/fast-table translations whenever guest code memory is patched at
    /// runtime (e.g. toggling Switch 1 / Switch 2 Atmosphère `.text` cheats).
    #[must_use]
    pub fn jit_invalidator_handle(&self) -> crate::cheats::CodeInvalidationCallback {
        let slot = Arc::clone(&self.external_jit_invalidator);
        Arc::new(move |start, end| {
            if let Ok(guard) = slot.lock() {
                if let Some(cb) = guard.as_ref() {
                    cb(start, end);
                }
            }
        })
    }

    /// Exclusive guest end address of the mapped program image.
    #[must_use]
    pub const fn image_end(&self) -> u64 {
        self.image_end
    }

    /// Read-only access to the kernel servicing this process (for tests/setup).
    #[must_use]
    pub const fn kernel(&self) -> &KernelContext {
        &self.kernel
    }

    /// Guest base address the image was loaded at.
    #[must_use]
    pub const fn image_base(&self) -> u64 {
        self.image_base
    }

    /// The owning kernel process ID.
    #[must_use]
    pub const fn pid(&self) -> u64 {
        self.pid
    }

    /// Virtual address space layout (code, heap, alias, stack, TLS, ASLR bounds).
    #[must_use]
    pub const fn layout(&self) -> ryujinx_kernel::memory::AddressSpaceLayout {
        self.layout
    }

    /// Guest entry-point PC.
    #[must_use]
    pub const fn entry(&self) -> u64 {
        self.entry
    }

    /// The main thread's IPC message buffer address (where `svcSendSyncRequest`
    /// marshals its HIPC request).
    #[must_use]
    pub fn ipc_buffer(&self) -> u64 {
        self.threads[0].ipc_buffer
    }

    /// Read-only access to the underlying guest address space (for tests/setup).
    #[must_use]
    pub const fn space(&self) -> &HostMappedAddressSpace {
        &self.space
    }

    /// Mutable access to the underlying guest address space (for setup).
    pub const fn space_mut(&mut self) -> &mut HostMappedAddressSpace {
        &mut self.space
    }

    /// The main thread's JIT execution context (register file).
    #[must_use]
    pub fn context(&self) -> &NativeContext {
        &self.threads[0].ctx
    }
}

/// The live environment one supervisor call is serviced against: the service
/// host, the kernel and the servicing thread, the guest register file + address
/// space, the IPC message-buffer address, and the run's exit state.
struct SvcEnv<'a> {
    server: &'a mut ServerManager,
    kernel: &'a mut KernelContext,
    tid: ThreadId,
    space: &'a mut HostMappedAddressSpace,
    ctx: &'a NativeContext,
    ipc_buffer: u64,
    is_64bit: bool,
    exit: &'a mut ExitState,
    /// Live shared-memory mappings the coordinator refreshes each tick;
    /// `svcMapSharedMemory` records here and `svcUnmapSharedMemory` removes.
    shmem: &'a Mutex<Vec<ShmemMapping>>,
    /// Dynamically mapped NRO executable ranges (`ldr:ro` `LoadNro`).
    dynamic_code_ranges: &'a DynamicCodeRanges,
    /// JIT cache range invalidation hook (invoked on `ldr:ro` `LoadNro`/`UnloadNro`).
    invalidate_jit: &'a (dyn Fn(u64, u64) + Send + Sync + 'a),
    /// Non-zero sleep duration (ns) requested by a blocking IPC command
    /// (`bsd:u` `Poll`, etc.) so `service_threaded_svc` schedules a timed wake.
    ipc_defer_sleep_ns: u64,
}

/// One live (non-static) guest `svcMapSharedMemory` mapping kept updated by the
/// coordinator through an independent `MAP_SHARED` read-write `memfd` alias.
///
/// The guest mapping keeps its requested protection (e.g. `PROT_READ`)
/// permanently — zero `mprotect` toggling — while host services write live
/// updates (HID input, time) directly into the exact same physical `memfd`
/// pages through `alias`. Static regions (e.g. the 17 MiB shared font block)
/// are populated once at map time and never placed in this list.
struct ShmemMapping {
    /// Guest base address of the mapping (used to remove on `svcUnmapSharedMemory`).
    address: u64,
    /// Independent host `PROT_READ | PROT_WRITE` `MAP_SHARED` alias over the
    /// exact same `memfd` physical pages as the guest mapping.
    alias: HostSharedMemoryView,
    /// Service-owned memory source backing this region.
    memory: ServiceMemory,
}

/// Parse the NPDM kernel capabilities (`ACI0`), or fall back to a permissive
/// default for bare-`NSO` test images with no manifest.
fn parse_process_capabilities(image: &ProgramImage, is_switch2: bool) -> KProcessCapabilities {
    let mut capabilities = KProcessCapabilities::default();
    let default_core_mask: u64 = if is_switch2 { 0x3f } else { 0xf };
    if image.kernel_capabilities.is_empty() {
        capabilities.svc_access_mask.fill(0xff);
        capabilities.allowed_cpu_cores_mask = default_core_mask;
        capabilities.allowed_thread_prios_mask = u64::MAX;
    } else {
        let parse_res = if is_switch2 {
            capabilities.parse_user_with_max_cores(&image.kernel_capabilities, 8)
        } else {
            capabilities.parse_user(&image.kernel_capabilities)
        };
        if let Err(err) = parse_res {
            tracing::warn!(
                "Failed to parse NPDM kernel capabilities ({err:?}); falling back to permissive capabilities"
            );
            capabilities.svc_access_mask.fill(0xff);
            if capabilities.allowed_cpu_cores_mask == 0 {
                capabilities.allowed_cpu_cores_mask = default_core_mask;
            }
            if capabilities.allowed_thread_prios_mask == 0 {
                capabilities.allowed_thread_prios_mask = u64::MAX;
            }
        }
    }
    capabilities
}

/// Seed the main thread's initial [`NativeContext`] (entry ABI for `AArch64` or `AArch32`).
fn seed_main_context(
    memory_base: u64,
    is_64bit: bool,
    title_id: u64,
    tag: u32,
    stack_top: u64,
    entry: u64,
    tls_addr: u64,
) -> NativeContext {
    let ctx = NativeContext::new();
    if std::env::var_os("RYUJINX_SVC_TRACE").is_some() {
        eprintln!("[mem] native_memory_base = {memory_base:#x}");
    }
    ctx.set_memory_base(memory_base);
    ctx.set_x(0, 0); // argsPtr (none for a sysmodule)
    ctx.set_x(1, u64::from(tag)); // main thread handle
    if is_64bit {
        ctx.set_x(18, pointer_guard(title_id)); // stack/pointer guard (odd)
        ctx.set_x(31, stack_top); // SP
        ctx.set_x(30, return_sentinel(true)); // LR
    } else {
        ctx.set_x(13, stack_top); // AArch32 SP (R13)
        ctx.set_x(14, return_sentinel(false)); // AArch32 LR (R14)
        ctx.set_pstate_flag(PState::TFlag, (entry & 1) != 0);
    }
    ctx.set_tpidr_ro_el0(i64::from_ne_bytes(tls_addr.to_ne_bytes())); // TPIDRRO_EL0 = TLS
    ctx
}

/// Zero unused `AArch32` SVC output registers (`R{first}..=R3`) matching C# `SyscallGenerator`.
fn zero_a32_tail_regs(ctx: &NativeContext, is_64bit: bool, first_unused: usize) {
    if !is_64bit {
        for r in first_unused..4 {
            ctx.set_x(r, 0);
        }
    }
}

/// Service one supervisor call.
///
/// `svcSendSyncRequest` is dispatched to the HLE service host (the kernel does not
/// model IPC); `svcExitProcess` stops the dispatch loop; every other SVC is
/// serviced by the real kernel under the process's main thread. A kernel
/// rejection is recorded in `env.exit.svc_error` so the run stops with
/// [`ExitReason::SvcError`] rather than continuing on a faked result.
fn handle_svc(svc: u32, env: &mut SvcEnv) {
    let mask_addr = |v: u64| if env.is_64bit { v } else { v & 0xFFFF_FFFF };
    match svc {
        SVC_SEND_SYNC_REQUEST | SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER => {
            let (ipc_addr, handle) = if svc == SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER {
                (
                    mask_addr(env.ctx.get_x(0)),
                    u32::try_from(env.ctx.get_x(2) & 0xFFFF_FFFF).unwrap_or(0),
                )
            } else {
                (
                    env.ipc_buffer,
                    u32::try_from(env.ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0),
                )
            };
            let pid = env.kernel.thread(env.tid).map_or(0, |t| t.owner_process_id);
            maybe_dump_terminate_chain(env.ctx, env.space, ipc_addr);
            let outcome = dispatch_send_sync_request_ex(
                env.server,
                env.kernel,
                pid,
                env.space,
                ipc_addr,
                handle,
                Some(env.dynamic_code_ranges),
                Some(env.invalidate_jit),
            );
            if outcome.result == 0xF601 && std::env::var_os("RYUJINX_SVC_TRACE").is_some() {
                dump_unrouted_request(env.ctx, env.space, handle);
            }
            env.ctx.set_x(0, u64::from(outcome.result));
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
            if let Some(wait_event) = outcome.defer_wait_event {
                let timed = outcome.defer_sleep_ns > 0;
                if env
                    .kernel
                    .wait_on_readable_event(env.tid, wait_event.readable(), timed)
                {
                    env.ipc_defer_sleep_ns = outcome.defer_sleep_ns;
                }
            } else if outcome.defer_sleep_ns > 0 {
                env.kernel.sleep_thread_timed(env.tid);
                env.ipc_defer_sleep_ns = outcome.defer_sleep_ns;
            }
        }
        SVC_EXIT_PROCESS => {
            env.exit.exited = true;
            env.exit.code = mask_addr(env.ctx.get_x(0));
        }
        SVC_MAP_SHARED_MEMORY => handle_map_shared_memory_svc(env),
        SVC_UNMAP_SHARED_MEMORY => handle_unmap_shared_memory_svc(env),
        ryujinx_kernel::kernel::svc::CLOSE_HANDLE => {
            let handle = u32::try_from(env.ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0);
            let pid = env.kernel.thread(env.tid).map_or(0, |t| t.owner_process_id);
            let closed_session = env.server.close_session_handle(handle);
            let closed_kernel = if closed_session {
                false
            } else {
                env.kernel
                    .close_handle(pid, i32::from_ne_bytes(handle.to_ne_bytes()))
            };
            let known_hle = closed_session
                || closed_kernel
                || env.server.memory(handle).is_some()
                || env.server.event_is_signaled(handle).is_some();
            let result = if known_hle {
                0u64
            } else {
                u64::from(u32::from_ne_bytes(
                    ryujinx_horizon_common::kernel_result::INVALID_HANDLE
                        .error_code()
                        .to_ne_bytes(),
                ))
            };
            env.ctx.set_x(0, result);
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
        }
        SVC_BREAK => {
            let reason = if env.is_64bit {
                env.ctx.get_x(0)
            } else {
                (env.ctx.get_x(0) & 0xFFFF_FFFF) | ((env.ctx.get_x(1) & 0xFFFF_FFFF) << 32)
            };
            trace_guest_break(
                reason,
                mask_addr(env.ctx.get_x(1)),
                mask_addr(env.ctx.get_x(2)),
                env.space,
            );
            if reason & BREAK_NOTIFICATION_FLAG == 0 {
                trace_guest_break_chain(env.ctx, env.space);
                env.exit.broke = Some(reason);
            } else {
                env.ctx.set_x(0, 0);
            }
        }
        SVC_CONNECT_TO_NAMED_PORT => {
            let name_addr = mask_addr(env.ctx.get_x(1));
            if let Some(handle) = dispatch_connect_to_named_port(env.space, name_addr) {
                env.ctx.set_x(1, u64::from(handle));
                env.ctx.set_x(0, 0);
                zero_a32_tail_regs(env.ctx, env.is_64bit, 2);
            } else {
                env.ctx.set_x(0, u64::from(NAMED_PORT_NOT_FOUND));
                zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
            }
        }
        ryujinx_kernel::kernel::svc::CONTROL_CODE_MEMORY => {
            let op = u32::try_from(env.ctx.get_x(1) & 0xFFFF_FFFF).unwrap_or(u32::MAX);
            let (address, size, permission) = if env.is_64bit {
                (
                    env.ctx.get_x(2),
                    env.ctx.get_x(3),
                    u32::try_from(env.ctx.get_x(4) & 0xFFFF_FFFF).unwrap_or(0),
                )
            } else {
                let r = |i: usize| env.ctx.get_x(i) & 0xFFFF_FFFF;
                (
                    r(2) | (r(3) << 32),
                    r(4) | (r(5) << 32),
                    u32::try_from(r(6)).unwrap_or(0),
                )
            };
            let mut guest = NativeGuestContext::new(env.ctx, env.space);
            let res = if env.is_64bit {
                env.kernel.handle_svc(svc, &mut guest, env.tid)
            } else {
                env.kernel.handle_svc_32(svc, &mut guest, env.tid)
            };
            if let Err(error) = res {
                env.exit.svc_error = Some((svc, format!("{error:?}")));
            } else if env.ctx.get_x(0) == 0 && size > 0 {
                let end = address.saturating_add(size);
                // CodeMemoryOperation: 1 = MapToOwner (RX/R), 3 = UnmapFromOwner.
                if op == 1 && (permission & KMemoryPermission::EXECUTE.bits()) != 0 {
                    if let Ok(mut ranges) = env.dynamic_code_ranges.write() {
                        ranges.push((address, end));
                    }
                    (env.invalidate_jit)(address, end);
                } else if op == 3 {
                    if let Ok(mut ranges) = env.dynamic_code_ranges.write() {
                        ranges.retain(|&(s, e)| !(s == address && e == end));
                    }
                    (env.invalidate_jit)(address, end);
                }
            }
        }
        other => {
            let mut guest = NativeGuestContext::new(env.ctx, env.space);
            let res = if env.is_64bit {
                env.kernel.handle_svc(other, &mut guest, env.tid)
            } else {
                env.kernel.handle_svc_32(other, &mut guest, env.tid)
            };
            if let Err(error) = res {
                env.exit.svc_error = Some((other, format!("{error:?}")));
            }
        }
    }
}

/// Handle `svcMapSharedMemory(W0 handle, X1/R1 address, X2/R2 size, W3 permission)`.
fn handle_map_shared_memory_svc(env: &mut SvcEnv) {
    let mask_addr = |v: u64| if env.is_64bit { v } else { v & 0xFFFF_FFFF };
    let handle = u32::try_from(env.ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0);
    let address = mask_addr(env.ctx.get_x(1));
    let size = mask_addr(env.ctx.get_x(2));
    let permission = KMemoryPermission::from_bits_truncate(
        u32::try_from(env.ctx.get_x(3) & 0xFFFF_FFFF).unwrap_or(0),
    );
    if std::env::var_os("RYUJINX_SHMEM_TRACE").is_some() {
        let len = env.server.read_memory(handle).map_or(0, |b| b.len());
        eprintln!(
            "[shmem] MapSharedMemory(handle={handle:#x} addr={address:#x} size={size:#x}) service_bytes={len:#x}"
        );
    }
    match map_shared_memory(env, handle, address, size, permission) {
        Ok(live_mapping) => {
            if let Some(mapping) = live_mapping {
                env.shmem.lock().expect("shmem").push(mapping);
            }
            env.ctx.set_x(0, 0);
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
        }
        Err(result) => {
            // Return the Horizon kernel error code (e.g. `InvalidCurrentMemory`
            // 0xd401 when Unity/libnx probes a busy VA and retries another slot)
            // rather than aborting the guest process (matches C# `Syscall.MapSharedMemory`).
            let code = u32::from_ne_bytes(result.error_code().to_ne_bytes());
            env.ctx.set_x(0, u64::from(code));
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
        }
    }
}

/// Handle `svcUnmapSharedMemory(W0 handle, X1/R1 address, X2/R2 size)`.
fn handle_unmap_shared_memory_svc(env: &mut SvcEnv) {
    let mask_addr = |v: u64| if env.is_64bit { v } else { v & 0xFFFF_FFFF };
    let handle = u32::try_from(env.ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0);
    let address = mask_addr(env.ctx.get_x(1));
    let size = mask_addr(env.ctx.get_x(2));
    let pid = env.kernel.thread(env.tid).map(|t| t.owner_process_id);
    let outcome = pid.map_or(
        Err(ryujinx_horizon_common::kernel_result::INVALID_HANDLE),
        |pid| {
            let khandle = i32::from_ne_bytes(handle.to_ne_bytes());
            env.kernel
                .unmap_kernel_shared_memory(pid, khandle, address, size)
                .unwrap_or_else(|| env.kernel.unmap_shared_memory(pid, address, size))
        },
    );
    match outcome {
        Ok(()) => {
            env.shmem
                .lock()
                .expect("shmem")
                .retain(|m| m.address != address);
            env.ctx.set_x(0, 0);
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
        }
        Err(result) => {
            let code = u32::from_ne_bytes(result.error_code().to_ne_bytes());
            env.ctx.set_x(0, u64::from(code));
            zero_a32_tail_regs(env.ctx, env.is_64bit, 1);
        }
    }
}

/// The kernel memory state an NSO segment is mapped with. Text and rodata are
/// `CodeStatic`; data/`.bss` is `CodeMutable` -- a `MapAllowed` state, so the
/// runtime can `svcMapMemory`-alias its own data pages (a single `CodeStatic`
/// region would reject that). Mirrors how Horizon maps an NSO's segments.
const fn segment_state(kind: SegmentKind) -> MemoryState {
    match kind {
        SegmentKind::Text | SegmentKind::Rodata => MemoryState::CODE_STATIC,
        SegmentKind::Data => MemoryState::CODE_MUTABLE,
    }
}

/// Map the process's thread-local pages and return the user-exception-context
/// address. Two zeroed `THREAD_LOCAL` pages: the main thread's TLS page (its
/// first 0x100 bytes are the IPC message buffer) and the process's user
/// exception-context page. The latter is what `svcGetInfo(UserExceptionContextAddress)`
/// reports (C# `KProcess.ParseProcessInfo` allocates it via
/// `AllocateThreadLocalStorage`); the guest crt0 reads that address and writes
/// its exception-handling context there during init, so a missing/`0` mapping
/// faults the guest to a near-null page before it ever reaches `main`.
fn map_thread_local_pages(kernel: &mut KernelContext, pid: u64, tls_addr: u64) -> u64 {
    kernel
        .map_process_region(
            pid,
            tls_addr,
            TLS_PAGES,
            MemoryState::THREAD_LOCAL,
            KMemoryPermission::READ_AND_WRITE,
        )
        .expect("map tls");
    let user_exception_context = tls_addr + TLS_PAGES * PAGE_SIZE;
    kernel
        .map_process_region(
            pid,
            user_exception_context,
            TLS_PAGES,
            MemoryState::THREAD_LOCAL,
            KMemoryPermission::READ_AND_WRITE,
        )
        .expect("map user exception context");
    kernel.set_process_user_exception_context_address(pid, user_exception_context);
    user_exception_context
}

/// Map each NSO segment into the process page table as read-write, committing
/// the shared backing pages the JIT reads. Each segment carries its real memory
/// state: text/rodata as `CodeStatic`, data/.bss as `CodeMutable` (a `MapAllowed`
/// state, so the runtime can `svcMapMemory`-alias its own data pages). Spans run
/// from each segment start to the next (the last to the image end) so the whole
/// image is covered with no gaps. Permissions are read-write here so the image
/// write and crt0 relocations succeed; [`apply_text_permissions`] hardens text.
fn map_image_segments(
    kernel: &mut KernelContext,
    pid: u64,
    image: &ProgramImage,
    code_base: u64,
    image_end_offset: u64,
) {
    for (i, segment) in image.segments.iter().enumerate() {
        let next_start = image
            .segments
            .get(i + 1)
            .map_or(image_end_offset, |next| next.addr - image.base);
        let start_offset = segment.addr - image.base;
        let pages = (next_start - start_offset) / PAGE_SIZE;
        if pages == 0 {
            continue;
        }
        kernel
            .map_process_region(
                pid,
                code_base + start_offset,
                pages,
                segment_state(segment.kind),
                KMemoryPermission::READ_AND_WRITE,
            )
            .expect("map code segment");
    }
}

/// Apply faithful executable permission (`R-X`) to each module's text segment
/// after the image bytes are written -- mirroring C# `LoadIntoMemory`'s order
/// (Write, then `SetProcessMemoryPermission`). The guest dynamic linker (rtld)
/// enumerates modules by their `svcQueryMemory` permissions, so each module's
/// text must read back as executable for it to be discovered; the all-RW load
/// default hid them, and the rtld found only the first two of four modules
/// (leaving cross-module symbols like `nn::init::Start` unresolved). Each text
/// span runs from the segment start to the next segment (rodata), which stays
/// read-write along with data so crt0's RELRO relocations do not fault.
fn apply_text_permissions(
    kernel: &mut KernelContext,
    pid: u64,
    image: &ProgramImage,
    code_base: u64,
    _image_end_offset: u64,
) {
    // C# `ProcessLoaderHelper.LoadIntoMemory`: after writing the image bytes,
    // each module's text is hardened to R-X and its rodata to R-- (the data +
    // .bss span stays RW), each over the segment's page-aligned-up length.
    // Rodata being R-- (not the mapped-RW default) is load-bearing: the guest
    // SDK's module walk (`svcQueryMemory` over the module regions, e.g. the NVN
    // driver bootstrap) keys on the distinct r-- rodata region, and a merged or
    // writable rodata makes it mis-classify the module and skip its driver init.
    for segment in &image.segments {
        let permission = match segment.kind {
            SegmentKind::Text => KMemoryPermission::READ_AND_EXECUTE,
            SegmentKind::Rodata => KMemoryPermission::READ,
            // Data (+ .bss) is already mapped RW (CodeMutable).
            SegmentKind::Data => continue,
        };
        let size = segment.size.next_multiple_of(PAGE_SIZE);
        if size == 0 {
            continue;
        }
        kernel
            .set_process_memory_permission(
                pid,
                code_base + (segment.addr - image.base),
                size,
                permission,
            )
            .expect("reprotect segment permission");
    }
}

/// Map the service-owned shared-memory region behind `handle` into the guest
/// address space at `address` and populate it with the service's current bytes.
///
/// The handle was vended by an HLE service command (a copy handle in the IPC
/// reply, e.g. `time:*`'s `GetSharedMemoryNativeHandle`), so it indexes the
/// [`ServerManager`]'s memory table -- not a kernel object. The kernel commits
/// identity-backed pages at `address` and records the `SharedMemory` state (so a
/// later `svcQueryMemory` agrees), then the service's bytes are written into the
/// freshly committed backing the JIT shares. The byte snapshot reflects the
/// region's state at map time; a continuously-updated region (the time block)
/// would need a host-side updater, tracked separately.
fn map_shared_memory(
    env: &mut SvcEnv,
    handle: u32,
    address: u64,
    size: u64,
    permission: KMemoryPermission,
) -> Result<Option<ShmemMapping>, ryujinx_horizon_common::Result> {
    let pid = env
        .kernel
        .thread(env.tid)
        .map(|t| t.owner_process_id)
        .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?;
    let Some(memory) = env.server.memory(handle) else {
        let khandle = i32::from_ne_bytes(handle.to_ne_bytes());
        if let Some(res) = env
            .kernel
            .map_kernel_shared_memory(pid, khandle, address, size, permission)
        {
            res?;
            return Ok(None);
        }
        return Err(ryujinx_horizon_common::kernel_result::INVALID_HANDLE);
    };

    // Map the guest pages with their final protection ONCE; never re-mprotect
    // them on later ticks.
    env.kernel.map_shared_memory(pid, address, size)?;
    env.kernel
        .protect_shared_memory(pid, address, size, permission)?;

    // Create an independent host RW `MAP_SHARED` alias over the exact same
    // `memfd` physical pages so host writes are instantly visible to the guest
    // without ever touching the guest mapping's protection bits.
    let mut alias = env
        .space
        .map_host_rw_alias(address, size)
        .ok_or(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY)?;
    alias.as_mut_slice().fill(0);
    memory.copy_into(alias.as_mut_slice());

    if memory.is_static() {
        // Static regions (e.g. 17 MiB shared font) never change after initial
        // population; drop the host RW alias immediately so zero periodic work
        // or extra VA mapping remains.
        Ok(None)
    } else {
        Ok(Some(ShmemMapping {
            address,
            alias,
            memory,
        }))
    }
}

/// Direct-mapped per-thread L1 JIT cache size (power of two; 16,384 slots ~ 384 KiB).
const L1_CACHE_SLOTS: usize = 16_384;
const L1_CACHE_MASK: usize = L1_CACHE_SLOTS - 1;
/// Sentinel empty key in [`L1CacheEntry`].
const L1_EMPTY_KEY: u64 = u64::MAX;
/// Number of executions of a Tier-0 function before requesting background Tier-1
/// optimizing recompilation (`opt_level = "speed"` + full SSA register promotion).
/// Sized so genuinely hot inner gameplay loops promote quickly while warm
/// menu/loading code avoids saturating CPU+iGPU shared TDP budgets.
const TIER1_PROMOTE_HITS: u32 = 1024;
/// Exact-tag hit threshold for per-thread Tier-0 counters on the flat fast-table path.
const TIER1_PROMOTE_HITS_U16: u16 = 1024;
/// How often a Tier-0 L1 entry peeks L2 for a completed Tier-1 upgrade.
const TIER1_REFRESH_MASK: u32 = 0x3F;

/// Maximum executable image size (512 MiB) backed by [`FastJitTable`].
const FAST_JIT_TABLE_MAX_IMAGE_BYTES: u64 = 512 * 1024 * 1024;

/// Lock-free flat direct-indexed native JIT dispatch table for 64-bit guest code.
///
/// Maps each 4-byte `AArch64` instruction slot `(pc - image_base) >> 2` to a
/// single `AtomicU64` packing `(fn_ptr & !1) | u64::from(high_cq)` (valid
/// because `JitCache` aligns every entry to at least 4 bytes). Backed by an
/// anonymous demand-paged `MmapMut`, eliminating L1 conflict misses, `RwLock`
/// read/write contention, `SipHash` lookups, and `Arc` refcount ping-pong.
struct FastJitTable {
    image_base: u64,
    image_size: u64,
    _mmap: memmap2::MmapMut,
    ptr: *const AtomicU64,
    len: usize,
}

// SAFETY: `FastJitTable` exposes only atomic loads/stores into its owned
// `MmapMut` allocation whose base address is stable for the lifetime of `self`.
unsafe impl Send for FastJitTable {}
// SAFETY: All concurrent accesses go through `AtomicU64` operations.
unsafe impl Sync for FastJitTable {}

impl FastJitTable {
    fn new(image_base: u64, image_end: u64) -> Option<Self> {
        let image_size = image_end.checked_sub(image_base)?;
        if image_size == 0 || image_size > FAST_JIT_TABLE_MAX_IMAGE_BYTES {
            return None;
        }
        let slots = usize::try_from(image_size.div_ceil(4)).ok()?;
        let byte_len = slots.checked_mul(std::mem::size_of::<AtomicU64>())?;
        let mmap = memmap2::MmapMut::map_anon(byte_len).ok()?;
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = mmap.as_ptr().cast::<AtomicU64>();
        Some(Self {
            image_base,
            image_size,
            _mmap: mmap,
            ptr,
            len: slots,
        })
    }

    #[inline]
    fn get(&self, pc: u64) -> Option<(GuestFunction, bool)> {
        let off = pc.wrapping_sub(self.image_base);
        if off >= self.image_size || (off & 3) != 0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        let idx = (off >> 2) as usize;
        if idx >= self.len {
            return None;
        }
        // SAFETY: `idx < self.len` is checked above and `self.ptr` points into
        // `self._mmap`, which is page-aligned and alive for the lifetime of `&self`.
        let raw = unsafe { (*self.ptr.add(idx)).load(Ordering::Acquire) };
        if raw == 0 {
            return None;
        }
        let high_cq = (raw & 1) != 0;
        let fn_addr = raw & !1;
        #[allow(clippy::cast_possible_truncation)]
        let fn_usize = fn_addr as usize;
        // SAFETY: Non-zero entries were stored by `insert` from a live
        // `TranslatedFunction::func()` whose backing `JitCache` outlives this table.
        let func: GuestFunction = unsafe { std::mem::transmute(fn_usize) };
        Some((func, high_cq))
    }

    fn insert(&self, pc: u64, func: GuestFunction, high_cq: bool) {
        let off = pc.wrapping_sub(self.image_base);
        if off >= self.image_size || (off & 3) != 0 {
            return;
        }
        #[allow(clippy::cast_possible_truncation)]
        let idx = (off >> 2) as usize;
        if idx >= self.len {
            return;
        }
        let addr = func as usize as u64;
        if addr == 0 || (addr & 1) != 0 {
            return;
        }
        let packed = addr | u64::from(high_cq);
        // SAFETY: `idx < self.len` is checked above and `self.ptr` is 8-byte aligned.
        unsafe { (*self.ptr.add(idx)).store(packed, Ordering::Release) };
    }

    fn invalidate_range(&self, start: u64, end: u64) {
        let image_end = self.image_base.saturating_add(self.image_size);
        let lo = start.max(self.image_base);
        let hi = end.min(image_end);
        if lo >= hi {
            return;
        }
        #[allow(clippy::cast_possible_truncation)]
        let idx_start = ((lo - self.image_base) >> 2) as usize;
        #[allow(clippy::cast_possible_truncation)]
        let idx_end = (((hi - self.image_base).div_ceil(4)) as usize).min(self.len);
        for idx in idx_start..idx_end {
            // SAFETY: `idx < self.len` and `self.ptr` is 8-byte aligned.
            unsafe { (*self.ptr.add(idx)).store(0, Ordering::Release) };
        }
    }
}

/// One direct-mapped per-thread L1 JIT cache slot (zero locks, zero hashing).
#[derive(Clone, Copy)]
struct L1CacheEntry {
    key: u64,
    func: Option<GuestFunction>,
    guest_size: u64,
    high_cq: bool,
    hits: u32,
}

impl L1CacheEntry {
    const EMPTY: Self = Self {
        key: L1_EMPTY_KEY,
        func: None,
        guest_size: 0,
        high_cq: false,
        hits: 0,
    };
}

/// Exact 0x320-byte `ThreadContext` snapshot for `svcGetThreadContext3` (SVC 0x33),
/// mirroring C# `Ryujinx.HLE.HOS.Kernel.SupervisorCall.ThreadContext`.
#[derive(Clone, Default)]
struct ThreadContextSnapshot {
    x: [u64; 32],
    pc: u64,
    pstate: u32,
    v: [[u8; 16]; 32],
    fpcr: u32,
    fpsr: u32,
    tpidr: u64,
}

impl ThreadContextSnapshot {
    fn capture(ctx: &NativeContext, pc: u64, is_64bit: bool) -> Self {
        let mut x = [0u64; 32];
        if is_64bit {
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = ctx.get_x(i);
            }
        } else {
            for (i, slot) in x.iter_mut().take(15).enumerate() {
                *slot = ctx.get_x(i) & 0xFFFF_FFFF;
            }
        }
        let mut v = [[0u8; 16]; 32];
        let v_count = if is_64bit { 32 } else { 16 };
        for (i, slot) in v.iter_mut().take(v_count).enumerate() {
            *slot = ctx.get_v(i).to_bytes();
        }
        let pstate = (u32::from(ctx.get_pstate_flag(PState::NFlag)) << 31)
            | (u32::from(ctx.get_pstate_flag(PState::ZFlag)) << 30)
            | (u32::from(ctx.get_pstate_flag(PState::CFlag)) << 29)
            | (u32::from(ctx.get_pstate_flag(PState::VFlag)) << 28);
        let raw_tpidr = u64::from_ne_bytes(ctx.get_tpidr_ro_el0().to_ne_bytes());
        let tpidr = if is_64bit {
            raw_tpidr
        } else {
            raw_tpidr & 0xFFFF_FFFF
        };
        Self {
            x,
            pc: if is_64bit { pc } else { pc & 0xFFFF_FFFF },
            pstate,
            v,
            fpcr: 0,
            fpsr: 0,
            tpidr,
        }
    }

    fn to_horizon_bytes(&self) -> [u8; 0x320] {
        let mut out = [0u8; 0x320];
        // X0..X28 (0x000..0x0E8), FP=X29 (0x0E8), LR=X30 (0x0F0), SP=X31 (0x0F8)
        for (i, &val) in self.x.iter().enumerate() {
            let off = i * 8;
            out[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        out[0x100..0x108].copy_from_slice(&self.pc.to_le_bytes());
        out[0x108..0x10C].copy_from_slice(&self.pstate.to_le_bytes());
        // 0x10C..0x110 padding
        for (i, bytes) in self.v.iter().enumerate() {
            let off = 0x110 + i * 16;
            out[off..off + 16].copy_from_slice(bytes);
        }
        out[0x310..0x314].copy_from_slice(&self.fpcr.to_le_bytes());
        out[0x314..0x318].copy_from_slice(&self.fpsr.to_le_bytes());
        out[0x318..0x320].copy_from_slice(&self.tpidr.to_le_bytes());
        out
    }
}

/// Sentinel stored in `SchedNotify::selected_cores` when a virtual core is idle.
const NO_SELECTED_TID: u32 = u32::MAX;
/// Sentinel stored in `ThreadActivityState::held_core` when the thread does not
/// currently hold exclusive execution ownership of any virtual core.
const NO_HELD_CORE: u8 = u8::MAX;
/// `ThreadActivityState::sched_flags` bit 0: thread is not selected on any of the 4 virtual cores.
const SCHED_FLAG_NOT_SELECTED: u8 = 1 << 0;
/// `ThreadActivityState::sched_flags` bit 1: thread is paused via `svcSetThreadActivity`.
const SCHED_FLAG_ACTIVITY_PAUSE: u8 = 1 << 1;
/// `ThreadActivityState::sched_flags` bit 2: thread was migrated to a different
/// virtual core and must release its old `CoreSlot` and acquire the new one.
const SCHED_FLAG_MIGRATE: u8 = 1 << 2;
/// Horizon OS TLS byte offset of `UserDisableCount` (`u16`, non-zero disables
/// user-mode preemption on the thread's current core).
const TLS_USER_DISABLE_COUNT_OFFSET: u64 = 0x100;
/// Horizon OS TLS byte offset of `UserInterruptFlag` (`u16`, set to `1` when
/// the kernel pins the thread on an interrupt/SVC while `UserDisableCount != 0`).
const TLS_USER_INTERRUPT_FLAG_OFFSET: u64 = 0x102;

/// Read the thread's Horizon TLS `UserDisableCount` (`[TPIDRRO_EL0 + 0x100]`).
#[inline]
fn read_user_disable_count(memory_base: u64, addr_space_size: u64, ipc_buffer: u64) -> u16 {
    if ipc_buffer == 0
        || (ipc_buffer & 1) != 0
        || ipc_buffer.saturating_add(TLS_USER_DISABLE_COUNT_OFFSET + 2) > addr_space_size
    {
        return 0;
    }
    let ptr = memory_base
        .wrapping_add(ipc_buffer)
        .wrapping_add(TLS_USER_DISABLE_COUNT_OFFSET) as *const AtomicU16;
    // SAFETY: `ipc_buffer` is a 2-byte-aligned mapped TLS slot within `[0, addr_space_size)`.
    unsafe { (*ptr).load(Ordering::Acquire) }
}

/// Write the thread's Horizon TLS `UserInterruptFlag` (`[TPIDRRO_EL0 + 0x102]`).
#[inline]
fn write_user_interrupt_flag(memory_base: u64, addr_space_size: u64, ipc_buffer: u64, value: u16) {
    if ipc_buffer == 0
        || (ipc_buffer & 1) != 0
        || ipc_buffer.saturating_add(TLS_USER_INTERRUPT_FLAG_OFFSET + 2) > addr_space_size
    {
        return;
    }
    let ptr = memory_base
        .wrapping_add(ipc_buffer)
        .wrapping_add(TLS_USER_INTERRUPT_FLAG_OFFSET) as *const AtomicU16;
    // SAFETY: `ipc_buffer` is a 2-byte-aligned mapped TLS slot within `[0, addr_space_size)`.
    unsafe { (*ptr).store(value, Ordering::Release) };
}

/// Per-virtual-core execution gate enforcing strict single-thread-per-core
/// Horizon OS mutual exclusion: at most one host thread may execute guest JIT
/// instructions on virtual core `c` at any instant.
struct CoreSlot {
    owner: Mutex<Option<ThreadId>>,
    cvar: Condvar,
}

impl CoreSlot {
    const fn new() -> Self {
        Self {
            owner: Mutex::new(None),
            cvar: Condvar::new(),
        }
    }
}

/// Per-thread scheduler selection, cooperative pause & register snapshot state
/// (shared between the 4-core Horizon scheduler and `svcSetThreadActivity` /
/// `svcGetThreadContext3`).
struct ThreadActivityState {
    /// Bitmask of [`SCHED_FLAG_NOT_SELECTED`] and [`SCHED_FLAG_ACTIVITY_PAUSE`].
    /// Checked with a single `Relaxed` load on the hot JIT dispatch loop.
    sched_flags: AtomicU8,
    /// Virtual core index (`0..4`) currently exclusively held by this thread,
    /// or [`NO_HELD_CORE`] when parked / in SVC / compiling.
    held_core: AtomicU8,
    is_paused: AtomicBool,
    /// Set once this thread has completed at least one blocking/yielding SVC or
    /// exited, distinguishing freshly-spawned threads waiting for their first
    /// CPU slice on a shared core from steady-state background threads.
    has_blocked_once: AtomicBool,
    /// Guest TLS / IPC buffer address (`TPIDRRO_EL0`) for Horizon OS
    /// `UserDisableCount` (`+0x100`) and `UserInterruptFlag` (`+0x102`).
    ipc_buffer: u64,
    snapshot: Mutex<ThreadContextSnapshot>,
}

impl ThreadActivityState {
    fn new(ipc_buffer: u64) -> Self {
        Self {
            sched_flags: AtomicU8::new(SCHED_FLAG_NOT_SELECTED),
            held_core: AtomicU8::new(NO_HELD_CORE),
            is_paused: AtomicBool::new(false),
            has_blocked_once: AtomicBool::new(false),
            ipc_buffer,
            snapshot: Mutex::new(ThreadContextSnapshot::default()),
        }
    }
}

/// Shared scheduler notification handles accessed under `kernel.lock()` from
/// SVCs, `KTimeManager` timeouts, `tick_services`, and thread startup/exit.
#[derive(Clone)]
struct SchedNotify {
    /// Currently selected guest `ThreadId` per virtual core `0..MAX_GUEST_CORES`, or [`NO_SELECTED_TID`].
    selected_cores: Arc<[AtomicU32; MAX_GUEST_CORES]>,
    /// Per-virtual-core mutual-exclusion gates ensuring zero concurrent guest
    /// execution overlap between two threads assigned to the same virtual core.
    core_slots: Arc<[CoreSlot; MAX_GUEST_CORES]>,
    /// Per-thread scheduler & cooperative pause state.
    thread_activity: Arc<Mutex<HashMap<ThreadId, Arc<ThreadActivityState>>>>,
    /// Host-thread handles by guest thread id, for unparking.
    registry: Arc<Mutex<HashMap<ThreadId, Thread>>>,
}

impl SchedNotify {
    fn new() -> Self {
        Self {
            selected_cores: Arc::new(std::array::from_fn(|_| AtomicU32::new(NO_SELECTED_TID))),
            core_slots: Arc::new(std::array::from_fn(|_| CoreSlot::new())),
            thread_activity: Arc::new(Mutex::new(HashMap::new())),
            registry: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn is_selected(&self, tid: ThreadId) -> bool {
        self.selected_core_of(tid).is_some()
    }

    fn selected_core_of(&self, tid: ThreadId) -> Option<usize> {
        for (c, slot) in self.selected_cores.iter().enumerate() {
            if slot.load(Ordering::Acquire) == tid {
                return Some(c);
            }
        }
        None
    }

    fn selected_snapshot(&self) -> [Option<ThreadId>; MAX_GUEST_CORES] {
        std::array::from_fn(|c| {
            let v = self.selected_cores[c].load(Ordering::Acquire);
            (v != NO_SELECTED_TID).then_some(v)
        })
    }

    fn notify_all_core_slots(&self) {
        for slot in self.core_slots.iter() {
            let _guard = slot.owner.lock().expect("core_slot");
            slot.cvar.notify_all();
        }
    }
}

/// Release this thread's exclusive execution hold on its virtual core (if any),
/// waking any newly-selected thread waiting to enter that core.
fn release_held_core(notify: &SchedNotify, tid: ThreadId, activity: &ThreadActivityState) {
    let c = activity.held_core.swap(NO_HELD_CORE, Ordering::AcqRel);
    if (c as usize) < MAX_GUEST_CORES {
        let slot = &notify.core_slots[c as usize];
        let mut owner = slot.owner.lock().expect("core_slot");
        if *owner == Some(tid) {
            *owner = None;
            drop(owner);
            slot.cvar.notify_all();
        }
    }
}

/// Re-run the 4-core Horizon priority scheduler under an already-held `kernel`
/// lock, publish the selected threads to `notify.selected_cores`, update every
/// registered thread's `SCHED_FLAG_NOT_SELECTED` bit, and unpark any thread
/// that is now selected and parked.
fn reconcile_schedule_locked(kernel: &mut KernelContext, notify: &SchedNotify) {
    let selected = kernel.select_scheduled_threads();
    for (c, sel) in selected.iter().enumerate() {
        notify.selected_cores[c].store(sel.unwrap_or(NO_SELECTED_TID), Ordering::Release);
    }
    let activity_map = notify.thread_activity.lock().expect("thread_activity");
    let registry = notify.registry.lock().expect("registry");
    for (&other_tid, act) in activity_map.iter() {
        if let Some(target_core) = selected.iter().position(|&s| s == Some(other_tid)) {
            let held = act.held_core.load(Ordering::Acquire);
            if usize::from(held) < MAX_GUEST_CORES && usize::from(held) != target_core {
                act.sched_flags
                    .fetch_or(SCHED_FLAG_MIGRATE, Ordering::Release);
            }
            let prev = act
                .sched_flags
                .fetch_and(!SCHED_FLAG_NOT_SELECTED, Ordering::AcqRel);
            if (prev & SCHED_FLAG_ACTIVITY_PAUSE) == 0
                && ((prev & SCHED_FLAG_NOT_SELECTED) != 0 || act.is_paused.load(Ordering::Acquire))
            {
                if let Some(handle) = registry.get(&other_tid) {
                    handle.unpark();
                }
            }
        } else {
            act.sched_flags
                .fetch_or(SCHED_FLAG_NOT_SELECTED, Ordering::Release);
        }
    }
}

/// Shared L2 JIT function table (Tier-0 entries upgraded in-place to Tier-1).
type JitL2Cache = Arc<RwLock<HashMap<(u64, bool), Arc<TranslatedFunction>>>>;

/// Synchronization gate for an in-flight Tier-0 compilation of one `(pc, is_thumb)` key.
type Tier0InflightGate = Arc<(Mutex<bool>, Condvar)>;

/// Per-PC table of active Tier-0 compilations for cross-core deduplication.
type Tier0InflightMap = Mutex<HashMap<(u64, bool), Tier0InflightGate>>;

/// RAII guard that removes a `(pc, is_thumb)` entry from [`Tier0InflightMap`]
/// and wakes waiting sibling guest cores once Tier-0 translation finishes.
struct Tier0InflightGuard<'a> {
    map: &'a Tier0InflightMap,
    key: (u64, bool),
    gate: Tier0InflightGate,
}

impl Drop for Tier0InflightGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.map.lock() {
            g.remove(&self.key);
        }
        if let Ok(mut done) = self.gate.0.lock() {
            *done = true;
        }
        self.gate.1.notify_all();
    }
}

/// Shared state for a host-thread (`run_threaded`) execution: one OS thread per
/// guest thread, with the kernel, service host, and address space behind locks
/// (lock order: kernel -> server -> space -> exit; `kernel` is always taken first).
#[derive(Clone)]
struct ThreadedShared {
    /// Strict FIFO mutex so a high-frequency polling guest thread (e.g.
    /// `nifm:u` `Submit`/`GetRequestState` loops on Windows) cannot barge in
    /// ahead of sibling guest threads waiting to execute SVCs or IPC.
    kernel: Arc<FairMutex<KernelContext>>,
    server: Arc<Mutex<ServerManager>>,
    space: Arc<Mutex<HostMappedAddressSpace>>,
    exit: Arc<Mutex<ExitState>>,
    /// Set once any thread records a terminal condition; every dispatcher loop
    /// checks it between blocks and unwinds, and parked threads wake and stop.
    stop: Arc<AtomicBool>,
    /// Set when the frontend pauses emulation (`F5`); guest threads sleep cleanly
    /// between blocks until resumed or stopped.
    pause: Arc<AtomicBool>,
    /// Shared JIT translator & executable code cache across all guest threads
    /// (eliminates per-thread 128 MiB mmaps and duplicate cross-thread compiles).
    translator: Arc<Translator>,
    /// Shared L2 compiled-function table (Tier-0 entries upgraded in-place to Tier-1).
    jit_l2: JitL2Cache,
    /// Monotonic invalidation epoch bumped on dynamic code map/unmap (`ldr:ro`
    /// `LoadNro`/`UnloadNro`) so every guest thread flushes its private L1 JIT
    /// cache and in-flight Tier-1 compiles discard stale code.
    jit_epoch: Arc<AtomicU64>,
    /// Set whenever a static-image function is newly compiled (Tier-0) or
    /// upgraded (Tier-1) so warm sessions skip rewriting unchanged PPTC files.
    pptc_dirty: Arc<AtomicBool>,
    /// Static main-program code span `[image_base, image_end)` eligible for PPTC.
    image_base: u64,
    image_end: u64,
    /// Optional lock-free direct-indexed 64-bit dispatch table (`[image_base, image_end)`).
    fast_table: Option<Arc<FastJitTable>>,
    /// Non-blocking queue feeding background Tier-1 optimizing compiler workers.
    tier1_tx: mpsc::SyncSender<(u64, bool)>,
    /// Deduplication set for pending/completed Tier-1 promotion requests.
    tier1_queued: Arc<Mutex<HashSet<(u64, bool)>>>,
    /// Per-PC in-flight Tier-0 compilation gates so concurrent guest cores
    /// hitting the same cold PC compile it once instead of racing and leaking
    /// duplicate `JitCache` allocations.
    tier0_inflight: Arc<Tier0InflightMap>,
    /// Scheduler core selection + per-thread activity/unpark notification.
    sched_notify: SchedNotify,
    /// Cooperative pause & register snapshots per guest thread (`svcSetThreadActivity`).
    thread_activity: Arc<Mutex<HashMap<ThreadId, Arc<ThreadActivityState>>>>,
    /// Host-thread handles by guest thread id, for unparking.
    registry: Arc<Mutex<HashMap<ThreadId, Thread>>>,
    /// Guest thread ids already given a host thread (so each is spawned once).
    spawned: Arc<Mutex<HashSet<ThreadId>>>,
    /// Wakes a thread whose `svcWaitProcessWideKeyAtomic` finite timeout elapses
    /// before a signal (the kernel's future-invocation timer).
    time_manager: Arc<KTimeManager>,
    /// Total guest blocks executed across all host threads (bring-up progress
    /// signal: rising = making progress, flat = stuck).
    blocks: Arc<AtomicU64>,
    /// Each guest thread's most recent block PC (bring-up diagnostics).
    pcs: Arc<Mutex<HashMap<ThreadId, u64>>>,
    /// Each guest thread's `X0..=X30`, sampled alongside `pcs` (every 1024 blocks,
    /// only when the wall-clock cap is armed). Lets the cap dump pointer-walk a
    /// *worker* thread's registers -- e.g. the GPU worker busy-polling completion --
    /// not just the main thread's `main_regs`.
    thread_regs: Arc<Mutex<HashMap<ThreadId, [u64; 31]>>>,
    /// Each guest thread's `V0..=V7` (low 64 bits = the `s`/`d` scalar), sampled with
    /// `thread_regs`. Reveals a float argument a stuck thread is consuming -- e.g. the
    /// `Inf`/`NaN` a number formatter loops on forever.
    thread_vregs: Arc<Mutex<HashMap<ThreadId, [u64; 8]>>>,
    /// The main thread's PC recorded *before* each block executes (lock-free), so
    /// a non-returning self-looping JIT block's true PC is visible on the cap dump
    /// (`pcs` only updates after a block returns, which such a block never does).
    main_pc: Arc<AtomicU64>,
    /// The main thread's `X0..=X30` recorded before each block (lock-free),
    /// companion to `main_pc` -- the register a stuck poll loop dereferences.
    main_regs: Arc<[AtomicU64; 31]>,
    memory_base: u64,
    /// Byte span of the guest address-space reservation, so the guest-fault
    /// handler can tell a guest memory fault (`[memory_base, memory_base + this)`)
    /// from a host bug.
    addr_space_size: u64,
    pid: u64,
    /// Whether this process runs `AArch64` (`true`) or `AArch32`/Thumb (`false`).
    is_64bit: bool,
    /// Loaded process title id (for pointer-guard seeding on worker threads).
    title_id: u64,
    /// Live shared-memory mappings (hid input, time): recorded by
    /// `svcMapSharedMemory`, refreshed from their service sources every
    /// coordinator tick so the guest reads current bytes.
    shmem: Arc<Mutex<Vec<ShmemMapping>>>,
    /// Dynamically mapped NRO executable code ranges (`ldr:ro` `LoadNro`).
    dynamic_code_ranges: DynamicCodeRanges,
    /// Worker-thread owned `(tls_addr, tag_handle)` pairs so `retire_guest_thread`
    /// releases both the kernel handle and 4 KiB TLS mapping on exit.
    worker_resources: Arc<Mutex<HashMap<ThreadId, (u64, i32)>>>,
}

/// Everything one guest thread's host thread needs to start running.
struct ThreadStart {
    tid: ThreadId,
    entry: u64,
    /// Initial Thumb-mode flag (`PState::TFlag`) for 32-bit threads.
    is_thumb: bool,
    /// This thread's IPC message buffer (the first `0x100` bytes of its TLS).
    ipc_buffer: u64,
    /// `TPIDRRO_EL0` -- the thread's TLS base.
    tpidr_ro: u64,
    /// Integer registers to seed (`X0..=X31`, with `X31` = SP).
    registers: Vec<(usize, u64)>,
    /// Whether this is the process's main thread (whose return ends the run).
    is_main: bool,
}

/// Guest-memory-only [`GuestContext`] adapter used by the kernel timer worker
/// so a timed-out `svcWaitProcessWideKeyAtomic` waiter can re-acquire its
/// userspace mutex lock word before resuming.
struct SpaceOnlyGuest<'a>(&'a mut HostMappedAddressSpace);

impl GuestContext for SpaceOnlyGuest<'_> {
    fn read_register(&self, _index: usize) -> u64 {
        0
    }
    fn write_register(&mut self, _index: usize, _value: u64) {}
    fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| {
                let addr = address.wrapping_add(i as u64);
                if self.0.is_mapped(addr) {
                    self.0.read_u8(addr)
                } else {
                    0
                }
            })
            .collect()
    }
    fn write_memory(&mut self, address: u64, data: &[u8]) {
        for (i, &byte) in data.iter().enumerate() {
            let addr = address.wrapping_add(i as u64);
            if self.0.is_mapped(addr) {
                self.0.write_u8(addr, byte);
            }
        }
    }
    fn atomic_load_u32(&self, address: u64) -> Option<u32> {
        self.0.atomic_load_u32(address)
    }
    fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
        self.0.atomic_store_u32(address, value)
    }
    fn atomic_compare_exchange_u32(
        &mut self,
        address: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        self.0.atomic_compare_exchange_u32(address, current, new)
    }
}

/// Build the `KTimeManager` worker for a threaded run, respecting the global
/// `kernel -> space` lock order on timeout wakeup.
fn build_time_manager(
    kernel: &Arc<FairMutex<KernelContext>>,
    space: &Arc<Mutex<HostMappedAddressSpace>>,
    sched_notify: &SchedNotify,
) -> Arc<KTimeManager> {
    let kernel = Arc::clone(kernel);
    let space = Arc::clone(space);
    let sched_notify = sched_notify.clone();
    Arc::new(KTimeManager::new_with_generation(move |tid, generation| {
        let mut kernel_guard = kernel.lock();
        // Deliver any host-side service-event signals that arrived before the
        // timer acquired `kernel`, so an already-signalled event (e.g.
        // `AudioRenderer::Start`, vsync, nvdrv) never loses a race to timeout.
        let reconciled = kernel_guard.reconcile_sync_waits();
        let mut space_guard = space.lock().expect("space");
        let watch_on = SYNC_WATCH.get().is_some_and(|v| !v.is_empty());
        let before = if watch_on {
            kernel_guard.describe_thread_wait(tid)
        } else {
            None
        };
        let mut guest = SpaceOnlyGuest(&mut space_guard);
        let woke =
            kernel_guard.condvar_timeout_with_memory_for_generation(&mut guest, tid, generation);
        if watch_on && before.is_some() {
            let after = kernel_guard.describe_thread_wait(tid);
            eprintln!(
                "[sync-watch] timeout tid={tid} woke={woke} before={before:?} after={after:?}"
            );
        }
        drop(space_guard);
        if reconciled || woke {
            reconcile_schedule_locked(&mut kernel_guard, &sched_notify);
        }
        drop(kernel_guard);
    }))
}

impl SysmoduleExecutor {
    /// Run the guest on the **host-thread execution model** (the faithful Ryujinx
    /// model): each guest thread runs on its own OS thread, driven by the real
    /// kernel, with `svcSendSyncRequest` serviced by `server`. `svcCreateThread` +
    /// `svcStartThread` spawn a new host thread; a thread that blocks (mutex /
    /// condition variable / wait) parks its host thread until the kernel makes it
    /// runnable again -- so a producer/consumer relationship makes real progress
    /// instead of deadlocking. The first thread to exit/break/error stops the rest.
    /// Returns the [`ExitReason`] and the
    /// shared guest address space (its final memory, for inspecting results the
    /// guest left behind -- e.g. an IPC reply, or an eventual framebuffer).
    ///
    /// # Panics
    ///
    /// Panics if a shared lock is poisoned (a host thread panicked).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn run_threaded(
        self,
        mut server: ServerManager,
    ) -> (ExitReason, Arc<Mutex<HostMappedAddressSpace>>) {
        let _timer_guard = ryujinx_common::system_interop::TimerResolutionGuard::new(1);
        let Self {
            space,
            kernel,
            pid,
            layout: _,
            threads,
            mut next_tls,
            tls_region_end,
            image_base,
            image_end,
            is_64bit,
            title_id,
            entry: _,
            stop,
            pause,
            image_fingerprint,
            pptc_cache_path,
            external_jit_invalidator,
        } = self;
        let memory_base = space.native_memory_base();
        let addr_space_size = space.address_space_size();
        let kernel = Arc::new(FairMutex::new(kernel));
        let space = Arc::new(Mutex::new(space));
        let sched_notify = SchedNotify::new();
        let time_manager = build_time_manager(&kernel, &space, &sched_notify);
        let translator = Arc::new(Translator::new());
        let jit_l2: JitL2Cache = Arc::new(RwLock::new(HashMap::with_capacity(8192)));
        let fast_table = FastJitTable::new(image_base, image_end).map(Arc::new);
        let build_fp = current_binary_fingerprint();
        let mut loaded_from_versioned = false;
        let mut pptc_loaded = 0usize;
        if let Some(ref base_pptc_path) = pptc_cache_path {
            let versioned = pptc_versioned_path(base_pptc_path, image_fingerprint);
            let (loaded, loaded_path) = if versioned.exists() {
                loaded_from_versioned = true;
                (
                    load_pptc_native_cache(
                        &versioned,
                        image_fingerprint,
                        build_fp,
                        image_base,
                        image_end,
                        &translator,
                        &jit_l2,
                        fast_table.as_deref(),
                    ),
                    versioned,
                )
            } else {
                // Seamless one-time migration fallback from legacy single-file `pptc.bin`.
                (
                    load_pptc_native_cache(
                        base_pptc_path,
                        image_fingerprint,
                        build_fp,
                        image_base,
                        image_end,
                        &translator,
                        &jit_l2,
                        fast_table.as_deref(),
                    ),
                    base_pptc_path.clone(),
                )
            };
            pptc_loaded = loaded;
            if loaded > 0 {
                tracing::info!(
                    count = loaded,
                    path = %loaded_path.display(),
                    "loaded native PPTC JIT cache"
                );
            }
        }
        let pptc_dirty = Arc::new(AtomicBool::new(pptc_loaded > 0 && !loaded_from_versioned));
        let (tier1_tx, tier1_rx) = mpsc::sync_channel::<(u64, bool)>(16_384);
        let tier1_queued = Arc::new(Mutex::new(HashSet::with_capacity(8192)));
        let dynamic_code_ranges: DynamicCodeRanges = Arc::new(std::sync::RwLock::new(Vec::new()));
        let jit_epoch = Arc::new(AtomicU64::new(0));
        server.register_service(
            "jit:u",
            Box::new(crate::jit_service::JitService::new(memory_base)),
        );
        let shared = ThreadedShared {
            kernel,
            server: Arc::new(Mutex::new(server)),
            space,
            exit: Arc::new(Mutex::new(ExitState::default())),
            stop,
            pause,
            translator,
            jit_l2,
            jit_epoch,
            pptc_dirty,
            image_base,
            image_end,
            fast_table,
            tier1_tx,
            tier1_queued,
            tier0_inflight: Arc::new(Mutex::new(HashMap::new())),
            thread_activity: Arc::clone(&sched_notify.thread_activity),
            registry: Arc::clone(&sched_notify.registry),
            sched_notify,
            spawned: Arc::new(Mutex::new(HashSet::new())),
            time_manager,
            blocks: Arc::new(AtomicU64::new(0)),
            pcs: Arc::new(Mutex::new(HashMap::new())),
            thread_regs: Arc::new(Mutex::new(HashMap::new())),
            thread_vregs: Arc::new(Mutex::new(HashMap::new())),
            main_pc: Arc::new(AtomicU64::new(0)),
            main_regs: Arc::new(std::array::from_fn(|_| AtomicU64::new(0))),
            memory_base,
            addr_space_size,
            pid,
            is_64bit,
            title_id,
            shmem: Arc::new(Mutex::new(Vec::new())),
            dynamic_code_ranges: Arc::clone(&dynamic_code_ranges),
            worker_resources: Arc::new(Mutex::new(HashMap::new())),
        };
        {
            let inv_shared = shared.clone();
            if let Ok(mut slot) = external_jit_invalidator.lock() {
                *slot = Some(Arc::new(move |start, end| {
                    invalidate_jit_range(&inv_shared, start, end);
                }));
            }
        }

        let read = make_image_instruction_reader(
            memory_base,
            image_base,
            image_end,
            is_64bit,
            dynamic_code_ranges,
        );

        // Background Tier-1 optimizing compiler pool (compiles hot functions
        // with `opt_level = "speed"` + SSA register promotion while guest
        // threads keep executing Tier-0 code with zero stall).
        let tier1_workers = spawn_tier1_workers(&shared, &read, tier1_rx);

        // The main thread was already laid out by `load` (`threads[0]`).
        let main = &threads[0];
        let main_start = ThreadStart {
            tid: main.tid,
            entry: main.pc,
            is_thumb: !is_64bit && main.ctx.get_pstate_flag(PState::TFlag),
            ipc_buffer: main.ipc_buffer,
            // `load` set `TPIDRRO_EL0` to the thread's TLS == its `ipc_buffer`.
            tpidr_ro: main.ipc_buffer,
            registers: (0..=31).map(|i| (i, main.ctx.get_x(i))).collect(),
            is_main: true,
        };
        shared.spawned.lock().expect("spawned").insert(main.tid);
        // Perform initial core selection so the main thread is selected on its
        // core before its host thread starts executing, and install the
        // zero-latency service-event wake hook before spawning guest threads.
        let coord_wake = Arc::new(CoordinatorWake::new());
        {
            let wake_hook = Arc::clone(&coord_wake);
            let mut kernel_guard = shared.kernel.lock();
            kernel_guard.set_event_signal_hook(Arc::new(move || wake_hook.notify_event()));
            reconcile_schedule_locked(&mut kernel_guard, &shared.sched_notify);
            drop(kernel_guard);
        }

        let mut handles: Vec<JoinHandle<()>> =
            vec![spawn_host_thread(main_start, &shared, &read, &coord_wake)];

        let capped = run_coordinator(
            &shared,
            &coord_wake,
            &mut handles,
            &read,
            &mut next_tls,
            tls_region_end,
        );

        if std::env::var_os("RYUJINX_DUMP_ON_STOP").is_some() {
            dump_threaded_state(&shared);
        }

        // Stop everyone and wake any parked/waiting threads so they observe the stop.
        if let Ok(mut slot) = external_jit_invalidator.lock() {
            *slot = None;
        }
        shared.stop.store(true, Ordering::Release);
        shared.sched_notify.notify_all_core_slots();
        for handle in shared.registry.lock().expect("registry").values() {
            handle.unpark();
        }
        for h in handles {
            let _ = h.join();
        }
        let reason = {
            let exit = shared.exit.lock().expect("exit");
            if capped && !exit.is_terminal() {
                ExitReason::BudgetExhausted
            } else {
                exit.reason()
            }
        };
        let final_space = Arc::clone(&shared.space);
        #[allow(clippy::cast_precision_loss)]
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            let s = ryujinx_common::performance_counter::perf_prof::snapshot();
            let blocks = shared.blocks.load(Ordering::Relaxed);
            let l2_cnt = shared.jit_l2.read().map_or(0, |g| g.len());
            let jit_cnt =
                ryujinx_common::performance_counter::PerformanceCounter::jit_compile_count() / 2;
            let jit_ms =
                ryujinx_common::performance_counter::PerformanceCounter::jit_compile_total_ns()
                    as f64
                    / 1e6;
            eprintln!(
                "[prof-cpu-sum] blocks={blocks} l2_funcs={l2_cnt} jit_t0={jit_cnt}({jit_ms:.1}ms) jit_t1={}({:.1}ms)",
                s.tier1_cnt,
                s.tier1_ns as f64 / 1e6,
            );
        }
        if let Some(ref base_pptc_path) = pptc_cache_path {
            if shared.pptc_dirty.load(Ordering::Acquire) {
                let target = pptc_versioned_path(base_pptc_path, image_fingerprint);
                save_pptc_native_cache(
                    &target,
                    image_fingerprint,
                    build_fp,
                    image_base,
                    image_end,
                    &shared.jit_l2,
                );
            }
        }
        // Drop `shared` (closing `tier1_tx`) so Tier-1 workers exit promptly.
        drop(shared);
        for w in tier1_workers {
            let _ = w.join();
        }
        (reason, final_space)
    }
}

/// Magic header for on-disk native-code PPTC caches (version 6: `CallConv::Tail`
/// direct JIT-to-JIT tail-call chaining + hoisted `memory_base` + bounded decoder,
/// guarded by a trailing 64-bit `XXH3` integrity checksum).
const PPTC_MAGIC: &[u8; 8] = b"RYUPPTC6";

/// 64-bit `XXH3` checksum over PPTC payload bytes for fast corruption detection.
fn pptc_checksum(data: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(data)
}

/// Quarantines a corrupted or truncated `pptc.bin` cache file (renaming to
/// `pptc.bin.corrupt.bak`, or deleting if rename fails) so the title cleanly
/// rebuilds its JIT cache instead of crashing or boot-looping.
fn quarantine_corrupt_pptc(path: &std::path::Path, reason: &str) {
    let backup = path.with_extension("bin.corrupt.bak");
    tracing::warn!(
        path = %path.display(),
        backup = %backup.display(),
        reason,
        "quarantining corrupted PPTC cache for clean rebuild"
    );
    if std::fs::rename(path, &backup).is_err() {
        let _ = std::fs::remove_file(path);
    }
}

/// Fingerprint the running host binary so native PPTC caches automatically
/// invalidate across rebuilds or ABI changes.
fn current_binary_fingerprint() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325
        ^ (NativeContext::host_fn_base_offset() as u64)
        ^ (NativeContext::memory_base_offset() as u64).rotate_left(17);
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(meta) = std::fs::metadata(exe) {
            h ^= meta.len();
            h = h.wrapping_mul(0x0100_0000_01b3);
            if let Ok(modified) = meta.modified() {
                if let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH) {
                    h ^= dur.as_secs();
                    h = h.wrapping_mul(0x0100_0000_01b3);
                    h ^= u64::from(dur.subsec_nanos());
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    h
}

/// Fast deterministic FNV-1a fingerprint over `title_id` and sampled program
/// image words so PPTC automatically invalidates on ROM updates.
fn compute_image_fingerprint(title_id: u64, bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ title_id ^ (bytes.len() as u64);
    let step = (bytes.len() / 2048).max(1);
    let mut i = 0;
    while i < bytes.len() {
        hash ^= u64::from(bytes[i]);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += step;
    }
    hash
}

/// Load pre-compiled position-independent native machine code from `path`
/// directly into `jit_l2`. Returns the number of loaded functions.
#[allow(clippy::too_many_arguments)]
fn load_pptc_native_cache(
    path: &std::path::Path,
    expected_image_fp: u64,
    expected_build_fp: u64,
    image_base: u64,
    image_end: u64,
    translator: &Translator,
    jit_l2: &JitL2Cache,
    fast_table: Option<&FastJitTable>,
) -> usize {
    enum LoadOutcome {
        Loaded(usize),
        StaleSchema,
        StaleFingerprint,
        Corrupt(&'static str),
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_pptc_bytes(
        bytes: &[u8],
        expected_image_fp: u64,
        expected_build_fp: u64,
        image_base: u64,
        image_end: u64,
        translator: &Translator,
        jit_l2: &JitL2Cache,
        fast_table: Option<&FastJitTable>,
    ) -> LoadOutcome {
        if &bytes[0..8] != PPTC_MAGIC {
            return if bytes[0..7].eq(b"RYUPPTC") {
                LoadOutcome::StaleSchema
            } else {
                LoadOutcome::Corrupt("unrecognized PPTC magic header")
            };
        }
        let payload_end = bytes.len() - 8;
        let stored_checksum = u64::from_le_bytes(bytes[payload_end..].try_into().unwrap());
        let computed_checksum = pptc_checksum(&bytes[..payload_end]);
        if stored_checksum != computed_checksum {
            return LoadOutcome::Corrupt("XXH3 integrity checksum mismatch");
        }
        let image_fp = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let build_fp = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        if image_fp != expected_image_fp || build_fp != expected_build_fp {
            return LoadOutcome::StaleFingerprint;
        }
        let count = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let mut pos = 28usize;
        let mut meta_items: Vec<(u64, bool)> = Vec::with_capacity(count.min(65_536));
        let mut batch_items: Vec<(&[u8], u64, bool)> = Vec::with_capacity(count.min(65_536));
        for _ in 0..count {
            if pos + 21 > payload_end {
                return LoadOutcome::Corrupt("truncated PPTC record header");
            }
            let pc = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
            let guest_size = u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
            let flags = bytes[pos + 16];
            let is_thumb = (flags & 1) != 0;
            let high_cq = (flags & 2) != 0;
            let code_len =
                u32::from_le_bytes(bytes[pos + 17..pos + 21].try_into().unwrap()) as usize;
            pos += 21;
            if code_len == 0 || pos + code_len > payload_end {
                return LoadOutcome::Corrupt("truncated or empty PPTC code payload");
            }
            let code = &bytes[pos..pos + code_len];
            pos += code_len;
            if pc >= image_base && pc < image_end {
                meta_items.push((pc, is_thumb));
                batch_items.push((code, guest_size, high_cq));
            }
        }
        if pos != payload_end {
            return LoadOutcome::Corrupt("unexpected trailing bytes in PPTC payload");
        }
        // SAFETY: `build_fp` verified this file was produced by the exact
        // same binary and ISA, `image_fp` verified the same guest image,
        // and the trailing XXH3 checksum verified bit-exact integrity.
        let funcs = unsafe { translator.load_cached_functions_batch(&batch_items) };
        let loaded = funcs.len();
        let mut l2 = jit_l2.write().expect("jit_l2");
        l2.reserve(loaded);
        for ((pc, is_thumb), func) in meta_items.into_iter().zip(funcs) {
            if let Some(ft) = fast_table {
                if !is_thumb {
                    ft.insert(pc, func.func(), func.high_cq());
                }
            }
            l2.insert((pc, is_thumb), Arc::new(func));
        }
        drop(l2);
        LoadOutcome::Loaded(loaded)
    }

    let outcome = {
        let Ok(file) = std::fs::File::open(path) else {
            return 0;
        };
        let Ok(meta) = file.metadata() else {
            return 0;
        };
        if meta.len() < 36 {
            LoadOutcome::Corrupt("file shorter than PPTC header + checksum")
        } else {
            // SAFETY: read-only mapping of our own atomic-rename PPTC cache file.
            let Ok(mmap) = (unsafe { memmap2::Mmap::map(&file) }) else {
                return 0;
            };
            parse_pptc_bytes(
                &mmap,
                expected_image_fp,
                expected_build_fp,
                image_base,
                image_end,
                translator,
                jit_l2,
                fast_table,
            )
        }
    };

    match outcome {
        LoadOutcome::Loaded(n) => n,
        LoadOutcome::StaleSchema => {
            let _ = std::fs::remove_file(path);
            0
        }
        LoadOutcome::StaleFingerprint => 0,
        LoadOutcome::Corrupt(reason) => {
            quarantine_corrupt_pptc(path, reason);
            0
        }
    }
}

/// Derive the per-image-version PPTC cache path (`pptc_<image_fp>.bin`) in the
/// same directory as `base`, preventing Base vs Update ROM launches of the same
/// Title ID from clobbering each other's native JIT cache.
fn pptc_versioned_path(base: &std::path::Path, image_fp: u64) -> std::path::PathBuf {
    base.with_file_name(format!("pptc_{image_fp:016x}.bin"))
}

/// Parse raw `(pc, is_thumb) -> (guest_size, flags, code)` records from an
/// existing on-disk PPTC blob if its magic, XXH3 checksum, and `(image_fp, build_fp)`
/// match. Returns an empty map if absent, stale, or corrupt.
fn parse_existing_pptc_records(
    bytes: &[u8],
    expected_image_fp: u64,
    expected_build_fp: u64,
    image_base: u64,
    image_end: u64,
) -> HashMap<(u64, bool), (u64, u8, &[u8])> {
    let mut out = HashMap::new();
    if bytes.len() < 36 || &bytes[0..8] != PPTC_MAGIC {
        return out;
    }
    let payload_end = bytes.len() - 8;
    let stored_checksum = u64::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if stored_checksum != pptc_checksum(&bytes[..payload_end]) {
        return out;
    }
    let image_fp = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let build_fp = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    if image_fp != expected_image_fp || build_fp != expected_build_fp {
        return out;
    }
    let count = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let mut pos = 28usize;
    out.reserve(count.min(65_536));
    for _ in 0..count {
        if pos + 21 > payload_end {
            out.clear();
            return out;
        }
        let pc = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        let guest_size = u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
        let flags = bytes[pos + 16];
        let is_thumb = (flags & 1) != 0;
        let code_len = u32::from_le_bytes(bytes[pos + 17..pos + 21].try_into().unwrap()) as usize;
        pos += 21;
        if code_len == 0 || pos + code_len > payload_end {
            out.clear();
            return out;
        }
        let code = &bytes[pos..pos + code_len];
        pos += code_len;
        if pc >= image_base && pc < image_end {
            out.insert((pc, is_thumb), (guest_size, flags, code));
        }
    }
    if pos != payload_end {
        out.clear();
    }
    out
}

/// Atomically persist all compiled native functions in `jit_l2` within the
/// static image `[image_base, image_end)` to `path`, merging with any valid
/// matching on-disk entries so shorter sessions never shrink an existing cache
/// or downgrade Tier-1 functions back to Tier-0. Dynamic NRO addresses are
/// excluded so NRO relocations across runs never poison the on-disk cache.
fn save_pptc_native_cache(
    path: &std::path::Path,
    image_fp: u64,
    build_fp: u64,
    image_base: u64,
    image_end: u64,
    jit_l2: &JitL2Cache,
) {
    let existing_bytes = std::fs::read(path).ok();
    let existing = existing_bytes.as_deref().map_or_else(HashMap::new, |b| {
        parse_existing_pptc_records(b, image_fp, build_fp, image_base, image_end)
    });

    let l2 = jit_l2.read().expect("jit_l2");
    let mut merged: Vec<(u64, u64, u8, &[u8])> = Vec::with_capacity(l2.len().max(existing.len()));
    let mut total_code = 0usize;

    for (&(pc, is_thumb), func) in l2.iter() {
        if pc < image_base || pc >= image_end {
            continue;
        }
        let code = func.code_bytes();
        if code.is_empty() || u32::try_from(code.len()).is_err() {
            continue;
        }
        // Preserve superior Tier-1 code already on disk if this session only
        // ran Tier-0 for the same address.
        if let Some(&(disk_guest_size, disk_flags, disk_code)) = existing.get(&(pc, is_thumb)) {
            let disk_high_cq = (disk_flags & 2) != 0;
            if disk_high_cq && !func.high_cq() && u32::try_from(disk_code.len()).is_ok() {
                total_code += disk_code.len();
                merged.push((pc, disk_guest_size, disk_flags, disk_code));
                continue;
            }
        }
        let flags = u8::from(is_thumb) | (u8::from(func.high_cq()) << 1);
        total_code += code.len();
        merged.push((pc, func.guest_size(), flags, code));
    }

    for (&(pc, is_thumb), &(disk_guest_size, disk_flags, disk_code)) in &existing {
        if !l2.contains_key(&(pc, is_thumb)) && u32::try_from(disk_code.len()).is_ok() {
            total_code += disk_code.len();
            merged.push((pc, disk_guest_size, disk_flags, disk_code));
        }
    }

    if merged.is_empty() {
        return;
    }
    if let Some(parent) = path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let count = u32::try_from(merged.len()).unwrap_or(u32::MAX);
    let mut buf = Vec::with_capacity(36 + (count as usize) * 21 + total_code);
    buf.extend_from_slice(PPTC_MAGIC);
    buf.extend_from_slice(&image_fp.to_le_bytes());
    buf.extend_from_slice(&build_fp.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    for (pc, guest_size, flags, code) in merged.into_iter().take(count as usize) {
        let code_len = u32::try_from(code.len()).expect("checked u32 code length");
        buf.extend_from_slice(&pc.to_le_bytes());
        buf.extend_from_slice(&guest_size.to_le_bytes());
        buf.push(flags);
        buf.extend_from_slice(&code_len.to_le_bytes());
        buf.extend_from_slice(code);
    }
    drop(l2);
    drop(existing);
    drop(existing_bytes);
    let checksum = pptc_checksum(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    let tmp = path.with_extension("bin.tmp");
    if std::fs::write(&tmp, &buf).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Lowers the calling background Tier-1 JIT worker thread's OS scheduling
/// priority so optimizing compiles never starve active guest cores or GPU work.
#[cfg_attr(not(windows), allow(clippy::missing_const_for_fn))]
fn lower_tier1_thread_priority() {
    #[cfg(windows)]
    {
        const THREAD_PRIORITY_LOWEST: i32 = -2;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // SAFETY: `GetCurrentThread` returns a pseudo-handle for the calling thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
}

/// Spawn background Tier-1 optimizing JIT compiler workers sharing `rx`.
fn spawn_tier1_workers(
    shared: &ThreadedShared,
    read: &(impl Fn(u64) -> Option<u32> + Clone + Send + 'static),
    rx: mpsc::Receiver<(u64, bool)>,
) -> Vec<JoinHandle<()>> {
    let rx = Arc::new(Mutex::new(rx));
    // Cap at 2 low-priority background optimizing workers so foreground guest
    // cores and integrated/discrete GPU drivers retain full boost TDP & L3 cache.
    let worker_count =
        std::thread::available_parallelism().map_or(1, |n| (n.get() / 6).clamp(1, 2));
    (0..worker_count)
        .filter_map(|idx| {
            let rx = Arc::clone(&rx);
            let translator = Arc::clone(&shared.translator);
            let jit_l2 = Arc::clone(&shared.jit_l2);
            let jit_epoch = Arc::clone(&shared.jit_epoch);
            let pptc_dirty = Arc::clone(&shared.pptc_dirty);
            let image_base = shared.image_base;
            let image_end = shared.image_end;
            let fast_table = shared.fast_table.clone();
            let stop = Arc::clone(&shared.stop);
            let is_64bit = shared.is_64bit;
            let read = read.clone();
            thread::Builder::new()
                .name(format!("JIT.Tier1.{idx}"))
                .spawn(move || {
                    lower_tier1_thread_priority();
                    loop {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let item = {
                            let guard = rx.lock().expect("tier1_rx");
                            guard.recv_timeout(Duration::from_millis(50))
                        };
                        let (pc, is_thumb) = match item {
                            Ok(req) => req,
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        };
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        // Yield politely while foreground guest threads are actively
                        // compiling cold Tier-0 boot code so cold TTFF gets full CPU priority.
                        while ryujinx_common::performance_counter::PerformanceCounter::active_jit_compiles() > 0
                            && !stop.load(Ordering::Acquire)
                        {
                            thread::sleep(Duration::from_millis(2));
                        }
                        let epoch_before = jit_epoch.load(Ordering::Acquire);
                        let t1_start = ryujinx_common::performance_counter::perf_prof::enabled()
                            .then(std::time::Instant::now);
                        let translated =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                if is_64bit {
                                    translator.translate_function(pc, true, &read)
                                } else {
                                    translator.translate_a32_function(pc, is_thumb, true, &read)
                                }
                            }));
                        if let Some(t0) = t1_start {
                            ryujinx_common::performance_counter::perf_prof::record_tier1(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        if let Ok(Ok(func)) = translated {
                            let fn_ptr = func.func();
                            let mut l2 = jit_l2.write().expect("jit_l2");
                            if jit_epoch.load(Ordering::Acquire) != epoch_before {
                                continue;
                            }
                            l2.insert((pc, is_thumb), Arc::new(func));
                            drop(l2);
                            if pc >= image_base && pc < image_end {
                                pptc_dirty.store(true, Ordering::Release);
                            }
                            if let Some(ref ft) = fast_table {
                                if !is_thumb {
                                    ft.insert(pc, fn_ptr, true);
                                }
                            }
                        }
                    }
                })
                .ok()
        })
        .collect()
}

/// Build a fast instruction-fetch closure for JIT translation over
/// `[image_base, image_end)` plus any dynamically mapped NRO ranges (`ldr:ro`).
/// The main code image is permanently mapped at `memory_base + a` (zero locks
/// on the hot path); addresses outside it consult `dynamic_code_ranges`.
fn make_image_instruction_reader(
    memory_base: u64,
    image_base: u64,
    image_end: u64,
    is_64bit: bool,
    dynamic_code_ranges: DynamicCodeRanges,
) -> impl Fn(u64) -> Option<u32> + Clone + Send + 'static {
    move |a: u64| {
        if a >= image_base && a < image_end {
            return if a + 4 <= image_end {
                // SAFETY: `[image_base, image_end)` is mapped readable inside the
                // host reservation at `memory_base` for the entire `run_threaded` call.
                Some(unsafe { ((memory_base + a) as *const u32).read_unaligned() })
            } else if !is_64bit && a + 2 <= image_end {
                // SAFETY: same mapped code range (final 16-bit Thumb halfword).
                Some(u32::from(unsafe {
                    ((memory_base + a) as *const u16).read_unaligned()
                }))
            } else {
                None
            };
        }
        // Slow path: dynamically loaded NRO executable segments (`ldr:ro`).
        if let Ok(ranges) = dynamic_code_ranges.read() {
            for &(start, end) in ranges.iter() {
                if a >= start && a < end {
                    return if a + 4 <= end {
                        // SAFETY: `[start, end)` is mapped readable inside `memory_base`
                        // by `RoInterface` (`map_process_code_memory`).
                        Some(unsafe { ((memory_base + a) as *const u32).read_unaligned() })
                    } else if !is_64bit && a + 2 <= end {
                        Some(u32::from(unsafe {
                            ((memory_base + a) as *const u16).read_unaligned()
                        }))
                    } else {
                        None
                    };
                }
            }
        }
        None
    }
}

/// Zero-allocation coalesced wake queue feeding [`run_coordinator`].
///
/// Replaces the 1 ms `mpsc::Receiver::recv_timeout` poll loop so asynchronous
/// host `ServiceEvent::signal()` calls (`vsync`, `nvdrv` syncpoints, `binder`
/// buffer releases, `audren` buffers) wake parked `svcWaitSynchronization`
/// threads in microseconds instead of sleeping 1--2 ms per frame.
struct CoordinatorWake {
    state: Mutex<CoordinatorQueue>,
    cv: Condvar,
    event_pending: AtomicBool,
}

#[derive(Default)]
struct CoordinatorQueue {
    spawns: VecDeque<ThreadId>,
    event_signaled: bool,
}

enum CoordinatorWakeEvent {
    Spawn(ThreadId),
    EventSignaled,
    Timeout,
}

impl CoordinatorWake {
    fn new() -> Self {
        Self {
            state: Mutex::new(CoordinatorQueue::default()),
            cv: Condvar::new(),
            event_pending: AtomicBool::new(false),
        }
    }

    fn push_spawn(&self, tid: ThreadId) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .spawns
            .push_back(tid);
        self.cv.notify_one();
    }

    fn notify_event(&self) {
        if !self.event_pending.swap(true, Ordering::AcqRel) {
            self.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .event_signaled = true;
            self.cv.notify_one();
        }
    }

    #[allow(clippy::significant_drop_tightening)]
    fn wait_next(&self, timeout: Duration) -> CoordinatorWakeEvent {
        let mut q = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tid) = q.spawns.pop_front() {
            return CoordinatorWakeEvent::Spawn(tid);
        }
        if q.event_signaled {
            q.event_signaled = false;
            self.event_pending.store(false, Ordering::SeqCst);
            return CoordinatorWakeEvent::EventSignaled;
        }
        let (mut q, _) = self
            .cv
            .wait_timeout(q, timeout)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tid) = q.spawns.pop_front() {
            return CoordinatorWakeEvent::Spawn(tid);
        }
        if q.event_signaled {
            q.event_signaled = false;
            self.event_pending.store(false, Ordering::SeqCst);
            return CoordinatorWakeEvent::EventSignaled;
        }
        CoordinatorWakeEvent::Timeout
    }
}

/// The coordinator loop: spawn a host thread for each newly-started guest thread,
/// reconcile asynchronous host `ServiceEvent` signals with microsecond latency,
/// and drive periodic service ticks and 10 ms Horizon round-robin preemption.
/// Returns whether the run was capped.
fn run_coordinator(
    shared: &ThreadedShared,
    coord_wake: &Arc<CoordinatorWake>,
    handles: &mut Vec<JoinHandle<()>>,
    read: &(impl Fn(u64) -> Option<u32> + Clone + Send + 'static),
    next_tls: &mut u64,
    tls_region_end: u64,
) -> bool {
    let cap = std::env::var("RYUJINX_EXEC_CAP_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_millis);
    let trace = std::env::var("RYUJINX_EXEC_TRACE").is_ok();
    let started = Instant::now();
    let mut last_log = started;
    let service_period_ns: u64 = 5_000_000;
    let preemption_period_ns: u64 = 10_000_000;
    let guest_start_ns =
        ryujinx_common::performance_counter::PerformanceCounter::guest_elapsed_nanoseconds();
    let mut next_service_tick_ns = guest_start_ns.saturating_add(service_period_ns);
    let mut next_preemption_ns = guest_start_ns.saturating_add(preemption_period_ns);
    loop {
        let guest_now_before =
            ryujinx_common::performance_counter::PerformanceCounter::guest_elapsed_nanoseconds();
        let next_deadline_ns = next_service_tick_ns.min(next_preemption_ns);
        let wait_ns = next_deadline_ns
            .saturating_sub(guest_now_before)
            .clamp(200_000, 2_000_000);
        match coord_wake.wait_next(Duration::from_nanos(wait_ns)) {
            CoordinatorWakeEvent::Spawn(tid) => {
                if let Some(start) =
                    build_worker_start(shared, shared.pid, tid, next_tls, tls_region_end)
                {
                    handles.push(spawn_host_thread(start, shared, read, coord_wake));
                } else {
                    eprintln!(
                        "[run_threaded] WARNING: build_worker_start failed for tid={tid} (next_tls={:#x}, tls_end={tls_region_end:#x}); terminating thread",
                        *next_tls
                    );
                    let mut kernel = shared.kernel.lock();
                    kernel.terminate_thread_by_id(tid);
                    reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                    drop(kernel);
                }
            }
            CoordinatorWakeEvent::EventSignaled => {
                let terminal = shared.exit.lock().expect("exit").is_terminal();
                if shared.stop.load(Ordering::Acquire) || terminal {
                    return false;
                }
                let guest_now_ns = ryujinx_common::performance_counter::PerformanceCounter::guest_elapsed_nanoseconds();
                let run_service_hooks = guest_now_ns >= next_service_tick_ns;
                if run_service_hooks {
                    next_service_tick_ns = next_service_tick_ns.saturating_add(service_period_ns);
                    if guest_now_ns.saturating_sub(next_service_tick_ns) > service_period_ns * 4 {
                        next_service_tick_ns = guest_now_ns.saturating_add(service_period_ns);
                    }
                }
                let rotate_preemption = guest_now_ns >= next_preemption_ns;
                if rotate_preemption {
                    next_preemption_ns = next_preemption_ns.saturating_add(preemption_period_ns);
                    if guest_now_ns.saturating_sub(next_preemption_ns) > preemption_period_ns * 4 {
                        next_preemption_ns = guest_now_ns.saturating_add(preemption_period_ns);
                    }
                }
                if run_service_hooks || rotate_preemption {
                    tick_services(shared, run_service_hooks, rotate_preemption);
                } else {
                    let mut kernel = shared.kernel.lock();
                    if kernel.reconcile_sync_waits() {
                        reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                    }
                    drop(kernel);
                }
                if cap.is_some_and(|c| started.elapsed() >= c) {
                    dump_threaded_state(shared);
                    return true;
                }
            }
            CoordinatorWakeEvent::Timeout => {
                let terminal = shared.exit.lock().expect("exit").is_terminal();
                if shared.stop.load(Ordering::Acquire)
                    || terminal
                    || handles.iter().all(JoinHandle::is_finished)
                {
                    return false;
                }
                let guest_now_ns = ryujinx_common::performance_counter::PerformanceCounter::guest_elapsed_nanoseconds();
                let run_service_hooks = guest_now_ns >= next_service_tick_ns;
                if run_service_hooks {
                    next_service_tick_ns = next_service_tick_ns.saturating_add(service_period_ns);
                    if guest_now_ns.saturating_sub(next_service_tick_ns) > service_period_ns * 4 {
                        next_service_tick_ns = guest_now_ns.saturating_add(service_period_ns);
                    }
                }
                let rotate_preemption = guest_now_ns >= next_preemption_ns;
                if rotate_preemption {
                    next_preemption_ns = next_preemption_ns.saturating_add(preemption_period_ns);
                    if guest_now_ns.saturating_sub(next_preemption_ns) > preemption_period_ns * 4 {
                        next_preemption_ns = guest_now_ns.saturating_add(preemption_period_ns);
                    }
                }
                tick_services(shared, run_service_hooks, rotate_preemption);
                if trace && last_log.elapsed() >= Duration::from_secs(1) {
                    eprintln!(
                        "[run_threaded] {} blocks, {} host threads, {:?} elapsed",
                        shared.blocks.load(Ordering::Relaxed),
                        handles.len(),
                        started.elapsed(),
                    );
                    last_log = Instant::now();
                }
                if cap.is_some_and(|c| started.elapsed() >= c) {
                    dump_threaded_state(shared);
                    return true;
                }
            }
        }
    }
}

/// Dump every guest thread's scheduling state + last block PC (bring-up
/// diagnostics, on a wall-clock cap): all-blocked = a deadlock; some runnable with
/// moving PCs = still making progress.
fn dump_threaded_state(shared: &ThreadedShared) {
    eprintln!(
        "[run_threaded] capped after {} blocks; selected={:?}; thread states:",
        shared.blocks.load(Ordering::Relaxed),
        shared.sched_notify.selected_snapshot(),
    );
    let lines: Vec<String> = {
        let kernel = shared.kernel.lock();
        let pcs = shared.pcs.lock().expect("pcs");
        let registry = shared.registry.lock().expect("registry");
        let mut tids: Vec<ThreadId> = registry.keys().copied().collect();
        tids.sort_unstable();
        let lines = tids
            .into_iter()
            .map(|tid| {
                let (runnable, terminated, prio, active_core, pref_core, affinity) =
                    kernel.thread(tid).map_or((false, false, 0, 0, 0, 0), |t| {
                        (
                            t.is_runnable(),
                            t.terminated,
                            t.priority,
                            t.active_core,
                            t.preferred_core,
                            t.affinity_mask,
                        )
                    });
                let pc = pcs.get(&tid).copied().unwrap_or_default();
                let wait = if runnable {
                    String::new()
                } else {
                    kernel
                        .describe_thread_wait(tid)
                        .map_or_else(|| " wait=<none>".to_string(), |w| format!(" wait=[{w}]"))
                };
                format!(
                    "[run_threaded]   tid={tid} prio={prio} core={active_core}(pref={pref_core},mask={affinity:#x}) runnable={runnable} terminated={terminated} last_pc={pc:#x}{wait}"
                )
            })
            .collect();
        drop(registry);
        drop(pcs);
        drop(kernel);
        lines
    };
    for line in lines {
        eprintln!("{line}");
    }
    // A runnable thread whose block count has plateaued is stuck in a tight
    // self-looping JIT block (the host loop never re-enters, so the spin trace
    // cannot fire). Disassemble its sampled PC region from this coordinator
    // thread so the poll loop's body + back-edge are visible.
    // The main thread's true pre-execute PC (its stuck-loop block), plus any
    // other runnable thread's last sampled PC.
    let mut targets: Vec<(String, u64)> = Vec::new();
    let main_pc = shared.main_pc.load(Ordering::Relaxed);
    if main_pc != 0 {
        targets.push(("main_pc".to_string(), main_pc));
        let regs: Vec<u64> = shared
            .main_regs
            .iter()
            .map(|r| r.load(Ordering::Relaxed))
            .collect();
        let shown: Vec<String> = regs
            .iter()
            .enumerate()
            .map(|(i, v)| format!("x{i}={v:#x}"))
            .collect();
        eprintln!("[run_threaded] main regs: {}", shown.join(" "));
    }
    let runnable_others: Vec<(ThreadId, u64)> = {
        let kernel = shared.kernel.lock();
        let pcs = shared.pcs.lock().expect("pcs");
        let mut others: Vec<(ThreadId, u64)> = pcs
            .iter()
            .filter(|(tid, pc)| **pc != 0 && kernel.thread(**tid).is_some_and(KThread::is_runnable))
            .map(|(tid, pc)| (*tid, *pc))
            .collect();
        drop(pcs);
        drop(kernel);
        others.sort_unstable();
        others
    };
    for (tid, pc) in &runnable_others {
        targets.push((format!("tid={tid}"), *pc));
    }
    {
        let space = shared.space.lock().expect("space");
        dump_sync_ring(&space);
        dump_stuck_disasm(shared.memory_base, &targets, &|a| space.is_mapped(a));
    }
    let regs: Vec<u64> = shared
        .main_regs
        .iter()
        .map(|r| r.load(Ordering::Relaxed))
        .collect();
    dump_pointer_walk_and_chain(shared, &regs, "[run_threaded]");
    // Pointer-walk each runnable worker thread's sampled registers too (the main
    // walk above only covers the main thread); the GPU worker's poll object + the
    // value it awaits are visible here.
    let worker_regs = shared.thread_regs.lock().expect("thread_regs").clone();
    let worker_floats = shared.thread_vregs.lock().expect("thread_vregs").clone();
    for (tid, _) in &runnable_others {
        if let Some(regs) = worker_regs.get(tid) {
            eprintln!("[run_threaded] tid={tid} register pointer walk:");
            dump_pointer_walk_and_chain(shared, regs, &format!("[run_threaded] tid={tid}"));
        }
        dump_float_regs(&format!("[run_threaded] tid={tid}"), worker_floats.get(tid));
    }
    // The main thread's `V0..=V7` (its sampled scalar floats), so a stuck numeric
    // routine on the main thread shows the float it is processing.
    dump_float_regs(
        "[run_threaded] main",
        shared.thread_vregs.lock().expect("thread_vregs").get(&1),
    );
    // Optional extra disassembly windows (`RYUJINX_DISASM_AT=<hex,hex,...>`) -- e.g.
    // the frame-pointer call-chain return addresses the walk above prints, to see a
    // stuck spin's outer loop (its load + compare back-edge), which the forward
    // branch-target follow from the leaf PC does not reach.
    {
        let space = shared.space.lock().expect("space");
        dump_disasm_at_targets(shared.memory_base, &|a| space.is_mapped(a));
    }
}

/// Disassemble each stuck-thread PC window, then follow its call/branch targets
/// one level deep, and resolve any PLT/veneer thunk among them to the imported
/// function (the primitive a spin actually waits on is usually a helper/import,
/// not the window). `memory_base` maps guest VA `v` to host `memory_base + v`.
fn dump_stuck_disasm(memory_base: u64, targets: &[(String, u64)], is_mapped: &dyn Fn(u64) -> bool) {
    let table = armeilleure::decoders::OpCodeTable::new_a64();
    // A stuck thread's `pc` is a leaf of a non-returning loop whose function entry
    // can be far back; a wide window around the primary (stuck) PCs captures the
    // whole loop body + its back-edges, while branch targets/imports stay narrow.
    let disasm_window = |center: u64, label: &str, count: u64, secondary: &mut Vec<u64>| {
        eprintln!("[run_threaded] {label} disasm around {center:#x}:");
        let start = center.saturating_sub(count / 2 * 4);
        for i in 0..count {
            let addr = start + i * 4;
            // The window can extend past the ends of the mapped image (e.g. a PC
            // near the image base underflows below it); skip unmapped words rather
            // than fault on the raw read.
            if !is_mapped(addr) {
                eprintln!("[run_threaded]   {addr:#x}: <unmapped>");
                continue;
            }
            // SAFETY: `addr` is in the executing image region the guest just ran;
            // its words are mapped, readable code (just checked).
            let word = unsafe { ((memory_base + addr) as *const u32).read_unaligned() };
            let op = table.decode(addr, word);
            let target = branch_target(addr, word);
            if let Some(t) = target {
                if !(start..start + count * 4).contains(&t) {
                    secondary.push(t);
                }
            }
            let note = target.map_or_else(String::new, |t| format!(" -> {t:#x}"));
            let here = if addr == center { "  <== pc" } else { "" };
            eprintln!(
                "[run_threaded]   {addr:#x}: {word:08x} {:?}{note}{here}",
                op.inst_name()
            );
        }
    };
    let primary: Vec<u64> = targets.iter().map(|(_, pc)| *pc).collect();
    let mut secondary: Vec<u64> = Vec::new();
    for (label, pc) in targets {
        disasm_window(*pc, label, 96, &mut secondary);
    }
    // Two levels of branch targets, so a slow path's own helper calls are seen.
    let mut tertiary: Vec<u64> = Vec::new();
    secondary.sort_unstable();
    secondary.dedup();
    for &t in &secondary {
        if !primary.contains(&t) {
            disasm_window(t, "branch target", 24, &mut tertiary);
        }
    }
    // Resolve any thunk among the collected targets to the import it jumps through.
    let mut thunks: Vec<u64> = secondary.iter().chain(tertiary.iter()).copied().collect();
    thunks.sort_unstable();
    thunks.dedup();
    for t in thunks {
        if let Some(resolved) = resolve_plt_thunk(memory_base, t, is_mapped) {
            eprintln!("[run_threaded] thunk {t:#x} -> import {resolved:#x}");
            disasm_window(resolved, "import", 24, &mut Vec::new());
        }
    }
}

/// Disassemble each comma-separated guest address in `RYUJINX_DISASM_AT` (a
/// bring-up aid for inspecting a specific function that is not itself a dispatch
/// entry -- e.g. the body between a constructor and destructor call); a thunk
/// target resolves to its import. No-op when the variable is unset.
fn dump_disasm_at_targets(memory_base: u64, is_mapped: &dyn Fn(u64) -> bool) {
    let Some(list) = std::env::var_os("RYUJINX_DISASM_AT") else {
        return;
    };
    let targets: Vec<(String, u64)> = list
        .to_string_lossy()
        .split(',')
        .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .map(|a| (format!("at {a:#x}"), a))
        .collect();
    for (_, a) in &targets {
        if let Some(import) = resolve_plt_thunk(memory_base, *a, is_mapped) {
            eprintln!("[disasm-at] {a:#x} is a thunk -> import {import:#x}");
        }
    }
    dump_stuck_disasm(memory_base, &targets, is_mapped);
}

/// Dump (checked, no fault) a few words at each heap/shared-mem pointer the main
/// thread held -- plus one level of indirection, so a poll loop's awaited value
/// is visible -- then walk the AAPCS64 frame-pointer chain (`X29` -> saved `{FP,
/// LR}`) to recover the call chain into the stuck spin (the spin is a leaf
/// lock-free primitive; its callers name the higher-level wait).
fn dump_pointer_walk_and_chain(shared: &ThreadedShared, regs: &[u64], tag: &str) {
    use std::fmt::Write as _;
    let space = shared.space.lock().expect("space");
    let read = |a: u64| space.is_mapped(a).then(|| space.read_u64(a));
    for (i, &base) in regs.iter().enumerate() {
        if base < 0x1000 {
            continue;
        }
        let mut s = String::new();
        for w in 0..4u64 {
            let a = base + w * 8;
            let Some(v) = read(a) else {
                let _ = write!(s, " [{a:#x}]=<unmapped>");
                break;
            };
            let _ = write!(s, " [{a:#x}]={v:#x}");
            // One level of indirection if the word looks like a guest pointer.
            if (0x1000_0000..0x80_0000_0000).contains(&v) {
                if let Some(d) = read(v) {
                    let _ = write!(s, "(*={d:#x})");
                }
            }
        }
        eprintln!("{tag} x{i}={base:#x}:{s}");
    }
    let mut fp = regs.get(29).copied().unwrap_or(0);
    eprintln!("{tag} call chain (frame-pointer walk):");
    for _ in 0..12 {
        if fp < 0x1000 || !space.is_mapped(fp) || !space.is_mapped(fp + 8) {
            break;
        }
        let next_fp = space.read_u64(fp);
        let ret = space.read_u64(fp + 8);
        if ret < 0x1000 {
            break;
        }
        let call_site = ret.wrapping_sub(4);
        let note = space
            .is_mapped(call_site)
            .then(|| branch_target(call_site, space.read_u32(call_site)))
            .flatten()
            .map_or_else(String::new, |t| format!(" (call -> {t:#x})"));
        eprintln!("{tag}   ret={ret:#x}{note}");
        if next_fp <= fp {
            break; // frame pointers must grow toward the stack base
        }
        fp = next_fp;
    }
    drop(space);
}

/// Print a thread's sampled `V0..=V7` scalar floats (low 64 bits), each as raw bits
/// plus the single (`s`) and double (`d`) value it decodes to. `None` (the thread
/// was never sampled) prints nothing. Lets the cap dump reveal the float a stuck
/// numeric routine is processing (e.g. the `Inf`/`NaN` a formatter loops on).
fn dump_float_regs(tag: &str, vregs: Option<&[u64; 8]>) {
    use std::fmt::Write as _;
    let Some(vregs) = vregs else { return };
    let mut s = String::new();
    for (i, &lo) in vregs.iter().enumerate() {
        let bits32 = u32::try_from(lo & 0xFFFF_FFFF).unwrap_or(0);
        let _ = write!(
            s,
            " v{i}={lo:#018x}(s={} d={})",
            f32::from_bits(bits32),
            f64::from_bits(lo)
        );
    }
    eprintln!("{tag} floats:{s}");
}

/// Spawn the host thread for one guest thread.
fn spawn_host_thread(
    start: ThreadStart,
    shared: &ThreadedShared,
    read: &(impl Fn(u64) -> Option<u32> + Clone + Send + 'static),
    coord_wake: &Arc<CoordinatorWake>,
) -> JoinHandle<()> {
    let shared = shared.clone();
    let read = read.clone();
    let coord_wake = Arc::clone(coord_wake);
    thread::spawn(move || run_guest_host_thread(&start, &shared, &read, &coord_wake))
}

/// Number of most-recent dispatch records the `RYUJINX_SPIN_TRACE` ring keeps.
const SPIN_RING: usize = 48;

/// The per-guest-thread dispatcher loop: translate the block at the current PC,
/// execute it (servicing SVCs through [`service_threaded_svc`]), continue at the
/// returned PC -- until the thread returns or the run stops.
/// Translate the function at `pc`, catching a codegen panic. A codegen bug
/// surfaces as a panic inside Cranelift (e.g. a register type mismatch), not a
/// [`TranslateError`]; catch it so the run records the offending PC (and, under
/// `RYUJINX_SPIN_TRACE`, dumps the function's disassembly) instead of silently
/// killing the worker thread. On any failure the run is stopped and `None` is
/// returned so the dispatcher exits its loop.
fn translate_catching_panic(
    translator: &Translator,
    pc: u64,
    is_thumb: bool,
    read: &impl Fn(u64) -> Option<u32>,
    shared: &ThreadedShared,
) -> Option<TranslatedFunction> {
    let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if shared.is_64bit {
            translator.translate_function(pc, false, read)
        } else {
            translator.translate_a32_function(pc, is_thumb, false, read)
        }
    }));
    let record = match translated {
        Ok(Ok(f)) => return Some(f),
        Ok(Err(err)) => err.to_string(),
        Err(_) => {
            if std::env::var_os("RYUJINX_SPIN_TRACE").is_some() {
                dump_function_disasm(pc, shared.memory_base);
            }
            "codegen panic during translation".to_owned()
        }
    };
    shared
        .exit
        .lock()
        .expect("exit")
        .translate_error
        .get_or_insert((pc, record));
    shared.stop.store(true, Ordering::Release);
    None
}

/// `RYUJINX_WATCH_MEM` helper: read the watched qword (mapping-checked) and, when
/// it changes, log the new value with the PC of the block that just ran plus the
/// writer's call chain. `last` carries the previously-seen value across blocks so
/// only transitions are logged. The call chain names the function responsible for
/// each transition -- e.g. an allocator free, or a constructor populating a vtable.
fn poll_watch_mem(
    shared: &ThreadedShared,
    addr: u64,
    last: &mut Option<u64>,
    ran_pc: u64,
    ctx: &NativeContext,
) {
    let space = shared.space.lock().expect("space");
    if !space.is_mapped(addr) {
        return;
    }
    let value = space.read_u64(addr);
    if *last == Some(value) {
        return;
    }
    eprintln!(
        "[watchmem] {addr:#x} = {value:#x} after block pc={ran_pc:#x} (was {})",
        last.map_or_else(|| "<unread>".to_owned(), |v| format!("{v:#x}"))
    );
    eprintln!("[watchmem] writer call chain:");
    let memory_base = space.native_memory_base();
    dump_fp_call_chain("[watchmem]", &space, memory_base, ctx.get_x(29));
    drop(space);
    *last = Some(value);
}

/// `RYUJINX_REG_TRIPWIRE=<a>,<b>` helper: when both hex values `a` and `b` appear
/// among `X0..=X8` at a block entry, dump the PC, those registers, and the
/// frame-pointer call chain, then decrement `remaining`. Catches a call that
/// passes two known argument values (e.g. an `OodleLZ_Decompress` whose
/// `srcLen`/`dstLen` match a parsed archive descriptor) without needing the
/// callee's address -- the entry block of the called function carries both
/// arguments in its incoming registers.
fn poll_reg_tripwire(
    shared: &ThreadedShared,
    (a, b): (u64, u64),
    remaining: &mut u32,
    pc: u64,
    ctx: &NativeContext,
) {
    use std::fmt::Write as _;
    if *remaining == 0 {
        return;
    }
    let (mut saw_a, mut saw_b) = (false, false);
    for i in 0..=8 {
        let x = ctx.get_x(i);
        saw_a |= x == a;
        saw_b |= x == b;
    }
    if !(saw_a && saw_b) {
        return;
    }
    *remaining -= 1;
    let mut regs = String::new();
    for i in 0..=8 {
        let _ = write!(regs, " x{i}={:#x}", ctx.get_x(i));
    }
    eprintln!(
        "[tripwire] pc={pc:#x} fp={:#x} lr={:#x}{regs}",
        ctx.get_x(29),
        ctx.get_x(30)
    );
    let space = shared.space.lock().expect("space");
    let memory_base = space.native_memory_base();
    dump_fp_call_chain("[tripwire]", &space, memory_base, ctx.get_x(29));
    drop(space);
}

/// Parse `RYUJINX_REG_TRIPWIRE=<hexA>,<hexB>` into the two argument values to trip
/// on (see [`poll_reg_tripwire`]), or `None` if unset / malformed.
fn parse_reg_tripwire() -> Option<(u64, u64)> {
    let s = std::env::var_os("RYUJINX_REG_TRIPWIRE")?;
    let (a, b) = s.to_str()?.split_once(',')?;
    Some((
        u64::from_str_radix(a.trim(), 16).ok()?,
        u64::from_str_radix(b.trim(), 16).ok()?,
    ))
}

/// Load a thread's initial register state (`start.registers`, `TPIDR_RO_EL0`)
/// into `ctx` and register the OS thread for unparking.
fn init_thread_registers(ctx: &NativeContext, start: &ThreadStart, shared: &ThreadedShared) {
    for &(r, v) in &start.registers {
        ctx.set_x(r, v);
    }
    if !shared.is_64bit {
        ctx.set_pstate_flag(PState::TFlag, start.is_thumb);
    }
    ctx.set_tpidr_ro_el0(i64::from_ne_bytes(start.tpidr_ro.to_ne_bytes()));
}

/// Parse a hex (optionally `0x`-prefixed) guest address from environment variable
/// `key`, or `None` if unset / malformed -- the common form for the bring-up
/// diagnostics' target-PC variables.
fn parse_hex_env(key: &str) -> Option<u64> {
    let s = std::env::var_os(key)?;
    u64::from_str_radix(s.to_string_lossy().trim().trim_start_matches("0x"), 16).ok()
}

/// Parse the optional integer-register entry probe
/// (`RYUJINX_XENTRY=<hex pc>[,<hex pc>...]`): each block-entry PC to trace with
/// its own bounded hit budget (8 per PC). Enabled on every thread -- the
/// interesting caller may be a worker.
fn xentry_probe() -> Vec<(u64, u32)> {
    let Some(s) = std::env::var_os("RYUJINX_XENTRY") else {
        return Vec::new();
    };
    s.to_string_lossy()
        .split(',')
        .filter_map(|part| u64::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok())
        .map(|pc| (pc, 8u32))
        .collect()
}

/// Log the integer argument/scratch registers on entry to a block listed in
/// `RYUJINX_XENTRY=<hex pc>[,...]` (up to 8 hits per PC) -- the
/// integer-register sibling of [`trace_fentry`], for identifying which caller
/// passed a bad object pointer (`x0`) and what its source structure
/// (`x8`/`x9`) held.
fn trace_xentry(xentry: &mut [(u64, u32)], pc: u64, ctx: &NativeContext) {
    use std::fmt::Write as _;
    let Some((_, remaining)) = xentry.iter_mut().find(|(p, left)| *p == pc && *left > 0) else {
        return;
    };
    *remaining -= 1;
    let mut regs = String::new();
    for i in 0..=12 {
        let _ = write!(regs, " x{i}={:#x}", ctx.get_x(i));
    }
    eprintln!(
        "[xentry] {pc:#x}{regs} fp={:#x} lr={:#x} sp={:#x}",
        ctx.get_x(29),
        ctx.get_x(30),
        ctx.get_x(31),
    );
}

/// Parse `RYUJINX_FENTRY=<hex pc>` (the function-entry PC to trace), or `None` if
/// unset / malformed. See [`trace_fentry`].
fn fentry_pc() -> Option<u64> {
    parse_hex_env("RYUJINX_FENTRY")
}

/// `RYUJINX_FENTRY` helper: on each entry to the watched PC, log the `s0`/`s1`
/// float arguments (and `x0`/`x1`) **only when `s0` is not a sane finite value in
/// `[0, 100]`** -- i.e. NaN, infinite, negative, or implausibly large. A routine
/// (e.g. an sRGB `powf`) called for every colour channel hangs on one pathological
/// argument; this isolates that argument without logging the thousands of benign
/// calls. No-op when `fentry` is `None` or the PC does not match.
fn trace_fentry(fentry: Option<u64>, pc: u64, ctx: &NativeContext) {
    if fentry != Some(pc) {
        return;
    }
    // Log every entry's scalar float arguments `s0..s3` (raw + decoded) plus the
    // return address; a routine that hangs on one call never returns, so the LAST
    // line is the culprit. `s0..s3` cover the SysV/AAPCS float-argument registers.
    let s = |i: usize| {
        let bits = u32::try_from(ctx.get_v(i).get_u64_e0() & 0xFFFF_FFFF).unwrap_or(0);
        format!("s{i}={}({bits:#010x})", f32::from_bits(bits))
    };
    // Read the guest FPCR (the JIT tracks each control bit via `MSR FPCR`). A
    // non-default rounding mode (bits 23:22), flush-to-zero (bit 24), or
    // default-NaN (bit 25) that hardware honours but our SSE-backed FP path does
    // not would make a transcendental loop diverge identically on the JIT and on
    // a default-FPCR reference CPU -- so this distinguishes "wrong FP mode" from
    // "wrong loaded image".
    let fpcr = ctx.get_fp_state(0xFFFF_FFFF);
    let rmode = (fpcr >> 22) & 0b11;
    eprintln!(
        "[fentry] {pc:#x} {} {} {} {} lr={:#x} fpcr={fpcr:#010x} (rmode={rmode} fz={} dn={})",
        s(0),
        s(1),
        s(2),
        s(3),
        ctx.get_x(30),
        (fpcr >> 24) & 1,
        (fpcr >> 25) & 1,
    );
}

/// Sample one thread's PC (always) and -- when the wall-clock cap is armed
/// (`track_threads`) -- its `X0..=X30` and `V0..=V7` scalar floats into the shared
/// maps, so the cap dump can pointer-walk and float-dump a stuck *worker* thread.
/// Called every 1024 blocks to keep the lock off the hot path.
fn sample_thread_state(
    shared: &ThreadedShared,
    tid: ThreadId,
    pc: u64,
    ctx: &NativeContext,
    track_threads: bool,
) {
    shared.pcs.lock().expect("pcs").insert(tid, pc);
    if !track_threads {
        return;
    }
    let mut regs = [0u64; 31];
    for (i, r) in regs.iter_mut().enumerate() {
        *r = ctx.get_x(i);
    }
    shared
        .thread_regs
        .lock()
        .expect("thread_regs")
        .insert(tid, regs);
    let mut vregs = [0u64; 8];
    for (i, v) in vregs.iter_mut().enumerate() {
        *v = ctx.get_v(i).get_u64_e0();
    }
    shared
        .thread_vregs
        .lock()
        .expect("thread_vregs")
        .insert(tid, vregs);
}

/// Publish the main thread's about-to-run PC and `X0..=X30` (lock-free) so the
/// wall-clock cap dump can see a non-returning self-looping JIT block.
fn publish_main_regs(shared: &ThreadedShared, pc: u64, ctx: &NativeContext) {
    shared.main_pc.store(pc, Ordering::Relaxed);
    for (i, slot) in shared.main_regs.iter().enumerate() {
        slot.store(ctx.get_x(i), Ordering::Relaxed);
    }
}

/// Post-dispatch loop control for [`run_guest_host_thread`]: whether the host
/// thread's block loop breaks after a dispatch returned `next`.
///
/// - the global stop flag ends every loop (run teardown);
/// - a `0` return / cleared `running` flag is a synchronization point stopping
///   this context (the thread's own `svcExitThread`, or a terminal exit
///   delivered while it was parked) -- the thread retires instead of executing
///   the guest code past its exit (the nnSdk exit stub's defensive self-loop),
///   mirroring C#'s dispatcher condition (`while (address != 0 && Running)`);
/// - the return sentinel retires a worker, and ends the run when the main
///   thread returns.
fn dispatch_should_break(
    shared: &ThreadedShared,
    ctx: &NativeContext,
    next: u64,
    is_main: bool,
) -> bool {
    if shared.stop.load(Ordering::Acquire) {
        return true;
    }
    if next == 0 || !ctx.get_running() {
        return true;
    }
    if next == return_sentinel(shared.is_64bit) {
        // The main thread returning ends the run; a worker just retires.
        if is_main {
            shared.exit.lock().expect("exit").returned = true;
            shared.stop.store(true, Ordering::Release);
        }
        return true;
    }
    false
}

/// Install the synchronous supervisor-call handler and loop-back-edge
/// synchronization handler for this thread.
fn install_supervisor_call_handler(
    ctx_ptr: *const NativeContext,
    tid: ThreadId,
    ipc_buffer: u64,
    activity: &Arc<ThreadActivityState>,
    shared: &ThreadedShared,
    coord_wake: &Arc<CoordinatorWake>,
) {
    let handler_shared = shared.clone();
    let handler_wake = Arc::clone(coord_wake);
    set_supervisor_call_handler(Box::new(move |_addr, imm| {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        let svc = u32::from_ne_bytes(imm.to_ne_bytes());
        service_threaded_svc(svc, ctx, tid, ipc_buffer, &handler_shared, &handler_wake);
    }));
    let sync_shared = shared.clone();
    let sync_activity = Arc::clone(activity);
    set_synchronization_handler(Box::new(move || {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        if sync_shared.stop.load(Ordering::Relaxed) {
            release_held_core(&sync_shared.sched_notify, tid, &sync_activity);
            ctx.stop_running();
            return;
        }
        if sync_activity.sched_flags.load(Ordering::Relaxed) != 0
            && !wait_until_selected_or_stop(&sync_activity, tid, ctx.get_x(30), ctx, &sync_shared)
        {
            ctx.stop_running();
        }
    }));
    let icache_shared = shared.clone();
    set_cache_invalidation_handler(Box::new(move |addr, size| {
        invalidate_jit_range(&icache_shared, addr, addr.saturating_add(size));
    }));
    let brk_shared = shared.clone();
    set_break_handler(Box::new(move |addr, imm| {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        let reason = u64::from(u32::from_ne_bytes(imm.to_ne_bytes()));
        tracing::error!("Guest breakpoint (BRK/BKPT #{imm:#x}) at PC={addr:#x} on tid={tid}");
        if let Ok(mut exit) = brk_shared.exit.lock() {
            if !exit.is_terminal() {
                exit.broke = Some(reason);
            }
        }
        brk_shared.stop.store(true, Ordering::Release);
        brk_shared.sched_notify.notify_all_core_slots();
        ctx.stop_running();
    }));
    let und_shared = shared.clone();
    set_undefined_handler(Box::new(move |addr, raw_opcode| {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        let op = u32::from_ne_bytes(raw_opcode.to_ne_bytes());
        tracing::error!("Guest undefined instruction ({op:#010x}) at PC={addr:#x} on tid={tid}");
        if let Ok(mut exit) = und_shared.exit.lock() {
            if !exit.is_terminal() {
                exit.svc_error = Some((
                    0xFFFF,
                    format!("undefined instruction {op:#010x} at {addr:#x}"),
                ));
            }
        }
        und_shared.stop.store(true, Ordering::Release);
        und_shared.sched_notify.notify_all_core_slots();
        ctx.stop_running();
    }));
}

/// Open the env-gated per-dispatch block-trace writer (`RYUJINX_BLOCK_TRACE`,
/// main thread only): the entry PC and full register/flag state at each
/// dispatch boundary, as fixed-size little-endian records. This is the input an
/// offline differential check (a reference CPU re-running each block) consumes
/// to localise a JIT miscompile to a single block; it is also a readable record
/// of the guest's control flow. Mirrors the `RYUJINX_SVC_TRACE` diagnostic.
fn open_block_trace(is_main: bool) -> Option<std::io::BufWriter<std::fs::File>> {
    is_main
        .then(|| std::env::var_os("RYUJINX_BLOCK_TRACE"))
        .flatten()
        .map(|path| {
            std::io::BufWriter::new(
                std::fs::File::create(path).expect("create RYUJINX_BLOCK_TRACE"),
            )
        })
}

/// Enqueue `(pc, is_thumb)` for background Tier-1 recompilation without
/// permanently marking it queued if the bounded channel is temporarily full.
#[cold]
fn queue_tier1_promotion(shared: &ThreadedShared, pc: u64, is_thumb: bool) {
    let mut queued = shared.tier1_queued.lock().expect("tier1_queued");
    if queued.contains(&(pc, is_thumb)) {
        return;
    }
    if shared.tier1_tx.try_send((pc, is_thumb)).is_ok() {
        queued.insert((pc, is_thumb));
    }
}

/// Evict all compiled JIT entries overlapping `[start, end)` from L2,
/// `fast_table`, and `tier1_queued`, and bump `jit_epoch` so every guest thread
/// flushes its private L1 JIT cache before executing dynamic code again.
fn invalidate_jit_range(shared: &ThreadedShared, start: u64, end: u64) {
    if start >= end {
        return;
    }
    let mut evicted_pcs: Vec<u64> = Vec::new();
    {
        let mut l2 = shared.jit_l2.write().expect("jit_l2");
        l2.retain(|&(pc, _), func| {
            let fn_start = if func.guest_start() != 0 {
                func.guest_start()
            } else {
                pc
            };
            let fn_end = fn_start.saturating_add(func.guest_size().max(4));
            let overlaps = fn_end > start && fn_start < end;
            if overlaps {
                evicted_pcs.push(pc);
            }
            !overlaps
        });
    }
    if let Some(ref ft) = shared.fast_table {
        ft.invalidate_range(start, end);
        for &pc in &evicted_pcs {
            ft.invalidate_range(pc, pc.saturating_add(4));
        }
    }
    {
        let mut queued = shared.tier1_queued.lock().expect("tier1_queued");
        let evicted_set: HashSet<u64> = evicted_pcs.into_iter().collect();
        queued.retain(|&(pc, _)| (pc < start || pc >= end) && !evicted_set.contains(&pc));
    }
    shared.jit_epoch.fetch_add(1, Ordering::AcqRel);
}

/// Resolve `(pc, is_thumb)` via per-thread direct-mapped L1 -> shared L2 ->
/// Tier-0 compile, triggering background Tier-1 promotion once hot.
#[inline]
#[allow(clippy::too_many_arguments)]
fn lookup_or_translate(
    l1: &mut [L1CacheEntry; L1_CACHE_SLOTS],
    l1_epoch: &mut u64,
    pc: u64,
    is_thumb: bool,
    tid: ThreadId,
    activity: &ThreadActivityState,
    shared: &ThreadedShared,
    read: &impl Fn(u64) -> Option<u32>,
) -> Option<(GuestFunction, u64)> {
    let cur_epoch = shared.jit_epoch.load(Ordering::Acquire);
    if *l1_epoch != cur_epoch {
        l1.fill(L1CacheEntry::EMPTY);
        *l1_epoch = cur_epoch;
    }
    let key = (pc << 1) | u64::from(is_thumb);
    #[allow(clippy::cast_possible_truncation)]
    let slot_idx = (((pc >> 2) ^ (pc >> 16) ^ u64::from(is_thumb)) as usize) & L1_CACHE_MASK;
    let slot = &mut l1[slot_idx];
    if slot.key == key {
        if let Some(func) = slot.func {
            if !slot.high_cq {
                slot.hits = slot.hits.wrapping_add(1);
                if slot.hits == TIER1_PROMOTE_HITS {
                    queue_tier1_promotion(shared, pc, is_thumb);
                } else if slot.hits > TIER1_PROMOTE_HITS && (slot.hits & TIER1_REFRESH_MASK) == 0 {
                    if let Ok(l2) = shared.jit_l2.try_read() {
                        if let Some(upgraded) = l2.get(&(pc, is_thumb)) {
                            if upgraded.high_cq() {
                                slot.func = Some(upgraded.func());
                                slot.guest_size = upgraded.guest_size();
                                slot.high_cq = true;
                                return Some((upgraded.func(), upgraded.guest_size()));
                            }
                        }
                    }
                }
            }
            return Some((func, slot.guest_size));
        }
    }
    lookup_l2_or_compile(slot, key, pc, is_thumb, tid, activity, shared, read)
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn lookup_l2_or_compile(
    slot: &mut L1CacheEntry,
    key: u64,
    pc: u64,
    is_thumb: bool,
    tid: ThreadId,
    activity: &ThreadActivityState,
    shared: &ThreadedShared,
    read: &impl Fn(u64) -> Option<u32>,
) -> Option<(GuestFunction, u64)> {
    // 1. Check shared L2 under a read lock (dropped immediately after clone).
    let existing = shared
        .jit_l2
        .read()
        .expect("jit_l2")
        .get(&(pc, is_thumb))
        .cloned();
    if let Some(found) = existing {
        if let Some(ref ft) = shared.fast_table {
            if !is_thumb {
                ft.insert(pc, found.func(), found.high_cq());
            }
        }
        slot.key = key;
        slot.func = Some(found.func());
        slot.guest_size = found.guest_size();
        slot.high_cq = found.high_cq();
        slot.hits = 0;
        return Some((found.func(), found.guest_size()));
    }
    // 2. Release our virtual core during cold Tier-0 Cranelift compilation so
    // another thread preempting this core is never blocked by compilation, and
    // we must re-acquire our virtual core before executing the compiled block.
    // Never release the core if Horizon user-mode preemption is disabled
    // (`TLS[0x100] != 0`), so a higher-priority sibling cannot preempt a
    // spinlock holder mid-compile.
    if read_user_disable_count(
        shared.memory_base,
        shared.addr_space_size,
        activity.ipc_buffer,
    ) == 0
    {
        release_held_core(&shared.sched_notify, tid, activity);
    }

    // Per-PC in-flight compile deduplication: if a sibling guest core is
    // already translating `(pc, is_thumb)`, wait for it and reuse its L2 entry
    // instead of duplicating Cranelift work and leaking `JitCache` space.
    let _inflight_guard = loop {
        let existing_gate = {
            let mut map = shared.tier0_inflight.lock().expect("tier0_inflight");
            if let Some(gate) = map.get(&(pc, is_thumb)) {
                let cloned = Arc::clone(gate);
                drop(map);
                Some(cloned)
            } else {
                // Re-check L2 under coordination before claiming compilation.
                let l2_hit = shared
                    .jit_l2
                    .read()
                    .expect("jit_l2")
                    .get(&(pc, is_thumb))
                    .cloned();
                if let Some(found) = l2_hit {
                    drop(map);
                    if let Some(ref ft) = shared.fast_table {
                        if !is_thumb {
                            ft.insert(pc, found.func(), found.high_cq());
                        }
                    }
                    slot.key = key;
                    slot.func = Some(found.func());
                    slot.guest_size = found.guest_size();
                    slot.high_cq = found.high_cq();
                    slot.hits = 0;
                    return Some((found.func(), found.guest_size()));
                }
                let gate = Arc::new((Mutex::new(false), Condvar::new()));
                map.insert((pc, is_thumb), Arc::clone(&gate));
                drop(map);
                break Tier0InflightGuard {
                    map: &shared.tier0_inflight,
                    key: (pc, is_thumb),
                    gate,
                };
            }
        };
        if let Some(gate) = existing_gate {
            let mut done = gate.0.lock().expect("tier0_gate");
            while !*done && !shared.stop.load(Ordering::Acquire) {
                let (next, _) = gate
                    .1
                    .wait_timeout(done, Duration::from_millis(5))
                    .expect("tier0_gate_wait");
                done = next;
            }
            drop(done);
            if shared.stop.load(Ordering::Acquire) {
                return None;
            }
        }
    };

    let compiled = {
        let _jit_guard =
            ryujinx_common::performance_counter::PerformanceCounter::enter_jit_compile();
        translate_catching_panic(&shared.translator, pc, is_thumb, read, shared)?
    };
    let entry = {
        let mut l2 = shared.jit_l2.write().expect("jit_l2");
        let mut inserted = false;
        let entry = Arc::clone(l2.entry((pc, is_thumb)).or_insert_with(|| {
            inserted = true;
            Arc::new(compiled)
        }));
        drop(l2);
        if inserted && pc >= shared.image_base && pc < shared.image_end {
            shared.pptc_dirty.store(true, Ordering::Release);
        }
        entry
    };
    if let Some(ref ft) = shared.fast_table {
        if !is_thumb {
            ft.insert(pc, entry.func(), entry.high_cq());
        }
    }
    slot.key = key;
    slot.func = Some(entry.func());
    slot.guest_size = entry.guest_size();
    slot.high_cq = entry.high_cq();
    slot.hits = 0;
    Some((entry.func(), entry.guest_size()))
}

/// Park the host thread while deselected by the 4-core Horizon scheduler or
/// cooperatively paused by `svcSetThreadActivity(handle, paused=true)`,
/// snapshotting live guest registers so `svcGetThreadContext3` observes an
/// exact quiescent state, and acquire exclusive ownership of its selected
/// virtual core before returning `true`.
#[cold]
fn wait_until_selected_or_stop(
    activity: &ThreadActivityState,
    tid: ThreadId,
    pc: u64,
    ctx: &NativeContext,
    shared: &ThreadedShared,
) -> bool {
    ctx.clear_exclusive_address();
    *activity.snapshot.lock().expect("activity snapshot") =
        ThreadContextSnapshot::capture(ctx, pc, shared.is_64bit);
    activity.is_paused.store(true, Ordering::Release);
    let acquired = acquire_selected_core_or_park(shared, tid, activity);
    activity.is_paused.store(false, Ordering::Release);
    acquired
}

/// Production zero-overhead dispatch fast path: lock-free flat table for
/// 64-bit guest code (falling back to L1/L2 for 32-bit/out-of-image PCs),
/// batched block counter (no cross-core atomic contention), and zero mutex
/// traffic unless diagnostic cap tracking is enabled.
fn run_guest_fast_loop(
    l1: &mut [L1CacheEntry; L1_CACHE_SLOTS],
    start: &ThreadStart,
    track_cap: bool,
    ctx: &NativeContext,
    activity: &Arc<ThreadActivityState>,
    shared: &ThreadedShared,
    read: &(impl Fn(u64) -> Option<u32> + Clone + 'static),
) {
    let ctx_base_mut = ctx.base_ptr();
    let ctx_base_u64 = ctx_base_mut as u64;
    // Constant for the lifetime of this thread; set once outside the hot loop.
    ryujinx_cpu::guest_fault::set_current_guest_ctx(ctx_base_u64);
    let sentinel = return_sentinel(shared.is_64bit);
    let is_64bit = shared.is_64bit;
    let fast_table = shared.fast_table.as_deref();
    let (tid, is_main) = (start.tid, start.is_main);
    let track_main = is_main && track_cap;
    let mut pc = start.entry;
    let mut local_blocks: u64 = 0;
    // Direct-mapped exact-tag `(pc_lo32, hits)` table so hash collisions never
    // falsely promote cold functions to background Tier-1 compilation.
    let mut tier0_hits = vec![(0u32, 0u16); 4096].into_boxed_slice();
    let mut l1_epoch = shared.jit_epoch.load(Ordering::Acquire);
    // Arm direct Tier-1 JIT-to-JIT tail-call chaining for both 64-bit and 32-bit
    // ARM guest code (`emit_fast_table_tail_chain` checks `TFlag == 0` so A32->Thumb
    // transitions seamlessly return to the Rust dispatcher).
    if let Some(ft) = fast_table {
        ctx.set_fast_table(ft.ptr as u64, ft.image_base, ft.len as u64);
    }

    while !shared.stop.load(Ordering::Relaxed) {
        if shared.pause.load(Ordering::Relaxed) {
            release_held_core(&shared.sched_notify, tid, activity);
            while shared.pause.load(Ordering::Acquire) && !shared.stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            if shared.stop.load(Ordering::Acquire) {
                break;
            }
        }
        if (activity.sched_flags.load(Ordering::Relaxed) != 0
            || activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE)
            && (!wait_until_selected_or_stop(activity, tid, pc, ctx, shared) || !ctx.get_running())
        {
            break;
        }
        let is_thumb = !is_64bit && ctx.get_pstate_flag(PState::TFlag);
        let func = if is_thumb {
            let Some((f, _)) =
                lookup_or_translate(l1, &mut l1_epoch, pc, true, tid, activity, shared, read)
            else {
                break;
            };
            if (activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
                || activity.sched_flags.load(Ordering::Relaxed) != 0)
                && (!wait_until_selected_or_stop(activity, tid, pc, ctx, shared)
                    || !ctx.get_running())
            {
                break;
            }
            f
        } else if let Some(ft) = fast_table {
            if let Some((f, high_cq)) = ft.get(pc) {
                if !high_cq {
                    #[allow(clippy::cast_possible_truncation)]
                    let hidx = (((pc >> 2) ^ (pc >> 14)) as usize) & 0xFFF;
                    #[allow(clippy::cast_possible_truncation)]
                    let tag = (pc >> 2) as u32;
                    let entry = &mut tier0_hits[hidx];
                    if entry.0 == tag {
                        let c = entry.1.saturating_add(1);
                        entry.1 = c;
                        if c == TIER1_PROMOTE_HITS_U16 {
                            queue_tier1_promotion(shared, pc, false);
                        }
                    } else {
                        *entry = (tag, 1);
                    }
                }
                f
            } else {
                let Some((f, _)) =
                    lookup_or_translate(l1, &mut l1_epoch, pc, false, tid, activity, shared, read)
                else {
                    break;
                };
                if (activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
                    || activity.sched_flags.load(Ordering::Relaxed) != 0)
                    && (!wait_until_selected_or_stop(activity, tid, pc, ctx, shared)
                        || !ctx.get_running())
                {
                    break;
                }
                f
            }
        } else {
            let Some((f, _)) =
                lookup_or_translate(l1, &mut l1_epoch, pc, false, tid, activity, shared, read)
            else {
                break;
            };
            if (activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
                || activity.sched_flags.load(Ordering::Relaxed) != 0)
                && (!wait_until_selected_or_stop(activity, tid, pc, ctx, shared)
                    || !ctx.get_running())
            {
                break;
            }
            f
        };
        ryujinx_cpu::guest_fault::set_current_guest_pc(pc);
        // SAFETY: guest ABI matches; the handler's pointers stay live.
        let next = unsafe { func(ctx_base_mut) };
        if ctx.get_counter() <= 0 && ctx.get_running() {
            ctx.set_counter(NativeContext::MIN_COUNT_FOR_CHECK);
        }
        pc = next;
        local_blocks = local_blocks.wrapping_add(1);
        if local_blocks.trailing_zeros() >= 12 {
            shared.blocks.fetch_add(4096, Ordering::Relaxed);
            if track_cap {
                if track_main {
                    publish_main_regs(shared, pc, ctx);
                }
                sample_thread_state(shared, tid, pc, ctx, true);
            }
        }
        if (next == 0 || next == sentinel || !ctx.get_running())
            && dispatch_should_break(shared, ctx, next, is_main)
        {
            break;
        }
    }
    ctx.set_fast_table(0, 0, 0);
    shared
        .blocks
        .fetch_add(local_blocks & 0xFFF, Ordering::Relaxed);
}

#[allow(clippy::too_many_lines)]
fn run_guest_host_thread(
    start: &ThreadStart,
    shared: &ThreadedShared,
    read: &(impl Fn(u64) -> Option<u32> + Clone + 'static),
    coord_wake: &Arc<CoordinatorWake>,
) {
    let ctx = NativeContext::new();
    ctx.set_memory_base(shared.memory_base);
    ryujinx_cpu::guest_fault::install(shared.memory_base, shared.addr_space_size);
    init_thread_registers(&ctx, start, shared);

    let (tid, ipc_buffer, is_main) = (start.tid, start.ipc_buffer, start.is_main);
    let activity = Arc::new(ThreadActivityState::new(ipc_buffer));
    // Register in `thread_activity` and `registry` under `kernel.lock()` while
    // reading `selected_cores`, so `reconcile_schedule_locked` can never race
    // this thread's initial selection state.
    {
        let kernel = shared.kernel.lock();
        let is_sel = shared.sched_notify.is_selected(tid);
        let act_paused = kernel.thread(tid).is_some_and(|t| t.activity_paused);
        let init_flags = if is_sel { 0 } else { SCHED_FLAG_NOT_SELECTED }
            | if act_paused {
                SCHED_FLAG_ACTIVITY_PAUSE
            } else {
                0
            };
        activity.sched_flags.store(init_flags, Ordering::Release);
        shared
            .thread_activity
            .lock()
            .expect("thread_activity")
            .insert(tid, Arc::clone(&activity));
        shared
            .registry
            .lock()
            .expect("registry")
            .insert(tid, thread::current());
        drop(kernel);
    }
    let ctx_ptr: *const NativeContext = &raw const ctx;
    install_supervisor_call_handler(ctx_ptr, tid, ipc_buffer, &activity, shared, coord_wake);

    let mut l1: Box<[L1CacheEntry; L1_CACHE_SLOTS]> = vec![L1CacheEntry::EMPTY; L1_CACHE_SLOTS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("L1 cache length matches constant"));
    let mut pc = start.entry;
    let mut local_blocks: u64 = 0;
    let mut block_trace = open_block_trace(is_main);
    let mut disasm_pc = parse_hex_env("RYUJINX_DISASM_PC");
    let trap_pc = is_main.then(|| parse_hex_env("RYUJINX_TRAP_PC")).flatten();
    let mut trap_done = false;
    let mut recent_pcs: [u64; 32] = [0; 32];
    let mut recent_i: usize = 0;
    let watch_mem = is_main
        .then(|| parse_hex_env("RYUJINX_WATCH_MEM"))
        .flatten();
    let mut watch_mem_last: Option<u64> = None;
    let fentry = is_main.then(fentry_pc).flatten();
    let spin_enabled = is_main && std::env::var_os("RYUJINX_SPIN_TRACE").is_some();
    let track_main = is_main && std::env::var_os("RYUJINX_EXEC_CAP_MS").is_some();
    let track_threads = std::env::var_os("RYUJINX_EXEC_CAP_MS").is_some();
    let reg_tripwire = parse_reg_tripwire();
    let mut reg_tripwire_left: u32 = if reg_tripwire.is_some() { 32 } else { 0 };
    let mut xentry = xentry_probe();
    #[cfg(feature = "cpu-shadow")]
    let mut shadow =
        crate::cpu_shadow::Shadow::from_env(Arc::clone(&shared.space), shared.memory_base);
    #[cfg(feature = "cpu-shadow")]
    let shadow_active = shadow.is_some();
    #[cfg(not(feature = "cpu-shadow"))]
    let shadow_active = false;

    let has_diagnostics = block_trace.is_some()
        || disasm_pc.is_some()
        || trap_pc.is_some()
        || watch_mem.is_some()
        || fentry.is_some()
        || !xentry.is_empty()
        || spin_enabled
        || reg_tripwire.is_some()
        || shadow_active;

    if !has_diagnostics {
        run_guest_fast_loop(&mut l1, start, track_threads, &ctx, &activity, shared, read);
        release_held_core(&shared.sched_notify, tid, &activity);
        activity.is_paused.store(true, Ordering::Release);
        clear_undefined_handler();
        clear_break_handler();
        clear_cache_invalidation_handler();
        clear_synchronization_handler();
        clear_supervisor_call_handler();
        retire_guest_thread(shared, tid);
        return;
    }

    let ctx_base_mut = ctx.base_ptr();
    let ctx_base_u64 = ctx_base_mut as u64;
    let is_64bit = shared.is_64bit;

    let mut spin_buf = vec![(0u64, [0u64; 31]); SPIN_RING];
    let mut spin_pos: usize = 0;
    let mut l1_epoch = shared.jit_epoch.load(Ordering::Acquire);
    while !shared.stop.load(Ordering::Acquire) {
        if shared.pause.load(Ordering::Acquire) {
            while shared.pause.load(Ordering::Acquire) && !shared.stop.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if shared.stop.load(Ordering::Acquire) {
                break;
            }
        }
        if (activity.sched_flags.load(Ordering::Relaxed) != 0
            || activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE)
            && (!wait_until_selected_or_stop(&activity, tid, pc, &ctx, shared)
                || !ctx.get_running())
        {
            break;
        }
        let is_thumb = !is_64bit && ctx.get_pstate_flag(PState::TFlag);
        let Some((func, guest_size)) = lookup_or_translate(
            &mut l1,
            &mut l1_epoch,
            pc,
            is_thumb,
            tid,
            &activity,
            shared,
            read,
        ) else {
            break;
        };
        if (activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
            || activity.sched_flags.load(Ordering::Relaxed) != 0)
            && (!wait_until_selected_or_stop(&activity, tid, pc, &ctx, shared)
                || !ctx.get_running())
        {
            break;
        }
        #[cfg(not(feature = "cpu-shadow"))]
        let _ = guest_size;
        if let Some(trace) = block_trace.as_mut() {
            write_block_trace_record(trace, pc, &ctx);
        }
        maybe_disasm_block(&mut disasm_pc, pc, &ctx, shared);
        if trap_pc.is_some() {
            recent_pcs[recent_i % recent_pcs.len()] = pc;
            recent_i += 1;
            if trap_pc == Some(pc) && !trap_done {
                trap_done = true;
                dump_trap_pc(pc, &ctx, shared, &recent_pcs, recent_i);
            }
        }
        trace_fentry(fentry, pc, &ctx);
        trace_xentry(&mut xentry, pc, &ctx);
        if spin_enabled {
            record_spin_entry(&mut spin_buf, &mut spin_pos, pc, &ctx);
        }
        if track_main {
            publish_main_regs(shared, pc, &ctx);
        }
        if let Some(tw) = reg_tripwire {
            poll_reg_tripwire(shared, tw, &mut reg_tripwire_left, pc, &ctx);
        }
        #[cfg(feature = "cpu-shadow")]
        let shadow_plan = shadow.as_mut().and_then(|s| s.before(pc, guest_size, &ctx));
        #[cfg(feature = "cpu-shadow")]
        if shadow
            .as_ref()
            .is_some_and(crate::cpu_shadow::Shadow::finished)
        {
            shared.stop.store(true, Ordering::Release);
            break;
        }
        ryujinx_cpu::guest_fault::set_current_guest_pc(pc);
        ryujinx_cpu::guest_fault::set_current_guest_ctx(ctx_base_u64);
        // SAFETY: guest ABI matches; the handler's pointers stay live.
        let next = unsafe { func(ctx_base_mut) };
        #[cfg(feature = "cpu-shadow")]
        if let (Some(s), Some(plan)) = (shadow.as_mut(), shadow_plan.as_ref()) {
            if s.after(pc, next, plan, &ctx) {
                shared.stop.store(true, Ordering::Release);
                break;
            }
        }
        if let Some(addr) = watch_mem {
            poll_watch_mem(shared, addr, &mut watch_mem_last, pc, &ctx);
        }
        pc = next;
        shared.blocks.fetch_add(1, Ordering::Relaxed);
        local_blocks = local_blocks.wrapping_add(1);
        if local_blocks % 1024 == 0 {
            sample_thread_state(shared, tid, pc, &ctx, track_threads);
        }
        if dispatch_should_break(shared, &ctx, next, is_main) {
            break;
        }
    }
    if spin_enabled {
        dump_spin_trace_with_simd(&spin_buf, spin_pos, &ctx, shared.memory_base);
    }
    release_held_core(&shared.sched_notify, tid, &activity);
    activity.is_paused.store(true, Ordering::Release);
    clear_undefined_handler();
    clear_break_handler();
    clear_cache_invalidation_handler();
    clear_synchronization_handler();
    clear_supervisor_call_handler();
    retire_guest_thread(shared, tid);
}

/// Ensure a retiring guest thread is terminated/unscheduled in the kernel,
/// reclaim its worker handle + TLS page, prune per-thread runtime maps, and
/// reschedule its virtual core so any waiting thread runs immediately.
fn retire_guest_thread(shared: &ThreadedShared, tid: ThreadId) {
    let worker_res = shared
        .worker_resources
        .lock()
        .expect("worker_resources")
        .remove(&tid);
    let mut kernel = shared.kernel.lock();
    if kernel.thread(tid).is_some_and(|t| !t.terminated) {
        kernel.terminate_thread_by_id(tid);
    }
    if let Some((tls_addr, tag_handle)) = worker_res {
        if tag_handle != 0 {
            let _ = kernel.close_handle(shared.pid, tag_handle);
        }
        let _ =
            kernel.unmap_process_region(shared.pid, tls_addr, TLS_PAGES, MemoryState::THREAD_LOCAL);
    }
    reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
    drop(kernel);
    let _ = shared
        .thread_activity
        .lock()
        .expect("thread_activity")
        .remove(&tid);
    let _ = shared.registry.lock().expect("registry").remove(&tid);
    let _ = shared.pcs.lock().expect("pcs").remove(&tid);
    let _ = shared.thread_regs.lock().expect("thread_regs").remove(&tid);
    let _ = shared
        .thread_vregs
        .lock()
        .expect("thread_vregs")
        .remove(&tid);
}

/// Dump the spin trace plus the SIMD/FP register state at the stop point. The
/// ring captures only `X0..=X30`, but a vectorised poll loop's comparand often
/// lives in a `V` register, so the low four are dumped alongside.
fn dump_spin_trace_with_simd(
    buf: &[(u64, [u64; 31])],
    pos: usize,
    ctx: &NativeContext,
    memory_base: u64,
) {
    dump_spin_trace(buf, pos, SPIN_RING, memory_base);
    for v in [0usize, 1, 2, 3] {
        use std::fmt::Write as _;
        let mut hex = String::new();
        for b in ctx.get_v(v).to_bytes() {
            let _ = write!(hex, "{b:02x}");
        }
        eprintln!("[spin] v{v}={hex}");
    }
}

/// Dump the ring-buffer spin trace (oldest to newest): the distinct loop PCs, the
/// instruction words of each loop block, and the last few register snapshots --
/// enough to read a tight poll loop's body and see which register (held constant
/// across iterations) addresses the location it waits on. `memory_base` maps a
/// guest VA `v` to the host pointer `memory_base + v`; only the loop PCs (which
/// the guest is executing, hence mapped) are dereferenced, to read the code.
fn dump_spin_trace(buf: &[(u64, [u64; 31])], pos: usize, ring: usize, memory_base: u64) {
    let count = pos.min(ring);
    if count == 0 {
        return;
    }
    let start = if pos > ring { pos } else { 0 };
    let recent: Vec<&(u64, [u64; 31])> = (0..count).map(|k| &buf[(start + k) % ring]).collect();

    let mut distinct: Vec<u64> = recent.iter().map(|r| r.0).collect();
    distinct.sort_unstable();
    distinct.dedup();
    eprintln!(
        "[spin] {count} recent blocks span {} distinct PCs:",
        distinct.len()
    );
    let table = armeilleure::decoders::OpCodeTable::new_a64();
    for &pc in &distinct {
        for i in 0..48u64 {
            let addr = pc + i * 4;
            // SAFETY: `pc` is a block the guest just executed, so it is a mapped,
            // executable host address; reading its words reads the code.
            let word = unsafe { ((memory_base + addr) as *const u32).read_unaligned() };
            let op = table.decode(addr, word);
            let target = branch_target(addr, word);
            let note = target.map_or_else(String::new, |t| format!(" -> {t:#x}"));
            eprintln!("[spin]   {addr:#x}: {word:08x} {:?}{note}", op.inst_name());
        }
    }
    // The last 3 register snapshots: a register that stays constant across them
    // while the loop never exits is the address the loop is polling.
    for (p, regs) in recent.iter().rev().take(3).rev() {
        let shown: Vec<String> = (0..31).map(|i| format!("x{i}={:#x}", regs[i])).collect();
        eprintln!("[spin] pc={p:#x} {}", shown.join(" "));
    }
}

/// Decode and print a guest function's instructions from `pc` (64 words), used to
/// surface the operation behind a codegen panic (a Cranelift type mismatch in an
/// instruction emitter). `memory_base` maps guest VA `v` to host `memory_base + v`.
fn dump_function_disasm(pc: u64, memory_base: u64) {
    let table = armeilleure::decoders::OpCodeTable::new_a64();
    eprintln!("[xlate-panic] function at pc={pc:#x} (SIMD/FP ops only):");
    for i in 0..400u64 {
        let addr = pc + i * 4;
        // SAFETY: `pc` is an executable guest address the dispatcher resolved, so
        // its words are mapped, readable code.
        let word = unsafe { ((memory_base + addr) as *const u32).read_unaligned() };
        let op = table.decode(addr, word);
        // Print only SIMD/FP instructions -- a codegen type mismatch is a vector
        // emitter writing a wrong-typed register, so the GP/branch scaffolding is
        // noise. The SIMD/FP encoding group is bits[27:25] == 0b111.
        let is_simd_fp = (word >> 25) & 0x7 == 0x7;
        if is_simd_fp {
            let note =
                branch_target(addr, word).map_or_else(String::new, |t| format!(" -> {t:#x}"));
            eprintln!(
                "[xlate-panic]   {addr:#x}: {word:08x} {:?}{note}",
                op.inst_name()
            );
        }
    }
}

/// Decode the target address of a PC-relative branch (`B`/`BL`/`B.cond`/`CBZ`/
/// `CBNZ`/`TBZ`/`TBNZ`) for the spin dump's `-> target` annotation, so a loop's
/// back-edge is visible. Returns `None` for non-branch or register-indirect
/// instructions (whose target is not encoded in the word).
fn branch_target(addr: u64, word: u32) -> Option<u64> {
    let sext = |imm: i64, bits: u32| (imm << (64 - bits)) >> (64 - bits);
    let rel = |imm19_or: i64| Some(addr.wrapping_add_signed(imm19_or * 4));
    if word & 0x7c00_0000 == 0x1400_0000 {
        // B / BL: imm26.
        rel(sext(i64::from(word & 0x03ff_ffff), 26))
    } else if word & 0xfe00_0000 == 0x5400_0000 {
        // B.cond / BC.cond: imm19.
        rel(sext(i64::from((word >> 5) & 0x7_ffff), 19))
    } else if word & 0x7e00_0000 == 0x3400_0000 {
        // CBZ / CBNZ: imm19.
        rel(sext(i64::from((word >> 5) & 0x7_ffff), 19))
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        // TBZ / TBNZ: imm14.
        rel(sext(i64::from((word >> 5) & 0x3fff), 14))
    } else {
        None
    }
}

/// If `addr` begins a PLT/veneer thunk (`ADRP X16,#page; LDR X17,[X16,#off];
/// {ADD X16,..|STP..} ; BR X17`), resolve the imported function it jumps through
/// by reading the GOT entry, following a chain of thunks (a far-call veneer can
/// jump through several) up to a small bound, so a spin dump names the real
/// import a stuck loop calls. Returns `None` if `addr` is not such a thunk.
/// `memory_base` maps guest VA `v` to host `memory_base + v`.
fn resolve_plt_thunk(memory_base: u64, addr: u64, is_mapped: &dyn Fn(u64) -> bool) -> Option<u64> {
    let mut at = addr;
    let mut resolved = None;
    for _ in 0..4 {
        // The thunk reads words at `at..=at+0xc`; if any of that is unmapped this
        // is not a (resolvable) thunk, so stop rather than fault on a raw read.
        if !is_mapped(at) || !is_mapped(at + 0xc) {
            break;
        }
        // SAFETY: `at` is a guest code address (a disassembled branch target or a
        // prior thunk's GOT target); the range was just checked mapped/readable.
        let word = |off: u64| unsafe { ((memory_base + at + off) as *const u32).read_unaligned() };
        // The thunk may start with the bare `ADRP X16` or push first (`STP
        // X16,X30,[SP,#-16]!` -- a resolver veneer); skip a leading STP.
        let base = if word(0) == 0xa9bf_7bf0 { 4 } else { 0 };
        let (w0, w1, w3) = (word(base), word(base + 4), word(base + 0xc));
        // ADRP X16 (bit31=1, [28:24]=10000, Rd=16); LDR Xt,[X16,#imm] (64-bit
        // unsigned offset, Rn=16); BR X17.
        if w0 & 0x9f00_001f != 0x9000_0010 || w1 & 0xffc0_03e0 != 0xf940_0200 || w3 != 0xd61f_0220 {
            break;
        }
        let immlo = i64::from((w0 >> 29) & 0x3);
        let immhi = i64::from((w0 >> 5) & 0x7_ffff);
        let page_off = (((immhi << 2) | immlo) << (64 - 21) >> (64 - 21)) << 12;
        let got = ((at + base) & !0xfff).wrapping_add_signed(page_off)
            + (u64::from((w1 >> 10) & 0xfff) << 3);
        if !is_mapped(got) {
            break;
        }
        // SAFETY: the GOT entry is in the image's mapped data segment (just checked);
        // reading it yields the rtld-resolved import (or the next veneer's) address.
        let target = unsafe { ((memory_base + got) as *const u64).read_unaligned() };
        resolved = Some(target);
        if target == at || target < 0x1000 {
            break;
        }
        at = target;
    }
    resolved
}

/// Unwind the frame-pointer (X29) call chain starting at `fp`, printing each
/// return address and its (thunk-resolved) call target under `prefix`. Bounded to
/// 16 frames; stops on an unmapped/zero frame or a non-increasing back-link.
/// Shared by the watch/disasm/unrouted diagnostics so they unwind identically.
fn dump_fp_call_chain(prefix: &str, space: &HostMappedAddressSpace, memory_base: u64, mut fp: u64) {
    for _ in 0..16 {
        if fp < 0x1000 || !space.is_mapped(fp) || !space.is_mapped(fp + 8) {
            break;
        }
        let (next_fp, ret) = (space.read_u64(fp), space.read_u64(fp + 8));
        if ret < 0x1000 {
            break;
        }
        let call_site = ret.wrapping_sub(4);
        let note = space
            .is_mapped(call_site)
            .then(|| branch_target(call_site, space.read_u32(call_site)))
            .flatten()
            .map_or_else(String::new, |t| {
                resolve_plt_thunk(memory_base, t, &|a| space.is_mapped(a)).map_or_else(
                    || format!(" (call -> {t:#x})"),
                    |i| format!(" (call -> {t:#x} -> import {i:#x})"),
                )
            });
        eprintln!("{prefix}   ret={ret:#x}{note}");
        if next_fp <= fp {
            break;
        }
        fp = next_fp;
    }
}

/// Write one fixed-size little-endian record to a `RYUJINX_BLOCK_TRACE` file:
/// the dispatch entry PC, then `X0..=X30`, then a packed `NZCV` nibble (260
/// bytes total). A reference CPU can re-run each `[entry_pc, next_entry_pc)`
/// block from the recorded registers and compare, localising a JIT miscompile.
fn write_block_trace_record(w: &mut impl std::io::Write, pc: u64, ctx: &NativeContext) {
    let mut buf = [0u8; 8 + 31 * 8 + 4];
    buf[0..8].copy_from_slice(&pc.to_le_bytes());
    for (i, chunk) in buf[8..8 + 31 * 8].chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&ctx.get_x(i).to_le_bytes());
    }
    let nzcv = (u32::from(ctx.get_pstate_flag(PState::NFlag)) << 3)
        | (u32::from(ctx.get_pstate_flag(PState::ZFlag)) << 2)
        | (u32::from(ctx.get_pstate_flag(PState::CFlag)) << 1)
        | u32::from(ctx.get_pstate_flag(PState::VFlag));
    buf[8 + 31 * 8..].copy_from_slice(&nzcv.to_le_bytes());
    w.write_all(&buf).expect("write RYUJINX_BLOCK_TRACE");
    // Flush each record so a crashing run (guest fault) still records the final
    // block (the one that faulted); a BufWriter would otherwise lose its buffer.
    w.flush().expect("flush RYUJINX_BLOCK_TRACE");
}

/// Record one dispatch entry into the `RYUJINX_SPIN_TRACE` ring buffer.
fn record_spin_entry(buf: &mut [(u64, [u64; 31])], pos: &mut usize, pc: u64, ctx: &NativeContext) {
    let slot = &mut buf[*pos % buf.len()];
    slot.0 = pc;
    for (i, r) in slot.1.iter_mut().enumerate() {
        *r = ctx.get_x(i);
    }
    *pos += 1;
}

/// Extract the signed nanosecond wait timeout for blocking synchronization SVCs
/// *before* `handle_svc` runs (since `handle_svc_32` clears `R0..R3` on return).
fn read_blocking_svc_timeout(svc: u32, ctx: &NativeContext, is_64bit: bool) -> i64 {
    use ryujinx_kernel::kernel::svc as ksvc;
    match svc {
        ksvc::SLEEP_THREAD => {
            if is_64bit {
                i64::from_ne_bytes(ctx.get_x(0).to_ne_bytes())
            } else {
                let lo = ctx.get_x(0) & 0xFFFF_FFFF;
                let hi = ctx.get_x(1) & 0xFFFF_FFFF;
                i64::from_ne_bytes((lo | (hi << 32)).to_ne_bytes())
            }
        }
        ksvc::WAIT_SYNCHRONIZATION => {
            if is_64bit {
                i64::from_ne_bytes(ctx.get_x(3).to_ne_bytes())
            } else {
                let lo = ctx.get_x(0) & 0xFFFF_FFFF;
                let hi = ctx.get_x(3) & 0xFFFF_FFFF;
                i64::from_ne_bytes((lo | (hi << 32)).to_ne_bytes())
            }
        }
        ksvc::WAIT_PROCESS_WIDE_KEY_ATOMIC | ksvc::WAIT_FOR_ADDRESS => {
            if is_64bit {
                i64::from_ne_bytes(ctx.get_x(3).to_ne_bytes())
            } else {
                let lo = ctx.get_x(3) & 0xFFFF_FFFF;
                let hi = ctx.get_x(4) & 0xFFFF_FFFF;
                i64::from_ne_bytes((lo | (hi << 32)).to_ne_bytes())
            }
        }
        _ => 0,
    }
}

/// Service one SVC on a host thread: run it through the full [`handle_svc`]
/// machinery under the shared locks, spawn host threads for any newly-started
/// guest threads, then reconcile host-thread park state with the kernel
/// (park if this thread is now blocked; unpark threads the kernel made runnable).
#[allow(clippy::too_many_lines)]
fn service_threaded_svc(
    svc: u32,
    ctx: &NativeContext,
    tid: ThreadId,
    ipc_buffer: u64,
    shared: &ThreadedShared,
    coord_wake: &Arc<CoordinatorWake>,
) {
    ctx.clear_exclusive_address();
    svc_trace(svc, ctx, tid);
    if svc == ryujinx_kernel::kernel::svc::SET_THREAD_ACTIVITY {
        handle_set_thread_activity_svc(ctx, tid, shared);
        return;
    }
    if svc == ryujinx_kernel::kernel::svc::GET_THREAD_CONTEXT3 {
        handle_get_thread_context3_svc(ctx, tid, shared);
        return;
    }
    let is_condvar_wait = svc == ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC;
    let is_arbiter_wait = svc == ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS;
    let is_sync_wait = svc == ryujinx_kernel::kernel::svc::WAIT_SYNCHRONIZATION;
    let is_readonly_nonblocking_svc = matches!(
        svc,
        ryujinx_kernel::kernel::svc::GET_SYSTEM_TICK
            | ryujinx_kernel::kernel::svc::GET_CURRENT_PROCESSOR_NUMBER
            | ryujinx_kernel::kernel::svc::GET_THREAD_ID
            | ryujinx_kernel::kernel::svc::GET_PROCESS_ID
            | ryujinx_kernel::kernel::svc::GET_INFO
            | ryujinx_kernel::kernel::svc::QUERY_MEMORY
            | ryujinx_kernel::kernel::svc::GET_THREAD_PRIORITY
            | ryujinx_kernel::kernel::svc::GET_THREAD_CORE_MASK
            | ryujinx_kernel::kernel::svc::OUTPUT_DEBUG_STRING
    );
    let mut raw_wait_timeout = read_blocking_svc_timeout(svc, ctx, shared.is_64bit);
    let my_activity = shared
        .thread_activity
        .lock()
        .expect("thread_activity")
        .get(&tid)
        .cloned();
    let held_core = my_activity
        .as_ref()
        .map_or(NO_HELD_CORE, |a| a.held_core.load(Ordering::Acquire));
    let user_preemption_disabled = svc != ryujinx_kernel::kernel::svc::SYNCHRONIZE_PREEMPTION_STATE
        && read_user_disable_count(shared.memory_base, shared.addr_space_size, ipc_buffer) != 0;
    if svc == ryujinx_kernel::kernel::svc::GET_CURRENT_PROCESSOR_NUMBER {
        // Mirror C# `Syscall.GetCurrentProcessorNumber` (`Horizon.CurrentThread.CurrentCore`):
        // report the virtual core this thread is *actually executing on* (`held_core`),
        // not `KThread.active_core` which may already reflect a pending migration.
        let core = if usize::from(held_core) < MAX_GUEST_CORES {
            u64::from(held_core)
        } else {
            shared
                .kernel
                .lock()
                .thread(tid)
                .map_or(0, |t| t.active_core as u64)
        };
        if user_preemption_disabled {
            let pinned = {
                let mut kernel = shared.kernel.lock();
                if kernel.try_pin_thread(shared.pid, usize::try_from(core).unwrap_or(0), tid) {
                    write_user_interrupt_flag(
                        shared.memory_base,
                        shared.addr_space_size,
                        ipc_buffer,
                        1,
                    );
                    reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                    true
                } else {
                    false
                }
            };
            if pinned {
                shared.sched_notify.notify_all_core_slots();
            }
        }
        ctx.set_x(0, core);
        zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        return;
    }
    // Snapshot live registers before entering kernel/blocking SVC so a concurrent
    // `svcSetThreadActivity` + `svcGetThreadContext3` (Unity GC) sees valid state.
    if let Some(ref act) = my_activity {
        let return_pc = if shared.is_64bit {
            ctx.get_x(30)
        } else {
            ctx.get_x(14) & 0xFFFF_FFFF
        };
        *act.snapshot.lock().expect("activity snapshot") =
            ThreadContextSnapshot::capture(ctx, return_pc, shared.is_64bit);
        if !is_readonly_nonblocking_svc && !user_preemption_disabled {
            // Release exclusive virtual-core ownership before acquiring `kernel`
            // / blocking IPC or rescheduling, so lock ordering stays acyclic and
            // an incoming thread on this core can enter immediately if we block
            // or get preempted. When `TLS[0x100] UserDisableCount != 0`, keep
            // `held_core` until `kernel.try_pin_thread` completes so a sibling
            // cannot race onto this core before pinning takes effect.
            release_held_core(&shared.sched_notify, tid, act);
        }
    }
    // Whether the SVC handler descheduled or terminated this thread. Captured
    // while the kernel lock is still held, so no concurrent signal can race the
    // observation -- the basis for deciding to park and to finalise the wait result.
    let mut blocked_after_svc;
    let terminated_after_svc;
    let mut schedule_timeout;
    let is_terminal;
    let mut newly_pinned_in_svc = false;
    let new_threads: Vec<ThreadId>;
    {
        let mut kernel = shared.kernel.lock();
        // Mirror Horizon OS `SyscallHandler.SvcCall` (`SyscallHandler.cs:12-23`)
        // and `KThread.SynchronizePreemptionState` (`KThread.cs:1440-1452`).
        if svc == ryujinx_kernel::kernel::svc::SYNCHRONIZE_PREEMPTION_STATE {
            if kernel.is_thread_pinned(shared.pid, tid) {
                write_user_interrupt_flag(
                    shared.memory_base,
                    shared.addr_space_size,
                    ipc_buffer,
                    0,
                );
            }
        } else if user_preemption_disabled {
            let pin_core = if usize::from(held_core) < MAX_GUEST_CORES {
                usize::from(held_core)
            } else {
                kernel.thread(tid).map_or(0, |t| t.active_core)
            };
            if kernel.try_pin_thread(shared.pid, pin_core, tid) {
                write_user_interrupt_flag(
                    shared.memory_base,
                    shared.addr_space_size,
                    ipc_buffer,
                    1,
                );
                newly_pinned_in_svc = true;
            }
        }
        let mut server = shared.server.lock().expect("server");
        let mut space = shared.space.lock().expect("space");
        let mut exit = shared.exit.lock().expect("exit");
        sync_watch(svc, ctx, tid, &space);
        {
            let invalidate = |s: u64, e: u64| invalidate_jit_range(shared, s, e);
            let mut env = SvcEnv {
                server: &mut server,
                kernel: &mut kernel,
                tid,
                space: &mut space,
                ctx,
                ipc_buffer,
                is_64bit: shared.is_64bit,
                exit: &mut exit,
                shmem: &shared.shmem,
                dynamic_code_ranges: &shared.dynamic_code_ranges,
                invalidate_jit: &invalidate,
                ipc_defer_sleep_ns: 0,
            };
            handle_svc(svc, &mut env);
            if env.ipc_defer_sleep_ns > 0 {
                raw_wait_timeout = i64::try_from(env.ipc_defer_sleep_ns).unwrap_or(i64::MAX);
            }
        }
        watch_singleton_handle(&space, svc, tid);
        is_terminal = exit.is_terminal();
        terminated_after_svc = kernel.thread(tid).is_none_or(|t| t.terminated);
        blocked_after_svc =
            !terminated_after_svc && kernel.thread(tid).is_some_and(|t| !t.is_runnable());
        schedule_timeout =
            blocked_after_svc && !shared.stop.load(Ordering::Acquire) && raw_wait_timeout > 0;
        if schedule_timeout {
            // Schedule while holding `kernel` (matching C# `KAddressArbiter`:
            // `ScheduleFutureInvocation` inside `CriticalSection`) so a concurrent
            // wake cannot race ahead of timer registration, carrying `wait_gen` so
            // a late timer firing can never time out a subsequent wait on `tid`.
            let wait_gen = kernel.current_wait_generation(tid);
            let ns = u64::try_from(raw_wait_timeout).unwrap_or(u64::MAX);
            shared.time_manager.schedule_future_invocation_gen(
                tid,
                wait_gen,
                Duration::from_nanos(ns),
            );
        }
        drop(exit);
        drop(space);
        drop(server);
        new_threads = if svc == ryujinx_kernel::kernel::svc::START_THREAD {
            collect_new_threads_locked(&kernel, shared)
        } else {
            Vec::new()
        };
        if svc == SVC_SEND_SYNC_REQUEST || svc == SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER {
            // Immediately deliver any `ServiceEvent::signal()` triggered by the
            // IPC service (e.g. `AudioRenderer::Start`, `nvdrv`, `vi`) before
            // releasing `kernel`, instead of waiting up to 1-5 ms for the
            // coordinator tick.
            let _ = kernel.reconcile_sync_waits();
            // On real Horizon OS, `svcSendSyncRequest` blocks the caller while the
            // remote sysmodule handles the IPC, allowing any lower-priority runnable
            // thread pinned to the same core to run during the IPC round-trip. When
            // a freshly-started worker thread shares this core and hasn't had its
            // first run yet (e.g. *Mario Tennis Fever* spawning a core-0 worker
            // reading stack args before `nn::ro::Initialize` IPCs), briefly yield
            // this core during the IPC so the worker can initialize safely.
            if !blocked_after_svc
                && !terminated_after_svc
                && !is_terminal
                && !user_preemption_disabled
                && raw_wait_timeout == 0
                && !shared.stop.load(Ordering::Acquire)
            {
                if let Some(other_tid) = kernel.other_runnable_on_same_core(tid) {
                    let other_never_blocked = shared
                        .thread_activity
                        .lock()
                        .expect("thread_activity")
                        .get(&other_tid)
                        .is_none_or(|a| !a.has_blocked_once.load(Ordering::Acquire));
                    if other_never_blocked {
                        kernel.sleep_thread_timed(tid);
                        blocked_after_svc = true;
                        schedule_timeout = true;
                        let wait_gen = kernel.current_wait_generation(tid);
                        shared.time_manager.schedule_future_invocation_gen(
                            tid,
                            wait_gen,
                            Duration::from_millis(5),
                        );
                    }
                }
            }
        }
        if blocked_after_svc || terminated_after_svc {
            if let Some(ref act) = my_activity {
                act.has_blocked_once.store(true, Ordering::Release);
            }
        }
        if !is_readonly_nonblocking_svc || newly_pinned_in_svc {
            reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
        }
        drop(kernel);
    }
    if is_terminal {
        shared.stop.store(true, Ordering::Release);
        shared.sched_notify.notify_all_core_slots();
    } else if newly_pinned_in_svc {
        shared.sched_notify.notify_all_core_slots();
    }
    for new_tid in new_threads {
        coord_wake.push_spawn(new_tid);
    }

    let did_block = !shared.stop.load(Ordering::Acquire) && blocked_after_svc;
    let deselected = my_activity
        .as_ref()
        .is_some_and(|act| act.sched_flags.load(Ordering::Acquire) != 0);
    // If a cooperative guest yield (`svcSleepThread(<= 0)`) kept this thread
    // selected (no sibling runnable on its core), still yield the host slice
    // briefly so polling loops waiting on host GPU/vsync stay polite.
    if svc == ryujinx_kernel::kernel::svc::SLEEP_THREAD && raw_wait_timeout <= 0 && !deselected {
        thread::yield_now();
    }

    let needs_core_reacquire = !shared.stop.load(Ordering::Acquire)
        && !terminated_after_svc
        && (blocked_after_svc || deselected || !is_readonly_nonblocking_svc);
    if needs_core_reacquire {
        if let Some(ref act) = my_activity {
            act.is_paused.store(true, Ordering::Release);
            let _ = acquire_selected_core_or_park(shared, tid, act);
            act.is_paused.store(false, Ordering::Release);
        }
    }
    if schedule_timeout {
        shared.time_manager.unschedule_future_invocation(tid);
    }
    // If the run stopped while this thread was blocked/parked in an SVC (e.g.
    // `--exec-cap-ms` or GUI stop), retire immediately without writing a bogus
    // wait result or returning to guest JIT code (which would observe an
    // unsatisfied condvar/sync predicate and dereference null during teardown).
    if shared.stop.load(Ordering::Acquire) {
        if let Some(ref act) = my_activity {
            release_held_core(&shared.sched_notify, tid, act);
        }
        ctx.stop_running();
        return;
    }
    if is_condvar_wait && did_block {
        let result = shared.kernel.lock().take_condvar_result(tid);
        ctx.set_x(0, u64::from(result));
        zero_a32_tail_regs(ctx, shared.is_64bit, 1);
    } else if is_arbiter_wait && did_block {
        let result = shared.kernel.lock().take_arbiter_result(tid);
        ctx.set_x(0, u64::from(result));
        zero_a32_tail_regs(ctx, shared.is_64bit, 1);
    } else if is_sync_wait && did_block {
        let (result, index) = shared.kernel.lock().take_sync_result(tid);
        ctx.set_x(0, u64::from(result));
        ctx.set_x(1, index);
        zero_a32_tail_regs(ctx, shared.is_64bit, 2);
    }

    let is_terminal_svc = svc == ryujinx_kernel::kernel::svc::EXIT_THREAD
        || svc == ryujinx_kernel::kernel::svc::EXIT_PROCESS;
    if is_terminal_svc
        || terminated_after_svc
        || ((did_block || deselected)
            && shared
                .kernel
                .lock()
                .thread(tid)
                .is_none_or(|t| t.terminated))
    {
        if let Some(ref act) = my_activity {
            release_held_core(&shared.sched_notify, tid, act);
        }
        ctx.stop_running();
    }
}

/// Handle `svcSetThreadActivity(W0 handle, W1 activity)` (SVC 0x32) with
/// cooperative host-thread pause/resume so Unity GC (`Boehm`/`IL2CPP`) can
/// safely stop worker threads and inspect their stack/registers via
/// `svcGetThreadContext3`.
fn handle_set_thread_activity_svc(ctx: &NativeContext, tid: ThreadId, shared: &ThreadedShared) {
    let raw_handle = u32::try_from(ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0);
    let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
    let pause = (ctx.get_x(1) & 0xFFFF_FFFF) != 0;

    let caller_act = shared
        .thread_activity
        .lock()
        .expect("thread_activity")
        .get(&tid)
        .cloned();
    if let Some(ref act) = caller_act {
        release_held_core(&shared.sched_notify, tid, act);
    }

    let target_act = {
        let mut kernel = shared.kernel.lock();
        let pid = kernel
            .thread(tid)
            .map_or(shared.pid, |t| t.owner_process_id);
        let target_tid = match kernel.set_thread_activity(pid, tid, handle, pause) {
            Ok(t) => t,
            Err(res) => {
                drop(kernel);
                let code = u32::from_ne_bytes(res.error_code().to_ne_bytes());
                ctx.set_x(0, u64::from(code));
                zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                if let Some(ref act) = caller_act {
                    if shared.stop.load(Ordering::Acquire)
                        || !wait_until_selected_or_stop(act, tid, ctx.get_x(30), ctx, shared)
                    {
                        release_held_core(&shared.sched_notify, tid, act);
                        ctx.stop_running();
                    }
                }
                return;
            }
        };
        let target_act = shared
            .thread_activity
            .lock()
            .expect("thread_activity")
            .get(&target_tid)
            .cloned();
        if let Some(ref act) = target_act {
            if pause {
                act.sched_flags
                    .fetch_or(SCHED_FLAG_ACTIVITY_PAUSE, Ordering::Release);
            } else {
                act.sched_flags
                    .fetch_and(!SCHED_FLAG_ACTIVITY_PAUSE, Ordering::Release);
            }
        }
        reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
        drop(kernel);
        target_act
    };

    if pause {
        if let Some(act) = target_act {
            let deadline = Instant::now() + Duration::from_millis(250);
            while !act.is_paused.load(Ordering::Acquire)
                && !shared.stop.load(Ordering::Acquire)
                && Instant::now() < deadline
            {
                thread::yield_now();
            }
        }
    }
    ctx.set_x(0, 0);
    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
    if let Some(ref act) = caller_act {
        if shared.stop.load(Ordering::Acquire)
            || !wait_until_selected_or_stop(act, tid, ctx.get_x(30), ctx, shared)
        {
            release_held_core(&shared.sched_notify, tid, act);
            ctx.stop_running();
        }
    }
}

/// Handle `svcGetThreadContext3(X0 address, W1 handle)` (SVC 0x33): write the
/// paused target thread's 0x320-byte `ThreadContext` struct to guest memory.
fn handle_get_thread_context3_svc(ctx: &NativeContext, tid: ThreadId, shared: &ThreadedShared) {
    let address = if shared.is_64bit {
        ctx.get_x(0)
    } else {
        ctx.get_x(0) & 0xFFFF_FFFF
    };
    let raw_handle = u32::try_from(ctx.get_x(1) & 0xFFFF_FFFF).unwrap_or(0);
    let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());

    let outcome = {
        let kernel = shared.kernel.lock();
        let pid = kernel
            .thread(tid)
            .map_or(shared.pid, |t| t.owner_process_id);
        kernel.validate_get_thread_context3(pid, tid, handle)
    };
    let target_tid = match outcome {
        Ok(t) => t,
        Err(res) => {
            let code = u32::from_ne_bytes(res.error_code().to_ne_bytes());
            ctx.set_x(0, u64::from(code));
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
            return;
        }
    };

    let bytes = shared
        .thread_activity
        .lock()
        .expect("thread_activity")
        .get(&target_tid)
        .map_or_else(
            || ThreadContextSnapshot::default().to_horizon_bytes(),
            |act| {
                act.snapshot
                    .lock()
                    .expect("activity snapshot")
                    .to_horizon_bytes()
            },
        );

    let mapped = {
        let mut space = shared.space.lock().expect("space");
        if space.is_mapped(address) && space.is_mapped(address.wrapping_add(bytes.len() as u64 - 1))
        {
            for (i, &b) in bytes.iter().enumerate() {
                space.write_u8(address.wrapping_add(i as u64), b);
            }
            true
        } else {
            false
        }
    };
    let code = if mapped {
        0u64
    } else {
        u64::from(u32::from_ne_bytes(
            ryujinx_horizon_common::kernel_result::INVALID_MEM_STATE
                .error_code()
                .to_ne_bytes(),
        ))
    };
    ctx.set_x(0, code);
    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
}

/// Parsed `RYUJINX_SYNC_WATCH` addresses (comma-separated hex guest VAs), parsed
/// once. Empty when the variable is unset -- the [`sync_watch`] fast path.
static SYNC_WATCH: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();

/// In-memory ring buffer for low-overhead `RYUJINX_SYNC_RING=1` capture alongside
/// `RYUJINX_SYNC_WATCH`, dumped on stop without perturbing lock timing with stderr I/O.
static SYNC_RING: std::sync::LazyLock<Mutex<std::collections::VecDeque<String>>> =
    std::sync::LazyLock::new(|| Mutex::new(std::collections::VecDeque::with_capacity(128)));

fn sync_ring_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_SYNC_RING").is_some())
}

fn dump_sync_ring(space: &HostMappedAddressSpace) {
    if !sync_ring_enabled() {
        return;
    }
    if let Some(addrs) = SYNC_WATCH.get() {
        for &a in addrs {
            let word = space.atomic_load_u32(a);
            eprintln!("[sync-ring] final mem[{a:#x}] = {word:#x?}");
        }
    }
    let ring = SYNC_RING.lock().expect("sync ring");
    for line in ring.iter() {
        eprintln!("{line}");
    }
}

/// Env-gated (`RYUJINX_SYNC_WATCH=<hex_va>[,<hex_va>...]`) trace of the guest
/// synchronisation SVCs touching a watched address: condition-variable
/// wait/signal (`svcWaitProcessWideKeyAtomic` / `svcSignalProcessWideKey`) and
/// address-arbiter wait/signal (`svcWaitForAddress` / `svcSignalToAddress`).
///
/// Runs before the kernel handles the SVC, so the argument registers are still
/// the guest's. A matching *signal* additionally dumps the frame-pointer call
/// chain -- naming the guest code path that delivers a wake other threads
/// depend on. The tool for a parked-forever thread: watch the condvar/arbiter
/// address from the thread dump, and the log shows every wait joined and every
/// signal delivered on it across the run (who signalled last, and from where).
/// Off (zero cost beyond one parsed env read) by default.
fn sync_watch(svc: u32, ctx: &NativeContext, tid: ThreadId, space: &HostMappedAddressSpace) {
    use ryujinx_kernel::kernel::svc;
    let addrs = SYNC_WATCH.get_or_init(|| {
        std::env::var("RYUJINX_SYNC_WATCH").map_or_else(
            |_| Vec::new(),
            |v| {
                v.split(',')
                    .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            },
        )
    });
    if addrs.is_empty() {
        return;
    }
    let timeout = |x: u64| i64::from_ne_bytes(x.to_ne_bytes());
    let (name, addr, detail) = match svc {
        svc::ARBITRATE_LOCK => (
            "mutex-lock",
            ctx.get_x(1),
            format!(
                "owner={:#x} req={:#x} word={:#x}",
                ctx.get_x(0),
                ctx.get_x(2),
                space.atomic_load_u32(ctx.get_x(1)).unwrap_or(0)
            ),
        ),
        svc::ARBITRATE_UNLOCK => (
            "mutex-unlock",
            ctx.get_x(0),
            format!(
                "word={:#x}",
                space.atomic_load_u32(ctx.get_x(0)).unwrap_or(0)
            ),
        ),
        // WaitProcessWideKeyAtomic(mutex, cond_var, tag, timeout) -- also
        // matched on the *mutex* address, so a watched lock word's traffic
        // (release-and-wait) is visible alongside its condvar's.
        svc::WAIT_PROCESS_WIDE_KEY_ATOMIC => (
            "condvar-wait",
            ctx.get_x(1),
            format!(
                "mutex={:#x} tag={:#x} timeout={} mword={:#x} cword={:#x}",
                ctx.get_x(0),
                ctx.get_x(2),
                timeout(ctx.get_x(3)),
                space.atomic_load_u32(ctx.get_x(0)).unwrap_or(0),
                space.atomic_load_u32(ctx.get_x(1)).unwrap_or(0)
            ),
        ),
        // SignalProcessWideKey(address, count).
        svc::SIGNAL_PROCESS_WIDE_KEY => (
            "condvar-signal",
            ctx.get_x(0),
            format!(
                "count={} cword={:#x}",
                timeout(ctx.get_x(1)),
                space.atomic_load_u32(ctx.get_x(0)).unwrap_or(0)
            ),
        ),
        // WaitForAddress(address, arbitration_type, value, timeout).
        svc::WAIT_FOR_ADDRESS => (
            "arbiter-wait",
            ctx.get_x(0),
            format!(
                "type={} value={:#x} timeout={}",
                ctx.get_x(1),
                ctx.get_x(2),
                timeout(ctx.get_x(3))
            ),
        ),
        // SignalToAddress(address, signal_type, value, count).
        svc::SIGNAL_TO_ADDRESS => (
            "arbiter-signal",
            ctx.get_x(0),
            format!(
                "type={} value={:#x} count={}",
                ctx.get_x(1),
                ctx.get_x(2),
                timeout(ctx.get_x(3))
            ),
        ),
        _ => return,
    };
    let matches_addr = |a: u64| {
        addrs
            .iter()
            .any(|&w| w == a || (w <= 0xFFF && (a & 0xFFF) == w))
    };
    let watched = matches_addr(addr)
        || (svc == svc::WAIT_PROCESS_WIDE_KEY_ATOMIC && matches_addr(ctx.get_x(0)));
    if !watched {
        return;
    }
    let line = format!(
        "[sync-watch] tid={tid} {name} addr={addr:#x} {detail} lr={:#x}",
        ctx.get_x(30)
    );
    if sync_ring_enabled() {
        let mut ring = SYNC_RING.lock().expect("sync ring");
        if ring.len() >= 128 {
            ring.pop_front();
        }
        ring.push_back(line);
        drop(ring);
        return;
    }
    eprintln!("{line}");
    if svc == svc::SIGNAL_PROCESS_WIDE_KEY || svc == svc::SIGNAL_TO_ADDRESS {
        dump_fp_call_chain(
            "[sync-watch]",
            space,
            space.native_memory_base(),
            ctx.get_x(29),
        );
    }
}

fn svc_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_SVC_TRACE").is_some())
}

/// Env-gated (`RYUJINX_SVC_TRACE`) trace of one guest SVC: thread, number, and the
/// first argument registers. A bring-up aid for following a stuck boot's syscalls;
/// off (zero cost) by default.
fn svc_trace(svc: u32, ctx: &NativeContext, tid: ThreadId) {
    if !svc_trace_enabled() {
        return;
    }
    eprintln!(
        "[svc] tid={tid} #{svc:#04x} x0={:#x} x1={:#x} x2={:#x} x3={:#x}",
        ctx.get_x(0),
        ctx.get_x(1),
        ctx.get_x(2),
        ctx.get_x(3),
    );
}

/// Env-gated (`RYUJINX_SVC_TRACE`) decode of a guest `svcBreak`'s abort info: the
/// reason, and the bytes at `info_addr` (the runtime points it at a small struct,
/// commonly a 4-byte `nn::Result` -- decoded as `module`/`description`). The
/// single most useful clue for *why* a boot aborts; off (zero cost) by default.
fn trace_guest_break(reason: u64, info_addr: u64, size: u64, space: &HostMappedAddressSpace) {
    use std::fmt::Write as _;
    let terminating = reason & BREAK_NOTIFICATION_FLAG == 0;
    if !terminating && !svc_trace_enabled() {
        return;
    }
    let count = size.min(64);
    // A break may carry no info block (`svcBreak(reason, 0, ...)`); reading an
    // unmapped address would fault the host-side tracer.
    let bytes: Vec<u8> = (0..count)
        .filter(|i| space.is_mapped(info_addr + i))
        .map(|i| space.read_u8(info_addr + i))
        .collect();
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in &bytes {
        let _ = write!(hex, "{byte:02x}");
    }
    if let (true, Some(first4)) = (terminating, bytes.get(0..4)) {
        let raw = u32::from_le_bytes(first4.try_into().expect("4 bytes"));
        eprintln!(
            "[break] reason={reason:#x} size={size} info=[{hex}] result={raw:#x} (module={}, description={})",
            raw & 0x1FF,
            (raw >> 9) & 0x1FFF,
        );
    } else {
        eprintln!("[break] reason={reason:#x} size={size} info=[{hex}]");
    }
}

/// Env-gated (`RYUJINX_SVC_TRACE`) call chain at a terminating guest `svcBreak`:
/// the abort site (`X30`/LR) then the AAPCS64 frame-pointer chain (`X29` -> saved
/// `{FP, LR}`), so the higher-level guest code that triggered the panic is visible
/// (the SDK abort machinery is the inner frames; its callers name the failing
/// check). Same checked walk as the cap dump's call-chain unwind.
/// Dump (checked) the register/frame context of an `svcSendSyncRequest` to a
/// handle the HLE service host does not route -- so a `SessionClosed` abort can
/// be traced to the SDK proxy object whose session that handle is. Walks each
/// register that looks like a guest pointer one level deep (a proxy's first word
/// is its vtable, naming the class), then the AAPCS64 frame-pointer chain with
/// thunk-resolved call targets. Gated by the caller on `RYUJINX_SVC_TRACE`.
/// Watch an SDK singleton's session-handle field (`RYUJINX_WATCH_HANDLE_AT=
/// <global_hex>:<offset_hex>`): read `[global]` -> singleton pointer, then the
/// 32-bit field at `singleton + offset`, and log -- once -- the SVC after which
/// it first becomes non-zero. Localises which service interaction established the
/// session whose handle a later `svcSendSyncRequest` finds unrouted.
fn watch_singleton_handle(space: &HostMappedAddressSpace, svc: u32, tid: ThreadId) {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};
    static LAST: AtomicU32 = AtomicU32::new(0);
    static SPEC: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    let Some((global, offset)) = *SPEC.get_or_init(|| {
        let spec = std::env::var_os("RYUJINX_WATCH_HANDLE_AT")?;
        let spec = spec.to_string_lossy();
        let (g, o) = spec.split_once(':')?;
        let global = u64::from_str_radix(g.trim().trim_start_matches("0x"), 16).ok()?;
        let offset = u64::from_str_radix(o.trim().trim_start_matches("0x"), 16).ok()?;
        Some((global, offset))
    }) else {
        return;
    };
    if !space.is_mapped(global) {
        return;
    }
    let singleton = space.read_u64(global) & 0xFF_FFFF_FFFF;
    if singleton < 0x1000 || !space.is_mapped(singleton + offset) {
        return;
    }
    let value = space.read_u32(singleton + offset);
    if value != 0 && LAST.swap(value, Ordering::Relaxed) != value {
        eprintln!(
            "[watch] singleton {singleton:#x} field +{offset:#x} = {value:#x} after svc #{svc:#04x} (tid={tid})"
        );
    }
}

/// One-shot disassembly of the block entered at `*want` (`RYUJINX_DISASM_PC`):
/// when `pc` first matches, dump the entry registers and the block's
/// instructions, then clear `*want` so it fires only once. Used to inspect the
/// guest function that faults immediately after (no host fault handler needed).
/// `RYUJINX_TRAP_PC` one-shot: dump the full integer register file, a window of the
/// current stack frame (indexed off X29), and the ring of recent main-thread block
/// leaders. Localises which case of a large switch/variant dispatch branched to a
/// shared cold (throw/abort) block, and the discriminant value it carried.
fn dump_trap_pc(
    pc: u64,
    ctx: &NativeContext,
    shared: &ThreadedShared,
    recent: &[u64; 32],
    count: usize,
) {
    use std::fmt::Write as _;
    eprintln!("[trap-pc] entering {pc:#x} lr={:#x}", ctx.get_x(30));
    {
        use std::fmt::Write as _;
        let mut s = String::new();
        for i in 0..31usize {
            let _ = write!(s, " x{i}={:#x}", ctx.get_x(i));
        }
        eprintln!("[trap-pc] regs:{s}");
    }
    // Recent block leaders (oldest..newest), the control-flow path into this block.
    {
        use std::fmt::Write as _;
        let n = recent.len();
        let start = count.saturating_sub(n);
        let mut s = String::new();
        for k in start..count {
            let _ = write!(s, " {:#x}", recent[k % n]);
        }
        eprintln!("[trap-pc] recent blocks:{s}");
    }
    let space = shared.space.lock().expect("space");
    let rd = |a: u64| {
        if space.is_mapped(a) {
            space.read_u64(a)
        } else {
            u64::MAX
        }
    };
    let rw = |a: u64| {
        if space.is_mapped(a) {
            u64::from(space.read_u32(a))
        } else {
            u64::MAX
        }
    };
    // 0x90c77b0's frame: X29 = entry_sp - 0x50, and it then does `sub sp,#0x230`,
    // so the local base SP = X29 - 0x230. Dump the locals as SP-relative words.
    let sp = ctx.get_x(29).wrapping_sub(0x230);
    eprintln!("[trap-pc] sp(=x29-0x230)={sp:#x}");
    for w in (0..0x230u64).step_by(16) {
        let a = sp + w;
        if space.is_mapped(a) {
            eprintln!(
                "[trap-pc] [sp+{w:#05x}] u32={:#010x} {:#010x} {:#010x} {:#010x}",
                rw(a),
                rw(a + 4),
                rw(a + 8),
                rw(a + 12)
            );
        }
    }
    // Source singleton (X22) it copies the variant from, the aggregate it builds
    // (X19), and X20/X21 targets -- 0x40 bytes each.
    for (label, base) in [
        ("x22src", ctx.get_x(22)),
        ("x19agg", ctx.get_x(19)),
        ("x20", ctx.get_x(20)),
        ("x21", ctx.get_x(21)),
    ] {
        if space.is_mapped(base) {
            let mut s = String::new();
            for k in (0..0x40u64).step_by(8) {
                let _ = write!(s, " +{k:#x}={:#x}", rd(base + k));
            }
            eprintln!("[trap-pc] {label}={base:#x}:{s}");
        }
    }
    drop(space);
}

fn maybe_disasm_block(
    want: &mut Option<u64>,
    pc: u64,
    ctx: &NativeContext,
    shared: &ThreadedShared,
) {
    if *want != Some(pc) {
        return;
    }
    *want = None;
    eprintln!(
        "[disasm-pc] entering {pc:#x} x0={:#x} x1={:#x} x8={:#x} lr={:#x}",
        ctx.get_x(0),
        ctx.get_x(1),
        ctx.get_x(8),
        ctx.get_x(30)
    );
    let space = shared.space.lock().expect("space");
    let memory_base = space.native_memory_base();
    // Dump a few words at each argument register that looks like a guest pointer
    // (one level), so the object/struct a block operates on -- and any NULL field
    // it is about to dereference -- is visible.
    for i in [0usize, 1, 2, 8, 19, 20] {
        let p = ctx.get_x(i);
        if (0x1000..0x80_0000_0000).contains(&p) && space.is_mapped(p) {
            let mut s = String::new();
            for w in 0..6u64 {
                use std::fmt::Write as _;
                if space.is_mapped(p + w * 8) {
                    let _ = write!(s, " +{:#x}={:#x}", w * 8, space.read_u64(p + w * 8));
                }
            }
            eprintln!("[disasm-pc] x{i}={p:#x}:{s}");
        }
    }
    // Scalar FP argument registers (`v0..v7`), each as its raw low-64 bits plus the
    // single (`s`) and double (`d`) float it decodes to -- so a block that consumes
    // a float argument (e.g. a number formatter looping forever on Inf/NaN) shows
    // exactly which value it was handed.
    {
        use std::fmt::Write as _;
        let mut s = String::new();
        for i in 0..8usize {
            let lo = ctx.get_v(i).get_u64_e0();
            let bits32 = u32::try_from(lo & 0xFFFF_FFFF).unwrap_or(0);
            let _ = write!(
                s,
                " v{i}={lo:#018x}(s={} d={})",
                f32::from_bits(bits32),
                f64::from_bits(lo)
            );
        }
        eprintln!("[disasm-pc]{s}");
    }
    // Frame-pointer (X29) call chain, thunk-resolved -- names the callers that
    // led to this block (e.g. the subsystem doing a virtual call on a NULL this).
    eprintln!("[disasm-pc] call chain:");
    dump_fp_call_chain("[disasm-pc]", &space, memory_base, ctx.get_x(29));
    // Optional table dump (`RYUJINX_DUMP_TABLE=<ptr_global_hex>:<stride_hex>:<count>`):
    // read the array base from `[ptr_global]`, then the first word of each
    // `count` entry -- to see which slots of a manager table are populated.
    if let Some(spec) = std::env::var_os("RYUJINX_DUMP_TABLE") {
        let parts: Vec<u64> = spec
            .to_string_lossy()
            .split(':')
            .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
            .collect();
        if let [ptr_global, stride, count] = parts[..] {
            if space.is_mapped(ptr_global) {
                let base = space.read_u64(ptr_global);
                eprintln!("[table] base=[{ptr_global:#x}]={base:#x} stride={stride:#x}");
                for i in 0..count {
                    let entry = base + i * stride;
                    let w = if space.is_mapped(entry) {
                        format!("{:#018x}", space.read_u64(entry))
                    } else {
                        "<unmapped>".to_owned()
                    };
                    eprintln!("[table]   arr[{i}] @ {entry:#x} = {w}");
                }
            }
        }
    }
    dump_stuck_disasm(memory_base, &[(format!("block {pc:#x}"), pc)], &|a| {
        space.is_mapped(a)
    });
    dump_disasm_at_targets(memory_base, &|a| space.is_mapped(a));
    drop(space);
}

fn dump_unrouted_request(ctx: &NativeContext, space: &HostMappedAddressSpace, handle: u32) {
    let memory_base = space.native_memory_base();
    eprintln!("[unrouted] svcSendSyncRequest(handle={handle:#x}) -> 0xF601; registers:");
    let dump_words = |label: &str, base: u64| {
        for w in 0..8u64 {
            let a = base + w * 8;
            if !space.is_mapped(a) {
                break;
            }
            let v = space.read_u64(a);
            // Flag a word whose low 32 bits equal the unrouted handle.
            let mark = if v & 0xFFFF_FFFF == u64::from(handle) {
                "  <== handle"
            } else {
                ""
            };
            eprintln!("[unrouted]   {label}+{:#x}: {v:#018x}{mark}", w * 8);
        }
    };
    for i in 0..31usize {
        let v = ctx.get_x(i);
        if (0x1000..0x80_0000_0000).contains(&v) && space.is_mapped(v) {
            let d = space.read_u64(v);
            eprintln!("[unrouted]   x{i}={v:#x} (*={d:#x})");
            // Follow SDK-data (0xc.......) and heap (0x11........) pointers one
            // level: a proxy's first word is its vtable, and the session handle
            // is stored a few words in.
            let is_heap = (0x10_0000_0000..0x80_0000_0000).contains(&v);
            if (0x0c00_0000..0x0e00_0000).contains(&v) || is_heap {
                dump_words(&format!("x{i}"), v);
                if (0x10_0000_0000..0x80_0000_0000).contains(&d) {
                    dump_words(&format!("[x{i}]"), d);
                }
            }
        }
    }
    eprintln!("[unrouted] call chain:");
    dump_fp_call_chain("[unrouted]", space, memory_base, ctx.get_x(29));
    // Optional: disassemble specific guest addresses (comma-separated hex) at the
    // unrouted send -- a bring-up aid for tracing the SDK routine that built the
    // stale session handle. Thunk targets resolve to their imports.
    dump_disasm_at_targets(memory_base, &|a| space.is_mapped(a));
}

/// Env-gated (`RYUJINX_TERMINATE_CHAIN`) dump of the guest frame-pointer call
/// chain when a `svcSendSyncRequest` carries `IApplicationFunctions::SetTerminateResult`
/// (CMIF command 22) -- the IPC a game makes to register the result it is about to
/// terminate with. The chain names the game function that *chose* that result (and,
/// disassembled with `RYUJINX_BREAK_DISASM`-style windows, the deeper `init()`
/// callee that produced it), which a terminating `svcBreak`'s own call chain does
/// not (it shows only the abort machinery run after the result was set).
fn maybe_dump_terminate_chain(
    ctx: &NativeContext,
    space: &HostMappedAddressSpace,
    ipc_buffer: u64,
) {
    /// `IApplicationFunctions::SetTerminateResult` command id.
    const SET_TERMINATE_RESULT: u32 = 22;
    let watch_cmd: Option<u32> = std::env::var("RYUJINX_IPC_BT_CMD")
        .ok()
        .and_then(|v| v.parse().ok());
    if std::env::var_os("RYUJINX_TERMINATE_CHAIN").is_none() && watch_cmd.is_none() {
        return;
    }
    let mut request = vec![0u8; 0x100];
    for (i, byte) in request.iter_mut().enumerate() {
        *byte = space.read_u8(ipc_buffer + i as u64);
    }
    let Ok(message) = ryujinx_horizon::sf::hipc::HipcMessage::parse(&request) else {
        return;
    };
    let (object, command) = cmif_in_command(&message.raw_data);
    let matches_terminate =
        std::env::var_os("RYUJINX_TERMINATE_CHAIN").is_some() && command == SET_TERMINATE_RESULT;
    let matches_watch = watch_cmd == Some(command) && object.is_none();
    if !matches_terminate && !matches_watch {
        return;
    }
    eprintln!(
        "[ipc-chain] cmd={command} (obj={object:?}) call chain (lr={:#x}):",
        ctx.get_x(30)
    );
    dump_fp_call_chain(
        "[ipc-chain]",
        space,
        space.native_memory_base(),
        ctx.get_x(29),
    );
    if let Ok(vas) = std::env::var("RYUJINX_IPC_DUMP_VA") {
        for tok in vas.split(',') {
            if let Ok(va) = u64::from_str_radix(tok.trim().trim_start_matches("0x"), 16) {
                let words: Vec<String> = (0..8)
                    .map(|i| {
                        let lo = u64::from(space.read_u32(va + i * 8));
                        let hi = u64::from(space.read_u32(va + i * 8 + 4));
                        format!("{:#018x}", lo | (hi << 32))
                    })
                    .collect();
                eprintln!("[ipc-dump] {va:#x}: {}", words.join(" "));
            }
        }
    }
}

fn trace_guest_break_chain(ctx: &NativeContext, space: &HostMappedAddressSpace) {
    // The boundary frame whose caller is in the game image (the "main" module,
    // < ~0xc00_0000) but whose import is in the SDK (>= that) is where the game
    // invoked the SDK routine that ran down to the abort. Disassemble that caller
    // and the SDK entry (RYUJINX_BREAK_DISASM) to localise the failing check.
    //
    // Gated on RYUJINX_BREAK_DISASM as well as RYUJINX_SVC_TRACE: the dump runs
    // once, at the break, so the cheap flag lets timing-sensitive aborts be
    // diagnosed without the per-SVC tracing overhead perturbing the schedule.
    const SDK_BOUNDARY: u64 = 0x0c00_0000;
    if std::env::var_os("RYUJINX_SVC_TRACE").is_none()
        && std::env::var_os("RYUJINX_BREAK_DISASM").is_none()
    {
        return;
    }
    let memory_base = space.native_memory_base();
    eprintln!("[break] abort site lr={:#x} call chain:", ctx.get_x(30));
    let mut fp = ctx.get_x(29);
    let mut boundary: Vec<(String, u64)> = Vec::new();
    // Every game-region (non-SDK) call site in the chain, so RYUJINX_BREAK_DISASM
    // shows the game's own decision code (e.g. the `SetTerminateResult` caller),
    // not just the deepest game->SDK boundary frame.
    let mut game_frames: Vec<(String, u64)> = Vec::new();
    for _ in 0..16 {
        if fp < 0x1000 || !space.is_mapped(fp) || !space.is_mapped(fp + 8) {
            break;
        }
        let next_fp = space.read_u64(fp);
        let ret = space.read_u64(fp + 8);
        if ret < 0x1000 {
            break;
        }
        let call_site = ret.wrapping_sub(4);
        let target = space
            .is_mapped(call_site)
            .then(|| branch_target(call_site, space.read_u32(call_site)))
            .flatten();
        // Name the call target, resolving a PLT/veneer thunk to its import so the
        // SDK function the game called (which led to the abort) is identifiable.
        let import =
            target.and_then(|t| resolve_plt_thunk(memory_base, t, &|a| space.is_mapped(a)));
        let note = target.map_or_else(String::new, |t| {
            import.map_or_else(
                || format!(" (call -> {t:#x})"),
                |i| format!(" (call -> {t:#x} -> import {i:#x})"),
            )
        });
        eprintln!("[break]   ret={ret:#x}{note}");
        if call_site < SDK_BOUNDARY {
            game_frames.push((format!("game frame ret={ret:#x}"), call_site));
        }
        if boundary.is_empty() {
            if let Some(i) = import {
                if call_site < SDK_BOUNDARY && i >= SDK_BOUNDARY {
                    boundary.push((format!("game caller ret={ret:#x}"), call_site));
                    boundary.push((format!("SDK import {i:#x}"), i));
                }
            }
        }
        if next_fp <= fp {
            break;
        }
        fp = next_fp;
    }
    if std::env::var_os("RYUJINX_BREAK_DISASM").is_some() {
        let mut targets = vec![(format!("abort site lr={:#x}", ctx.get_x(30)), ctx.get_x(30))];
        targets.extend(game_frames);
        targets.extend(boundary);
        dump_stuck_disasm(memory_base, &targets, &|a| space.is_mapped(a));
        dump_disasm_at_targets(memory_base, &|a| space.is_mapped(a));
        // Scan the crashing thread's active stack window for formatted UTF-16LE
        // diagnostic messages (e.g. UE5 `FMsg::Logf` / `FDebug::AssertFailed`).
        let sp = ctx.get_x(31) & !1;
        if sp >= 0x1000 && space.is_mapped(sp) {
            let mut cur = String::new();
            let mut cur_start = 0u64;
            let mut off = 0u64;
            let mut printed = 0usize;
            while off < 0x8000 && printed < 12 {
                let a = sp.wrapping_add(off);
                if !space.is_mapped(a) || !space.is_mapped(a + 1) {
                    if cur.len() >= 20 {
                        eprintln!("[break-u16] @{cur_start:#x}: {cur}");
                        printed += 1;
                    }
                    cur.clear();
                    off += 2;
                    continue;
                }
                let ch = u16::from_le_bytes([space.read_u8(a), space.read_u8(a + 1)]);
                if matches!(ch, 0x20..=0x7e | 0x0a | 0x0d | 0x09) {
                    if cur.is_empty() {
                        cur_start = a;
                    }
                    if let Ok(b) = u8::try_from(ch) {
                        cur.push(char::from(b));
                    }
                } else {
                    if cur.len() >= 20 {
                        eprintln!("[break-u16] @{cur_start:#x}: {cur}");
                        printed += 1;
                    }
                    cur.clear();
                }
                off += 2;
            }
            if cur.len() >= 20 && printed < 12 {
                eprintln!("[break-u16] @{cur_start:#x}: {cur}");
            }
        }
    }
}

/// Collect any newly-runnable, not-yet-spawned guest threads under an already-held
/// `kernel` lock so the caller can forward them to the coordinator without a second
/// lock acquisition.
fn collect_new_threads_locked(kernel: &KernelContext, shared: &ThreadedShared) -> Vec<ThreadId> {
    let tids = kernel
        .process(shared.pid)
        .map(|p| p.thread_ids.clone())
        .unwrap_or_default();
    let mut spawned = shared.spawned.lock().expect("spawned");
    tids.into_iter()
        .filter(|t| {
            kernel
                .thread(*t)
                .is_some_and(ryujinx_kernel::threading::KThread::is_runnable)
                && spawned.insert(*t)
        })
        .collect()
}

/// One coordinator tick's host-side service work (the analogue of the C#
/// frontend's `AppHost.UpdateFrame` loop): run service tick hooks (input
/// polling into the HID block, live clock updates), reconcile host-side service
/// events, and update only live (non-static) shared-memory mappings directly
/// through their `MAP_SHARED` read-write `memfd` host aliases — zero `mprotect`
/// toggling and zero static font re-copying.
fn tick_services(shared: &ThreadedShared, run_service_hooks: bool, rotate_preemption: bool) {
    // Lock order: kernel -> server.
    let mut kernel = shared.kernel.lock();
    if run_service_hooks {
        shared.server.lock().expect("server").tick();
    }
    // Perform 10ms Horizon round-robin preemption rotation (prio 59 on cores
    // 0..2, prio 63 on core 3), deliver host-side service-event signals (vsync,
    // audio renderer, style-set updates) to parked `svcWaitSynchronization`
    // threads within ~1 ms, and reconcile 4-core scheduler selection.
    if rotate_preemption {
        kernel.rotate_preemption_queues();
    }
    let _ = kernel.reconcile_sync_waits();
    reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
    drop(kernel);

    if run_service_hooks {
        let mut mappings = shared.shmem.lock().expect("shmem");
        for mapping in mappings.iter_mut() {
            mapping.memory.copy_into(mapping.alias.as_mut_slice());
        }
    }
}

/// If `tid` currently holds a virtual core (`held_core < 4`) and has Horizon
/// user-mode preemption disabled (`TLS[0x100] UserDisableCount != 0`), pin it
/// to `held_core`, set `TLS[0x102] UserInterruptFlag = 1`, and reconcile the
/// scheduler so it retains its core until `svcSynchronizePreemptionState`
/// (`SVC 0x36`). Mirrors C# `KProcess.InterruptHandler` (`KProcess.cs:803-827`).
#[cold]
fn try_pin_held_core_if_preemption_disabled(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
    held_core: u8,
) -> bool {
    if usize::from(held_core) >= MAX_GUEST_CORES
        || read_user_disable_count(
            shared.memory_base,
            shared.addr_space_size,
            activity.ipc_buffer,
        ) == 0
    {
        return false;
    }
    let pinned = {
        let mut kernel = shared.kernel.lock();
        if kernel.try_pin_thread(shared.pid, usize::from(held_core), tid) {
            write_user_interrupt_flag(
                shared.memory_base,
                shared.addr_space_size,
                activity.ipc_buffer,
                1,
            );
            reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
            true
        } else {
            false
        }
    };
    if pinned {
        shared.sched_notify.notify_all_core_slots();
    }
    pinned
}

/// Park this host thread until the 4-core Horizon scheduler selects `tid` (and
/// it is not activity-paused), and claim exclusive execution ownership of its
/// assigned virtual core via [`CoreSlot`]. Returns `false` if the run stopped
/// or `tid` was terminated.
fn acquire_selected_core_or_park(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
) -> bool {
    loop {
        if shared.stop.load(Ordering::Acquire) {
            release_held_core(&shared.sched_notify, tid, activity);
            return false;
        }
        // Clear pending migration notification before reading `selected_cores`
        // so any subsequent migration re-arms `SCHED_FLAG_MIGRATE`.
        let flags = activity
            .sched_flags
            .fetch_and(!SCHED_FLAG_MIGRATE, Ordering::AcqRel)
            & !SCHED_FLAG_MIGRATE;
        let selected_core = if flags == 0 {
            shared.sched_notify.selected_core_of(tid)
        } else {
            None
        };
        let cur_held = activity.held_core.load(Ordering::Relaxed);
        let Some(core) = selected_core else {
            if (flags & SCHED_FLAG_ACTIVITY_PAUSE) == 0
                && try_pin_held_core_if_preemption_disabled(shared, tid, activity, cur_held)
            {
                continue;
            }
            release_held_core(&shared.sched_notify, tid, activity);
            if (flags & SCHED_FLAG_ACTIVITY_PAUSE) == 0
                && shared
                    .kernel
                    .lock()
                    .thread(tid)
                    .is_none_or(|t| t.terminated)
            {
                return false;
            }
            thread::park();
            continue;
        };
        if usize::from(cur_held) == core {
            if shared.sched_notify.selected_cores[core].load(Ordering::Acquire) == tid {
                return true;
            }
            continue;
        }
        if usize::from(cur_held) < MAX_GUEST_CORES {
            if (flags & SCHED_FLAG_ACTIVITY_PAUSE) == 0
                && try_pin_held_core_if_preemption_disabled(shared, tid, activity, cur_held)
            {
                continue;
            }
            release_held_core(&shared.sched_notify, tid, activity);
        }
        let slot = &shared.sched_notify.core_slots[core];
        let mut owner = slot.owner.lock().expect("core_slot");
        while owner.is_some()
            && *owner != Some(tid)
            && !shared.stop.load(Ordering::Acquire)
            && (activity.sched_flags.load(Ordering::Acquire) & !SCHED_FLAG_MIGRATE) == 0
            && shared.sched_notify.selected_cores[core].load(Ordering::Acquire) == tid
        {
            let (guard, _) = slot
                .cvar
                .wait_timeout(owner, Duration::from_millis(1))
                .expect("core_slot cvar");
            owner = guard;
        }
        if shared.stop.load(Ordering::Acquire) {
            drop(owner);
            return false;
        }
        if (activity.sched_flags.load(Ordering::Acquire) & !SCHED_FLAG_MIGRATE) != 0
            || shared.sched_notify.selected_cores[core].load(Ordering::Acquire) != tid
        {
            drop(owner);
            continue;
        }
        *owner = Some(tid);
        drop(owner);
        #[allow(clippy::cast_possible_truncation)]
        activity.held_core.store(core as u8, Ordering::Release);
        return true;
    }
}

/// Build the start info for a dynamically-created guest thread `tid`: read its
/// entry/argument/stack from the kernel, allocate + map its TLS page, seed its
/// mutex tag, and form the entry register state (the NSO thread-entry ABI).
fn build_worker_start(
    shared: &ThreadedShared,
    pid: u64,
    tid: ThreadId,
    next_tls: &mut u64,
    tls_region_end: u64,
) -> Option<ThreadStart> {
    let (entry, arg, stack, tag, tls) = {
        let mut kernel = shared.kernel.lock();
        let (entry, arg, stack) = {
            let kt = kernel.thread(tid)?;
            (kt.entrypoint, kt.argument, kt.stack_top)
        };
        let tls = kernel.find_free_tls_page(pid, *next_tls, TLS_PAGES, tls_region_end)?;
        kernel
            .map_process_region(
                pid,
                tls,
                TLS_PAGES,
                MemoryState::THREAD_LOCAL,
                KMemoryPermission::READ_AND_WRITE,
            )
            .ok()?;
        *next_tls = tls + TLS_PAGES * PAGE_SIZE;
        let tag_handle = kernel.generate_thread_handle(pid, tid).unwrap_or(0);
        let tag = u32::from_ne_bytes(tag_handle.to_ne_bytes());
        drop(kernel);
        shared
            .worker_resources
            .lock()
            .expect("worker_resources")
            .insert(tid, (tls, tag_handle));
        (entry, arg, stack, tag, tls)
    };
    if shared.is_64bit {
        shared
            .space
            .lock()
            .expect("space")
            .write_u32(tls + TLS_THREAD_TAG_OFFSET, tag);
    }
    let (entry_pc, is_thumb, registers) = if shared.is_64bit {
        (
            entry,
            false,
            vec![
                (0, arg),
                (18, pointer_guard(shared.title_id)),
                (31, stack),
                (30, return_sentinel(true)),
            ],
        )
    } else {
        (
            entry & !1,
            (entry & 1) != 0,
            vec![
                (0, arg & 0xFFFF_FFFF),
                (13, stack & 0xFFFF_FFFF),
                (14, return_sentinel(false)),
            ],
        )
    };
    Some(ThreadStart {
        tid,
        entry: entry_pc,
        is_thumb,
        ipc_buffer: tls,
        tpidr_ro: tls,
        registers,
        is_main: false,
    })
}

#[cfg(test)]
mod tests {
    use super::{ExitReason, SysmoduleExecutor};
    use crate::loader::ProgramImage;
    use armeilleure::memory::MemoryManager;
    use ryujinx_horizon::sf::cmif::{self, CmifOutHeader};
    use ryujinx_horizon::sf::hipc::HipcMessage;
    use ryujinx_horizon::sf::server::{FnService, SM_HANDLE, ServerManager, service_name};
    use ryujinx_horizon::sf::service::{ServiceContext, ServiceReply};
    use ryujinx_kernel::memory::PAGE_SIZE;
    use ryujinx_libhac::nso::Nso;

    /// Echo service: command 1 returns its `u32` input + 100.
    fn echo(ctx: &ServiceContext) -> ServiceReply {
        if ctx.command_id == 1 {
            let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
            ServiceReply::ok((x + 100).to_le_bytes().to_vec())
        } else {
            ServiceReply::err(0xF601)
        }
    }

    fn hipc_request(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    /// Build a minimal uncompressed NSO whose `.text` is `code_words`.
    fn build_nso(code_words: &[u32]) -> Vec<u8> {
        let mut text = Vec::new();
        for w in code_words {
            text.extend_from_slice(&w.to_le_bytes());
        }
        let header_size = 0x100usize;
        let mut buf = vec![0u8; header_size];
        buf[0..4].copy_from_slice(b"NSO0");
        let put = |b: &mut [u8], o: usize, v: usize| {
            b[o..o + 4].copy_from_slice(&u32::try_from(v).unwrap().to_le_bytes());
        };
        put(&mut buf, 0x10, header_size); // text file offset
        put(&mut buf, 0x14, 0); // text mem offset
        put(&mut buf, 0x18, text.len()); // text size
        put(&mut buf, 0x20, header_size + text.len());
        put(&mut buf, 0x24, 0x1000); // rodata mem offset
        put(&mut buf, 0x28, 0);
        put(&mut buf, 0x30, header_size + text.len());
        put(&mut buf, 0x34, 0x2000); // data mem offset
        put(&mut buf, 0x38, 0);
        put(&mut buf, 0x3C, 0x1000); // bss
        put(&mut buf, 0x60, text.len());
        buf.extend_from_slice(&text);
        buf
    }

    /// The loader seeds each thread's mutex tag in its TLS (`TLS+0x110`), as the
    /// Switch kernel does. Without it the tag is 0, matches a free mutex's owner
    /// field, and the first uncontended `__cxa_guard_acquire` mis-detects
    /// recursive ownership and aborts (qlaunch's GPU pixel-format static init).
    #[test]
    fn main_thread_tls_carries_its_mutex_tag() {
        const CODE: [u32; 1] = [0xD65F_03C0]; // RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let handle = u32::try_from(exec.context().get_x(1) & 0xFFFF_FFFF).unwrap();
        assert_ne!(handle, 0, "main thread handle (X1) is non-zero");
        let tag = exec
            .space()
            .read_u32(exec.ipc_buffer() + super::TLS_THREAD_TAG_OFFSET);
        assert_eq!(
            tag, handle,
            "TLS+0x110 holds the thread's mutex tag (= its handle)"
        );
    }

    /// Full boot/exec chain: a loaded NSO's guest code executes on the JIT,
    /// issues `svcSendSyncRequest` into a registered service via `sm`, gets the
    /// reply in its IPC buffer, then `svcExitProcess`.
    #[test]
    fn loaded_guest_calls_service_and_exits() {
        // x0 already holds the echo session handle (set below); the loader sets
        // SP/LR. Code: SVC #0x21 (SendSyncRequest), SVC #0x07 (ExitProcess), RET.
        const CODE: [u32; 3] = [0xD400_0421, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let mut exec = SysmoduleExecutor::load(&image);

        // Register the echo service and resolve its handle through sm.
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let get = hipc_request(1, &service_name("echo").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        let echo_handle = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];

        // Marshal the request into the guest IPC buffer; X0 = session handle.
        let request = hipc_request(1, &7u32.to_le_bytes());
        let ipc = exec.ipc_buffer();
        for (i, &b) in request.iter().enumerate() {
            exec.space_mut().write_u8(ipc + i as u64, b);
        }
        exec.context().set_x(0, u64::from(echo_handle));

        let (reason, space) = exec.run_threaded(server);
        assert_eq!(
            reason,
            ExitReason::ProcessExited(0),
            "guest svcExitProcess(0)"
        );

        // The service's reply is in the guest IPC buffer -- read it from the shared
        // address space the run returns.
        let space = space.lock().expect("space");
        let mut reply = vec![0u8; 0x100];
        for (i, byte) in reply.iter_mut().enumerate() {
            *byte = space.read_u8(ipc + i as u64);
        }
        drop(space);
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        let value = u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap());
        assert_eq!(value, 107, "echo(7) = 107 via guest svcSendSyncRequest");
    }

    /// The **threaded** executor runs a returning guest to the sentinel and reports
    /// [`ExitReason::Returned`] -- the host-thread dispatcher loop's clean exit.
    #[test]
    fn threaded_guest_that_returns_stops_cleanly() {
        const CODE: [u32; 1] = [0xD65F_03C0]; // RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::Returned
        );
    }

    /// The **threaded** executor services a foundational SVC through the real kernel
    /// (the same `handle_svc` path the cooperative executor uses, now under shared
    /// locks on a host thread): `svcGetSystemTick` (-> 1) then
    /// `svcExitProcess(that)`.
    #[test]
    fn threaded_foundational_svc_is_serviced_by_the_real_kernel() {
        const CODE: [u32; 3] = [0xD400_03C1, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        assert!(
            matches!(exec.run_threaded(ServerManager::new()).0, ExitReason::ProcessExited(t) if t > 0),
            "GetSystemTick returned a non-zero 19.2 MHz tick and ExitProcess forwarded it",
        );
    }

    /// The **threaded** executor runs the two-thread program on real host threads:
    /// the main thread creates + starts a worker, then busy-waits forever; the
    /// worker -- running *concurrently* on its own host thread, not via cooperative
    /// preemption -- calls `svcExitProcess(0x42)`, which stops the run. This is the
    /// case the single-threaded cooperative executor can only handle via a
    /// round-robin time-slice; here it is true host-thread concurrency.
    #[test]
    fn threaded_executor_runs_a_second_thread_concurrently() {
        const CODE: [u32; 15] = [
            0xD280_0681, // MOVZ X1, #0x34
            0xF2A1_0001, // MOVK X1, #0x0800, LSL#16   ; entry = 0x0800_0034
            0xD285_E003, // MOVZ X3, #0x2F00
            0xF2A1_0003, // MOVK X3, #0x0800, LSL#16    ; stack = 0x0800_2F00
            0xD280_0002, // MOVZ X2, #0                 ; argument
            0xD280_0404, // MOVZ X4, #0x20              ; priority
            0xD280_0005, // MOVZ X5, #0                 ; core 0
            0xD400_0101, // SVC #0x08 (CreateThread) -> X1 = handle
            0xAA01_03E0, // MOV X0, X1
            0xD400_0121, // SVC #0x09 (StartThread)
            0xD280_0609, // MOVZ X9, #0x30
            0xF2A1_0009, // MOVK X9, #0x0800, LSL#16    ; X9 = 0x0800_0030
            0xD61F_0120, // BR X9                       ; busy-wait
            0xD280_0840, // MOVZ X0, #0x42              ; [worker] exit code
            0xD400_00E1, // SVC #0x07 (ExitProcess(0x42))
        ];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::ProcessExited(0x42),
            "the worker ran concurrently on its own host thread and exited the process",
        );
    }

    /// The threaded executor honours a condition-variable wait *timeout*: a guest
    /// that waits with a finite timeout and no signaller is woken by the
    /// `KTimeManager` with a `TimedOut` result, which it passes to `svcExitProcess`
    /// -- proving the brick-2 timeout mechanism wired into the real executor.
    #[test]
    fn threaded_condvar_wait_times_out() {
        // SVC #0x1C (WaitProcessWideKeyAtomic) -> X0 = result; SVC #0x07
        // (ExitProcess(X0)); RET.
        const CODE: [u32; 3] = [0xD400_0381, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);

        // The mutex/condvar words live in the (mapped, read-write) TLS page, clear
        // of the IPC buffer [tls, tls+0x100) and the mutex tag at tls+0x110.
        let tls = exec.ipc_buffer();
        exec.context().set_x(0, tls + 0x300); // mutex address
        exec.context().set_x(1, tls + 0x308); // condvar address
        exec.context().set_x(2, 0x2000_0001); // mutex tag
        exec.context().set_x(3, 30_000_000); // 30 ms timeout, with no signaller

        match exec.run_threaded(ServerManager::new()).0 {
            ExitReason::ProcessExited(code) => assert_ne!(
                code, 0,
                "the wait timed out (TimedOut, not Success) and exited with that result",
            ),
            other => panic!("expected ProcessExited(TimedOut), got {other:?}"),
        }
    }

    /// An SVC neither the executor nor the kernel models stops the run with
    /// [`ExitReason::SvcError`] instead of being silently faked: the guest issues
    /// SVC 0x41 (`AcceptSession`, a later-subsystem SVC the kernel reports
    /// `NotImplemented`, and which the executor does not intercept -- unlike,
    /// e.g., 0x1F `ConnectToNamedPort`, which reads a guest name pointer).
    #[test]
    fn unsupported_svc_stops_the_run_honestly() {
        // SVC #0x41: 0xD400_0001 | (0x41 << 5) = 0xD400_0821
        const CODE: [u32; 2] = [0xD400_0821, 0xD65F_03C0]; // SVC 0x41 ; RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        match exec.run_threaded(server).0 {
            ExitReason::SvcError(svc, _) => assert_eq!(svc, 0x41, "the unmodelled SVC is reported"),
            other => panic!("expected an SvcError exit, got {other:?}"),
        }
    }

    /// A terminating `svcBreak` (the notification flag clear) stops the run with
    /// [`ExitReason::Break`] carrying the reason -- a guest assertion/panic aborts
    /// the process instead of executing past the break into a runaway spin.
    #[test]
    fn terminating_break_stops_the_run() {
        // x0 = break reason (set below). SVC #0x26 (Break):
        //   0xD400_0001 | (0x26 << 5) = 0xD400_04C1 ; then RET (terminates the block).
        const CODE: [u32; 2] = [0xD400_04C1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        // Reason 0 (Panic), notification flag clear -> the break terminates.
        exec.context().set_x(0, 0);
        assert_eq!(exec.run_threaded(server).0, ExitReason::Break(0));
    }

    /// A notification-only `svcBreak` (the high flag set) does not terminate: it is
    /// acknowledged and execution continues, as on hardware where it only signals a
    /// debugger. Here the guest falls through to its `RET`.
    #[test]
    fn notification_break_continues() {
        const CODE: [u32; 2] = [0xD400_04C1, 0xD65F_03C0]; // SVC 0x26 ; RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        // Notification flag set -> the break is a no-op and the guest returns.
        exec.context().set_x(0, super::BREAK_NOTIFICATION_FLAG);
        assert_eq!(exec.run_threaded(server).0, ExitReason::Returned);
    }

    /// A guest connects to the `sm` port itself via `svcConnectToNamedPort("sm:")`
    /// -- the first thing a real process does -- and receives the sm port handle in
    /// X1 (no host-side handle pre-seeding).
    #[test]
    fn guest_connects_to_the_sm_named_port() {
        use ryujinx_horizon::sf::server::SM_HANDLE;
        // SVC #0x1F (ConnectToNamedPort) ; MOV X0,X1 (the returned handle) ;
        // SVC #0x07 (ExitProcess(X0)) ; RET -- so the resolved sm port handle becomes
        // the exit code (the host-thread run cannot inspect the per-thread context
        // afterwards, as that thread's context is gone).
        const CODE: [u32; 4] = [0xD400_03E1, 0xAA01_03E0, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let mut exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        // Place the port name "sm:" in guest memory; X1 points at it.
        let name_addr = exec.ipc_buffer();
        for (i, &b) in b"sm:\0".iter().enumerate() {
            exec.space_mut().write_u8(name_addr + i as u64, b);
        }
        exec.context().set_x(1, name_addr);

        // The port resolves and X1 holds the sm port handle, which the guest moves to
        // X0 and exits with.
        assert_eq!(
            exec.run_threaded(server).0,
            ExitReason::ProcessExited(u64::from(SM_HANDLE)),
            "the sm port handle is returned to the guest",
        );
    }

    /// Connecting to a port that does not exist returns the kernel `NotFound`
    /// result to the guest (not a fake handle).
    #[test]
    fn guest_connects_to_unknown_named_port_is_not_found() {
        // SVC #0x1F (ConnectToNamedPort) ; SVC #0x07 (ExitProcess) ; RET
        const CODE: [u32; 3] = [0xD400_03E1, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let mut exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        let name_addr = exec.ipc_buffer();
        for (i, &b) in b"bad:\0".iter().enumerate() {
            exec.space_mut().write_u8(name_addr + i as u64, b);
        }
        exec.context().set_x(1, name_addr);

        // The failure result lands in X0, which ExitProcess reports as its code.
        assert_eq!(
            exec.run_threaded(server).0,
            ExitReason::ProcessExited(u64::from(super::NAMED_PORT_NOT_FOUND))
        );
    }

    /// `svcSetHeapSize` through the executor maps real pages: the kernel's process
    /// page table is bound to the JIT's backing store, so the heap the guest is
    /// granted is actually backed and readable in the address space the JIT uses.
    #[test]
    fn heap_size_svc_maps_real_pages_through_the_executor() {
        // x1 = requested heap size (set below). SVC #0x01 (SetHeapSize):
        //   0xD400_0001 | (0x01 << 5) = 0xD400_0021 ; then ExitProcess ; RET
        //   (the RET terminates the block for translation).
        const CODE: [u32; 3] = [0xD400_0021, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let server = ServerManager::new();

        // Request a one-page heap; X1 carries the size, X0 the (success) result on
        // return, so ExitProcess reports code 0.
        exec.context().set_x(1, PAGE_SIZE);
        let (reason, space) = exec.run_threaded(server);
        assert_eq!(reason, ExitReason::ProcessExited(0));

        // The kernel mapped the page into the shared backing; the address space the
        // run returns can read/write it (a write round-trips through the real page).
        let mut space = space.lock().expect("space");
        let heap_base = space.guest_base();
        space.write_u64(heap_base, 0xFEED_FACE_C0DE_1234);
        let roundtrip = space.read_u64(heap_base);
        drop(space);
        assert_eq!(roundtrip, 0xFEED_FACE_C0DE_1234);
    }

    /// `load` lays the program out as a real process: the image is mapped into the
    /// code region (clear of the heap), the entry register state matches what the
    /// Switch kernel hands a started process, and the code/stack/TLS pages are
    /// actually backed and readable in the JIT's address space.
    #[test]
    fn load_sets_up_proper_process_address_space_and_entry_abi() {
        use ryujinx_kernel::memory::PROGRAM_CODE_BASE;

        const CODE: [u32; 1] = [0xD65F_03C0]; // RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);

        // The image is mapped in the code region, not over the heap.
        assert_eq!(
            exec.image_base(),
            PROGRAM_CODE_BASE,
            "image loads at the code region"
        );
        assert_eq!(
            exec.entry(),
            PROGRAM_CODE_BASE,
            "entry is the code-region base"
        );
        let layout = *exec.space().page_table().layout();
        assert!(
            exec.image_base() < layout.heap_region_start,
            "code is below the heap region"
        );

        // The image bytes are backed and readable (the RET word round-trips).
        assert_eq!(
            exec.space().read_u32(exec.entry()),
            CODE[0],
            "code is mapped and readable"
        );

        // Entry ABI: X0 = 0 (no args), X1 = a real main-thread handle (nonzero),
        // X18 = an odd pointer guard, SP is 16-byte aligned in the stack region,
        // and TPIDRRO_EL0 points at the TLS page (== the IPC buffer base).
        let ctx = exec.context();
        assert_eq!(ctx.get_x(0), 0, "X0 = argsPtr (none)");
        assert_ne!(ctx.get_x(1), 0, "X1 = main thread handle");
        assert_eq!(ctx.get_x(18) & 1, 1, "X18 pointer guard is odd");
        let sp = ctx.get_x(31);
        assert_eq!(sp & 0xF, 0, "SP is 16-byte aligned");
        assert!(
            sp > layout.stack_region_start && sp <= layout.stack_region_end,
            "SP is inside the stack region"
        );
        let tls = u64::from_ne_bytes(ctx.get_tpidr_ro_el0().to_ne_bytes());
        assert_eq!(
            tls,
            exec.ipc_buffer(),
            "TPIDRRO_EL0 = TLS = IPC buffer base"
        );
        assert!(
            tls >= layout.tls_io_region_start && tls < layout.tls_io_region_end,
            "TLS is inside the TLS/IO region"
        );

        // The stack and TLS pages are backed (writes round-trip through real pages).
        let mut exec = exec;
        exec.space_mut().write_u64(sp - 8, 0x1122_3344_5566_7788);
        assert_eq!(
            exec.space().read_u64(sp - 8),
            0x1122_3344_5566_7788,
            "stack is mapped"
        );
        assert_eq!(exec.space().read_u64(tls), 0, "TLS page starts zeroed");
    }

    /// The regions are mapped *through the kernel process's* page table, so
    /// `svcQueryMemory` reports the real layout: querying the code/stack/TLS
    /// addresses returns the right memory state rather than `Unmapped`.
    #[test]
    fn kernel_process_page_table_reflects_the_program_layout() {
        use ryujinx_kernel::memory::MemoryState;

        const CODE: [u32; 1] = [0xD65F_03C0]; // RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);

        // The sysmodule is the first (and only) process the executor creates.
        let process = exec.kernel().process(1).expect("kernel process exists");
        let layout = *process.page_table.layout();
        let state_at = |addr: u64| process.page_table.query_memory(addr).state.index();

        // The image maps per NSO segment: .text (offset 0) is CodeStatic, while
        // .data/.bss (mem offset 0x2000 in `build_nso`) is CodeMutable so the
        // runtime can svcMapMemory-alias its own data pages.
        assert_eq!(
            state_at(layout.code_region_start),
            MemoryState::CODE_STATIC.index(),
            ".text"
        );
        assert_eq!(
            state_at(layout.code_region_start + 0x2000),
            MemoryState::CODE_MUTABLE.index(),
            ".data/.bss",
        );
        assert_eq!(
            state_at(layout.stack_region_start),
            MemoryState::STACK.index(),
            "stack region"
        );
        assert_eq!(
            state_at(layout.tls_io_region_start),
            MemoryState::THREAD_LOCAL.index(),
            "TLS region"
        );
    }

    #[test]
    fn nso_segment_state_maps_data_as_code_mutable() {
        use super::segment_state;
        use crate::loader::SegmentKind;
        use ryujinx_kernel::memory::MemoryState;

        assert_eq!(segment_state(SegmentKind::Text), MemoryState::CODE_STATIC);
        assert_eq!(segment_state(SegmentKind::Rodata), MemoryState::CODE_STATIC);
        assert_eq!(segment_state(SegmentKind::Data), MemoryState::CODE_MUTABLE);
    }

    /// 32-bit (`AArch32`) process execution: verifies 32-bit address-space layout
    /// (`Addr32Bit`), non-overlapping stack/TLS, ARM32 `SVC` ABI (`svcGetSystemTick`
    /// -> `(R0, R1)`, `svcExitProcess(R0)`), and ARM32 `BX LR` returning cleanly to
    /// the non-zero 32-bit `RETURN_SENTINEL_32`.
    #[test]
    fn aarch32_guest_executes_svc_and_returns_cleanly() {
        // ARM32:
        //   0x00: SVC #0x1E (GetSystemTick -> R0=tick_lo, R1=tick_hi)
        //   0x04: ADD R0, R0, #0x40
        //   0x08: SVC #0x07 (ExitProcess(R0))
        //   0x0C: BX LR
        const ARM32_SVC_CODE: [u32; 4] = [
            0xEF00_001E, // SVC #0x1E
            0xE280_0040, // ADD R0, R0, #0x40
            0xEF00_0007, // SVC #0x07
            0xE12F_FF1E, // BX LR
        ];
        const ARM32_RET_CODE: [u32; 1] = [0xE12F_FF1E]; // BX LR
        let nso = Nso::read(&build_nso(&ARM32_SVC_CODE)).expect("nso");
        let mut image = ProgramImage::from_nso(&nso, 0);
        image.is_64bit = false;
        image.address_space_type = 0; // Addr32Bit
        image.title_id = 0x0100_1520_0002_2000;
        let exec = SysmoduleExecutor::load(&image);
        assert_eq!(
            exec.image_base(),
            0x0020_0000,
            "32-bit code starts at 0x200000"
        );
        assert!(
            exec.context().get_x(13) > exec.image_base(),
            "R13 stack placed past image"
        );
        assert!(
            matches!(exec.run_threaded(ServerManager::new()).0, ExitReason::ProcessExited(t) if t > 0x40),
            "ARM32 GetSystemTick (>0) + 0x40 -> ExitProcess(>0x40)",
        );

        // ARM32 return-to-sentinel: BX LR stops cleanly with ExitReason::Returned.
        let nso = Nso::read(&build_nso(&ARM32_RET_CODE)).expect("nso");
        let mut image = ProgramImage::from_nso(&nso, 0);
        image.is_64bit = false;
        image.address_space_type = 0;
        let exec = SysmoduleExecutor::load(&image);
        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::Returned,
            "ARM32 BX LR reaches non-zero RETURN_SENTINEL_32 cleanly",
        );
    }

    /// 32-bit Thumb entry (`entry | 1`) + `TFlag` + Thumb `SVC` + `BX LR`.
    #[test]
    fn thumb_guest_executes_svc_and_exits() {
        // Thumb-16 packed into two 32-bit words:
        //   0x00: MOVS R0, #0x2A   (0x202A)
        //   0x02: SVC #0x07        (0xDF07)
        //   0x04: BX LR            (0x4770)
        //   0x06: NOP              (0xBF00)
        const THUMB_CODE: [u32; 2] = [0xDF07_202A, 0xBF00_4770];
        let nso = Nso::read(&build_nso(&THUMB_CODE)).expect("nso");
        let mut image = ProgramImage::from_nso(&nso, 0);
        image.is_64bit = false;
        image.address_space_type = 0;
        image.entry |= 1; // Thumb entry bit
        let exec = SysmoduleExecutor::load(&image);
        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::ProcessExited(0x2A),
            "Thumb entry executes MOVS + SVC ExitProcess(0x2A)",
        );
    }

    /// Regression test for Fix #46: `FastJitTable::invalidate_range` clears only
    /// entries within `[start, end)` while leaving surrounding static blocks intact.
    #[test]
    fn fast_jit_table_invalidate_range_clears_only_target_window() {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" fn dummy_fn(_ctx: *mut u8) -> u64 {
            0
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" fn dummy_fn(_ctx: *mut u8) -> u64 {
            0
        }
        let table = super::FastJitTable::new(0x0800_0000, 0x0800_1000).expect("alloc fast table");
        let f: armeilleure::translation::GuestFunction = dummy_fn;
        table.insert(0x0800_0000, f, false);
        table.insert(0x0800_0100, f, true);
        table.insert(0x0800_01FC, f, false);
        table.insert(0x0800_0200, f, true);

        table.invalidate_range(0x0800_0100, 0x0800_0200);

        assert!(table.get(0x0800_0000).is_some(), "before range preserved");
        assert!(table.get(0x0800_0100).is_none(), "start of range cleared");
        assert!(table.get(0x0800_01FC).is_none(), "end-4 of range cleared");
        assert!(table.get(0x0800_0200).is_some(), "exclusive end preserved");
    }

    #[test]
    fn corrupted_pptc_cache_is_quarantined_and_recovered() {
        let dir = std::env::temp_dir().join(format!("ryujinx_pptc_corrupt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pptc = dir.join("pptc.bin");

        // Write a syntactically valid RYUPPTC4 header with a tampered checksum.
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(super::PPTC_MAGIC);
        corrupt.extend_from_slice(&0x1111_2222_u64.to_le_bytes());
        corrupt.extend_from_slice(&0x3333_4444_u64.to_le_bytes());
        corrupt.extend_from_slice(&1u32.to_le_bytes());
        corrupt.extend_from_slice(&0xDEAD_BEEF_CAFE_BABE_u64.to_le_bytes());
        std::fs::write(&pptc, &corrupt).unwrap();

        let translator = armeilleure::translation::Translator::new();
        let l2: super::JitL2Cache =
            std::sync::Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        let loaded = super::load_pptc_native_cache(
            &pptc,
            0x1111_2222,
            0x3333_4444,
            0x0800_0000,
            0x0900_0000,
            &translator,
            &l2,
            None,
        );
        assert_eq!(loaded, 0, "corrupted PPTC must load 0 entries");
        assert!(!pptc.exists(), "corrupted pptc.bin must be moved aside");
        assert!(
            pptc.with_extension("bin.corrupt.bak").exists(),
            "corrupted pptc.bin must be quarantined to .corrupt.bak"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pptc_save_merges_existing_entries_without_shrinking() {
        let dir = std::env::temp_dir().join(format!("ryujinx_pptc_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pptc = dir.join("pptc_deadbeef.bin");

        let translator = armeilleure::translation::Translator::new();
        let read_ret = |_pc: u64| Some(0xD65F_03C0u32); // AArch64 RET
        let fn_alpha_opt = translator
            .translate_function(0x0800_0000, true, read_ret)
            .expect("translate alpha Tier-1");
        let fn_beta_fast = translator
            .translate_function(0x0800_0100, false, read_ret)
            .expect("translate beta Tier-0");

        // Session 1 saves {alpha (Tier-1), beta (Tier-0)}.
        let l2_s1: super::JitL2Cache =
            std::sync::Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        {
            let mut g = l2_s1.write().unwrap();
            g.insert((0x0800_0000, false), std::sync::Arc::new(fn_alpha_opt));
            g.insert((0x0800_0100, false), std::sync::Arc::new(fn_beta_fast));
        }
        super::save_pptc_native_cache(
            &pptc,
            0xABCD_1234,
            0x5678_9ABC,
            0x0800_0000,
            0x0900_0000,
            &l2_s1,
        );

        // Session 2 only compiles alpha (Tier-0) and new gamma (Tier-0) — beta is absent.
        let fn_alpha_fast = translator
            .translate_function(0x0800_0000, false, read_ret)
            .expect("translate alpha Tier-0");
        let fn_gamma_fast = translator
            .translate_function(0x0800_0200, false, read_ret)
            .expect("translate gamma Tier-0");
        let l2_s2: super::JitL2Cache =
            std::sync::Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        {
            let mut g = l2_s2.write().unwrap();
            g.insert((0x0800_0000, false), std::sync::Arc::new(fn_alpha_fast));
            g.insert((0x0800_0200, false), std::sync::Arc::new(fn_gamma_fast));
        }
        super::save_pptc_native_cache(
            &pptc,
            0xABCD_1234,
            0x5678_9ABC,
            0x0800_0000,
            0x0900_0000,
            &l2_s2,
        );

        // Reloading must yield all 3 functions {A, B, C}, with A preserving Tier-1!
        let l2_reloaded: super::JitL2Cache =
            std::sync::Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
        let loaded = super::load_pptc_native_cache(
            &pptc,
            0xABCD_1234,
            0x5678_9ABC,
            0x0800_0000,
            0x0900_0000,
            &translator,
            &l2_reloaded,
            None,
        );
        assert_eq!(loaded, 3, "merged PPTC must keep A, B, and C");
        let g = l2_reloaded.read().unwrap();
        assert!(
            g.get(&(0x0800_0000, false)).unwrap().high_cq(),
            "existing Tier-1 entry must not be downgraded to Tier-0"
        );
        assert!(g.contains_key(&(0x0800_0100, false)), "B preserved");
        assert!(g.contains_key(&(0x0800_0200, false)), "C added");
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
