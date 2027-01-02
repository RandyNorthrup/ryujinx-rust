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

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize,
    Ordering,
};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use armeilleure::instructions::{
    clear_break_handler, clear_cache_invalidation_handler, clear_jit_resolve_handler,
    clear_supervisor_call_handler, clear_synchronization_handler, clear_undefined_handler,
    set_break_handler, set_cache_invalidation_handler, set_jit_resolve_handler,
    set_supervisor_call_handler, set_synchronization_handler, set_undefined_handler,
};
use armeilleure::memory::MemoryManager;
use armeilleure::state::{NativeContext, PState};
use armeilleure::translation::{GuestFunction, TranslateError, TranslatedFunction, Translator};
use parking_lot::{Condvar as PlCondvar, Mutex as KernelMutex, RwLock as PlRwLock};
use ryujinx_common::performance_counter::PerformanceCounter;
use ryujinx_cpu::{HostMappedAddressSpace, HostSharedMemoryView, NativeGuestContext};
use ryujinx_horizon::sf::event::ServiceEvent;
use ryujinx_horizon::sf::memory::{PublishCursor, ServiceMemory};
use ryujinx_horizon::sf::server::{ServerManager, TickHooks};
use ryujinx_kernel::kernel::{
    GuestContext, KernelContext, ProcessMemoryHandle, SchedulerYieldHints,
};
use ryujinx_kernel::memory::{
    KMemoryPermission, MemoryState, PAGE_SIZE, program_address_space_layout_32,
    program_address_space_layout_64_deprecated_with_dram, program_address_space_layout_switch2,
    program_address_space_layout_with_dram,
};
use ryujinx_kernel::process::KProcessCapabilities;
use ryujinx_kernel::threading::address_arbiter::{ARBITER_BUCKETS, try_signal_idle_condvar};
use ryujinx_kernel::threading::sync_shards::{ArbiterWaitRequest, ShardParkOutcome, ShardParkSlot};
use ryujinx_kernel::threading::{
    CondVarWaitRequest, KThread, KTimeManager, KernelSyncHooks, SyncTable, ThreadId,
    ThreadSchedState, WaitResultSlot,
};

use crate::ipc_bridge::{
    DynamicCodeRanges, SVC_CONNECT_TO_NAMED_PORT, SVC_SEND_SYNC_REQUEST, SendSyncRequestOutcome,
    cmif_in_command, dispatch_connect_to_named_port, dispatch_send_sync_request_ex,
    dispatch_send_sync_request_threaded,
};
use crate::loader::{ProgramImage, SegmentKind};
use crate::storage_timing::{self, StorageTiming};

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
    /// Optional one-shot callback invoked as soon as emulation stops (before
    /// joining guest host threads), so host subsystems such as the GPU executor
    /// can begin shutdown and unblock threads stuck inside host-side sync waits.
    on_stop: Option<Arc<dyn Fn() + Send + Sync>>,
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
    external_jit_invalidator: Arc<Mutex<JitInvalidatorSlot>>,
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
        ryujinx_graphics_gpu::gpu_context::set_guest_dram_gib(u64::from(effective_dram_gib));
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
        kernel.set_physical_page_free_hook(&space.decommit_physical_callback());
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
            on_stop: None,
            pause: Arc::new(AtomicBool::new(false)),
            image_fingerprint,
            pptc_cache_path: None,
            external_jit_invalidator: Arc::new(Mutex::new(JitInvalidatorSlot::Pending(Vec::new()))),
        }
    }

    /// Configure the on-disk Persistent Translation Cache (`pptc.bin`) file
    /// path; the cache itself is a `pptc_<image>.bin` next to it. When set, native
    /// code compiled in prior sessions is loaded on boot, and new code is saved
    /// atomically by background checkpoints and on exit.
    pub fn set_pptc_cache_path(&mut self, path: Option<std::path::PathBuf>) {
        self.pptc_cache_path = path;
    }

    /// Shared cooperative stop flag for halting all guest threads cleanly from
    /// outside [`run_threaded`](Self::run_threaded) (e.g. window close or timeout).
    #[must_use]
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Registers an optional one-shot callback invoked when emulation stops
    /// (e.g. `svcBreak`, `svcExitProcess`, or external stop) strictly before
    /// [`run_threaded`](Self::run_threaded) joins guest host threads, allowing
    /// host subsystems such as the GPU executor to abort pending waits cleanly.
    pub fn set_on_stop(&mut self, callback: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.on_stop = callback;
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
    /// Ranges patched before the run starts are evicted once it does.
    #[must_use]
    pub fn jit_invalidator_handle(&self) -> crate::cheats::CodeInvalidationCallback {
        let slot = Arc::clone(&self.external_jit_invalidator);
        Arc::new(move |start, end| {
            if let Ok(mut guard) = slot.lock() {
                match &mut *guard {
                    JitInvalidatorSlot::Pending(ranges) => ranges.push((start, end)),
                    JitInvalidatorSlot::Live(invalidate) => invalidate(start, end),
                    JitInvalidatorSlot::Closed => {}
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

/// Where [`SysmoduleExecutor::jit_invalidator_handle`] delivers patched ranges.
enum JitInvalidatorSlot {
    /// No run yet: remember the ranges, as the on-disk cache may be read before
    /// or after they were patched.
    Pending(Vec<(u64, u64)>),
    /// Guest threads are running.
    Live(crate::cheats::CodeInvalidationCallback),
    /// The run is over.
    Closed,
}

/// The live environment one supervisor call is serviced against: the service
/// host, the kernel and the servicing thread, the guest register file + address
/// space, the IPC message-buffer address, and the run's exit state.
struct SvcEnv<'a> {
    server: &'a ServerManager,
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
    /// The reply to substitute if the wait a blocking IPC command requested
    /// times out.
    ipc_timeout_fixup: Option<IpcTimeoutFixup>,
    /// Released service objects from `svcCloseHandle` whose `Drop` impls may
    /// join worker threads; dropped strictly after `kernel`, `space`, and
    /// `exit` locks are released.
    deferred_drop: Option<Box<dyn std::any::Any + Send>>,
}

/// The guest writes that turn an already-written IPC reply into its "timed out"
/// variant (see `SendSyncRequestOutcome::defer_timeout_writes`).
struct IpcTimeoutFixup {
    /// The event the wait was for. It belongs to this wait alone and is never
    /// cleared, so its latch tells how the wait ended.
    awaited: ServiceEvent,
    writes: Vec<(u64, Vec<u8>)>,
}

impl IpcTimeoutFixup {
    /// Takes the fixup out of `outcome`, if the command's reply needs one.
    fn take_from(outcome: &mut SendSyncRequestOutcome) -> Option<Self> {
        let writes = std::mem::take(&mut outcome.defer_timeout_writes);
        let awaited = outcome.defer_wait_event.clone()?;
        (!writes.is_empty()).then_some(Self { awaited, writes })
    }

    /// Rewrites the reply unless the awaited event signaled. Must run after the
    /// guest thread's wait ended and before it resumes.
    fn apply(self, memory: &ryujinx_cpu::GuestMemoryView) {
        if !self.awaited.is_signaled() {
            for (address, bytes) in &self.writes {
                memory.write(*address, bytes);
            }
        }
    }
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
    /// What `alias` already holds, so a refresh rewrites only what changed.
    cursor: PublishCursor,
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
            let mut outcome = dispatch_send_sync_request_ex(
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
            env.ipc_timeout_fixup = IpcTimeoutFixup::take_from(&mut outcome);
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
            let (closed_session, mut released) = env.server.take_session_handle_for_close(handle);
            let closed_kernel = if closed_session {
                false
            } else {
                env.kernel
                    .close_handle(pid, i32::from_ne_bytes(handle.to_ne_bytes()))
            };
            if !closed_session && !closed_kernel {
                released = env.server.take_event_or_memory(handle);
            }
            let known_hle = closed_session || closed_kernel || released.is_some();
            env.deferred_drop = released;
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
            cursor: PublishCursor::default(),
        }))
    }
}

/// Direct-mapped per-thread L1 JIT cache size (power of two; 16,384 slots ~ 384 KiB).
const L1_CACHE_SLOTS: usize = 16_384;
const L1_CACHE_MASK: usize = L1_CACHE_SLOTS - 1;
/// Sentinel empty key in [`L1CacheEntry`].
const L1_EMPTY_KEY: u64 = u64::MAX;
/// Number of executions of a Tier-0 function within a single 5 s epoch before
/// requesting background Tier-1 optimizing recompilation (`opt_level = "speed"`
/// + full SSA register promotion) on roomy hosts (`host_threads > 8`).
const TIER1_PROMOTE_HITS: u32 = 96;
/// Like [`TIER1_PROMOTE_HITS`], in steady state on constrained hosts
/// (`host_threads <= 8 && !cold_start`): a function must reach `>= 256` calls
/// within a single 5 s epoch (`~51 calls/sec`) to earn Tier-1 compilation.
const TIER1_CONSTRAINED_PROMOTE_HITS: u32 = 256;
/// Like [`TIER1_PROMOTE_HITS`], during a cold start on roomy hosts (`> 8` threads).
const TIER1_COLD_PROMOTE_HITS: u32 = 32;
/// Like [`TIER1_CONSTRAINED_PROMOTE_HITS`], during a cold start on constrained
/// hosts (`<= 8` threads): `>= 128` calls within a single 5 s epoch (`25.6 calls/sec`).
const TIER1_CONSTRAINED_COLD_PROMOTE_HITS: u32 = 128;
/// Duration of one Tier-0 hit-rate epoch (`5 s`, wrapped mod 8 in top 3 bits
/// of [`FastJitTable::hits`]).
const TIER1_HIT_EPOCH_NS: u64 = 5_000_000_000;
/// Initial warm-session Tier-1 compile burst (`4.0 s`) on constrained hosts
/// (`host_threads <= 8 && !is_cold_start()`), refilling continuously at
/// `1 / TIER1_WARM_CONSTRAINED_REFILL_DIV` (20% of one idle-priority worker)
/// so newly reached gameplay areas are never stranded permanently in Tier-0.
const TIER1_WARM_CONSTRAINED_BUDGET_NS: u64 = 4_000_000_000;
/// Steady refill divisor (`5` => `200 ms/s` of lowest-priority background
/// Tier-1 compile time per wall second after exiting cold start).
const TIER1_WARM_CONSTRAINED_REFILL_DIV: u64 = 5;
/// Bit shift of the 3-bit epoch inside each `AtomicU16` hit counter.
const TIER1_HIT_EPOCH_SHIFT: u32 = 13;
/// Mask for the 3-bit wrapping epoch (`0..8`, 40 s full cycle).
const TIER1_HIT_EPOCH_MASK: u16 = 0x7;
/// Bit 12 marks a slot as already queued/handled in `tier1_queued` during the
/// current epoch while letting bits `0..12` continue counting live hits for
/// true hottest-first Tier-1 queue ranking.
const TIER1_HIT_QUEUED_BIT: u16 = 0x1000;
/// Mask for the 12-bit per-epoch call count (`0..=4095`).
const TIER1_HIT_COUNT_MASK: u16 = 0x0FFF;
/// Sentinel return value (`4095`) when `TIER1_HIT_QUEUED_BIT` is set in the
/// current epoch, preventing repeat `tier1_queued` mutex locks on hot paths.
const TIER1_EPOCH_QUEUED_COUNT: u16 = TIER1_HIT_COUNT_MASK;
/// Past the threshold, how often a function still running Tier-0 code looks for
/// its finished upgrade and repeats its promotion request (`hits & mask == 0`,
/// every 64 hits).
const TIER1_REFRESH_MASK: u32 = 0x3F;
/// Hit count after which promotion is no longer requested within an epoch
/// (`4094`, leaving `4095` as the saturated / already-queued sentinel).
const TIER1_REQUEST_LIMIT: u32 = 0x0FFE;
/// Global 4-bit Tier-0 hit-rate epoch advancing every 10 s (`0..16` wrapping),
/// read lock-free on the JIT dispatch hot path and refreshed from coordinator,
/// checkpoint, and periodic guest block ticks.
static TIER0_HIT_EPOCH: AtomicU16 = AtomicU16::new(0);

#[inline]
fn current_tier0_hit_epoch() -> u16 {
    TIER0_HIT_EPOCH.load(Ordering::Relaxed)
}

fn refresh_tier0_hit_epoch() {
    #[allow(clippy::cast_possible_truncation)]
    let epoch =
        ((monotonic_elapsed_ns() / TIER1_HIT_EPOCH_NS) & u64::from(TIER1_HIT_EPOCH_MASK)) as u16;
    TIER0_HIT_EPOCH.store(epoch, Ordering::Relaxed);
}
/// Hosts with at most this many hardware threads have none left for background
/// compiles while a game runs: six guest cores and the GPU thread need them all.
const TIER1_CONSTRAINED_HOST_THREADS: usize = 8;
/// Pending Tier-1 requests that count as a burst (boot, archive parsing, level
/// loads) rather than the trickle of steady gameplay.
const TIER1_DEEP_BACKLOG: usize = 32;
/// How long after a warm boot a burst may still be compiled at full speed on
/// constrained hosts: long enough for what the last session did not cache of the
/// boot and first load, over before gameplay.
const TIER1_WARM_BOOT_GRACE: Duration = Duration::from_secs(30);
/// Longest a cold start lasts, however long the queue remains. Without a limit, a
/// session that never becomes due for a checkpoint would never leave it.
const TIER1_COLD_START_MAX: Duration = Duration::from_secs(120);
/// Tier-1 functions in a PPTC cache that prove by themselves that an earlier
/// session got through promoting the hot code. The share of Tier-1 code does not:
/// only 8 to 32 % of the functions of a large game ever get hot.
const PPTC_WARM_TIER1_FUNCTIONS: usize = 4096;
/// Tier-1 functions that suffice in a smaller cache if they are at least
/// [`PPTC_WARM_TIER1_MIN_PERCENT`] of it.
const PPTC_WARM_TIER1_MIN_FUNCTIONS: usize = 2048;
/// See [`PPTC_WARM_TIER1_MIN_FUNCTIONS`]. A session that was cut short leaves a
/// cache far below this, as Tier-0 code is written long before it is promoted.
const PPTC_WARM_TIER1_MIN_PERCENT: usize = 10;
/// Minimum Tier-1 completions before a session without an on-disk PPTC store
/// transitions out of cold-start catchup once its queue drains.
const TIER1_COLD_MIN_COMPLETED_NO_PPTC: usize = 512;

/// Whether a PPTC cache of `loaded` functions, `tier1_loaded` of them Tier-1, holds
/// the hot code of its game, so that the session needs no cold-start catchup.
const fn pptc_is_warm(loaded: usize, tier1_loaded: usize) -> bool {
    tier1_loaded >= PPTC_WARM_TIER1_FUNCTIONS
        || (tier1_loaded >= PPTC_WARM_TIER1_MIN_FUNCTIONS
            && tier1_loaded.saturating_mul(100)
                >= loaded.saturating_mul(PPTC_WARM_TIER1_MIN_PERCENT))
}

/// Tier-0 executions within a single 10 s epoch after which a function requests
/// promotion.
const fn tier1_promote_hits(host_threads: usize, cold_start: bool) -> u32 {
    if host_threads <= TIER1_CONSTRAINED_HOST_THREADS {
        if cold_start {
            TIER1_CONSTRAINED_COLD_PROMOTE_HITS
        } else {
            TIER1_CONSTRAINED_PROMOTE_HITS
        }
    } else if cold_start {
        TIER1_COLD_PROMOTE_HITS
    } else {
        TIER1_PROMOTE_HITS
    }
}

/// Whether a Tier-0 function that has now run `hits` times should request
/// promotion: at the threshold `promote_hits`, then periodically in case the
/// bounded queue was full or an invalidation discarded the compile.
const fn tier1_request_due(hits: u32, promote_hits: u32) -> bool {
    hits == promote_hits
        || (hits > promote_hits && hits <= TIER1_REQUEST_LIMIT && hits & TIER1_REFRESH_MASK == 0)
}

/// Epoch-decayed count of a function's Tier-0 executions, packing
/// `(epoch_3bit << 13) | (queued_1bit << 12) | count_12bit`.
///
/// Lives in [`FastJitTable`] for the static image and in the function's
/// [`JitTables::l2`] entry for all other code (NROs, Thumb).
#[derive(Default)]
#[repr(transparent)]
struct Tier0Hits(AtomicU16);

impl Tier0Hits {
    /// Counts one execution in `cur_epoch`, returning the per-epoch count
    /// (`1..=4095`). When the stored 3-bit epoch differs from `cur_epoch`, the
    /// count resets to `1` and `queued` clears, so cold functions invoked slowly
    /// over minutes never accumulate past the promotion threshold. Once `queued`
    /// is set, `count` keeps incrementing up to `4095` for live-hotness ranking
    /// while the return value pins at `4095` so callers skip repeat
    /// `tier1_queued` mutex locks.
    #[inline]
    fn record(&self, cur_epoch: u16) -> u32 {
        let epoch = cur_epoch & TIER1_HIT_EPOCH_MASK;
        let raw = self.0.load(Ordering::Relaxed);
        let stored_epoch = raw >> TIER1_HIT_EPOCH_SHIFT;
        let queued_bit = raw & TIER1_HIT_QUEUED_BIT;
        let stored_count = raw & TIER1_HIT_COUNT_MASK;
        if stored_epoch != epoch {
            self.0
                .store((epoch << TIER1_HIT_EPOCH_SHIFT) | 1, Ordering::Relaxed);
            return 1;
        }
        let next_count = if stored_count >= TIER1_HIT_COUNT_MASK {
            TIER1_HIT_COUNT_MASK
        } else {
            let next = stored_count + 1;
            self.0.store(
                (epoch << TIER1_HIT_EPOCH_SHIFT) | queued_bit | next,
                Ordering::Relaxed,
            );
            next
        };
        if queued_bit != 0 {
            u32::from(TIER1_EPOCH_QUEUED_COUNT)
        } else {
            u32::from(next_count)
        }
    }

    /// Reads the live execution count (`0..=4095`) of `cur_epoch`, even after
    /// [`mark_queued`](Self::mark_queued) has pinned what `record` returns, so
    /// [`Tier1Queue`] always pops the truly hottest function next.
    #[inline]
    fn current(&self, cur_epoch: u16) -> u16 {
        let raw = self.0.load(Ordering::Relaxed);
        if (raw >> TIER1_HIT_EPOCH_SHIFT) != cur_epoch & TIER1_HIT_EPOCH_MASK {
            return 0;
        }
        raw & TIER1_HIT_COUNT_MASK
    }

    /// Marks the function as already queued/handled in `tier1_queued` for
    /// `cur_epoch`, preserving its live count for priority re-ranking.
    #[inline]
    fn mark_queued(&self, cur_epoch: u16) {
        let count = self.current(cur_epoch).max(1);
        let epoch = cur_epoch & TIER1_HIT_EPOCH_MASK;
        self.0.store(
            (epoch << TIER1_HIT_EPOCH_SHIFT) | TIER1_HIT_QUEUED_BIT | count,
            Ordering::Relaxed,
        );
    }

    fn reset(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// Maximum executable image size (1 GiB) backed by [`FastJitTable`].
///
/// The tables cost 2.5 times the actual image size. Pages are only touched on
/// demand, but Windows charges the whole mapping against the commit limit, so
/// creating them can fail; the L1/L2 lookup path then serves the image instead.
const FAST_JIT_TABLE_MAX_IMAGE_BYTES: u64 = 1024 * 1024 * 1024;

/// Lock-free flat direct-indexed native JIT dispatch table for 64-bit guest code.
///
/// Maps each 4-byte `AArch64` instruction slot `(pc - image_base) >> 2` to a
/// single `AtomicU64` packing `(fn_ptr & !1) | u64::from(high_cq)` (valid
/// because `JitCache` aligns every entry to at least 4 bytes). Backed by an
/// anonymous demand-paged `MmapMut`, eliminating L1 conflict misses, `RwLock`
/// read/write contention, `SipHash` lookups, and `Arc` refcount ping-pong.
///
/// A parallel array counts Tier-0 executions per slot. Giving every function its
/// own counter (rather than a hashed one) means no two hot functions can keep
/// resetting each other below the promotion threshold.
struct FastJitTable {
    image_base: u64,
    image_size: u64,
    _mmap: memmap2::MmapMut,
    ptr: *const AtomicU64,
    _hits_mmap: memmap2::MmapMut,
    hits: *const Tier0Hits,
    len: usize,
}

// SAFETY: `FastJitTable` exposes only atomic loads/stores into its owned
// `MmapMut` allocations whose base addresses are stable for the lifetime of `self`.
unsafe impl Send for FastJitTable {}
// SAFETY: All concurrent accesses go through `AtomicU64`/`AtomicU16` operations.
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
        let hits_byte_len = slots.checked_mul(std::mem::size_of::<Tier0Hits>())?;
        let hits_mmap = memmap2::MmapMut::map_anon(hits_byte_len).ok()?;
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = mmap.as_ptr().cast::<AtomicU64>();
        #[allow(clippy::cast_ptr_alignment)]
        let hits = hits_mmap.as_ptr().cast::<Tier0Hits>();
        Some(Self {
            image_base,
            image_size,
            _mmap: mmap,
            ptr,
            _hits_mmap: hits_mmap,
            hits,
            len: slots,
        })
    }

    /// The Tier-0 execution counter of `pc`, or `None` outside the table.
    #[inline]
    const fn hits(&self, pc: u64) -> Option<&Tier0Hits> {
        let off = pc.wrapping_sub(self.image_base);
        #[allow(clippy::cast_possible_truncation)]
        let idx = (off >> 2) as usize;
        if off >= self.image_size || idx >= self.len {
            return None;
        }
        // SAFETY: `idx < self.len` is checked above and `self.hits` points into
        // `self._hits_mmap`, which is page-aligned, holds `self.len` counters,
        // and is alive for the lifetime of `&self`.
        Some(unsafe { &*self.hits.add(idx) })
    }

    /// Counts one Tier-0 execution of `pc` in the current 10 s epoch, returning
    /// its per-epoch count (`1..=4095`, or `0` outside the table).
    #[inline]
    fn record_tier0_hit(&self, pc: u64) -> u32 {
        self.hits(pc)
            .map_or(0, |hits| hits.record(current_tier0_hit_epoch()))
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
            // SAFETY: `idx < self.len`, `self.ptr` is 8-byte aligned, and
            // `self.hits` is 2-byte aligned.
            unsafe {
                (*self.ptr.add(idx)).store(0, Ordering::Release);
                (*self.hits.add(idx)).reset();
            }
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

    /// Cache `func` under `key` and return what the dispatcher needs to run it.
    fn assign(&mut self, key: u64, func: &TranslatedFunction) -> (GuestFunction, u64) {
        *self = Self {
            key,
            func: Some(func.func()),
            guest_size: func.guest_size(),
            high_cq: func.high_cq(),
            hits: 0,
        };
        (func.func(), func.guest_size())
    }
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

/// Sentinel stored in `AlignedCoreNotify::selected` when a virtual core is idle.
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
/// `ThreadActivityState::sched_flags` bit 3: directly shard-parked thread
/// (`BS_PARKED_SHARD`) must wake and commit `BS_IN_KERNEL` (e.g. an unselected
/// runnable thread appeared for its core, or its priority/activity changed).
const SCHED_FLAG_COMMIT_BLOCK: u8 = 1 << 3;
/// `sched_flags` bits indicating the thread is genuinely deselected, activity-
/// paused, or migrated (excludes transient `SCHED_FLAG_COMMIT_BLOCK`).
const SCHED_FLAGS_DESELECTED_MASK: u8 =
    SCHED_FLAG_NOT_SELECTED | SCHED_FLAG_ACTIVITY_PAUSE | SCHED_FLAG_MIGRATE;
/// Transient `sched_flags` bits cleared on core acquisition and ignored when
/// deciding whether `tid` is still selected on a core.
const SCHED_FLAGS_TRANSIENT_MASK: u8 = SCHED_FLAG_MIGRATE | SCHED_FLAG_COMMIT_BLOCK;
/// `ThreadActivityState::park_state`: thread is actively running (not parked).
const PARK_RUNNING: u8 = 0;
/// `ThreadActivityState::park_state`: thread is micro-spinning before parking.
const PARK_SPINNING: u8 = 1;
/// `ThreadActivityState::park_state`: thread has published Dekker intent to
/// enter `std::thread::park()` (waker MUST claim `PARK_PARKED -> PARK_WAKING`
/// and call `handle.unpark()`).
const PARK_PARKED: u8 = 2;
/// `ThreadActivityState::park_state`: a waker has atomically claimed the
/// `PARK_PARKED -> PARK_WAKING` transition and is invoking `handle.unpark()`,
/// preventing duplicate OS unparks and stale permit accumulation.
const PARK_WAKING: u8 = 3;
/// Host hardware concurrency relative to the guest's virtual core count,
/// governing spin/handoff budgets so oversubscribed CPUs never burn slices
/// spinning on host-preempted threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostContentionTier {
    /// Fewer host hardware threads than guest virtual cores (`host_threads < guest_cores`,
    /// e.g. 4C/4T running 6C Switch 2): credit-gated short pre-kernel handoff
    /// spins and bounded `CoreSlot` handoffs to prevent `BS_PARKED_SHARD` /
    /// `core_wait` storms on tight producer-consumer `0x34`/`0x35` loops, paired
    /// with responsive `1..=7` yield + periodic `50 us` `svc=0x0b` backoff so
    /// GPU/render threads are never starved without stalling worker barriers.
    ExtremeOversubscribed,
    /// Host hardware threads equal guest cores (`host_threads == guest_cores`,
    /// e.g. 6C/6T running 6C Switch 2, leaving zero spare cores for
    /// `GPU.MainThread`/`gal-render`/`vk-readback-ret`).
    SeverelyOversubscribed,
    /// Tightly matched host threads and guest cores (`guest_cores + 1..=guest_cores + 2`,
    /// e.g. 8C running 6C Switch 2).
    TightlyMatched,
    /// Spare host hardware threads beyond guest cores (`host_threads > guest_cores + 2`,
    /// e.g. 8C+ or 12C hosts).
    Roomy,
}

/// Maximum ungated `spin_loop` iterations before entering `std::thread::park()`
/// per [`HostContentionTier`] when the previous park duration was below
/// [`HostContentionTier::short_park_threshold`].
const MICRO_SPIN_ITERS_SEVERE: u32 = 0;
/// Strictly idle-core-gated micro-spin budget on `SeverelyOversubscribed`
/// hosts (enabled only while the virtual core this thread just released stays
/// idle and the previous park duration was `< 100 us`).
const MICRO_SPIN_ITERS_SEVERE_IDLE: u32 = 12;
const MICRO_SPIN_ITERS_TIGHT: u32 = 16;
const MICRO_SPIN_ITERS_ROOMY: u32 = 64;

/// Bounded pre-kernel spin iterations (`BS_PRE_BLOCK -> BS_WOKEN_PRE` lock-free
/// handoff in [`SyncTable`]) per [`HostContentionTier`].
const PRE_KERNEL_SPIN_ITERS_EXTREME: u32 = 12;
const PRE_KERNEL_SPIN_ITERS_SEVERE: u32 = 16;
const PRE_KERNEL_SPIN_ITERS_TIGHT: u32 = 64;
const PRE_KERNEL_SPIN_ITERS_ROOMY: u32 = 128;

/// One-shot extra pre-kernel spin iterations granted when a `WAIT_STATE_CONDVAR`
/// waiter observes `0x1D` transition it to `WAIT_STATE_TRANSIT` /
/// `WAIT_STATE_CONDVAR_MUTEX` (signalling an imminent `0x1B` handoff).
const PRE_KERNEL_TRANSIT_BONUS_EXTREME: u32 = 24;
const PRE_KERNEL_TRANSIT_BONUS_SEVERE: u32 = 32;
const PRE_KERNEL_TRANSIT_BONUS_TIGHT_OR_ROOMY: u32 = 128;

/// Initial and maximum values of the per-thread 2-bit saturating pre-kernel
/// spin credit used on `ExtremeOversubscribed` and `SeverelyOversubscribed`
/// hosts (`0` = genuine ms sleeper burns zero spin cycles).
const PRE_SPIN_CREDIT_INIT: u8 = 2;
const PRE_SPIN_CREDIT_MAX: u8 = 3;

/// Attempts to claim a selected but still occupied virtual core before parking
/// on it, scaled by [`HostContentionTier`].
const CORE_HANDOFF_SPINS_EXTREME: u32 = 16;
const CORE_HANDOFF_SPINS_SEVERE: u32 = 16;
const CORE_HANDOFF_SPINS_TIGHT: u32 = 64;
const CORE_HANDOFF_SPINS_ROOMY: u32 = 256;

/// Cooperative host yields attempted after spinning and re-zeroing the outgoing
/// owner's JIT counter during a contended `CoreSlot` handoff.
const CORE_HANDOFF_YIELDS_EXTREME: u32 = 2;
const CORE_HANDOFF_YIELDS: u32 = 2;

/// Spin count after which we re-zero the outgoing `CoreSlot` owner's JIT
/// synchronization counter so it exits at its next back-edge while we keep
/// spinning for a lock-free handoff.
const CORE_HANDOFF_ZERO_OWNER_AT_SPIN_EXTREME: u32 = 8;
const CORE_HANDOFF_ZERO_OWNER_AT_SPIN_SEVERE: u32 = 8;
const CORE_HANDOFF_ZERO_OWNER_AT_SPIN_TIGHT: u32 = 16;
const CORE_HANDOFF_ZERO_OWNER_AT_SPIN_ROOMY: u32 = 32;

impl HostContentionTier {
    const fn classify(host_threads: usize, guest_cores: usize) -> Self {
        if host_threads < guest_cores {
            Self::ExtremeOversubscribed
        } else if host_threads == guest_cores {
            Self::SeverelyOversubscribed
        } else if host_threads <= guest_cores + 2 {
            Self::TightlyMatched
        } else {
            Self::Roomy
        }
    }

    const fn core_handoff_spins(self) -> u32 {
        match self {
            Self::ExtremeOversubscribed => CORE_HANDOFF_SPINS_EXTREME,
            Self::SeverelyOversubscribed => CORE_HANDOFF_SPINS_SEVERE,
            Self::TightlyMatched => CORE_HANDOFF_SPINS_TIGHT,
            Self::Roomy => CORE_HANDOFF_SPINS_ROOMY,
        }
    }

    const fn core_handoff_yields(self) -> u32 {
        match self {
            Self::ExtremeOversubscribed => CORE_HANDOFF_YIELDS_EXTREME,
            Self::SeverelyOversubscribed | Self::TightlyMatched | Self::Roomy => {
                CORE_HANDOFF_YIELDS
            }
        }
    }

    const fn core_handoff_zero_owner_at_spin(self) -> u32 {
        match self {
            Self::ExtremeOversubscribed => CORE_HANDOFF_ZERO_OWNER_AT_SPIN_EXTREME,
            Self::SeverelyOversubscribed => CORE_HANDOFF_ZERO_OWNER_AT_SPIN_SEVERE,
            Self::TightlyMatched => CORE_HANDOFF_ZERO_OWNER_AT_SPIN_TIGHT,
            Self::Roomy => CORE_HANDOFF_ZERO_OWNER_AT_SPIN_ROOMY,
        }
    }

    #[cfg(test)]
    const fn micro_spin_iters(self) -> u32 {
        match self {
            Self::ExtremeOversubscribed | Self::SeverelyOversubscribed => MICRO_SPIN_ITERS_SEVERE,
            Self::TightlyMatched => MICRO_SPIN_ITERS_TIGHT,
            Self::Roomy => MICRO_SPIN_ITERS_ROOMY,
        }
    }

    const fn micro_spin_iters_with_idle_core(self, prev_core_idle: bool) -> u32 {
        match self {
            Self::ExtremeOversubscribed | Self::SeverelyOversubscribed => {
                if prev_core_idle {
                    MICRO_SPIN_ITERS_SEVERE_IDLE
                } else {
                    MICRO_SPIN_ITERS_SEVERE
                }
            }
            Self::TightlyMatched => MICRO_SPIN_ITERS_TIGHT,
            Self::Roomy => MICRO_SPIN_ITERS_ROOMY,
        }
    }

    const fn short_park_threshold(self) -> Duration {
        match self {
            Self::ExtremeOversubscribed | Self::SeverelyOversubscribed => {
                MICRO_SPIN_SHORT_PARK_THRESHOLD_SEVERE
            }
            Self::TightlyMatched | Self::Roomy => MICRO_SPIN_SHORT_PARK_THRESHOLD,
        }
    }

    const fn pre_kernel_spin_iters(self) -> u32 {
        match self {
            Self::ExtremeOversubscribed => PRE_KERNEL_SPIN_ITERS_EXTREME,
            Self::SeverelyOversubscribed => PRE_KERNEL_SPIN_ITERS_SEVERE,
            Self::TightlyMatched => PRE_KERNEL_SPIN_ITERS_TIGHT,
            Self::Roomy => PRE_KERNEL_SPIN_ITERS_ROOMY,
        }
    }

    const fn pre_kernel_transit_bonus_iters(self, has_unselected_runnable: bool) -> u32 {
        match self {
            Self::ExtremeOversubscribed => {
                if has_unselected_runnable {
                    0
                } else {
                    PRE_KERNEL_TRANSIT_BONUS_EXTREME
                }
            }
            Self::SeverelyOversubscribed => {
                if has_unselected_runnable {
                    0
                } else {
                    PRE_KERNEL_TRANSIT_BONUS_SEVERE
                }
            }
            Self::TightlyMatched | Self::Roomy => PRE_KERNEL_TRANSIT_BONUS_TIGHT_OR_ROOMY,
        }
    }
}

/// Tight park-duration threshold (`100 us`) on `SeverelyOversubscribed` hosts
/// below which a thread enables idle-core-gated micro-spinning and bounded
/// pre-kernel spinning on its next wait.
const MICRO_SPIN_SHORT_PARK_THRESHOLD_SEVERE: Duration = Duration::from_micros(100);
/// Park duration below which a thread enables adaptive micro-spinning on
/// `TightlyMatched` and `Roomy` hosts (`250 us`), avoiding OS park/unpark
/// syscalls on fast handoffs.
const MICRO_SPIN_SHORT_PARK_THRESHOLD: Duration = Duration::from_micros(250);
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

/// Set in [`CoreSlot::owner_tid`] while the owner runs host-side service code and
/// lends the core out. Thread ids never reach it; [`NO_SELECTED_TID`] has it set,
/// which is what makes a free core and a lent one equally claimable.
const CORE_LENT_FLAG: u32 = 1 << 31;

/// How long to wait for a preempted or paused thread to leave guest code before
/// zeroing its JIT counter again.
const PREEMPT_RETRY_INTERVAL: Duration = Duration::from_millis(1);
/// How long `svcSetThreadActivity` waits for a thread to pause before it logs
/// that the thread is still running (and again whenever that time has doubled).
const PAUSE_ACK_WARN_AFTER: Duration = Duration::from_millis(250);

/// Per-virtual-core execution gate enforcing strict single-thread-per-core
/// Horizon OS mutual exclusion: at most one host thread may execute guest JIT
/// instructions on virtual core `c` at any instant.
///
/// Uses a lock-free `AtomicU32` owner fast path so uncontended acquires and
/// releases complete in a single atomic op with zero mutex or OS condvar calls.
///
/// During an IPC the owner lends its core instead of releasing it: a thread the
/// scheduler selects meanwhile claims the core at once, however long the service
/// call takes, while with no such thread (the common case) the owner simply
/// takes it back and resumes without going through the scheduler gate.
#[repr(align(64))]
struct CoreSlot {
    owner_tid: AtomicU32,
    waiters: AtomicU32,
    wait_lock: KernelMutex<()>,
    cvar: PlCondvar,
}

impl CoreSlot {
    const fn new() -> Self {
        Self {
            owner_tid: AtomicU32::new(NO_SELECTED_TID),
            waiters: AtomicU32::new(0),
            wait_lock: KernelMutex::new(()),
            cvar: PlCondvar::new(),
        }
    }

    #[inline]
    fn try_acquire(&self, tid: ThreadId) -> bool {
        let cur = self.owner_tid.load(Ordering::Relaxed);
        if cur == tid {
            return true;
        }
        cur & CORE_LENT_FLAG != 0
            && self
                .owner_tid
                .compare_exchange(cur, tid, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
    }

    /// Gives up `tid`'s exclusive ownership lock-free (`SeqCst` CAS to
    /// `successor`), returning `true` iff `tid` still owned the slot.
    #[inline]
    fn hand_over_owner_only(&self, tid: ThreadId, successor: u32) -> bool {
        self.owner_tid
            .compare_exchange(tid, successor, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    }

    /// Releases `tid`'s exclusive ownership lock-free (single `SeqCst` CAS,
    /// zero mutex or OS condvar syscalls). Pair with
    /// [`finish_early_released_core`] once any enclosing `kernel.lock()` drops.
    #[inline]
    fn release_owner_only(&self, tid: ThreadId) -> bool {
        self.hand_over_owner_only(tid, NO_SELECTED_TID)
    }

    /// Lends `tid`'s exclusive ownership lock-free so another thread may claim
    /// the core while `tid` runs host-side service code.
    #[inline]
    fn lend_owner_only(&self, tid: ThreadId) -> bool {
        self.hand_over_owner_only(tid, tid | CORE_LENT_FLAG)
    }

    /// Gives up `tid`'s ownership and wakes any thread waiting to claim the
    /// core. Returns `true` iff `tid` still owned the slot.
    #[inline]
    fn release(&self, tid: ThreadId) -> bool {
        if self.release_owner_only(tid) {
            self.notify_all();
            return true;
        }
        false
    }

    /// Lets any other thread claim the core until `tid` calls [`Self::reclaim`].
    /// `tid` must not execute guest code in between. Returns `true` iff `tid`
    /// owned the slot and transitioned it to lent.
    #[inline]
    fn lend(&self, tid: ThreadId) -> bool {
        if self.lend_owner_only(tid) {
            self.notify_all();
            return true;
        }
        false
    }

    /// Ends [`Self::lend`], returning whether `tid` still owns the core.
    #[inline]
    fn reclaim(&self, tid: ThreadId) -> bool {
        self.owner_tid
            .compare_exchange(
                tid | CORE_LENT_FLAG,
                tid,
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    /// Sleeps until `tid` owns the core, or returns `false` once the core is no
    /// longer `wanted`. Guest code decrements its counter non-atomically, so the
    /// owner can undo a preemption request that races with it: every timeout
    /// asks again through `preempt_owner`.
    fn acquire_blocking(
        &self,
        tid: ThreadId,
        wanted: impl Fn() -> bool,
        preempt_owner: impl Fn(),
    ) -> bool {
        let mut guard = self.wait_lock.lock();
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let acquired = loop {
            if self.try_acquire(tid) {
                break true;
            }
            if !wanted() {
                break false;
            }
            let timeout = self.cvar.wait_for(&mut guard, PREEMPT_RETRY_INTERVAL);
            if timeout.timed_out() {
                preempt_owner();
            }
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        drop(guard);
        acquired
    }

    fn notify_all(&self) {
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _guard = self.wait_lock.lock();
            self.cvar.notify_all();
        }
    }
}

/// Stack-allocated batch of host threads to `unpark()` and `CoreSlot`s to
/// notify AFTER dropping `kernel.lock()` and releasing the caller's `CoreSlot`.
///
/// Stores raw [`ThreadId`]s (zero `Arc::clone`/`Arc::drop` inside
/// `kernel.lock()`), resolving each target lock-free via
/// [`SchedNotify::get_activity_fast`] and claiming `PARK_PARKED -> PARK_WAKING`
/// atomically before calling `handle.unpark()`.
struct PendingUnparks {
    entries: [ThreadId; MAX_GUEST_CORES],
    len: usize,
    overflow: Vec<ThreadId>,
    /// Bitmask of virtual cores (`1 << c`) whose `cores[c].selected` changed
    /// while `core_slots[c].waiters != 0`.
    core_notify_mask: u8,
}

/// Atomically claims `PARK_PARKED -> PARK_WAKING` (`SeqCst`) for `tid` and
/// invokes `handle.unpark()`, looking up `tid` lock-free via
/// [`SchedNotify::get_activity_fast`] with fallback to `thread_activity`.
#[inline]
fn unpark_thread_if_parked(notify: &SchedNotify, tid: ThreadId) {
    let try_unpark = |act: &ThreadActivityState| {
        if act
            .park_state
            .compare_exchange(
                PARK_PARKED,
                PARK_WAKING,
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            if let Some(handle) = act.host_thread.get() {
                handle.unpark();
            }
        }
    };
    if let Some(act) = notify.get_activity_fast(tid) {
        try_unpark(act);
    } else if let Some(act) = notify.get_activity(tid) {
        try_unpark(&act);
    }
}

impl PendingUnparks {
    const fn empty() -> Self {
        Self {
            entries: [0; MAX_GUEST_CORES],
            len: 0,
            overflow: Vec::new(),
            core_notify_mask: 0,
        }
    }

    fn push(&mut self, tid: ThreadId) {
        if self.len < MAX_GUEST_CORES {
            self.entries[self.len] = tid;
            self.len += 1;
        } else {
            self.overflow.push(tid);
        }
    }

    fn merge(&mut self, other: Self) {
        self.core_notify_mask |= other.core_notify_mask;
        for &tid in other.entries.iter().take(other.len) {
            self.push(tid);
        }
        for tid in other.overflow {
            self.push(tid);
        }
    }

    /// Clears a virtual core's pending `CoreSlot::notify_all()` bit when
    /// [`release_held_core`] has already released and notified that core after
    /// `reconcile_schedule_locked`.
    #[inline]
    const fn clear_core_notify(&mut self, core: usize) {
        if core < MAX_GUEST_CORES {
            self.core_notify_mask &= !(1u8 << core);
        }
    }

    fn finish(self, notify: &SchedNotify) {
        let mut mask = self.core_notify_mask;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if c < MAX_GUEST_CORES {
                notify.core_slots[c].notify_all();
            }
        }
        for &tid in self.entries.iter().take(self.len) {
            unpark_thread_if_parked(notify, tid);
        }
        for tid in self.overflow {
            unpark_thread_if_parked(notify, tid);
        }
    }
}

/// Per-thread scheduler selection, cooperative pause & register snapshot state
/// (shared between the Horizon scheduler and `svcSetThreadActivity` /
/// `svcGetThreadContext3`).
struct ThreadActivityState {
    /// Bitmask of [`SCHED_FLAG_NOT_SELECTED`] and [`SCHED_FLAG_ACTIVITY_PAUSE`].
    /// Checked with a single `Relaxed` load on the hot JIT dispatch loop.
    sched_flags: AtomicU8,
    /// Virtual core index (`0..MAX_GUEST_CORES`) currently exclusively held by
    /// this thread, or [`NO_HELD_CORE`] when parked / in SVC / compiling.
    held_core: AtomicU8,
    /// Most recent virtual core index (`0..MAX_GUEST_CORES`) held by this
    /// thread (single-writer, `Relaxed`), used by idle-core-gated
    /// `micro_spin_and_park` on `SeverelyOversubscribed` hosts even after
    /// early `CoreSlot` release cleared `held_core`.
    last_held_core: AtomicU8,
    /// Dekker park handshake state (`PARK_RUNNING`, `PARK_SPINNING`,
    /// `PARK_PARKED`, or `PARK_WAKING`) read by [`PendingUnparks::finish`] so
    /// it skips OS `handle.unpark()` syscalls when running, spinning, or
    /// already being woken.
    park_state: AtomicU8,
    /// `true` if this thread's previous `thread::park()` returned faster than
    /// [`HostContentionTier::short_park_threshold`], enabling adaptive
    /// micro-spinning and bounded pre-kernel spinning.
    last_park_short: AtomicBool,
    /// Per-thread 2-bit saturating credit (`0..=3`) gating pre-kernel spinning
    /// on `SeverelyOversubscribed` hosts: incremented on pre-kernel or
    /// short-park hits and decremented on misses or long parks so genuine ms
    /// sleepers decay to `0` and burn zero spin cycles.
    pre_spin_credit: AtomicU8,
    /// `true` while this thread is directly shard-parked (`BS_PARKED_SHARD`)
    /// outside `KernelContext`. Read with `SeqCst` by evictors
    /// (`reconcile_schedule_locked`, `svcSetThreadPriority`,
    /// `svcSetThreadActivity`) to set `SCHED_FLAG_COMMIT_BLOCK` and unpark.
    shard_parked: AtomicBool,
    /// `true` while this thread runs no guest code and cannot return to it
    /// without noticing a pause (see [`Self::begin_quiescence`]).
    is_paused: AtomicBool,
    /// Threads inside [`Self::wait_until_paused`], so that an unobserved
    /// [`Self::begin_quiescence`] takes no lock.
    pause_waiters: AtomicU32,
    pause_lock: KernelMutex<()>,
    pause_acknowledged: PlCondvar,
    /// Set when this thread exits (`svcExitThread`, `svcExitProcess`, or host
    /// retirement), eliminating post-wake & pre-park `kernel.lock()` lookups.
    terminated: AtomicBool,
    /// Whether this thread is counted in `ThreadedShared::unblocked_workers`: a
    /// freshly-spawned worker that has not yet blocked, run for long, or been
    /// yielded to by an IPC on its core.
    counted_unblocked: AtomicBool,
    /// Consecutive cooperative yields that found nothing else to run. Only the
    /// owning thread touches it (see [`back_off_noop_yield`]).
    noop_yields: AtomicU32,
    /// Lock-free mirror of `KThread::base_priority` (`u8::MAX` while pinned),
    /// powering the zero-lock `svcSetThreadPriority(SELF, same_prio)` fast path.
    cached_base_prio: Arc<AtomicU8>,
    /// Embedded host-thread handle so `reconcile_schedule_locked` unparks
    /// incoming threads without touching a separate `registry` lock/HashMap.
    host_thread: OnceLock<Thread>,
    /// Pointer to this thread's live `NativeCtxStorage::counter` (`AtomicI32`),
    /// cleared under both `kernel.lock()` and `thread_activity.write()` (and
    /// drained against `counter_readers`) before `NativeContext` drops. Zeroed
    /// on preemption so outgoing threads exit JIT code at their very next
    /// back-edge/chained call.
    counter_ptr: AtomicPtr<AtomicI32>,
    /// Active lock-free readers inside [`Self::zero_jit_counter_lock_free`],
    /// drained in [`Self::detach_counter_ptr`] before `NativeContext` drops.
    counter_readers: AtomicU32,
    /// Where the kernel publishes how this thread's last wait ended.
    wait_result: Arc<WaitResultSlot>,
    /// Guest TLS / IPC buffer address (`TPIDRRO_EL0`) for Horizon OS
    /// `UserDisableCount` (`+0x100`) and `UserInterruptFlag` (`+0x102`).
    ipc_buffer: u64,
    snapshot: Mutex<ThreadContextSnapshot>,
}

impl ThreadActivityState {
    fn new(ipc_buffer: u64, is_worker: bool) -> Self {
        Self {
            sched_flags: AtomicU8::new(SCHED_FLAG_NOT_SELECTED),
            held_core: AtomicU8::new(NO_HELD_CORE),
            last_held_core: AtomicU8::new(NO_HELD_CORE),
            park_state: AtomicU8::new(PARK_RUNNING),
            last_park_short: AtomicBool::new(false),
            pre_spin_credit: AtomicU8::new(PRE_SPIN_CREDIT_INIT),
            shard_parked: AtomicBool::new(false),
            is_paused: AtomicBool::new(false),
            pause_waiters: AtomicU32::new(0),
            pause_lock: KernelMutex::new(()),
            pause_acknowledged: PlCondvar::new(),
            terminated: AtomicBool::new(false),
            counted_unblocked: AtomicBool::new(is_worker),
            noop_yields: AtomicU32::new(0),
            cached_base_prio: Arc::new(AtomicU8::new(u8::MAX)),
            host_thread: OnceLock::new(),
            counter_ptr: AtomicPtr::new(std::ptr::null_mut()),
            counter_readers: AtomicU32::new(0),
            wait_result: Arc::new(WaitResultSlot::new()),
            ipc_buffer,
            snapshot: Mutex::new(ThreadContextSnapshot::default()),
        }
    }

    /// Reports that this thread runs no guest code from here on until
    /// [`Self::end_quiescence`], acknowledging any pause being waited for.
    fn begin_quiescence(&self) {
        self.is_paused.store(true, Ordering::SeqCst);
        if self.pause_waiters.load(Ordering::SeqCst) != 0 {
            let _guard = self.pause_lock.lock();
            self.pause_acknowledged.notify_all();
        }
    }

    /// Ends [`Self::begin_quiescence`], returning whether guest code may run. It
    /// may not if the thread was paused in the meantime, as that pause may have
    /// been acknowledged already.
    ///
    /// Dekker pair: `is_paused = false` (`SeqCst`) before loading `sched_flags`
    /// (`SeqCst`), against a pause setting its flag before it loads `is_paused`.
    fn end_quiescence(&self) -> bool {
        self.is_paused.store(false, Ordering::SeqCst);
        (self.sched_flags.load(Ordering::SeqCst) & SCHED_FLAG_ACTIVITY_PAUSE) == 0
    }

    /// Waits until this thread, already flagged [`SCHED_FLAG_ACTIVITY_PAUSE`],
    /// has left guest code. A thread that is blocked, parked, or inside a service
    /// call has done so all along. Gives up only if the thread is resumed or
    /// exits, or the run stops.
    fn wait_until_paused(&self, tid: ThreadId, stop: &AtomicBool) {
        let pending = || {
            !self.is_paused.load(Ordering::SeqCst)
                && (self.sched_flags.load(Ordering::SeqCst) & SCHED_FLAG_ACTIVITY_PAUSE) != 0
                && !self.terminated.load(Ordering::Acquire)
                && !stop.load(Ordering::Acquire)
        };
        let started = Instant::now();
        let mut warn_after = PAUSE_ACK_WARN_AFTER;
        let mut guard = self.pause_lock.lock();
        self.pause_waiters.fetch_add(1, Ordering::SeqCst);
        while pending() {
            let timeout = self
                .pause_acknowledged
                .wait_for(&mut guard, PREEMPT_RETRY_INTERVAL);
            if !timeout.timed_out() {
                continue;
            }
            self.zero_jit_counter_lock_free();
            let waited = started.elapsed();
            if waited >= warn_after {
                warn_after = waited * 2;
                tracing::warn!(
                    tid,
                    waited_ms = waited.as_millis(),
                    "svcSetThreadActivity: thread has not paused yet"
                );
            }
        }
        self.pause_waiters.fetch_sub(1, Ordering::SeqCst);
        drop(guard);
    }

    fn attach_counter_ptr(&self, ptr: *const AtomicI32) {
        self.counter_ptr.store(ptr.cast_mut(), Ordering::Release);
    }

    fn detach_counter_ptr(&self) {
        self.counter_ptr
            .store(std::ptr::null_mut(), Ordering::SeqCst);
        while self.counter_readers.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }

    /// Records a fast handoff (pre-kernel wake, micro-spin hit, Dekker hit, or
    /// short OS park), arming `last_park_short` and saturating `pre_spin_credit`
    /// upward toward [`PRE_SPIN_CREDIT_MAX`]. Single-owner (`Relaxed`).
    #[inline]
    fn record_short_wait_hit(&self) {
        self.last_park_short.store(true, Ordering::Relaxed);
        let cur = self.pre_spin_credit.load(Ordering::Relaxed);
        if cur < PRE_SPIN_CREDIT_MAX {
            self.pre_spin_credit.store(cur + 1, Ordering::Relaxed);
        }
    }

    /// Decays `pre_spin_credit` by 1 toward `0` on a pre-kernel spin miss or
    /// long OS park. Single-owner (`Relaxed`).
    #[inline]
    fn decay_pre_spin_credit(&self) {
        let cur = self.pre_spin_credit.load(Ordering::Relaxed);
        if cur > 0 {
            self.pre_spin_credit.store(cur - 1, Ordering::Relaxed);
        }
    }

    /// Zeroes this thread's live JIT synchronization counter (`Relaxed`) so it
    /// yields at the next back-edge or chained call.
    ///
    /// Caller must hold either `kernel.lock()` or `thread_activity.read()` so
    /// `retire_guest_thread` cannot drop the owning `NativeContext` concurrently.
    #[inline]
    fn zero_jit_counter(&self) {
        let ptr = self.counter_ptr.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `retire_guest_thread` detaches `counter_ptr` under both
            // `kernel.lock()` and `thread_activity.write()` before `ctx` drops.
            unsafe { (*ptr).store(0, Ordering::Relaxed) };
        }
    }

    /// Lock-free counterpart of [`Self::zero_jit_counter`] safe to invoke via
    /// [`SchedNotify::get_activity_fast`] without holding `kernel.lock()` or
    /// `thread_activity.read()`.
    ///
    /// Dekker pair: `counter_readers.fetch_add(1, SeqCst)` -> `counter_ptr.load(SeqCst)`
    /// pairs with [`Self::detach_counter_ptr`]'s `counter_ptr.store(null, SeqCst)`
    /// -> `counter_readers.load(SeqCst) == 0` so `NativeContext` can never drop
    /// while `*ptr` is dereferenced.
    #[inline]
    fn zero_jit_counter_lock_free(&self) {
        if self.counter_ptr.load(Ordering::Relaxed).is_null() {
            return;
        }
        self.counter_readers.fetch_add(1, Ordering::SeqCst);
        let ptr = self.counter_ptr.load(Ordering::SeqCst);
        if !ptr.is_null() {
            // SAFETY: `detach_counter_ptr` drains `counter_readers` to `0`
            // after storing null (`SeqCst`) before `NativeContext` drops.
            unsafe { (*ptr).store(0, Ordering::Relaxed) };
        }
        self.counter_readers.fetch_sub(1, Ordering::Release);
    }
}

/// Dense `ThreadId`-indexed table of active [`ThreadActivityState`] entries.
type ThreadActivityTable = Arc<PlRwLock<Vec<Option<Arc<ThreadActivityState>>>>>;

/// Per-chunk sizing for the lock-free [`ThreadActivityState`] lookup table
/// (`64 * 256 = 16,384` O(1) lock-free slots, with fallback to
/// `thread_activity` for higher thread IDs).
const ACTIVITY_CHUNK_SIZE: usize = 256;
const ACTIVITY_CHUNKS: usize = 64;
type ActivityChunk = Box<[OnceLock<Arc<ThreadActivityState>>; ACTIVITY_CHUNK_SIZE]>;

/// Allocates `[OnceLock<T>; N]` directly on the heap to keep large arrays off
/// the stack.
fn boxed_once_lock_array<T, const N: usize>() -> Box<[OnceLock<T>; N]> {
    (0..N)
        .map(|_| OnceLock::new())
        .collect::<Vec<_>>()
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("OnceLock array length matches N"))
}

/// Cache-line-padded per-virtual-core scheduler notification state so updates
/// to one core's selection or yield hints never false-share across guest cores.
#[repr(align(64))]
struct AlignedCoreNotify {
    /// Currently selected guest `ThreadId` on this virtual core, or [`NO_SELECTED_TID`].
    selected: AtomicU32,
    /// `true` iff this core has `>= 2` runnable threads at its selected thread's
    /// priority (so `svcSleepThread(0)` must rotate under `kernel.lock()`).
    has_same_prio_sibling: AtomicBool,
    /// `true` iff this core has a same-priority sibling OR an unselected
    /// runnable thread eligible for this core with `prio <= selected_prio`
    /// (so `svcSleepThread(-1)` must enter `kernel.lock()`).
    has_eligible_yield_neg1: AtomicBool,
    /// `true` iff `!has_unselected_runnable` and `selected` would trivially
    /// return to this core under `svcSleepThread(-2)`.
    can_yield_to_any_noop: AtomicBool,
    /// `true` iff this core has another runnable thread either scheduled
    /// directly on it (`scheduled_count > 1`) or eligible to migrate onto it
    /// via Pass-2 idle-core load balancing if `selected` blocks (gates direct
    /// `BS_PARKED_SHARD` parking via `SeqCst` Dekker).
    has_unselected_for_core: AtomicBool,
}

impl AlignedCoreNotify {
    const fn new() -> Self {
        Self {
            selected: AtomicU32::new(NO_SELECTED_TID),
            has_same_prio_sibling: AtomicBool::new(true),
            has_eligible_yield_neg1: AtomicBool::new(true),
            can_yield_to_any_noop: AtomicBool::new(false),
            has_unselected_for_core: AtomicBool::new(true),
        }
    }
}

/// Shared scheduler notification handles accessed under `kernel.lock()` from
/// SVCs, `KTimeManager` timeouts, `tick_services`, and thread startup/exit.
#[derive(Clone)]
struct SchedNotify {
    /// Cache-line-padded per-core selection and yield-hint slots (`0..MAX_GUEST_CORES`).
    cores: Arc<[AlignedCoreNotify; MAX_GUEST_CORES]>,
    /// Global hint: `true` iff any runnable thread is currently unselected on all cores
    /// (tracks toggles so `can_yield_to_any_noop` only broadcasts when changed).
    has_unselected_runnable: Arc<AtomicBool>,
    /// Cached bitmask of `cores[c].has_eligible_yield_neg1` updated under
    /// `kernel.lock()` so clean unchanged cores never take cache-line writes.
    eligible_yield_neg1_mask: Arc<AtomicU8>,
    /// Cached bitmask of `cores[c].has_unselected_for_core` updated under
    /// `kernel.lock()` so unchanged cores skip `SeqCst` writes.
    has_unselected_for_core_mask: Arc<AtomicU8>,
    /// Monotonic latch set the first time this title invokes
    /// `svcSleepThread(-1)`. While `false`, `reconcile_schedule_locked` skips
    /// scanning the global `suggested` queue completely.
    has_seen_yield_neg1: Arc<AtomicBool>,
    /// Per-virtual-core mutual-exclusion gates ensuring zero concurrent guest
    /// execution overlap between two threads assigned to the same virtual core.
    core_slots: Arc<[CoreSlot; MAX_GUEST_CORES]>,
    /// Lock-free `OnceLock`-chunked `ThreadId -> Arc<ThreadActivityState>`
    /// fast lookup table for zero-lock `CoreSlot` handoffs and `KTimeManager` checks.
    activity_fast: Arc<[OnceLock<ActivityChunk>; ACTIVITY_CHUNKS]>,
    /// Dense `tid`-indexed per-thread activity table for out-of-kernel lookups
    /// (`KTimeManager`, `svcSetThreadActivity`, `svcGetThreadContext3`, teardown).
    thread_activity: ThreadActivityTable,
}

impl SchedNotify {
    fn new() -> Self {
        Self {
            cores: Arc::new(std::array::from_fn(|_| AlignedCoreNotify::new())),
            has_unselected_runnable: Arc::new(AtomicBool::new(true)),
            eligible_yield_neg1_mask: Arc::new(AtomicU8::new(u8::MAX)),
            has_unselected_for_core_mask: Arc::new(AtomicU8::new(u8::MAX)),
            has_seen_yield_neg1: Arc::new(AtomicBool::new(false)),
            core_slots: Arc::new(std::array::from_fn(|_| CoreSlot::new())),
            activity_fast: Arc::from(boxed_once_lock_array::<ActivityChunk, ACTIVITY_CHUNKS>()),
            thread_activity: Arc::new(PlRwLock::new(Vec::with_capacity(128))),
        }
    }

    #[inline]
    fn get_activity_fast(&self, tid: ThreadId) -> Option<&ThreadActivityState> {
        let idx = tid as usize;
        if idx < ACTIVITY_CHUNKS * ACTIVITY_CHUNK_SIZE {
            self.activity_fast[idx / ACTIVITY_CHUNK_SIZE]
                .get()
                .and_then(|chunk| chunk[idx % ACTIVITY_CHUNK_SIZE].get())
                .map(Arc::as_ref)
        } else {
            None
        }
    }

    fn get_activity(&self, tid: ThreadId) -> Option<Arc<ThreadActivityState>> {
        self.thread_activity
            .read()
            .get(tid as usize)
            .and_then(Option::as_ref)
            .cloned()
    }

    fn insert_activity(&self, tid: ThreadId, activity: Arc<ThreadActivityState>) {
        let idx = tid as usize;
        if idx < ACTIVITY_CHUNKS * ACTIVITY_CHUNK_SIZE {
            let chunk = self.activity_fast[idx / ACTIVITY_CHUNK_SIZE].get_or_init(
                boxed_once_lock_array::<Arc<ThreadActivityState>, ACTIVITY_CHUNK_SIZE>,
            );
            let _ = chunk[idx % ACTIVITY_CHUNK_SIZE].set(Arc::clone(&activity));
        }
        let mut table = self.thread_activity.write();
        if table.len() <= idx {
            table.resize_with(idx + 1, || None);
        }
        table[idx] = Some(activity);
    }

    fn remove_activity(&self, tid: ThreadId) -> Option<Arc<ThreadActivityState>> {
        let idx = tid as usize;
        let mut table = self.thread_activity.write();
        table.get_mut(idx).and_then(Option::take)
    }

    /// Releases `core_slots[core]` owned by `tid` (used when `tid` acquired the
    /// slot before publishing `held_core`).
    #[inline]
    fn release_core_slot(&self, core: usize, tid: ThreadId) {
        if core < MAX_GUEST_CORES {
            let _ = self.core_slots[core].release(tid);
        }
    }

    fn is_selected(&self, tid: ThreadId) -> bool {
        self.selected_core_of(tid).is_some()
    }

    fn selected_core_of(&self, tid: ThreadId) -> Option<usize> {
        for (c, core) in self.cores.iter().enumerate() {
            if core.selected.load(Ordering::Acquire) == tid {
                return Some(c);
            }
        }
        None
    }

    fn selected_core_of_seqcst(&self, tid: ThreadId) -> Option<usize> {
        for (c, core) in self.cores.iter().enumerate() {
            if core.selected.load(Ordering::SeqCst) == tid {
                return Some(c);
            }
        }
        None
    }

    fn selected_snapshot(&self) -> [Option<ThreadId>; MAX_GUEST_CORES] {
        std::array::from_fn(|c| {
            let v = self.cores[c].selected.load(Ordering::Acquire);
            (v != NO_SELECTED_TID).then_some(v)
        })
    }

    fn notify_all_core_slots(&self) {
        for slot in self.core_slots.iter() {
            slot.notify_all();
        }
    }
}

/// Relinquish this thread's `CoreSlot` ownership lock-free (single `SeqCst`
/// CAS, zero mutex or OS syscalls) BEFORE dropping `kernel.lock()`, returning
/// `Some(core)` if ownership was released. Caller MUST invoke
/// [`finish_early_released_core`] immediately after dropping `kernel.lock()`.
#[inline]
fn release_held_core_owner_only(
    notify: &SchedNotify,
    tid: ThreadId,
    activity: &ThreadActivityState,
) -> Option<usize> {
    let c = activity.held_core.load(Ordering::Relaxed);
    if c == NO_HELD_CORE {
        return None;
    }
    activity.last_held_core.store(c, Ordering::Relaxed);
    activity.held_core.store(NO_HELD_CORE, Ordering::Release);
    let core = usize::from(c);
    if core < MAX_GUEST_CORES && notify.core_slots[core].release_owner_only(tid) {
        return Some(core);
    }
    None
}

/// Finish post-release notifications after [`release_held_core_owner_only`]
/// once `kernel.lock()` has been dropped: wake any `CoreSlot` condvar waiters.
#[inline]
fn finish_early_released_core(notify: &SchedNotify, core: usize) {
    notify.core_slots[core].notify_all();
}

/// Release this thread's exclusive execution hold on its virtual core (if any),
/// waking any newly-selected thread waiting on `core_slots[core]`.
///
/// Returns `Some(core)` when this call released and notified `core_slots[core]`,
/// allowing the caller to clear `core`'s duplicate bit in [`PendingUnparks`].
fn release_held_core(
    notify: &SchedNotify,
    tid: ThreadId,
    activity: &ThreadActivityState,
) -> Option<usize> {
    let c = activity.held_core.load(Ordering::Relaxed);
    if c == NO_HELD_CORE {
        return None;
    }
    activity.last_held_core.store(c, Ordering::Relaxed);
    activity.held_core.store(NO_HELD_CORE, Ordering::Release);
    let core = usize::from(c);
    if core < MAX_GUEST_CORES && notify.core_slots[core].release(tid) {
        return Some(core);
    }
    None
}

/// Lend this thread's virtual core (if any) for the duration of a host-side
/// service call, GPU sync wait, or direct shard-park. Returns `true` iff THIS
/// call transitioned `CoreSlot` from `tid` to `tid | CORE_LENT_FLAG`. Pair
/// with [`reclaim_lent_core`].
fn lend_held_core(notify: &SchedNotify, tid: ThreadId, activity: &ThreadActivityState) -> bool {
    let core = usize::from(activity.held_core.load(Ordering::Relaxed));
    notify
        .core_slots
        .get(core)
        .is_some_and(|slot| slot.lend(tid))
}

/// End [`lend_held_core`]. If another thread claimed the core meanwhile, this one
/// no longer holds any and must be selected again before running guest code.
fn reclaim_lent_core(notify: &SchedNotify, tid: ThreadId, activity: &ThreadActivityState) {
    let c = activity.held_core.load(Ordering::Relaxed);
    let core = usize::from(c);
    if let Some(slot) = notify.core_slots.get(core) {
        if !slot.reclaim(tid) {
            activity.last_held_core.store(c, Ordering::Relaxed);
            activity.held_core.store(NO_HELD_CORE, Ordering::Release);
        }
    }
}

/// Cached host logical CPU count (`available_parallelism`), queried once.
fn host_thread_count() -> usize {
    static HOST_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HOST_THREADS
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get))
}

/// Consecutive no-op yields that call `thread::yield_now()` (`1..=7`) on
/// extremely oversubscribed hosts (`host_threads < guest_cores`) before a
/// single `50 us` sleep resets the streak (preserving sub-10 us average wakeup
/// latency on 4C/4T worker spin-barriers while yielding every call to GPU/render).
const NOOP_YIELD_EXTREME_YIELD_END: u32 = 7;
/// Consecutive no-op yields that call `thread::yield_now()` (`1..=3`) on
/// severely oversubscribed hosts (`host_threads == guest_cores`) before
/// escalating monotonically to sleep backoff.
const NOOP_YIELD_SEVERE_YIELD_END: u32 = 3;
/// Consecutive no-op yields that sleep `50 us` (`4..=15`) on severely
/// oversubscribed hosts before escalating and clamping at `100 us` (`>= 16`).
const NOOP_YIELD_SEVERE_SHORT_SLEEP_END: u32 = 15;
/// Consecutive no-op yields that stay completely in userspace (`1..=8`) on
/// non-oversubscribed hosts (`host_threads > guest_cores`).
const NOOP_YIELD_SPIN_END: u32 = 8;
/// Consecutive no-op yields that call `std::thread::yield_now()` (`9..=48`) on
/// non-oversubscribed hosts before clamping at `50 us` sleep (`>= 49`).
const NOOP_YIELD_YIELD_END: u32 = 48;
/// Short high-resolution backoff sleep (`50 us`).
const NOOP_YIELD_SLEEP: Duration = Duration::from_micros(50);
/// Sustained high-resolution backoff sleep (`100 us`) for clamped no-op yield
/// streaks on severely oversubscribed hosts (`>= 16`).
const NOOP_YIELD_SLEEP_LONG: Duration = Duration::from_micros(100);

/// Process-relative monotonic timestamp in nanoseconds (never `0`).
fn monotonic_elapsed_ns() -> u64 {
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(ORIGIN.get_or_init(Instant::now).elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Escalation stage chosen for a no-op cooperative yield streak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoopYieldAction {
    /// Userspace pause/immediate return (only on hosts with spare cores).
    Spin,
    /// Cooperative host slice yield (`std::thread::yield_now()`).
    Yield,
    /// High-resolution backoff sleep of the given duration (streak clamps
    /// monotonically rather than resetting to `0` until real progress occurs).
    Sleep(Duration),
}

/// Advance `activity`'s consecutive no-op yield streak without calling
/// `Instant::now()` and return the monotonic clamped backoff action for `tier`.
///
/// The streak is never reset on [`NoopYieldAction::Sleep`]; it resets only on
/// real progress (non-yield SVCs, 4096 JIT blocks, preemption, or park).
fn advance_noop_yield_streak(
    activity: &ThreadActivityState,
    tier: HostContentionTier,
) -> NoopYieldAction {
    let prev = activity.noop_yields.load(Ordering::Relaxed);
    let streak = prev.saturating_add(1);
    match tier {
        HostContentionTier::ExtremeOversubscribed => {
            if streak <= NOOP_YIELD_EXTREME_YIELD_END {
                activity.noop_yields.store(streak, Ordering::Relaxed);
                NoopYieldAction::Yield
            } else {
                activity.noop_yields.store(0, Ordering::Relaxed);
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP)
            }
        }
        HostContentionTier::SeverelyOversubscribed => {
            if streak <= NOOP_YIELD_SEVERE_YIELD_END {
                activity.noop_yields.store(streak, Ordering::Relaxed);
                NoopYieldAction::Yield
            } else if streak <= NOOP_YIELD_SEVERE_SHORT_SLEEP_END {
                activity.noop_yields.store(streak, Ordering::Relaxed);
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP)
            } else {
                let clamped = NOOP_YIELD_SEVERE_SHORT_SLEEP_END + 1;
                if prev < clamped {
                    activity.noop_yields.store(clamped, Ordering::Relaxed);
                }
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP_LONG)
            }
        }
        HostContentionTier::TightlyMatched | HostContentionTier::Roomy => {
            if streak <= NOOP_YIELD_SPIN_END {
                activity.noop_yields.store(streak, Ordering::Relaxed);
                NoopYieldAction::Spin
            } else if streak <= NOOP_YIELD_YIELD_END {
                activity.noop_yields.store(streak, Ordering::Relaxed);
                NoopYieldAction::Yield
            } else {
                let clamped = NOOP_YIELD_YIELD_END + 1;
                if prev < clamped {
                    activity.noop_yields.store(clamped, Ordering::Relaxed);
                }
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP)
            }
        }
    }
}

#[cfg(windows)]
fn sleep_noop_yield_backoff(duration: Duration) {
    thread_local! {
        static NOOP_YIELD_TIMER: ryujinx_common::system_interop::HighResSleepTimer =
            ryujinx_common::system_interop::HighResSleepTimer::new();
    }
    NOOP_YIELD_TIMER.with(|timer| timer.sleep(duration));
}

#[cfg(not(windows))]
fn sleep_noop_yield_backoff(duration: Duration) {
    thread::sleep(duration);
}

/// Back off after a `svcSleepThread(<= 0)` that left the caller running because
/// no sibling could take its core.
///
/// Uses a cheap monotonic clamped streak counter (`noop_yields`) with zero
/// per-call clock reads:
/// - On severely oversubscribed hosts (`host_threads <= guest_cores`):
///   `1..=3` immediately call `thread::yield_now()` so `GPU.MainThread`,
///   `gal-render`, and `vk-readback-ret` are never starved; `4..=15` sleep
///   `50 us`; `>= 16` clamp at `100 us` sleep (`HighResSleepTimer` on Windows,
///   avoiding 1-2 ms `Sleep(1)` rounding; `thread::sleep` on Unix).
/// - On hosts with spare cores (`host_threads > guest_cores`):
///   `1..=8` return immediately, `9..=48` yield, and `>= 49` clamp at `50 us`
///   sleep without sawtooth-resetting back to `0`.
///
/// When `lend_core` is `Some((notify, tid))` (user preemption enabled), lends
/// the caller's `CoreSlot` unconditionally around `Sleep` and only when
/// `has_unselected_runnable` is set around `Yield` (avoiding two unnecessary
/// `SeqCst` CAS ops when no runnable sibling waits for a core). Callers MUST
/// check `activity.held_core == NO_HELD_CORE` and `activity.sched_flags != 0`
/// afterward and re-acquire/park cleanly if preempted.
///
/// Returns the intentional yield/sleep backoff duration in nanoseconds when
/// `prof_enabled` is `true` (so CPU profiling attributes it to `svc_park_ns`
/// instead of active `CPU_PROF_SVC_NS`), or `0` otherwise.
fn back_off_noop_yield(
    activity: &ThreadActivityState,
    tier: HostContentionTier,
    prof_enabled: bool,
    lend_core: Option<(&SchedNotify, ThreadId)>,
) -> u64 {
    match advance_noop_yield_streak(activity, tier) {
        NoopYieldAction::Spin => 0,
        NoopYieldAction::Yield => {
            let t0 = prof_enabled.then(Instant::now);
            let should_lend = lend_core
                .filter(|(notify, _)| notify.has_unselected_runnable.load(Ordering::Relaxed));
            if let Some((notify, tid)) = should_lend {
                lend_held_core(notify, tid, activity);
            }
            thread::yield_now();
            if let Some((notify, tid)) = should_lend {
                reclaim_lent_core(notify, tid, activity);
            }
            t0.map_or(0, |s| {
                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
            })
        }
        NoopYieldAction::Sleep(duration) => {
            let t0 = prof_enabled.then(Instant::now);
            if let Some((notify, tid)) = lend_core {
                lend_held_core(notify, tid, activity);
            }
            sleep_noop_yield_backoff(duration);
            if let Some((notify, tid)) = lend_core {
                reclaim_lent_core(notify, tid, activity);
            }
            t0.map_or(0, |s| {
                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
            })
        }
    }
}

#[inline]
fn store_bool_if_changed(slot: &AtomicBool, val: bool) {
    if slot.load(Ordering::Relaxed) != val {
        slot.store(val, Ordering::Release);
    }
}

/// Publish cooperative-yield hints to `notify` while minimizing cross-core
/// cache-line writes: `has_same_prio_sibling` and `can_yield_to_any_noop` only
/// touch cores in `touched_mask` (broadcasting `can_yield_to_any_noop` to all
/// cores only when `has_unselected` actually toggles), and
/// `has_eligible_yield_neg1` is updated only once `publish_yield_neg1` is
/// enabled and only for cores whose bit changed.
fn publish_yield_hints(
    notify: &SchedNotify,
    hints: &SchedulerYieldHints,
    touched_mask: u8,
    publish_yield_neg1: bool,
) {
    let prev_has_unselected = notify.has_unselected_runnable.load(Ordering::Relaxed);
    let unselected_toggled = prev_has_unselected != hints.has_unselected;
    if unselected_toggled {
        notify
            .has_unselected_runnable
            .store(hints.has_unselected, Ordering::Release);
        for (core_notify, &noop) in notify.cores.iter().zip(hints.yield_to_any_noop.iter()) {
            store_bool_if_changed(&core_notify.can_yield_to_any_noop, noop);
        }
    }
    let mut new_unselected_mask: u8 = 0;
    for (c, &unselected) in hints.has_unselected_for_core.iter().enumerate() {
        if unselected {
            new_unselected_mask |= 1u8 << c;
        }
    }
    let prev_unselected_mask = notify.has_unselected_for_core_mask.load(Ordering::Relaxed);
    let mut diff_unselected = prev_unselected_mask ^ new_unselected_mask;
    if diff_unselected != 0 {
        notify
            .has_unselected_for_core_mask
            .store(new_unselected_mask, Ordering::Relaxed);
        while diff_unselected != 0 {
            let c = diff_unselected.trailing_zeros() as usize;
            diff_unselected &= diff_unselected - 1;
            if c < MAX_GUEST_CORES {
                notify.cores[c]
                    .has_unselected_for_core
                    .store(hints.has_unselected_for_core[c], Ordering::SeqCst);
            }
        }
    }
    if publish_yield_neg1 {
        let mut new_neg1_mask: u8 = 0;
        for (c, &elig) in hints.eligible_yield_neg1.iter().enumerate() {
            if elig {
                new_neg1_mask |= 1u8 << c;
            }
        }
        let prev_neg1_mask = notify.eligible_yield_neg1_mask.load(Ordering::Relaxed);
        let mut diff_neg1 = prev_neg1_mask ^ new_neg1_mask;
        if diff_neg1 != 0 {
            notify
                .eligible_yield_neg1_mask
                .store(new_neg1_mask, Ordering::Relaxed);
            while diff_neg1 != 0 {
                let c = diff_neg1.trailing_zeros() as usize;
                diff_neg1 &= diff_neg1 - 1;
                if c < MAX_GUEST_CORES {
                    notify.cores[c]
                        .has_eligible_yield_neg1
                        .store(hints.eligible_yield_neg1[c], Ordering::Release);
                }
            }
        }
    }
    let mut tm = touched_mask;
    while tm != 0 {
        let c = tm.trailing_zeros() as usize;
        tm &= tm - 1;
        store_bool_if_changed(&notify.cores[c].has_same_prio_sibling, hints.same_prio[c]);
        if !unselected_toggled {
            store_bool_if_changed(
                &notify.cores[c].can_yield_to_any_noop,
                hints.yield_to_any_noop[c],
            );
        }
    }
}

/// Re-run the Horizon priority scheduler under an already-held `kernel` lock,
/// publish any changed core selections and per-dirty-core lock-free yield hints
/// to `notify`, zero outgoing threads' JIT counters for immediate preemption,
/// and return the stack-allocated list of host threads + `CoreSlot`
/// notifications to dispatch AFTER dropping `kernel.lock()` and releasing any
/// relinquished `CoreSlot`.
///
/// Reads [`ThreadActivityState`] directly from `KThread::host_data` (zero
/// `PlRwLock` reads and zero `Arc::clone`/`Arc::drop` inside `kernel.lock()`)
/// and always queues newly selected parked threads for atomic
/// `PARK_PARKED -> PARK_WAKING` wakeup.
#[must_use]
#[allow(clippy::too_many_lines)]
fn reconcile_schedule_locked(kernel: &mut KernelContext, notify: &SchedNotify) -> PendingUnparks {
    if kernel.sched_dirty_cores() == 0 {
        return PendingUnparks::empty();
    }
    let (selected, touched_mask) = kernel.select_scheduled_threads_dirty();
    let compute_neg1 = notify.has_seen_yield_neg1.load(Ordering::Relaxed);
    let hints = kernel.scheduler_yield_hints_dirty(&selected, touched_mask, compute_neg1);
    publish_yield_hints(notify, &hints, touched_mask, compute_neg1);
    let mut unparks = PendingUnparks::empty();
    // Evict any directly shard-parked (`BS_PARKED_SHARD`) thread on a core
    // that now has an unselected runnable thread waiting for it, even when
    // `changed_mask == 0`. Dekker pair: `publish_yield_hints` already stored
    // `cores[c].has_unselected_for_core = true` (`SeqCst`); loading
    // `act.shard_parked` (`SeqCst`) here pairs with the waiter's
    // `shard_parked.store(true, SeqCst)` -> `has_unselected_for_core.load(SeqCst)`.
    if hints.has_unselected {
        for (c, &has_unselected_c) in hints.has_unselected_for_core.iter().enumerate() {
            if !has_unselected_c {
                continue;
            }
            let Some(sel_tid) = selected[c] else {
                continue;
            };
            let Some(act) = kernel
                .thread_host_data(sel_tid)
                .and_then(|d| d.downcast_ref::<ThreadActivityState>())
            else {
                continue;
            };
            if act.shard_parked.load(Ordering::SeqCst) {
                act.sched_flags
                    .fetch_or(SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
                if act.host_thread.get().is_some() {
                    unparks.push(sel_tid);
                }
            }
        }
    }
    let mut prev_selected = [NO_SELECTED_TID; MAX_GUEST_CORES];
    let mut changed_mask: u8 = 0;
    let mut tm = touched_mask;
    while tm != 0 {
        let c = tm.trailing_zeros() as usize;
        tm &= tm - 1;
        let prev = notify.cores[c].selected.load(Ordering::Relaxed);
        let next = selected[c].unwrap_or(NO_SELECTED_TID);
        prev_selected[c] = prev;
        if prev != next {
            notify.cores[c].selected.store(next, Ordering::SeqCst);
            changed_mask |= 1u8 << c;
        }
    }
    if changed_mask == 0 {
        return unparks;
    }
    // Mark threads that lost their core and are no longer selected on any core,
    // and zero their JIT sync counter so they yield at the very next back-edge.
    // Also evict any directly shard-parked thread preempted off its core.
    let mut out_mask = changed_mask;
    while out_mask != 0 {
        let c = out_mask.trailing_zeros() as usize;
        out_mask &= out_mask - 1;
        let prev_tid = prev_selected[c];
        if prev_tid != NO_SELECTED_TID && !selected.contains(&Some(prev_tid)) {
            if let Some(act) = kernel
                .thread_host_data(prev_tid)
                .and_then(|d| d.downcast_ref::<ThreadActivityState>())
            {
                act.sched_flags
                    .fetch_or(SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
                act.zero_jit_counter();
                if act.shard_parked.load(Ordering::SeqCst) {
                    act.sched_flags
                        .fetch_or(SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
                    if act.host_thread.get().is_some() {
                        unparks.push(prev_tid);
                    }
                }
            }
        }
    }
    // Update incoming threads' `sched_flags` BEFORE the `SeqCst` fence so both
    // `cores[c].selected` and `sched_flags` are visible to any thread whose
    // `park_state.store(PARK_PARKED, SeqCst)` orders after the fence.
    let mut candidates: [Option<(ThreadId, &ThreadActivityState)>; MAX_GUEST_CORES] =
        [None; MAX_GUEST_CORES];
    let mut cand_len = 0usize;
    let mut in_mask = changed_mask;
    while in_mask != 0 {
        let target_core = in_mask.trailing_zeros() as usize;
        in_mask &= in_mask - 1;
        let Some(tid) = selected[target_core] else {
            continue;
        };
        let Some(act) = kernel
            .thread_host_data(tid)
            .and_then(|d| d.downcast_ref::<ThreadActivityState>())
        else {
            continue;
        };
        let held = act.held_core.load(Ordering::SeqCst);
        if usize::from(held) < MAX_GUEST_CORES && usize::from(held) != target_core {
            act.sched_flags
                .fetch_or(SCHED_FLAG_MIGRATE, Ordering::SeqCst);
            act.zero_jit_counter();
            if act.shard_parked.load(Ordering::SeqCst) {
                act.sched_flags
                    .fetch_or(SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
                if act.host_thread.get().is_some() {
                    unparks.push(tid);
                }
            }
        }
        let prev = act
            .sched_flags
            .fetch_and(!SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
        if (prev & SCHED_FLAG_ACTIVITY_PAUSE) == 0 && act.host_thread.get().is_some() {
            candidates[cand_len] = Some((tid, act));
            cand_len += 1;
        }
    }
    // No extra `fence(SeqCst)` is needed here: under the C++20/Rust memory
    // model's single total order `S` of `SeqCst` operations, every preceding
    // selection/flag write (`cores[c].selected.store(SeqCst)`,
    // `sched_flags.fetch_or(SeqCst)`, `sched_flags.fetch_and(SeqCst)`) and
    // every subsequent waiter/park load (`core_slots[c].waiters.load(SeqCst)`,
    // `act.park_state.load(SeqCst)`) is ALREADY `Ordering::SeqCst`, which
    // directly closes both Dekker pairs:
    //  1. `acquire_occupied_core_slot`: `waiters.fetch_add(1, SeqCst)` -> `selected.load(SeqCst)`
    //  2. `micro_spin_and_park`: `park_state.store(PARK_PARKED, SeqCst)` -> `sched_flags`/`selected` (`SeqCst`)
    let mut cm = changed_mask;
    while cm != 0 {
        let c = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        if notify.core_slots[c].waiters.load(Ordering::SeqCst) != 0 {
            unparks.core_notify_mask |= 1u8 << c;
        }
    }
    for &(tid, act) in candidates.iter().take(cand_len).flatten() {
        // Fast skip when not `PARK_PARKED`: any later `PARK_PARKED` store
        // orders after our `SeqCst` fence and observes `selected` +
        // `sched_flags`; `PARK_WAKING` means another waker already claimed it.
        if act.park_state.load(Ordering::SeqCst) != PARK_PARKED {
            continue;
        }
        unparks.push(tid);
    }
    unparks
}

/// Number of `parking_lot::RwLock` shards partitioning [`JitTables::l2`] so
/// background Tier-1 publishes never stall unrelated guest cores.
const JIT_L2_SHARDS: usize = 16;

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn jit_l2_shard_index(pc: u64) -> usize {
    ((pc >> 4) & (JIT_L2_SHARDS as u64 - 1)) as usize
}

/// Shared 16-shard L2 JIT function table (Tier-0 entries upgraded in-place to Tier-1).
type JitL2Cache = Arc<[PlRwLock<CompiledFunctions>; JIT_L2_SHARDS]>;

/// Compiled functions by `(pc, is_thumb)`.
type CompiledFunctions = HashMap<(u64, bool), CompiledEntry>;

/// One function in [`JitTables::l2`].
struct CompiledEntry {
    func: Arc<TranslatedFunction>,
    /// Counts Tier-0 executions if the function is outside the [`FastJitTable`].
    hits: Tier0Hits,
}

/// Freshly compiled guest code that is not yet visible to other threads.
struct CompiledGuestCode {
    func: TranslatedFunction,
    /// [`GuestImage::hash_code`] of the guest code `func` was compiled from, or
    /// `None` if `func` must not be written to the on-disk cache.
    guest_hash: Option<u64>,
}

/// Guest address range `[start, end)` that `func`, entered at `pc`, was compiled
/// from. Backward branches put part of a function below its entry point.
fn guest_span(pc: u64, func: &TranslatedFunction) -> (u64, u64) {
    let start = if func.guest_start() == 0 {
        pc
    } else {
        func.guest_start()
    };
    (start, start.saturating_add(func.guest_size().max(4)))
}

/// Guest pages (4 KiB) by which [`CodeMap`] finds compiled functions.
const CODE_PAGE_SHIFT: u32 = 12;

/// The guest code `[start, end)` that the function `key` was compiled from.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CodeSpan {
    key: (u64, bool),
    start: u64,
    end: u64,
}

impl CodeSpan {
    fn new(key: (u64, bool), func: &TranslatedFunction) -> Self {
        let (start, end) = guest_span(key.0, func);
        Self { key, start, end }
    }

    const fn pages(&self) -> std::ops::RangeInclusive<u64> {
        (self.start >> CODE_PAGE_SHIFT)..=((self.end - 1) >> CODE_PAGE_SHIFT)
    }
}

/// Reverse map from guest code to the functions compiled from it, so that an
/// invalidation finds what it has to evict without searching [`JitTables::l2`].
#[derive(Default)]
struct CodeMap {
    /// Every function of `l2`, listed in each guest page it has code in.
    pages: HashMap<u64, Vec<CodeSpan>>,
    /// Ranges behind the latest [`JitTables::epoch`] bumps.
    invalidated: InvalidationLog,
}

impl CodeMap {
    fn insert(&mut self, span: CodeSpan) {
        for page in span.pages() {
            self.pages.entry(page).or_default().push(span);
        }
    }

    fn remove(&mut self, span: CodeSpan) {
        for page in span.pages() {
            let Some(spans) = self.pages.get_mut(&page) else {
                continue;
            };
            if let Some(index) = spans.iter().position(|&other| other == span) {
                spans.swap_remove(index);
            }
            if spans.is_empty() {
                self.pages.remove(&page);
            }
        }
    }

    /// The functions with code in `[start, end)`, each listed once.
    fn overlapping(&self, start: u64, end: u64) -> Vec<CodeSpan> {
        let (first, last) = (start >> CODE_PAGE_SHIFT, (end - 1) >> CODE_PAGE_SHIFT);
        let mut found = Vec::new();
        let mut search = |page: u64, spans: &[CodeSpan]| {
            found.extend(spans.iter().filter(|span| {
                // A function in several of these pages counts in its first one.
                span.start < end
                    && span.end > start
                    && page == first.max(span.start >> CODE_PAGE_SHIFT)
            }));
        };
        if last - first < self.pages.len() as u64 {
            for page in first..=last {
                if let Some(spans) = self.pages.get(&page) {
                    search(page, spans);
                }
            }
        } else {
            for (&page, spans) in &self.pages {
                if (first..=last).contains(&page) {
                    search(page, spans);
                }
            }
        }
        found
    }
}

/// Invalidated ranges remembered by an [`InvalidationLog`].
const INVALIDATION_LOG_LEN: usize = 256;

/// The latest invalidated guest ranges, so that a guest that keeps generating
/// code (`IC IVAU` arrives per cache line) only voids compiles of that code.
#[derive(Default)]
struct InvalidationLog {
    /// `(epoch, start, end)`, oldest first.
    ranges: VecDeque<(u64, u64, u64)>,
    /// Epoch of the last range dropped from the front.
    forgotten: u64,
}

impl InvalidationLog {
    fn push(&mut self, epoch: u64, start: u64, end: u64) {
        match self.ranges.back_mut() {
            Some(last) if last.2 == start => (last.0, last.2) = (epoch, end),
            _ => self.ranges.push_back((epoch, start, end)),
        }
        if self.ranges.len() > INVALIDATION_LOG_LEN {
            if let Some((epoch, ..)) = self.ranges.pop_front() {
                self.forgotten = epoch;
            }
        }
    }

    /// Whether `[start, end)` may have been invalidated since `epoch`.
    fn overlaps_since(&self, epoch: u64, (start, end): (u64, u64)) -> bool {
        self.forgotten > epoch
            || self
                .ranges
                .iter()
                .any(|&(at, from, to)| at > epoch && from < end && to > start)
    }
}

/// What the background Tier-1 compilers are up against right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier1Phase {
    /// The hot code is not optimized yet: catch up as fast as possible.
    ColdStart,
    /// The cache was warm and the game is booting.
    WarmBoot,
    /// The game runs and what is hot has been optimized, bar new code.
    Steady,
}

/// Shared pacing state coordinating Tier-1 promotion thresholds, duty-cycle
/// throttling, and cold-start catchup workers across guest threads and
/// background Tier-1 compilers.
struct Tier1Pacing {
    host_threads: usize,
    started: Instant,
    /// `true` while the session catches up on hot code that no warm PPTC cache
    /// provided. See [`maybe_finish_cold_start`](Self::maybe_finish_cold_start).
    cold_start: AtomicBool,
    /// [`tier1_promote_hits`] as of now, read whenever Tier-0 code is dispatched.
    promote_hits: AtomicU32,
    /// Number of Tier-1 promotion requests currently queued in the channel.
    pending: AtomicUsize,
    /// Total Tier-1 functions processed this session.
    completed: AtomicUsize,
    /// Cumulative Tier-1 compile time (ns) spent while `!is_cold_start()`.
    warm_compile_ns: AtomicU64,
    /// Monotonic timestamp (ns) when warm-mode budget tracking began (`0` while
    /// still in cold start).
    warm_started_ns: AtomicU64,
}

impl Tier1Pacing {
    fn new(host_threads: usize, cold_start: bool) -> Self {
        let warm_started = if cold_start {
            0
        } else {
            monotonic_elapsed_ns().max(1)
        };
        Self {
            host_threads,
            started: Instant::now(),
            cold_start: AtomicBool::new(cold_start),
            promote_hits: AtomicU32::new(tier1_promote_hits(host_threads, cold_start)),
            pending: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            warm_compile_ns: AtomicU64::new(0),
            warm_started_ns: AtomicU64::new(warm_started),
        }
    }

    #[inline]
    fn is_cold_start(&self) -> bool {
        self.cold_start.load(Ordering::Relaxed)
    }

    /// Records a Tier-1 compile duration (ns) toward the warm constrained
    /// budget when not in cold start.
    #[inline]
    fn record_compile_ns(&self, elapsed_ns: u64) {
        if !self.is_cold_start() {
            self.warm_compile_ns
                .fetch_add(elapsed_ns, Ordering::Relaxed);
        }
    }

    /// Refilling warm constrained compile-time budget (ns) at `warm_elapsed_ns`
    /// since warm mode started: an initial burst plus continuous steady refill.
    #[inline]
    const fn warm_budget_allowed_ns(warm_elapsed_ns: u64) -> u64 {
        TIER1_WARM_CONSTRAINED_BUDGET_NS
            .saturating_add(warm_elapsed_ns / TIER1_WARM_CONSTRAINED_REFILL_DIV)
    }

    /// Whether a warm constrained host (`host_threads <= 8 && !is_cold_start()`)
    /// has temporarily used its refilling Tier-1 compile budget at
    /// `warm_elapsed_ns` after entering warm mode.
    #[inline]
    fn warm_budget_exhausted_at(&self, warm_elapsed_ns: u64) -> bool {
        self.host_threads <= TIER1_CONSTRAINED_HOST_THREADS
            && !self.is_cold_start()
            && self.warm_compile_ns.load(Ordering::Relaxed)
                >= Self::warm_budget_allowed_ns(warm_elapsed_ns)
    }

    /// Whether a warm constrained host (`host_threads <= 8 && !is_cold_start()`)
    /// is currently paused waiting for its refilling Tier-1 compile budget.
    #[inline]
    fn warm_budget_exhausted(&self) -> bool {
        if self.host_threads > TIER1_CONSTRAINED_HOST_THREADS || self.is_cold_start() {
            return false;
        }
        let started = self.warm_started_ns.load(Ordering::Acquire);
        let warm_elapsed = if started == 0 {
            0
        } else {
            monotonic_elapsed_ns().saturating_sub(started)
        };
        self.warm_budget_exhausted_at(warm_elapsed)
    }

    fn set_cold_start(&self, cold: bool) {
        if !cold && self.warm_started_ns.load(Ordering::Acquire) == 0 {
            let _ = self.warm_started_ns.compare_exchange(
                0,
                monotonic_elapsed_ns().max(1),
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
        self.cold_start.store(cold, Ordering::Release);
        self.promote_hits.store(
            tier1_promote_hits(self.host_threads, cold),
            Ordering::Release,
        );
    }

    /// Tier-0 executions after which a function currently requests promotion.
    #[inline]
    fn promote_hits(&self) -> u32 {
        self.promote_hits.load(Ordering::Relaxed)
    }

    #[inline]
    fn on_enqueued(&self) {
        self.pending.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn on_dequeued(&self) {
        let mut cur = self.pending.load(Ordering::Relaxed);
        while cur > 0 {
            match self.pending.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    #[inline]
    fn pending_backlog(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }

    /// Time since the session started.
    fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Ends the cold start, `elapsed` into the session, once:
    /// - PPTC is enabled, at least one background checkpoint has landed, and
    ///   the pending backlog is below [`TIER1_DEEP_BACKLOG`]; or
    /// - PPTC is disabled, at least [`TIER1_COLD_MIN_COMPLETED_NO_PPTC`]
    ///   Tier-1 compiles have finished, and the queue has drained to zero; or
    /// - it has lasted [`TIER1_COLD_START_MAX`].
    fn maybe_finish_cold_start(&self, has_pptc: bool, checkpoints: u32, elapsed: Duration) {
        if !self.is_cold_start() {
            return;
        }
        let pending = self.pending_backlog();
        let caught_up = if has_pptc {
            checkpoints > 0 && pending < TIER1_DEEP_BACKLOG
        } else {
            self.completed.load(Ordering::Relaxed) >= TIER1_COLD_MIN_COMPLETED_NO_PPTC
                && pending == 0
        };
        if caught_up || elapsed >= TIER1_COLD_START_MAX {
            self.set_cold_start(false);
        }
    }

    fn on_completed(&self) {
        self.completed.fetch_add(1, Ordering::Relaxed);
    }

    /// The phase that the session is in, `elapsed` after it started.
    fn phase(&self, elapsed: Duration) -> Tier1Phase {
        if self.is_cold_start() {
            Tier1Phase::ColdStart
        } else if elapsed < TIER1_WARM_BOOT_GRACE {
            Tier1Phase::WarmBoot
        } else {
            Tier1Phase::Steady
        }
    }

    /// Whether Tier-1 workers may compile at full speed, `elapsed` into the session.
    fn may_burst(&self, elapsed: Duration) -> bool {
        tier1_may_burst(
            self.host_threads,
            self.phase(elapsed),
            self.pending_backlog(),
        )
    }
}

/// The compiled-code lookup tables shared by all threads.
///
/// Both tables change only under the `code` lock (taken before the `l2` shard's),
/// and every change made for a compile first checks under that same lock that its
/// guest code was not invalidated since the compile began. An invalidation bumps
/// `epoch` and evicts from both tables in one such critical section, so code
/// compiled from replaced guest instructions can never reappear in either table.
#[derive(Clone)]
struct JitTables {
    /// Compiled functions (Tier-0 entries are upgraded in place to Tier-1).
    l2: JitL2Cache,
    /// Optional lock-free direct-indexed 64-bit dispatch table mirroring `l2`.
    fast: Option<Arc<FastJitTable>>,
    /// Monotonic invalidation epoch bumped whenever guest code changes (`IC IVAU`,
    /// `ldr:ro` `LoadNro`/`UnloadNro`, cheats) so in-flight compiles discard
    /// stale code.
    epoch: Arc<AtomicU64>,
    /// Bumped after a function is evicted, so every guest thread flushes its
    /// private L1 JIT cache. Most invalidations (fresh JIT output, newly loaded
    /// modules) evict nothing and leave it alone.
    l1_epoch: Arc<AtomicU64>,
    /// Guest code that `l2` was compiled from, and what was invalidated of it.
    code: Arc<Mutex<CodeMap>>,
    /// Deduplication set for pending/completed Tier-1 promotion requests.
    tier1_queued: Arc<Mutex<HashSet<(u64, bool)>>>,
    /// Shared cold-start / backlog-aware Tier-1 pacing state.
    tier1_pacing: Arc<Tier1Pacing>,
    /// On-disk cache that new static-image functions are recorded for.
    pptc: Option<Arc<PptcStore>>,
}

/// Maximum pending Tier-1 compilation requests held in [`Tier1Queue`].
const TIER1_QUEUE_CAP: usize = 4096;

struct Tier1QueueState {
    entries: Vec<(u16, (u64, bool))>,
    closed: bool,
}

enum Tier1Pop {
    Item((u64, bool)),
    Timeout,
    Closed,
}

/// Bounded priority queue feeding background Tier-1 JIT workers, re-ranked on
/// pop from live per-epoch [`Tier0Hits`] counts so the hottest functions always
/// compile first rather than tying at threshold and popping by PC order.
struct Tier1Queue {
    state: Mutex<Tier1QueueState>,
    cv: Condvar,
}

impl Tier1Queue {
    fn new() -> Self {
        Self {
            state: Mutex::new(Tier1QueueState {
                entries: Vec::with_capacity(TIER1_QUEUE_CAP),
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn try_push(&self, priority: u16, key: (u64, bool)) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed || state.entries.len() >= TIER1_QUEUE_CAP {
            drop(state);
            return false;
        }
        state.entries.push((priority, key));
        drop(state);
        self.cv.notify_one();
        true
    }

    fn pop_best_locked(
        entries: &mut Vec<(u16, (u64, bool))>,
        live_hits: &impl Fn((u64, bool)) -> u16,
    ) -> Option<(u64, bool)> {
        if entries.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_prio = 0u16;
        for (idx, (stored_prio, key)) in entries.iter_mut().enumerate() {
            *stored_prio = live_hits(*key).max(*stored_prio);
            if idx == 0 || *stored_prio > best_prio {
                best_idx = idx;
                best_prio = *stored_prio;
            }
        }
        Some(entries.swap_remove(best_idx).1)
    }

    #[cfg(test)]
    fn pop_timeout(&self, timeout: Duration) -> Tier1Pop {
        self.pop_timeout_ranked(timeout, |_| 0)
    }

    #[allow(clippy::significant_drop_tightening)]
    fn pop_timeout_ranked(
        &self,
        timeout: Duration,
        live_hits: impl Fn((u64, bool)) -> u16,
    ) -> Tier1Pop {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(key) = Self::pop_best_locked(&mut state.entries, &live_hits) {
            return Tier1Pop::Item(key);
        }
        if state.closed {
            return Tier1Pop::Closed;
        }
        let (mut state, _) = self
            .cv
            .wait_timeout(state, timeout)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(key) = Self::pop_best_locked(&mut state.entries, &live_hits) {
            return Tier1Pop::Item(key);
        }
        if state.closed {
            Tier1Pop::Closed
        } else {
            Tier1Pop::Timeout
        }
    }

    /// Marks the queue closed and wakes every waiting or paused Tier-1 worker.
    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        drop(state);
        self.cv.notify_all();
    }

    /// Pauses for up to `duration`, waking immediately if [`Self::close`] runs
    /// during teardown so joining Tier-1 workers never stalls on steady-state pacing.
    fn sleep_unless_closed(&self, duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let deadline = Instant::now() + duration;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !state.closed {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, wait_res) = self
                .cv
                .wait_timeout(state, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if wait_res.timed_out() {
                break;
            }
        }
        drop(state);
    }
}

impl JitTables {
    fn new(fast: Option<Arc<FastJitTable>>, pptc: Option<Arc<PptcStore>>) -> Self {
        Self {
            l2: Arc::new(std::array::from_fn(|_| {
                PlRwLock::new(HashMap::with_capacity(512))
            })),
            fast,
            epoch: Arc::new(AtomicU64::new(0)),
            l1_epoch: Arc::new(AtomicU64::new(0)),
            code: Arc::new(Mutex::new(CodeMap::default())),
            tier1_queued: Arc::new(Mutex::new(HashSet::with_capacity(8192))),
            tier1_pacing: Arc::new(Tier1Pacing::new(host_thread_count(), true)),
            pptc,
        }
    }

    /// Copies `func`, the entry of `l2` for `key`, into the fast table.
    ///
    /// Borrows the locked shard map so that this cannot be done after unlocking
    /// it: a stale write would bring back an evicted function, or Tier-0 code
    /// that was just upgraded and is not going to be promoted again.
    fn mirror(&self, l2: &CompiledFunctions, key: (u64, bool), func: &Arc<TranslatedFunction>) {
        debug_assert!(
            l2.get(&key)
                .is_some_and(|entry| Arc::ptr_eq(&entry.func, func))
        );
        let (pc, is_thumb) = key;
        if let Some(ref fast) = self.fast {
            if !is_thumb {
                fast.insert(pc, func.func(), func.high_cq());
            }
        }
    }

    /// Looks up a compiled function and makes sure the fast table has it too.
    fn find(&self, key: (u64, bool)) -> Option<Arc<TranslatedFunction>> {
        let l2 = self.l2[jit_l2_shard_index(key.0)].read();
        let found = l2.get(&key).map(|entry| Arc::clone(&entry.func));
        if let Some(ref func) = found {
            self.mirror(&l2, key, func);
        }
        drop(l2);
        found
    }

    /// [`find`](Self::find) for a caller about to run the function: also counts
    /// the execution of Tier-0 code, returning its count (`0` for Tier-1 code).
    fn find_to_run(&self, key: (u64, bool)) -> Option<(Arc<TranslatedFunction>, u32)> {
        let l2 = self.l2[jit_l2_shard_index(key.0)].read();
        let found = l2.get(&key).map(|entry| {
            self.mirror(&l2, key, &entry.func);
            let hits = if entry.func.high_cq() {
                0
            } else {
                self.fast_hits(key)
                    .unwrap_or(&entry.hits)
                    .record(current_tier0_hit_epoch())
            };
            (Arc::clone(&entry.func), hits)
        });
        drop(l2);
        found
    }

    /// The hit counter of `key` in the fast table, if that covers it.
    fn fast_hits(&self, (pc, is_thumb): (u64, bool)) -> Option<&Tier0Hits> {
        self.fast
            .as_ref()
            .filter(|_| !is_thumb)
            .and_then(|fast| fast.hits(pc))
    }

    /// Runs `f` on the Tier-0 hit counter of `key`: in the fast table if that
    /// covers it, otherwise in its L2 entry.
    fn with_hits<R>(&self, key: (u64, bool), f: impl FnOnce(&Tier0Hits) -> R) -> Option<R> {
        if let Some(hits) = self.fast_hits(key) {
            return Some(f(hits));
        }
        let l2 = self.l2[jit_l2_shard_index(key.0)].read();
        l2.get(&key).map(|entry| f(&entry.hits))
    }

    /// Live Tier-0 executions of `key` in this epoch, to rank its promotion by.
    fn current_tier0_hits(&self, key: (u64, bool)) -> u16 {
        self.with_hits(key, |hits| hits.current(current_tier0_hit_epoch()))
            .unwrap_or(0)
    }

    /// Total compiled functions across all 16 L2 shards.
    fn l2_len(&self) -> usize {
        self.l2.iter().map(|shard| shard.read().len()).sum()
    }

    /// Makes `compiled` visible to all threads, unless its guest code changed since
    /// `epoch_before` was read; `compiled` is handed back in that case.
    ///
    /// Returns the function to run, which is the existing entry if `compiled` is
    /// Tier-0 code for a function that already has one.
    fn publish(
        &self,
        key: (u64, bool),
        compiled: CompiledGuestCode,
        epoch_before: u64,
    ) -> Result<Arc<TranslatedFunction>, CompiledGuestCode> {
        let mut code = self.code.lock().expect("jit code map");
        if self.epoch.load(Ordering::Acquire) != epoch_before {
            let span = guest_span(key.0, &compiled.func);
            if code.invalidated.overlaps_since(epoch_before, span) {
                drop(code);
                return Err(compiled);
            }
        }
        let mut l2 = self.l2[jit_l2_shard_index(key.0)].write();
        let existing = l2
            .get(&key)
            .filter(|_| !compiled.func.high_cq())
            .map(|entry| Arc::clone(&entry.func));
        let (func, inserted_for_pptc) = if let Some(existing) = existing {
            self.mirror(&l2, key, &existing);
            (existing, None)
        } else {
            let func = Arc::new(compiled.func);
            self.replace(&mut code, &mut l2, key, &func);
            let record = compiled.guest_hash.map(|h| (Arc::clone(&func), h));
            (func, record)
        };
        drop(l2);
        drop(code);
        if let (Some(pptc), Some((func, guest_hash))) = (&self.pptc, inserted_for_pptc) {
            pptc.record(key, &func, guest_hash);
        }
        Ok(func)
    }

    /// Makes `func` the entry for `key` in `l2`, its locked shard, and updates
    /// the tables derived from that.
    fn replace(
        &self,
        code: &mut CodeMap,
        l2: &mut CompiledFunctions,
        key: (u64, bool),
        func: &Arc<TranslatedFunction>,
    ) {
        let entry = CompiledEntry {
            func: Arc::clone(func),
            hits: Tier0Hits::default(),
        };
        if let Some(old) = l2.insert(key, entry) {
            code.remove(CodeSpan::new(key, &old.func));
        }
        code.insert(CodeSpan::new(key, func));
        self.mirror(l2, key, func);
    }

    /// Evicts every compiled function whose guest code overlaps `[start, end)`.
    ///
    /// Guests flush code they generate or load cache line by cache line, before
    /// any of it was compiled: that only costs a look at the functions in the
    /// same guest page, and disturbs neither the L2 shards nor any L1 cache.
    fn invalidate(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let mut code = self.code.lock().expect("jit code map");
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        code.invalidated.push(epoch, start, end);
        let evicted = code.overlapping(start, end);
        if evicted.is_empty() {
            return;
        }
        for &span in &evicted {
            let (pc, is_thumb) = span.key;
            let mut l2 = self.l2[jit_l2_shard_index(pc)].write();
            l2.remove(&span.key);
            if let Some(fast) = self.fast.as_ref().filter(|_| !is_thumb) {
                fast.invalidate_range(pc, pc.saturating_add(4));
            }
            drop(l2);
            code.remove(span);
        }
        // Only now: a thread that flushed its L1 cache any earlier could still
        // have refilled it from `l2`.
        self.l1_epoch.fetch_add(1, Ordering::AcqRel);
        drop(code);
        let mut queued = self.tier1_queued.lock().expect("tier1_queued");
        for span in &evicted {
            queued.remove(&span.key);
        }
    }
}

/// Compiles the guest function at `key` for either tier.
///
/// For functions that may go to the on-disk cache, also hashes the guest code
/// they came from. The hash is taken from one snapshot that must agree with every
/// instruction word the translator fetched, so a function whose code was patched
/// halfway through is never paired with the hash of the other version.
fn compile_guest_code(
    translator: &Translator,
    image: Option<&GuestImage>,
    is_64bit: bool,
    (pc, is_thumb): (u64, bool),
    high_cq: bool,
    read: &impl Fn(u64) -> Option<u32>,
) -> Result<CompiledGuestCode, TranslateError> {
    let image = image.filter(|image| image.contains(pc));
    let fetched = RefCell::new(Vec::new());
    let logged_read = |addr: u64| {
        let word = read(addr);
        if let (Some(word), true) = (word, image.is_some()) {
            fetched.borrow_mut().push((addr, word));
        }
        word
    };
    let func = if is_64bit {
        translator.translate_function(pc, high_cq, logged_read)?
    } else {
        translator.translate_a32_function(pc, is_thumb, high_cq, logged_read)?
    };
    let guest_hash = image.and_then(|image| {
        image.hash_fetched_code(func.guest_start(), func.guest_size(), &fetched.borrow())
    });
    Ok(CompiledGuestCode { func, guest_hash })
}

/// How often a Tier-0 function is compiled because its guest code keeps changing
/// meanwhile, before the thread runs the result without publishing it.
const TIER0_PUBLISH_ATTEMPTS: u32 = 4;

/// Compiles and publishes a Tier-0 function, starting over whenever its guest code
/// changed during the compile. `None` if `compile` fails.
///
/// A guest that never stops patching the function must not stall this thread, so
/// the last attempt is returned even if it could not be published. That is what a
/// core does that fetched the instructions just before they changed.
fn publish_tier0(
    tables: &JitTables,
    key: (u64, bool),
    mut compile: impl FnMut() -> Option<CompiledGuestCode>,
) -> Option<Arc<TranslatedFunction>> {
    let mut attempt = 1;
    loop {
        let epoch_before = tables.epoch.load(Ordering::Acquire);
        match tables.publish(key, compile()?, epoch_before) {
            Ok(func) => return Some(func),
            Err(stale) if attempt >= TIER0_PUBLISH_ATTEMPTS => {
                // No table has it, so no invalidation will ever evict it: make the
                // caller's L1 cache forget it after this one execution.
                tables.l1_epoch.fetch_add(1, Ordering::AcqRel);
                return Some(Arc::new(stale.func));
            }
            Err(_) => attempt += 1,
        }
    }
}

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
/// guest thread, with fine-grained per-service IPC locking (`Arc<ServerManager>`),
/// kernel, and address space locks (lock order:
/// `service_cell -> kernel -> registry / space -> exit`; no global server lock).
#[derive(Clone)]
struct ThreadedShared {
    /// Eventual-fairness kernel mutex (`parking_lot::Mutex` prevents both
    /// starvation and strict-FIFO OS-scheduler lock convoys under high-rate
    /// Switch 2 synchronization SVCs).
    kernel: Arc<KernelMutex<KernelContext>>,
    /// Immutable process SVC capability bitmask (`0..128`) for lock-free SVC
    /// fast paths (`svcSleepThread`, `svcWaitForAddress`, `svcSignalToAddress`,
    /// `svcArbitrateLock`, `svcGetSystemTick`, `svcSetThreadPriority`).
    permitted_svcs: u128,
    /// Immutable process allowed thread priorities bitmask (`0` = all) for
    /// lock-free no-op `svcSetThreadPriority(SELF, same_prio)`.
    allowed_thread_prios_mask: u64,
    /// Lock-decoupled handle to this process's page table, physical memory
    /// pool, and atomic memory accounting (for zero-`kernel.lock()` memory SVCs).
    process_memory: Option<ProcessMemoryHandle>,
    /// 64-shard address-keyed mutex & condition-variable table for `0x1A..0x1D`.
    sync_table: Arc<SyncTable>,
    /// Shared Dekker-safe atomic waiter-count buckets for lock-free
    /// `svcSignalToAddress(Signal)` fast paths when zero waiters exist.
    arbiter_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
    /// Shared condition-variable waiter buckets for lock-free
    /// `svcSignalProcessWideKey` on a condition variable nobody waits on.
    condvar_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
    /// Lock-free monotonic system tick floor shared by `svcGetSystemTick` so
    /// high-frequency timer queries never contend on `kernel`.
    monotonic_system_tick: Arc<AtomicU64>,
    server: Arc<ServerManager>,
    /// Host hardware concurrency tier relative to guest virtual cores (governs
    /// oversubscription-aware spin and handoff budgets).
    host_contention_tier: HostContentionTier,
    /// The service host's per-tick hooks, run without locking `server`.
    tick_hooks: TickHooks,
    space: Arc<Mutex<HostMappedAddressSpace>>,
    /// Lock-free read/write/atomic view over the guest reservation shared by
    /// `svcSendSyncRequest`, synchronization SVCs, and `KTimeManager`.
    memory_view: ryujinx_cpu::GuestMemoryView,
    /// Set once the process calls `svcSetThreadActivity` (Unity GC) so
    /// non-Unity titles skip 768-byte register snapshots completely.
    has_used_thread_activity: Arc<AtomicBool>,
    /// Number of currently active `svcSetThreadActivity(pause=true)` pauses or
    /// in-flight pause transitions; direct lockless shard-parking pauses only
    /// while non-zero instead of permanently for the rest of the session.
    active_thread_activity_pauses: Arc<AtomicU32>,
    /// Number of dynamically spawned worker threads that have not yet executed
    /// their first blocking SVC (used to skip post-IPC `kernel.lock()` checks
    /// in steady state).
    unblocked_workers: Arc<AtomicU32>,
    exit: Arc<Mutex<ExitState>>,
    /// Set once any thread records a terminal condition; every dispatcher loop
    /// checks it between blocks and unwinds, and parked threads wake and stop.
    stop: Arc<AtomicBool>,
    /// Optional one-shot callback invoked as soon as emulation stops and before
    /// guest host threads are joined (e.g. to initiate GPU shutdown and unblock
    /// guest threads waiting inside host-side IPC/sync calls).
    on_stop: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Ensures `on_stop` executes at most once across concurrent stop paths.
    on_stop_fired: Arc<AtomicBool>,
    /// Set when the frontend pauses emulation (`F5`); guest threads sleep cleanly
    /// between blocks until resumed or stopped.
    pause: Arc<AtomicBool>,
    /// Shared JIT translator & executable code cache across all guest threads
    /// (eliminates per-thread 128 MiB mmaps and duplicate cross-thread compiles).
    translator: Arc<Translator>,
    /// Compiled-code lookup tables shared by guest threads, Tier-1 workers, and
    /// code invalidation.
    jit: JitTables,
    /// Bounded max-heap priority queue feeding background Tier-1 optimizing
    /// compiler workers keyed by per-epoch hit count.
    tier1_queue: Arc<Tier1Queue>,
    /// Per-PC in-flight Tier-0 compilation gates so concurrent guest cores
    /// hitting the same cold PC compile it once instead of racing and leaking
    /// duplicate `JitCache` allocations.
    tier0_inflight: Arc<Tier0InflightMap>,
    /// When the storage medium would have delivered what the guest reads.
    storage_timing: Arc<StorageTiming>,
    /// Scheduler core selection + per-thread activity/unpark notification.
    sched_notify: SchedNotify,
    /// Dense `tid`-indexed cooperative pause & register snapshot table.
    thread_activity: ThreadActivityTable,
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

impl ThreadedShared {
    /// Invokes the optional `on_stop` callback at most once.
    fn fire_on_stop_once(&self) {
        if !self.on_stop_fired.swap(true, Ordering::AcqRel) {
            if let Some(ref cb) = self.on_stop {
                cb();
            }
        }
    }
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

/// Guest-memory-only [`GuestContext`] adapter backed by lock-free
/// [`ryujinx_cpu::GuestMemoryView`] so `KTimeManager` timeout wakeups never
/// contend on `shared.space`.
struct ViewOnlyGuest<'a>(&'a ryujinx_cpu::GuestMemoryView);

impl GuestContext for ViewOnlyGuest<'_> {
    fn read_register(&self, _index: usize) -> u64 {
        0
    }
    fn write_register(&mut self, _index: usize, _value: u64) {}
    fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
        self.0.read_vec(address, len)
    }
    fn write_memory(&mut self, address: u64, data: &[u8]) {
        self.0.write(address, data);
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
    fn atomic_load_u64(&self, address: u64) -> Option<u64> {
        self.0.atomic_load_u64(address)
    }
    fn atomic_load_u32_seqcst(&self, address: u64) -> Option<u32> {
        if (address & 3) != 0 || !self.0.is_mapped(address) {
            return None;
        }
        let ptr = self.0.native_memory_base().wrapping_add(address) as *const AtomicU32;
        // SAFETY: `native_memory_base()` is page-aligned and `address` is 4-byte aligned and mapped.
        Some(u32::from_le(unsafe { (*ptr).load(Ordering::SeqCst) }))
    }
    fn atomic_load_u64_seqcst(&self, address: u64) -> Option<u64> {
        if (address & 7) != 0 || !self.0.is_mapped(address) {
            return None;
        }
        let ptr = self.0.native_memory_base().wrapping_add(address) as *const AtomicU64;
        // SAFETY: `native_memory_base()` is page-aligned and `address` is 8-byte aligned and mapped.
        Some(u64::from_le(unsafe { (*ptr).load(Ordering::SeqCst) }))
    }
}

/// Build the `KTimeManager` worker for a threaded run using lock-free
/// [`ryujinx_cpu::GuestMemoryView`] so timer wakeups never contend on `space`.
fn build_time_manager(
    kernel: &Arc<KernelMutex<KernelContext>>,
    sync_table: &Arc<SyncTable>,
    memory_view: ryujinx_cpu::GuestMemoryView,
    sched_notify: &SchedNotify,
) -> Arc<KTimeManager> {
    struct TimerSyncHooks<'a> {
        kernel: &'a Arc<KernelMutex<KernelContext>>,
        sched_notify: &'a SchedNotify,
        unparks: PendingUnparks,
    }

    impl KernelSyncHooks for TimerSyncHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            let mut kernel_guard = self.kernel.lock();
            f(&mut kernel_guard);
            let more = reconcile_schedule_locked(&mut kernel_guard, self.sched_notify);
            self.unparks.merge(more);
            drop(kernel_guard);
        }

        fn unpark_shard_waiter(&mut self, tid: ThreadId) {
            unpark_thread_if_parked(self.sched_notify, tid);
        }
    }

    let kernel = Arc::clone(kernel);
    let sync_table = Arc::clone(sync_table);
    let stale_sync_table = Arc::clone(&sync_table);
    let sched_notify = sched_notify.clone();
    Arc::new(KTimeManager::new_with_stale_filter(
        move |tid, generation| stale_sync_table.current_wake_gen(tid) != generation,
        move |tid, generation| {
            // A thread woken early leaves its timer behind, so most firings are for
            // waits that already ended; check `SyncTable`'s lock-free `wake_gen`
            // FIRST.
            if sync_table.current_wake_gen(tid) != generation {
                return;
            }
            // Check sharded `0x1C`/`0x34` waits (including directly shard-parked
            // `BS_PARKED_SHARD` and evicting waits whose `WaitResultSlot` has not
            // yet been initialized by `block_sharded_waiter_for_gen`) BEFORE the
            // legacy `WaitResultSlot::generation` filter, strictly preserving
            // lock order `SyncShard -> kernel.lock()`.
            let mut hooks = TimerSyncHooks {
                kernel: &kernel,
                sched_notify: &sched_notify,
                unparks: PendingUnparks::empty(),
            };
            if sync_table
                .try_timeout_for_generation(&mut hooks, tid, generation)
                .is_some()
            {
                hooks.unparks.finish(&sched_notify);
                return;
            }
            let already_ended = sched_notify.get_activity_fast(tid).map_or_else(
                || {
                    sched_notify
                        .get_activity(tid)
                        .is_some_and(|act| act.wait_result.generation() != generation)
                },
                |act| act.wait_result.generation() != generation,
            );
            if already_ended {
                return;
            }
            let mut kernel_guard = kernel.lock();
            // Deliver any host-side service-event signals that arrived before the
            // timer acquired `kernel`, so an already-signalled event (e.g.
            // `AudioRenderer::Start`, vsync, nvdrv) never loses a race to timeout.
            let reconciled = kernel_guard.reconcile_sync_waits();
            let watch_on = SYNC_WATCH.get().is_some_and(|v| !v.is_empty());
            let before = if watch_on {
                kernel_guard.describe_thread_wait(tid)
            } else {
                None
            };
            let mut guest = ViewOnlyGuest(&memory_view);
            let woke = kernel_guard
                .condvar_timeout_with_memory_for_generation(&mut guest, tid, generation);
            if watch_on && before.is_some() {
                let after = kernel_guard.describe_thread_wait(tid);
                eprintln!(
                    "[sync-watch] timeout tid={tid} woke={woke} before={before:?} after={after:?}"
                );
            }
            let unparks = if reconciled || woke {
                reconcile_schedule_locked(&mut kernel_guard, &sched_notify)
            } else {
                PendingUnparks::empty()
            };
            drop(kernel_guard);
            unparks.finish(&sched_notify);
        },
    ))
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
            on_stop,
            pause,
            image_fingerprint,
            pptc_cache_path,
            external_jit_invalidator,
        } = self;
        let memory_base = space.native_memory_base();
        let addr_space_size = space.address_space_size();
        let memory_view = space.memory_view();
        let permitted_svcs = kernel.process_permitted_svcs_mask(pid);
        let allowed_thread_prios_mask = kernel.process_allowed_thread_prios_mask(pid);
        let process_memory = kernel.process_memory_handle(pid);
        let sync_table = kernel.sync_table();
        let arbiter_bucket_counts = kernel.arbiter_bucket_counts();
        let condvar_bucket_counts = kernel.condvar_bucket_counts();
        let kernel = Arc::new(KernelMutex::new(kernel));
        let monotonic_system_tick = Arc::new(AtomicU64::new(0));
        let space = Arc::new(Mutex::new(space));
        let sched_notify = SchedNotify::new();
        let time_manager =
            build_time_manager(&kernel, &sync_table, memory_view.clone(), &sched_notify);
        refresh_tier0_hit_epoch();
        let translator = Arc::new(Translator::new());
        let pptc = pptc_cache_path.map(|base| {
            let id = PptcIdentity {
                image_fp: image_fingerprint,
                build_fp: current_binary_fingerprint(),
            };
            let image = GuestImage {
                memory_base,
                start: image_base,
                end: image_end,
            };
            remove_legacy_pptc(&base);
            let path = pptc_versioned_path(&base, image_fingerprint);
            Arc::new(PptcStore::new(path, id, image))
        });
        let fast_table = FastJitTable::new(image_base, image_end).map(Arc::new);
        let jit = JitTables::new(fast_table, pptc);
        let (pptc_loaded, pptc_tier1_loaded, pptc_status) =
            jit.pptc.as_ref().map_or((0, 0, "disabled"), |store| {
                store.load_and_report(&translator, &jit)
            });
        if jit.pptc.is_some() {
            ryujinx_common::system_interop::trim_process_heap();
        }
        let is_warm_pptc = pptc_is_warm(pptc_loaded, pptc_tier1_loaded);
        jit.tier1_pacing.set_cold_start(!is_warm_pptc);
        let pptc_checkpointer = jit.pptc.as_ref().and_then(|store| {
            PptcCheckpointer::spawn(
                Arc::clone(store),
                Arc::clone(&translator),
                Arc::clone(&stop),
                PptcCheckpointPolicy::for_session(pptc_loaded, is_warm_pptc),
            )
        });
        let tier1_queue = Arc::new(Tier1Queue::new());
        let dynamic_code_ranges: DynamicCodeRanges = Arc::new(std::sync::RwLock::new(Vec::new()));
        server.register_service(
            "jit:u",
            Box::new(crate::jit_service::JitService::new(memory_base)),
        );
        let guest_cores = if title_id >= SWITCH2_TITLE_ID_BASE {
            SWITCH2_GUEST_CORES
        } else {
            GUEST_CORES
        };
        let host_contention_tier = HostContentionTier::classify(host_thread_count(), guest_cores);
        let shared = ThreadedShared {
            kernel,
            permitted_svcs,
            allowed_thread_prios_mask,
            process_memory,
            sync_table,
            arbiter_bucket_counts,
            condvar_bucket_counts,
            monotonic_system_tick,
            tick_hooks: server.tick_hooks(),
            server: Arc::new(server),
            host_contention_tier,
            space,
            memory_view,
            has_used_thread_activity: Arc::new(AtomicBool::new(false)),
            active_thread_activity_pauses: Arc::new(AtomicU32::new(0)),
            unblocked_workers: Arc::new(AtomicU32::new(0)),
            exit: Arc::new(Mutex::new(ExitState::default())),
            stop,
            on_stop,
            on_stop_fired: Arc::new(AtomicBool::new(false)),
            pause,
            translator,
            jit,
            tier1_queue,
            tier0_inflight: Arc::new(Mutex::new(HashMap::new())),
            thread_activity: Arc::clone(&sched_notify.thread_activity),
            storage_timing: Arc::new(StorageTiming::new(storage_timing::STORAGE_BYTES_PER_SECOND)),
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
            let jit = shared.jit.clone();
            let live = JitInvalidatorSlot::Live(Arc::new(move |start, end| {
                jit.invalidate(start, end);
            }));
            let earlier = external_jit_invalidator
                .lock()
                .map(|mut slot| std::mem::replace(&mut *slot, live));
            if let Ok(JitInvalidatorSlot::Pending(ranges)) = earlier {
                for (start, end) in ranges {
                    shared.jit.invalidate(start, end);
                }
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
        let tier1_workers = spawn_tier1_workers(
            &shared.translator,
            &shared.jit,
            &shared.stop,
            is_64bit,
            &read,
            &shared.tier1_queue,
        );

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
            // The kernel owns the hook, and would otherwise keep itself and all
            // guest memory alive after the run.
            let wake_kernel = Arc::downgrade(&shared.kernel);
            let wake_sched = shared.sched_notify.clone();
            let mut kernel_guard = shared.kernel.lock();
            // Zero-hop direct wakeup when `kernel` is uncontended (eliminates
            // the GPU/VSync -> coordinator -> guest thread double context
            // switch), falling back to `coord_wake.notify_event()` without
            // blocking whenever `kernel` is already held.
            kernel_guard.set_event_signal_hook(Arc::new(move || {
                let Some(kernel) = wake_kernel.upgrade() else {
                    return;
                };
                if let Some(mut kernel) = kernel.try_lock() {
                    let unparks = if kernel.reconcile_sync_waits() {
                        reconcile_schedule_locked(&mut kernel, &wake_sched)
                    } else {
                        PendingUnparks::empty()
                    };
                    drop(kernel);
                    unparks.finish(&wake_sched);
                } else {
                    wake_hook.notify_event();
                }
            }));
            kernel_guard.set_defer_guest_signals(true);
            let unparks = reconcile_schedule_locked(&mut kernel_guard, &shared.sched_notify);
            drop(kernel_guard);
            unparks.finish(&shared.sched_notify);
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
            *slot = JitInvalidatorSlot::Closed;
        }
        shared.stop.store(true, Ordering::SeqCst);
        shared.tier1_queue.close();
        shared.sched_notify.notify_all_core_slots();
        for act in shared.thread_activity.read().iter().flatten() {
            if let Some(handle) = act.host_thread.get() {
                handle.unpark();
            }
        }
        // Notify host subsystems (e.g. GPU executor) BEFORE joining guest host
        // threads so any thread blocked inside `svcSendSyncRequest` /
        // `VulkanDevice::wait_sync` unblocks promptly instead of deadlocking
        // teardown after `svcBreak`.
        shared.fire_on_stop_once();
        for h in handles {
            let _ = h.join();
        }
        // Join background Tier-1 workers BEFORE saving PPTC so any in-flight
        // Tier-1 compile finishes publishing and is never lost on teardown.
        for w in tier1_workers {
            let _ = w.join();
        }
        let reason = {
            let exit = shared.exit.lock().expect("exit");
            if capped && !exit.is_terminal() {
                ExitReason::BudgetExhausted
            } else {
                exit.reason()
            }
        };
        if let Some(checkpointer) = pptc_checkpointer {
            checkpointer.finish();
        }
        dump_cpu_prof();
        let final_space = Arc::clone(&shared.space);
        #[allow(clippy::cast_precision_loss)]
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            let s = ryujinx_common::performance_counter::perf_prof::snapshot();
            let blocks = shared.blocks.load(Ordering::Relaxed);
            let l2_cnt = shared.jit.l2_len();
            let jit_cnt =
                ryujinx_common::performance_counter::PerformanceCounter::jit_compile_count() / 2;
            let jit_ms =
                ryujinx_common::performance_counter::PerformanceCounter::jit_compile_total_ns()
                    as f64
                    / 1e6;
            let checkpoints = shared
                .jit
                .pptc
                .as_ref()
                .map_or(0, |store| store.checkpoints.load(Ordering::Relaxed));
            eprintln!(
                "[prof-cpu-sum] blocks={blocks} l2_funcs={l2_cnt} jit_t0={jit_cnt}({jit_ms:.1}ms) jit_t1={}({:.1}ms) pptc_loaded={pptc_loaded}({pptc_tier1_loaded}t1) pptc_status={pptc_status} pptc_ckpts={checkpoints}",
                s.tier1_cnt,
                s.tier1_ns as f64 / 1e6,
            );
        }
        if let Some(ref store) = shared.jit.pptc {
            if let Err(error) = store.save(&|| false) {
                tracing::warn!(
                    %error,
                    path = %store.path.display(),
                    "failed to save PPTC JIT cache"
                );
            }
        }
        drop(shared);
        (reason, final_space)
    }
}

/// Magic header for on-disk native-code PPTC caches (version 7: each record also
/// has its function's guest start address and a hash of its guest code, guarded by
/// a trailing 64-bit `XXH3` integrity checksum).
const PPTC_MAGIC: &[u8; 8] = b"RYUPPTC7";
/// Magic, image fingerprint, build fingerprint, record count.
const PPTC_HEADER_LEN: usize = 28;
/// PC, guest start, guest size, guest hash, flags, code length.
const PPTC_RECORD_HEADER_LEN: usize = 37;
/// Trailing `XXH3` checksum of everything before it.
const PPTC_CHECKSUM_LEN: usize = 8;
/// Record flag: the function is Thumb code.
const PPTC_FLAG_THUMB: u8 = 1 << 0;
/// Record flag: the function was compiled by Tier-1.
const PPTC_FLAG_TIER1: u8 = 1 << 1;

/// Least time between two background checkpoints of the PPTC cache during a
/// cold session.
const PPTC_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(45);
/// New functions that make a cold-session checkpoint worthwhile.
const PPTC_CHECKPOINT_MIN_FUNCTIONS: usize = 512;
/// Loaded-function count above which a session is already well cached on disk
/// and uses the calmer warm checkpoint cadence.
const PPTC_WARM_CHECKPOINT_LOADED: usize = 16_384;
/// Least time between two background checkpoints once a warm cache is loaded.
const PPTC_WARM_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(120);
/// New functions required before checkpointing mid-run on a warm cache (exit
/// [`PptcStore::save`] still persists everything unconditionally).
const PPTC_WARM_CHECKPOINT_MIN_FUNCTIONS: usize = 2048;
/// How often the checkpoint thread looks whether one is due.
const PPTC_CHECKPOINT_POLL: Duration = Duration::from_secs(5);
/// Records written between two looks at whether to abandon a checkpoint.
const PPTC_ABORT_CHECK_RECORDS: usize = 1024;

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

/// The guest's static program image `[start, end)` as currently mapped at
/// `memory_base`. Must not be read after the guest address space is released.
#[derive(Clone, Copy)]
struct GuestImage {
    memory_base: u64,
    start: u64,
    end: u64,
}

impl GuestImage {
    const fn contains(&self, pc: u64) -> bool {
        pc >= self.start && pc < self.end
    }

    /// Copies the `size` bytes of guest code at `start` into `buf`, or returns
    /// `false` if they are not all inside the image.
    fn copy_code(&self, start: u64, size: u64, buf: &mut Vec<u8>) -> bool {
        let (Some(end), Ok(len)) = (start.checked_add(size), usize::try_from(size)) else {
            return false;
        };
        if len == 0 || start < self.start || end > self.end {
            return false;
        }
        buf.clear();
        buf.reserve(len);
        // SAFETY: the whole image is mapped readable at `memory_base` during
        // `run_threaded`, the range was checked to be inside it, and `buf` has
        // room for `len` bytes.
        unsafe {
            let src = (self.memory_base + start) as *const u8;
            std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), len);
            buf.set_len(len);
        }
        true
    }

    /// Hash of the guest code at `start` as it is now, or `None` outside the
    /// image. `buf` is scratch space.
    fn hash_code(&self, start: u64, size: u64, buf: &mut Vec<u8>) -> Option<u64> {
        self.copy_code(start, size, buf)
            .then(|| xxhash_rust::xxh3::xxh3_64(buf))
    }

    /// Like [`hash_code`](Self::hash_code), but `None` as well if the code is no
    /// longer what the translator `fetched` as `(address, word)` pairs.
    fn hash_fetched_code(&self, start: u64, size: u64, fetched: &[(u64, u32)]) -> Option<u64> {
        let mut code = Vec::new();
        let hash = self.hash_code(start, size, &mut code)?;
        let unchanged = fetched.iter().all(|&(addr, word)| {
            // Words the translator only peeked at are outside `code`.
            let offset = addr.checked_sub(start).map(usize::try_from);
            let Some(Ok(offset)) = offset else {
                return true;
            };
            let now = code.get(offset..).unwrap_or_default();
            now.iter().zip(word.to_le_bytes()).all(|(&a, b)| a == b)
        });
        unchanged.then_some(hash)
    }
}

/// What a PPTC cache file must have been written for to be usable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PptcIdentity {
    /// [`compute_image_fingerprint`] of the program.
    image_fp: u64,
    /// [`current_binary_fingerprint`] of the emulator.
    build_fp: u64,
}

/// Why a PPTC cache file was not used.
#[derive(Debug)]
enum PptcReject {
    Missing,
    Unreadable(std::io::Error),
    StaleSchema([u8; 8]),
    StaleFingerprint(PptcIdentity),
    Corrupt(&'static str),
}

impl PptcReject {
    /// One-word reason, given the identity that was `expected`.
    const fn reason(&self, expected: PptcIdentity) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Unreadable(_) => "unreadable",
            Self::StaleSchema(_) => "stale-schema",
            Self::StaleFingerprint(stored) if stored.image_fp == expected.image_fp => "stale-build",
            Self::StaleFingerprint(stored) if stored.build_fp == expected.build_fp => "stale-image",
            Self::StaleFingerprint(_) => "stale-image-and-build",
            Self::Corrupt(_) => "corrupt",
        }
    }
}

/// One compiled function in a PPTC cache file.
#[derive(Clone, Copy)]
struct PptcRecord<'a> {
    pc: u64,
    guest_start: u64,
    guest_size: u64,
    /// [`GuestImage::hash_code`] of the guest code `code` was compiled from.
    guest_hash: u64,
    is_thumb: bool,
    high_cq: bool,
    code: &'a [u8],
}

impl<'a> PptcRecord<'a> {
    const fn key(&self) -> (u64, bool) {
        (self.pc, self.is_thumb)
    }

    fn from_unsaved((&(pc, is_thumb), unsaved): (&(u64, bool), &'a UnsavedFunction)) -> Self {
        Self {
            pc,
            guest_start: unsaved.func.guest_start(),
            guest_size: unsaved.func.guest_size(),
            guest_hash: unsaved.guest_hash,
            is_thumb,
            high_cq: unsaved.func.high_cq(),
            code: unsaved.func.code_bytes(),
        }
    }
}

/// Little-endian `u64` at `offset`, which must be in bounds.
fn pptc_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"))
}

/// Little-endian `u32` at `offset`, which must be in bounds.
fn pptc_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
}

/// Validate a PPTC cache file and split it into its records.
fn parse_pptc(bytes: &[u8], expected: PptcIdentity) -> Result<Vec<PptcRecord<'_>>, PptcReject> {
    if bytes.len() < PPTC_HEADER_LEN + PPTC_CHECKSUM_LEN {
        return Err(PptcReject::Corrupt(
            "file shorter than PPTC header + checksum",
        ));
    }
    let magic: [u8; 8] = bytes[..8].try_into().expect("8 bytes");
    if magic != *PPTC_MAGIC {
        return Err(if magic.starts_with(b"RYUPPTC") {
            PptcReject::StaleSchema(magic)
        } else {
            PptcReject::Corrupt("unrecognized PPTC magic header")
        });
    }
    // Before the checksum, which reads the whole file: hundreds of MiB that are
    // of no use to another build.
    let stored = PptcIdentity {
        image_fp: pptc_u64(bytes, 8),
        build_fp: pptc_u64(bytes, 16),
    };
    if stored != expected {
        return Err(PptcReject::StaleFingerprint(stored));
    }
    let (payload, checksum) = bytes.split_at(bytes.len() - PPTC_CHECKSUM_LEN);
    if xxhash_rust::xxh3::xxh3_64(payload) != pptc_u64(checksum, 0) {
        return Err(PptcReject::Corrupt("XXH3 integrity checksum mismatch"));
    }
    let count = pptc_u32(bytes, 24) as usize;
    let mut rest = &payload[PPTC_HEADER_LEN..];
    let mut records = Vec::with_capacity(count.min(rest.len() / PPTC_RECORD_HEADER_LEN));
    for _ in 0..count {
        let Some((header, tail)) = rest.split_at_checked(PPTC_RECORD_HEADER_LEN) else {
            return Err(PptcReject::Corrupt("truncated PPTC record header"));
        };
        let code_len = pptc_u32(header, 33) as usize;
        let Some((code, tail)) = tail.split_at_checked(code_len).filter(|_| code_len > 0) else {
            return Err(PptcReject::Corrupt("truncated or empty PPTC code payload"));
        };
        rest = tail;
        records.push(PptcRecord {
            pc: pptc_u64(header, 0),
            guest_start: pptc_u64(header, 8),
            guest_size: pptc_u64(header, 16),
            guest_hash: pptc_u64(header, 24),
            is_thumb: header[32] & PPTC_FLAG_THUMB != 0,
            high_cq: header[32] & PPTC_FLAG_TIER1 != 0,
            code,
        });
    }
    if !rest.is_empty() {
        return Err(PptcReject::Corrupt(
            "unexpected trailing bytes in PPTC payload",
        ));
    }
    Ok(records)
}

/// Derive the per-image-version PPTC cache path (`pptc_<image_fp>.bin`) in the
/// same directory as `base`, preventing Base vs Update ROM launches of the same
/// Title ID from clobbering each other's native JIT cache.
fn pptc_versioned_path(base: &Path, image_fp: u64) -> PathBuf {
    base.with_file_name(format!("pptc_{image_fp:016x}.bin"))
}

/// Deletes the single-file `pptc.bin` that preceded the per-image cache files. No
/// current build can load its format.
fn remove_legacy_pptc(base: &Path) {
    let mut magic = [0u8; 7];
    let is_pptc = std::fs::File::open(base)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok_and(|()| magic == *b"RYUPPTC");
    if is_pptc && std::fs::remove_file(base).is_ok() {
        tracing::info!(path = %base.display(), "removed obsolete single-file PPTC JIT cache");
    }
}

/// A function compiled this session that is not in the cache file yet.
struct UnsavedFunction {
    func: Arc<TranslatedFunction>,
    guest_hash: u64,
}

/// Functions compiled since the last save, by `(pc, is_thumb)`.
type UnsavedFunctions = HashMap<(u64, bool), UnsavedFunction>;

/// The on-disk PPTC cache of the running program.
///
/// Consists of the cache file at `path` and, during a session or after a crash, a
/// journal in the same format with what was compiled since. Checkpoints write only
/// the journal: the cache of a large game exceeds a GiB, and rewriting it to add a
/// few thousand functions takes seconds of memory and disk bandwidth from the game.
///
/// Dynamic NRO functions are never recorded, so NRO relocations across runs
/// cannot poison the cache.
struct PptcStore {
    path: PathBuf,
    id: PptcIdentity,
    image: GuestImage,
    unsaved: Mutex<UnsavedFunctions>,
    /// Lock-free mirror of `unsaved.len()` so the background checkpointer never
    /// contends with guest JIT compilation threads when polling.
    unsaved_count: AtomicUsize,
    /// Background checkpoints written this session.
    checkpoints: AtomicU32,
}

impl PptcStore {
    fn new(path: PathBuf, id: PptcIdentity, image: GuestImage) -> Self {
        Self {
            path,
            id,
            image,
            unsaved: Mutex::new(HashMap::new()),
            unsaved_count: AtomicUsize::new(0),
            checkpoints: AtomicU32::new(0),
        }
    }

    /// Queues a newly compiled static-image function for the next save.
    fn record(&self, key: (u64, bool), func: &Arc<TranslatedFunction>, guest_hash: u64) {
        if !self.image.contains(key.0) || func.code_bytes().is_empty() {
            return;
        }
        let func = Arc::clone(func);
        let unsaved_fn = UnsavedFunction { func, guest_hash };
        let mut unsaved = self.unsaved.lock().expect("pptc unsaved");
        unsaved.insert(key, unsaved_fn);
        self.unsaved_count.store(unsaved.len(), Ordering::Release);
    }

    fn unsaved_len(&self) -> usize {
        self.unsaved_count.load(Ordering::Acquire)
    }

    /// Where checkpoints go until [`save`](Self::save) moves them to the cache file.
    fn journal_path(&self) -> PathBuf {
        self.path.with_extension("new.bin")
    }

    fn map_file(path: &Path) -> Result<memmap2::Mmap, PptcReject> {
        let file = std::fs::File::open(path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                PptcReject::Missing
            } else {
                PptcReject::Unreadable(error)
            }
        })?;
        // SAFETY: cache files are never written in place, only replaced by rename,
        // so the mapped file does not change.
        unsafe { memmap2::Mmap::map(&file) }.map_err(PptcReject::Unreadable)
    }

    /// Loads the cached functions into `tables`, except those whose guest code is
    /// no longer what they were compiled from (e.g. an enabled `.text` cheat).
    /// Returns `(total_loaded, tier1_loaded, changed_code)`.
    fn load(
        &self,
        translator: &Translator,
        tables: &JitTables,
    ) -> Result<(usize, usize, usize), PptcReject> {
        let journal = Self::map_file(&self.journal_path()).ok();
        let newer = journal
            .as_deref()
            .and_then(|bytes| parse_pptc(bytes, self.id).ok())
            .unwrap_or_default();
        let mapped = Self::map_file(&self.path);
        let cached = mapped
            .as_ref()
            .map_or_else(|_| Ok(Vec::new()), |bytes| parse_pptc(bytes, self.id));
        let mut records = match (mapped.as_ref().err(), cached) {
            (None, Ok(cached)) => self.merge(cached, newer),
            // The last session ended before it could move its journal here.
            _ if !newer.is_empty() => newer,
            (None, Err(reject)) => return Err(reject),
            (Some(_), _) => return Err(mapped.err().unwrap_or(PptcReject::Missing)),
        };
        let total = records.len();
        let mut scratch = Vec::new();
        records.retain(|record| {
            self.image.contains(record.pc) && self.is_current(record, &mut scratch)
        });
        let tier1_loaded = records.iter().filter(|record| record.high_cq).count();
        let items: Vec<(&[u8], u64, bool)> = records
            .iter()
            .map(|record| (record.code, record.guest_size, record.high_cq))
            .collect();
        // SAFETY: `build_fp` verified this file was produced by the exact same
        // binary and ISA, and the trailing XXH3 checksum its bit-exact integrity.
        let funcs = unsafe { translator.load_cached_functions_batch(&items) };
        let mut code = tables.code.lock().expect("jit code map");
        let mut shards: [_; JIT_L2_SHARDS] = std::array::from_fn(|i| tables.l2[i].write());
        let per_shard_est = funcs.len() / JIT_L2_SHARDS;
        for shard in &mut shards {
            shard.reserve(per_shard_est);
        }
        for (record, func) in records.iter().zip(funcs) {
            // The batch loader does not know where the guest code starts, which an
            // invalidation needs to find functions by the code below their entry.
            let func = Arc::new(TranslatedFunction::with_code_span(
                func.func(),
                func.func_pointer(),
                u32::try_from(record.code.len()).unwrap_or(0),
                record.guest_start,
                record.guest_size,
                record.high_cq,
            ));
            let key = (record.pc, record.is_thumb);
            let shard = &mut shards[jit_l2_shard_index(record.pc)];
            tables.replace(&mut code, shard, key, &func);
        }
        drop(shards);
        drop(code);
        Ok((records.len(), tier1_loaded, total - records.len()))
    }

    /// Whether guest memory still holds the code `record` was compiled from.
    fn is_current(&self, record: &PptcRecord<'_>, scratch: &mut Vec<u8>) -> bool {
        self.image
            .hash_code(record.guest_start, record.guest_size, scratch)
            == Some(record.guest_hash)
    }

    /// [`load`](Self::load), logging the outcome and disposing of files that no
    /// build can use again. Returns `(loaded, tier1_loaded, outcome)` where
    /// `outcome` is `"loaded"` or [`PptcReject::reason`].
    fn load_and_report(
        &self,
        translator: &Translator,
        tables: &JitTables,
    ) -> (usize, usize, &'static str) {
        let path = self.path.display();
        let reject = match self.load(translator, tables) {
            Ok((count, tier1_loaded, changed_code)) => {
                tracing::info!(
                    count,
                    tier1_loaded,
                    changed_code,
                    %path,
                    "loaded native PPTC JIT cache"
                );
                return (count, tier1_loaded, "loaded");
            }
            Err(reject) => reject,
        };
        let reason = reject.reason(self.id);
        match reject {
            PptcReject::Missing => {
                tracing::info!(reason, %path, "no native PPTC JIT cache, starting cold");
            }
            PptcReject::Unreadable(error) => {
                tracing::warn!(reason, %error, %path, "rejected PPTC JIT cache, starting cold");
            }
            PptcReject::StaleSchema(found) => {
                tracing::warn!(
                    reason,
                    expected = %PPTC_MAGIC.escape_ascii(),
                    stored = %found.escape_ascii(),
                    %path,
                    "rejected PPTC JIT cache, starting cold"
                );
                let _ = std::fs::remove_file(&self.path);
            }
            PptcReject::StaleFingerprint(stored) => {
                tracing::warn!(
                    reason,
                    expected_build = format_args!("{:016x}", self.id.build_fp),
                    stored_build = format_args!("{:016x}", stored.build_fp),
                    expected_image = format_args!("{:016x}", self.id.image_fp),
                    stored_image = format_args!("{:016x}", stored.image_fp),
                    %path,
                    "rejected PPTC JIT cache, starting cold"
                );
            }
            PptcReject::Corrupt(detail) => self.quarantine(detail),
        }
        (0, 0, reason)
    }

    /// Moves a corrupted or truncated cache file aside (to `*.bin.corrupt.bak`, or
    /// deletes it if that fails) so the title cleanly rebuilds its JIT cache
    /// instead of crashing or boot-looping.
    fn quarantine(&self, detail: &str) {
        let backup = self.path.with_extension("bin.corrupt.bak");
        tracing::warn!(
            reason = "corrupt",
            detail,
            path = %self.path.display(),
            backup = %backup.display(),
            "quarantining corrupted PPTC JIT cache, starting cold"
        );
        if std::fs::rename(&self.path, &backup).is_err() {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Moves everything compiled since the session began into the cache file. Returns
    /// the number of functions now in it, or `None` if there was nothing to save.
    ///
    /// Rewrites the whole file, so it is for when the game no longer runs. See
    /// [`write_batch`](Self::write_batch) for what happens if it fails.
    fn save(&self, abort: &dyn Fn() -> bool) -> std::io::Result<Option<usize>> {
        let journal = self.journal_path();
        let has_journal = journal.exists();
        let count = self.write_batch(
            &self.path,
            &[&self.path, &journal],
            has_journal,
            false,
            abort,
        )?;
        if has_journal {
            // Harmless if it stays: everything in it is in the cache file as well.
            let _ = std::fs::remove_file(&journal);
        }
        Ok(count)
    }

    /// Writes everything compiled since the last checkpoint to the journal, so that
    /// it survives a crash. Returns the number of functions now in the journal, or
    /// `None` if there was nothing to write.
    fn checkpoint(&self, abort: &dyn Fn() -> bool) -> std::io::Result<Option<usize>> {
        let journal = self.journal_path();
        self.write_batch(&journal, &[&journal], false, true, abort)
    }

    /// Replaces the file at `target` by the functions in the files `bases`, oldest
    /// first, and all unsaved ones. Without unsaved ones, does so only if `always`.
    ///
    /// Holds no lock while working, so guest threads never wait for it. The file
    /// is replaced atomically: if `abort` returns `true` or an error occurs, the
    /// previous one stays and the functions remain unsaved.
    fn write_batch(
        &self,
        target: &Path,
        bases: &[&Path],
        always: bool,
        yield_chunks: bool,
        abort: &dyn Fn() -> bool,
    ) -> std::io::Result<Option<usize>> {
        let batch = {
            let mut unsaved = self.unsaved.lock().expect("pptc unsaved");
            let batch = std::mem::take(&mut *unsaved);
            self.unsaved_count.store(unsaved.len(), Ordering::Release);
            batch
        };
        if batch.is_empty() && !always {
            return Ok(None);
        }
        let tmp = target.with_extension("tmp");
        let written = self
            .write_merged(&tmp, bases, &batch, yield_chunks, abort)
            .and_then(|count| std::fs::rename(&tmp, target).map(|()| count));
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
            let mut unsaved = self.unsaved.lock().expect("pptc unsaved");
            for (key, func) in batch {
                // Anything recorded meanwhile is newer.
                unsaved.entry(key).or_insert(func);
            }
            self.unsaved_count.store(unsaved.len(), Ordering::Release);
        }
        written.map(Some)
    }

    /// Streams the files `bases` merged with `batch` to `tmp`: caches reach a GiB,
    /// too much to hold in memory next to a running game.
    fn write_merged(
        &self,
        tmp: &Path,
        bases: &[&Path],
        batch: &UnsavedFunctions,
        yield_chunks: bool,
        abort: &dyn Fn() -> bool,
    ) -> std::io::Result<usize> {
        if let Some(parent) = tmp.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Unmapped again on return, as Windows cannot replace a mapped file.
        let mapped: Vec<memmap2::Mmap> = bases
            .iter()
            .filter_map(|path| Self::map_file(path).ok())
            .collect();
        let mut records = Vec::new();
        for bytes in &mapped {
            records = self.merge(records, parse_pptc(bytes, self.id).unwrap_or_default());
        }
        let records = self.merge(
            records,
            batch.iter().map(PptcRecord::from_unsaved).collect(),
        );
        let count = u32::try_from(records.len()).map_err(std::io::Error::other)?;

        let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(tmp)?);
        let mut hasher = xxhash_rust::xxh3::Xxh3::new();
        let mut put = |bytes: &[u8]| {
            hasher.update(bytes);
            file.write_all(bytes)
        };
        put(PPTC_MAGIC)?;
        put(&self.id.image_fp.to_le_bytes())?;
        put(&self.id.build_fp.to_le_bytes())?;
        put(&count.to_le_bytes())?;
        for (index, record) in records.iter().enumerate() {
            if index % PPTC_ABORT_CHECK_RECORDS == 0 {
                if abort() {
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                if yield_chunks && index > 0 {
                    thread::yield_now();
                }
            }
            let mut flags = 0;
            if record.is_thumb {
                flags |= PPTC_FLAG_THUMB;
            }
            if record.high_cq {
                flags |= PPTC_FLAG_TIER1;
            }
            let code_len = u32::try_from(record.code.len()).map_err(std::io::Error::other)?;
            put(&record.pc.to_le_bytes())?;
            put(&record.guest_start.to_le_bytes())?;
            put(&record.guest_size.to_le_bytes())?;
            put(&record.guest_hash.to_le_bytes())?;
            put(&[flags])?;
            put(&code_len.to_le_bytes())?;
            put(record.code)?;
        }
        let checksum = hasher.digest();
        file.write_all(&checksum.to_le_bytes())?;
        file.flush()?;
        Ok(records.len())
    }

    /// The records of `older` updated with those of `newer`, so shorter sessions
    /// never shrink the cache. Tier-1 code is not replaced by Tier-0 code unless its
    /// guest code changed.
    fn merge<'a>(
        &self,
        mut older: Vec<PptcRecord<'a>>,
        newer: Vec<PptcRecord<'a>>,
    ) -> Vec<PptcRecord<'a>> {
        if older.is_empty() || newer.is_empty() {
            older.extend(newer);
            return older;
        }
        let update: HashMap<(u64, bool), bool> = newer
            .iter()
            .map(|record| (record.key(), record.high_cq))
            .collect();
        let mut scratch = Vec::new();
        let mut superior = HashSet::new();
        older.retain(|record| {
            let Some(&high_cq) = update.get(&record.key()) else {
                return true;
            };
            let keep = record.high_cq && !high_cq && self.is_current(record, &mut scratch);
            if keep {
                superior.insert(record.key());
            }
            keep
        });
        older.extend(
            newer
                .into_iter()
                .filter(|record| !superior.contains(&record.key())),
        );
        older
    }
}

/// When the background thread checkpoints the PPTC cache.
#[derive(Clone, Copy)]
struct PptcCheckpointPolicy {
    poll: Duration,
    interval: Duration,
    min_functions: usize,
}

impl PptcCheckpointPolicy {
    const DEFAULT: Self = Self {
        poll: PPTC_CHECKPOINT_POLL,
        interval: PPTC_CHECKPOINT_INTERVAL,
        min_functions: PPTC_CHECKPOINT_MIN_FUNCTIONS,
    };

    const WARM: Self = Self {
        poll: PPTC_CHECKPOINT_POLL,
        interval: PPTC_WARM_CHECKPOINT_INTERVAL,
        min_functions: PPTC_WARM_CHECKPOINT_MIN_FUNCTIONS,
    };

    /// Selects the checkpoint cadence for a session based on whether a warm
    /// cache is already on disk, avoiding mid-run disk/hash spikes once the
    /// title is warmed while keeping cold-cache crash recovery responsive.
    const fn for_session(initial_loaded: usize, is_warm: bool) -> Self {
        if is_warm || initial_loaded >= PPTC_WARM_CHECKPOINT_LOADED {
            Self::WARM
        } else {
            Self::DEFAULT
        }
    }

    /// Whether to save now, `since_last` after the previous checkpoint and with
    /// `unsaved` functions compiled since.
    fn is_due(&self, since_last: Duration, unsaved: usize) -> bool {
        since_last >= self.interval && unsaved >= self.min_functions
    }
}

/// Low-priority thread that writes [checkpoints](PptcStore::checkpoint) during the
/// run, so a crash or kill loses little of the compiled code.
struct PptcCheckpointer {
    /// Dropped to end the thread.
    running: mpsc::Sender<()>,
    thread: JoinHandle<()>,
}

impl PptcCheckpointer {
    /// `translator` owns the machine code that `store` writes. Setting `stop`
    /// makes a checkpoint in progress give up.
    fn spawn(
        store: Arc<PptcStore>,
        translator: Arc<Translator>,
        stop: Arc<AtomicBool>,
        policy: PptcCheckpointPolicy,
    ) -> Option<Self> {
        let (running, ended) = mpsc::channel::<()>();
        let thread = thread::Builder::new()
            .name("PPTC.Checkpoint".to_owned())
            .spawn(move || {
                ryujinx_common::system_interop::lower_current_thread_priority();
                let _code_owner = translator;
                let mut last = Instant::now();
                while ended.recv_timeout(policy.poll) == Err(mpsc::RecvTimeoutError::Timeout) {
                    refresh_tier0_hit_epoch();
                    if !policy.is_due(last.elapsed(), store.unsaved_len()) {
                        continue;
                    }
                    let started = Instant::now();
                    match store.checkpoint(&|| stop.load(Ordering::Relaxed)) {
                        Ok(count) => {
                            store.checkpoints.fetch_add(1, Ordering::Relaxed);
                            tracing::info!(
                                count = count.unwrap_or(0),
                                elapsed_ms = started.elapsed().as_millis(),
                                path = %store.path.display(),
                                "checkpointed native PPTC JIT cache"
                            );
                        }
                        Err(_) if stop.load(Ordering::Relaxed) => {}
                        Err(error) => {
                            tracing::warn!(
                                %error,
                                path = %store.path.display(),
                                "failed to checkpoint PPTC JIT cache"
                            );
                        }
                    }
                    last = Instant::now();
                }
            })
            .ok()?;
        Some(Self { running, thread })
    }

    /// Ends the thread and waits until it no longer touches the cache file.
    fn finish(self) {
        drop(self.running);
        let _ = self.thread.join();
    }
}

/// Lowers the calling background Tier-1 JIT worker thread's OS scheduling
/// priority (`SCHED_IDLE` -> `nice +19` fallback on Linux; `THREAD_PRIORITY_LOWEST`
/// on Windows) so optimizing compiles never starve active guest cores or GPU work.
fn lower_tier1_thread_priority() {
    ryujinx_common::system_interop::lower_tier1_thread_priority();
}

/// Foreground Tier-0 compiles running at once that make a Tier-1 worker step
/// aside; one at a time leaves enough host cores for both.
const TIER1_BUSY_TIER0_COMPILES: u32 = 2;
/// Most 1 ms pauses a Tier-1 worker takes per function in steady state.
const TIER1_MAX_BUSY_PAUSES: u32 = 8;
/// Reduced 1 ms pause cap while cold-starting or draining a deep Tier-1 backlog
/// so Tier-1 catchup is not starved by steady cold-boot Tier-0 traffic.
const TIER1_COLD_MAX_BUSY_PAUSES: u32 = 2;

/// Determine `(spawn_workers, steady_workers)` for the background Tier-1 pool.
///
/// In steady state (`!cold_start`), `<= 8`-thread hosts run 1 worker so Switch 2's
/// 6 guest cores and GPU thread are never oversubscribed (`W7D`). During a cold
/// PPTC start (`cold_start`, e.g. `missing` or `stale-build`), `6..=8`-thread
/// hosts temporarily run 2 workers so hot worker/decompression loops promote
/// before exhausting fixed guest pools; the extra catchup worker exits cleanly
/// once cold-start finishes.
const fn tier1_worker_counts(host_threads: usize, cold_start: bool) -> (usize, usize) {
    let steady = if host_threads <= 8 {
        1
    } else if host_threads <= 16 {
        2
    } else {
        3
    };
    let spawn = if cold_start && host_threads >= 6 && host_threads <= 8 {
        2
    } else {
        steady
    };
    (spawn, steady)
}

/// Whether Tier-1 workers may compile at full speed instead of leaving the host's
/// cores to the game.
///
/// A deep backlog alone is not a reason on constrained hosts: gameplay that keeps
/// finding warm code can sustain one for minutes, and lifting the limit for it
/// means that there is none.
const fn tier1_may_burst(host_threads: usize, phase: Tier1Phase, pending_backlog: usize) -> bool {
    match phase {
        Tier1Phase::ColdStart => true,
        Tier1Phase::WarmBoot | Tier1Phase::Steady => {
            host_threads > TIER1_CONSTRAINED_HOST_THREADS && pending_backlog >= TIER1_DEEP_BACKLOG
        }
    }
}

/// Shortest and longest pause of a paced Tier-1 worker after a compile.
const TIER1_PAUSE_MIN: Duration = Duration::from_millis(50);
const TIER1_PAUSE_MAX: Duration = Duration::from_millis(2000);
/// Duty-cycle multiplier on constrained warm hosts (`compile_time * 29`, ~3.3%
/// of one core, leaving the host cores for active guest/GPU execution).
const TIER1_PAUSE_MULTIPLIER: u32 = 29;

/// How long a Tier-1 worker pauses after a compile that took `compile_time`, so
/// that on constrained warm hosts it uses at most ~3.3% of one core.
fn tier1_pause(host_threads: usize, may_burst: bool, compile_time: Duration) -> Duration {
    if host_threads > TIER1_CONSTRAINED_HOST_THREADS || may_burst {
        Duration::ZERO
    } else {
        compile_time
            .saturating_mul(TIER1_PAUSE_MULTIPLIER)
            .clamp(TIER1_PAUSE_MIN, TIER1_PAUSE_MAX)
    }
}

/// Determine `(busy_tier0_threshold, max_busy_pauses)` for a Tier-1 worker
/// stepping aside during concurrent foreground Tier-0 compiles.
const fn tier1_busy_pause_policy(host_threads: usize, may_burst: bool) -> (u32, u32) {
    if may_burst {
        (TIER1_BUSY_TIER0_COMPILES, TIER1_COLD_MAX_BUSY_PAUSES)
    } else if host_threads <= TIER1_CONSTRAINED_HOST_THREADS {
        (1, TIER1_MAX_BUSY_PAUSES)
    } else {
        (TIER1_BUSY_TIER0_COMPILES, TIER1_MAX_BUSY_PAUSES)
    }
}

/// Spawn background Tier-1 optimizing JIT compiler workers draining `queue`
/// highest-hit-count-first.
fn spawn_tier1_workers(
    translator: &Arc<Translator>,
    jit: &JitTables,
    stop: &Arc<AtomicBool>,
    is_64bit: bool,
    read: &(impl Fn(u64) -> Option<u32> + Clone + Send + 'static),
    queue: &Arc<Tier1Queue>,
) -> Vec<JoinHandle<()>> {
    // Size background Tier-1 optimizing workers to avoid oversubscribing <= 8-thread
    // hosts in steady state while allowing a temporary 2nd catchup worker on 6..=8
    // thread hosts during cold PPTC starts (`stale-build` / `missing`).
    let host_threads = jit.tier1_pacing.host_threads;
    let (worker_count, steady_workers) =
        tier1_worker_counts(host_threads, jit.tier1_pacing.is_cold_start());
    (0..worker_count)
        .filter_map(|idx| {
            let queue = Arc::clone(queue);
            let translator = Arc::clone(translator);
            let jit = jit.clone();
            let stop = Arc::clone(stop);
            let read = read.clone();
            thread::Builder::new()
                .name(format!("JIT.Tier1.{idx}"))
                .spawn(move || {
                    lower_tier1_thread_priority();
                    let pacing = &jit.tier1_pacing;
                    let mut idle_since: Option<Instant> = None;
                    let mut scratch_released = true;
                    loop {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let checkpoints = jit
                            .pptc
                            .as_ref()
                            .map_or(0, |store| store.checkpoints.load(Ordering::Relaxed));
                        pacing.maybe_finish_cold_start(
                            jit.pptc.is_some(),
                            checkpoints,
                            pacing.elapsed(),
                        );
                        if idx >= steady_workers && !pacing.is_cold_start() {
                            tracing::debug!(
                                worker = idx,
                                "retiring cold-start catchup Tier-1 worker"
                            );
                            break;
                        }
                        if pacing.warm_budget_exhausted() {
                            queue.sleep_unless_closed(Duration::from_millis(50));
                            continue;
                        }
                        let (pc, is_thumb) = match queue
                            .pop_timeout_ranked(Duration::from_millis(50), |key| {
                                jit.current_tier0_hits(key)
                            }) {
                            Tier1Pop::Item(req) => {
                                idle_since = None;
                                scratch_released = false;
                                pacing.on_dequeued();
                                req
                            }
                            Tier1Pop::Timeout => {
                                if !scratch_released {
                                    let start = *idle_since.get_or_insert_with(Instant::now);
                                    if start.elapsed() >= Duration::from_secs(5) {
                                        armeilleure::codegen::cranelift_lowering::release_compile_scratch();
                                        ryujinx_common::system_interop::trim_process_heap();
                                        scratch_released = true;
                                    }
                                }
                                continue;
                            }
                            Tier1Pop::Closed => break,
                        };
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        // Step aside while foreground guest cores compile cold
                        // code at once (boot, level loads), but only briefly:
                        // gameplay that keeps finding new code must not hold
                        // back the optimizer.
                        let (busy_tier0_threshold, max_busy_pauses) = tier1_busy_pause_policy(
                            host_threads,
                            pacing.may_burst(pacing.elapsed()),
                        );
                        for _ in 0..max_busy_pauses {
                            if ryujinx_common::performance_counter::PerformanceCounter::active_jit_compiles()
                                < busy_tier0_threshold
                                || stop.load(Ordering::Acquire)
                            {
                                break;
                            }
                            thread::sleep(Duration::from_millis(1));
                        }
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let epoch_before = jit.epoch.load(Ordering::Acquire);
                        let compile_start = Instant::now();
                        let translated =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                compile_guest_code(
                                    &translator,
                                    jit.pptc.as_ref().map(|store| &store.image),
                                    is_64bit,
                                    (pc, is_thumb),
                                    true,
                                    &read,
                                )
                            }));
                        let elapsed = compile_start.elapsed();
                        let elapsed_ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
                        if ryujinx_common::performance_counter::perf_prof::enabled() {
                            ryujinx_common::performance_counter::perf_prof::record_tier1(
                                elapsed_ns,
                            );
                        }
                        pacing.record_compile_ns(elapsed_ns);
                        let key = (pc, is_thumb);
                        let may_ask_again = if let Ok(Ok(compiled)) = translated {
                            // Guest code changed during the compile. This
                            // function may not be affected.
                            jit.publish(key, compiled, epoch_before).is_err()
                        } else {
                            // Its module was unloaded: what is loaded there next
                            // is another function.
                            jit.find(key).is_none()
                        };
                        if may_ask_again {
                            jit.tier1_queued.lock().expect("tier1_queued").remove(&key);
                        }
                        pacing.on_completed();
                        let pause = tier1_pause(
                            host_threads,
                            pacing.may_burst(pacing.elapsed()),
                            elapsed,
                        );
                        if !pause.is_zero() && !stop.load(Ordering::Relaxed) {
                            queue.sleep_unless_closed(pause);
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

/// What the coordinator has to do in one pass: nothing but its periodic work if
/// its wait timed out.
#[derive(Debug, PartialEq, Eq)]
struct CoordinatorPass {
    event_signaled: bool,
    spawn: Option<ThreadId>,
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

    /// Waits for work, returning all signalled events (which are coalesced) but at
    /// most one thread to spawn, so events signalled during a burst of thread
    /// creation wait for no more than one spawn.
    fn wait_next(&self, timeout: Duration) -> CoordinatorPass {
        let mut q = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.spawns.is_empty() && !q.event_signaled {
            q = self
                .cv
                .wait_timeout(q, timeout)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        let event_signaled = std::mem::take(&mut q.event_signaled);
        if event_signaled {
            self.event_pending.store(false, Ordering::SeqCst);
        }
        CoordinatorPass {
            event_signaled,
            spawn: q.spawns.pop_front(),
        }
    }

    fn has_spawns(&self) -> bool {
        !self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .spawns
            .is_empty()
    }
}

/// Drops the handles of host threads that have finished, releasing their OS
/// thread objects.
fn reap_finished_threads(handles: &mut Vec<JoinHandle<()>>) {
    handles.retain(|handle| !handle.is_finished());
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
        let mut wait_ns = next_deadline_ns
            .saturating_sub(guest_now_before)
            .clamp(200_000, 10_000_000);
        if let Some(cap_dur) = cap {
            let rem_ns = u64::try_from(cap_dur.saturating_sub(started.elapsed()).as_nanos())
                .unwrap_or(u64::MAX);
            wait_ns = wait_ns.min(rem_ns.max(200_000));
        }
        let CoordinatorPass {
            event_signaled,
            spawn,
        } = coord_wake.wait_next(Duration::from_nanos(wait_ns));
        let idle = !event_signaled && spawn.is_none();

        reap_finished_threads(handles);
        let terminal = shared.exit.lock().expect("exit").is_terminal();
        // Only a running thread can queue another one.
        let all_finished = handles.is_empty() && spawn.is_none() && !coord_wake.has_spawns();
        if shared.stop.load(Ordering::Acquire) || terminal || all_finished {
            return false;
        }

        // Signalled events are delivered before any thread is spawned.
        let guest_now_ns =
            ryujinx_common::performance_counter::PerformanceCounter::guest_elapsed_nanoseconds();
        let run_service_hooks = guest_now_ns >= next_service_tick_ns;
        if run_service_hooks {
            next_service_tick_ns = next_service_tick_ns.saturating_add(service_period_ns);
            if guest_now_ns.saturating_sub(next_service_tick_ns) > service_period_ns * 4 {
                next_service_tick_ns = guest_now_ns.saturating_add(service_period_ns);
            }
        }
        if run_service_hooks || idle {
            refresh_tier0_hit_epoch();
        }
        let rotate_preemption = guest_now_ns >= next_preemption_ns;
        if rotate_preemption {
            next_preemption_ns = next_preemption_ns.saturating_add(preemption_period_ns);
            if guest_now_ns.saturating_sub(next_preemption_ns) > preemption_period_ns * 4 {
                next_preemption_ns = guest_now_ns.saturating_add(preemption_period_ns);
            }
        }
        if run_service_hooks || rotate_preemption || idle {
            tick_services(shared, run_service_hooks, rotate_preemption);
        } else if event_signaled {
            let mut kernel = shared.kernel.lock();
            let unparks = if kernel.reconcile_sync_waits() {
                reconcile_schedule_locked(&mut kernel, &shared.sched_notify)
            } else {
                PendingUnparks::empty()
            };
            drop(kernel);
            unparks.finish(&shared.sched_notify);
        }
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

        let Some(tid) = spawn else {
            continue;
        };
        if let Some(start) = build_worker_start(shared, shared.pid, tid, next_tls, tls_region_end) {
            handles.push(spawn_host_thread(start, shared, read, coord_wake));
        } else {
            eprintln!(
                "[run_threaded] WARNING: build_worker_start failed for tid={tid} (next_tls={:#x}, tls_end={tls_region_end:#x}); terminating thread",
                *next_tls
            );
            let mut kernel = shared.kernel.lock();
            kernel.terminate_thread_by_id(tid);
            let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
            drop(kernel);
            unparks.finish(&shared.sched_notify);
            let _ = shared.spawned.lock().expect("spawned").remove(&tid);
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
        let activity = shared.thread_activity.read();
        let lines = activity
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.as_ref().and_then(|_| ThreadId::try_from(idx).ok()))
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
        drop(activity);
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
    shared: &ThreadedShared,
    pc: u64,
    is_thumb: bool,
    read: &impl Fn(u64) -> Option<u32>,
) -> Option<CompiledGuestCode> {
    let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_guest_code(
            &shared.translator,
            shared.jit.pptc.as_ref().map(|store| &store.image),
            shared.is_64bit,
            (pc, is_thumb),
            false,
            read,
        )
    }));
    let record = match translated {
        Ok(Ok(compiled)) => return Some(compiled),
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

/// Install the synchronous supervisor-call handler, loop-back-edge
/// synchronization handler, and (in production fast mode) native call-chaining
/// target resolver for this thread.
#[allow(clippy::too_many_arguments)]
fn install_supervisor_call_handler(
    ctx_ptr: *const NativeContext,
    tid: ThreadId,
    ipc_buffer: u64,
    activity: &Arc<ThreadActivityState>,
    shared: &ThreadedShared,
    coord_wake: &Arc<CoordinatorWake>,
    read: &(impl Fn(u64) -> Option<u32> + Clone + 'static),
    enable_jit_resolve: bool,
) {
    let handler_shared = shared.clone();
    let handler_wake = Arc::clone(coord_wake);
    let handler_activity = Arc::clone(activity);
    set_supervisor_call_handler(Box::new(move |_addr, imm| {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        let svc = u32::from_ne_bytes(imm.to_ne_bytes());
        service_threaded_svc(
            svc,
            ctx,
            tid,
            ipc_buffer,
            &handler_activity,
            &handler_shared,
            &handler_wake,
        );
    }));
    let sync_shared = shared.clone();
    let sync_activity = Arc::clone(activity);
    set_synchronization_handler(Box::new(move || {
        // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        if sync_activity.noop_yields.load(Ordering::Relaxed) != 0 {
            sync_activity.noop_yields.store(0, Ordering::Relaxed);
        }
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
    if enable_jit_resolve && shared.is_64bit {
        let resolve_shared = shared.clone();
        let resolve_activity = Arc::clone(activity);
        let resolve_read = read.clone();
        let sentinel = return_sentinel(true);
        set_jit_resolve_handler(Box::new(move |target| {
            if resolve_shared.stop.load(Ordering::Relaxed)
                || resolve_shared.pause.load(Ordering::Relaxed)
                || resolve_activity.sched_flags.load(Ordering::Relaxed) != 0
                || resolve_activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
                || target == 0
                || target == sentinel
                || (target & 3) != 0
            {
                return 0;
            }
            // SAFETY: `ctx` lives on the running thread for the whole `execute` call.
            let ctx = unsafe { &*ctx_ptr };
            if !ctx.get_running() {
                return 0;
            }
            if let Some(ref ft) = resolve_shared.jit.fast {
                if let Some((func, high_cq)) = ft.get(target) {
                    if !high_cq {
                        let hits = ft.record_tier0_hit(target);
                        if tier1_request_due(hits, resolve_shared.jit.tier1_pacing.promote_hits()) {
                            queue_tier1_promotion(
                                &resolve_shared.jit,
                                &resolve_shared.tier1_queue,
                                (target, false),
                                hits,
                            );
                        }
                    }
                    return func as usize as u64;
                }
            }
            if let Some(found) = find_l2_to_run(
                &resolve_shared.jit,
                &resolve_shared.tier1_queue,
                (target, false),
            ) {
                return found.func() as usize as u64;
            }
            let Some(compiled) = compile_tier0_on_miss(
                target,
                false,
                tid,
                &resolve_activity,
                &resolve_shared,
                &resolve_read,
            ) else {
                return 0;
            };
            if (resolve_activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE
                || resolve_activity.sched_flags.load(Ordering::Relaxed) != 0)
                && (!wait_until_selected_or_stop(
                    &resolve_activity,
                    tid,
                    target,
                    ctx,
                    &resolve_shared,
                ) || !ctx.get_running()
                    || resolve_shared.stop.load(Ordering::Relaxed))
            {
                return 0;
            }
            compiled.func() as usize as u64
        }));
    }
    let icache_jit = shared.jit.clone();
    set_cache_invalidation_handler(Box::new(move |addr, size| {
        icache_jit.invalidate(addr, addr.saturating_add(size));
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

/// Enqueue `key` for background Tier-1 recompilation prioritized by its recent
/// per-epoch hit count, marking its hit counter for the current epoch once queued
/// (or already present) so `tier1_queued` is not re-locked repeatedly on
/// subsequent Tier-0 calls in the same epoch.
#[cold]
fn queue_tier1_promotion(jit: &JitTables, queue: &Tier1Queue, key: (u64, bool), hits: u32) {
    let mut queued = jit.tier1_queued.lock().expect("tier1_queued");
    if !queued.contains(&key) {
        let priority = u16::try_from(hits).unwrap_or(u16::MAX);
        if !queue.try_push(priority, key) {
            return;
        }
        queued.insert(key);
        jit.tier1_pacing.on_enqueued();
    }
    drop(queued);
    jit.with_hits(key, |hits| hits.mark_queued(current_tier0_hit_epoch()));
}

/// Looks up `key` in the shared L2 table to run it, requesting the promotion of
/// Tier-0 code that has become hot. This is the only place that sees every call of
/// a function outside the [`FastJitTable`] made by chained Tier-1 code.
fn find_l2_to_run(
    jit: &JitTables,
    queue: &Tier1Queue,
    key: (u64, bool),
) -> Option<Arc<TranslatedFunction>> {
    let (func, hits) = jit.find_to_run(key)?;
    if tier1_request_due(hits, jit.tier1_pacing.promote_hits()) {
        queue_tier1_promotion(jit, queue, key, hits);
    }
    Some(func)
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
    let cur_epoch = shared.jit.l1_epoch.load(Ordering::Acquire);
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
                let promote_hits = shared.jit.tier1_pacing.promote_hits();
                if slot.hits > promote_hits && (slot.hits & TIER1_REFRESH_MASK) == 0 {
                    if let Some(l2) = shared.jit.l2[jit_l2_shard_index(pc)].try_read() {
                        if let Some(upgraded) = l2.get(&(pc, is_thumb)) {
                            if upgraded.func.high_cq() {
                                return Some(slot.assign(key, &upgraded.func));
                            }
                        }
                    }
                }
                if tier1_request_due(slot.hits, promote_hits) {
                    queue_tier1_promotion(
                        &shared.jit,
                        &shared.tier1_queue,
                        (pc, is_thumb),
                        slot.hits,
                    );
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
    // 1. Check shared L2.
    if let Some(found) = find_l2_to_run(&shared.jit, &shared.tier1_queue, (pc, is_thumb)) {
        return Some(slot.assign(key, &found));
    }
    let func = compile_tier0_on_miss(pc, is_thumb, tid, activity, shared, read)?;
    Some(slot.assign(key, &func))
}

/// Deduplicated cold Tier-0 compilation for `(pc, is_thumb)`: releases the
/// thread's virtual core during Cranelift translation (when user preemption is
/// enabled), waits if a sibling core is already compiling the same PC, and
/// publishes the compiled block to L2 + `FastJitTable`.
#[cold]
fn compile_tier0_on_miss(
    pc: u64,
    is_thumb: bool,
    tid: ThreadId,
    activity: &ThreadActivityState,
    shared: &ThreadedShared,
    read: &impl Fn(u64) -> Option<u32>,
) -> Option<Arc<TranslatedFunction>> {
    // Release our virtual core during cold Tier-0 Cranelift compilation so
    // another thread preempting this core is never blocked by compilation, and
    // the caller must re-acquire its virtual core before executing the block.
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
                if let Some(found) = shared.jit.find((pc, is_thumb)) {
                    drop(map);
                    return Some(found);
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

    publish_tier0(&shared.jit, (pc, is_thumb), || {
        let _jit_guard =
            ryujinx_common::performance_counter::PerformanceCounter::enter_jit_compile();
        translate_catching_panic(shared, pc, is_thumb, read)
    })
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
    let t0 = cpu_prof_enabled().then(Instant::now);
    ctx.clear_exclusive_address();
    if shared.has_used_thread_activity.load(Ordering::Relaxed) {
        *activity.snapshot.lock().expect("activity snapshot") =
            ThreadContextSnapshot::capture(ctx, pc, shared.is_64bit);
    }
    let acquired = park_until_selected(shared, tid, activity, None);
    if let Some(t0) = t0 {
        CPU_PROF_CORE_WAIT_NS.fetch_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }
    acquired
}

/// [`acquire_selected_core_or_park`] for a thread that runs no guest code until
/// then, which counts as having paused for `svcSetThreadActivity`.
fn park_until_selected(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
    mut pending_timer: Option<(u64, Duration)>,
) -> bool {
    loop {
        activity.begin_quiescence();
        let acquired = acquire_selected_core_or_park(shared, tid, activity, pending_timer.take());
        if activity.end_quiescence() || !acquired {
            return acquired;
        }
    }
}

/// Publishes the registers `ctx` returns from its SVC with, for
/// `svcGetThreadContext3`. Until a title first uses `svcSetThreadActivity` (Unity
/// GC) nothing reads them, so native Switch 2 titles pay zero 768-byte
/// register-copy overhead.
fn snapshot_svc_registers(
    ctx: &NativeContext,
    activity: &ThreadActivityState,
    shared: &ThreadedShared,
) {
    if shared.has_used_thread_activity.load(Ordering::Relaxed) {
        let return_pc = if shared.is_64bit {
            ctx.get_x(30)
        } else {
            ctx.get_x(14) & 0xFFFF_FFFF
        };
        *activity.snapshot.lock().expect("activity snapshot") =
            ThreadContextSnapshot::capture(ctx, return_pc, shared.is_64bit);
    }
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
    let fast_table = shared.jit.fast.as_deref();
    let (tid, is_main) = (start.tid, start.is_main);
    let track_main = is_main && track_cap;
    let mut pc = start.entry;
    let mut local_blocks: u64 = 0;
    let mut l1_epoch = shared.jit.l1_epoch.load(Ordering::Acquire);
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
                    let hits = ft.record_tier0_hit(pc);
                    if tier1_request_due(hits, shared.jit.tier1_pacing.promote_hits()) {
                        queue_tier1_promotion(&shared.jit, &shared.tier1_queue, (pc, false), hits);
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
        let t_jit = cpu_prof_enabled().then(Instant::now);
        // SAFETY: guest ABI matches; the handler's pointers stay live.
        let next = unsafe { func(ctx_base_mut) };
        if let Some(t0) = t_jit {
            CPU_PROF_JIT_EXEC_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        if ctx.get_counter() <= 0 && ctx.get_running() {
            ctx.set_counter(NativeContext::MIN_COUNT_FOR_CHECK);
        }
        pc = next;
        local_blocks = local_blocks.wrapping_add(1);
        if local_blocks.trailing_zeros() >= 12 {
            shared.blocks.fetch_add(4096, Ordering::Relaxed);
            refresh_tier0_hit_epoch();
            if activity.noop_yields.load(Ordering::Relaxed) != 0 {
                activity.noop_yields.store(0, Ordering::Relaxed);
            }
            // A worker that has already executed 4096 guest blocks is clearly
            // running (not starved on startup), so drop it from `unblocked_workers`
            // allowing steady-state `svcSendSyncRequest` to bypass `kernel.lock()`.
            if activity.counted_unblocked.load(Ordering::Relaxed)
                && activity.counted_unblocked.swap(false, Ordering::AcqRel)
            {
                shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
            }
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

/// Per-thread state used by [`guest_sync_wait_on_enter`] /
/// [`guest_sync_wait_on_exit`] to lend a guest CPU worker's exclusive
/// [`CoreSlot`] across blocking `ThreadedRenderer::wait_sync` calls (such as
/// VEH / `Buffer::external_flush` readbacks) and immediately reclaim or
/// re-acquire it strictly before returning to guest execution.
struct GuestCoreLendContext {
    sched_notify: SchedNotify,
    stop: Arc<AtomicBool>,
    memory_base: u64,
    addr_space_size: u64,
    shared: Option<ThreadedShared>,
    tid: ThreadId,
    activity: Arc<ThreadActivityState>,
    /// Nesting depth of enclosing memory-tracking fault/signal scopes
    /// ([`GuestFaultCoreScope`]). While `> 0`, a lent core is NOT reacquired
    /// inside `guest_sync_wait_on_exit` so `UnlockedPreAction::run` can drop
    /// its `FlightGuard` and wake any sibling thread holding the virtual core
    /// before this thread blocks trying to reacquire that core.
    deferred_reclaim_depth: std::cell::Cell<u32>,
    /// Whether `guest_sync_wait_on_enter` lent this thread's core while inside
    /// a [`GuestFaultCoreScope`] and deferred reacquisition until scope exit.
    deferred_reclaim_pending: std::cell::Cell<bool>,
}

thread_local! {
    static GUEST_CORE_LEND_CTX: RefCell<Option<GuestCoreLendContext>> =
        const { RefCell::new(None) };
}

fn reclaim_or_reacquire_core(
    sched_notify: &SchedNotify,
    stop: &AtomicBool,
    shared: Option<&ThreadedShared>,
    tid: ThreadId,
    activity: &ThreadActivityState,
) {
    reclaim_lent_core(sched_notify, tid, activity);
    if !stop.load(Ordering::Acquire)
        && (activity.held_core.load(Ordering::Acquire) == NO_HELD_CORE
            || (activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK) != 0)
    {
        if let Some(shared) = shared {
            if !park_until_selected(shared, tid, activity, None) {
                activity.zero_jit_counter_lock_free();
            }
        } else if let Some(core) = sched_notify.selected_core_of(tid) {
            if sched_notify.core_slots[core].try_acquire(tid) {
                activity.held_core.store(
                    u8::try_from(core).unwrap_or(NO_HELD_CORE),
                    Ordering::Release,
                );
            }
        }
    }
}

/// RAII scope guarding a guest memory-tracking fault or signal action
/// (`virtual_memory_event`).
///
/// If a blocking GPU `wait_sync` inside `UnlockedPreAction::run` lends the
/// thread's virtual core, reacquisition is deferred until this scope exits
/// (strictly after `FlightGuard` drops and notifies any sibling thread waiting
/// on `pre_action_done` while holding that core), preventing AB/BA deadlock.
pub(crate) struct GuestFaultCoreScope {
    active: bool,
}

impl GuestFaultCoreScope {
    #[inline]
    pub(crate) fn enter() -> Self {
        let active = GUEST_CORE_LEND_CTX.with(|cell| {
            let Ok(borrow) = cell.try_borrow() else {
                return false;
            };
            let Some(ctx) = borrow.as_ref() else {
                return false;
            };
            ctx.deferred_reclaim_depth
                .set(ctx.deferred_reclaim_depth.get().saturating_add(1));
            true
        });
        Self { active }
    }
}

impl Drop for GuestFaultCoreScope {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let reclaim = GUEST_CORE_LEND_CTX.with(|cell| {
            let Ok(borrow) = cell.try_borrow() else {
                return None;
            };
            let ctx = borrow.as_ref()?;
            let next_depth = ctx.deferred_reclaim_depth.get().saturating_sub(1);
            ctx.deferred_reclaim_depth.set(next_depth);
            if next_depth == 0 && ctx.deferred_reclaim_pending.replace(false) {
                Some((
                    ctx.sched_notify.clone(),
                    Arc::clone(&ctx.stop),
                    ctx.shared.clone(),
                    ctx.tid,
                    Arc::clone(&ctx.activity),
                ))
            } else {
                None
            }
        });
        if let Some((sched_notify, stop, shared, tid, activity)) = reclaim {
            reclaim_or_reacquire_core(&sched_notify, &stop, shared.as_ref(), tid, &activity);
        }
    }
}

fn guest_sync_wait_on_enter() -> usize {
    GUEST_CORE_LEND_CTX.with(|cell| {
        let Ok(borrow) = cell.try_borrow() else {
            return 0;
        };
        let Some(ctx) = borrow.as_ref() else {
            return 0;
        };
        if ctx.deferred_reclaim_pending.get() {
            return 0;
        }
        if ctx.activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE {
            return 0;
        }
        if read_user_disable_count(
            ctx.memory_base,
            ctx.addr_space_size,
            ctx.activity.ipc_buffer,
        ) != 0
        {
            return 0;
        }
        if !lend_held_core(&ctx.sched_notify, ctx.tid, &ctx.activity) {
            return 0;
        }
        if ctx.deferred_reclaim_depth.get() > 0 {
            ctx.deferred_reclaim_pending.set(true);
            return 0;
        }
        1
    })
}

fn guest_sync_wait_on_exit(token: usize) {
    if token == 0 {
        return;
    }
    let ctx = GUEST_CORE_LEND_CTX.with(|cell| {
        cell.try_borrow().ok().and_then(|borrow| {
            borrow.as_ref().map(|c| {
                (
                    c.sched_notify.clone(),
                    Arc::clone(&c.stop),
                    c.shared.clone(),
                    c.tid,
                    Arc::clone(&c.activity),
                )
            })
        })
    });
    let Some((sched_notify, stop, shared, tid, activity)) = ctx else {
        return;
    };
    reclaim_or_reacquire_core(&sched_notify, &stop, shared.as_ref(), tid, &activity);
}

/// RAII registration installing [`GUEST_CORE_LEND_CTX`] and the GAL
/// `wait_sync` hook pair on a guest CPU worker thread and restoring prior
/// state cleanly on return or unwind.
struct GuestCoreLendGuard {
    prev_hooks: Option<ryujinx_graphics_gal::multithreading::threaded_renderer::GuestSyncWaitHooks>,
}

impl GuestCoreLendGuard {
    fn install(
        shared: &ThreadedShared,
        tid: ThreadId,
        activity: &Arc<ThreadActivityState>,
    ) -> Self {
        GUEST_CORE_LEND_CTX.with(|cell| {
            *cell.borrow_mut() = Some(GuestCoreLendContext {
                sched_notify: shared.sched_notify.clone(),
                stop: Arc::clone(&shared.stop),
                memory_base: shared.memory_base,
                addr_space_size: shared.addr_space_size,
                shared: Some(shared.clone()),
                tid,
                activity: Arc::clone(activity),
                deferred_reclaim_depth: std::cell::Cell::new(0),
                deferred_reclaim_pending: std::cell::Cell::new(false),
            });
        });
        let prev_hooks =
            ryujinx_graphics_gal::multithreading::threaded_renderer::set_guest_sync_wait_hooks(
                Some((guest_sync_wait_on_enter, guest_sync_wait_on_exit)),
            );
        Self { prev_hooks }
    }
}

impl Drop for GuestCoreLendGuard {
    fn drop(&mut self) {
        let _ = ryujinx_graphics_gal::multithreading::threaded_renderer::set_guest_sync_wait_hooks(
            self.prev_hooks.take(),
        );
        GUEST_CORE_LEND_CTX.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

#[allow(clippy::too_many_lines)]
fn run_guest_host_thread(
    start: &ThreadStart,
    shared: &ThreadedShared,
    read: &(impl Fn(u64) -> Option<u32> + Clone + 'static),
    coord_wake: &Arc<CoordinatorWake>,
) {
    ryujinx_common::system_interop::set_guest_core_priority();
    let ctx = NativeContext::new();
    ctx.set_memory_base(shared.memory_base);
    ryujinx_cpu::guest_fault::install(shared.memory_base, shared.addr_space_size);
    init_thread_registers(&ctx, start, shared);

    let (tid, ipc_buffer, is_main) = (start.tid, start.ipc_buffer, start.is_main);
    let activity = Arc::new(ThreadActivityState::new(ipc_buffer, !is_main));
    let _ = activity.host_thread.set(thread::current());
    activity.attach_counter_ptr(ctx.counter_ptr());
    if !is_main {
        shared.unblocked_workers.fetch_add(1, Ordering::AcqRel);
    }
    // Register in `KThread::host_data` and dense `thread_activity` under
    // `kernel.lock()` while reading `selected_cores`, so
    // `reconcile_schedule_locked` can never race this thread's initial state.
    {
        let mut kernel = shared.kernel.lock();
        kernel.attach_wait_result_slot(tid, Arc::clone(&activity.wait_result));
        kernel.attach_cached_base_prio(tid, Arc::clone(&activity.cached_base_prio));
        let host_data: Arc<dyn std::any::Any + Send + Sync> =
            Arc::clone(&activity) as Arc<dyn std::any::Any + Send + Sync>;
        kernel.attach_thread_host_data(tid, host_data);
        let is_sel = shared.sched_notify.is_selected(tid);
        let act_paused = kernel.thread(tid).is_some_and(|t| t.activity_paused);
        let init_flags = if is_sel { 0 } else { SCHED_FLAG_NOT_SELECTED }
            | if act_paused {
                SCHED_FLAG_ACTIVITY_PAUSE
            } else {
                0
            };
        activity.sched_flags.store(init_flags, Ordering::Release);
        if act_paused {
            shared
                .active_thread_activity_pauses
                .fetch_add(1, Ordering::SeqCst);
        }
        shared
            .sched_notify
            .insert_activity(tid, Arc::clone(&activity));
        drop(kernel);
    }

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

    let core_lend_guard = GuestCoreLendGuard::install(shared, tid, &activity);
    let ctx_ptr: *const NativeContext = &raw const ctx;
    install_supervisor_call_handler(
        ctx_ptr,
        tid,
        ipc_buffer,
        &activity,
        shared,
        coord_wake,
        read,
        !has_diagnostics,
    );

    if !has_diagnostics {
        run_guest_fast_loop(&mut l1, start, track_threads, &ctx, &activity, shared, read);
        drop(core_lend_guard);
        release_held_core(&shared.sched_notify, tid, &activity);
        activity.begin_quiescence();
        clear_undefined_handler();
        clear_break_handler();
        clear_cache_invalidation_handler();
        clear_jit_resolve_handler();
        clear_synchronization_handler();
        clear_supervisor_call_handler();
        retire_guest_thread(shared, tid);
        if is_main || shared.stop.load(Ordering::Acquire) {
            coord_wake.notify_event();
        }
        return;
    }

    let ctx_base_mut = ctx.base_ptr();
    let ctx_base_u64 = ctx_base_mut as u64;
    let is_64bit = shared.is_64bit;

    let mut spin_buf = vec![(0u64, [0u64; 31]); SPIN_RING];
    let mut spin_pos: usize = 0;
    let mut l1_epoch = shared.jit.l1_epoch.load(Ordering::Acquire);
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
    drop(core_lend_guard);
    release_held_core(&shared.sched_notify, tid, &activity);
    activity.begin_quiescence();
    clear_undefined_handler();
    clear_break_handler();
    clear_cache_invalidation_handler();
    clear_jit_resolve_handler();
    clear_synchronization_handler();
    clear_supervisor_call_handler();
    retire_guest_thread(shared, tid);
    if is_main || shared.stop.load(Ordering::Acquire) {
        coord_wake.notify_event();
    }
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
    // Clean any sharded `0x1A..0x1D` / `0x34` wait BEFORE locking `kernel` (strict lock order).
    let affected_pi_owner = shared.sync_table.remove_thread_waiter(tid);
    let mut kernel = shared.kernel.lock();
    if let Some(act) = kernel
        .thread_host_data(tid)
        .and_then(|d| d.downcast_ref::<ThreadActivityState>())
    {
        act.detach_counter_ptr();
    }
    kernel.clear_thread_host_data(tid);
    if kernel.thread(tid).is_some_and(|t| !t.terminated) {
        kernel.terminate_thread_by_id(tid);
    }
    if let Some(owner) = affected_pi_owner {
        kernel.recompute_priority_inheritance(owner);
    }
    if let Some((tls_addr, tag_handle)) = worker_res {
        if tag_handle != 0 {
            let _ = kernel.close_handle(shared.pid, tag_handle);
        }
        let _ =
            kernel.unmap_process_region(shared.pid, tls_addr, TLS_PAGES, MemoryState::THREAD_LOCAL);
    }
    let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
    drop(kernel);
    unparks.finish(&shared.sched_notify);
    // Removing under `thread_activity.write()` also acts as a full barrier for
    // any concurrent reader calling `zero_jit_counter` before `ctx` drops.
    if let Some(act) = shared.sched_notify.remove_activity(tid) {
        act.detach_counter_ptr();
        act.terminated.store(true, Ordering::Release);
        if act.counted_unblocked.swap(false, Ordering::AcqRel) {
            shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
        }
        let flags = act
            .sched_flags
            .fetch_and(!SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
        if (flags & SCHED_FLAG_ACTIVITY_PAUSE) != 0 {
            shared
                .active_thread_activity_pauses
                .fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _ = shared.spawned.lock().expect("spawned").remove(&tid);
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

/// Nanosecond threshold (`2^60` ns, ~36.5 years) at or above which positive
/// guest wait timeouts (e.g. `i64::MAX` sentinels) are effectively infinite and
/// skip `KTimeManager` timer scheduling.
const SENTINEL_INFINITE_TIMEOUT_NS: i64 = 1i64 << 60;

/// Returns `true` iff `timeout` is a positive finite nanosecond timeout that
/// should be registered with `KTimeManager` (excluding `<= 0` and sentinel
/// values `>= 2^60` ns such as `i64::MAX`).
#[inline]
const fn is_finite_timeout(timeout: i64) -> bool {
    timeout > 0 && timeout < SENTINEL_INFINITE_TIMEOUT_NS
}

fn cpu_prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_CPU_PROF").is_some())
}

static CPU_PROF_SVC_CNT: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];
static CPU_PROF_SVC_NS: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];
static CPU_PROF_SVC_PARK_BY_SVC_NS: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];
static CPU_PROF_SVC_LOCK_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_SVC_BODY_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_SVC_PARK_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_IPC_YIELD_SLEEP: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_JIT_EXEC_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_CORE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_SCHED_PARK_NS: AtomicU64 = AtomicU64::new(0);
static CPU_PROF_SLOT_HANDOFF_NS: AtomicU64 = AtomicU64::new(0);

#[allow(clippy::cast_precision_loss)]
fn dump_cpu_prof() {
    if !cpu_prof_enabled() {
        return;
    }
    let total_svc: u64 = CPU_PROF_SVC_CNT
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .sum();
    let total_svc_ns: u64 = CPU_PROF_SVC_NS
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .sum();
    let lock_ms = CPU_PROF_SVC_LOCK_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let body_ms = CPU_PROF_SVC_BODY_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let park_ms = CPU_PROF_SVC_PARK_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let jit_ms = CPU_PROF_JIT_EXEC_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let cwait_ms = CPU_PROF_CORE_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let sched_park_ms = CPU_PROF_SCHED_PARK_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let slot_handoff_ms = CPU_PROF_SLOT_HANDOFF_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let ipc_ys = CPU_PROF_IPC_YIELD_SLEEP.load(Ordering::Relaxed);
    let (sem_y, sem_f) = ryujinx_graphics_gpu::engine::gpfifo::gpfifo_device::diag_sem_stats();
    eprintln!(
        "[prof-cpu-detail] jit_exec={jit_ms:.1}ms core_wait={cwait_ms:.1}ms sched_park={sched_park_ms:.1}ms slot_handoff={slot_handoff_ms:.1}ms | svcs={total_svc}(active={:.1}ms: lock={lock_ms:.1}ms body={body_ms:.1}ms park={park_ms:.1}ms) ipc_yield_sleep={ipc_ys} | gpfifo_sem[yields={sem_y} force_steps={sem_f}]",
        total_svc_ns as f64 / 1e6,
    );
    let mut top: Vec<(usize, u64, u64, u64)> = (0..128)
        .filter_map(|i| {
            let c = CPU_PROF_SVC_CNT[i].load(Ordering::Relaxed);
            (c > 0).then_some((
                i,
                c,
                CPU_PROF_SVC_NS[i].load(Ordering::Relaxed),
                CPU_PROF_SVC_PARK_BY_SVC_NS[i].load(Ordering::Relaxed),
            ))
        })
        .collect();
    top.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));
    for &(svc, c, ns, svc_park_ns) in top.iter().take(12) {
        eprintln!(
            "[prof-cpu-svc]   svc={svc:#04x} count={c} active={:.1}ms avg={:.1}us park={:.1}ms",
            ns as f64 / 1e6,
            ns as f64 / 1e3 / c.max(1) as f64,
            svc_park_ns as f64 / 1e6,
        );
    }
    let ipc_top = ryujinx_horizon::sf::server::ipc_prof_snapshot();
    for &(svc_type, cmd, c, ns) in ipc_top.iter().take(12) {
        let base = svc_type.split('<').next().unwrap_or(svc_type);
        let short = base.rsplit("::").next().unwrap_or(base);
        eprintln!(
            "[prof-cpu-ipc]   svc={short} cmd={cmd} count={c} active={:.1}ms avg={:.1}us",
            ns as f64 / 1e6,
            ns as f64 / 1e3 / c.max(1) as f64,
        );
    }
}

/// Register + lock-free [`ryujinx_cpu::GuestMemoryView`] [`GuestContext`]
/// adapter for high-frequency kernel synchronization SVCs (`WaitForAddress`,
/// `SignalToAddress`, `ArbitrateLock`, `ArbitrateUnlock`, `WaitProcessWideKeyAtomic`,
/// `SignalProcessWideKey`, `WaitSynchronization`, `QueryMemory`), eliminating
/// `shared.space`, `shared.server`, and `shared.exit` lock acquisitions.
struct ViewGuestContext<'a> {
    ctx: &'a NativeContext,
    view: &'a ryujinx_cpu::GuestMemoryView,
}

impl GuestContext for ViewGuestContext<'_> {
    fn read_register(&self, index: usize) -> u64 {
        self.ctx.get_x(index)
    }
    fn write_register(&mut self, index: usize, value: u64) {
        self.ctx.set_x(index, value);
    }
    fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
        self.view.read_vec(address, len)
    }
    fn read_memory_into(&self, address: u64, buf: &mut [u8]) {
        self.view.read(address, buf);
    }
    fn write_memory(&mut self, address: u64, data: &[u8]) {
        self.view.write(address, data);
    }
    fn atomic_load_u32(&self, address: u64) -> Option<u32> {
        self.view.atomic_load_u32(address)
    }
    fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
        self.view.atomic_store_u32(address, value)
    }
    fn atomic_compare_exchange_u32(
        &mut self,
        address: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        self.view.atomic_compare_exchange_u32(address, current, new)
    }
    fn atomic_load_u64(&self, address: u64) -> Option<u64> {
        self.view.atomic_load_u64(address)
    }
    fn atomic_load_u32_seqcst(&self, address: u64) -> Option<u32> {
        if (address & 3) != 0 || !self.view.is_mapped(address) {
            return None;
        }
        let ptr = self.view.native_memory_base().wrapping_add(address) as *const AtomicU32;
        // SAFETY: `native_memory_base()` is page-aligned and `address` is 4-byte aligned and mapped.
        Some(u32::from_le(unsafe { (*ptr).load(Ordering::SeqCst) }))
    }
    fn atomic_load_u64_seqcst(&self, address: u64) -> Option<u64> {
        if (address & 7) != 0 || !self.view.is_mapped(address) {
            return None;
        }
        let ptr = self.view.native_memory_base().wrapping_add(address) as *const AtomicU64;
        // SAFETY: `native_memory_base()` is page-aligned and `address` is 8-byte aligned and mapped.
        Some(u64::from_le(unsafe { (*ptr).load(Ordering::SeqCst) }))
    }
}

/// Register-only [`GuestContext`] adapter for high-frequency kernel SVCs that
/// never read or write guest memory (`svcSleepThread`, `svcResetSignal`,
/// `svcSignalEvent`, `svcClearEvent`, `svcGetInfo`, thread property SVCs, etc.),
/// allowing them to execute without acquiring `shared.space`.
struct RegsOnlyGuest<'a>(&'a NativeContext);

impl GuestContext for RegsOnlyGuest<'_> {
    fn read_register(&self, index: usize) -> u64 {
        self.0.get_x(index)
    }
    fn write_register(&mut self, index: usize, value: u64) {
        self.0.set_x(index, value);
    }
    fn read_memory(&self, _address: u64, len: usize) -> Vec<u8> {
        vec![0; len]
    }
    fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
}

/// Whether `thread` sleeps in a kernel wait, which ends with a wake that publishes
/// its result.
///
/// Pausing a thread through `svcSetThreadActivity` makes it unrunnable as well, but
/// leaves its run state alone.
const fn is_in_kernel_wait(thread: &KThread) -> bool {
    thread.sched_state.low() == ThreadSchedState::PAUSED.low()
}

/// Lock-free no-op fast path for `svcSetThreadPriority` (`0x0D`) covering both
/// `SELF_THREAD_HANDLE` and all real process thread handles. Re-validates the
/// handle after reading `cached_base_priority` for linearizability against a
/// concurrent `CloseHandle`.
#[inline]
fn try_fast_set_thread_priority(
    shared: &ThreadedShared,
    tid: ThreadId,
    ctx: &NativeContext,
) -> bool {
    #[allow(clippy::cast_possible_truncation)]
    let raw_handle = (ctx.get_x(0) & 0xFFFF_FFFF) as u32;
    let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
    let new_prio = if shared.is_64bit {
        ctx.get_x(1)
    } else {
        ctx.get_x(1) & 0xFFFF_FFFF
    };
    if new_prio >= ryujinx_kernel::threading::PRIORITIES_COUNT as u64 {
        return false;
    }
    #[allow(clippy::cast_possible_truncation)]
    let prio_usize = new_prio as usize;
    #[allow(clippy::cast_possible_truncation)]
    let prio_u8 = new_prio as u8;
    let allowed = shared.allowed_thread_prios_mask;
    if allowed != 0 && ((allowed >> prio_usize) & 1) == 0 {
        return false;
    }
    let is_self = handle == ryujinx_kernel::process::SELF_THREAD_HANDLE;
    let target_tid = if is_self {
        Some(tid)
    } else {
        shared.sync_table.resolve_thread_handle(raw_handle)
    };
    let Some(target_tid) = target_tid else {
        return false;
    };
    shared.sync_table.cached_base_priority(target_tid) == Some(prio_u8)
        && (is_self || shared.sync_table.resolve_thread_handle(raw_handle) == Some(target_tid))
}

/// Service one SVC on a host thread: run it through the full [`handle_svc`]
/// machinery under the minimal required shared locks, spawn host threads for
/// any newly-started guest threads, then reconcile host-thread park state with
/// the kernel (retaining `held_core` across fast non-blocking SVCs so unblocked
/// calls avoid `CoreSlot` mutex/condvar round-trips and 768-byte register copies).
#[allow(clippy::too_many_lines)]
fn service_threaded_svc(
    svc: u32,
    ctx: &NativeContext,
    tid: ThreadId,
    ipc_buffer: u64,
    my_activity: &Arc<ThreadActivityState>,
    shared: &ThreadedShared,
    coord_wake: &Arc<CoordinatorWake>,
) {
    let t_svc_total = cpu_prof_enabled().then(Instant::now);
    ctx.clear_exclusive_address();
    svc_trace(svc, ctx, tid);
    if svc == ryujinx_kernel::kernel::svc::SET_THREAD_ACTIVITY {
        handle_set_thread_activity_svc(ctx, tid, shared, coord_wake);
        return;
    }
    if svc == ryujinx_kernel::kernel::svc::GET_THREAD_CONTEXT3 {
        handle_get_thread_context3_svc(ctx, tid, shared);
        return;
    }
    let user_preemption_disabled = svc != ryujinx_kernel::kernel::svc::SYNCHRONIZE_PREEMPTION_STATE
        && read_user_disable_count(shared.memory_base, shared.addr_space_size, ipc_buffer) != 0;
    // Lock-free fast path for `svcGetSystemTick` (0x1E) when user preemption is
    // not disabled: strictly monotonic via CAS without contending on `kernel`.
    if svc == ryujinx_kernel::kernel::svc::GET_SYSTEM_TICK && !user_preemption_disabled {
        let now_ticks =
            ryujinx_common::performance_counter::PerformanceCounter::guest_system_tick();
        let mut prev = shared.monotonic_system_tick.load(Ordering::Relaxed);
        let tick = loop {
            let next = now_ticks.max(prev.saturating_add(1));
            match shared.monotonic_system_tick.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break next,
                Err(cur) => prev = cur,
            }
        };
        if shared.is_64bit {
            ctx.set_x(0, tick);
        } else {
            ctx.set_x(0, tick & 0xFFFF_FFFF);
            ctx.set_x(1, tick >> 32);
            zero_a32_tail_regs(ctx, false, 2);
        }
        if let Some(t0) = t_svc_total {
            let idx = (svc as usize).min(127);
            CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
            CPU_PROF_SVC_NS[idx].fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        return;
    }
    let mut raw_wait_timeout = if matches!(
        svc,
        ryujinx_kernel::kernel::svc::SLEEP_THREAD
            | ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
            | ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC
            | ryujinx_kernel::kernel::svc::WAIT_SYNCHRONIZATION
    ) {
        read_blocking_svc_timeout(svc, ctx, shared.is_64bit)
    } else {
        0
    };
    let is_yield = svc == ryujinx_kernel::kernel::svc::SLEEP_THREAD && raw_wait_timeout <= 0;
    if !is_yield && my_activity.noop_yields.load(Ordering::Relaxed) != 0 {
        // Anything but another yield ends a polling streak. (`svcGetSystemTick`
        // returned above: reading the clock between yields is still polling.)
        my_activity.noop_yields.store(0, Ordering::Relaxed);
    }
    let held_core = my_activity.held_core.load(Ordering::Acquire);

    // Lock-free zero-`kernel.lock()` fast paths for the hottest Switch 2
    // cooperative-yield and userspace-synchronization SVCs (`svcSleepThread(<=0)`,
    // `svcWaitForAddress` non-blocking / failed-predicate, `svcSignalToAddress`
    // uncontended / failed-CAS, and `svcArbitrateLock` owner-already-changed).
    let svc_permitted_fast = svc < 128 && (shared.permitted_svcs & (1u128 << svc)) != 0;
    let fast_core_ready = !user_preemption_disabled
        && svc_permitted_fast
        && usize::from(held_core) < MAX_GUEST_CORES
        && (my_activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK) == 0;
    if fast_core_ready {
        let record_fast_svc = || {
            if let Some(t0) = t_svc_total {
                let idx = (svc as usize).min(127);
                CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
                CPU_PROF_SVC_NS[idx].fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
        };
        let mask_addr = |v: u64| if shared.is_64bit { v } else { v & 0xFFFF_FFFF };
        let core_idx = usize::from(held_core);
        match svc {
            ryujinx_kernel::kernel::svc::SLEEP_THREAD if raw_wait_timeout <= 0 => {
                let still_selected = shared.sched_notify.cores[core_idx]
                    .selected
                    .load(Ordering::Acquire)
                    == tid;
                let is_noop = still_selected
                    && if raw_wait_timeout == 0 {
                        !shared.sched_notify.cores[core_idx]
                            .has_same_prio_sibling
                            .load(Ordering::Acquire)
                    } else if raw_wait_timeout == -1 {
                        if shared
                            .sched_notify
                            .has_seen_yield_neg1
                            .load(Ordering::Relaxed)
                        {
                            !shared.sched_notify.cores[core_idx]
                                .has_eligible_yield_neg1
                                .load(Ordering::Acquire)
                        } else {
                            shared
                                .sched_notify
                                .has_seen_yield_neg1
                                .store(true, Ordering::Release);
                            false
                        }
                    } else {
                        shared.sched_notify.cores[core_idx]
                            .can_yield_to_any_noop
                            .load(Ordering::Acquire)
                    };
                if is_noop {
                    if !shared.is_64bit {
                        zero_a32_tail_regs(ctx, false, 0);
                    }
                    let mut svc_park_ns = back_off_noop_yield(
                        my_activity,
                        shared.host_contention_tier,
                        t_svc_total.is_some(),
                        Some((&shared.sched_notify, tid)),
                    );
                    let lost_or_deselected = my_activity.held_core.load(Ordering::Acquire)
                        == NO_HELD_CORE
                        || my_activity.sched_flags.load(Ordering::Acquire) != 0;
                    if lost_or_deselected {
                        if my_activity.noop_yields.load(Ordering::Relaxed) != 0 {
                            my_activity.noop_yields.store(0, Ordering::Relaxed);
                        }
                        if !shared.stop.load(Ordering::Acquire) {
                            let t_park = cpu_prof_enabled().then(Instant::now);
                            snapshot_svc_registers(ctx, my_activity, shared);
                            let acquired = park_until_selected(shared, tid, my_activity, None);
                            if let Some(t0) = t_park {
                                svc_park_ns = svc_park_ns.saturating_add(
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                );
                            }
                            if !acquired {
                                ctx.stop_running();
                            }
                        }
                    }
                    if shared.stop.load(Ordering::Acquire) {
                        release_held_core(&shared.sched_notify, tid, my_activity);
                        ctx.stop_running();
                    }
                    if let Some(t0) = t_svc_total {
                        let idx = (svc as usize).min(127);
                        let active_ns = u64::try_from(t0.elapsed().as_nanos())
                            .unwrap_or(u64::MAX)
                            .saturating_sub(svc_park_ns);
                        CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
                        CPU_PROF_SVC_NS[idx].fetch_add(active_ns, Ordering::Relaxed);
                        if svc_park_ns > 0 {
                            CPU_PROF_SVC_PARK_NS.fetch_add(svc_park_ns, Ordering::Relaxed);
                            CPU_PROF_SVC_PARK_BY_SVC_NS[idx]
                                .fetch_add(svc_park_ns, Ordering::Relaxed);
                        }
                    }
                    return;
                }
            }
            ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
                if SYNC_WATCH.get().is_none_or(Vec::is_empty) =>
            {
                let address = mask_addr(ctx.get_x(0));
                let arb_type = (ctx.get_x(1) & 0xFFFF_FFFF) as u32;
                let raw_value = if shared.is_64bit {
                    ctx.get_x(2)
                } else {
                    ctx.get_x(2) & 0xFFFF_FFFF
                };
                let fast_code: Option<u64> = match arb_type {
                    0 | 2 if address % 4 == 0 => {
                        shared.memory_view.atomic_load_u32(address).and_then(|raw| {
                            let cur = i32::from_ne_bytes(raw.to_ne_bytes());
                            #[allow(clippy::cast_possible_truncation)]
                            let val = raw_value as i32;
                            let cond = if arb_type == 0 { cur < val } else { cur == val };
                            if !cond {
                                Some(u64::from(u32::from_ne_bytes(
                                    ryujinx_horizon_common::kernel_result::INVALID_STATE
                                        .error_code()
                                        .to_ne_bytes(),
                                )))
                            } else if raw_wait_timeout == 0 {
                                Some(u64::from(u32::from_ne_bytes(
                                    ryujinx_horizon_common::kernel_result::TIMED_OUT
                                        .error_code()
                                        .to_ne_bytes(),
                                )))
                            } else {
                                None
                            }
                        })
                    }
                    1 if address % 4 == 0 => {
                        // `DecrementAndWaitIfLessThan`: when `cur >= val`, guest memory is
                        // untouched and Horizon returns `INVALID_STATE` immediately.
                        shared.memory_view.atomic_load_u32(address).and_then(|raw| {
                            let cur = i32::from_ne_bytes(raw.to_ne_bytes());
                            #[allow(clippy::cast_possible_truncation)]
                            let val = raw_value as i32;
                            (cur >= val).then(|| {
                                u64::from(u32::from_ne_bytes(
                                    ryujinx_horizon_common::kernel_result::INVALID_STATE
                                        .error_code()
                                        .to_ne_bytes(),
                                ))
                            })
                        })
                    }
                    3 if shared.is_64bit && address % 8 == 0 => {
                        shared.memory_view.atomic_load_u64(address).and_then(|cur| {
                            if cur != raw_value {
                                Some(u64::from(u32::from_ne_bytes(
                                    ryujinx_horizon_common::kernel_result::INVALID_STATE
                                        .error_code()
                                        .to_ne_bytes(),
                                )))
                            } else if raw_wait_timeout == 0 {
                                Some(u64::from(u32::from_ne_bytes(
                                    ryujinx_horizon_common::kernel_result::TIMED_OUT
                                        .error_code()
                                        .to_ne_bytes(),
                                )))
                            } else {
                                None
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(code) = fast_code {
                    ctx.set_x(0, code);
                    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                    record_fast_svc();
                    return;
                }
            }
            ryujinx_kernel::kernel::svc::SIGNAL_TO_ADDRESS
                if SYNC_WATCH.get().is_none_or(Vec::is_empty) =>
            {
                let address = mask_addr(ctx.get_x(0));
                let sig_type = (ctx.get_x(1) & 0xFFFF_FFFF) as u32;
                let expected = (ctx.get_x(2) & 0xFFFF_FFFF) as u32;
                if let FastSignalOutcome::Handled(code) = try_fast_signal_to_address(
                    &shared.memory_view,
                    &shared.arbiter_bucket_counts,
                    address,
                    sig_type,
                    expected,
                ) {
                    ctx.set_x(0, code);
                    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                    record_fast_svc();
                    return;
                }
            }
            ryujinx_kernel::kernel::svc::SIGNAL_PROCESS_WIDE_KEY
                if SYNC_WATCH.get().is_none_or(Vec::is_empty) =>
            {
                let address = mask_addr(ctx.get_x(0));
                let clear_word = || {
                    if shared.memory_view.atomic_load_u32(address) != Some(0) {
                        let _ = shared.memory_view.atomic_store_u32(address, 0);
                    }
                };
                if address % 4 == 0
                    && try_signal_idle_condvar(&shared.condvar_bucket_counts, address, clear_word)
                {
                    ctx.set_x(0, 0);
                    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                    record_fast_svc();
                    return;
                }
            }
            ryujinx_kernel::kernel::svc::ARBITRATE_LOCK
                if SYNC_WATCH.get().is_none_or(Vec::is_empty) =>
            {
                let owner_handle = (ctx.get_x(0) & 0xFFFF_FFFF) as u32;
                let address = mask_addr(ctx.get_x(1));
                if address % 4 == 0 {
                    if let Some(mutex_value) = shared.memory_view.atomic_load_u32(address) {
                        if mutex_value
                            != (owner_handle | ryujinx_kernel::kernel::MUTEX_HAS_LISTENERS_MASK)
                        {
                            ctx.set_x(0, 0);
                            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                            record_fast_svc();
                            return;
                        }
                    }
                }
            }
            ryujinx_kernel::kernel::svc::SET_THREAD_PRIORITY => {
                if try_fast_set_thread_priority(shared, tid, ctx) {
                    ctx.set_x(0, 0);
                    zero_a32_tail_regs(ctx, shared.is_64bit, 1);
                    record_fast_svc();
                    return;
                }
            }
            _ if ProcessMemoryHandle::is_decoupled_memory_svc(svc) => {
                if let Some(ref mem) = shared.process_memory {
                    let mut guest = ViewGuestContext {
                        ctx,
                        view: &shared.memory_view,
                    };
                    let handled = if shared.is_64bit {
                        mem.handle_memory_svc(svc, &mut guest)
                    } else {
                        mem.handle_memory_svc_32(svc, &mut guest)
                    };
                    if handled {
                        record_fast_svc();
                        if my_activity.sched_flags.load(Ordering::Relaxed) != 0
                            && !wait_until_selected_or_stop(
                                my_activity,
                                tid,
                                ctx.get_x(30),
                                ctx,
                                shared,
                            )
                        {
                            ctx.stop_running();
                        }
                        return;
                    }
                }
            }
            _ => {}
        }
    }
    // 64-shard `SyncTable` path for `0x1A..0x1D` (`ARBITRATE_LOCK`,
    // `ARBITRATE_UNLOCK`, `WAIT_PROCESS_WIDE_KEY_ATOMIC`,
    // `SIGNAL_PROCESS_WIDE_KEY`) and `0x34..0x35` (`WAIT_FOR_ADDRESS`,
    // `SIGNAL_TO_ADDRESS`), strictly obeying lock order
    // `SyncShard[lo] -> SyncShard[hi] -> kernel.lock()`.
    if matches!(
        svc,
        ryujinx_kernel::kernel::svc::ARBITRATE_LOCK
            | ryujinx_kernel::kernel::svc::ARBITRATE_UNLOCK
            | ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC
            | ryujinx_kernel::kernel::svc::SIGNAL_PROCESS_WIDE_KEY
            | ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
            | ryujinx_kernel::kernel::svc::SIGNAL_TO_ADDRESS
    ) {
        service_sharded_sync_svc(
            svc,
            ctx,
            tid,
            ipc_buffer,
            my_activity,
            shared,
            user_preemption_disabled,
            svc_permitted_fast,
            raw_wait_timeout,
            held_core,
            t_svc_total,
        );
        return;
    }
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
            let (pinned, unparks) = {
                let mut kernel = shared.kernel.lock();
                if kernel.try_pin_thread(shared.pid, usize::try_from(core).unwrap_or(0), tid) {
                    write_user_interrupt_flag(
                        shared.memory_base,
                        shared.addr_space_size,
                        ipc_buffer,
                        1,
                    );
                    let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                    drop(kernel);
                    (true, unparks)
                } else {
                    (false, PendingUnparks::empty())
                }
            };
            unparks.finish(&shared.sched_notify);
            if pinned {
                shared.sched_notify.notify_all_core_slots();
            }
        }
        ctx.set_x(0, core);
        zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        return;
    }
    // Fast lock-decoupled path for `svcSendSyncRequest` / `WithUserBuffer`
    // (`audren`, `fs`, `nvdrv`, `vi`, `hid`): executes `ServerManager` dispatch
    // over lock-free `GuestMemoryView` with fine-grained per-service locking
    // and WITHOUT holding `shared.kernel.lock()` or `shared.space.lock()`, so
    // all Switch 2 cores run independent IPC services and synchronization SVCs
    // concurrently.
    if svc == SVC_SEND_SYNC_REQUEST || svc == SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER {
        if user_preemption_disabled {
            let (pinned, unparks) = {
                let mut kernel = shared.kernel.lock();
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
                    let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                    drop(kernel);
                    (true, unparks)
                } else {
                    (false, PendingUnparks::empty())
                }
            };
            unparks.finish(&shared.sched_notify);
            if pinned {
                shared.sched_notify.notify_all_core_slots();
            }
        }
        let mask_addr = |v: u64| if shared.is_64bit { v } else { v & 0xFFFF_FFFF };
        let (ipc_addr, handle) = if svc == SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER {
            (
                mask_addr(ctx.get_x(0)),
                u32::try_from(ctx.get_x(2) & 0xFFFF_FFFF).unwrap_or(0),
            )
        } else {
            (
                ipc_buffer,
                u32::try_from(ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0),
            )
        };
        // Lend our virtual core slot BEFORE IPC dispatch (unless pinned by
        // user-mode preemption disable) so multi-hundred-microsecond
        // `audren`/`fs`/`nvdrv` IPCs never stall a higher-priority guest thread
        // waiting to execute on this core, while an uncontended call keeps the
        // core without rescheduling.
        if !user_preemption_disabled {
            lend_held_core(&shared.sched_notify, tid, my_activity);
        }
        // `svcSetThreadActivity` need not wait for the service to answer: the
        // pause is noticed below, before any guest code runs.
        let may_be_paused = shared.has_used_thread_activity.load(Ordering::Relaxed);
        if may_be_paused {
            snapshot_svc_registers(ctx, my_activity, shared);
            my_activity.begin_quiescence();
        }
        // Drop what this host thread read other than for a request, as during startup.
        // Start time is captured lazily on the first `storage_timing::note_read`,
        // skipping both clock reads on the ~98% of IPCs that do zero storage I/O.
        storage_timing::clear_read_bytes();
        let mut outcome = {
            if terminate_chain_enabled() {
                let space = shared.space.lock().expect("space");
                maybe_dump_terminate_chain(ctx, &space, ipc_addr);
            }
            let invalidate = |s: u64, e: u64| shared.jit.invalidate(s, e);
            let outcome = dispatch_send_sync_request_threaded(
                &shared.server,
                &shared.kernel,
                shared.pid,
                &shared.memory_view,
                ipc_addr,
                handle,
                Some(&shared.dynamic_code_ranges),
                Some(&invalidate),
            );
            if outcome.result == 0xF601 && svc_trace_enabled() {
                let space = shared.space.lock().expect("space");
                dump_unrouted_request(ctx, &space, handle);
            }
            outcome
        };
        if may_be_paused {
            let _ = my_activity.end_quiescence();
        }
        if !user_preemption_disabled {
            reclaim_lent_core(&shared.sched_notify, tid, my_activity);
        }
        // A guest thread waits as long for its data as it would on a console. The
        // host is done sooner, which is why games would otherwise stream faster than
        // their worker threads were meant to keep up with.
        if outcome.defer_wait_event.is_none() {
            if let Some((read_bytes, requested_ns)) = storage_timing::take_read_span() {
                let answered_ns = PerformanceCounter::guest_elapsed_nanoseconds();
                let delay =
                    shared
                        .storage_timing
                        .reply_delay(requested_ns, answered_ns, read_bytes);
                outcome.defer_sleep_ns = outcome.defer_sleep_ns.max(delay);
            }
        }
        ctx.set_x(0, u64::from(outcome.result));
        zero_a32_tail_regs(ctx, shared.is_64bit, 1);

        let timeout_fixup = IpcTimeoutFixup::take_from(&mut outcome);
        let mut blocked_after_ipc = false;
        let mut schedule_timeout = false;
        let mut ipc_wait_gen = 0u64;
        let mut raw_ipc_timeout = i64::try_from(outcome.defer_sleep_ns).unwrap_or(i64::MAX);
        let mut ipc_unparks = PendingUnparks::empty();
        let mut early_released_core = None;
        // Direct zero-hop wakeups in `event_signal_hook` (plus `run_coordinator`
        // fallback when contended) deliver service-event signals without
        // forcing every post-IPC core to contend on `kernel.lock()`.
        let need_kernel = outcome.defer_wait_event.is_some()
            || outcome.defer_sleep_ns > 0
            || shared.unblocked_workers.load(Ordering::Acquire) > 0;
        if need_kernel {
            let t_lock = cpu_prof_enabled().then(Instant::now);
            let mut kernel = shared.kernel.lock();
            let t_body = t_lock.map(|t0| {
                let now = Instant::now();
                CPU_PROF_SVC_LOCK_NS.fetch_add(
                    u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                now
            });
            if let Some(wait_event) = outcome.defer_wait_event {
                let timed = outcome.defer_sleep_ns > 0;
                if kernel.wait_on_readable_event(tid, wait_event.readable(), timed) {
                    blocked_after_ipc = true;
                } else {
                    raw_ipc_timeout = 0;
                }
            } else if outcome.defer_sleep_ns > 0 {
                kernel.sleep_thread_timed(tid);
                blocked_after_ipc = true;
            }
            let woke_sync = kernel.reconcile_sync_waits();
            if !blocked_after_ipc
                && raw_ipc_timeout == 0
                && !shared.stop.load(Ordering::Acquire)
                && shared.unblocked_workers.load(Ordering::Acquire) > 0
                && claim_fresh_worker(&kernel, tid, &shared.unblocked_workers)
            {
                CPU_PROF_IPC_YIELD_SLEEP.fetch_add(1, Ordering::Relaxed);
                kernel.sleep_thread_timed(tid);
                blocked_after_ipc = true;
                raw_ipc_timeout = 250_000;
            }
            if blocked_after_ipc {
                if my_activity.counted_unblocked.swap(false, Ordering::AcqRel) {
                    shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
                }
                if !shared.stop.load(Ordering::Acquire) && is_finite_timeout(raw_ipc_timeout) {
                    schedule_timeout = true;
                    ipc_wait_gen = kernel.current_wait_generation(tid);
                }
            }
            if blocked_after_ipc || woke_sync {
                ipc_unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
            }
            if blocked_after_ipc
                || (my_activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK)
                    != 0
            {
                early_released_core =
                    release_held_core_owner_only(&shared.sched_notify, tid, my_activity);
                if let Some(c) = early_released_core {
                    ipc_unparks.clear_core_notify(c);
                }
            }
            if let Some(t0) = t_body {
                CPU_PROF_SVC_BODY_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            drop(kernel);
        }
        let deselected =
            (my_activity.sched_flags.load(Ordering::SeqCst) & SCHED_FLAGS_DESELECTED_MASK) != 0;
        // Hand the core over BEFORE unparking whoever runs on it next.
        if let Some(c) = early_released_core {
            finish_early_released_core(&shared.sched_notify, c);
        } else if blocked_after_ipc || deselected {
            if let Some(c) = release_held_core(&shared.sched_notify, tid, my_activity) {
                ipc_unparks.clear_core_notify(c);
            }
        }
        ipc_unparks.finish(&shared.sched_notify);
        if schedule_timeout {
            let ns = u64::try_from(raw_ipc_timeout).unwrap_or(u64::MAX);
            shared.time_manager.schedule_future_invocation_gen(
                tid,
                ipc_wait_gen,
                Duration::from_nanos(ns),
            );
        }
        let mut svc_park_ns = 0u64;
        if !shared.stop.load(Ordering::Acquire)
            && (blocked_after_ipc
                || deselected
                || my_activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE)
        {
            let t_park = cpu_prof_enabled().then(Instant::now);
            snapshot_svc_registers(ctx, my_activity, shared);
            let _ = park_until_selected(shared, tid, my_activity, None);
            if let Some(t0) = t_park {
                svc_park_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                CPU_PROF_SVC_PARK_NS.fetch_add(svc_park_ns, Ordering::Relaxed);
            }
        }
        if shared.stop.load(Ordering::Acquire) || my_activity.terminated.load(Ordering::Acquire) {
            release_held_core(&shared.sched_notify, tid, my_activity);
            ctx.stop_running();
            return;
        }
        if let Some(fixup) = timeout_fixup {
            fixup.apply(&shared.memory_view);
        }
        if let Some(t0) = t_svc_total {
            let idx = (svc as usize).min(127);
            let active_ns = u64::try_from(t0.elapsed().as_nanos())
                .unwrap_or(u64::MAX)
                .saturating_sub(svc_park_ns);
            CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
            CPU_PROF_SVC_NS[idx].fetch_add(active_ns, Ordering::Relaxed);
            if svc_park_ns > 0 {
                CPU_PROF_SVC_PARK_BY_SVC_NS[idx].fetch_add(svc_park_ns, Ordering::Relaxed);
            }
        }
        return;
    }

    if svc == ryujinx_kernel::kernel::svc::SLEEP_THREAD
        && raw_wait_timeout == -1
        && !shared
            .sched_notify
            .has_seen_yield_neg1
            .load(Ordering::Relaxed)
    {
        shared
            .sched_notify
            .has_seen_yield_neg1
            .store(true, Ordering::Release);
    }

    let is_condvar_wait = svc == ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC;
    let is_arbiter_wait = svc == ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS;
    let is_sync_wait = svc == ryujinx_kernel::kernel::svc::WAIT_SYNCHRONIZATION;
    let is_readonly_nonblocking_svc = matches!(
        svc,
        ryujinx_kernel::kernel::svc::SET_HEAP_SIZE
            | ryujinx_kernel::kernel::svc::SET_MEMORY_PERMISSION
            | ryujinx_kernel::kernel::svc::SET_MEMORY_ATTRIBUTE
            | ryujinx_kernel::kernel::svc::MAP_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_MEMORY
            | ryujinx_kernel::kernel::svc::GET_SYSTEM_TICK
            | ryujinx_kernel::kernel::svc::GET_CURRENT_PROCESSOR_NUMBER
            | ryujinx_kernel::kernel::svc::GET_THREAD_ID
            | ryujinx_kernel::kernel::svc::GET_PROCESS_ID
            | ryujinx_kernel::kernel::svc::GET_INFO
            | ryujinx_kernel::kernel::svc::QUERY_MEMORY
            | ryujinx_kernel::kernel::svc::GET_THREAD_PRIORITY
            | ryujinx_kernel::kernel::svc::GET_THREAD_CORE_MASK
            | ryujinx_kernel::kernel::svc::OUTPUT_DEBUG_STRING
            | ryujinx_kernel::kernel::svc::MAP_PHYSICAL_MEMORY_UNSAFE
            | ryujinx_kernel::kernel::svc::UNMAP_PHYSICAL_MEMORY_UNSAFE
            | ryujinx_kernel::kernel::svc::MAP_PHYSICAL_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_PHYSICAL_MEMORY
            | ryujinx_kernel::kernel::svc::SET_UNSAFE_LIMIT
            | ryujinx_kernel::kernel::svc::FLUSH_ENTIRE_DATA_CACHE
            | ryujinx_kernel::kernel::svc::FLUSH_DATA_CACHE
            | ryujinx_kernel::kernel::svc::FLUSH_PROCESS_DATA_CACHE
            | ryujinx_kernel::kernel::svc::SET_GPU_MEMORY_ATTRIBUTE
            | ryujinx_kernel::kernel::svc::MAP_INSECURE_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_INSECURE_MEMORY
    );
    // High-frequency kernel-only SVCs that never touch `ServerManager`, `space`, or `exit`.
    let is_kernel_only_regs_svc = matches!(
        svc,
        ryujinx_kernel::kernel::svc::SET_HEAP_SIZE
            | ryujinx_kernel::kernel::svc::SET_MEMORY_PERMISSION
            | ryujinx_kernel::kernel::svc::SET_MEMORY_ATTRIBUTE
            | ryujinx_kernel::kernel::svc::MAP_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_MEMORY
            | ryujinx_kernel::kernel::svc::SLEEP_THREAD
            | ryujinx_kernel::kernel::svc::RESET_SIGNAL
            | ryujinx_kernel::kernel::svc::SIGNAL_EVENT
            | ryujinx_kernel::kernel::svc::CLEAR_EVENT
            | ryujinx_kernel::kernel::svc::GET_INFO
            | ryujinx_kernel::kernel::svc::GET_SYSTEM_TICK
            | ryujinx_kernel::kernel::svc::GET_THREAD_ID
            | ryujinx_kernel::kernel::svc::GET_PROCESS_ID
            | ryujinx_kernel::kernel::svc::GET_THREAD_PRIORITY
            | ryujinx_kernel::kernel::svc::SET_THREAD_PRIORITY
            | ryujinx_kernel::kernel::svc::GET_THREAD_CORE_MASK
            | ryujinx_kernel::kernel::svc::SET_THREAD_CORE_MASK
            | ryujinx_kernel::kernel::svc::MAP_PHYSICAL_MEMORY_UNSAFE
            | ryujinx_kernel::kernel::svc::UNMAP_PHYSICAL_MEMORY_UNSAFE
            | ryujinx_kernel::kernel::svc::MAP_PHYSICAL_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_PHYSICAL_MEMORY
            | ryujinx_kernel::kernel::svc::SET_UNSAFE_LIMIT
            | ryujinx_kernel::kernel::svc::SYNCHRONIZE_PREEMPTION_STATE
            | ryujinx_kernel::kernel::svc::FLUSH_ENTIRE_DATA_CACHE
            | ryujinx_kernel::kernel::svc::FLUSH_DATA_CACHE
            | ryujinx_kernel::kernel::svc::FLUSH_PROCESS_DATA_CACHE
            | ryujinx_kernel::kernel::svc::SET_GPU_MEMORY_ATTRIBUTE
            | ryujinx_kernel::kernel::svc::MAP_INSECURE_MEMORY
            | ryujinx_kernel::kernel::svc::UNMAP_INSECURE_MEMORY
    );
    let is_kernel_only_mem_svc = matches!(
        svc,
        ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
            | ryujinx_kernel::kernel::svc::SIGNAL_TO_ADDRESS
            | ryujinx_kernel::kernel::svc::ARBITRATE_LOCK
            | ryujinx_kernel::kernel::svc::ARBITRATE_UNLOCK
            | ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC
            | ryujinx_kernel::kernel::svc::SIGNAL_PROCESS_WIDE_KEY
            | ryujinx_kernel::kernel::svc::WAIT_SYNCHRONIZATION
            | ryujinx_kernel::kernel::svc::QUERY_MEMORY
    );

    // Whether the SVC handler descheduled or terminated this thread. Captured
    // while the kernel lock is still held, so no concurrent signal can race the
    // observation -- the basis for deciding to park.
    let blocked_after_svc;
    // Whether it descheduled the thread by entering a wait, whose result is still to
    // be finalized. Otherwise the result registers are complete already, even if
    // another thread's `svcSetThreadActivity` makes this one park first.
    let entered_wait;
    let terminated_after_svc;
    let schedule_timeout;
    let svc_wait_gen;
    let is_terminal;
    let mut newly_pinned_in_svc = false;
    let mut ipc_timeout_fixup = None;
    let mut deferred_svc_drop: Option<Box<dyn std::any::Any + Send>> = None;
    let new_threads: Vec<ThreadId>;
    let mut pending_unparks: PendingUnparks;
    let early_released_core: Option<usize>;
    let guest_signals;
    {
        let t_lock = cpu_prof_enabled().then(Instant::now);
        let mut kernel = shared.kernel.lock();
        let t_body = t_lock.map(|t0| {
            let now = Instant::now();
            CPU_PROF_SVC_LOCK_NS.fetch_add(
                u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            now
        });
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
        #[allow(clippy::cast_possible_truncation)]
        let set_prio_raw_handle = (svc == ryujinx_kernel::kernel::svc::SET_THREAD_PRIORITY)
            .then(|| (ctx.get_x(0) & 0xFFFF_FFFF) as u32);
        if is_kernel_only_regs_svc {
            let mut guest = RegsOnlyGuest(ctx);
            let res = if shared.is_64bit {
                kernel.handle_svc(svc, &mut guest, tid)
            } else {
                kernel.handle_svc_32(svc, &mut guest, tid)
            };
            if let Err(error) = res {
                shared.exit.lock().expect("exit").svc_error = Some((svc, format!("{error:?}")));
                is_terminal = true;
            } else {
                is_terminal = false;
            }
        } else if is_kernel_only_mem_svc {
            if SYNC_WATCH.get().is_some_and(|v| !v.is_empty()) {
                let space = shared.space.lock().expect("space");
                sync_watch(svc, ctx, tid, &space);
            }
            let mut guest = ViewGuestContext {
                ctx,
                view: &shared.memory_view,
            };
            let res = if shared.is_64bit {
                kernel.handle_svc(svc, &mut guest, tid)
            } else {
                kernel.handle_svc_32(svc, &mut guest, tid)
            };
            if let Err(error) = res {
                shared.exit.lock().expect("exit").svc_error = Some((svc, format!("{error:?}")));
                is_terminal = true;
            } else {
                is_terminal = false;
            }
        } else {
            let mut space = shared.space.lock().expect("space");
            let mut exit = shared.exit.lock().expect("exit");
            sync_watch(svc, ctx, tid, &space);
            {
                let invalidate = |s: u64, e: u64| shared.jit.invalidate(s, e);
                let mut env = SvcEnv {
                    server: &shared.server,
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
                    ipc_timeout_fixup: None,
                    deferred_drop: None,
                };
                handle_svc(svc, &mut env);
                if env.ipc_defer_sleep_ns > 0 {
                    raw_wait_timeout = i64::try_from(env.ipc_defer_sleep_ns).unwrap_or(i64::MAX);
                }
                ipc_timeout_fixup = env.ipc_timeout_fixup.take();
                deferred_svc_drop = env.deferred_drop.take();
            }
            watch_singleton_handle(&space, svc, tid);
            is_terminal = exit.is_terminal();
            drop(exit);
            drop(space);
        }
        terminated_after_svc = kernel.thread(tid).is_none_or(|t| t.terminated);
        blocked_after_svc =
            !terminated_after_svc && kernel.thread(tid).is_some_and(|t| !t.is_runnable());
        entered_wait = !terminated_after_svc && kernel.thread(tid).is_some_and(is_in_kernel_wait);
        schedule_timeout = entered_wait
            && !shared.stop.load(Ordering::Acquire)
            && is_finite_timeout(raw_wait_timeout);
        // Capture `wait_gen` under `kernel.lock()`, then register the timer
        // AFTER dropping `kernel.lock()`: even if a concurrent wake races
        // before timer insertion, `wake_threads` advances `wait_generation`
        // so any stale firing is discarded without holding `kernel.lock()`
        // across `KTimeManager`'s mutex/condvar syscall.
        svc_wait_gen = if schedule_timeout {
            kernel.current_wait_generation(tid)
        } else {
            0
        };
        new_threads = if svc == ryujinx_kernel::kernel::svc::START_THREAD {
            collect_new_threads_locked(&kernel, shared)
        } else {
            Vec::new()
        };
        if svc == SVC_SEND_SYNC_REQUEST || svc == SVC_SEND_SYNC_REQUEST_WITH_USER_BUFFER {
            let _ = kernel.reconcile_sync_waits();
        }
        guest_signals = kernel.take_guest_signals();
        if terminated_after_svc {
            my_activity.terminated.store(true, Ordering::Release);
        }
        if (blocked_after_svc || terminated_after_svc)
            && my_activity.counted_unblocked.swap(false, Ordering::AcqRel)
        {
            shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
        }
        pending_unparks = if !is_readonly_nonblocking_svc || newly_pinned_in_svc {
            reconcile_schedule_locked(&mut kernel, &shared.sched_notify)
        } else {
            PendingUnparks::empty()
        };
        // Evict any directly shard-parked (`BS_PARKED_SHARD`) target whose
        // priority was changed by `svcSetThreadPriority` so PI propagation
        // (`reconcile_unboosted_lock_pi`) runs authoritatively in `KernelContext`.
        // Dekker pair: `sync_thread_priority` stored the packed priority with
        // `SeqCst`; loading `target_act.shard_parked` (`SeqCst`) here pairs
        // with the waiter's `shard_parked.store(true, SeqCst)` ->
        // `pi_still_unboosted_seqcst()`.
        if let Some(raw_handle) = set_prio_raw_handle {
            if !is_terminal && ctx.get_x(0) == 0 {
                let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
                if handle != ryujinx_kernel::process::SELF_THREAD_HANDLE {
                    if let Some(target_tid) = shared.sync_table.resolve_thread_handle(raw_handle) {
                        std::sync::atomic::fence(Ordering::SeqCst);
                        if let Some(target_act) = kernel
                            .thread_host_data(target_tid)
                            .and_then(|d| d.downcast_ref::<ThreadActivityState>())
                        {
                            if target_act.shard_parked.load(Ordering::SeqCst) {
                                target_act
                                    .sched_flags
                                    .fetch_or(SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
                                if target_act.host_thread.get().is_some() {
                                    pending_unparks.push(target_tid);
                                }
                            }
                        }
                    }
                }
            }
        }
        let deselected_locked =
            (my_activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK) != 0;
        early_released_core = if blocked_after_svc || terminated_after_svc || deselected_locked {
            release_held_core_owner_only(&shared.sched_notify, tid, my_activity)
        } else {
            None
        };
        if let Some(c) = early_released_core {
            pending_unparks.clear_core_notify(c);
        }
        if let Some(t0) = t_body {
            CPU_PROF_SVC_BODY_NS.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        drop(kernel);
    }
    drop(deferred_svc_drop);
    let deselected =
        (my_activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK) != 0;
    // Complete post-release wakeups (after `release_held_core_owner_only` freed
    // `owner_tid` before `drop(kernel)`) strictly AFTER dropping `kernel.lock()`
    // and BEFORE unparking other cores' threads.
    if let Some(c) = early_released_core {
        finish_early_released_core(&shared.sched_notify, c);
    } else if blocked_after_svc || terminated_after_svc || deselected {
        if let Some(c) = release_held_core(&shared.sched_notify, tid, my_activity) {
            pending_unparks.clear_core_notify(c);
        }
    }
    pending_unparks.finish(&shared.sched_notify);
    // GSV doorbells copy syncpoint tables through guest memory, so they run with
    // neither the kernel nor the server locked.
    for doorbell in guest_signals {
        doorbell();
    }
    if schedule_timeout {
        let ns = u64::try_from(raw_wait_timeout).unwrap_or(u64::MAX);
        shared.time_manager.schedule_future_invocation_gen(
            tid,
            svc_wait_gen,
            Duration::from_nanos(ns),
        );
    }
    if is_terminal {
        shared.stop.store(true, Ordering::SeqCst);
        shared.sched_notify.notify_all_core_slots();
        coord_wake.notify_event();
    } else if newly_pinned_in_svc {
        shared.sched_notify.notify_all_core_slots();
    }
    for new_tid in new_threads {
        coord_wake.push_spawn(new_tid);
    }

    // If a cooperative guest yield (`svcSleepThread(<= 0)`) kept this thread
    // selected (no sibling runnable on its core), back off briefly (lending the
    // core slot while yielding/sleeping unless preemption is disabled) so
    // polling loops waiting on host GPU/vsync stay polite without blocking
    // incoming higher-priority threads.
    let mut svc_park_ns = 0u64;
    if is_yield && !deselected {
        let lend_core = (!user_preemption_disabled).then_some((&shared.sched_notify, tid));
        let backoff_ns = back_off_noop_yield(
            my_activity,
            shared.host_contention_tier,
            t_svc_total.is_some(),
            lend_core,
        );
        if backoff_ns > 0 {
            svc_park_ns = svc_park_ns.saturating_add(backoff_ns);
            CPU_PROF_SVC_PARK_NS.fetch_add(backoff_ns, Ordering::Relaxed);
        }
    } else if deselected && my_activity.noop_yields.load(Ordering::Relaxed) != 0 {
        my_activity.noop_yields.store(0, Ordering::Relaxed);
    }

    let needs_core_reacquire = !shared.stop.load(Ordering::Acquire)
        && !terminated_after_svc
        && (blocked_after_svc
            || deselected
            || (my_activity.sched_flags.load(Ordering::SeqCst) & SCHED_FLAGS_DESELECTED_MASK) != 0
            || my_activity.held_core.load(Ordering::Acquire) == NO_HELD_CORE);
    if needs_core_reacquire {
        let t_park = cpu_prof_enabled().then(Instant::now);
        snapshot_svc_registers(ctx, my_activity, shared);
        let _ = park_until_selected(shared, tid, my_activity, None);
        if let Some(t0) = t_park {
            let park_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            svc_park_ns = svc_park_ns.saturating_add(park_ns);
            CPU_PROF_SVC_PARK_NS.fetch_add(park_ns, Ordering::Relaxed);
        }
    }
    // If the run stopped while this thread was blocked/parked in an SVC (e.g.
    // `--exec-cap-ms` or GUI stop), retire immediately without writing a bogus
    // wait result or returning to guest JIT code (which would observe an
    // unsatisfied condvar/sync predicate and dereference null during teardown).
    if shared.stop.load(Ordering::Acquire) {
        release_held_core(&shared.sched_notify, tid, my_activity);
        ctx.stop_running();
        return;
    }
    if let Some(fixup) = ipc_timeout_fixup {
        fixup.apply(&shared.memory_view);
    }
    let is_terminal_svc = svc == ryujinx_kernel::kernel::svc::EXIT_THREAD
        || svc == ryujinx_kernel::kernel::svc::EXIT_PROCESS;
    if entered_wait {
        if is_arbiter_wait && !schedule_timeout {
            // Infinite `svcWaitForAddress` cannot time out; the only possible
            // wake is `svcSignalToAddress` (`Result::Success = 0`), avoiding a
            // second global `kernel.lock()` acquisition on every futex wake.
            ctx.set_x(0, 0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        } else if is_arbiter_wait || is_condvar_wait || is_sync_wait {
            // The waker published the outcome under the kernel lock before this
            // thread could be selected again. It is only missing if the thread is
            // leaving without having been woken (termination).
            let (result, index) = my_activity.wait_result.take().unwrap_or_else(|| {
                let mut kernel = shared.kernel.lock();
                if is_condvar_wait {
                    (kernel.take_condvar_result(tid), 0)
                } else if is_arbiter_wait {
                    (kernel.take_arbiter_result(tid), 0)
                } else {
                    kernel.take_sync_result(tid)
                }
            });
            ctx.set_x(0, u64::from(result));
            if is_sync_wait {
                ctx.set_x(1, index);
                zero_a32_tail_regs(ctx, shared.is_64bit, 2);
            } else {
                zero_a32_tail_regs(ctx, shared.is_64bit, 1);
            }
        }
    }

    if is_terminal_svc || terminated_after_svc || my_activity.terminated.load(Ordering::Acquire) {
        release_held_core(&shared.sched_notify, tid, my_activity);
        ctx.stop_running();
    }
    if let Some(t0) = t_svc_total {
        let idx = (svc as usize).min(127);
        let active_ns = u64::try_from(t0.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_sub(svc_park_ns);
        CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
        CPU_PROF_SVC_NS[idx].fetch_add(active_ns, Ordering::Relaxed);
        if svc_park_ns > 0 {
            CPU_PROF_SVC_PARK_BY_SVC_NS[idx].fetch_add(svc_park_ns, Ordering::Relaxed);
        }
    }
}

/// 64-shard `SyncTable` dispatcher for `svcArbitrateLock` (`0x1A`),
/// `svcArbitrateUnlock` (`0x1B`), `svcWaitProcessWideKeyAtomic` (`0x1C`),
/// `svcSignalProcessWideKey` (`0x1D`), `svcWaitForAddress` (`0x34`), and
/// `svcSignalToAddress` (`0x35`).
///
/// Strictly enforces lock order `SyncShard[lo] -> SyncShard[hi] -> kernel.lock()`,
/// bypassing `kernel.lock()` altogether on uncontended unlocks, stale-word locks,
/// non-blocking arbiter checks, empty arbiter signals, and `0x1D` held-mutex
/// transfers where `waiter_prio >= owner_prio`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn service_sharded_sync_svc(
    svc: u32,
    ctx: &NativeContext,
    tid: ThreadId,
    ipc_buffer: u64,
    my_activity: &Arc<ThreadActivityState>,
    shared: &ThreadedShared,
    user_preemption_disabled: bool,
    svc_permitted: bool,
    raw_wait_timeout: i64,
    held_core: u8,
    t_svc_total: Option<Instant>,
) {
    struct ExecSyncHooks<'a> {
        shared: &'a ThreadedShared,
        tid: ThreadId,
        activity: &'a ThreadActivityState,
        unparks: PendingUnparks,
        can_block: bool,
        user_preemption_disabled: bool,
        blocked: bool,
        early_released_core: Option<usize>,
        pending_wait_timeout: Option<Duration>,
        shard_park_ns: u64,
    }

    impl KernelSyncHooks for ExecSyncHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            let t_lock = cpu_prof_enabled().then(Instant::now);
            let mut kernel = self.shared.kernel.lock();
            let t_body = t_lock.map(|t0| {
                let now = Instant::now();
                CPU_PROF_SVC_LOCK_NS.fetch_add(
                    u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                now
            });
            f(&mut kernel);
            if self.can_block
                && !self.blocked
                && kernel.thread(self.tid).is_some_and(|t| !t.is_runnable())
            {
                self.blocked = true;
                if self
                    .activity
                    .counted_unblocked
                    .swap(false, Ordering::AcqRel)
                {
                    self.shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let more = reconcile_schedule_locked(&mut kernel, &self.shared.sched_notify);
            self.unparks.merge(more);
            if self.blocked
                || (self.activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK)
                    != 0
            {
                if let Some(c) =
                    release_held_core_owner_only(&self.shared.sched_notify, self.tid, self.activity)
                {
                    self.unparks.clear_core_notify(c);
                    self.early_released_core = Some(c);
                }
            }
            if let Some(t0) = t_body {
                CPU_PROF_SVC_BODY_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            drop(kernel);
        }

        #[inline]
        fn pre_kernel_spin_iters(&self) -> u32 {
            if !self.can_block
                || (self.activity.sched_flags.load(Ordering::Relaxed) & SCHED_FLAGS_DESELECTED_MASK)
                    != 0
                || self.shared.stop.load(Ordering::Relaxed)
            {
                return 0;
            }
            let held = usize::from(self.activity.held_core.load(Ordering::Relaxed));
            if held >= MAX_GUEST_CORES
                || self.shared.sched_notify.cores[held]
                    .has_same_prio_sibling
                    .load(Ordering::Relaxed)
            {
                return 0;
            }
            let has_unselected = self
                .shared
                .sched_notify
                .has_unselected_runnable
                .load(Ordering::Relaxed);
            let tier = self.shared.host_contention_tier;
            let allowed = match tier {
                HostContentionTier::ExtremeOversubscribed
                | HostContentionTier::SeverelyOversubscribed => {
                    !has_unselected && self.activity.pre_spin_credit.load(Ordering::Relaxed) != 0
                }
                HostContentionTier::TightlyMatched => {
                    !has_unselected && self.activity.last_park_short.load(Ordering::Relaxed)
                }
                HostContentionTier::Roomy => self.activity.last_park_short.load(Ordering::Relaxed),
            };
            if allowed {
                tier.pre_kernel_spin_iters()
            } else {
                0
            }
        }

        #[inline]
        fn pre_kernel_transit_bonus_iters(&self) -> u32 {
            if self.should_abort_pre_kernel_spin() {
                return 0;
            }
            let has_unselected = self
                .shared
                .sched_notify
                .has_unselected_runnable
                .load(Ordering::Relaxed);
            self.shared
                .host_contention_tier
                .pre_kernel_transit_bonus_iters(has_unselected)
        }

        #[inline]
        fn should_abort_pre_kernel_spin(&self) -> bool {
            (self.activity.sched_flags.load(Ordering::Relaxed) & SCHED_FLAGS_DESELECTED_MASK) != 0
                || self.shared.stop.load(Ordering::Relaxed)
        }

        #[inline]
        fn on_pre_kernel_wake(&mut self) {
            self.activity.record_short_wait_hit();
        }

        #[inline]
        fn on_pre_kernel_spin_miss(&mut self) {
            self.activity.decay_pre_spin_credit();
        }

        #[inline]
        fn unpark_shard_waiter(&mut self, tid: ThreadId) {
            unpark_thread_if_parked(&self.shared.sched_notify, tid);
        }

        #[allow(clippy::too_many_lines)]
        fn try_direct_shard_park(&mut self, park: &ShardParkSlot<'_>) -> ShardParkOutcome {
            if !self.can_block
                || self.user_preemption_disabled
                || self
                    .shared
                    .active_thread_activity_pauses
                    .load(Ordering::Relaxed)
                    != 0
                || self.shared.stop.load(Ordering::Relaxed)
                || (self.activity.sched_flags.load(Ordering::Relaxed) & SCHED_FLAGS_DESELECTED_MASK)
                    != 0
            {
                return ShardParkOutcome::Fallthrough;
            }
            let held = usize::from(self.activity.held_core.load(Ordering::Relaxed));
            if held >= MAX_GUEST_CORES
                || self.shared.sched_notify.cores[held]
                    .has_unselected_for_core
                    .load(Ordering::Relaxed)
                || self.shared.sched_notify.cores[held]
                    .has_same_prio_sibling
                    .load(Ordering::Relaxed)
            {
                return ShardParkOutcome::Fallthrough;
            }
            if !lend_held_core(&self.shared.sched_notify, self.tid, self.activity) {
                return ShardParkOutcome::Fallthrough;
            }
            // Clear any stale `SCHED_FLAG_COMMIT_BLOCK` from a prior wait, then
            // publish Dekker entry (`shard_parked = true`, `park_state = PARK_PARKED`)
            // with `SeqCst` before re-checking eviction/stop/PI conditions and
            // committing `BS_PRE_BLOCK -> BS_PARKED_SHARD`.
            self.activity
                .sched_flags
                .fetch_and(!SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
            self.activity.shard_parked.store(true, Ordering::SeqCst);
            self.activity
                .park_state
                .store(PARK_PARKED, Ordering::SeqCst);

            let eligible_after_publish = !self.shared.sched_notify.cores[held]
                .has_unselected_for_core
                .load(Ordering::SeqCst)
                && !self.shared.sched_notify.cores[held]
                    .has_same_prio_sibling
                    .load(Ordering::SeqCst)
                && self.shared.sched_notify.cores[held]
                    .selected
                    .load(Ordering::SeqCst)
                    == self.tid
                && self.activity.sched_flags.load(Ordering::SeqCst) == 0
                && !self.shared.stop.load(Ordering::SeqCst)
                && self
                    .shared
                    .active_thread_activity_pauses
                    .load(Ordering::SeqCst)
                    == 0
                && park.pi_still_unboosted_seqcst();

            let enter_res = if eligible_after_publish {
                park.try_enter_parked()
            } else {
                Err(false)
            };
            if let Err(already_woken_pre) = enter_res {
                self.activity.shard_parked.store(false, Ordering::SeqCst);
                self.activity
                    .park_state
                    .store(PARK_RUNNING, Ordering::Release);
                self.activity
                    .sched_flags
                    .fetch_and(!SCHED_FLAG_COMMIT_BLOCK, Ordering::Release);
                reclaim_lent_core(&self.shared.sched_notify, self.tid, self.activity);
                if already_woken_pre {
                    self.activity.record_short_wait_hit();
                    return ShardParkOutcome::Woken;
                }
                return ShardParkOutcome::Fallthrough;
            }

            // Directly shard-parked (`BS_PARKED_SHARD`) with zero `kernel.lock()`!
            if self
                .activity
                .counted_unblocked
                .swap(false, Ordering::AcqRel)
            {
                self.shared.unblocked_workers.fetch_sub(1, Ordering::AcqRel);
            }
            if park.has_timeout()
                && !self.shared.stop.load(Ordering::Acquire)
                && park.is_wait_gen_live()
            {
                if let Some(timeout) = self.pending_wait_timeout.take() {
                    self.shared.time_manager.schedule_future_invocation_gen(
                        self.tid,
                        park.wait_gen(),
                        timeout,
                    );
                }
            }

            let prof = cpu_prof_enabled();
            let park_start = Instant::now();
            let mut woken_by_shard = false;
            loop {
                // Re-publish `PARK_PARKED` (`SeqCst`) on every iteration before
                // checking `block_state` and eviction predicates (`SeqCst`) so
                // spurious wakeups or stale `PARK_WAKING` permits can never
                // cause a lost wakeup.
                self.activity
                    .park_state
                    .store(PARK_PARKED, Ordering::SeqCst);
                if !park.is_still_parked_seqcst() {
                    woken_by_shard = true;
                    break;
                }
                let evicted = self.shared.stop.load(Ordering::SeqCst)
                    || self.activity.sched_flags.load(Ordering::SeqCst) != 0
                    || self.shared.sched_notify.cores[held]
                        .has_unselected_for_core
                        .load(Ordering::SeqCst)
                    || self.shared.sched_notify.cores[held]
                        .has_same_prio_sibling
                        .load(Ordering::SeqCst)
                    || self
                        .shared
                        .active_thread_activity_pauses
                        .load(Ordering::SeqCst)
                        != 0
                    || !park.pi_still_unboosted_seqcst();
                if evicted {
                    break;
                }
                thread::park();
            }

            let outcome = if woken_by_shard || !park.try_evict_to_kernel() {
                ShardParkOutcome::Woken
            } else {
                ShardParkOutcome::Evicted
            };

            self.activity.shard_parked.store(false, Ordering::SeqCst);
            self.activity
                .park_state
                .store(PARK_RUNNING, Ordering::Release);
            self.activity
                .sched_flags
                .fetch_and(!SCHED_FLAG_COMMIT_BLOCK, Ordering::Release);

            let elapsed = park_start.elapsed();
            if outcome == ShardParkOutcome::Woken {
                if elapsed < self.shared.host_contention_tier.short_park_threshold() {
                    self.activity.record_short_wait_hit();
                } else {
                    self.activity
                        .last_park_short
                        .store(false, Ordering::Relaxed);
                    self.activity.decay_pre_spin_credit();
                }
            }
            if prof {
                let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
                self.shard_park_ns = self.shard_park_ns.saturating_add(ns);
                CPU_PROF_SCHED_PARK_NS.fetch_add(ns, Ordering::Relaxed);
            }
            reclaim_lent_core(&self.shared.sched_notify, self.tid, self.activity);
            outcome
        }
    }

    if !svc_permitted {
        shared.exit.lock().expect("exit").svc_error = Some((
            svc,
            format!("{:?}", ryujinx_kernel::kernel::SvcError::NotPermitted(svc)),
        ));
        shared.stop.store(true, Ordering::Release);
        shared.sched_notify.notify_all_core_slots();
        release_held_core(&shared.sched_notify, tid, my_activity);
        ctx.stop_running();
        return;
    }

    // Pin BEFORE acquiring any `SyncShard` so lock order stays `SyncShard -> kernel`.
    if user_preemption_disabled {
        let (pinned, unparks) = {
            let mut kernel = shared.kernel.lock();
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
                let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
                drop(kernel);
                (true, unparks)
            } else {
                (false, PendingUnparks::empty())
            }
        };
        unparks.finish(&shared.sched_notify);
        if pinned {
            shared.sched_notify.notify_all_core_slots();
        }
    }

    if SYNC_WATCH.get().is_some_and(|v| !v.is_empty()) {
        let space = shared.space.lock().expect("space");
        sync_watch(svc, ctx, tid, &space);
    }

    let mask_addr = |v: u64| if shared.is_64bit { v } else { v & 0xFFFF_FFFF };
    let mut guest = ViewGuestContext {
        ctx,
        view: &shared.memory_view,
    };
    let can_block = matches!(
        svc,
        ryujinx_kernel::kernel::svc::ARBITRATE_LOCK
            | ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC
            | ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
    );
    let pending_wait_timeout = (matches!(
        svc,
        ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC
            | ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS
    ) && is_finite_timeout(raw_wait_timeout))
    .then(|| Duration::from_nanos(u64::try_from(raw_wait_timeout).unwrap_or(u64::MAX)));
    let mut hooks = ExecSyncHooks {
        shared,
        tid,
        activity: my_activity,
        unparks: PendingUnparks::empty(),
        can_block,
        user_preemption_disabled,
        blocked: false,
        early_released_core: None,
        pending_wait_timeout,
        shard_park_ns: 0,
    };

    let is_condvar_wait = svc == ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC;
    let is_arbiter_wait = svc == ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS;
    let mut entered_wait = false;
    let mut schedule_timeout = false;
    let mut svc_wait_gen = 0u64;

    match svc {
        ryujinx_kernel::kernel::svc::ARBITRATE_LOCK => {
            #[allow(clippy::cast_possible_truncation)]
            let owner_handle = (ctx.get_x(0) & 0xFFFF_FFFF) as u32;
            let address = mask_addr(ctx.get_x(1));
            #[allow(clippy::cast_possible_truncation)]
            let requester_tag = (ctx.get_x(2) & 0xFFFF_FFFF) as u32;
            entered_wait = shared.sync_table.arbitrate_lock(
                &guest,
                &mut hooks,
                tid,
                owner_handle,
                address,
                requester_tag,
            );
            ctx.set_x(0, 0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        }
        ryujinx_kernel::kernel::svc::ARBITRATE_UNLOCK => {
            let address = mask_addr(ctx.get_x(0));
            shared
                .sync_table
                .arbitrate_unlock(&mut guest, &mut hooks, tid, address);
            ctx.set_x(0, 0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        }
        ryujinx_kernel::kernel::svc::WAIT_PROCESS_WIDE_KEY_ATOMIC => {
            let mutex = mask_addr(ctx.get_x(0));
            let cond_var = mask_addr(ctx.get_x(1));
            #[allow(clippy::cast_possible_truncation)]
            let tag = (ctx.get_x(2) & 0xFFFF_FFFF) as u32;
            let out = shared.sync_table.condvar_wait(
                &mut guest,
                &mut hooks,
                tid,
                CondVarWaitRequest {
                    mutex,
                    cond_var,
                    tag,
                    timeout: raw_wait_timeout,
                },
            );
            ctx.set_x(0, out.result_x0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
            entered_wait = out.blocked;
            schedule_timeout = out.blocked
                && is_finite_timeout(raw_wait_timeout)
                && !shared.stop.load(Ordering::Acquire);
            svc_wait_gen = out.wait_gen;
        }
        ryujinx_kernel::kernel::svc::SIGNAL_PROCESS_WIDE_KEY => {
            let address = mask_addr(ctx.get_x(0));
            #[allow(clippy::cast_possible_truncation)]
            let raw_count = (ctx.get_x(1) & 0xFFFF_FFFF) as u32;
            let count = i32::from_ne_bytes(raw_count.to_ne_bytes());
            shared
                .sync_table
                .condvar_signal(&mut guest, &mut hooks, tid, address, count);
            ctx.set_x(0, 0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        }
        ryujinx_kernel::kernel::svc::WAIT_FOR_ADDRESS => {
            let address = mask_addr(ctx.get_x(0));
            #[allow(clippy::cast_possible_truncation)]
            let arb_type = (ctx.get_x(1) & 0xFFFF_FFFF) as u32;
            let raw_value = if shared.is_64bit {
                ctx.get_x(2)
            } else {
                ctx.get_x(2) & 0xFFFF_FFFF
            };
            let out = shared.sync_table.arbiter_wait(
                &mut guest,
                &mut hooks,
                tid,
                ArbiterWaitRequest {
                    address,
                    arb_type,
                    raw_value,
                    timeout: raw_wait_timeout,
                },
            );
            ctx.set_x(0, out.result_x0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
            entered_wait = out.blocked;
            schedule_timeout = out.blocked
                && is_finite_timeout(raw_wait_timeout)
                && !shared.stop.load(Ordering::Acquire);
            svc_wait_gen = out.wait_gen;
        }
        ryujinx_kernel::kernel::svc::SIGNAL_TO_ADDRESS => {
            let address = mask_addr(ctx.get_x(0));
            #[allow(clippy::cast_possible_truncation)]
            let sig_type = (ctx.get_x(1) & 0xFFFF_FFFF) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let raw_value = (ctx.get_x(2) & 0xFFFF_FFFF) as u32;
            let value = i32::from_ne_bytes(raw_value.to_ne_bytes());
            #[allow(clippy::cast_possible_truncation)]
            let raw_count = (ctx.get_x(3) & 0xFFFF_FFFF) as u32;
            let count = i32::from_ne_bytes(raw_count.to_ne_bytes());
            let code = shared
                .sync_table
                .arbiter_signal(&mut guest, &mut hooks, address, sig_type, value, count);
            ctx.set_x(0, code);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        }
        _ => {}
    }

    let deselected =
        (my_activity.sched_flags.load(Ordering::Acquire) & SCHED_FLAGS_DESELECTED_MASK) != 0;
    if let Some(c) = hooks.early_released_core {
        finish_early_released_core(&shared.sched_notify, c);
    } else if hooks.blocked || deselected {
        if let Some(c) = release_held_core(&shared.sched_notify, tid, my_activity) {
            hooks.unparks.clear_core_notify(c);
        }
    }
    hooks.unparks.finish(&shared.sched_notify);
    // Defer arming `KTimeManager` until right before OS `thread::park()` inside
    // `micro_spin_and_park` (after `PARK_PARKED` + Dekker re-check +
    // `current_wake_gen(tid) == svc_wait_gen`), unless direct shard-park
    // already consumed `hooks.pending_wait_timeout` and armed the timer.
    let pending_timer = if schedule_timeout {
        hooks
            .pending_wait_timeout
            .take()
            .map(|timeout| (svc_wait_gen, timeout))
    } else {
        None
    };

    let needs_core_reacquire = !shared.stop.load(Ordering::Acquire)
        && (hooks.blocked
            || deselected
            || my_activity.held_core.load(Ordering::Relaxed) == NO_HELD_CORE);
    let mut svc_park_ns = hooks.shard_park_ns;
    if hooks.shard_park_ns > 0 {
        CPU_PROF_SVC_PARK_NS.fetch_add(hooks.shard_park_ns, Ordering::Relaxed);
    }
    if needs_core_reacquire {
        let t_park = cpu_prof_enabled().then(Instant::now);
        snapshot_svc_registers(ctx, my_activity, shared);
        let _ = park_until_selected(shared, tid, my_activity, pending_timer);
        if let Some(t0) = t_park {
            svc_park_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            CPU_PROF_SVC_PARK_NS.fetch_add(svc_park_ns, Ordering::Relaxed);
        }
    }
    if shared.stop.load(Ordering::Acquire) || my_activity.terminated.load(Ordering::Acquire) {
        release_held_core(&shared.sched_notify, tid, my_activity);
        ctx.stop_running();
        return;
    }
    if entered_wait {
        if is_arbiter_wait && !schedule_timeout {
            // Infinite (or sentinel-infinite) `svcWaitForAddress` cannot time
            // out; the only possible wake is `svcSignalToAddress` (`0`),
            // avoiding `WaitResultSlot` / `kernel.lock()` traffic on wake.
            ctx.set_x(0, 0);
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        } else if is_arbiter_wait {
            let (result, _) = my_activity.wait_result.take().unwrap_or_else(|| {
                let mut kernel = shared.kernel.lock();
                (kernel.take_arbiter_result(tid), 0)
            });
            ctx.set_x(0, u64::from(result));
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        } else if is_condvar_wait {
            let (result, _) = my_activity.wait_result.take().unwrap_or_else(|| {
                let mut kernel = shared.kernel.lock();
                (kernel.take_condvar_result(tid), 0)
            });
            ctx.set_x(0, u64::from(result));
            zero_a32_tail_regs(ctx, shared.is_64bit, 1);
        }
    }
    if let Some(t0) = t_svc_total {
        let idx = (svc as usize).min(127);
        let active_ns = u64::try_from(t0.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_sub(svc_park_ns);
        CPU_PROF_SVC_CNT[idx].fetch_add(1, Ordering::Relaxed);
        CPU_PROF_SVC_NS[idx].fetch_add(active_ns, Ordering::Relaxed);
        if svc_park_ns > 0 {
            CPU_PROF_SVC_PARK_BY_SVC_NS[idx].fetch_add(svc_park_ns, Ordering::Relaxed);
        }
    }
}

/// Handle `svcSetThreadActivity(W0 handle, W1 activity)` (SVC 0x32) with
/// cooperative host-thread pause/resume so Unity GC (`Boehm`/`IL2CPP`) can
/// safely stop worker threads and inspect their stack/registers via
/// `svcGetThreadContext3`. A pause returns only once its target has left guest
/// code; a resume spawns the host thread of a target started while paused.
fn handle_set_thread_activity_svc(
    ctx: &NativeContext,
    tid: ThreadId,
    shared: &ThreadedShared,
    coord_wake: &CoordinatorWake,
) {
    let raw_handle = u32::try_from(ctx.get_x(0) & 0xFFFF_FFFF).unwrap_or(0);
    let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
    let pause = (ctx.get_x(1) & 0xFFFF_FFFF) != 0;
    if pause {
        shared
            .has_used_thread_activity
            .store(true, Ordering::SeqCst);
        shared
            .active_thread_activity_pauses
            .fetch_add(1, Ordering::SeqCst);
    }

    let caller_act = shared.sched_notify.get_activity(tid);
    if let Some(ref act) = caller_act {
        release_held_core(&shared.sched_notify, tid, act);
        // Two threads pausing each other must not wait for each other.
        snapshot_svc_registers(ctx, act, shared);
        act.begin_quiescence();
    }

    let (target_tid, target_act, new_threads) = {
        let mut kernel = shared.kernel.lock();
        let pid = kernel
            .thread(tid)
            .map_or(shared.pid, |t| t.owner_process_id);
        let target_tid = match kernel.set_thread_activity(pid, tid, handle, pause) {
            Ok(t) => t,
            Err(res) => {
                drop(kernel);
                if pause {
                    shared
                        .active_thread_activity_pauses
                        .fetch_sub(1, Ordering::SeqCst);
                }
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
        // An exiting thread has nothing left to pause.
        let exited = kernel.thread(target_tid).is_none_or(|t| t.terminated);
        let target_act = shared
            .sched_notify
            .get_activity(target_tid)
            .filter(|_| !(pause && exited));
        let mut evict_shard_parked = false;
        if let Some(ref act) = target_act {
            if pause {
                let prev = act
                    .sched_flags
                    .fetch_or(SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
                if (prev & SCHED_FLAG_ACTIVITY_PAUSE) != 0 {
                    // Already paused: undo speculative increment so counter stays exact.
                    shared
                        .active_thread_activity_pauses
                        .fetch_sub(1, Ordering::SeqCst);
                }
                act.zero_jit_counter();
                if act.shard_parked.load(Ordering::SeqCst) {
                    act.sched_flags
                        .fetch_or(SCHED_FLAG_COMMIT_BLOCK, Ordering::SeqCst);
                    evict_shard_parked = true;
                }
            } else {
                let prev = act
                    .sched_flags
                    .fetch_and(!SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
                if (prev & SCHED_FLAG_ACTIVITY_PAUSE) != 0 {
                    shared
                        .active_thread_activity_pauses
                        .fetch_sub(1, Ordering::SeqCst);
                }
            }
        } else if pause {
            shared
                .active_thread_activity_pauses
                .fetch_sub(1, Ordering::SeqCst);
        }
        let mut unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
        if evict_shard_parked {
            unparks.push(target_tid);
        }
        let extra_unpark = if !pause && shared.sched_notify.is_selected(target_tid) {
            target_act
                .as_ref()
                .and_then(|act| act.host_thread.get().cloned())
        } else {
            None
        };
        // `svcStartThread` could not spawn a host thread for a paused thread.
        let new_threads = if pause {
            Vec::new()
        } else {
            collect_new_threads_locked(&kernel, shared)
        };
        drop(kernel);
        unparks.finish(&shared.sched_notify);
        if let Some(handle) = extra_unpark {
            handle.unpark();
        }
        (target_tid, target_act, new_threads)
    };

    for new_tid in new_threads {
        coord_wake.push_spawn(new_tid);
    }
    if pause {
        if let Some(act) = target_act {
            act.wait_until_paused(target_tid, &shared.stop);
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

    let bytes = shared.sched_notify.get_activity(target_tid).map_or_else(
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
fn terminate_chain_cfg() -> (bool, Option<u32>) {
    static TERMINATE_CFG: std::sync::OnceLock<(bool, Option<u32>)> = std::sync::OnceLock::new();
    *TERMINATE_CFG.get_or_init(|| {
        (
            std::env::var_os("RYUJINX_TERMINATE_CHAIN").is_some(),
            std::env::var("RYUJINX_IPC_BT_CMD")
                .ok()
                .and_then(|v| v.parse().ok()),
        )
    })
}

fn terminate_chain_enabled() -> bool {
    let (trace_terminate, watch_cmd) = terminate_chain_cfg();
    trace_terminate || watch_cmd.is_some()
}

fn maybe_dump_terminate_chain(
    ctx: &NativeContext,
    space: &HostMappedAddressSpace,
    ipc_buffer: u64,
) {
    /// `IApplicationFunctions::SetTerminateResult` command id.
    const SET_TERMINATE_RESULT: u32 = 22;
    let (trace_terminate, watch_cmd) = terminate_chain_cfg();
    if !trace_terminate && watch_cmd.is_none() {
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
    let matches_terminate = trace_terminate && command == SET_TERMINATE_RESULT;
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

/// Whether `tid` should give up its core after an IPC, which it would have left
/// for the length of the call on a console, to a worker that has not had its
/// first slice of that core yet. True once per worker, and only for one of equal
/// or higher priority: no other would have run on a console either.
fn claim_fresh_worker(
    kernel: &KernelContext,
    tid: ThreadId,
    unblocked_workers: &AtomicU32,
) -> bool {
    let claimed = kernel.other_runnable_on_same_core(tid, |other| {
        kernel
            .thread_host_data(other)
            .and_then(|d| d.downcast_ref::<ThreadActivityState>())
            .is_some_and(|a| a.counted_unblocked.swap(false, Ordering::AcqRel))
    });
    if claimed.is_some() {
        unblocked_workers.fetch_sub(1, Ordering::AcqRel);
    }
    claimed.is_some()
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
    // The hooks run with neither `server` nor `kernel` locked: each guards its
    // own state, so input and audio pacing never wait behind a slow IPC command
    // or hold one up.
    if run_service_hooks {
        shared.tick_hooks.run();
    }
    let mut kernel = shared.kernel.lock();
    // Perform 10ms Horizon round-robin preemption rotation (prio 59 on cores
    // 0..2, prio 63 on core 3), deliver host-side service-event signals (vsync,
    // audio renderer, style-set updates) to parked `svcWaitSynchronization`
    // threads within ~1 ms, and reconcile scheduler selection.
    if rotate_preemption {
        kernel.rotate_preemption_queues();
    }
    let _ = kernel.reconcile_sync_waits();
    let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
    drop(kernel);
    unparks.finish(&shared.sched_notify);

    if run_service_hooks {
        let mut mappings = shared.shmem.lock().expect("shmem");
        for mapping in mappings.iter_mut() {
            mapping
                .memory
                .publish_into(mapping.alias.as_mut_slice(), &mut mapping.cursor);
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
    let (pinned, unparks) = {
        let mut kernel = shared.kernel.lock();
        if kernel.try_pin_thread(shared.pid, usize::from(held_core), tid) {
            write_user_interrupt_flag(
                shared.memory_base,
                shared.addr_space_size,
                activity.ipc_buffer,
                1,
            );
            let unparks = reconcile_schedule_locked(&mut kernel, &shared.sched_notify);
            drop(kernel);
            (true, unparks)
        } else {
            (false, PendingUnparks::empty())
        }
    };
    unparks.finish(&shared.sched_notify);
    if pinned {
        shared.sched_notify.notify_all_core_slots();
    }
    pinned
}

/// Re-zero the current `CoreSlot` owner's JIT synchronization counter so any
/// thread that refilled its counter before observing preemption yields at its
/// very next back-edge rather than running 16k iterations.
///
/// Uses lock-free [`SchedNotify::get_activity_fast`] +
/// [`ThreadActivityState::zero_jit_counter_lock_free`] for `tid < 16_384`,
/// falling back to `shared.thread_activity.read()` only for higher thread IDs.
fn zero_core_slot_owner_counter(shared: &ThreadedShared, slot: &CoreSlot, tid: ThreadId) {
    let raw_owner = slot.owner_tid.load(Ordering::Acquire);
    if raw_owner == NO_SELECTED_TID {
        return;
    }
    let owner_tid = raw_owner & !CORE_LENT_FLAG;
    if owner_tid == tid {
        return;
    }
    if let Some(owner_act) = shared.sched_notify.get_activity_fast(owner_tid) {
        owner_act.zero_jit_counter_lock_free();
        return;
    }
    if (owner_tid as usize) >= ACTIVITY_CHUNKS * ACTIVITY_CHUNK_SIZE {
        let table = shared.thread_activity.read();
        if let Some(Some(owner_act)) = table.get(owner_tid as usize) {
            owner_act.zero_jit_counter();
        }
        drop(table);
    }
}

/// Complete a contended `CoreSlot` handoff for `tid` on `core`: spin briefly,
/// re-zero the outgoing owner's JIT counter early, yield so an OS-preempted
/// owner can finish releasing, and fall back to [`CoreSlot::acquire_blocking`].
/// Returns `true` iff `tid` exclusively acquired `slot`.
fn acquire_occupied_core_slot(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
    core: usize,
    slot: &CoreSlot,
) -> bool {
    let t_handoff = cpu_prof_enabled().then(Instant::now);
    let still_wanted = |sel_ord: Ordering| {
        !shared.stop.load(Ordering::Acquire)
            && (activity.sched_flags.load(Ordering::Acquire) & !SCHED_FLAGS_TRANSIENT_MASK) == 0
            && shared.sched_notify.cores[core].selected.load(sel_ord) == tid
    };
    let max_spins = shared.host_contention_tier.core_handoff_spins();
    let max_yields = shared.host_contention_tier.core_handoff_yields();
    let zero_owner_at = shared
        .host_contention_tier
        .core_handoff_zero_owner_at_spin();
    let mut acquired = false;
    let mut zeroed_owner = false;
    // Brief spin absorbs direct core handoffs without acquiring `wait_lock` or
    // entering an OS condvar sleep; re-zero the outgoing owner's JIT counter
    // early so it exits promptly at its next back-edge.
    for spin in 0..max_spins {
        if slot.try_acquire(tid) {
            acquired = true;
            break;
        }
        if !still_wanted(Ordering::Acquire) {
            break;
        }
        if spin == zero_owner_at {
            zero_core_slot_owner_counter(shared, slot, tid);
            zeroed_owner = true;
        }
        std::hint::spin_loop();
    }
    if !acquired && still_wanted(Ordering::Acquire) {
        if !zeroed_owner {
            zero_core_slot_owner_counter(shared, slot, tid);
        }
        for _ in 0..max_yields {
            if !still_wanted(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
            if slot.try_acquire(tid) {
                acquired = true;
                break;
            }
        }
    }
    if !acquired && still_wanted(Ordering::Acquire) {
        acquired = slot.acquire_blocking(
            tid,
            || still_wanted(Ordering::SeqCst),
            || zero_core_slot_owner_counter(shared, slot, tid),
        );
    }
    if let Some(t0) = t_handoff {
        CPU_PROF_SLOT_HANDOFF_NS.fetch_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }
    acquired
}

/// Outcome of the lock-free `svcSignalToAddress` (`0x35`) fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastSignalOutcome {
    /// Handled lock-free with Horizon result `code` (write to `X0` and return).
    Handled(u64),
    /// Fall through to [`SyncTable::arbiter_signal`] under the `SyncShard`
    /// mutex without modifying guest memory or guest registers.
    Fallthrough,
}

/// Lock-free Dekker-safe fast path for `svcSignalToAddress` (`0x35`):
/// - `Signal` (`0`): returns `Handled(0)` when `arbiter_bucket_counts[bucket]`
///   stays zero across a full `SeqCst` Dekker fence.
/// - `SignalAndIncrementIfEqual` (`1`) and `SignalAndModifyByWaitingCountIfEqual`
///   (`2`): only performs a read-only mismatch rejection (`Handled(INVALID_STATE)`),
///   which is linearizable at the atomic load without mutating `*address`. Any
///   matching `*address == expected` MUST fall through to `SyncTable::arbiter_signal`
///   so the guest memory update and waiter dequeue happen atomically under the
///   `SyncShard` lock (avoiding `nn::os::LightEvent` phantom extra wakeups and
///   stranded waiters when a waiter arrives concurrently).
fn try_fast_signal_to_address(
    memory_view: &ryujinx_cpu::GuestMemoryView,
    arbiter_bucket_counts: &[AtomicU32; ARBITER_BUCKETS],
    address: u64,
    sig_type: u32,
    expected: u32,
) -> FastSignalOutcome {
    if address % 4 != 0 {
        return FastSignalOutcome::Fallthrough;
    }
    let bucket = ryujinx_kernel::threading::address_arbiter::arbiter_bucket_index(address);
    match sig_type {
        0 => {
            // Pre-check `Relaxed == 0` so contended signals skip a wasted
            // `mfence` before entering `SyncTable`. Early return still executes
            // the full Dekker `fence(SeqCst)` + `load(SeqCst) == 0`, pairing
            // with `arbiter_wait`'s `fetch_add(SeqCst)` + `fence(SeqCst)`
            // before reading `*address`.
            if arbiter_bucket_counts[bucket].load(Ordering::Relaxed) == 0 {
                std::sync::atomic::fence(Ordering::SeqCst);
                if arbiter_bucket_counts[bucket].load(Ordering::SeqCst) == 0 {
                    return FastSignalOutcome::Handled(0);
                }
            }
            FastSignalOutcome::Fallthrough
        }
        1 | 2 => {
            // Linearizable read-only mismatch fast path: if `*address != expected`
            // right now, `SignalAndIncrementIfEqual` /
            // `SignalAndModifyByWaitingCountIfEqual` can return `INVALID_STATE`
            // without touching guest memory or acquiring `SyncShard`. When
            // `*address == expected`, fall through to `SyncTable::arbiter_signal`
            // so the memory update and waiter wakeup are strictly atomic.
            if memory_view
                .atomic_load_u32(address)
                .is_some_and(|cur| cur != expected)
            {
                let code = u64::from(u32::from_ne_bytes(
                    ryujinx_horizon_common::kernel_result::INVALID_STATE
                        .error_code()
                        .to_ne_bytes(),
                ));
                return FastSignalOutcome::Handled(code);
            }
            FastSignalOutcome::Fallthrough
        }
        _ => FastSignalOutcome::Fallthrough,
    }
}

/// Adaptive micro-spin followed by a Dekker-guarded `thread::park()` when
/// `tid` is not currently selected on any virtual core. Returns `false` if the
/// run stopped or `tid` was terminated, or `true` to re-check core selection.
///
/// When `pending_timer` is `Some((wait_gen, timeout))` (timed sharded `0x1C` /
/// `0x34` waits), arming [`KTimeManager`] is deferred until right before OS
/// `thread::park()` — AFTER `PARK_PARKED` is published, AFTER the Dekker
/// `selected` re-check fails, and ONLY if `sync_table.current_wake_gen(tid) ==
/// wait_gen`. Waits woken during `PARK_SPINNING` or Dekker re-check never touch
/// `KTimeManager`.
fn micro_spin_and_park(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
    flags: u8,
    pending_timer: &mut Option<(u64, Duration)>,
) -> bool {
    if activity.noop_yields.load(Ordering::Relaxed) != 0 {
        activity.noop_yields.store(0, Ordering::Relaxed);
    }
    let tier = shared.host_contention_tier;
    let prev_core = usize::from(activity.last_held_core.load(Ordering::Relaxed));
    let prev_core_idle = prev_core < MAX_GUEST_CORES
        && shared.sched_notify.cores[prev_core]
            .selected
            .load(Ordering::Relaxed)
            == NO_SELECTED_TID;
    let spin_iters = tier.micro_spin_iters_with_idle_core(prev_core_idle);
    let is_severe = tier == HostContentionTier::SeverelyOversubscribed;
    if spin_iters > 0
        && (flags & SCHED_FLAG_ACTIVITY_PAUSE) == 0
        && activity.last_park_short.load(Ordering::Relaxed)
    {
        activity.park_state.store(PARK_SPINNING, Ordering::Relaxed);
        for _ in 0..spin_iters {
            if shared.stop.load(Ordering::Acquire) || activity.terminated.load(Ordering::Acquire) {
                activity.park_state.store(PARK_RUNNING, Ordering::Relaxed);
                return false;
            }
            if (activity.sched_flags.load(Ordering::Acquire) & !SCHED_FLAGS_TRANSIENT_MASK) == 0
                && shared.sched_notify.selected_core_of(tid).is_some()
            {
                activity.park_state.store(PARK_RUNNING, Ordering::Relaxed);
                activity.record_short_wait_hit();
                return true;
            }
            if is_severe
                && shared.sched_notify.cores[prev_core]
                    .selected
                    .load(Ordering::Relaxed)
                    != NO_SELECTED_TID
            {
                break;
            }
            std::hint::spin_loop();
        }
    }
    // Dekker barrier: publish `PARK_PARKED` (`SeqCst`) BEFORE re-checking
    // `stop`, `terminated`, `sched_flags`, and `cores[*].selected` (`SeqCst`).
    // Pairs with `reconcile_schedule_locked`'s `SeqCst` stores + `park_state`
    // (`SeqCst`) load so zero wakeups can be lost.
    activity.park_state.store(PARK_PARKED, Ordering::SeqCst);
    if shared.stop.load(Ordering::SeqCst) {
        activity.park_state.store(PARK_RUNNING, Ordering::Release);
        return false;
    }
    let recheck_flags = activity.sched_flags.load(Ordering::SeqCst) & !SCHED_FLAGS_TRANSIENT_MASK;
    if (recheck_flags & SCHED_FLAG_ACTIVITY_PAUSE) == 0
        && activity.terminated.load(Ordering::SeqCst)
    {
        activity.park_state.store(PARK_RUNNING, Ordering::Release);
        return false;
    }
    if recheck_flags == 0 && shared.sched_notify.selected_core_of_seqcst(tid).is_some() {
        activity.park_state.store(PARK_RUNNING, Ordering::Release);
        activity.record_short_wait_hit();
        return true;
    }
    // Deferred post-spin timer arming: arm `KTimeManager` at most once right
    // before OS `thread::park()` and only if the sharded wait is still live.
    if let Some((wait_gen, timeout)) = pending_timer.take() {
        if shared.sync_table.current_wake_gen(tid) == wait_gen {
            shared
                .time_manager
                .schedule_future_invocation_gen(tid, wait_gen, timeout);
        }
    }
    let prof = cpu_prof_enabled();
    let park_start = Instant::now();
    thread::park();
    activity.park_state.store(PARK_RUNNING, Ordering::Release);
    let elapsed = park_start.elapsed();
    if elapsed < tier.short_park_threshold() {
        activity.record_short_wait_hit();
    } else {
        activity.last_park_short.store(false, Ordering::Relaxed);
        activity.decay_pre_spin_credit();
    }
    if prof {
        CPU_PROF_SCHED_PARK_NS.fetch_add(
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }
    true
}

/// Park this host thread until the 4-core Horizon scheduler selects `tid` (and
/// it is not activity-paused), and claim exclusive execution ownership of its
/// assigned virtual core via [`CoreSlot`]. Returns `false` if the run stopped
/// or `tid` was terminated.
fn acquire_selected_core_or_park(
    shared: &ThreadedShared,
    tid: ThreadId,
    activity: &ThreadActivityState,
    mut pending_timer: Option<(u64, Duration)>,
) -> bool {
    loop {
        if shared.stop.load(Ordering::Acquire) {
            release_held_core(&shared.sched_notify, tid, activity);
            return false;
        }
        // Clear pending transient notifications (`SCHED_FLAG_MIGRATE`,
        // `SCHED_FLAG_COMMIT_BLOCK`) before reading `cores[*].selected` so any
        // subsequent migration or shard-park eviction re-arms them cleanly.
        let flags = activity
            .sched_flags
            .fetch_and(!SCHED_FLAGS_TRANSIENT_MASK, Ordering::AcqRel)
            & !SCHED_FLAGS_TRANSIENT_MASK;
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
                && activity.terminated.load(Ordering::Acquire)
            {
                return false;
            }
            if !micro_spin_and_park(shared, tid, activity, flags, &mut pending_timer) {
                return false;
            }
            continue;
        };
        if usize::from(cur_held) == core {
            if shared.sched_notify.cores[core]
                .selected
                .load(Ordering::Acquire)
                == tid
            {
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
        let acquired =
            slot.try_acquire(tid) || acquire_occupied_core_slot(shared, tid, activity, core, slot);
        if shared.stop.load(Ordering::Acquire) {
            if acquired {
                shared.sched_notify.release_core_slot(core, tid);
            }
            return false;
        }
        if !acquired {
            continue;
        }
        // Publish `held_core` (`SeqCst`) BEFORE re-checking `sched_flags` and
        // `cores[core].selected` (`SeqCst`): pairs with `reconcile_schedule_locked`'s
        // `selected.store(SeqCst)` -> `held_core.load(SeqCst)` so a concurrent
        // migration off `core` either is caught here (releasing `core` immediately
        // and unparking any deferred thread) or sees `held_core == core` and sets
        // `SCHED_FLAG_MIGRATE` + zeroes our JIT counter.
        #[allow(clippy::cast_possible_truncation)]
        activity.held_core.store(core as u8, Ordering::SeqCst);
        #[allow(clippy::cast_possible_truncation)]
        activity.last_held_core.store(core as u8, Ordering::Relaxed);
        if (activity.sched_flags.load(Ordering::SeqCst) & !SCHED_FLAGS_TRANSIENT_MASK) != 0
            || shared.sched_notify.cores[core]
                .selected
                .load(Ordering::SeqCst)
                != tid
        {
            release_held_core(&shared.sched_notify, tid, activity);
            continue;
        }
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
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    use super::{CompiledGuestCode, ExitReason, JitTables, SysmoduleExecutor};
    use crate::loader::ProgramImage;
    use armeilleure::instructions::{clear_synchronization_handler, set_synchronization_handler};
    use armeilleure::memory::MemoryManager;
    use armeilleure::state::{NativeContext, PState};
    use armeilleure::translation::{TranslatedFunction, Translator};
    use ryujinx_horizon::sf::cmif::{self, CmifOutHeader};
    use ryujinx_horizon::sf::hipc::HipcMessage;
    use ryujinx_horizon::sf::server::{FnService, SM_HANDLE, ServerManager, service_name};
    use ryujinx_horizon::sf::service::{ServiceContext, ServiceReply};
    use ryujinx_kernel::memory::{KMemoryPermission, PAGE_SIZE};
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

    /// A request that reads game data keeps the calling guest thread waiting for as
    /// long as the console's storage would, although the host has answered long before.
    #[test]
    fn guest_waits_for_the_storage_medium() {
        const READ_TIME: Duration = Duration::from_millis(200);
        const CODE: [u32; 3] = [0xD400_0421, 0xD400_00E1, 0xD65F_03C0];
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let mut exec = SysmoduleExecutor::load(&ProgramImage::from_nso(&nso, 0));

        let read_at = Arc::new(std::sync::Mutex::new(None));
        let now = Arc::clone(&read_at);
        let read = move |_: &ServiceContext| {
            let bytes = u128::from(crate::storage_timing::STORAGE_BYTES_PER_SECOND)
                * READ_TIME.as_nanos()
                / 1_000_000_000;
            crate::storage_timing::note_read(usize::try_from(bytes).unwrap());
            *now.lock().unwrap() = Some(Instant::now());
            ServiceReply::ok(Vec::new())
        };
        let mut server = ServerManager::new();
        server.register_service("reader", Box::new(FnService(read)));
        let get = hipc_request(1, &service_name("reader").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        let handle = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];
        let ipc = exec.ipc_buffer();
        for (address, byte) in (ipc..).zip(hipc_request(1, &[])) {
            exec.space_mut().write_u8(address, byte);
        }
        exec.context().set_x(0, u64::from(handle));

        assert_eq!(exec.run_threaded(server).0, ExitReason::ProcessExited(0));
        let waited = read_at.lock().unwrap().expect("request served").elapsed();
        // The medium may have read ahead by a fraction of a millisecond.
        assert!(
            waited + Duration::from_millis(1) >= READ_TIME,
            "guest went on after {waited:?}"
        );
    }

    /// Loops keep guest registers in host registers. Whichever way they end, the
    /// context has to hold what the guest computed, including the condition flags
    /// unless the context has stopped.
    #[test]
    fn loops_write_guest_registers_back_when_they_end() {
        // 0x1000: SUBS X0, X0, #1
        // 0x1004: ADD  X1, X1, X0, LSL #0
        // 0x1008: B.NE 0x1000
        // 0x100C: RET
        const CODE: [u32; 4] = [0xF100_0400, 0x8B00_0021, 0x54FF_FFC1, 0xD65F_03C0];
        let read = |address: u64| {
            let index = usize::try_from(address.checked_sub(0x1000)? / 4).ok()?;
            CODE.get(index).copied()
        };
        let flags = |ctx: &NativeContext| {
            [PState::NFlag, PState::ZFlag, PState::CFlag, PState::VFlag]
                .map(|flag| ctx.get_pstate_flag(flag))
        };
        for high_cq in [false, true] {
            let translator = Translator::new();
            let func = translator
                .translate_function(0x1000, high_cq, read)
                .expect("translate");
            let enter = |ctx: &NativeContext| {
                let mut pc = 0x1000;
                while pc == 0x1000 {
                    // SAFETY: `ctx` is live, and the code accesses no guest memory.
                    pc = unsafe { func.execute(ctx.base_ptr()) };
                }
                pc
            };

            let ctx = NativeContext::new();
            ctx.set_x(0, 100);
            ctx.set_x(30, 0x4000);
            ctx.set_pstate_flag(PState::NFlag, true);
            assert_eq!(enter(&ctx), 0x4000);
            assert_eq!((ctx.get_x(0), ctx.get_x(1)), (0, 4950));
            assert_eq!(
                flags(&ctx),
                [false, true, true, false],
                "flags of 1 - 1, high_cq={high_cq}"
            );

            // Stop in the middle of the loop, at its second synchronization point.
            let ctx = NativeContext::new();
            let start = u64::from(u32::MAX);
            ctx.set_x(0, start);
            let base = ctx.base_ptr() as usize;
            let mut checks = 0;
            set_synchronization_handler(Box::new(move || {
                checks += 1;
                if checks == 2 {
                    let running = (base + NativeContext::running_offset()) as *mut i32;
                    // SAFETY: the context outlives the call that runs this handler,
                    // and its `running` flag is an aligned `i32`.
                    unsafe { running.write(0) };
                }
            }));
            let next = enter(&ctx);
            clear_synchronization_handler();
            assert_eq!(next, 0, "a stopped context leaves the loop");
            let passes = start - ctx.get_x(0);
            assert!(passes > 0, "the loop had made progress");
            let sum = (1..=passes).map(|pass| start - pass).sum::<u64>();
            assert_eq!(ctx.get_x(1), sum, "high_cq={high_cq}, {passes} passes");
        }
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

    /// Just enough of an assembler for the multi-threaded guests below.
    mod asm {
        pub const SP: u32 = 31;

        pub const fn movz(rd: u32, imm: u32) -> u32 {
            0xD280_0000 | (imm << 5) | rd
        }
        /// `MOVK Xd, #imm, LSL #(16 * hw)`.
        pub const fn movk(rd: u32, imm: u32, hw: u32) -> u32 {
            0xF280_0000 | (hw << 21) | (imm << 5) | rd
        }
        pub const fn mov(rd: u32, rm: u32) -> u32 {
            0xAA00_03E0 | (rm << 16) | rd
        }
        /// `ADD Xd, Xn, #imm`, for `SP` too.
        pub const fn add(rd: u32, rn: u32, imm: u32) -> u32 {
            0x9100_0000 | (imm << 10) | (rn << 5) | rd
        }
        /// `SUB Xd, Xn, #imm`, for `SP` too.
        pub const fn sub(rd: u32, rn: u32, imm: u32) -> u32 {
            0xD100_0000 | (imm << 10) | (rn << 5) | rd
        }
        pub const fn sub_w(rd: u32, rn: u32, rm: u32) -> u32 {
            0x4B00_0000 | (rm << 16) | (rn << 5) | rd
        }
        pub const fn ldr_w(rt: u32, rn: u32) -> u32 {
            0xB940_0000 | (rn << 5) | rt
        }
        pub const fn str_w(rt: u32, rn: u32) -> u32 {
            0xB900_0000 | (rn << 5) | rt
        }
        /// The low `bits` bits of a branch offset.
        const fn offset(words: i32, bits: u32) -> u32 {
            u32::from_ne_bytes(words.to_ne_bytes()) & ((1 << bits) - 1)
        }
        /// `B` by `words` instructions.
        pub const fn b(words: i32) -> u32 {
            0x1400_0000 | offset(words, 26)
        }
        pub const fn cbz_w(rt: u32, words: i32) -> u32 {
            0x3400_0000 | (offset(words, 19) << 5) | rt
        }
        pub const fn cbnz_w(rt: u32, words: i32) -> u32 {
            0x3500_0000 | (offset(words, 19) << 5) | rt
        }
        pub const fn svc(number: u32) -> u32 {
            0xD400_0001 | (number << 5)
        }
    }

    /// `X19 = svcCreateThread` at instruction `entry` of the image, on `core`.
    fn create_thread_code(entry: u32, core: u32) -> Vec<u32> {
        vec![
            asm::movz(1, entry * 4),
            asm::movk(1, 0x0800, 1),
            asm::movz(2, 0),
            asm::movz(3, 0x2F00), // stack = 0x0800_2F00
            asm::movk(3, 0x0800, 1),
            asm::movz(4, 0x2C),
            asm::movz(5, core),
            asm::svc(0x08),
            asm::mov(19, 1),
        ]
    }

    fn start_thread_code() -> Vec<u32> {
        vec![asm::mov(0, 19), asm::svc(0x09)]
    }

    fn set_thread_activity_code(pause: bool) -> Vec<u32> {
        vec![
            asm::mov(0, 19),
            asm::movz(1, u32::from(pause)),
            asm::svc(0x32),
        ]
    }

    /// `X0 = svcWaitSynchronization(&X19, 1, 10 s)`.
    fn join_thread_code() -> Vec<u32> {
        vec![
            asm::sub(asm::SP, asm::SP, 16),
            asm::str_w(19, asm::SP),
            asm::add(1, asm::SP, 0),
            asm::movz(2, 1),
            asm::movz(3, 0xE400),
            asm::movk(3, 0x540B, 1),
            asm::movk(3, 2, 2),
            asm::svc(0x18),
            asm::add(asm::SP, asm::SP, 16),
        ]
    }

    fn run_guest(code: &[u32]) -> ExitReason {
        let nso = Nso::read(&build_nso(code)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        SysmoduleExecutor::load(&image)
            .run_threaded(ServerManager::new())
            .0
    }

    /// A thread started while paused gets its host thread on resume, or joining it
    /// would wait forever.
    #[test]
    fn a_thread_started_while_paused_runs_once_resumed() {
        const WORKER: u32 = 40;

        let mut code = create_thread_code(WORKER, 0);
        code.extend(set_thread_activity_code(true));
        code.extend(start_thread_code());
        code.extend(set_thread_activity_code(false));
        code.extend(join_thread_code());
        code.push(asm::svc(0x07)); // ExitProcess(join result)
        code.resize(WORKER as usize, asm::b(0));
        code.push(asm::svc(0x0A)); // ExitThread
        assert_eq!(run_guest(&code), ExitReason::ProcessExited(0));
    }

    /// A paused thread makes no progress from the moment the pause returns, and
    /// continues once resumed.
    #[test]
    fn a_paused_thread_runs_no_guest_code() {
        const WORKER: u32 = 80;
        // X20 = &counter, in the `.bss`.
        let counter = [asm::movz(20, 0x2800), asm::movk(20, 0x0800, 1)];
        let sleep = [asm::movz(0, 0), asm::movk(0, 0x0100, 1), asm::svc(0x0B)]; // 17 ms

        let mut code = counter.to_vec();
        code.extend(create_thread_code(WORKER, 1));
        code.extend(start_thread_code());
        code.extend([asm::ldr_w(21, 20), asm::cbz_w(21, -1)]);
        code.extend(set_thread_activity_code(true));
        code.push(asm::mov(23, 0));
        code.push(asm::ldr_w(21, 20));
        code.extend(sleep);
        code.extend([asm::ldr_w(22, 20), asm::sub_w(22, 22, 21)]);
        // Exit with 1 if the worker got any further, or the pause failed.
        code.extend([asm::cbnz_w(22, 2), asm::cbz_w(23, 3)]);
        code.extend([asm::movz(0, 1), asm::svc(0x07)]);
        code.extend(set_thread_activity_code(false));
        code.extend([
            asm::ldr_w(22, 20),
            asm::sub_w(22, 22, 21),
            asm::cbz_w(22, -2),
            asm::movz(0, 0),
            asm::svc(0x07),
        ]);
        assert!(code.len() <= WORKER as usize);
        code.resize(WORKER as usize, asm::b(0));
        code.extend(counter);
        code.extend([
            asm::ldr_w(9, 20),
            asm::add(9, 9, 1),
            asm::str_w(9, 20),
            asm::b(-3),
        ]);
        assert_eq!(run_guest(&code), ExitReason::ProcessExited(0));
    }

    /// Creating, joining and closing one short thread after another works for as
    /// long as the guest keeps doing it.
    #[test]
    fn many_short_threads_can_be_created_and_joined() {
        const WORKER: u32 = 60;

        let mut code = vec![asm::movz(24, 300)];
        code.extend(create_thread_code(WORKER, 0));
        code.extend(start_thread_code());
        code.extend(join_thread_code());
        code.push(asm::cbnz_w(0, 5)); // exit with the error
        code.extend([asm::mov(0, 19), asm::svc(0x16)]); // CloseHandle
        code.push(asm::sub(24, 24, 1));
        let back = 1 - i32::try_from(code.len()).unwrap();
        code.push(asm::cbnz_w(24, back));
        code.push(asm::svc(0x07));
        assert!(code.len() <= WORKER as usize);
        code.resize(WORKER as usize, asm::b(0));
        code.push(asm::svc(0x0A));
        assert_eq!(run_guest(&code), ExitReason::ProcessExited(0));
    }

    /// Signalled events go first in every pass, and a burst of new threads is
    /// spread over as many passes so that none of them waits for all of it.
    #[test]
    fn coordinator_handles_events_before_queued_spawns() {
        use super::{CoordinatorPass, CoordinatorWake};

        let pass = |event_signaled, spawn| CoordinatorPass {
            event_signaled,
            spawn,
        };
        let wait = Duration::from_millis(1);
        let wake = CoordinatorWake::new();
        for tid in 1..=3 {
            wake.push_spawn(tid);
        }
        wake.notify_event();
        wake.notify_event();
        assert_eq!(wake.wait_next(wait), pass(true, Some(1)));
        assert_eq!(wake.wait_next(wait), pass(false, Some(2)));
        // Signalled while the burst is still being worked on.
        wake.notify_event();
        assert!(wake.has_spawns());
        assert_eq!(wake.wait_next(wait), pass(true, Some(3)));
        assert!(!wake.has_spawns());
        assert_eq!(wake.wait_next(wait), pass(false, None));
        wake.notify_event();
        assert_eq!(wake.wait_next(wait), pass(true, None));
    }

    /// Only the handles of running host threads are kept.
    #[test]
    fn finished_host_threads_are_reaped() {
        let running = Arc::new(AtomicBool::new(true));
        let keep = Arc::clone(&running);
        let mut handles = vec![std::thread::spawn(move || {
            while keep.load(Ordering::Acquire) {
                std::thread::park_timeout(Duration::from_millis(1));
            }
        })];
        let baseline = handles.len();
        for _ in 0..200 {
            handles.push(std::thread::spawn(|| {}));
        }
        wait_until("the short threads are gone", || {
            handles.iter().filter(|h| !h.is_finished()).count() == baseline
        });
        super::reap_finished_threads(&mut handles);
        assert_eq!(handles.len(), baseline);

        running.store(false, Ordering::Release);
        wait_until("the last thread is gone", || handles[0].is_finished());
        super::reap_finished_threads(&mut handles);
        assert!(handles.is_empty());
    }

    /// A pause is acknowledged only by a thread that has left guest code, however
    /// long that takes and however often it overwrites its zeroed counter.
    #[test]
    fn a_pause_waits_for_the_thread_to_leave_guest_code() {
        use super::{SCHED_FLAG_ACTIVITY_PAUSE, ThreadActivityState};
        use std::sync::atomic::AtomicI32;

        let counter = Arc::new(AtomicI32::new(1000));
        let target = Arc::new(ThreadActivityState::new(0, true));
        target.attach_counter_ptr(Arc::as_ptr(&counter));
        let stop = Arc::new(AtomicBool::new(false));
        let pause = || {
            target
                .sched_flags
                .fetch_or(SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
            let (target, stop) = (Arc::clone(&target), Arc::clone(&stop));
            let (done, finished) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                target.wait_until_paused(7, &stop);
                done.send(()).unwrap();
            });
            finished
        };
        let limit = Duration::from_secs(30);

        let paused = pause();
        let started = Instant::now();
        let mut requests = 0;
        while started.elapsed() < Duration::from_millis(400) {
            // A decrement that was already under way when the counter was zeroed.
            requests += u32::from(counter.swap(1000, Ordering::Relaxed) == 0);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(requests > 1, "asked {requests} times");
        assert!(paused.try_recv().is_err(), "it is still running");
        target.begin_quiescence();
        assert_eq!(paused.recv_timeout(limit), Ok(()));
        assert!(!target.end_quiescence(), "it must not run guest code yet");

        // A blocked thread is quiescent already.
        target.begin_quiescence();
        assert_eq!(pause().recv_timeout(limit), Ok(()));

        // A resume ends the wait as well, and so does stopping the run.
        target
            .sched_flags
            .fetch_and(!SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
        assert!(target.end_quiescence());
        let paused = pause();
        target
            .sched_flags
            .fetch_and(!SCHED_FLAG_ACTIVITY_PAUSE, Ordering::SeqCst);
        assert_eq!(paused.recv_timeout(limit), Ok(()));
        let paused = pause();
        stop.store(true, Ordering::SeqCst);
        assert_eq!(paused.recv_timeout(limit), Ok(()));
        target.detach_counter_ptr();
    }

    /// Waiting for an occupied core keeps asking its owner to leave, as a racing
    /// decrement may undo any one request.
    #[test]
    fn waiting_for_a_core_repeats_the_preemption_request() {
        let slot = super::CoreSlot::new();
        assert!(slot.try_acquire(1));
        let requests = AtomicU32::new(0);
        let preempt_owner = || {
            // The owner only notices the third request.
            if requests.fetch_add(1, Ordering::Relaxed) == 2 {
                assert!(slot.release_owner_only(1));
            }
        };
        assert!(slot.acquire_blocking(2, || true, preempt_owner));
        assert_eq!(requests.load(Ordering::Relaxed), 3);

        let wanted = || requests.load(Ordering::Relaxed) < 5;
        let preempt_owner = || {
            requests.fetch_add(1, Ordering::Relaxed);
        };
        assert!(!slot.acquire_blocking(3, wanted, preempt_owner));
        assert_eq!(slot.waiters.load(Ordering::Relaxed), 0);
        assert!(slot.release(2));
    }

    /// An IPC gives its core to each fresh worker once, and never to one of lower
    /// priority.
    #[test]
    fn an_ipc_yields_once_to_each_fresh_worker() {
        use super::{ThreadActivityState, claim_fresh_worker};

        let mut kernel = ryujinx_kernel::kernel::KernelContext::new(4);
        let caps = ryujinx_kernel::process::KProcessCapabilities {
            allowed_thread_prios_mask: u64::MAX,
            ..Default::default()
        };
        let pid = kernel.create_process(1, "ipc_yield", caps).unwrap();
        let caller = kernel.create_thread(pid, "caller", 0x1000, 0, 0x8000, 44, 0);
        kernel.start_thread(caller);
        let unblocked_workers = AtomicU32::new(0);
        let mut spawn = |priority| {
            let tid = kernel.create_thread(pid, "worker", 0x1000, 0, 0x9000, priority, 0);
            let activity = Arc::new(ThreadActivityState::new(0, true));
            kernel.attach_thread_host_data(
                tid,
                Arc::clone(&activity) as Arc<dyn std::any::Any + Send + Sync>,
            );
            kernel.start_thread(tid);
            unblocked_workers.fetch_add(1, Ordering::Relaxed);
            activity
        };
        let lower = spawn(45);
        let _equal = spawn(44);
        let _higher = spawn(30);

        assert!(claim_fresh_worker(&kernel, caller, &unblocked_workers));
        assert!(claim_fresh_worker(&kernel, caller, &unblocked_workers));
        for _ in 0..100 {
            assert!(!claim_fresh_worker(&kernel, caller, &unblocked_workers));
        }
        assert_eq!(unblocked_workers.load(Ordering::Relaxed), 1);
        assert!(lower.counted_unblocked.load(Ordering::Relaxed));
    }

    /// `svcSetThreadActivity` pausing a thread inside an SVC must not pass for the
    /// SVC having blocked, or its finished result would be replaced by that of a
    /// wait that never happened.
    #[test]
    fn paused_thread_is_not_mistaken_for_a_waiting_one() {
        use ryujinx_kernel::threading::{KThread, ThreadSchedState};

        let mut thread = KThread::new(1, 1, "worker", 0, 0, 0, 44, 0);
        let mut in_wait = |state: ThreadSchedState| {
            thread.sched_state = state;
            super::is_in_kernel_wait(&thread)
        };
        let paused = |state: ThreadSchedState| {
            ThreadSchedState::from_bits(state.bits() | ThreadSchedState::THREAD_PAUSE_FLAG)
        };

        assert!(!in_wait(ThreadSchedState::RUNNING));
        assert!(!in_wait(paused(ThreadSchedState::RUNNING)));
        assert!(in_wait(ThreadSchedState::PAUSED));
        assert!(in_wait(paused(ThreadSchedState::PAUSED)));
        assert!(!in_wait(ThreadSchedState::TERMINATION_PENDING));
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

    /// The kernel, and the guest memory it maps, go away with the run.
    #[test]
    fn a_finished_run_frees_its_kernel() {
        const CODE: [u32; 1] = [0xD65F_03C0]; // RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let exec = SysmoduleExecutor::load(&image);
        let sync_table = std::sync::Arc::downgrade(&exec.kernel.sync_table());

        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::Returned
        );
        assert_eq!(sync_table.strong_count(), 0);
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

    /// Two threads selected in turn for one virtual core: an IPC lends the core
    /// out, and only a thread that really needs it takes it away from the caller.
    #[test]
    fn lent_core_is_kept_unless_another_thread_claims_it() {
        let slot = super::CoreSlot::new();
        assert!(slot.try_acquire(1));
        assert!(!slot.try_acquire(2), "the core is occupied");

        slot.lend(1);
        assert!(slot.reclaim(1), "nobody claimed it");
        assert!(!slot.try_acquire(2), "owned again");

        slot.lend(1);
        assert!(slot.try_acquire(2), "a lent core can be claimed");
        assert!(!slot.reclaim(1));
        slot.release(1);
        assert!(slot.try_acquire(2), "the former owner cannot release it");
        slot.release(2);
        assert!(slot.try_acquire(1));
    }

    /// Lending must keep the one-thread-per-core guarantee under contention.
    #[test]
    fn lending_never_lets_two_threads_run_on_one_core() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};

        let slot = Arc::new(super::CoreSlot::new());
        let running = Arc::new(AtomicU32::new(0));
        let threads: Vec<_> = (1..=4u32)
            .map(|tid| {
                let slot = Arc::clone(&slot);
                let running = Arc::clone(&running);
                std::thread::spawn(move || {
                    let run_guest = || {
                        assert_eq!(running.fetch_add(1, Ordering::SeqCst), 0);
                        std::hint::spin_loop();
                        running.fetch_sub(1, Ordering::SeqCst);
                    };
                    for _ in 0..5_000 {
                        while !slot.try_acquire(tid) {
                            std::thread::yield_now();
                        }
                        run_guest();
                        slot.lend(tid);
                        std::hint::spin_loop();
                        if slot.reclaim(tid) {
                            run_guest();
                            slot.release(tid);
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("guest thread");
        }
    }

    fn hits(table: &super::FastJitTable, pc: u64) -> &super::Tier0Hits {
        table.hits(pc).expect("inside the image")
    }

    /// Promotion is requested at the threshold and retried after it, so neither a
    /// full queue nor another hot function can trap a function in Tier-0.
    #[test]
    fn tier0_hits_are_counted_per_function_and_promotion_is_retried() {
        use super::{TIER1_PROMOTE_HITS, tier1_request_due};

        let table = super::FastJitTable::new(0x0800_0000, 0x0801_0000).expect("alloc fast table");
        // These two collided in the former 4096-entry direct-mapped table.
        let (a, b) = (0x0800_0000u64, 0x0800_4004u64);
        let mut requests = Vec::new();
        for _ in 0..1050 {
            let count = hits(&table, a).record(0);
            hits(&table, b).record(0);
            if tier1_request_due(count, TIER1_PROMOTE_HITS) {
                requests.push(count);
            }
        }
        assert_eq!(
            requests,
            vec![
                TIER1_PROMOTE_HITS,
                128,
                192,
                256,
                320,
                384,
                448,
                512,
                576,
                640,
                704,
                768,
                832,
                896,
                960,
                1024
            ]
        );
        assert_eq!(hits(&table, b).record(0), 1051);
        assert_eq!(table.record_tier0_hit(0x0900_0000), 0, "outside the image");

        // An invalidated function starts over and can be promoted again.
        table.invalidate_range(a, a + 4);
        assert_eq!(hits(&table, a).record(0), 1);
        assert_eq!(hits(&table, b).record(0), 1052);

        // A function the optimizer rejects stops asking once saturated at 4095.
        for _ in 0..=4096u32 {
            hits(&table, a).record(0);
        }
        let saturated = hits(&table, a).record(0);
        assert_eq!(saturated, 4095);
        assert!(!tier1_request_due(saturated, TIER1_PROMOTE_HITS));
    }

    /// Every cache that a full Switch 2 session leaves is warm, though only 8 to 32 %
    /// of its functions are Tier-1; what an early crash leaves is not.
    #[test]
    fn pptc_warmth_does_not_depend_on_the_size_of_the_game() {
        use super::pptc_is_warm;

        // (functions, Tier-1 functions) that real games loaded on their second run.
        let warm = [
            (132_655, 36_374),
            (95_386, 30_709),
            (185_586, 44_732),
            (564_108, 68_899),
            (239_194, 42_763),
            (294_887, 25_721),
            (104_992, 22_581),
            (176_377, 38_304),
            (220_705, 50_476),
        ];
        for (loaded, tier1) in warm {
            assert!(pptc_is_warm(loaded, tier1), "{tier1} of {loaded}");
        }
        assert!(pptc_is_warm(20_000, 2_100), "small game");

        assert!(!pptc_is_warm(0, 0), "no cache");
        assert!(!pptc_is_warm(64_034, 0), "Tier-0 only");
        assert!(!pptc_is_warm(64_034, 3_000), "cut short");
        assert!(!pptc_is_warm(4_000, 2_000), "next to nothing");
    }

    /// A cold start ends when it has caught up, and at the latest after a fixed time.
    #[test]
    fn tier1_cold_start_always_ends() {
        use super::{
            TIER1_COLD_MIN_COMPLETED_NO_PPTC, TIER1_COLD_START_MAX, TIER1_DEEP_BACKLOG, Tier1Pacing,
        };
        let early = Duration::from_secs(1);

        // With a cache: once a checkpoint has landed and the backlog is small.
        let pacing = Tier1Pacing::new(6, true);
        for _ in 0..TIER1_DEEP_BACKLOG {
            pacing.on_enqueued();
        }
        pacing.maybe_finish_cold_start(true, 0, early);
        assert!(pacing.is_cold_start(), "no checkpoint yet");
        pacing.maybe_finish_cold_start(true, 1, early);
        assert!(pacing.is_cold_start(), "deep backlog");
        pacing.on_dequeued();
        assert_eq!(pacing.pending_backlog(), TIER1_DEEP_BACKLOG - 1);
        pacing.maybe_finish_cold_start(true, 1, early);
        assert!(!pacing.is_cold_start());

        // Without one: once enough functions are done and the queue is empty.
        let pacing = Tier1Pacing::new(6, true);
        pacing.on_enqueued();
        for _ in 0..TIER1_COLD_MIN_COMPLETED_NO_PPTC {
            pacing.on_completed();
        }
        pacing.maybe_finish_cold_start(false, 0, early);
        assert!(pacing.is_cold_start(), "queue not empty");
        pacing.on_dequeued();
        pacing.maybe_finish_cold_start(false, 0, early);
        assert!(!pacing.is_cold_start());

        // A session that compiles too little for a checkpoint, or never empties its
        // queue, must not stay in it.
        for has_pptc in [true, false] {
            let pacing = Tier1Pacing::new(6, true);
            for _ in 0..1000 {
                pacing.on_enqueued();
            }
            pacing.maybe_finish_cold_start(has_pptc, 0, TIER1_COLD_START_MAX / 2);
            assert!(pacing.is_cold_start());
            pacing.maybe_finish_cold_start(has_pptc, 0, TIER1_COLD_START_MAX);
            assert!(!pacing.is_cold_start());
        }
    }

    /// On constrained hosts only a cold start may compile at full speed.
    /// Warm sessions stay paced throughout boot and gameplay, however deep the
    /// backlog grows.
    #[test]
    fn tier1_workers_are_paced_during_gameplay_on_constrained_hosts() {
        use super::{
            TIER1_BUSY_TIER0_COMPILES, TIER1_COLD_MAX_BUSY_PAUSES, TIER1_DEEP_BACKLOG,
            TIER1_MAX_BUSY_PAUSES, TIER1_PAUSE_MAX, TIER1_PAUSE_MIN, TIER1_WARM_BOOT_GRACE,
            Tier1Pacing, tier1_busy_pause_policy, tier1_pause, tier1_worker_counts,
        };
        let boot = Duration::from_secs(1);
        let game = TIER1_WARM_BOOT_GRACE;

        for host_threads in [4, 6, 8] {
            let cold = Tier1Pacing::new(host_threads, true);
            assert!(cold.may_burst(boot) && cold.may_burst(game));

            let warm = Tier1Pacing::new(host_threads, false);
            assert!(!warm.may_burst(boot), "nothing to catch up on");
            for _ in 0..TIER1_DEEP_BACKLOG {
                warm.on_enqueued();
            }
            assert!(
                !warm.may_burst(boot),
                "constrained warm hosts must not burst during WarmBoot"
            );
            assert!(!warm.may_burst(game));
            for _ in 0..10_000 {
                warm.on_enqueued();
            }
            assert!(!warm.may_burst(game), "however deep the backlog");
        }
        let roomy = Tier1Pacing::new(12, false);
        assert!(!roomy.may_burst(game));
        for _ in 0..TIER1_DEEP_BACKLOG {
            roomy.on_enqueued();
        }
        assert!(roomy.may_burst(boot));
        assert!(roomy.may_burst(game));

        // Paced workers rest 29x as long as they worked: at most ~3.3% of one core.
        let ms = Duration::from_millis;
        assert_eq!(tier1_pause(6, false, ms(29)), ms(841));
        assert_eq!(tier1_pause(6, false, ms(0)), TIER1_PAUSE_MIN);
        assert_eq!(tier1_pause(6, false, ms(1)), TIER1_PAUSE_MIN);
        assert_eq!(tier1_pause(6, false, ms(2)), ms(58));
        assert_eq!(tier1_pause(6, false, ms(900)), TIER1_PAUSE_MAX);
        assert_eq!(tier1_pause(6, true, ms(29)), ms(0));
        assert_eq!(tier1_pause(12, false, ms(29)), ms(0));

        let cautious = (1, TIER1_MAX_BUSY_PAUSES);
        let hurried = (TIER1_BUSY_TIER0_COMPILES, TIER1_COLD_MAX_BUSY_PAUSES);
        assert_eq!(tier1_busy_pause_policy(6, false), cautious);
        assert_eq!(tier1_busy_pause_policy(6, true), hurried);

        // Two catchup workers on 6 to 8 threads while cold, one in steady state.
        assert_eq!(tier1_worker_counts(4, true), (1, 1));
        assert_eq!(tier1_worker_counts(6, true), (2, 1));
        assert_eq!(tier1_worker_counts(8, true), (2, 1));
        assert_eq!(tier1_worker_counts(6, false), (1, 1));
        assert_eq!(tier1_worker_counts(8, false), (1, 1));
        assert_eq!(tier1_worker_counts(12, false), (2, 2));
        assert_eq!(tier1_worker_counts(24, false), (3, 3));
    }

    /// The promotion threshold follows the phase, and functions that passed the old
    /// one before a change still get their turn.
    #[test]
    fn tier1_promotion_threshold_follows_the_phase() {
        use super::{
            TIER1_COLD_PROMOTE_HITS, TIER1_CONSTRAINED_COLD_PROMOTE_HITS,
            TIER1_CONSTRAINED_PROMOTE_HITS, Tier1Pacing, tier1_request_due,
        };
        let requests = |promote_hits: u32, max_hits: u32| -> Vec<u32> {
            (1..=max_hits)
                .filter(|&hits| tier1_request_due(hits, promote_hits))
                .collect()
        };
        let constrained = Tier1Pacing::new(6, true);
        assert_eq!(
            constrained.promote_hits(),
            TIER1_CONSTRAINED_COLD_PROMOTE_HITS
        );
        assert_eq!(
            requests(constrained.promote_hits(), 384),
            [128, 192, 256, 320, 384]
        );
        constrained.set_cold_start(false);
        assert_eq!(constrained.promote_hits(), TIER1_CONSTRAINED_PROMOTE_HITS);
        assert_eq!(
            requests(
                constrained.promote_hits(),
                TIER1_CONSTRAINED_PROMOTE_HITS + 128
            ),
            [
                TIER1_CONSTRAINED_PROMOTE_HITS,
                TIER1_CONSTRAINED_PROMOTE_HITS + 64,
                TIER1_CONSTRAINED_PROMOTE_HITS + 128,
            ]
        );

        let roomy_cold = Tier1Pacing::new(16, true);
        assert_eq!(roomy_cold.promote_hits(), TIER1_COLD_PROMOTE_HITS);
        let roomy = Tier1Pacing::new(16, false);
        assert_eq!(
            requests(roomy.promote_hits(), 384),
            [96, 128, 192, 256, 320, 384]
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

    const CODE_BASE: u64 = 0x0800_0000;
    const RET: u32 = 0xD65F_03C0;

    /// `MOVZ X0, #imm`.
    const fn movz_x0(imm: u32) -> u32 {
        0xD280_0000 | (imm << 5)
    }

    /// A small guest program (all `RET` at first) whose functions can be compiled,
    /// and a directory for its PPTC cache.
    struct JitFixture {
        dir: PathBuf,
        code: Arc<Vec<AtomicU32>>,
        translator: Arc<Translator>,
        id: super::PptcIdentity,
    }

    impl JitFixture {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("ryujinx_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Self {
                dir,
                code: Arc::new((0..4096).map(|_| AtomicU32::new(RET)).collect()),
                translator: Arc::new(Translator::new()),
                id: super::PptcIdentity {
                    image_fp: 0xABCD_1234,
                    build_fp: 0x5678_9ABC,
                },
            }
        }

        fn end(&self) -> u64 {
            CODE_BASE + 4 * self.code.len() as u64
        }

        fn patch(&self, address: u64, word: u32) {
            let index = usize::try_from((address - CODE_BASE) / 4).unwrap();
            self.code[index].store(word, Ordering::SeqCst);
        }

        fn reader(&self) -> impl Fn(u64) -> Option<u32> + Clone + Send + 'static {
            let code = Arc::clone(&self.code);
            move |address| {
                let index = usize::try_from(address.checked_sub(CODE_BASE)? / 4).ok()?;
                code.get(index).map(|word| word.load(Ordering::SeqCst))
            }
        }

        fn cache_path(&self) -> PathBuf {
            super::pptc_versioned_path(&self.dir.join("pptc.bin"), self.id.image_fp)
        }

        /// The empty tables of a new session, before it loads the cache.
        fn session(&self) -> JitTables {
            let image = super::GuestImage {
                memory_base: self.code.as_ptr() as u64 - CODE_BASE,
                start: CODE_BASE,
                end: self.end(),
            };
            let store = super::PptcStore::new(self.cache_path(), self.id, image);
            let fast = super::FastJitTable::new(CODE_BASE, self.end()).expect("fast table");
            JitTables::new(Some(Arc::new(fast)), Some(Arc::new(store)))
        }

        fn load(&self, tables: &JitTables) -> (usize, &'static str) {
            let (count, _tier1, status) = store(tables).load_and_report(&self.translator, tables);
            (count, status)
        }

        fn load_with_tier1(&self, tables: &JitTables) -> (usize, usize, &'static str) {
            store(tables).load_and_report(&self.translator, tables)
        }

        fn compile(&self, tables: &JitTables, pc: u64, high_cq: bool) -> CompiledGuestCode {
            let image = Some(&store(tables).image);
            let read = self.reader();
            super::compile_guest_code(&self.translator, image, true, (pc, false), high_cq, &read)
                .expect("translate")
        }

        fn publish(&self, tables: &JitTables, pc: u64, high_cq: bool) -> Arc<TranslatedFunction> {
            let epoch = tables.epoch.load(Ordering::SeqCst);
            tables
                .publish((pc, false), self.compile(tables, pc, high_cq), epoch)
                .unwrap_or_else(|_| panic!("nothing was invalidated"))
        }
    }

    impl Drop for JitFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn store(tables: &JitTables) -> &super::PptcStore {
        tables.pptc.as_deref().expect("session has a store")
    }

    fn save(tables: &JitTables) -> Option<usize> {
        store(tables).save(&|| false).expect("save")
    }

    fn fast_entry(tables: &JitTables, pc: u64) -> Option<(usize, bool)> {
        let entry = tables.fast.as_ref().expect("fast table").get(pc);
        entry.map(|(func, high_cq)| (func as usize, high_cq))
    }

    #[test]
    fn corrupted_pptc_cache_is_quarantined_and_recovered() {
        let fixture = JitFixture::new("pptc_corrupt");
        let session = fixture.session();
        fixture.publish(&session, CODE_BASE, false);
        assert_eq!(save(&session), Some(1));
        let path = fixture.cache_path();
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, bytes).unwrap();

        assert_eq!(fixture.load(&fixture.session()), (0, "corrupt"));
        assert!(!path.exists(), "corrupted cache must be moved aside");
        assert!(
            path.with_extension("bin.corrupt.bak").exists(),
            "corrupted cache must be quarantined to .corrupt.bak"
        );

        let session = fixture.session();
        assert_eq!(fixture.load(&session), (0, "missing"));
        fixture.publish(&session, CODE_BASE, false);
        assert_eq!(save(&session), Some(1));
        assert_eq!(fixture.load(&fixture.session()), (1, "loaded"));
    }

    #[test]
    fn pptc_save_merges_existing_entries_without_shrinking() {
        let fixture = JitFixture::new("pptc_merge");
        let (alpha, beta, gamma) = (CODE_BASE, CODE_BASE + 0x100, CODE_BASE + 0x200);

        // Session 1 saves {alpha (Tier-1), beta (Tier-0)}.
        let first = fixture.session();
        fixture.publish(&first, alpha, true);
        fixture.publish(&first, beta, false);
        assert_eq!(save(&first), Some(2));
        assert_eq!(save(&first), None, "nothing new to save");

        // Session 2 only compiles alpha (Tier-0) and new gamma (Tier-0) -- beta is absent.
        let second = fixture.session();
        fixture.publish(&second, alpha, false);
        fixture.publish(&second, gamma, false);
        assert_eq!(save(&second), Some(3), "merged PPTC must keep all three");

        let reloaded = fixture.session();
        assert_eq!(fixture.load_with_tier1(&reloaded), (3, 1, "loaded"));
        let alpha_loaded = reloaded.find((alpha, false)).expect("alpha preserved");
        assert!(
            alpha_loaded.high_cq(),
            "existing Tier-1 entry must not be downgraded to Tier-0"
        );
        assert!(reloaded.find((beta, false)).is_some(), "beta preserved");
        assert!(reloaded.find((gamma, false)).is_some(), "gamma added");

        // Tier-1 code for guest code that has changed since is no better than none.
        fixture.patch(alpha, movz_x0(1));
        let third = fixture.session();
        fixture.publish(&third, alpha, false);
        assert_eq!(save(&third), Some(3));
        let reloaded = fixture.session();
        assert_eq!(fixture.load_with_tier1(&reloaded), (3, 0, "loaded"));
        assert!(!reloaded.find((alpha, false)).expect("alpha").high_cq());
    }

    #[test]
    fn pptc_rejections_name_their_reason() {
        let mut fixture = JitFixture::new("pptc_reject");
        assert_eq!(fixture.load(&fixture.session()), (0, "missing"));

        let session = fixture.session();
        fixture.publish(&session, CODE_BASE, false);
        assert_eq!(save(&session), Some(1));
        let path = fixture.cache_path();
        let written = fixture.id;

        // The path depends on the image fingerprint, so point the store at the file.
        let load_as = |fixture: &JitFixture, id: super::PptcIdentity| {
            let tables = fixture.session();
            let other = super::PptcStore::new(path.clone(), id, store(&tables).image);
            let detail = match other.load(&fixture.translator, &tables) {
                Err(super::PptcReject::StaleFingerprint(stored)) => Some(stored),
                _ => None,
            };
            let (count, _tier1, reason) = other.load_and_report(&fixture.translator, &tables);
            assert_eq!(
                (count, detail),
                (0, Some(written)),
                "reports what is stored"
            );
            reason
        };
        let (image_fp, build_fp) = (written.image_fp, written.build_fp);
        let id = |image_fp, build_fp| super::PptcIdentity { image_fp, build_fp };
        assert_eq!(load_as(&fixture, id(image_fp, 1)), "stale-build");
        assert_eq!(load_as(&fixture, id(1, build_fp)), "stale-image");
        assert_eq!(load_as(&fixture, id(1, 1)), "stale-image-and-build");
        assert!(path.exists(), "still valid for the build that wrote it");

        // A save by a new build starts over instead of merging the old code.
        fixture.id.build_fp = 1;
        let session = fixture.session();
        fixture.publish(&session, CODE_BASE + 0x100, false);
        assert_eq!(save(&session), Some(1));
        assert_eq!(fixture.load(&fixture.session()), (1, "loaded"));

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[..8].copy_from_slice(b"RYUPPTC6");
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(fixture.load(&fixture.session()), (0, "stale-schema"));
        assert!(!path.exists(), "no build can use the old format again");
    }

    #[test]
    fn only_pptc_files_are_removed_as_legacy() {
        let fixture = JitFixture::new("pptc_legacy");
        std::fs::create_dir_all(&fixture.dir).unwrap();
        let base = fixture.dir.join("pptc.bin");
        std::fs::write(&base, b"something else").unwrap();
        super::remove_legacy_pptc(&base);
        assert!(base.exists());
        std::fs::write(&base, b"RYUPPTC4 and so on").unwrap();
        super::remove_legacy_pptc(&base);
        assert!(!base.exists());
    }

    /// Functions loaded from disk must know the guest code below their entry point,
    /// or a write there leaves the stale translation in place.
    #[test]
    fn cached_function_is_evicted_by_a_write_below_its_entry() {
        let fixture = JitFixture::new("pptc_span");
        let entry = CODE_BASE + 0x40;
        fixture.patch(entry - 8, movz_x0(1));
        fixture.patch(entry - 4, movz_x0(2));
        fixture.patch(entry, 0xB4FF_FFC1); // CBZ X1, entry - 8
        let session = fixture.session();
        fixture.publish(&session, entry, false);
        assert_eq!(save(&session), Some(1));

        let warm = fixture.session();
        assert_eq!(fixture.load(&warm), (1, "loaded"));
        let loaded = warm.find((entry, false)).expect("loaded");
        assert_eq!(loaded.guest_start(), entry - 8);
        assert_eq!(fast_entry(&warm, entry).unwrap().0, loaded.func() as usize);

        warm.invalidate(entry - 12, entry - 8);
        assert!(warm.find((entry, false)).is_some(), "unrelated write");
        warm.invalidate(entry - 8, entry - 4);
        assert!(warm.find((entry, false)).is_none());
        assert_eq!(fast_entry(&warm, entry), None);
    }

    #[test]
    fn cached_function_is_not_loaded_over_changed_guest_code() {
        let fixture = JitFixture::new("pptc_patched");
        let (patched, untouched) = (CODE_BASE, CODE_BASE + 0x100);
        let session = fixture.session();
        fixture.publish(&session, patched, false);
        fixture.publish(&session, untouched, false);
        assert_eq!(save(&session), Some(2));

        fixture.patch(patched, movz_x0(9));
        let warm = fixture.session();
        assert_eq!(fixture.load(&warm), (1, "loaded"));
        assert!(warm.find((patched, false)).is_none());
        assert!(warm.find((untouched, false)).is_some());
    }

    /// Code patched while it was being translated must not be cached under the hash
    /// of either version, whenever the invalidation arrives.
    #[test]
    fn function_patched_during_its_compile_is_not_cached() {
        let fixture = JitFixture::new("pptc_torn");
        fixture.patch(CODE_BASE, movz_x0(1));
        let session = fixture.session();
        assert!(
            fixture
                .compile(&session, CODE_BASE, false)
                .guest_hash
                .is_some()
        );

        let read = fixture.reader();
        let patching_read = |address: u64| {
            let word = read(address);
            fixture.patch(CODE_BASE, movz_x0(2));
            word
        };
        let image = Some(&store(&session).image);
        let key = (CODE_BASE, false);
        let torn =
            super::compile_guest_code(&fixture.translator, image, true, key, false, &patching_read)
                .expect("translate");
        assert_eq!(torn.guest_hash, None);
        assert!(session.publish(key, torn, 0).is_ok());
        assert_eq!(store(&session).unsaved_len(), 0);
    }

    #[test]
    fn code_compiled_before_its_invalidation_is_not_published() {
        let fixture = JitFixture::new("jit_epoch");
        let tables = fixture.session();
        let key = (CODE_BASE, false);
        for high_cq in [false, true] {
            let epoch_before = tables.epoch.load(Ordering::SeqCst);
            let compiled = fixture.compile(&tables, CODE_BASE, high_cq);
            tables.invalidate(CODE_BASE, CODE_BASE + 4);
            assert!(tables.publish(key, compiled, epoch_before).is_err());
            assert_eq!(tables.l2_len(), 0);
            assert_eq!(fast_entry(&tables, CODE_BASE), None);
            assert_eq!(store(&tables).unsaved_len(), 0);
        }
    }

    /// A guest that keeps generating code must not void every other compile.
    #[test]
    fn invalidating_other_code_does_not_discard_a_compile() {
        let fixture = JitFixture::new("jit_other");
        let tables = fixture.session();
        let elsewhere = CODE_BASE + 0x1000;
        let compiled = || fixture.compile(&tables, CODE_BASE, false);
        let key = (CODE_BASE, false);

        // Flushed line by line, as `IC IVAU` does: one range in the log.
        for line in 0..1000 {
            tables.invalidate(elsewhere + 64 * line, elsewhere + 64 * (line + 1));
        }
        assert!(tables.publish(key, compiled(), 0).is_ok());

        // More separate ranges than the log holds: assume the worst.
        let epoch_before = tables.epoch.load(Ordering::SeqCst);
        for _ in 0..=super::INVALIDATION_LOG_LEN {
            tables.invalidate(elsewhere, elsewhere + 4);
        }
        assert!(tables.publish(key, compiled(), epoch_before).is_err());
        let epoch_now = tables.epoch.load(Ordering::SeqCst);
        assert!(tables.publish(key, compiled(), epoch_now).is_ok());
    }

    /// Code outside the static image, such as an NRO's.
    const MODULE_BASE: u64 = 0x5000_0000;

    /// A function compiled from `[start, start + size)`, sharing the host code of
    /// `template`.
    fn module_function(
        template: &TranslatedFunction,
        start: u64,
        size: u64,
        high_cq: bool,
    ) -> CompiledGuestCode {
        CompiledGuestCode {
            func: TranslatedFunction::with_code_span(
                template.func(),
                template.func_pointer(),
                4,
                start,
                size,
                high_cq,
            ),
            guest_hash: None,
        }
    }

    /// Publishes `count` 64-byte functions, each followed by a 64-byte gap.
    fn publish_module(tables: &JitTables, template: &TranslatedFunction, count: u64) {
        for index in 0..count {
            let pc = MODULE_BASE + index * 0x80;
            let epoch = tables.epoch.load(Ordering::SeqCst);
            let compiled = module_function(template, pc, 0x40, false);
            assert!(tables.publish((pc, false), compiled, epoch).is_ok());
        }
    }

    /// `IC IVAU` on memory that no function was compiled from neither searches
    /// the compiled functions nor makes any core drop its L1 cache.
    #[test]
    fn invalidating_uncompiled_code_touches_no_shard_or_l1_cache() {
        const FUNCTIONS: u64 = 8192;

        let fixture = JitFixture::new("invalidate_nothing");
        let session = fixture.session();
        let template = fixture.publish(&session, CODE_BASE, false);
        publish_module(&session, &template, FUNCTIONS);
        let functions = session.l2_len();
        let l1_epoch = session.l1_epoch.load(Ordering::SeqCst);
        let epoch = session.epoch.load(Ordering::SeqCst);

        let (done, finished) = std::sync::mpsc::channel();
        let shards: Vec<_> = session.l2.iter().map(|shard| shard.write()).collect();
        let session_copy = session.clone();
        let worker = std::thread::spawn(move || {
            for line in 0..FUNCTIONS {
                // A heap far away, and the gaps within the functions' own pages.
                session_copy.invalidate(0x9000_0000 + line * 0x40, 0x9000_0040 + line * 0x40);
                let gap = MODULE_BASE + line * 0x80 + 0x40;
                session_copy.invalidate(gap, gap + 0x40);
            }
            done.send(()).unwrap();
        });
        let result = finished.recv_timeout(Duration::from_secs(30));
        drop(shards);
        worker.join().unwrap();

        assert_eq!(result, Ok(()), "an invalidation waited for a shard");
        assert_eq!(session.l2_len(), functions);
        assert_eq!(session.l1_epoch.load(Ordering::SeqCst), l1_epoch);
        // Compiles in flight still learn of every one of them.
        assert_eq!(session.epoch.load(Ordering::SeqCst), epoch + 2 * FUNCTIONS);
    }

    /// An invalidation evicts exactly the functions with code in its range,
    /// wherever in the function that is, and forgets them in every page.
    #[test]
    fn invalidating_compiled_code_evicts_exactly_what_overlaps() {
        let fixture = JitFixture::new("invalidate_overlap");
        let session = fixture.session();
        let template = fixture.publish(&session, CODE_BASE, false);
        publish_module(&session, &template, 4096);
        // Entered in its first page, with code in that, the two after it and
        // (through a backward branch) the one before it.
        let (start, entry) = (MODULE_BASE + 0x10_0FC0, MODULE_BASE + 0x10_1000);
        let publish_long = || {
            let epoch = session.epoch.load(Ordering::SeqCst);
            let compiled = module_function(&template, start, 0x2080, false);
            assert!(session.publish((entry, false), compiled, epoch).is_ok());
        };
        let pages = || session.code.lock().unwrap().pages.len();
        let found = |pc: u64| session.find((pc, false)).is_some();
        let (pages_before, functions) = (pages(), session.l2_len());

        for line in [start, start + 0x40, start + 0x1040, start + 0x2040] {
            publish_long();
            assert_eq!(pages(), pages_before + 4);
            let l1_epoch = session.l1_epoch.load(Ordering::SeqCst);
            session.invalidate(start - 0x40, start);
            session.invalidate(start + 0x2080, start + 0x20C0);
            assert!(found(entry), "only its neighbours changed");
            assert_eq!(session.l1_epoch.load(Ordering::SeqCst), l1_epoch);

            session.invalidate(line, line + 0x40);
            assert!(!found(entry), "line {line:#x}");
            assert_eq!(session.l2_len(), functions);
            assert_eq!(pages(), pages_before);
            assert_eq!(session.l1_epoch.load(Ordering::SeqCst), l1_epoch + 1);
        }

        // Functions 31 to 33, across a page boundary and only partly covered.
        let range = (MODULE_BASE + 31 * 0x80 + 0x3C, MODULE_BASE + 33 * 0x80 + 4);
        session.invalidate(range.0, range.1);
        for index in 0..4096 {
            let evicted = (31..=33).contains(&index);
            assert_eq!(found(MODULE_BASE + index * 0x80), !evicted, "{index}");
        }

        // A range far larger than the map, such as an unmapped module's.
        session.invalidate(MODULE_BASE, u64::MAX);
        assert_eq!(session.l2_len(), 1);
        assert_eq!(pages(), 1);
        session.invalidate(0, u64::MAX);
        assert_eq!(session.l2_len(), 0);
        assert_eq!(pages(), 0);
        assert_eq!(fast_entry(&session, CODE_BASE), None);
    }

    /// Functions outside the static image (NROs) or in Thumb code, which the fast
    /// table does not cover, are promoted once hot like all others.
    #[test]
    fn code_outside_the_image_is_promoted_once_hot() {
        use super::{Tier1Pop, Tier1Queue, find_l2_to_run};

        let fixture = JitFixture::new("promote_module");
        let session = fixture.session();
        let template = fixture.publish(&session, CODE_BASE, false);
        let promote_hits = session.tier1_pacing.promote_hits();
        let wait = Duration::from_millis(1);
        for key in [(MODULE_BASE, false), (CODE_BASE + 0x100, true)] {
            assert!(session.fast_hits(key).is_none());
            let queue = Tier1Queue::new();
            let live_hits = |key| session.current_tier0_hits(key);
            let publish = |high_cq| {
                let epoch = session.epoch.load(Ordering::SeqCst);
                let compiled = module_function(&template, key.0, 0x40, high_cq);
                assert!(session.publish(key, compiled, epoch).is_ok());
            };

            assert!(find_l2_to_run(&session, &queue, key).is_none());
            publish(false);
            for _ in 1..promote_hits {
                assert!(find_l2_to_run(&session, &queue, key).is_some());
            }
            assert!(matches!(
                queue.pop_timeout_ranked(wait, live_hits),
                Tier1Pop::Timeout
            ));
            assert!(find_l2_to_run(&session, &queue, key).is_some());
            assert_eq!(u32::from(session.current_tier0_hits(key)), promote_hits);
            // It asks only once, however often it runs before its promotion.
            for _ in 0..1000 {
                let _ = find_l2_to_run(&session, &queue, key);
            }
            assert!(matches!(
                queue.pop_timeout_ranked(wait, live_hits),
                Tier1Pop::Item(item) if item == key
            ));
            assert!(matches!(
                queue.pop_timeout_ranked(wait, live_hits),
                Tier1Pop::Timeout
            ));

            publish(true);
            let promoted = find_l2_to_run(&session, &queue, key).expect("published");
            assert!(promoted.high_cq());

            // Code loaded there later starts over.
            session.invalidate(key.0, key.0 + 4);
            publish(false);
            assert!(find_l2_to_run(&session, &queue, key).is_some());
            assert_eq!(session.current_tier0_hits(key), 1);
        }
    }

    #[test]
    fn tier0_compile_starts_over_when_guest_code_changes() {
        let fixture = JitFixture::new("jit_tier0_retry");
        let tables = fixture.session();
        let key = (CODE_BASE, false);
        let mut attempts = 0;
        let func = super::publish_tier0(&tables, key, || {
            let compiled = fixture.compile(&tables, CODE_BASE, false);
            attempts += 1;
            if attempts == 1 {
                fixture.patch(CODE_BASE, movz_x0(7));
                tables.invalidate(CODE_BASE, CODE_BASE + 4);
            }
            Some(compiled)
        })
        .expect("compiled");
        assert_eq!(attempts, 2);
        assert_eq!(func.guest_size(), 8, "MOVZ and RET: the new code");
        assert!(Arc::ptr_eq(&func, &tables.find(key).expect("published")));

        // Endless patching: the thread still gets code to run, but nobody else does.
        let other = (CODE_BASE + 0x100, false);
        let mut attempts = 0;
        let func = super::publish_tier0(&tables, other, || {
            attempts += 1;
            let compiled = fixture.compile(&tables, other.0, false);
            tables.invalidate(other.0, other.0 + 4);
            Some(compiled)
        });
        assert!(func.is_some());
        assert_eq!(attempts, super::TIER0_PUBLISH_ATTEMPTS);
        assert!(tables.find(other).is_none());
        assert_eq!(fast_entry(&tables, other.0), None);
    }

    #[test]
    fn late_tier0_code_does_not_replace_tier1_code() {
        let fixture = JitFixture::new("jit_tiers");
        let tables = fixture.session();
        let optimized = fixture.publish(&tables, CODE_BASE, true);
        let late = fixture.publish(&tables, CODE_BASE, false);
        assert!(Arc::ptr_eq(&late, &optimized));
        let expected = Some((optimized.func() as usize, true));
        assert_eq!(fast_entry(&tables, CODE_BASE), expected);
    }

    #[test]
    fn pptc_checkpoint_waits_for_both_time_and_new_functions() {
        let default = super::PptcCheckpointPolicy::DEFAULT;
        let second = Duration::from_secs(1);
        assert!(default.is_due(45 * second, 512));
        assert!(default.is_due(500 * second, 100_000));
        assert!(!default.is_due(44 * second, 100_000));
        assert!(!default.is_due(500 * second, 511));

        let warm = super::PptcCheckpointPolicy::WARM;
        assert!(warm.is_due(120 * second, 2048));
        assert!(warm.is_due(500 * second, 100_000));
        assert!(!warm.is_due(119 * second, 100_000));
        assert!(!warm.is_due(500 * second, 2047));
    }

    /// Consecutive no-op yields back off per tier:
    /// - `ExtremeOversubscribed` (`host_threads < guest_cores`): `1..=7` yield,
    ///   `8` sleeps `50 us` and resets to `0` (avoiding 100-250 us barrier stalls
    ///   on 4C/4T while yielding every call to GPU/render threads).
    /// - `SeverelyOversubscribed` (`host_threads == guest_cores`): `1..=3` yield,
    ///   `4..=15` sleep `50 us`, `>= 16` clamp at `100 us`.
    /// - `TightlyMatched` and `Roomy`: `1..=8` spin, `9..=48` yield, `>= 49` clamp
    ///   at `50 us`.
    #[test]
    fn noop_yield_streak_escalates_monotonically_and_clamps() {
        use super::{
            HostContentionTier, NOOP_YIELD_EXTREME_YIELD_END, NOOP_YIELD_SEVERE_SHORT_SLEEP_END,
            NOOP_YIELD_SEVERE_YIELD_END, NOOP_YIELD_SLEEP, NOOP_YIELD_SLEEP_LONG,
            NOOP_YIELD_SPIN_END, NOOP_YIELD_YIELD_END, NoopYieldAction, ThreadActivityState,
            advance_noop_yield_streak,
        };

        let extreme = ThreadActivityState::new(0, true);
        for cycle in 0..3 {
            for step in 1..=NOOP_YIELD_EXTREME_YIELD_END {
                assert_eq!(
                    advance_noop_yield_streak(&extreme, HostContentionTier::ExtremeOversubscribed),
                    NoopYieldAction::Yield,
                    "extreme cycle {cycle} yield {step} must yield immediately"
                );
            }
            assert_eq!(
                advance_noop_yield_streak(&extreme, HostContentionTier::ExtremeOversubscribed),
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP),
                "extreme cycle {cycle} step 8 must sleep 50 us and reset"
            );
            assert_eq!(extreme.noop_yields.load(Ordering::Relaxed), 0);
        }

        let severe = ThreadActivityState::new(0, true);
        for step in 1..=NOOP_YIELD_SEVERE_YIELD_END {
            assert_eq!(
                advance_noop_yield_streak(&severe, HostContentionTier::SeverelyOversubscribed),
                NoopYieldAction::Yield,
                "severe yield {step} must yield immediately"
            );
        }
        for step in (NOOP_YIELD_SEVERE_YIELD_END + 1)..=NOOP_YIELD_SEVERE_SHORT_SLEEP_END {
            assert_eq!(
                advance_noop_yield_streak(&severe, HostContentionTier::SeverelyOversubscribed),
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP),
                "severe yield {step} must sleep 50 us"
            );
        }
        for extra in 0..8 {
            assert_eq!(
                advance_noop_yield_streak(&severe, HostContentionTier::SeverelyOversubscribed),
                NoopYieldAction::Sleep(NOOP_YIELD_SLEEP_LONG),
                "severe sustained yield +{extra} must clamp at 100 us sleep without sawtooth reset"
            );
            assert_eq!(
                severe.noop_yields.load(Ordering::Relaxed),
                NOOP_YIELD_SEVERE_SHORT_SLEEP_END + 1
            );
        }

        for tier in [
            HostContentionTier::TightlyMatched,
            HostContentionTier::Roomy,
        ] {
            let activity = ThreadActivityState::new(0, true);
            for step in 1..=NOOP_YIELD_SPIN_END {
                assert_eq!(
                    advance_noop_yield_streak(&activity, tier),
                    NoopYieldAction::Spin,
                    "yield {step} on {tier:?} must stay in spin phase"
                );
            }
            for step in (NOOP_YIELD_SPIN_END + 1)..=NOOP_YIELD_YIELD_END {
                assert_eq!(
                    advance_noop_yield_streak(&activity, tier),
                    NoopYieldAction::Yield,
                    "yield {step} on {tier:?} must stay in yield phase"
                );
            }
            for extra in 0..8 {
                assert_eq!(
                    advance_noop_yield_streak(&activity, tier),
                    NoopYieldAction::Sleep(NOOP_YIELD_SLEEP),
                    "sustained yield +{extra} on {tier:?} must clamp at 50 us sleep"
                );
                assert_eq!(
                    activity.noop_yields.load(Ordering::Relaxed),
                    NOOP_YIELD_YIELD_END + 1
                );
            }
        }
    }

    /// Guest threads need the L2 lock to run new code, and a save takes seconds.
    #[test]
    fn pptc_save_does_not_take_the_jit_table_lock() {
        let fixture = JitFixture::new("pptc_lock");
        let session = fixture.session();
        fixture.publish(&session, CODE_BASE, false);
        let (done, saved) = std::sync::mpsc::channel();
        let code = session.code.lock().unwrap();
        let l2 = session.l2[super::jit_l2_shard_index(CODE_BASE)].write();
        let session_copy = session.clone();
        let worker = std::thread::spawn(move || done.send(save(&session_copy)).unwrap());
        let count = saved.recv_timeout(Duration::from_secs(30));
        drop(l2);
        drop(code);
        worker.join().unwrap();
        assert_eq!(count, Ok(Some(1)));
    }

    #[test]
    fn abandoned_pptc_save_keeps_the_old_file_and_the_new_functions() {
        let fixture = JitFixture::new("pptc_abort");
        let session = fixture.session();
        fixture.publish(&session, CODE_BASE, false);
        assert_eq!(save(&session), Some(1));
        let before = std::fs::read(fixture.cache_path()).unwrap();

        fixture.publish(&session, CODE_BASE + 0x100, false);
        let error = store(&session).save(&|| true).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(std::fs::read(fixture.cache_path()).unwrap(), before);
        assert_eq!(
            std::fs::read_dir(&fixture.dir).unwrap().count(),
            1,
            "no temp file"
        );
        assert_eq!(store(&session).unsaved_len(), 1);

        assert_eq!(save(&session), Some(2));
        assert_eq!(fixture.load(&fixture.session()), (2, "loaded"));
    }

    /// The point of a checkpoint: the functions are on disk without a clean exit.
    #[test]
    fn pptc_is_checkpointed_while_running() {
        let fixture = JitFixture::new("pptc_checkpoint");
        let session = fixture.session();
        let checkpointer = super::PptcCheckpointer::spawn(
            Arc::clone(session.pptc.as_ref().unwrap()),
            Arc::clone(&fixture.translator),
            Arc::new(AtomicBool::new(false)),
            super::PptcCheckpointPolicy {
                poll: Duration::from_millis(2),
                interval: Duration::from_millis(5),
                min_functions: 2,
            },
        )
        .expect("checkpoint thread");
        fixture.publish(&session, CODE_BASE, false);
        std::thread::sleep(Duration::from_millis(50));
        let journal = store(&session).journal_path();
        assert!(!journal.exists(), "too few new functions");

        fixture.publish(&session, CODE_BASE + 0x100, true);
        let checkpoints = || store(&session).checkpoints.load(Ordering::SeqCst);
        wait_until("a checkpoint", || checkpoints() == 1);
        assert_eq!(fixture.load(&fixture.session()), (2, "loaded"));
        checkpointer.finish();
        assert_eq!(checkpoints(), 1);
        assert_eq!(save(&session), Some(2), "moved to the cache file");
        assert!(!journal.exists());
        assert_eq!(fixture.load(&fixture.session()), (2, "loaded"));
        assert_eq!(save(&session), None, "nothing left to save");
    }

    /// A checkpoint must cost as much as what is new, not as much as the cache.
    #[test]
    fn pptc_checkpoints_leave_the_cache_file_alone() {
        let fixture = JitFixture::new("pptc_journal");
        let [alpha, beta, gamma, delta] = [0, 0x100, 0x200, 0x300].map(|at| CODE_BASE + at);
        let checkpoint = |tables: &JitTables| {
            let written = store(tables).checkpoint(&|| false);
            written.expect("checkpoint")
        };
        let first = fixture.session();
        fixture.publish(&first, alpha, true);
        fixture.publish(&first, beta, false);
        assert_eq!(save(&first), Some(2));
        let cached = std::fs::read(fixture.cache_path()).unwrap();

        // Only the journal grows, over several checkpoints.
        let second = fixture.session();
        assert_eq!(checkpoint(&second), None, "nothing new");
        fixture.publish(&second, gamma, false);
        assert_eq!(checkpoint(&second), Some(1));
        fixture.publish(&second, alpha, false);
        fixture.publish(&second, beta, true);
        assert_eq!(checkpoint(&second), Some(3));
        assert_eq!(std::fs::read(fixture.cache_path()).unwrap(), cached);

        // The session crashes. The next one gets the best of both files.
        let third = fixture.session();
        assert_eq!(fixture.load_with_tier1(&third), (3, 2, "loaded"));
        let tier1 = |tables: &JitTables, pc| tables.find((pc, false)).unwrap().high_cq();
        assert!(tier1(&third, alpha), "not downgraded by the journal");
        assert!(tier1(&third, beta), "upgraded by the journal");

        // Its exit save moves everything over, the crashed session's functions too.
        fixture.publish(&third, delta, false);
        assert_eq!(save(&third), Some(4));
        assert_eq!(std::fs::read_dir(&fixture.dir).unwrap().count(), 1);
        assert_eq!(
            fixture.load_with_tier1(&fixture.session()),
            (4, 2, "loaded")
        );
    }

    /// The journal of a crashed first session is all there is. One of another build
    /// or a damaged one is of no use, but must not get in the way either.
    #[test]
    fn pptc_journal_is_used_only_if_it_is_valid() {
        let mut fixture = JitFixture::new("pptc_journal_valid");
        let session = fixture.session();
        fixture.publish(&session, CODE_BASE, true);
        let written = store(&session).checkpoint(&|| false).unwrap();
        assert_eq!(written, Some(1));
        assert!(!fixture.cache_path().exists());
        assert_eq!(
            fixture.load_with_tier1(&fixture.session()),
            (1, 1, "loaded")
        );
        assert_eq!(save(&fixture.session()), Some(1), "without new functions");
        assert!(fixture.cache_path().exists());

        let journal = store(&session).journal_path();
        std::fs::write(&journal, b"RYUPPTC7 but damaged").unwrap();
        assert_eq!(fixture.load(&fixture.session()), (1, "loaded"));
        assert_eq!(save(&fixture.session()), Some(1));
        assert!(!journal.exists());

        fixture.publish(&session, CODE_BASE + 0x100, false);
        store(&session).checkpoint(&|| false).unwrap();
        fixture.id.build_fp = 1;
        assert_eq!(fixture.load(&fixture.session()), (0, "stale-build"));
    }

    fn wait_until(what: &str, condition: impl Fn() -> bool) {
        let start = Instant::now();
        while !condition() {
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "waiting for {what}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Real Tier-1 workers upgrade a function in both tables, record it for the
    /// cache, and run below the priority of guest threads.
    #[test]
    fn tier1_workers_publish_at_low_priority() {
        let fixture = JitFixture::new("jit_tier1");
        let tables = fixture.session();
        fixture.publish(&tables, CODE_BASE, false);
        let stop = Arc::new(AtomicBool::new(false));
        let queue = Arc::new(super::Tier1Queue::new());
        let workers = super::spawn_tier1_workers(
            &fixture.translator,
            &tables,
            &stop,
            true,
            &fixture.reader(),
            &queue,
        );
        assert!(queue.try_push(512, (CODE_BASE, false)));
        wait_until("the Tier-1 upgrade", || {
            tables.find((CODE_BASE, false)).unwrap().high_cq()
        });
        assert!(fast_entry(&tables, CODE_BASE).unwrap().1);
        assert_eq!(store(&tables).unsaved_len(), 1, "one entry per function");

        // Other tests have workers as well, which may just be starting up.
        #[cfg(target_os = "linux")]
        wait_until("every Tier-1 worker to lower its priority", || {
            let sched = thread_sched_info("JIT.Tier1.");
            sched.len() >= workers.len()
                && sched
                    .iter()
                    .all(|&(policy, nice)| policy == 5 || nice >= 10)
        });
        queue.close();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    /// `(policy, nice)` pairs of this process's threads whose name starts with `prefix`.
    #[cfg(target_os = "linux")]
    fn thread_sched_info(prefix: &str) -> Vec<(u32, i32)> {
        let tasks = std::fs::read_dir("/proc/self/task").unwrap();
        tasks
            .filter_map(|task| {
                // `tid (name) state ppid ..`: state is field 3, nice is field 19
                // (index 16), and scheduling policy is field 41 (index 38;
                // `SCHED_IDLE == 5`).
                let stat = std::fs::read_to_string(task.ok()?.path().join("stat")).ok()?;
                let (head, fields) = stat.rsplit_once(") ")?;
                let (_, name) = head.split_once('(')?;
                if !name.starts_with(prefix) {
                    return None;
                }
                let parts: Vec<&str> = fields.split(' ').collect();
                let nice = parts.get(16)?.parse().ok()?;
                let policy = parts.get(38)?.parse().ok()?;
                Some((policy, nice))
            })
            .collect()
    }

    #[test]
    fn code_patched_before_the_run_is_remembered_for_invalidation() {
        let nso = Nso::read(&build_nso(&[RET])).expect("nso");
        let exec = SysmoduleExecutor::load(&ProgramImage::from_nso(&nso, 0));
        exec.jit_invalidator_handle()(0x1000, 0x1004);
        let slot = exec.external_jit_invalidator.lock().unwrap();
        let remembered =
            matches!(&*slot, super::JitInvalidatorSlot::Pending(r) if *r == [(0x1000, 0x1004)]);
        drop(slot);
        assert!(remembered);
    }

    /// A cheat that patches guest code before the run starts must take effect even
    /// if the unpatched code is in the cache, and must not outlive the cheat there.
    #[test]
    fn warm_run_executes_the_guest_code_in_memory() {
        // MOVZ X0, #imm ; SVC #0x07 (ExitProcess(X0)) ; RET
        const CODE: [u32; 3] = [0xD280_00E0, 0xD400_00E1, 0xD65F_03C0];
        let dir = std::env::temp_dir().join(format!("ryujinx_pptc_warm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let run = |patch: Option<u32>| {
            let mut exec = SysmoduleExecutor::load(&image);
            exec.set_pptc_cache_path(Some(dir.join("pptc.bin")));
            if let Some(word) = patch {
                let (pid, entry) = (exec.pid, exec.entry());
                let permission = KMemoryPermission::READ_AND_WRITE;
                exec.kernel
                    .set_process_memory_permission(pid, entry, PAGE_SIZE, permission)
                    .expect("make the code writable");
                exec.space_mut().write_u32(entry, word);
            }
            exec.run_threaded(ServerManager::new()).0
        };
        let results = [None, None, Some(0xD280_0120), None].map(run);
        let files = std::fs::read_dir(&dir).unwrap().count();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(files, 1, "one cache file and no temp file");
        assert_eq!(results, [7, 7, 9, 7].map(ExitReason::ProcessExited));
    }

    #[test]
    fn pptc_tier1_warm_threshold_classifies_real_and_sparse_caches() {
        assert!(!super::pptc_is_warm(0, 0));
        assert!(!super::pptc_is_warm(60_000, 500));
        assert!(!super::pptc_is_warm(60_000, 2_000));
        assert!(!super::pptc_is_warm(20_481, 2_048));
        assert!(!super::pptc_is_warm(100_000, 4_095));

        assert!(super::pptc_is_warm(20_480, 2_048));
        assert!(super::pptc_is_warm(100_000, 4_096));
        // Real warm caches previously misclassified at the 25% threshold:
        assert!(super::pptc_is_warm(140_501, 32_022)); // s1_botw (22.8%)
        assert!(super::pptc_is_warm(236_773, 35_677)); // s1_totk (15.1%)
        assert!(super::pptc_is_warm(104_992, 22_581)); // s2_hw   (21.5%)
    }

    /// Epoch-decayed `FastJitTable::hits`: cold calls trickling across epochs
    /// never accumulate to promotion, whereas a hot burst in a single epoch
    /// promotes and `mark_queued` pins the slot for that epoch.
    #[test]
    fn tier0_hits_decay_across_epochs_and_pin_once_queued() {
        use super::{TIER1_CONSTRAINED_PROMOTE_HITS, tier1_request_due};

        let table = super::FastJitTable::new(0x0800_0000, 0x0801_0000).expect("alloc fast table");
        let cold_pc = 0x0800_0040u64;
        let hot_pc = 0x0800_0080u64;

        // 64 calls per 5 s epoch across all 8 wrapping epochs = 512 total
        // calls, yet never >= 256 within a single epoch -> never promoted.
        for epoch in 0..8u16 {
            for step in 1..=64u32 {
                let count = hits(&table, cold_pc).record(epoch);
                assert_eq!(count, step);
                assert!(!tier1_request_due(count, TIER1_CONSTRAINED_PROMOTE_HITS));
            }
        }

        // A hot burst reaching TIER1_CONSTRAINED_PROMOTE_HITS calls within one
        // epoch triggers promotion.
        let mut promoted_at = None;
        for _ in 0..TIER1_CONSTRAINED_PROMOTE_HITS {
            let count = hits(&table, hot_pc).record(3);
            if tier1_request_due(count, TIER1_CONSTRAINED_PROMOTE_HITS) {
                promoted_at = Some(count);
            }
        }
        assert_eq!(promoted_at, Some(TIER1_CONSTRAINED_PROMOTE_HITS));

        // Pinning the slot prevents repeated `tier1_queued` locks in epoch 3
        // while keeping live hit counting active for priority re-ranking.
        hits(&table, hot_pc).mark_queued(3);
        for _ in 0..128 {
            let count = hits(&table, hot_pc).record(3);
            assert_eq!(count, 4095);
            assert!(!tier1_request_due(count, TIER1_CONSTRAINED_PROMOTE_HITS));
        }
        assert_eq!(
            hits(&table, hot_pc).current(3),
            u16::try_from(TIER1_CONSTRAINED_PROMOTE_HITS + 128).unwrap()
        );

        // Advancing to the next epoch resets the counter cleanly to 1.
        assert_eq!(hits(&table, hot_pc).record(4), 1);
    }

    /// Cold starts and roomy hosts (`> 8` threads) remain unbudgeted, whereas
    /// warm constrained hosts pace against an initial burst plus continuous
    /// refill instead of retiring permanently.
    #[test]
    fn tier1_warm_constrained_budget_leaves_cold_start_and_roomy_unbudgeted() {
        use super::{
            TIER1_COLD_PROMOTE_HITS, TIER1_CONSTRAINED_COLD_PROMOTE_HITS,
            TIER1_CONSTRAINED_PROMOTE_HITS, TIER1_HIT_EPOCH_NS, TIER1_WARM_CONSTRAINED_BUDGET_NS,
            TIER1_WARM_CONSTRAINED_REFILL_DIV, Tier1Pacing,
        };

        assert_eq!(TIER1_HIT_EPOCH_NS, 5_000_000_000);
        assert_eq!(TIER1_CONSTRAINED_PROMOTE_HITS, 256);
        assert_eq!(TIER1_CONSTRAINED_COLD_PROMOTE_HITS, 128);
        assert_eq!(TIER1_COLD_PROMOTE_HITS, 32);

        // Cold start on constrained host never counts against warm budget.
        let cold = Tier1Pacing::new(6, true);
        cold.record_compile_ns(TIER1_WARM_CONSTRAINED_BUDGET_NS * 4);
        assert!(!cold.warm_budget_exhausted_at(0));
        assert_eq!(cold.warm_compile_ns.load(Ordering::Relaxed), 0);

        // Transitioning out of cold start starts with a fresh initial burst,
        // pauses when saturated at t=0, and refills as wall time elapses.
        cold.set_cold_start(false);
        assert!(!cold.warm_budget_exhausted_at(0));
        cold.record_compile_ns(TIER1_WARM_CONSTRAINED_BUDGET_NS - 1);
        assert!(!cold.warm_budget_exhausted_at(0));
        cold.record_compile_ns(1);
        assert!(cold.warm_budget_exhausted_at(0));
        assert!(
            !cold.warm_budget_exhausted_at(TIER1_WARM_CONSTRAINED_REFILL_DIV * 1_000_000),
            "budget must refill continuously over time instead of stopping permanently"
        );

        // Warm constrained host pauses at the initial burst and refills smoothly.
        let warm = Tier1Pacing::new(8, false);
        assert!(!warm.warm_budget_exhausted_at(0));
        warm.record_compile_ns(TIER1_WARM_CONSTRAINED_BUDGET_NS / 2);
        assert!(!warm.warm_budget_exhausted_at(0));
        warm.record_compile_ns(TIER1_WARM_CONSTRAINED_BUDGET_NS / 2);
        assert!(warm.warm_budget_exhausted_at(0));
        assert!(!warm.warm_budget_exhausted_at(5_000_000_000));

        // Roomy warm host (> 8 threads) is never throttled by the constrained budget.
        let roomy = Tier1Pacing::new(12, false);
        roomy.record_compile_ns(TIER1_WARM_CONSTRAINED_BUDGET_NS * 10);
        assert!(!roomy.warm_budget_exhausted_at(0));
    }

    /// `Tier1Queue::pop_timeout_ranked` re-ranks tied queued PCs by live
    /// `FastJitTable` hit counts so a lower-address hot function pops ahead of
    /// a higher-address colder function.
    #[test]
    fn tier1_queue_reranks_by_live_fast_table_hits() {
        use super::{Tier1Pop, Tier1Queue};

        let table = super::FastJitTable::new(0x0800_0000, 0x0801_0000).expect("alloc fast table");
        let low_hot = 0x0800_0040u64;
        let high_cold = 0x0800_0800u64;
        let epoch = super::current_tier0_hit_epoch();

        // Both reach the same initial threshold and get marked queued.
        for _ in 0..256 {
            hits(&table, low_hot).record(epoch);
            hits(&table, high_cold).record(epoch);
        }
        hits(&table, low_hot).mark_queued(epoch);
        hits(&table, high_cold).mark_queued(epoch);

        let queue = Tier1Queue::new();
        assert!(queue.try_push(256, (high_cold, false)));
        assert!(queue.try_push(256, (low_hot, false)));

        // `low_hot` keeps accumulating calls while sitting in the queue.
        for _ in 0..500 {
            hits(&table, low_hot).record(epoch);
        }

        let live_hits = |(pc, _): (u64, bool)| hits(&table, pc).current(epoch);
        assert!(matches!(
            queue.pop_timeout_ranked(Duration::from_millis(1), live_hits),
            Tier1Pop::Item((pc, false)) if pc == low_hot
        ));
        assert!(matches!(
            queue.pop_timeout_ranked(Duration::from_millis(1), live_hits),
            Tier1Pop::Item((pc, false)) if pc == high_cold
        ));
    }

    /// `Tier1Queue` drains highest-hit-count PCs first, enforces its 4096-entry
    /// cap, and wakes sleeping/waiting workers immediately on `close()`.
    #[test]
    fn tier1_queue_orders_by_priority_enforces_cap_and_wakes_on_close() {
        use super::{TIER1_QUEUE_CAP, Tier1Pop, Tier1Queue};

        let queue = Arc::new(Tier1Queue::new());
        assert!(queue.try_push(100, (0x1000, false)));
        assert!(queue.try_push(900, (0x2000, false)));
        assert!(queue.try_push(512, (0x3000, false)));

        assert!(matches!(
            queue.pop_timeout(Duration::from_millis(1)),
            Tier1Pop::Item((0x2000, false))
        ));
        assert!(matches!(
            queue.pop_timeout(Duration::from_millis(1)),
            Tier1Pop::Item((0x3000, false))
        ));
        assert!(matches!(
            queue.pop_timeout(Duration::from_millis(1)),
            Tier1Pop::Item((0x1000, false))
        ));

        for i in 0..TIER1_QUEUE_CAP {
            assert!(queue.try_push(64, (0x1_0000 + (i as u64) * 4, false)));
        }
        assert!(
            !queue.try_push(4000, (0x9_0000, false)),
            "queue must reject pushes past cap"
        );
        for _ in 0..TIER1_QUEUE_CAP {
            assert!(matches!(
                queue.pop_timeout(Duration::from_millis(1)),
                Tier1Pop::Item(_)
            ));
        }

        let sleeper_q = Arc::clone(&queue);
        let started = Instant::now();
        let sleeper = std::thread::spawn(move || {
            sleeper_q.sleep_unless_closed(Duration::from_secs(10));
        });
        std::thread::sleep(Duration::from_millis(15));
        queue.close();
        sleeper.join().expect("sleeper woke on close");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "sleep_unless_closed must wake immediately on close"
        );
        assert!(matches!(
            queue.pop_timeout(Duration::from_millis(1)),
            Tier1Pop::Closed
        ));
    }

    /// Scheduler handoff invariants: 64-byte aligned `CoreSlot`, 4-tier
    /// contention spin/yield budgets, and safe `AtomicI32` JIT counter preemption
    /// (including lock-free `zero_jit_counter_lock_free`).
    #[test]
    fn core_slot_alignment_handoff_spins_and_counter_preemption() {
        use super::HostContentionTier;

        assert!(std::mem::align_of::<super::CoreSlot>() >= 64);
        assert_eq!(
            HostContentionTier::classify(4, 6),
            HostContentionTier::ExtremeOversubscribed
        );
        assert_eq!(
            HostContentionTier::classify(5, 6),
            HostContentionTier::ExtremeOversubscribed
        );
        assert_eq!(
            HostContentionTier::classify(6, 6),
            HostContentionTier::SeverelyOversubscribed
        );
        assert_eq!(
            HostContentionTier::classify(7, 6),
            HostContentionTier::TightlyMatched
        );
        assert_eq!(
            HostContentionTier::classify(8, 6),
            HostContentionTier::TightlyMatched
        );
        assert_eq!(
            HostContentionTier::classify(9, 6),
            HostContentionTier::Roomy
        );
        assert_eq!(
            HostContentionTier::classify(12, 6),
            HostContentionTier::Roomy
        );

        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.core_handoff_spins(),
            16
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.core_handoff_yields(),
            2
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.core_handoff_zero_owner_at_spin(),
            8
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.micro_spin_iters(),
            0
        );

        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.core_handoff_spins(),
            16
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.core_handoff_yields(),
            2
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.core_handoff_zero_owner_at_spin(),
            8
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.micro_spin_iters(),
            0
        );

        assert_eq!(HostContentionTier::TightlyMatched.core_handoff_spins(), 64);
        assert_eq!(HostContentionTier::TightlyMatched.core_handoff_yields(), 2);
        assert_eq!(
            HostContentionTier::TightlyMatched.core_handoff_zero_owner_at_spin(),
            16
        );
        assert_eq!(HostContentionTier::TightlyMatched.micro_spin_iters(), 16);

        assert_eq!(HostContentionTier::Roomy.core_handoff_spins(), 256);
        assert_eq!(HostContentionTier::Roomy.core_handoff_yields(), 2);
        assert_eq!(
            HostContentionTier::Roomy.core_handoff_zero_owner_at_spin(),
            32
        );
        assert_eq!(HostContentionTier::Roomy.micro_spin_iters(), 64);

        let ctx = NativeContext::new();
        ctx.set_counter(16_000);
        let activity = super::ThreadActivityState::new(0, true);
        activity.attach_counter_ptr(ctx.counter_ptr());
        activity.zero_jit_counter();
        assert_eq!(ctx.get_counter(), 0);

        ctx.set_counter(8_000);
        activity.zero_jit_counter_lock_free();
        assert_eq!(ctx.get_counter(), 0);

        ctx.set_counter(500);
        activity.detach_counter_ptr();
        activity.zero_jit_counter();
        activity.zero_jit_counter_lock_free();
        assert_eq!(ctx.get_counter(), 500, "detached pointer must be a no-op");

        // Verify all 16 L2 shards are reachable across 16-byte-aligned PCs.
        let shards: std::collections::HashSet<usize> = (0..16u64)
            .map(|i| super::jit_l2_shard_index(CODE_BASE + i * 16))
            .collect();
        assert_eq!(shards.len(), super::JIT_L2_SHARDS);
    }

    /// Cache-line-padded `AlignedCoreNotify` and `park_state` unpark gate
    /// skipping running/spinning threads while queuing parked threads.
    #[test]
    fn sched_notify_alignment_and_park_state_unpark_gate() {
        use super::{
            NO_SELECTED_TID, PARK_PARKED, PARK_RUNNING, PARK_SPINNING, SCHED_FLAG_NOT_SELECTED,
            SchedNotify, ThreadActivityState, reconcile_schedule_locked,
        };

        assert!(std::mem::align_of::<super::AlignedCoreNotify>() >= 64);

        let mut kernel = ryujinx_kernel::kernel::KernelContext::new(4);
        let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX;
        let pid = kernel.create_process(1, "park_gate", caps).unwrap();
        let tid = kernel.create_thread(pid, "worker", 0x1000, 0, 0x8000, 44, 0);
        let act = Arc::new(ThreadActivityState::new(0, true));
        let _ = act.host_thread.set(std::thread::current());
        kernel.attach_thread_host_data(
            tid,
            Arc::clone(&act) as Arc<dyn std::any::Any + Send + Sync>,
        );
        let notify = SchedNotify::new();

        for state in [PARK_RUNNING, PARK_SPINNING, PARK_PARKED] {
            act.park_state.store(state, Ordering::SeqCst);
            act.sched_flags
                .store(SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
            notify.cores[0]
                .selected
                .store(NO_SELECTED_TID, Ordering::SeqCst);
            kernel.start_thread(tid);
            let unparks = reconcile_schedule_locked(&mut kernel, &notify);
            let expected = usize::from(state == PARK_PARKED);
            assert_eq!(
                unparks.len, expected,
                "unexpected unparks for state {state}"
            );
            kernel.sleep_thread_timed(tid);
            let _ = reconcile_schedule_locked(&mut kernel, &notify);
        }
    }

    /// Concurrent Dekker micro-spin + `park_state` handshake stress test:
    /// verifies zero lost wakeups across 500 concurrent park/wake rounds.
    #[test]
    fn dekker_micro_spin_park_unpark_never_loses_wakeup() {
        use super::{
            NO_SELECTED_TID, PARK_PARKED, PARK_RUNNING, PARK_SPINNING, PendingUnparks,
            SCHED_FLAG_NOT_SELECTED, SchedNotify, ThreadActivityState,
        };

        const ROUNDS: u32 = 500;
        const TID: u32 = 1;
        let stress_notify = SchedNotify::new();
        let sleeper_act = Arc::new(ThreadActivityState::new(0, true));
        stress_notify.insert_activity(TID, Arc::clone(&sleeper_act));
        let round_ready = Arc::new(AtomicU32::new(0));
        let round_done = Arc::new(AtomicU32::new(0));

        let w_notify = stress_notify.clone();
        let w_act = Arc::clone(&sleeper_act);
        let w_ready = Arc::clone(&round_ready);
        let w_done = Arc::clone(&round_done);
        let sleeper = std::thread::spawn(move || {
            let _ = w_act.host_thread.set(std::thread::current());
            w_ready.store(1, Ordering::Release);
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r + 1 {
                    std::hint::spin_loop();
                }
                loop {
                    w_act.park_state.store(PARK_SPINNING, Ordering::Relaxed);
                    let mut woke = false;
                    for _ in 0..super::MICRO_SPIN_ITERS_TIGHT {
                        if w_act.sched_flags.load(Ordering::Acquire) == 0
                            && w_notify.selected_core_of(TID).is_some()
                        {
                            woke = true;
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if woke {
                        w_act.park_state.store(PARK_RUNNING, Ordering::Relaxed);
                        break;
                    }
                    w_act.park_state.store(PARK_PARKED, Ordering::SeqCst);
                    if w_act.sched_flags.load(Ordering::SeqCst) == 0
                        && w_notify.selected_core_of_seqcst(TID).is_some()
                    {
                        w_act.park_state.store(PARK_RUNNING, Ordering::Release);
                        break;
                    }
                    std::thread::park();
                    w_act.park_state.store(PARK_RUNNING, Ordering::Release);
                    if w_act.sched_flags.load(Ordering::Acquire) == 0
                        && w_notify.selected_core_of(TID).is_some()
                    {
                        break;
                    }
                }
                w_done.store(r, Ordering::Release);
            }
        });

        while round_ready.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        for r in 1..=ROUNDS {
            stress_notify.cores[0]
                .selected
                .store(NO_SELECTED_TID, Ordering::SeqCst);
            sleeper_act
                .sched_flags
                .store(SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
            round_ready.store(r + 1, Ordering::Release);
            if r % 3 == 0 {
                std::thread::yield_now();
            }
            stress_notify.cores[0]
                .selected
                .store(TID, Ordering::Release);
            sleeper_act
                .sched_flags
                .fetch_and(!SCHED_FLAG_NOT_SELECTED, Ordering::AcqRel);
            std::sync::atomic::fence(Ordering::SeqCst);
            let mut unparks = PendingUnparks::empty();
            if sleeper_act.park_state.load(Ordering::Acquire) == PARK_PARKED {
                unparks.push(TID);
            }
            unparks.finish(&stress_notify);
            while round_done.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
        }
        sleeper.join().expect("Dekker stress sleeper finished");
    }

    /// `release_held_core` returns the released core so `PendingUnparks::clear_core_notify`
    /// suppresses duplicate `CoreSlot::notify_all()` calls, and `is_finite_timeout`
    /// excludes non-positive and sentinel-infinite (`>= 2^60` ns) timeouts.
    #[test]
    fn release_held_core_dedups_core_notify_and_filters_sentinel_timeouts() {
        use super::{
            PendingUnparks, SENTINEL_INFINITE_TIMEOUT_NS, SchedNotify, ThreadActivityState,
            is_finite_timeout, release_held_core,
        };

        let notify = SchedNotify::new();
        let act = ThreadActivityState::new(0, true);
        assert!(notify.core_slots[2].try_acquire(7));
        act.held_core.store(2, Ordering::Release);

        let mut unparks = PendingUnparks::empty();
        unparks.core_notify_mask = (1u8 << 1) | (1u8 << 2);
        let released = release_held_core(&notify, 7, &act);
        assert_eq!(released, Some(2));
        if let Some(c) = released {
            unparks.clear_core_notify(c);
        }
        assert_eq!(unparks.core_notify_mask, 1u8 << 1);
        // Second release returns `None` since the thread no longer holds a core.
        assert_eq!(release_held_core(&notify, 7, &act), None);

        assert!(!is_finite_timeout(i64::MIN));
        assert!(!is_finite_timeout(-1));
        assert!(!is_finite_timeout(0));
        assert!(is_finite_timeout(1));
        assert!(is_finite_timeout(SENTINEL_INFINITE_TIMEOUT_NS - 1));
        assert!(!is_finite_timeout(SENTINEL_INFINITE_TIMEOUT_NS));
        assert!(!is_finite_timeout(i64::MAX));
    }

    /// `reconcile_schedule_locked` immediately unparks newly selected parked
    /// threads even when the target `CoreSlot` is occupied (preventing 4-core
    /// starvation), keeps per-core yield hints fresh under `kernel.lock()` with
    /// no global staleness flag, preserves early lock-free `CoreSlot` release,
    /// and lends/reclaims `CoreSlot` cleanly around `back_off_noop_yield`.
    #[test]
    fn occupied_core_unparks_immediately_and_backoff_lends_core_slot() {
        use super::{
            HostContentionTier, NO_HELD_CORE, NO_SELECTED_TID, PARK_PARKED, PARK_RUNNING,
            SCHED_FLAG_NOT_SELECTED, SchedNotify, ThreadActivityState, back_off_noop_yield,
            finish_early_released_core, lend_held_core, reclaim_lent_core,
            reconcile_schedule_locked, release_held_core_owner_only,
        };

        let mut kernel = ryujinx_kernel::kernel::KernelContext::new(4);
        let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX;
        let pid = kernel.create_process(1, "unpark_and_lend", caps).unwrap();
        let t_out = kernel.create_thread(pid, "out", 0x1000, 0, 0x8000, 44, 0);
        let t_in = kernel.create_thread(pid, "in", 0x1000, 0, 0x9000, 30, 0);

        let act_out = Arc::new(ThreadActivityState::new(0, true));
        let act_in = Arc::new(ThreadActivityState::new(0, true));
        let _ = act_out.host_thread.set(std::thread::current());
        let _ = act_in.host_thread.set(std::thread::current());
        kernel.attach_thread_host_data(
            t_out,
            Arc::clone(&act_out) as Arc<dyn std::any::Any + Send + Sync>,
        );
        kernel.attach_thread_host_data(
            t_in,
            Arc::clone(&act_in) as Arc<dyn std::any::Any + Send + Sync>,
        );

        let notify = SchedNotify::new();
        notify.insert_activity(t_out, Arc::clone(&act_out));
        notify.insert_activity(t_in, Arc::clone(&act_in));
        assert!(notify.get_activity_fast(t_in).is_some());

        // Start `t_out` on core 0: `reconcile_schedule_locked` immediately
        // refreshes yield hints for core 0 without any lazy staleness flag.
        kernel.start_thread(t_out);
        let _ = reconcile_schedule_locked(&mut kernel, &notify);
        assert!(
            !notify.cores[0]
                .has_same_prio_sibling
                .load(Ordering::Acquire)
        );
        assert!(
            notify.cores[0]
                .can_yield_to_any_noop
                .load(Ordering::Acquire)
        );

        assert!(notify.core_slots[0].try_acquire(t_out));
        act_out.held_core.store(0, Ordering::Release);
        act_out.park_state.store(PARK_RUNNING, Ordering::SeqCst);

        // Preempt `t_out` with higher-priority parked `t_in`: even while core 0
        // is exclusively occupied by `t_out`, `reconcile_schedule_locked` MUST
        // unpark `t_in` immediately (`unparks.len == 1`) and update hints.
        act_in.park_state.store(PARK_PARKED, Ordering::SeqCst);
        act_in
            .sched_flags
            .store(SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
        kernel.start_thread(t_in);
        let unparks = reconcile_schedule_locked(&mut kernel, &notify);
        assert_eq!(
            unparks.len, 1,
            "occupied core must unpark incoming thread immediately"
        );
        assert_eq!(notify.cores[0].selected.load(Ordering::SeqCst), t_in);
        assert!(
            !notify.cores[0]
                .can_yield_to_any_noop
                .load(Ordering::Acquire)
        );

        // Early lock-free release clears `held_core` and `owner_tid` immediately.
        let early_core = release_held_core_owner_only(&notify, t_out, &act_out);
        assert_eq!(early_core, Some(0));
        assert_eq!(act_out.held_core.load(Ordering::Acquire), NO_HELD_CORE);
        assert_eq!(
            notify.core_slots[0].owner_tid.load(Ordering::SeqCst),
            NO_SELECTED_TID
        );
        finish_early_released_core(&notify, 0);

        // Uncontended `back_off_noop_yield` lends and reclaims `core_slots[0]`
        // cleanly on `SeverelyOversubscribed` (`Yield` path), retaining ownership.
        assert!(notify.core_slots[0].try_acquire(t_out));
        act_out.held_core.store(0, Ordering::Release);
        let _ = back_off_noop_yield(
            &act_out,
            HostContentionTier::SeverelyOversubscribed,
            false,
            Some((&notify, t_out)),
        );
        assert_eq!(act_out.held_core.load(Ordering::Acquire), 0);
        assert_eq!(notify.core_slots[0].owner_tid.load(Ordering::SeqCst), t_out);

        // When another thread claims the lent slot during backoff,
        // `reclaim_lent_core` detects the handoff and clears `held_core`.
        lend_held_core(&notify, t_out, &act_out);
        assert!(notify.core_slots[0].try_acquire(t_in));
        reclaim_lent_core(&notify, t_out, &act_out);
        assert_eq!(act_out.held_core.load(Ordering::Acquire), NO_HELD_CORE);
        assert_eq!(notify.core_slots[0].owner_tid.load(Ordering::SeqCst), t_in);
        let _ = notify.core_slots[0].release(t_in);
    }

    /// Regression test for AB/BA deadlock between `UnlockedPreAction::run` and
    /// `guest_sync_wait_on_exit`: while inside a [`GuestFaultCoreScope`], a
    /// `wait_sync` lends the core on entry and defers reacquisition until the
    /// scope drops (after `FlightGuard` has notified sibling waiters holding
    /// the core).
    #[test]
    fn guest_fault_core_scope_defers_reacquire_until_scope_exit() {
        use super::{
            GUEST_CORE_LEND_CTX, GuestCoreLendContext, GuestFaultCoreScope, NO_HELD_CORE,
            SchedNotify, ThreadActivityState, guest_sync_wait_on_enter, guest_sync_wait_on_exit,
        };

        let t_a = 10u32;
        let t_b = 11u32;
        let act_a = Arc::new(ThreadActivityState::new(0, false));
        let act_b = Arc::new(ThreadActivityState::new(0, true));
        let notify = SchedNotify::new();
        notify.insert_activity(t_a, Arc::clone(&act_a));
        notify.insert_activity(t_b, Arc::clone(&act_b));
        let _ = act_a.host_thread.set(std::thread::current());
        assert!(notify.core_slots[0].try_acquire(t_a));
        act_a.held_core.store(0, Ordering::Release);
        notify.cores[0].selected.store(t_a, Ordering::Release);

        GUEST_CORE_LEND_CTX.with(|cell| {
            *cell.borrow_mut() = Some(GuestCoreLendContext {
                sched_notify: notify.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                memory_base: 0,
                addr_space_size: 0,
                shared: None,
                tid: t_a,
                activity: Arc::clone(&act_a),
                deferred_reclaim_depth: std::cell::Cell::new(0),
                deferred_reclaim_pending: std::cell::Cell::new(false),
            });
        });

        let scope = GuestFaultCoreScope::enter();
        // Entering `wait_sync` lends core 0 and defers reacquire (`token == 0`).
        let token = guest_sync_wait_on_enter();
        assert_eq!(token, 0);
        // A second nested `wait_sync` inside the same fault scope stays lent.
        assert_eq!(guest_sync_wait_on_enter(), 0);
        // Sibling thread B claims lent core 0 while A is in `wait_sync`.
        assert!(notify.core_slots[0].try_acquire(t_b));
        // `guest_sync_wait_on_exit` returns immediately without blocking on B,
        // letting `FlightGuard` drop and wake B before A reacquires core 0.
        guest_sync_wait_on_exit(token);
        assert_eq!(notify.core_slots[0].owner_tid.load(Ordering::SeqCst), t_b);

        // Simulate B waking from `pre_action_done` and releasing core 0.
        let _ = notify.core_slots[0].release(t_b);
        // Exiting the enclosing fault scope reacquires core 0 for thread A.
        drop(scope);
        assert_eq!(act_a.held_core.load(Ordering::Acquire), 0);
        assert_eq!(notify.core_slots[0].owner_tid.load(Ordering::SeqCst), t_a);

        let _ = notify.core_slots[0].release(t_a);
        act_a.held_core.store(NO_HELD_CORE, Ordering::Release);
        GUEST_CORE_LEND_CTX.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }

    /// Concurrent 3-thread Dekker stress test for `CoreSlot` handoff: races
    /// `reconcile_schedule_locked` selection + immediate unpark against
    /// concurrent `release_held_core` / `lend_held_core` /
    /// `release_held_core_owner_only` + `finish_early_released_core` and
    /// `micro_spin_and_park`, verifying ZERO lost wakeups across 500 rounds.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn dekker_core_handoff_never_loses_wakeup() {
        use super::{
            NO_SELECTED_TID, PARK_PARKED, PARK_RUNNING, PendingUnparks, SCHED_FLAG_NOT_SELECTED,
            SchedNotify, ThreadActivityState, finish_early_released_core, lend_held_core,
            release_held_core, release_held_core_owner_only,
        };

        const ROUNDS: u32 = 500;
        const OUT_TID: u32 = 1;
        const IN_TID: u32 = 2;

        let notify = SchedNotify::new();
        let out_act = Arc::new(ThreadActivityState::new(0, true));
        let in_act = Arc::new(ThreadActivityState::new(0, true));
        notify.insert_activity(OUT_TID, Arc::clone(&out_act));
        notify.insert_activity(IN_TID, Arc::clone(&in_act));

        let round_start = Arc::new(AtomicU32::new(0));
        let in_ready = Arc::new(AtomicU32::new(0));
        let in_done = Arc::new(AtomicU32::new(0));
        let out_done = Arc::new(AtomicU32::new(0));

        // Incoming thread: parks using the exact `micro_spin_and_park` Dekker
        // barrier (`park_state = PARK_PARKED` `SeqCst` -> re-check `sched_flags`
        // and `selected` `SeqCst` -> `thread::park()`), then acquires `core_slots[0]`.
        let incoming_notify = notify.clone();
        let incoming_act = Arc::clone(&in_act);
        let incoming_start = Arc::clone(&round_start);
        let incoming_ready = Arc::clone(&in_ready);
        let incoming_done = Arc::clone(&in_done);
        let incoming = std::thread::spawn(move || {
            let _ = incoming_act.host_thread.set(std::thread::current());
            incoming_ready.store(1, Ordering::Release);
            for r in 1..=ROUNDS {
                while incoming_start.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                loop {
                    incoming_act.park_state.store(PARK_PARKED, Ordering::SeqCst);
                    if incoming_act.sched_flags.load(Ordering::SeqCst) == 0
                        && incoming_notify.selected_core_of_seqcst(IN_TID) == Some(0)
                    {
                        incoming_act
                            .park_state
                            .store(PARK_RUNNING, Ordering::Release);
                        break;
                    }
                    std::thread::park();
                    incoming_act
                        .park_state
                        .store(PARK_RUNNING, Ordering::Release);
                    if incoming_act.sched_flags.load(Ordering::Acquire) == 0
                        && incoming_notify.selected_core_of(IN_TID) == Some(0)
                    {
                        break;
                    }
                }
                while !incoming_notify.core_slots[0].try_acquire(IN_TID) {
                    std::hint::spin_loop();
                }
                incoming_notify.release_core_slot(0, IN_TID);
                incoming_done.store(r, Ordering::Release);
            }
        });

        // Outgoing thread: releases or lends `core_slots[0]` concurrently with
        // the scheduler selecting `IN_TID` on core 0.
        let o_notify = notify.clone();
        let o_act = Arc::clone(&out_act);
        let o_start = Arc::clone(&round_start);
        let o_done = Arc::clone(&out_done);
        let outgoing = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while o_start.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                match r % 3 {
                    0 => {
                        let _ = release_held_core(&o_notify, OUT_TID, &o_act);
                    }
                    1 => {
                        if let Some(c) = release_held_core_owner_only(&o_notify, OUT_TID, &o_act) {
                            finish_early_released_core(&o_notify, c);
                        }
                    }
                    _ => {
                        lend_held_core(&o_notify, OUT_TID, &o_act);
                    }
                }
                o_done.store(r, Ordering::Release);
            }
        });

        while in_ready.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        for r in 1..=ROUNDS {
            notify.cores[0].selected.store(OUT_TID, Ordering::SeqCst);
            in_act
                .sched_flags
                .store(SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
            assert!(notify.core_slots[0].try_acquire(OUT_TID));
            out_act.held_core.store(0, Ordering::SeqCst);

            // Release both `incoming` and `outgoing` concurrently.
            round_start.store(r, Ordering::Release);
            if r % 4 == 0 {
                std::thread::yield_now();
            }

            // Mirror `reconcile_schedule_locked` selection + immediate unpark.
            notify.cores[0].selected.store(IN_TID, Ordering::SeqCst);
            in_act
                .sched_flags
                .fetch_and(!SCHED_FLAG_NOT_SELECTED, Ordering::SeqCst);
            std::sync::atomic::fence(Ordering::SeqCst);
            let mut unparks = PendingUnparks::empty();
            if in_act.park_state.load(Ordering::SeqCst) == PARK_PARKED {
                unparks.push(IN_TID);
            }
            unparks.finish(&notify);

            while in_done.load(Ordering::Acquire) < r || out_done.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
            // Clear any lent owner state left if `IN_TID` did not reclaim.
            let _ = notify.core_slots[0].reclaim(OUT_TID);
            let _ = notify.core_slots[0].release(OUT_TID);
            notify.cores[0]
                .selected
                .store(NO_SELECTED_TID, Ordering::SeqCst);
        }
        incoming.join().expect("incoming thread finished");
        outgoing.join().expect("outgoing thread finished");
    }

    /// `PARK_WAKING` atomic CAS guarantees at most one `handle.unpark()` per
    /// park cycle; shifted spin budgets (`16`/`64`/`128` pre-kernel,
    /// `16`/`64` micro-spin, `32`/`128` transit bonus), 2-bit saturating
    /// `pre_spin_credit`, and monotonic `has_seen_yield_neg1` latch.
    #[test]
    fn park_waking_cas_and_idle_core_micro_spin_budgets() {
        use super::{
            HostContentionTier, PARK_PARKED, PARK_WAKING, PRE_SPIN_CREDIT_INIT,
            PRE_SPIN_CREDIT_MAX, PendingUnparks, SchedNotify, ThreadActivityState,
        };

        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.micro_spin_iters_with_idle_core(true),
            12
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.micro_spin_iters_with_idle_core(false),
            0
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.short_park_threshold(),
            Duration::from_micros(100)
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.pre_kernel_spin_iters(),
            12
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.pre_kernel_transit_bonus_iters(false),
            24
        );
        assert_eq!(
            HostContentionTier::ExtremeOversubscribed.pre_kernel_transit_bonus_iters(true),
            0
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.micro_spin_iters_with_idle_core(true),
            12
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.micro_spin_iters_with_idle_core(false),
            0
        );
        assert_eq!(HostContentionTier::TightlyMatched.micro_spin_iters(), 16);
        assert_eq!(HostContentionTier::Roomy.micro_spin_iters(), 64);
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.short_park_threshold(),
            Duration::from_micros(100)
        );
        assert_eq!(
            HostContentionTier::TightlyMatched.short_park_threshold(),
            Duration::from_micros(250)
        );
        assert_eq!(
            HostContentionTier::Roomy.short_park_threshold(),
            Duration::from_micros(250)
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.pre_kernel_spin_iters(),
            16
        );
        assert_eq!(
            HostContentionTier::TightlyMatched.pre_kernel_spin_iters(),
            64
        );
        assert_eq!(HostContentionTier::Roomy.pre_kernel_spin_iters(), 128);
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.pre_kernel_transit_bonus_iters(false),
            32
        );
        assert_eq!(
            HostContentionTier::SeverelyOversubscribed.pre_kernel_transit_bonus_iters(true),
            0
        );
        assert_eq!(
            HostContentionTier::TightlyMatched.pre_kernel_transit_bonus_iters(true),
            128
        );
        assert_eq!(
            HostContentionTier::Roomy.pre_kernel_transit_bonus_iters(true),
            128
        );

        let notify = SchedNotify::new();
        assert!(!notify.has_seen_yield_neg1.load(Ordering::Acquire));

        let act = Arc::new(ThreadActivityState::new(0, true));
        assert_eq!(
            act.pre_spin_credit.load(Ordering::Relaxed),
            PRE_SPIN_CREDIT_INIT
        );
        act.record_short_wait_hit();
        assert_eq!(
            act.pre_spin_credit.load(Ordering::Relaxed),
            PRE_SPIN_CREDIT_MAX
        );
        act.record_short_wait_hit();
        assert_eq!(
            act.pre_spin_credit.load(Ordering::Relaxed),
            PRE_SPIN_CREDIT_MAX
        );
        for _ in 0..5 {
            act.decay_pre_spin_credit();
        }
        assert_eq!(act.pre_spin_credit.load(Ordering::Relaxed), 0);
        act.record_short_wait_hit();
        assert_eq!(act.pre_spin_credit.load(Ordering::Relaxed), 1);

        let _ = act.host_thread.set(std::thread::current());
        notify.insert_activity(42, Arc::clone(&act));
        act.park_state.store(PARK_PARKED, Ordering::SeqCst);

        // Two overlapping `PendingUnparks` for the same parked thread: first
        // claims `PARK_PARKED -> PARK_WAKING`, second observes `PARK_WAKING`
        // and skips `unpark()`.
        let mut batch1 = PendingUnparks::empty();
        batch1.push(42);
        batch1.finish(&notify);
        assert_eq!(act.park_state.load(Ordering::SeqCst), PARK_WAKING);

        let mut batch2 = PendingUnparks::empty();
        batch2.push(42);
        batch2.finish(&notify);
        assert_eq!(act.park_state.load(Ordering::SeqCst), PARK_WAKING);
    }

    /// Lock-free fast path for `svcSignalToAddress` (`sig_type == 1 | 2`):
    /// returns `INVALID_STATE` on value mismatch without mutating guest memory
    /// or locking, and ALWAYS falls through without mutating guest memory when
    /// `*addr == expected` (even when `bucket == 0`) so `SyncTable::arbiter_signal`
    /// atomically updates `*addr` and dequeues waiters under the shard lock.
    #[test]
    fn signal_to_address_sig_type_2_lock_free_idle_fast_path() {
        use super::{ARBITER_BUCKETS, FastSignalOutcome, try_fast_signal_to_address};
        use ryujinx_cpu::HostMappedAddressSpace;
        use ryujinx_kernel::memory::KMemoryPermission;
        use ryujinx_kernel::threading::address_arbiter::arbiter_bucket_index;

        let mut space = HostMappedAddressSpace::new(8);
        let addr = space.guest_base();
        space
            .map_heap(addr, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let view = space.memory_view();
        let buckets: [AtomicU32; ARBITER_BUCKETS] = std::array::from_fn(|_| AtomicU32::new(0));
        let bucket = arbiter_bucket_index(addr);
        let invalid_state = u64::from(u32::from_ne_bytes(
            ryujinx_horizon_common::kernel_result::INVALID_STATE
                .error_code()
                .to_ne_bytes(),
        ));

        // 1. Matching value (`bucket == 0`): must fall through WITHOUT
        //    speculatively mutating guest memory for both `sig_type == 1` and `2`.
        assert!(view.atomic_store_u32(addr, 1));
        for sig_type in [1u32, 2u32] {
            assert_eq!(
                try_fast_signal_to_address(&view, &buckets, addr, sig_type, 1),
                FastSignalOutcome::Fallthrough
            );
            assert_eq!(view.atomic_load_u32(addr), Some(1));
        }

        // 2. Mismatched value (`bucket == 0` or `!= 0`): `Handled(INVALID_STATE)`, untouched.
        for sig_type in [1u32, 2u32] {
            assert_eq!(
                try_fast_signal_to_address(&view, &buckets, addr, sig_type, 5),
                FastSignalOutcome::Handled(invalid_state)
            );
            assert_eq!(view.atomic_load_u32(addr), Some(1));
        }

        // 3. `sig_type == 0` (`Signal`): `Handled(0)` when idle, `Fallthrough` when contended.
        assert_eq!(
            try_fast_signal_to_address(&view, &buckets, addr, 0, 0),
            FastSignalOutcome::Handled(0)
        );
        buckets[bucket].store(1, Ordering::SeqCst);
        assert_eq!(
            try_fast_signal_to_address(&view, &buckets, addr, 0, 0),
            FastSignalOutcome::Fallthrough
        );

        // 4. Unaligned address falls through unchanged for `INVALID_ADDRESS`.
        buckets[bucket].store(0, Ordering::SeqCst);
        assert_eq!(
            try_fast_signal_to_address(&view, &buckets, addr + 2, 2, 1),
            FastSignalOutcome::Fallthrough
        );
    }

    /// `set_on_stop` invokes its registered callback exactly once on
    /// terminating `svcBreak(0)` before guest teardown finishes.
    #[test]
    fn terminating_break_invokes_on_stop_once() {
        const CODE: [u32; 2] = [0xD400_04C1, 0xD65F_03C0]; // SVC #0x26 ; RET
        let nso = Nso::read(&build_nso(&CODE)).expect("nso");
        let image = ProgramImage::from_nso(&nso, 0);
        let mut exec = SysmoduleExecutor::load(&image);
        let fired = Arc::new(AtomicU32::new(0));
        let fired_cb = Arc::clone(&fired);
        exec.set_on_stop(Some(Arc::new(move || {
            fired_cb.fetch_add(1, Ordering::SeqCst);
        })));
        exec.context().set_x(0, 0);
        assert_eq!(
            exec.run_threaded(ServerManager::new()).0,
            ExitReason::Break(0)
        );
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }

    /// `reconcile_schedule_locked` publishes per-core `has_unselected_for_core`
    /// with `SeqCst` and immediately evicts a directly `shard_parked` thread
    /// (`SCHED_FLAG_COMMIT_BLOCK` + `PendingUnparks`) when a lower-priority
    /// sibling becomes runnable on its core — even when `selected[c]` does not
    /// change (`changed_mask == 0`).
    #[test]
    fn reconcile_schedule_evicts_shard_parked_thread_when_unselected_appears() {
        use super::{
            PARK_PARKED, PARK_WAKING, SCHED_FLAG_COMMIT_BLOCK, SchedNotify, ThreadActivityState,
            reconcile_schedule_locked,
        };

        let mut kernel = ryujinx_kernel::kernel::KernelContext::new(4);
        let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX;
        let pid = kernel.create_process(1, "evict_shard", caps).unwrap();
        let t_hi = kernel.create_thread(pid, "hi", 0x1000, 0, 0x8000, 30, 0);
        let t_lo = kernel.create_thread(pid, "lo", 0x1000, 0, 0x9000, 44, 0);

        let act_hi = Arc::new(ThreadActivityState::new(0, true));
        let act_lo = Arc::new(ThreadActivityState::new(0, true));
        let _ = act_hi.host_thread.set(std::thread::current());
        let _ = act_lo.host_thread.set(std::thread::current());
        kernel.attach_thread_host_data(
            t_hi,
            Arc::clone(&act_hi) as Arc<dyn std::any::Any + Send + Sync>,
        );
        kernel.attach_thread_host_data(
            t_lo,
            Arc::clone(&act_lo) as Arc<dyn std::any::Any + Send + Sync>,
        );

        let notify = SchedNotify::new();
        notify.insert_activity(t_hi, Arc::clone(&act_hi));
        notify.insert_activity(t_lo, Arc::clone(&act_lo));

        kernel.start_thread(t_hi);
        let _ = reconcile_schedule_locked(&mut kernel, &notify);
        assert!(
            !notify.cores[0]
                .has_unselected_for_core
                .load(Ordering::SeqCst)
        );

        // Simulate `t_hi` entering direct shard-park (`BS_PARKED_SHARD`).
        act_hi.shard_parked.store(true, Ordering::SeqCst);
        act_hi.park_state.store(PARK_PARKED, Ordering::SeqCst);
        act_hi.sched_flags.store(0, Ordering::SeqCst);

        // Starting lower-priority `t_lo` on core 0 leaves `selected[0] == t_hi`
        // (`changed_mask == 0`), yet `has_unselected_for_core[0]` becomes `true`
        // and `reconcile_schedule_locked` MUST set `SCHED_FLAG_COMMIT_BLOCK`
        // and unpark `t_hi` immediately.
        kernel.start_thread(t_lo);
        let unparks = reconcile_schedule_locked(&mut kernel, &notify);
        assert!(
            notify.cores[0]
                .has_unselected_for_core
                .load(Ordering::SeqCst)
        );
        assert_ne!(
            act_hi.sched_flags.load(Ordering::SeqCst) & SCHED_FLAG_COMMIT_BLOCK,
            0
        );
        assert_eq!(unparks.len, 1);
        unparks.finish(&notify);
        assert_eq!(act_hi.park_state.load(Ordering::SeqCst), PARK_WAKING);
    }
}
