// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Runtime bridge between JIT-generated code and the managed runtime.
//!
//! Mirrors the C# `NativeInterface` static class. Uses thread-local storage
//! to hold the per-thread `ExecutionContext`, `MemoryManager`, and
//! `TranslatorRef` so that JIT callbacks can reach them without global state.
//!
//! # Architecture
//!
//! The emitters generate IR that calls function pointers to
//! `NativeInterface` entry points. At JIT link time these pointers are
//! resolved to the functions below. Each function retrieves the current
//! thread's context from TLS and delegates to the appropriate service.
//!
//! Generated code calls them in the guest FP mode, which neither this module nor the
//! handlers registered with it may compute in, so those that do more than read a
//! counter leave it for as long as they run ([`HostFpMode`]). A handler must not write
//! the FPCR of the context it was called from: the mode would not follow.
//!
//! The `TranslatorRef` trait abstracts the two Translator operations that
//! `NativeInterface` needs (function lookup and cache invalidation) so that
//! the translation layer can supply its concrete implementation later.

#![allow(dead_code)]

use super::arm_fp_mode::HostFpMode;
use crate::memory::MemoryManager;
use crate::state::{ExecutionContext, NativeContext, V128};
use std::cell::RefCell;
use std::sync::atomic::{AtomicI32, Ordering};

// =========================================================================
// Translator trait (subset needed by NativeInterface)
// =========================================================================

/// Minimal trait for the translator operations `NativeInterface` requires.
///
/// The full `Translator` type will implement this when the translation
/// pipeline is ported (M2.7).
pub trait TranslatorRef {
    /// Look up or compile the function at `address` and return its native
    /// function pointer.
    fn get_or_translate(&self, address: u64, is_aarch32: bool) -> usize;

    /// Invalidate JIT cache for the given region.
    fn invalidate_jit_cache_region(&self, address: u64, size: usize);

    /// Enqueue an address for re-translation.
    fn enqueue_for_rejit(&self, address: u64, is_aarch32: bool);
}

// =========================================================================
// Thread context (TLS)
// =========================================================================

/// Per-thread context bundle stored in thread-local storage.
struct ThreadContext<M: MemoryManager, T: TranslatorRef> {
    context: *mut ExecutionContext,
    memory: *mut M,
    translator: *const T,
}

// SAFETY: ThreadContext is only accessed from the thread that registered it.
// The raw pointers are valid for the lifetime of the JIT execution on that
// thread. Registration and unregistration are balanced.
unsafe impl<M: MemoryManager, T: TranslatorRef> Send for ThreadContext<M, T> {}

// We use type-erased raw pointers in the actual TLS cell because Rust's
// thread_local! doesn't support generic statics. The typed API below
// ensures safety at the call boundary.

struct RawThreadContext {
    context: *mut ExecutionContext,
    memory: *mut dyn MemoryManagerVTable,
    translator: *const dyn TranslatorRefVTable,
}

// Trait-object-safe subsets for type erasure in TLS.
trait MemoryManagerVTable: MemoryManager {}
impl<T: MemoryManager> MemoryManagerVTable for T {}

trait TranslatorRefVTable: TranslatorRef {}
impl<T: TranslatorRef> TranslatorRefVTable for T {}

thread_local! {
    static THREAD_CTX: RefCell<Option<RawThreadContext>> = const { RefCell::new(None) };
}

/// Handler invoked when guest code executes `SVC`.
///
/// Receives the address of the `SVC` instruction and its 16-bit immediate. The
/// handler reaches guest register state through whatever it captured (typically
/// a pointer to the running [`crate::state::NativeContext`]).
pub type SupervisorCallHandler = Box<dyn FnMut(u64, i32)>;

/// Handler invoked when a guest thread hits a synchronization check.
///
/// Called from [`check_synchronization`] when the synchronization counter
/// reaches zero (e.g., on loop back-edges), allowing the runtime to preempt or
/// pause tight self-looping JIT blocks in place.
///
/// The handler may *read* every guest register from the
/// [`crate::state::NativeContext`]: JIT code writes them back first, so a paused
/// thread can be snapshotted. It must not *write* guest registers, because JIT
/// code keeps them in host registers across the call and never reloads them.
/// Control fields (the synchronization counter, the running flag, the exclusive
/// monitor) may be written.
pub type SynchronizationHandler = Box<dyn FnMut()>;

/// Handler invoked when guest code executes `IC IVAU`.
///
/// Receives `(aligned_address, byte_size)` from `invalidate_cache_line` so the
/// runtime evicts stale compiled JIT blocks for self-modifying or dynamically
/// generated code (`CodeMemory`).
pub type CacheInvalidationHandler = Box<dyn FnMut(u64, u64)>;

/// Handler invoked when native `BL`/`BLR` call chaining encounters a target
/// that is either not yet compiled or still at Tier-0 (needing hit-count
/// tracking for background Tier-1 promotion).
///
/// Receives the guest target PC and returns the native [`crate::translation::GuestFunction`]
/// address as `u64`, or `0` to yield back to the outer dispatcher.
pub type JitResolveHandler = Box<dyn FnMut(u64) -> u64>;

/// Handler invoked when guest code executes `BRK` / `BKPT`.
///
/// Receives the address of the breakpoint instruction and its immediate.
pub type BreakHandler = Box<dyn FnMut(u64, i32)>;

/// Handler invoked when guest code executes an undefined instruction (`UND`/`UDF`).
///
/// Receives the faulting guest address and raw instruction word.
pub type UndefinedHandler = Box<dyn FnMut(u64, i32)>;

thread_local! {
    static SVC_HANDLER: RefCell<Option<SupervisorCallHandler>> = const { RefCell::new(None) };
    static BREAK_HANDLER: RefCell<Option<BreakHandler>> = const { RefCell::new(None) };
    static UNDEFINED_HANDLER: RefCell<Option<UndefinedHandler>> = const { RefCell::new(None) };
    static SYNC_HANDLER: RefCell<Option<SynchronizationHandler>> = const { RefCell::new(None) };
    static ICACHE_HANDLER: RefCell<Option<CacheInvalidationHandler>> = const { RefCell::new(None) };
    static JIT_RESOLVE_HANDLER: RefCell<Option<JitResolveHandler>> = const { RefCell::new(None) };
}

/// Register the current thread's software-breakpoint (`BRK`/`BKPT`) handler.
pub fn set_break_handler(handler: BreakHandler) {
    BREAK_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's software-breakpoint handler.
pub fn clear_break_handler() {
    BREAK_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Register the current thread's undefined-instruction (`UND`/`UDF`) handler.
pub fn set_undefined_handler(handler: UndefinedHandler) {
    UNDEFINED_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's undefined-instruction handler.
pub fn clear_undefined_handler() {
    UNDEFINED_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Register the current thread's supervisor-call handler.
///
/// This is the hook the kernel uses to service `SVC`s: the handler reads the
/// SVC arguments from the guest registers, dispatches to the kernel, and writes
/// results back. Replaces any previously-registered handler.
pub fn set_supervisor_call_handler(handler: SupervisorCallHandler) {
    SVC_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's supervisor-call handler.
pub fn clear_supervisor_call_handler() {
    SVC_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Register the current thread's synchronization-point handler (invoked from
/// [`check_synchronization`] when the loop-check counter reaches zero).
pub fn set_synchronization_handler(handler: SynchronizationHandler) {
    SYNC_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's synchronization-point handler.
pub fn clear_synchronization_handler() {
    SYNC_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Swap the current thread's synchronization-point handler, returning the old one.
///
/// Used when synchronously invoking nested `jit:u` plugin code on a guest
/// thread without triggering the outer thread's scheduler hook.
#[must_use]
pub fn swap_synchronization_handler(
    handler: Option<SynchronizationHandler>,
) -> Option<SynchronizationHandler> {
    SYNC_HANDLER.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), handler))
}

/// Register the current thread's instruction-cache invalidation handler
/// (invoked from `invalidate_cache_line` when guest code executes `IC IVAU`).
pub fn set_cache_invalidation_handler(handler: CacheInvalidationHandler) {
    ICACHE_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's instruction-cache invalidation handler.
pub fn clear_cache_invalidation_handler() {
    ICACHE_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Register the current thread's native call-chaining target resolver.
pub fn set_jit_resolve_handler(handler: JitResolveHandler) {
    JIT_RESOLVE_HANDLER.with(|cell| *cell.borrow_mut() = Some(handler));
}

/// Remove the current thread's native call-chaining target resolver.
pub fn clear_jit_resolve_handler() {
    JIT_RESOLVE_HANDLER.with(|cell| *cell.borrow_mut() = None);
}

/// Swap the current thread's native call-chaining target resolver, returning
/// the previous handler.
#[must_use]
pub fn swap_jit_resolve_handler(handler: Option<JitResolveHandler>) -> Option<JitResolveHandler> {
    JIT_RESOLVE_HANDLER.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), handler))
}

/// Resolve (or Tier-0 compile) a guest target PC for native `BL`/`BLR` call
/// chaining, returning its native entry pointer or `0` to fall back to the
/// outer dispatcher.
#[must_use]
#[inline(never)]
pub extern "C" fn resolve_jit_target(target: u64) -> u64 {
    let _host_mode = HostFpMode::enter();
    JIT_RESOLVE_HANDLER.with(|cell| {
        cell.borrow_mut()
            .as_mut()
            .map_or(0, |handler| handler(target))
    })
}

// =========================================================================
// Registration
// =========================================================================

/// Register the current thread's execution context, memory manager, and
/// translator. Must be called before any JIT code executes on this thread.
///
/// # Safety
///
/// The caller must ensure that `context`, `memory`, and `translator` remain
/// valid for the entire duration of JIT execution on this thread, and that
/// `unregister_thread` is called before they are dropped.
pub unsafe fn register_thread<M: MemoryManager + 'static, T: TranslatorRef + 'static>(
    context: &mut ExecutionContext,
    memory: &mut M,
    translator: &T,
) {
    THREAD_CTX.with(|cell| {
        *cell.borrow_mut() = Some(RawThreadContext {
            context: std::ptr::from_mut::<ExecutionContext>(context),
            memory: std::ptr::from_mut::<M>(memory) as *mut dyn MemoryManagerVTable,
            translator: std::ptr::from_ref::<T>(translator) as *const dyn TranslatorRefVTable,
        });
    });
}

/// Unregister the current thread's context. Should be called when JIT
/// execution on this thread is complete.
pub fn unregister_thread() {
    THREAD_CTX.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

// =========================================================================
// Internal accessors
// =========================================================================

fn with_context<R>(f: impl FnOnce(&mut ExecutionContext) -> R) -> R {
    THREAD_CTX.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow
            .as_ref()
            .expect("NativeInterface: thread not registered");
        // SAFETY: pointer is valid for the lifetime of JIT execution on this
        // thread, which is guaranteed by the register/unregister contract.
        f(unsafe { &mut *ctx.context })
    })
}

fn with_memory<R>(f: impl FnOnce(&mut dyn MemoryManager) -> R) -> R {
    THREAD_CTX.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow
            .as_ref()
            .expect("NativeInterface: thread not registered");
        // SAFETY: same lifetime guarantee as with_context.
        f(unsafe { &mut *ctx.memory })
    })
}

fn with_translator<R>(f: impl FnOnce(&dyn TranslatorRef) -> R) -> R {
    THREAD_CTX.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow
            .as_ref()
            .expect("NativeInterface: thread not registered");
        // SAFETY: same lifetime guarantee as with_context.
        f(unsafe { &*ctx.translator })
    })
}

// =========================================================================
// Exception / callback entry points
// =========================================================================

/// Called by JIT code when a `BRK` / `BKPT` instruction is executed.
///
/// Dispatches strictly to the thread's registered [`BreakHandler`] (never into
/// the `SVC` table, where a breakpoint immediate would invoke an unrelated
/// syscall).
pub extern "C" fn on_break(address: u64, imm: i32) {
    let _host_mode = HostFpMode::enter();
    BREAK_HANDLER.with(|cell| {
        if let Some(handler) = cell.borrow_mut().as_mut() {
            handler(address, imm);
        }
    });
}

/// Called by JIT code when an `SVC` instruction is executed.
///
/// Dispatches to the thread's registered [`SupervisorCallHandler`], if any.
/// `extern "C"` so its ABI matches the indirect call the JIT emits.
pub extern "C" fn on_supervisor_call(address: u64, imm: i32) {
    let _host_mode = HostFpMode::enter();
    dispatch_supervisor_call(address, imm);
}

/// Called by JIT code when an undefined instruction (`UND`/`UDF`) is executed.
///
/// Dispatches to the thread's registered [`UndefinedHandler`] so the runtime
/// stops execution cleanly instead of re-entering the faulting PC forever.
pub extern "C" fn on_undefined(address: u64, op_code: i32) {
    let _host_mode = HostFpMode::enter();
    UNDEFINED_HANDLER.with(|cell| {
        if let Some(handler) = cell.borrow_mut().as_mut() {
            handler(address, op_code);
        }
    });
}

/// Synchronization-point host call: refill the context's counter and report
/// whether it should keep running.
///
/// Called by JIT code when the synchronization counter reaches zero (see
/// `emit_synchronization`). A `0` return makes the translated function return
/// `0` to the dispatcher -- how a stopped thread (its own `svcExitThread`, or
/// a host-requested stop) leaves guest code that would otherwise spin forever
/// inside a self-looping block.
///
/// Mirrors C# `NativeInterface.CheckSynchronization` (`NativeInterface.cs:198-209`).
/// C# reaches the context through a thread-static and runs the pending
/// interrupt callback in `ExecutionContext.CheckInterrupt`; here the JIT passes
/// its context argument directly and interrupts are delivered by the executor
/// clearing the context's `running` flag ([`NativeContext::stop_running`]) --
/// the same observable contract (counter refilled, `Running` reported) without
/// a thread-local.
///
/// The code generator compares call targets against this function's address, so
/// `#[inline(never)]` pins it to a single instance.
///
/// # Safety
///
/// `ctx_base` must be the base pointer of a live [`NativeContext`] (the
/// translated function's sole argument), whose storage outlives the call.
#[inline(never)]
pub unsafe extern "C" fn check_synchronization(ctx_base: *mut u8) -> u32 {
    let _host_mode = HostFpMode::enter();
    // The context storage is `repr(C)` with naturally-aligned `AtomicI32` and
    // `i32` fields, so the offset pointers are correctly aligned for the casts
    // below.
    #[allow(clippy::cast_ptr_alignment)]
    // SAFETY: per the contract above, `ctx_base` is the live context base, and
    // `NativeCtxStorage::counter` is an `AtomicI32` at `counter_offset`.
    unsafe {
        let counter = ctx_base
            .add(NativeContext::counter_offset())
            .cast::<AtomicI32>();
        (*counter).store(NativeContext::MIN_COUNT_FOR_CHECK, Ordering::Relaxed);
    }
    // Invoke any registered runtime synchronization handler (scheduler
    // preemption / cooperative activity pause) in place so self-looping JIT
    // blocks stay preemptible without losing register state.
    SYNC_HANDLER.with(|cell| {
        if let Some(handler) = cell.borrow_mut().as_mut() {
            handler();
        }
    });
    #[allow(clippy::cast_ptr_alignment)]
    // SAFETY: per the contract above, `ctx_base` is the live context base.
    unsafe {
        let running = ctx_base
            .add(NativeContext::running_offset())
            .cast::<i32>()
            .read();
        u32::from(running != 0)
    }
}

/// Single unique `.text` anchor target referenced through [`HOST_FN_ANCHOR`].
#[inline(never)]
const extern "C" fn host_fn_anchor_fn() {}

/// Single process-wide anchor address in `.text` (stored in a `static` so all
/// codegen units observe the exact same pointer even when built with multiple
/// CGUs and LTO disabled).
static HOST_FN_ANCHOR: extern "C" fn() = host_fn_anchor_fn;

/// Return the process-wide host `.text` anchor address used by JIT code to
/// compute ASLR-independent helper call targets (`host_fn_base + delta`).
#[must_use]
#[inline(never)]
pub fn host_fn_anchor() -> u64 {
    std::hint::black_box(HOST_FN_ANCHOR) as *const () as usize as u64
}

/// Invoke the thread's supervisor-call handler, if one is registered.
///
/// Temporarily moves the handler out of TLS while invoking it so re-entrant or
/// nested JIT execution (e.g. `jit:u` plugin callbacks invoked inside an IPC
/// SVC) never triggers a `RefCell` borrow conflict.
fn dispatch_supervisor_call(address: u64, imm: i32) {
    let mut handler = SVC_HANDLER.with(|cell| cell.borrow_mut().take());
    if let Some(ref mut f) = handler {
        f(address, imm);
    }
    SVC_HANDLER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = handler;
        }
    });
}

/// Hint to the host core that the calling thread is in a spin-wait loop (`PAUSE` on
/// x86-64, `ISB` on `AArch64`), for `YIELD` and `WFE`.
///
/// A call because Cranelift has no instruction for it. The pause itself takes far
/// longer than the call, and the JIT keeps guest registers live across it.
/// `#[inline(never)]` pins the address the code generator recognizes it by.
#[inline(never)]
pub extern "C" fn spin_loop_hint() {
    std::hint::spin_loop();
}

// =========================================================================
// System register reads
// =========================================================================

/// `CTR_EL0` -- Cache Type Register.
pub const CTR_EL0: u64 = 0x8444_c004;

/// `DCZID_EL0` -- Data Cache Zero ID Register.
pub const DCZID_EL0: u64 = 0x0000_0004;

/// The Switch 1 system counter frequency: 19.2 MHz.
pub const CNTFRQ_HZ: u64 = ryujinx_common::performance_counter::SWITCH_CNTFRQ_HZ;

/// Read `CNTFRQ_EL0` (counter frequency) — `19.2 MHz` for Switch 1 titles or
/// `31.25 MHz` for Switch 2 titles, matching `nn::os::GetSystemTickFrequency()`.
///
/// Never touches the native context. `#[inline(never)]` on the three counter
/// reads pins the addresses the code generator recognizes them by.
#[inline(never)]
pub extern "C" fn get_cntfrq_el0() -> u64 {
    ryujinx_common::performance_counter::PerformanceCounter::system_tick_frequency()
}

/// Read `CNTPCT_EL0` (physical counter): a monotonically-increasing count at
/// [`CNTFRQ_HZ`], derived from the shared emulator guest clock. This matches
/// `svcGetSystemTick` so guest code comparing the two sees a single epoch and
/// does not experience multi-hundred-millisecond wall-clock jumps during cold
/// Tier-0 JIT translation.
#[inline(never)]
pub extern "C" fn get_cntpct_el0() -> u64 {
    ryujinx_common::performance_counter::PerformanceCounter::guest_system_tick()
}

/// Read `CNTVCT_EL0` (virtual counter). Same as CNTPCT since EL2 is not
/// implemented (`CNTVOFF_EL2` = 0).
#[inline(never)]
pub extern "C" fn get_cntvct_el0() -> u64 {
    get_cntpct_el0()
}

// =========================================================================
// Memory read entry points
// =========================================================================

/// Read a byte from guest memory.
pub fn read_byte(address: u64) -> u8 {
    with_memory(|m| m.read_u8(address))
}

/// Read a 16-bit value from guest memory.
pub fn read_u16(address: u64) -> u16 {
    with_memory(|m| m.read_u16(address))
}

/// Read a 32-bit value from guest memory.
pub fn read_u32(address: u64) -> u32 {
    with_memory(|m| m.read_u32(address))
}

/// Read a 64-bit value from guest memory.
pub fn read_u64(address: u64) -> u64 {
    with_memory(|m| m.read_u64(address))
}

/// Read a 128-bit vector from guest memory.
pub fn read_v128(address: u64) -> V128 {
    with_memory(|m| m.read_v128(address))
}

// =========================================================================
// Memory write entry points
// =========================================================================

/// Write a byte to guest memory.
pub fn write_byte(address: u64, value: u8) {
    with_memory(|m| m.write_u8(address, value));
}

/// Write a 16-bit value to guest memory.
pub fn write_u16(address: u64, value: u16) {
    with_memory(|m| m.write_u16(address, value));
}

/// Write a 32-bit value to guest memory.
pub fn write_u32(address: u64, value: u32) {
    with_memory(|m| m.write_u32(address, value));
}

/// Write a 64-bit value to guest memory.
pub fn write_u64(address: u64, value: u64) {
    with_memory(|m| m.write_u64(address, value));
}

/// Write a 128-bit vector to guest memory.
pub fn write_v128(address: u64, value: V128) {
    with_memory(|m| m.write_v128(address, value));
}

// =========================================================================
// Translation / JIT entry points
// =========================================================================

/// Look up (or compile) the function at the given guest address and return
/// its native function pointer.
pub fn get_function_address(address: u64) -> u64 {
    with_translator(|t| {
        let is_aarch32 = with_context(|ctx| ctx.is_aarch32);
        t.get_or_translate(address, is_aarch32) as u64
    })
}

/// Enqueue an address for re-translation (rejit).
pub fn enqueue_for_rejit(address: u64) {
    with_translator(|t| {
        let is_aarch32 = with_context(|ctx| ctx.is_aarch32);
        t.enqueue_for_rejit(address, is_aarch32);
    });
}

/// Invalidate JIT cache for one cache line at the given address (`IC IVAU`).
///
/// `extern "C"` so its ABI matches the indirect call emitted by `emit_sys`.
pub extern "C" fn invalidate_cache_line(address: u64) {
    /// Data Cache Zero / I-cache line size in bytes (`1 << (DczidEl0 & 0xF) * 4`).
    const DCZ_SIZE_IN_BYTES: usize = 64;
    let _host_mode = HostFpMode::enter();
    let aligned = address & !(DCZ_SIZE_IN_BYTES as u64 - 1);

    let handled = ICACHE_HANDLER.with(|cell| {
        cell.borrow_mut().as_mut().is_some_and(|handler| {
            handler(aligned, DCZ_SIZE_IN_BYTES as u64);
            true
        })
    });
    if !handled {
        THREAD_CTX.with(|cell| {
            let borrow = cell.borrow();
            if let Some(ctx) = borrow.as_ref() {
                // SAFETY: same lifetime guarantee as `with_translator`.
                unsafe { &*ctx.translator }.invalidate_jit_cache_region(aligned, DCZ_SIZE_IN_BYTES);
            }
        });
    }
}

/// Signal memory tracking for a region.
pub fn signal_memory_tracking(address: u64, size: u64, write: u8) {
    with_memory(|m| m.signal_memory_tracking(address, size, write == 1));
}

/// Throw an invalid memory access error.
///
/// # Panics
///
/// Always panics -- this is the Rust equivalent of throwing
/// `InvalidAccessException` in C#.
pub fn throw_invalid_memory_access(address: u64) -> ! {
    panic!("Invalid memory access at virtual address 0x{address:016X}.");
}
