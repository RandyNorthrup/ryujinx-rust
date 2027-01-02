// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native context: the raw CPU state block that JIT-compiled code reads and writes.
//!
//! This is a `#[repr(C)]` struct allocated on the heap, whose address is
//! passed directly to guest functions.  Field offsets are stable and match
//! the C# `NativeCtxStorage` layout.

use std::mem::offset_of;
use std::sync::atomic::{AtomicI32, Ordering};

use super::fp_state::FpState;
use super::fpsr::Fpsr;
use super::pstate::PState;
use super::register_consts::RegisterConsts;
use super::v128::V128;
use crate::intermediate_repr::{Register, RegisterType};

/// Raw, `repr(C)` storage that lives on the heap.
///
/// The JIT code accesses fields at known byte-offsets from the base pointer.
#[repr(C)]
struct NativeCtxStorage {
    x: [u64; RegisterConsts::INT_REGS_COUNT as usize],
    v: [u64; (RegisterConsts::VEC_REGS_COUNT as usize) * 2],
    flags: [u32; RegisterConsts::FLAGS_COUNT as usize],
    fp_flags: [u32; RegisterConsts::FP_FLAGS_COUNT as usize],
    tpidr_el0: i64,
    tpidr_ro_el0: i64,
    counter: AtomicI32,
    _pad0: i32,
    dispatch_address: u64,
    exclusive_address: u64,
    exclusive_value_low: u64,
    exclusive_value_high: u64,
    running: i32,
    _pad1: i32,
    tpidr2_el0: i64,
    call_depth: i32,
    _pad2: i32,
    debug_precise_pc: u64,
    /// Host base of the guest address space: a guest virtual address `va` maps
    /// to host address `memory_base + va` (so `memory_base == 0` is an identity
    /// mapping). Set by the runtime before executing guest code.
    memory_base: u64,
    /// Anchor host function pointer (`check_synchronization`) used by JIT code
    /// to compute ASLR-independent host helper targets (`host_fn_base + delta`),
    /// making compiled machine code 100% position-independent for native PPTC.
    host_fn_base: u64,
    /// Pointer to the lock-free flat `FastJitTable` (`*const AtomicU64`), or `0`
    /// when native direct-call chaining is inactive (32-bit / diagnostic / tests).
    fast_table_ptr: u64,
    /// Guest virtual base address of `fast_table_ptr`.
    fast_table_base: u64,
    /// Number of 4-byte instruction slots in `fast_table_ptr`.
    fast_table_len: u64,
    /// Pointer to the owning guest thread's `sched_flags: AtomicU32`, or `0`.
    sched_flags_ptr: u64,
    /// Active ARM generic timer frequency (`CNTFRQ_EL0`) cached for fast
    /// readonly JIT loads without an `extern "C"` call.
    cntfrq: u64,
}

// `AtomicI32` must keep the exact 4-byte size and alignment of `i32` so JIT
// field offsets in `NativeCtxStorage` remain bit-identical.
const _: () = assert!(
    std::mem::size_of::<AtomicI32>() == std::mem::size_of::<i32>()
        && std::mem::align_of::<AtomicI32>() == std::mem::align_of::<i32>()
);

/// Manages the native CPU context memory.
///
/// The storage is heap-allocated via `Box` and its address is passed
/// to JIT-compiled guest code.
pub struct NativeContext {
    storage: Box<NativeCtxStorage>,
}

impl NativeContext {
    /// Initial value of the synchronization counter: how many synchronization
    /// points (loop back-edges / supervisor calls / chained calls) JIT'd code
    /// passes between `check_synchronization` host calls.
    pub const MIN_COUNT_FOR_CHECK: i32 = 16_000;

    /// Most native host frames of guest calls JIT'd code nests before it unwinds
    /// to the dispatcher instead. Unwinding gives up every return in progress, so
    /// the limit is high enough for ordinary recursion to stay below it. Frames are
    /// typically a few hundred bytes, which leaves most of the 2 MiB host stack of a
    /// guest thread to the supervisor call handlers that run on top of them.
    pub const MAX_CALL_DEPTH: i32 = 256;

    /// Allocate a new zero-initialized native context.
    #[must_use]
    pub fn new() -> Self {
        // SAFETY: NativeCtxStorage is repr(C) with all-integer types; zero is valid.
        let mut storage: Box<NativeCtxStorage> = unsafe {
            let layout = std::alloc::Layout::new::<NativeCtxStorage>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // The allocation uses `Layout::new::<NativeCtxStorage>()`, so `ptr`
            // is correctly aligned for `NativeCtxStorage`.
            #[allow(clippy::cast_ptr_alignment)]
            Box::from_raw(ptr.cast::<NativeCtxStorage>())
        };
        storage.exclusive_address = u64::MAX;
        // A fresh context is runnable with a full synchronization budget --
        // C# sets both in the `ExecutionContext` constructor
        // (`Running = true; _nativeContext.SetCounter(MinCountForCheck);`,
        // `ExecutionContext.cs:120-122`); this port folds that into the context
        // itself, since the executors here drive the `NativeContext` directly.
        storage.running = 1;
        storage
            .counter
            .store(Self::MIN_COUNT_FOR_CHECK, Ordering::Relaxed);
        storage.host_fn_base = crate::instructions::native_interface::host_fn_anchor();
        storage.cntfrq =
            ryujinx_common::performance_counter::PerformanceCounter::system_tick_frequency();
        Self { storage }
    }

    /// Stop this context's guest execution: JIT'd code returns to the
    /// dispatcher at its next synchronization point (the zeroed counter makes
    /// that point consult [`get_running`](Self::get_running) immediately).
    /// C# `ExecutionContext.StopRunning` (`ExecutionContext.cs:195-200`).
    pub fn stop_running(&self) {
        self.set_running(false);
        self.set_counter(0);
    }

    /// Clear the local exclusive monitor (`LDREX`/`STREX`, `LDXR`/`STXR`) on
    /// exception entry (`SVC`) or thread preemption, matching ARMv7/ARMv8.
    pub fn clear_exclusive_address(&self) {
        self.storage_mut().exclusive_address = u64::MAX;
    }

    /// Raw pointer to the start of the native context storage.
    ///
    /// This pointer is passed to JIT-compiled guest functions.
    #[must_use]
    pub fn base_ptr(&self) -> *mut u8 {
        (&raw const *self.storage).cast_mut().cast::<u8>()
    }

    /// Get the current PC value (debug or dispatch address).
    #[must_use]
    pub fn get_pc(&self, enable_debugging: bool) -> u64 {
        if enable_debugging {
            self.storage().debug_precise_pc
        } else {
            self.storage().dispatch_address
        }
    }

    /// Read an integer register.
    ///
    /// # Panics
    /// Panics if `index >= INT_REGS_COUNT`.
    #[must_use]
    pub fn get_x(&self, index: usize) -> u64 {
        assert!(index < RegisterConsts::INT_REGS_COUNT as usize);
        self.storage().x[index]
    }

    /// Write an integer register.
    ///
    /// # Panics
    /// Panics if `index >= INT_REGS_COUNT`.
    pub fn set_x(&self, index: usize, value: u64) {
        assert!(index < RegisterConsts::INT_REGS_COUNT as usize);
        self.storage_mut().x[index] = value;
    }

    /// Read a vector register as `V128`.
    ///
    /// # Panics
    /// Panics if `index >= VEC_REGS_COUNT`.
    #[must_use]
    pub fn get_v(&self, index: usize) -> V128 {
        assert!(index < RegisterConsts::VEC_REGS_COUNT as usize);
        let s = self.storage();
        V128::from_u64(s.v[index * 2], s.v[index * 2 + 1])
    }

    /// Write a vector register.
    ///
    /// # Panics
    /// Panics if `index >= VEC_REGS_COUNT`.
    pub fn set_v(&self, index: usize, value: V128) {
        assert!(index < RegisterConsts::VEC_REGS_COUNT as usize);
        let s = self.storage_mut();
        s.v[index * 2] = value.get_u64_e0();
        s.v[index * 2 + 1] = value.get_u64_e1();
    }

    /// Read a processor state flag.
    #[must_use]
    pub fn get_pstate_flag(&self, flag: PState) -> bool {
        let idx = flag as usize;
        assert!(idx < RegisterConsts::FLAGS_COUNT as usize);
        self.storage().flags[idx] != 0
    }

    /// Write a processor state flag.
    pub fn set_pstate_flag(&self, flag: PState, value: bool) {
        let idx = flag as usize;
        assert!(idx < RegisterConsts::FLAGS_COUNT as usize);
        self.storage_mut().flags[idx] = u32::from(value);
    }

    /// Read the composite PSTATE value (one bit per flag).
    #[must_use]
    pub fn get_pstate(&self) -> u32 {
        let s = self.storage();
        let mut value = 0u32;
        for (flag, &flag_val) in s
            .flags
            .iter()
            .take(RegisterConsts::FLAGS_COUNT as usize)
            .enumerate()
        {
            if flag_val != 0 {
                value |= 1u32 << flag;
            }
        }
        value
    }

    /// Write the composite PSTATE value (one bit per flag).
    pub fn set_pstate(&self, value: u32) {
        let s = self.storage_mut();
        for (flag, slot) in s
            .flags
            .iter_mut()
            .take(RegisterConsts::FLAGS_COUNT as usize)
            .enumerate()
        {
            let bit = 1u32 << flag;
            *slot = u32::from(value & bit == bit);
        }
    }

    /// Read a floating-point state flag.
    #[must_use]
    pub fn get_fp_state_flag(&self, flag: FpState) -> bool {
        let idx = flag as usize;
        assert!(idx < RegisterConsts::FP_FLAGS_COUNT as usize);
        self.storage().fp_flags[idx] != 0
    }

    /// Write a floating-point state flag.
    pub fn set_fp_state_flag(&self, flag: FpState, value: bool) {
        let idx = flag as usize;
        assert!(idx < RegisterConsts::FP_FLAGS_COUNT as usize);
        self.storage_mut().fp_flags[idx] = u32::from(value);
    }

    /// Read the composite FP state value (masked).
    #[must_use]
    pub fn get_fp_state(&self, mask: u32) -> u32 {
        let s = self.storage();
        let mut value = 0u32;
        for (flag, &flag_val) in s
            .fp_flags
            .iter()
            .take(RegisterConsts::FP_FLAGS_COUNT as usize)
            .enumerate()
        {
            let bit = 1u32 << flag;
            if (mask & bit) == bit && flag_val != 0 {
                value |= bit;
            }
        }
        value
    }

    /// Write the composite FP state value (masked).
    pub fn set_fp_state(&self, value: u32, mask: u32) {
        let s = self.storage_mut();
        for (flag, slot) in s
            .fp_flags
            .iter_mut()
            .take(RegisterConsts::FP_FLAGS_COUNT as usize)
            .enumerate()
        {
            let bit = 1u32 << flag;
            if (mask & bit) == bit {
                *slot = u32::from(value & bit == bit);
            }
        }
    }

    /// Sticky-OR cumulative FPSR exception bits into the guest FPSR storage,
    /// given the raw context base pointer the JIT passes as argument 0.
    ///
    /// The `SoftFloat` helper thunks evaluate in a throwaway [`ExecutionContext`]
    /// and accumulate the exception flags they raise (`IOC`/`DZC`/`OFC`/`UFC`/
    /// `IXC`/`IDC`) into its `fpsr`; this propagates those into the live guest
    /// FPSR so a subsequent `MRS Xt, FPSR` observes them. Bits are only *set*
    /// (never cleared) -- cumulative flags persist until the guest clears them
    /// with `MSR FPSR`. Mirrors C# `SoftFloat`'s `context.Fpsr |= ...`.
    ///
    /// [`ExecutionContext`]: super::ExecutionContext
    ///
    /// # Safety
    ///
    /// `ctx_ptr` must be the live `NativeContext` base pointer for the executing
    /// guest function (JIT argument 0), valid for writes for the duration of the
    /// call. Each `fp_flags` slot is a `u32`, and the storage is allocated with
    /// `NativeCtxStorage` alignment, so the computed slot address is well-aligned.
    pub unsafe fn accumulate_fpsr_exceptions(ctx_ptr: *mut u8, fpsr_bits: u32) {
        let bits = fpsr_bits & Fpsr::MASK.bits();
        if bits == 0 {
            return;
        }
        let flags_offset = offset_of!(NativeCtxStorage, fp_flags);
        // Each set flag is written as the native-endian bytes of `1u32` directly
        // through the `u8` context pointer -- no `u8`->`u32` pointer cast, so the
        // store needs no alignment assumption (the JIT reads the same slot with a
        // native `u32` load; the slot's address is in fact `u32`-aligned).
        let one = 1u32.to_ne_bytes();
        for bit in 0..RegisterConsts::FP_FLAGS_COUNT as usize {
            if bits & (1u32 << bit) != 0 {
                let byte_off = flags_offset + bit * size_of::<u32>();
                // SAFETY: `bit < FP_FLAGS_COUNT`, so `[byte_off, byte_off + 4)`
                // lies within the `fp_flags` array of the context storage.
                unsafe {
                    std::ptr::copy_nonoverlapping(one.as_ptr(), ctx_ptr.add(byte_off), one.len());
                }
            }
        }
    }

    /// Read `TPIDR_EL0`.
    #[must_use]
    pub fn get_tpidr_el0(&self) -> i64 {
        self.storage().tpidr_el0
    }

    /// Write `TPIDR_EL0`.
    pub fn set_tpidr_el0(&self, value: i64) {
        self.storage_mut().tpidr_el0 = value;
    }

    /// Read `TPIDRRO_EL0`.
    #[must_use]
    pub fn get_tpidr_ro_el0(&self) -> i64 {
        self.storage().tpidr_ro_el0
    }

    /// Write `TPIDRRO_EL0`.
    pub fn set_tpidr_ro_el0(&self, value: i64) {
        self.storage_mut().tpidr_ro_el0 = value;
    }

    /// Read `TPIDR2_EL0`.
    #[must_use]
    pub fn get_tpidr2_el0(&self) -> i64 {
        self.storage().tpidr2_el0
    }

    /// Write `TPIDR2_EL0`.
    pub fn set_tpidr2_el0(&self, value: i64) {
        self.storage_mut().tpidr2_el0 = value;
    }

    /// Read the counter.
    #[must_use]
    pub fn get_counter(&self) -> i32 {
        self.storage().counter.load(Ordering::Relaxed)
    }

    /// Write the counter.
    pub fn set_counter(&self, value: i32) {
        self.storage().counter.store(value, Ordering::Relaxed);
    }

    /// Raw pointer to the atomic synchronization counter inside this context.
    ///
    /// Valid for the lifetime of `self`; callers sharing this pointer across
    /// threads must clear their copy before `self` is dropped.
    #[must_use]
    pub fn counter_ptr(&self) -> *const AtomicI32 {
        &raw const self.storage.counter
    }

    /// Read the running flag.
    #[must_use]
    pub fn get_running(&self) -> bool {
        self.storage().running != 0
    }

    /// Write the running flag.
    pub fn set_running(&self, value: bool) {
        self.storage_mut().running = i32::from(value);
    }

    /// Read the call depth: how many native guest call frames are on the host
    /// stack. Always `0` outside JIT'd code.
    #[must_use]
    pub fn call_depth(&self) -> i32 {
        self.storage().call_depth
    }

    /// Reset the call depth to zero.
    pub fn reset_call_depth(&self) {
        self.storage_mut().call_depth = 0;
    }

    /// Compute the byte offset of a register from the context base pointer.
    ///
    /// This is used by the JIT to emit loads/stores at the correct offsets.
    #[must_use]
    pub fn get_register_offset(reg: Register) -> usize {
        // SAFETY: we compute offsets from a dummy value; no actual memory access.
        match reg.reg_type() {
            RegisterType::Integer => {
                assert!((reg.index() as usize) < RegisterConsts::INT_REGS_COUNT as usize);
                offset_of!(NativeCtxStorage, x) + (reg.index() as usize) * size_of::<u64>()
            }
            RegisterType::Vector => {
                assert!((reg.index() as usize) < RegisterConsts::VEC_REGS_COUNT as usize);
                offset_of!(NativeCtxStorage, v) + (reg.index() as usize) * 2 * size_of::<u64>()
            }
            RegisterType::Flag => {
                assert!((reg.index() as usize) < RegisterConsts::FLAGS_COUNT as usize);
                offset_of!(NativeCtxStorage, flags) + (reg.index() as usize) * size_of::<u32>()
            }
            RegisterType::FpFlag => {
                assert!((reg.index() as usize) < RegisterConsts::FP_FLAGS_COUNT as usize);
                offset_of!(NativeCtxStorage, fp_flags) + (reg.index() as usize) * size_of::<u32>()
            }
        }
    }

    /// Byte offset of `TPIDR_EL0` from context base.
    #[must_use]
    pub const fn tpidr_el0_offset() -> usize {
        offset_of!(NativeCtxStorage, tpidr_el0)
    }

    /// Byte offset of `TPIDRRO_EL0` from context base.
    #[must_use]
    pub const fn tpidr_ro_el0_offset() -> usize {
        offset_of!(NativeCtxStorage, tpidr_ro_el0)
    }

    /// Byte offset of `TPIDR2_EL0` from context base.
    #[must_use]
    pub const fn tpidr2_el0_offset() -> usize {
        offset_of!(NativeCtxStorage, tpidr2_el0)
    }

    /// Byte offset of the counter from context base.
    #[must_use]
    pub const fn counter_offset() -> usize {
        offset_of!(NativeCtxStorage, counter)
    }

    /// Byte offset of the guest-address-space `memory_base` from context base.
    /// JIT-generated memory accesses load this and add it to the guest address.
    #[must_use]
    pub const fn memory_base_offset() -> usize {
        offset_of!(NativeCtxStorage, memory_base)
    }

    /// Byte offset of the host helper anchor (`host_fn_base`) from context base.
    #[must_use]
    pub const fn host_fn_base_offset() -> usize {
        offset_of!(NativeCtxStorage, host_fn_base)
    }

    /// Byte offset of `fast_table_ptr` from context base.
    #[must_use]
    pub const fn fast_table_ptr_offset() -> usize {
        offset_of!(NativeCtxStorage, fast_table_ptr)
    }

    /// Byte offset of `fast_table_base` from context base.
    #[must_use]
    pub const fn fast_table_base_offset() -> usize {
        offset_of!(NativeCtxStorage, fast_table_base)
    }

    /// Byte offset of `fast_table_len` from context base.
    #[must_use]
    pub const fn fast_table_len_offset() -> usize {
        offset_of!(NativeCtxStorage, fast_table_len)
    }

    /// Byte offset of `sched_flags_ptr` from context base.
    #[must_use]
    pub const fn sched_flags_ptr_offset() -> usize {
        offset_of!(NativeCtxStorage, sched_flags_ptr)
    }

    /// Byte offset of cached `CNTFRQ_EL0` from context base.
    #[must_use]
    pub const fn cntfrq_offset() -> usize {
        offset_of!(NativeCtxStorage, cntfrq)
    }

    /// Read the cached `CNTFRQ_EL0` frequency for this context.
    #[must_use]
    pub fn get_cntfrq(&self) -> u64 {
        self.storage().cntfrq
    }

    /// Override the cached `CNTFRQ_EL0` frequency for this context.
    pub fn set_cntfrq(&self, freq_hz: u64) {
        self.storage_mut().cntfrq = freq_hz;
    }

    /// Configure the lock-free flat JIT dispatch table for native `BL`/`BLR`
    /// call chaining (`ptr == 0` disables chaining and falls back to the
    /// dispatcher).
    pub fn set_fast_table(&self, ptr: u64, base: u64, len: u64) {
        let s = self.storage_mut();
        s.fast_table_ptr = ptr;
        s.fast_table_base = base;
        s.fast_table_len = len;
    }

    /// Configure the per-thread scheduler preemption flags pointer (`*const AtomicU32`)
    /// checked by native `BL`/`BLR` call chaining so preempted threads yield promptly.
    pub fn set_sched_flags_ptr(&self, ptr: u64) {
        self.storage_mut().sched_flags_ptr = ptr;
    }

    /// The host base of the guest address space.
    #[must_use]
    pub fn memory_base(&self) -> u64 {
        self.storage().memory_base
    }

    /// Set the host base of the guest address space: a guest virtual address
    /// `va` will be accessed at host address `memory_base + va`.
    pub fn set_memory_base(&self, base: u64) {
        self.storage_mut().memory_base = base;
    }

    /// Byte offset of the dispatch address from context base.
    #[must_use]
    pub const fn dispatch_address_offset() -> usize {
        offset_of!(NativeCtxStorage, dispatch_address)
    }

    /// Byte offset of the exclusive address from context base.
    #[must_use]
    pub const fn exclusive_address_offset() -> usize {
        offset_of!(NativeCtxStorage, exclusive_address)
    }

    /// Byte offset of the exclusive value (low 64 bits) from context base.
    #[must_use]
    pub const fn exclusive_value_offset() -> usize {
        offset_of!(NativeCtxStorage, exclusive_value_low)
    }

    /// Byte offset of the running flag from context base.
    #[must_use]
    pub const fn running_offset() -> usize {
        offset_of!(NativeCtxStorage, running)
    }

    /// Byte offset of the debug precise PC from context base.
    #[must_use]
    pub const fn debug_precise_pc_offset() -> usize {
        offset_of!(NativeCtxStorage, debug_precise_pc)
    }

    /// Byte offset of the call depth from context base.
    #[must_use]
    pub const fn call_depth_offset() -> usize {
        offset_of!(NativeCtxStorage, call_depth)
    }

    /// Get a reference to the storage.
    fn storage(&self) -> &NativeCtxStorage {
        &self.storage
    }

    /// Get a mutable reference to the storage.
    ///
    /// We use `&self` (not `&mut self`) to match the C# API where getters/setters
    /// are called on a shared reference. Interior mutability is safe because the
    /// native context is only accessed by the owning thread (JIT code + host
    /// helpers on the same execution thread).
    #[allow(clippy::mut_from_ref)]
    fn storage_mut(&self) -> &mut NativeCtxStorage {
        // SAFETY: The caller ensures single-thread access. The Box pointer
        // is valid for the lifetime of self.
        unsafe { &mut *(&raw const *self.storage).cast_mut() }
    }
}

impl Default for NativeContext {
    fn default() -> Self {
        Self::new()
    }
}
