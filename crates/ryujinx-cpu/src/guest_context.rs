// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bridges the armeilleure CPU state to the kernel's [`GuestContext`].
//!
//! When JIT-compiled guest code executes an `SVC`, the supervisor-call handler
//! needs to read the SVC arguments out of the guest registers, dispatch to the
//! kernel, and write any results back. The kernel expresses that requirement as
//! the [`GuestContext`] trait (register + guest-memory access); this adapter
//! satisfies it from an armeilleure [`NativeContext`] (the live register file)
//! plus a [`MemoryManager`] (the guest address space).
//!
//! This is the M6.1 binding between the JIT (Phase 2) and the kernel (Phase 5).

use armeilleure::memory::MemoryManager;
use armeilleure::state::NativeContext;
use ryujinx_kernel::kernel::GuestContext;

/// A [`GuestContext`] backed by a live armeilleure [`NativeContext`] (registers)
/// and a [`MemoryManager`] (guest memory).
///
/// Register writes go through the `NativeContext`'s interior mutability, so the
/// same backing store the JIT reads/writes is updated -- a value the handler
/// stores in `X0` is visible to guest code that resumes after the `SVC`.
pub struct NativeGuestContext<'a, M: MemoryManager> {
    ctx: &'a NativeContext,
    memory: &'a mut M,
}

impl<'a, M: MemoryManager> NativeGuestContext<'a, M> {
    /// Wrap a register file and a guest address space.
    pub const fn new(ctx: &'a NativeContext, memory: &'a mut M) -> Self {
        Self { ctx, memory }
    }
}

impl<M: MemoryManager> GuestContext for NativeGuestContext<'_, M> {
    fn read_register(&self, index: usize) -> u64 {
        self.ctx.get_x(index)
    }

    fn write_register(&mut self, index: usize, value: u64) {
        self.ctx.set_x(index, value);
    }

    fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut page_mapped = false;
        let mut last_page = u64::MAX;
        for i in 0..len as u64 {
            let Some(addr) = address.checked_add(i) else {
                out.push(0);
                continue;
            };
            let page = addr >> 12;
            if page != last_page {
                page_mapped = self.memory.is_mapped(addr);
                last_page = page;
            }
            out.push(if page_mapped {
                self.memory.read_u8(addr)
            } else {
                0
            });
        }
        out
    }

    fn write_memory(&mut self, address: u64, data: &[u8]) {
        let mut page_mapped = false;
        let mut last_page = u64::MAX;
        for (i, &byte) in data.iter().enumerate() {
            let Some(addr) = address.checked_add(i as u64) else {
                break;
            };
            let page = addr >> 12;
            if page != last_page {
                page_mapped = self.memory.is_mapped(addr);
                last_page = page;
            }
            if page_mapped {
                self.memory.write_u8(addr, byte);
            }
        }
    }

    fn atomic_load_u32(&self, address: u64) -> Option<u32> {
        self.memory.atomic_load_u32(address)
    }

    fn atomic_load_u64(&self, address: u64) -> Option<u64> {
        if (address & 7) != 0 || !self.memory.is_mapped(address) {
            return None;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let val = self.memory.read_u64(address);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Some(val)
    }

    fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
        self.memory.atomic_store_u32(address, value)
    }

    fn atomic_compare_exchange_u32(
        &mut self,
        address: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        self.memory
            .atomic_compare_exchange_u32(address, current, new)
    }
}

#[cfg(test)]
mod tests {
    use super::NativeGuestContext;
    use armeilleure::memory::{MemoryManager, MemoryManagerType};
    use armeilleure::state::{NativeContext, V128};
    use ryujinx_kernel::kernel::GuestContext;

    /// Minimal flat byte-array memory manager for tests (base address 0).
    struct FlatMemory {
        bytes: Vec<u8>,
    }
    impl FlatMemory {
        fn new(size: usize) -> Self {
            Self {
                bytes: vec![0; size],
            }
        }
    }
    impl MemoryManager for FlatMemory {
        fn address_space_bits(&self) -> i32 {
            32
        }
        fn page_table_pointer(&self) -> *const u8 {
            self.bytes.as_ptr()
        }
        fn manager_type(&self) -> MemoryManagerType {
            MemoryManagerType::SoftwarePageTable
        }
        fn read_u8(&self, va: u64) -> u8 {
            self.bytes[va as usize]
        }
        fn read_u16(&self, va: u64) -> u16 {
            u16::from_le_bytes([self.read_u8(va), self.read_u8(va + 1)])
        }
        fn read_u32(&self, va: u64) -> u32 {
            u32::from_le_bytes(core::array::from_fn(|i| self.read_u8(va + i as u64)))
        }
        fn read_u64(&self, va: u64) -> u64 {
            u64::from_le_bytes(core::array::from_fn(|i| self.read_u8(va + i as u64)))
        }
        fn read_v128(&self, va: u64) -> V128 {
            V128::from_u64(self.read_u64(va), self.read_u64(va + 8))
        }
        fn write_u8(&mut self, va: u64, value: u8) {
            self.bytes[va as usize] = value;
        }
        fn write_u16(&mut self, va: u64, value: u16) {
            for (i, b) in value.to_le_bytes().into_iter().enumerate() {
                self.write_u8(va + i as u64, b);
            }
        }
        fn write_u32(&mut self, va: u64, value: u32) {
            for (i, b) in value.to_le_bytes().into_iter().enumerate() {
                self.write_u8(va + i as u64, b);
            }
        }
        fn write_u64(&mut self, va: u64, value: u64) {
            for (i, b) in value.to_le_bytes().into_iter().enumerate() {
                self.write_u8(va + i as u64, b);
            }
        }
        fn write_v128(&mut self, va: u64, value: V128) {
            self.write_u64(va, value.get_u64_e0());
            self.write_u64(va + 8, value.get_u64_e1());
        }
        fn is_mapped(&self, va: u64) -> bool {
            (va as usize) < self.bytes.len()
        }
        fn signal_memory_tracking(&self, _va: u64, _size: u64, _write: bool) {}
    }

    #[test]
    fn registers_round_trip_through_native_context() {
        let ctx = NativeContext::new();
        let mut mem = FlatMemory::new(0x100);
        let mut gctx = NativeGuestContext::new(&ctx, &mut mem);

        gctx.write_register(0, 0xDEAD_BEEF);
        gctx.write_register(7, 42);
        assert_eq!(gctx.read_register(0), 0xDEAD_BEEF);
        assert_eq!(gctx.read_register(7), 42);
        // Writes hit the underlying NativeContext, not a copy.
        assert_eq!(ctx.get_x(0), 0xDEAD_BEEF);
    }

    #[test]
    fn memory_round_trips_through_manager() {
        let ctx = NativeContext::new();
        let mut mem = FlatMemory::new(0x100);
        let mut gctx = NativeGuestContext::new(&ctx, &mut mem);

        gctx.write_memory(0x10, &[1, 2, 3, 4]);
        assert_eq!(gctx.read_memory(0x10, 4), vec![1, 2, 3, 4]);
    }

    /// Reader over a slice of instruction words based at `base`.
    fn reader(base: u64, words: &'static [u32]) -> impl Fn(u64) -> Option<u32> {
        move |addr: u64| {
            let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
            words.get(index).copied()
        }
    }

    /// The M6.1 capstone: a JIT-compiled guest executes `SVC`, which traps into
    /// the kernel's `handle_svc` through `NativeGuestContext`, and the kernel's
    /// result is visible in the guest register file.
    #[test]
    fn jit_guest_svc_drives_kernel() {
        use armeilleure::instructions::{
            clear_supervisor_call_handler, set_supervisor_call_handler,
        };
        use armeilleure::translation::Translator;
        use ryujinx_kernel::kernel::{KernelContext, svc};
        use ryujinx_kernel::process::KProcessCapabilities;

        // Guest at 0x8000_0000:  SVC #0x1E  (svcGetSystemTick)
        //   0xD400_0001 | (0x1E << 5) = 0xD400_03C1
        const CODE: [u32; 1] = [0xD400_03C1];

        // Kernel with a process (all SVCs permitted) and a started main thread.
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xff);
        let pid = kernel
            .create_process(0x0100_0000_0000_8000, "App", caps)
            .expect("create process");
        let tid = kernel.create_thread(pid, "main", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(tid);

        // Guest register file and a flat address space.
        let ctx = NativeContext::new();
        let mut mem = FlatMemory::new(0x1000);

        // The supervisor handler bridges the SVC to the kernel: it wraps the
        // live register file + memory in a NativeGuestContext and dispatches.
        let kernel_ptr: *mut KernelContext = &raw mut kernel;
        let mem_ptr: *mut FlatMemory = &raw mut mem;
        let ctx_ptr: *const NativeContext = &raw const ctx;
        set_supervisor_call_handler(Box::new(move |_addr, imm| {
            // SAFETY: `kernel`, `mem` and `ctx` all outlive the `execute` call
            // below; the handler runs synchronously on this thread with no
            // reentrancy, so these `&mut`/`&` accesses never overlap.
            let kernel = unsafe { &mut *kernel_ptr };
            let mem = unsafe { &mut *mem_ptr };
            let ctx = unsafe { &*ctx_ptr };
            let mut gctx = NativeGuestContext::new(ctx, mem);
            #[allow(clippy::cast_sign_loss)]
            kernel
                .handle_svc(imm as u32, &mut gctx, tid)
                .expect("kernel services SVC");
        }));

        let translator = Translator::new();
        let func = translator
            .translate(0x8000_0000, true, reader(0x8000_0000, &CODE))
            .expect("translate guest");

        // SAFETY: compiled with the guest ABI; `ctx` is live for the call.
        let next_pc = unsafe { func.execute(ctx.base_ptr()) };
        clear_supervisor_call_handler();

        // GetSystemTick returns the monotonic 19.2 MHz system tick in X0.
        assert_eq!(svc::GET_SYSTEM_TICK, 0x1E);
        assert!(ctx.get_x(0) > 0, "kernel's GetSystemTick result is in X0");
        assert_eq!(next_pc, 0x8000_0004, "block returns the PC after the SVC");
    }

    /// M6.4: two JIT-compiled guest threads synchronize through the kernel via
    /// the faithful Horizon mutex protocol. The mutex owner lives in the guest
    /// lock word (acquired/released by the userspace CAS fast path); the kernel
    /// is only asked to arbitrate on contention. `svcArbitrateLock` blocks B
    /// *only* while the lock word still names the owner with the has-listeners
    /// bit; `svcArbitrateUnlock` hands the lock to B (writing B's tag into the
    /// word) and wakes it. Both SVCs are issued by real JIT'd guest code.
    #[test]
    fn jit_guest_threads_synchronize_via_arbiter() {
        use crate::FlatAddressSpace;
        use armeilleure::instructions::{
            clear_supervisor_call_handler, set_supervisor_call_handler,
        };
        use armeilleure::memory::MemoryManager;
        use armeilleure::translation::Translator;
        use ryujinx_kernel::kernel::{KernelContext, svc};
        use ryujinx_kernel::process::KProcessCapabilities;
        use ryujinx_kernel::threading::ThreadSchedState;

        const MUTEX: u64 = 0x8000_0000;
        const HAS_LISTENERS: u32 = 0x4000_0000;
        // SVC #0x1A (ArbitrateLock): 0xD400_0001 | (0x1A << 5) = 0xD400_0341
        // SVC #0x1B (ArbitrateUnlock): 0xD400_0001 | (0x1B << 5) = 0xD400_0361
        const LOCK: [u32; 1] = [0xD400_0341];
        const UNLOCK: [u32; 1] = [0xD400_0361];

        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xff);
        let pid = kernel
            .create_process(0x0100_0000_0000_8000, "App", caps)
            .expect("create process");
        let tid_a = kernel.create_thread(pid, "A", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        let tid_b = kernel.create_thread(pid, "B", 0x8001_0000, 0, 0x9001_0000, 44, 0);
        kernel.start_thread(tid_a);
        kernel.start_thread(tid_b);
        // A's and B's mutex tags (their live thread handles, as written into the word).
        let a_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, tid_a)
                .expect("handle A")
                .to_ne_bytes(),
        );
        let b_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, tid_b)
                .expect("handle B")
                .to_ne_bytes(),
        );

        let ctx = NativeContext::new();
        let mut mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        let translator = Translator::new();

        let kernel_ptr: *mut KernelContext = &raw mut kernel;
        let mem_ptr: *mut FlatAddressSpace = &raw mut mem;
        let ctx_ptr: *const NativeContext = &raw const ctx;

        // Run one SVC-issuing guest block under thread `tid`.
        let run_svc = |code_addr: u64, code: &'static [u32], tid: u32| {
            set_supervisor_call_handler(Box::new(move |_addr, imm| {
                // SAFETY: kernel/mem/ctx outlive this synchronous call.
                let kernel = unsafe { &mut *kernel_ptr };
                let mem = unsafe { &mut *mem_ptr };
                let ctx = unsafe { &*ctx_ptr };
                let mut g = NativeGuestContext::new(ctx, mem);
                #[allow(clippy::cast_sign_loss)]
                kernel.handle_svc(imm as u32, &mut g, tid).expect("svc");
            }));
            let func = translator
                .translate(code_addr, true, reader(code_addr, code))
                .expect("translate");
            // SAFETY: matching guest ABI; ctx live.
            unsafe { func.execute(ctx.base_ptr()) };
            clear_supervisor_call_handler();
        };

        assert_eq!(svc::ARBITRATE_LOCK, 0x1A);
        assert_eq!(svc::ARBITRATE_UNLOCK, 0x1B);

        // -- Deadlock-regression case: the owner already released the mutex
        //    (lock word = 0) by the time B's ArbitrateLock reaches the kernel.
        //    The word no longer names A, so B must NOT block -- it returns to
        //    retry its userspace CAS. (The old kernel-owned model blocked here,
        //    which froze the boot.) --
        mem.write_u32(MUTEX, 0);
        ctx.set_x(0, u64::from(a_tag));
        ctx.set_x(1, MUTEX);
        ctx.set_x(2, u64::from(b_tag));
        run_svc(0x1000, &LOCK, tid_b);
        assert_eq!(
            kernel.thread(tid_b).expect("B").sched_state,
            ThreadSchedState::RUNNING,
            "B does not block when the lock word no longer names the owner"
        );

        // -- Contended case: A holds the mutex and B's failed userspace CAS set
        //    the has-listeners bit, so the word is `a_tag | HasListeners`. B's
        //    ArbitrateLock now blocks. --
        mem.write_u32(MUTEX, a_tag | HAS_LISTENERS);
        ctx.set_x(0, u64::from(a_tag));
        ctx.set_x(1, MUTEX);
        ctx.set_x(2, u64::from(b_tag));
        run_svc(0x1000, &LOCK, tid_b);
        assert_eq!(
            kernel.thread(tid_b).expect("B").sched_state,
            ThreadSchedState::PAUSED,
            "B blocks while the lock word names A with the has-listeners bit"
        );

        // -- A releases: ArbitrateUnlock hands the mutex to B (writing B's tag
        //    into the word, has-listeners clear since no waiters remain) and
        //    wakes it. --
        ctx.set_x(0, MUTEX);
        run_svc(0x2000, &UNLOCK, tid_a);
        assert_eq!(
            kernel.thread(tid_b).expect("B").sched_state,
            ThreadSchedState::RUNNING,
            "B is woken and granted the mutex by A's svcArbitrateUnlock"
        );
        assert_eq!(
            mem.read_u32(MUTEX),
            b_tag,
            "the kernel wrote B's tag into the guest lock word on handoff"
        );
    }
}
