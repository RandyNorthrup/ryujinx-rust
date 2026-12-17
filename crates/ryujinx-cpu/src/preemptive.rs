// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Preemptive multi-host-thread guest execution (M6.4).
//!
//! Each guest thread runs on its own OS thread, executing JIT-compiled guest
//! code. The `KernelContext` is shared behind an `Arc<Mutex<..>>`; supervisor
//! calls are serialized through it. A guest `svcArbitrateLock` on a contended
//! mutex blocks by *parking the host thread* (after the kernel deschedules the
//! guest thread); the owner's `svcArbitrateUnlock` hands the lock to the next
//! waiter and *unparks* its host thread. This is real preemptive concurrency,
//! exercised by the test below: many threads increment a shared guest counter
//! under a guest mutex with no lost updates.
//!
//! The mechanism lives here; the reusable helper is [`run_guest_threads`].

use std::collections::HashMap;
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, Thread};
use std::time::Duration;

use armeilleure::instructions::{clear_supervisor_call_handler, set_supervisor_call_handler};
use armeilleure::state::NativeContext;
use armeilleure::translation::Translator;
use ryujinx_kernel::kernel::{KernelContext, svc};
use ryujinx_kernel::threading::{KTimeManager, ThreadId, ThreadSchedState};

/// Registry of running guest threads' host [`Thread`] handles, keyed by guest
/// thread id, used to unpark a waiter when it is granted a mutex.
type ParkRegistry = Arc<Mutex<HashMap<ThreadId, Thread>>>;

/// Per-guest-thread setup for [`run_guest_threads`].
pub struct GuestThreadSpec {
    /// Kernel thread id (created via `KernelContext::create_thread`).
    pub tid: ThreadId,
    /// Entry address of the guest code.
    pub entry: u64,
    /// Initial integer registers `X0..=X30` (others default to 0).
    pub registers: Vec<(usize, u64)>,
}

/// Run each guest thread on its own OS thread until its code returns.
///
/// All threads share `kernel` and the guest address space identified by
/// `memory_base`; `read` fetches guest instruction words (the same image for
/// every thread here). Blocking `svcArbitrateLock` parks the host thread;
/// `svcArbitrateUnlock` unparks the granted waiter. Returns once all guest
/// threads have finished.
///
/// # Panics
///
/// Panics if a guest thread's code fails to translate.
pub fn run_guest_threads(
    kernel: &Arc<Mutex<KernelContext>>,
    memory_base: u64,
    specs: Vec<GuestThreadSpec>,
    read: impl Fn(u64) -> Option<u32> + Clone + Send + 'static,
) {
    let registry: ParkRegistry = Arc::new(Mutex::new(HashMap::new()));
    let barrier = Arc::new(Barrier::new(specs.len()));

    // A `KTimeManager` wakes condvar waiters whose finite timeout elapses before a
    // signal: its worker marks the thread runnable (`condvar_timeout`) and unparks
    // the host thread -- the CPU-runtime half of the kernel's future-invocation
    // timer.
    let time_manager = {
        let kernel = kernel.clone();
        let registry = registry.clone();
        Arc::new(KTimeManager::new_with_generation(move |tid, generation| {
            let timed_out = kernel
                .lock()
                .expect("kernel")
                .condvar_timeout_for_generation(tid, generation);
            if timed_out {
                if let Some(handle) = registry.lock().expect("registry").get(&tid) {
                    handle.unpark();
                }
            }
        }))
    };

    let handles: Vec<_> = specs
        .into_iter()
        .map(|spec| {
            let kernel = kernel.clone();
            let registry = registry.clone();
            let barrier = barrier.clone();
            let read = read.clone();
            let time_manager = Arc::clone(&time_manager);
            thread::spawn(move || {
                run_one_thread(
                    &kernel,
                    memory_base,
                    &spec,
                    &registry,
                    &barrier,
                    &time_manager,
                    read,
                );
            })
        })
        .collect();

    for h in handles {
        h.join().expect("guest host thread panicked");
    }
    // `time_manager` drops here, after every guest thread has finished, stopping
    // and joining its worker.
}

fn run_one_thread(
    kernel: &Arc<Mutex<KernelContext>>,
    memory_base: u64,
    spec: &GuestThreadSpec,
    registry: &ParkRegistry,
    barrier: &Barrier,
    time_manager: &Arc<KTimeManager>,
    read: impl Fn(u64) -> Option<u32>,
) {
    let ctx = NativeContext::new();
    ctx.set_memory_base(memory_base);
    for &(reg, val) in &spec.registers {
        ctx.set_x(reg, val);
    }

    // Publish our host-thread handle so other threads can unpark us, then wait
    // until everyone is registered (so an early unlock always finds its target).
    registry
        .lock()
        .expect("registry")
        .insert(spec.tid, thread::current());
    barrier.wait();

    let tid = spec.tid;
    let kernel_for_handler = kernel.clone();
    let registry_for_handler = registry.clone();
    let time_manager_for_handler = Arc::clone(time_manager);
    let ctx_ptr: *const NativeContext = &raw const ctx;

    set_supervisor_call_handler(Box::new(move |_addr, imm| {
        // SAFETY: `ctx` is alive on this thread for the whole `execute` call.
        let ctx = unsafe { &*ctx_ptr };
        #[allow(clippy::cast_sign_loss)]
        match imm as u32 {
            svc::ARBITRATE_LOCK => {
                let address = ctx.get_x(1);
                let acquired = {
                    let mut k = kernel_for_handler.lock().expect("kernel");
                    k.arbitrate_lock(address, tid)
                };
                // Blocked: park until another thread's unlock hands us the mutex.
                if !acquired {
                    park_until_runnable(&kernel_for_handler, tid);
                }
            }
            svc::ARBITRATE_UNLOCK => {
                let address = ctx.get_x(0);
                let woken = {
                    let mut k = kernel_for_handler.lock().expect("kernel");
                    k.arbitrate_unlock(address, tid)
                };
                if let Some(woken) = woken {
                    unpark(&registry_for_handler, woken);
                }
            }
            svc::WAIT_PROCESS_WIDE_KEY_ATOMIC => {
                condvar_wait_and_park(&kernel_for_handler, &time_manager_for_handler, ctx, tid);
            }
            svc::SIGNAL_PROCESS_WIDE_KEY => {
                condvar_signal_and_unpark(&kernel_for_handler, &registry_for_handler, ctx);
            }
            _ => {}
        }
    }));

    let translator = Translator::new();
    let func = translator
        .translate_function(spec.entry, true, &read)
        .expect("translate guest");
    // SAFETY: matching guest ABI; `ctx` is live for the call.
    unsafe { func.execute(ctx.base_ptr()) };

    clear_supervisor_call_handler();
}

/// Park the current host thread until the kernel marks guest thread `tid`
/// runnable again (woken by another thread's signal/unlock, or by the timer).
fn park_until_runnable(kernel: &Arc<Mutex<KernelContext>>, tid: ThreadId) {
    loop {
        thread::park();
        let k = kernel.lock().expect("kernel");
        if k.thread(tid)
            .is_some_and(|t| t.sched_state == ThreadSchedState::RUNNING)
        {
            break;
        }
    }
}

/// Unpark the host thread running guest thread `tid`, if it is registered.
fn unpark(registry: &ParkRegistry, tid: ThreadId) {
    if let Some(handle) = registry.lock().expect("registry").get(&tid) {
        handle.unpark();
    }
}

/// Service `svcWaitProcessWideKeyAtomic`: register on the condition variable and,
/// for a non-zero `x3` timeout, park the host thread until a signal -- or, for a
/// finite timeout, the [`KTimeManager`] -- wakes it; write the `Success`/
/// `TimedOut` wait result into `x0`.
fn condvar_wait_and_park(
    kernel: &Arc<Mutex<KernelContext>>,
    time_manager: &KTimeManager,
    ctx: &NativeContext,
    tid: ThreadId,
) {
    let mutex = ctx.get_x(0);
    let cond_var = ctx.get_x(1);
    let tag = u32::try_from(ctx.get_x(2) & 0xFFFF_FFFF).unwrap_or(0);
    // `x3` timeout (ns): 0 = don't block, < 0 = wait forever, > 0 = wait with a deadline.
    let timeout = i64::from_ne_bytes(ctx.get_x(3).to_ne_bytes());
    let wait_gen = {
        let mut k = kernel.lock().expect("kernel");
        k.condvar_wait(mutex, cond_var, tag, tid, timeout);
        if timeout > 0 {
            Some(k.current_wait_generation(tid))
        } else {
            None
        }
    };
    if let Some(wait_gen) = wait_gen {
        let ns = u64::try_from(timeout).unwrap_or(u64::MAX);
        time_manager.schedule_future_invocation_gen(tid, wait_gen, Duration::from_nanos(ns));
    }
    if timeout != 0 {
        park_until_runnable(kernel, tid);
        if timeout > 0 {
            time_manager.unschedule_future_invocation(tid);
        }
    }
    let result = kernel.lock().expect("kernel").take_condvar_result(tid);
    ctx.set_x(0, u64::from(result));
}

/// Service `svcSignalProcessWideKey`: wake up to `x1` condvar waiters on the `x0`
/// address and unpark their parked host threads.
fn condvar_signal_and_unpark(
    kernel: &Arc<Mutex<KernelContext>>,
    registry: &ParkRegistry,
    ctx: &NativeContext,
) {
    let address = ctx.get_x(0);
    let count = i32::from_ne_bytes(
        u32::try_from(ctx.get_x(1) & 0xFFFF_FFFF)
            .unwrap_or(0)
            .to_ne_bytes(),
    );
    let woken = {
        let mut k = kernel.lock().expect("kernel");
        k.condvar_signal(address, count).0
    };
    for w in woken {
        unpark(registry, w);
    }
    ctx.set_x(0, 0);
}

#[cfg(test)]
mod tests {
    use super::{GuestThreadSpec, run_guest_threads};
    use crate::HostMappedAddressSpace;
    use armeilleure::memory::MemoryManager;
    use ryujinx_kernel::kernel::KernelContext;
    use ryujinx_kernel::memory::KMemoryPermission;
    use std::sync::{Arc, Mutex};

    /// Guest loop incrementing `[X21]` `X19` times under the mutex at `X20`:
    /// ```text
    /// loop: CBZ  X19, done       ; 0xB400_0173  (+0x2C)
    ///       ORR  X1, XZR, X20    ; 0xAA14_03E1  (MOV X1, X20 = mutex addr)
    ///       SVC  #0x1A           ; 0xD400_0341  (arbitrate lock)
    ///       LDR  X0, [X21]       ; 0xF940_02A0
    ///       ADD  X0, X0, #1      ; 0x9100_0400
    ///       STR  X0, [X21]       ; 0xF900_02A0
    ///       ORR  X0, XZR, X20    ; 0xAA14_03E0  (MOV X0, X20)
    ///       MOVZ X1, #1          ; 0xD280_0021
    ///       SVC  #0x1B           ; 0xD400_0361  (arbitrate unlock)
    ///       SUB  X19, X19, #1    ; 0xD100_0673
    ///       B    loop            ; 0x17FF_FFF6  (-0x28)
    /// done: RET                  ; 0xD65F_03C0
    /// ```
    const COUNTER_LOOP: [u32; 12] = [
        0xB400_0173,
        0xAA14_03E1,
        0xD400_0341,
        0xF940_02A0,
        0x9100_0400,
        0xF900_02A0,
        0xAA14_03E0,
        0xD280_0021,
        0xD400_0361,
        0xD100_0673,
        0x17FF_FFF6,
        0xD65F_03C0,
    ];

    #[test]
    fn many_threads_increment_shared_counter_under_mutex() {
        const ENTRY: u64 = 0x9000_0000;
        const THREADS: usize = 4;
        const ITERS: u64 = 200;

        // Shared guest address space; the counter and mutex live on one page.
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        let mutex_addr = base;
        let counter_addr = base + 0x40;
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map page");
        // Pre-touch (commit) the page and zero the counter from the main thread,
        // so guest threads never fault concurrently on first access.
        space.write_u64(counter_addr, 0);
        let memory_base = space.native_memory_base();

        // Kernel + a process + one started thread per host thread.
        let kernel = {
            let mut k = KernelContext::new(4);
            let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
            caps.svc_access_mask.fill(0xff);
            let pid = k
                .create_process(0x0100_0000_0000_8000, "App", caps)
                .expect("process");
            let specs: Vec<GuestThreadSpec> = (0..THREADS)
                .map(|i| {
                    #[allow(clippy::cast_possible_truncation)]
                    let tid =
                        k.create_thread(pid, "w", ENTRY, 0, 0x9100_0000 + i as u64 * 0x1000, 44, 0);
                    k.start_thread(tid);
                    GuestThreadSpec {
                        tid,
                        entry: ENTRY,
                        registers: vec![(19, ITERS), (20, mutex_addr), (21, counter_addr), (30, 0)],
                    }
                })
                .collect();
            (Arc::new(Mutex::new(k)), specs)
        };
        let (kernel, specs) = kernel;

        run_guest_threads(&kernel, memory_base, specs, move |a: u64| {
            usize::try_from(a.checked_sub(ENTRY)? / 4)
                .ok()
                .and_then(|idx| COUNTER_LOOP.get(idx).copied())
        });

        // Every increment under the mutex is serialized: no lost updates.
        assert_eq!(
            space.read_u64(counter_addr),
            THREADS as u64 * ITERS,
            "shared counter reflects all {THREADS}x{ITERS} mutex-protected increments"
        );
    }

    /// A consumer that parks on a process-wide condition variable
    /// (`svcWaitProcessWideKeyAtomic`) is woken by a *concurrent* producer's
    /// `svcSignalProcessWideKey`. This is the case the single-threaded cooperative
    /// executor deadlocks on (the producer can't run while the consumer is
    /// parked); on the host-thread model the producer runs on its own OS thread,
    /// so the consumer is woken and the program completes.
    #[test]
    fn condvar_wakes_a_parked_consumer_across_host_threads() {
        const ENTRY: u64 = 0x9000_0000;
        const PRODUCER_ENTRY: u64 = ENTRY + 0x100;
        const PRODUCER_WORD: usize = 0x100 / 4;

        // consumer: WAIT(x0=mutex,x1=condvar,x2=tag,x3=timeout); [x4] = 1; return
        const CONSUMER: [u32; 4] = [
            0xD400_0381, // SVC  #0x1C  (WaitProcessWideKeyAtomic)
            0xD280_0025, // MOVZ x5, #1
            0xF900_0085, // STR  x5, [x4]   (result = 1)
            0xD65F_03C0, // RET
        ];
        // producer: loop { x0=condvar; x1=1; SIGNAL; if [x4]==0 repeat } return
        const PRODUCER: [u32; 6] = [
            0xAA06_03E0, // ORR  x0, xzr, x6  (x0 = condvar)
            0xD280_0021, // MOVZ x1, #1       (count = 1)
            0xD400_03A1, // SVC  #0x1D        (SignalProcessWideKey)
            0xF940_0087, // LDR  x7, [x4]     (x7 = result)
            0xB4FF_FF87, // CBZ  x7, -0x10    (loop while result == 0)
            0xD65F_03C0, // RET
        ];

        // One shared page holds the mutex, the condvar word, and the result.
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        let mutex_addr = base;
        let cond_var_addr = base + 0x8;
        let result_addr = base + 0x40;
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map page");
        space.write_u64(result_addr, 0);
        let memory_base = space.native_memory_base();

        let tag = 0x2000_0001u64;
        let (kernel, specs) = {
            let mut k = KernelContext::new(4);
            let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
            caps.svc_access_mask.fill(0xff);
            let pid = k
                .create_process(0x0100_0000_0000_8000, "App", caps)
                .expect("process");
            let consumer = k.create_thread(pid, "consumer", ENTRY, 0, 0x9100_0000, 44, 0);
            let producer = k.create_thread(pid, "producer", PRODUCER_ENTRY, 0, 0x9101_0000, 44, 0);
            k.start_thread(consumer);
            k.start_thread(producer);
            let specs = vec![
                GuestThreadSpec {
                    tid: consumer,
                    entry: ENTRY,
                    registers: vec![
                        (0, mutex_addr),
                        (1, cond_var_addr),
                        (2, tag),
                        (3, u64::MAX), // infinite timeout: wait for the signal, not a deadline
                        (4, result_addr),
                        (30, 0),
                    ],
                },
                GuestThreadSpec {
                    tid: producer,
                    entry: PRODUCER_ENTRY,
                    registers: vec![(6, cond_var_addr), (4, result_addr), (30, 0)],
                },
            ];
            (Arc::new(Mutex::new(k)), specs)
        };

        run_guest_threads(&kernel, memory_base, specs, move |a: u64| {
            let idx = usize::try_from(a.checked_sub(ENTRY)? / 4).ok()?;
            if idx < CONSUMER.len() {
                CONSUMER.get(idx).copied()
            } else {
                PRODUCER.get(idx.checked_sub(PRODUCER_WORD)?).copied()
            }
        });

        // The consumer only writes the result *after* its WAIT returns -- i.e.
        // after the concurrent producer's SIGNAL woke and unparked it.
        assert_eq!(
            space.read_u64(result_addr),
            1,
            "the parked condvar consumer was woken by the concurrent producer"
        );
    }

    /// A consumer that waits on a condition variable with a *finite* timeout and
    /// no signal is woken by the `KTimeManager` once the deadline elapses, with a
    /// `TimedOut` result -- proving the timeout path with no producer at all.
    #[test]
    fn condvar_wait_times_out_when_no_signal_arrives() {
        const ENTRY: u64 = 0x9000_0000;
        // waiter: x0 = WAIT(...); [x4] = x0 (the wait result); return
        const WAITER: [u32; 3] = [
            0xD400_0381, // SVC  #0x1C  (WaitProcessWideKeyAtomic)
            0xF900_0080, // STR  x0, [x4]   (result word = the wait's result register)
            0xD65F_03C0, // RET
        ];

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        let mutex_addr = base;
        let cond_var_addr = base + 0x8;
        let result_addr = base + 0x40;
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map page");
        space.write_u64(result_addr, 0xDEAD); // sentinel, overwritten by the wait result
        let memory_base = space.native_memory_base();

        let timeout_ns: u64 = 30_000_000; // 30 ms deadline, no signaller
        let (kernel, specs) = {
            let mut k = KernelContext::new(4);
            let mut caps = ryujinx_kernel::process::KProcessCapabilities::default();
            caps.svc_access_mask.fill(0xff);
            let pid = k
                .create_process(0x0100_0000_0000_8000, "App", caps)
                .expect("process");
            let waiter = k.create_thread(pid, "waiter", ENTRY, 0, 0x9100_0000, 44, 0);
            k.start_thread(waiter);
            let specs = vec![GuestThreadSpec {
                tid: waiter,
                entry: ENTRY,
                registers: vec![
                    (0, mutex_addr),
                    (1, cond_var_addr),
                    (2, 0x2000_0001),
                    (3, timeout_ns),
                    (4, result_addr),
                    (30, 0),
                ],
            }];
            (Arc::new(Mutex::new(k)), specs)
        };

        run_guest_threads(&kernel, memory_base, specs, move |a: u64| {
            let idx = usize::try_from(a.checked_sub(ENTRY)? / 4).ok()?;
            WAITER.get(idx).copied()
        });

        // The wait returned (overwrote the sentinel) with a non-Success result --
        // i.e. the `KTimeManager` woke it with TimedOut after the deadline.
        let result = space.read_u64(result_addr);
        assert_ne!(result, 0xDEAD, "the wait returned instead of hanging");
        assert_ne!(result, 0, "a timed-out wait returns TimedOut, not Success");
    }
}
