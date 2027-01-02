// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The kernel context: processes, threads, events, the scheduler, the address
//! arbiter, and SVC dispatch. A focused port of C# `KernelContext` +
//! `Syscall`/`SyscallHandler`.
//!
//! SVCs whose subsystems exist here are implemented and capability-checked;
//! those that depend on the per-process page-table backend (Phase 6) or on
//! services (Phase 7) are routed to a clear `NotImplemented`. The guest CPU is
//! abstracted behind [`GuestContext`] (the real JIT binds in Phase 6).
//!
//! SVC arguments/handles come from guest registers and are bounded reinterprets,
//! so the integer casts below cannot lose information in practice.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use parking_lot::Mutex as PlMutex;

use crate::memory::{
    KCodeMemory, KMemoryManager, KMemoryPermission, KMemoryRegionManager, KPageList, KPageTable,
    KSharedMemory, KTransferMemory, MemoryAttribute, MemoryState, PAGE_SIZE, PageTableBackend,
};
use crate::process::process::ProcessMemoryAccounting;
use crate::process::{
    KObjectId, KProcess, KProcessCapabilities, ProcessState, SELF_PROCESS_HANDLE,
    SELF_THREAD_HANDLE,
};
use crate::threading::fast_collections::{FastIntMap, FastIntSet, InlineWaiters};
use crate::threading::wait_result::WaitKind;
use crate::threading::{
    ArbitrationType, KAddressArbiter, KEvent, KScheduler, KThread, PRIORITIES_COUNT, SyncTable,
    ThreadId, ThreadSchedState, WaitResultSlot,
};

/// `svcCreateThread` cpuid sentinel meaning "use the process's default core"
/// (`nn::svc::IdealCoreUseProcessValue`).
const IDEAL_CORE_USE_PROCESS_VALUE: i32 = -2;

/// `svcSetThreadCoreMask` cpuid sentinel meaning "no preferred core"
/// (`nn::svc::IdealCoreDontCare`); the assigned core is derived from the affinity.
const IDEAL_CORE_DONT_CARE: i32 = -1;

/// `svcSetThreadCoreMask` cpuid sentinel meaning "do not change the preferred
/// core" (`nn::svc::IdealCoreDontUpdate`); only the affinity mask is applied.
const IDEAL_CORE_DONT_UPDATE: i32 = -3;

/// SVC numbers (the `[Svc(0x..)]` ids from C# `Syscall`).
pub mod svc {
    /// `svcSetHeapSize`.
    pub const SET_HEAP_SIZE: u32 = 0x01;
    /// `svcSetMemoryPermission`.
    pub const SET_MEMORY_PERMISSION: u32 = 0x02;
    /// `svcSetMemoryAttribute`.
    pub const SET_MEMORY_ATTRIBUTE: u32 = 0x03;
    /// `svcMapMemory`.
    pub const MAP_MEMORY: u32 = 0x04;
    /// `svcUnmapMemory`.
    pub const UNMAP_MEMORY: u32 = 0x05;
    /// `svcCreateTransferMemory`.
    pub const CREATE_TRANSFER_MEMORY: u32 = 0x15;
    /// `svcQueryMemory`.
    pub const QUERY_MEMORY: u32 = 0x06;
    /// `svcExitProcess`.
    pub const EXIT_PROCESS: u32 = 0x07;
    /// `svcCreateThread`.
    pub const CREATE_THREAD: u32 = 0x08;
    /// `svcStartThread`.
    pub const START_THREAD: u32 = 0x09;
    /// `svcExitThread`.
    pub const EXIT_THREAD: u32 = 0x0A;
    /// `svcSleepThread`.
    pub const SLEEP_THREAD: u32 = 0x0B;
    /// `svcGetThreadPriority`.
    pub const GET_THREAD_PRIORITY: u32 = 0x0C;
    /// `svcSetThreadPriority`.
    pub const SET_THREAD_PRIORITY: u32 = 0x0D;
    /// `svcGetThreadCoreMask`.
    pub const GET_THREAD_CORE_MASK: u32 = 0x0E;
    /// `svcSetThreadCoreMask`.
    pub const SET_THREAD_CORE_MASK: u32 = 0x0F;
    /// `svcGetCurrentProcessorNumber`.
    pub const GET_CURRENT_PROCESSOR_NUMBER: u32 = 0x10;
    /// `svcCreateSession`.
    pub const CREATE_SESSION: u32 = 0x40;
    /// `svcCreateCodeMemory`.
    pub const CREATE_CODE_MEMORY: u32 = 0x4B;
    /// `svcControlCodeMemory`.
    pub const CONTROL_CODE_MEMORY: u32 = 0x4C;
    /// `svcSignalEvent`.
    pub const SIGNAL_EVENT: u32 = 0x11;
    /// `svcClearEvent`.
    pub const CLEAR_EVENT: u32 = 0x12;
    /// `svcCloseHandle`.
    pub const CLOSE_HANDLE: u32 = 0x16;
    /// `svcResetSignal`.
    pub const RESET_SIGNAL: u32 = 0x17;
    /// `svcWaitSynchronization`.
    pub const WAIT_SYNCHRONIZATION: u32 = 0x18;
    /// `svcCancelSynchronization`.
    pub const CANCEL_SYNCHRONIZATION: u32 = 0x19;
    /// `svcArbitrateLock`.
    pub const ARBITRATE_LOCK: u32 = 0x1A;
    /// `svcArbitrateUnlock`.
    pub const ARBITRATE_UNLOCK: u32 = 0x1B;
    /// `svcWaitProcessWideKeyAtomic`.
    pub const WAIT_PROCESS_WIDE_KEY_ATOMIC: u32 = 0x1C;
    /// `svcSignalProcessWideKey`.
    pub const SIGNAL_PROCESS_WIDE_KEY: u32 = 0x1D;
    /// `svcGetSystemTick`.
    pub const GET_SYSTEM_TICK: u32 = 0x1E;
    /// `svcSendSyncRequestWithUserBuffer`.
    pub const SEND_SYNC_REQUEST_WITH_USER_BUFFER: u32 = 0x22;
    /// `svcGetProcessId`.
    pub const GET_PROCESS_ID: u32 = 0x24;
    /// `svcGetThreadId`.
    pub const GET_THREAD_ID: u32 = 0x25;
    /// `svcBreak`.
    pub const BREAK: u32 = 0x26;
    /// `svcOutputDebugString`.
    pub const OUTPUT_DEBUG_STRING: u32 = 0x27;
    /// `svcGetInfo`.
    pub const GET_INFO: u32 = 0x29;
    /// `svcMapPhysicalMemoryUnsafe`.
    pub const MAP_PHYSICAL_MEMORY_UNSAFE: u32 = 0x2A;
    /// `svcUnmapPhysicalMemoryUnsafe`.
    pub const UNMAP_PHYSICAL_MEMORY_UNSAFE: u32 = 0x2B;
    /// `svcSetUnsafeLimit`.
    pub const SET_UNSAFE_LIMIT: u32 = 0x2E;
    /// `svcGetResourceLimitLimitValue`.
    pub const GET_RESOURCE_LIMIT_LIMIT_VALUE: u32 = 0x30;
    /// `svcGetResourceLimitCurrentValue`.
    pub const GET_RESOURCE_LIMIT_CURRENT_VALUE: u32 = 0x31;
    /// `svcSetThreadActivity(handle, paused)` (pause/resume another thread; used by Unity GC).
    pub const SET_THREAD_ACTIVITY: u32 = 0x32;
    /// `svcGetThreadContext3(out_ctx, handle)` (snapshot a paused thread's registers).
    pub const GET_THREAD_CONTEXT3: u32 = 0x33;
    /// `svcWaitForAddress` (futex-style address arbitration wait).
    pub const WAIT_FOR_ADDRESS: u32 = 0x34;
    /// `svcSignalToAddress` (futex-style address arbitration signal).
    pub const SIGNAL_TO_ADDRESS: u32 = 0x35;
    /// `svcSynchronizePreemptionState` (unpin a preemption-pinned thread).
    pub const SYNCHRONIZE_PREEMPTION_STATE: u32 = 0x36;
    /// `svcGetResourceLimitPeakValue`.
    pub const GET_RESOURCE_LIMIT_PEAK_VALUE: u32 = 0x37;
    /// `svcCreateEvent`.
    pub const CREATE_EVENT: u32 = 0x45;
    /// `svcCreateSharedMemory`.
    pub const CREATE_SHARED_MEMORY: u32 = 0x50;
    /// `svcMapTransferMemory`.
    pub const MAP_TRANSFER_MEMORY: u32 = 0x51;
    /// `svcUnmapTransferMemory`.
    pub const UNMAP_TRANSFER_MEMORY: u32 = 0x52;
    /// `svcMapPhysicalMemory`.
    pub const MAP_PHYSICAL_MEMORY: u32 = 0x2C;
    /// `svcUnmapPhysicalMemory`.
    pub const UNMAP_PHYSICAL_MEMORY: u32 = 0x2D;
    /// `svcFlushEntireDataCache`.
    pub const FLUSH_ENTIRE_DATA_CACHE: u32 = 0x5A;
    /// `svcFlushDataCache`.
    pub const FLUSH_DATA_CACHE: u32 = 0x5B;
    /// `svcFlushProcessDataCache` (used by 32-bit `ARMv7` guests for GPU buffer sync).
    pub const FLUSH_PROCESS_DATA_CACHE: u32 = 0x5F;
    /// `svcSetProcessMemoryPermission`.
    pub const SET_PROCESS_MEMORY_PERMISSION: u32 = 0x73;
    /// `svcMapProcessCodeMemory`.
    pub const MAP_PROCESS_CODE_MEMORY: u32 = 0x77;
    /// `svcUnmapProcessCodeMemory`.
    pub const UNMAP_PROCESS_CODE_MEMORY: u32 = 0x78;
    /// Switch 2 (`Ounce`) `svcSetGpuMemoryAttribute(address, size, mask, attr)`.
    pub const SET_GPU_MEMORY_ATTRIBUTE: u32 = 0x80;
    /// `svcMapInsecureMemory`.
    pub const MAP_INSECURE_MEMORY: u32 = 0x90;
    /// `svcUnmapInsecureMemory`.
    pub const UNMAP_INSECURE_MEMORY: u32 = 0x91;
}

/// `svcGetInfo` info ids (port of C# `InfoType`).
///
/// The subset answered from the process address-space layout; ids not listed
/// report zero (no debugger, no personal mm heap, etc. -- the values a booted
/// process reads here).
pub mod info {
    /// Mask of CPU cores the process may run threads on.
    pub const CORE_MASK: u64 = 0;
    /// Mask of thread priorities the process may use.
    pub const PRIORITY_MASK: u64 = 1;
    /// Alias (IPC) region base.
    pub const ALIAS_REGION_ADDRESS: u64 = 2;
    /// Alias (IPC) region size.
    pub const ALIAS_REGION_SIZE: u64 = 3;
    /// Heap region base.
    pub const HEAP_REGION_ADDRESS: u64 = 4;
    /// Heap region size.
    pub const HEAP_REGION_SIZE: u64 = 5;
    /// Total memory available to the process.
    pub const TOTAL_MEMORY_SIZE: u64 = 6;
    /// Memory the process has committed.
    pub const USED_MEMORY_SIZE: u64 = 7;
    /// Whether a debugger is attached to the process.
    pub const DEBUGGER_ATTACHED: u64 = 8;
    /// Process resource-limit handle.
    pub const RESOURCE_LIMIT: u64 = 9;
    /// Core idle tick count (`sub_id = -1` or current core).
    pub const IDLE_TICK_COUNT: u64 = 10;
    /// Per-process 256-bit random entropy (`sub_id = 0..=3`).
    pub const RANDOM_ENTROPY: u64 = 11;
    /// ASLR region base.
    pub const ASLR_REGION_ADDRESS: u64 = 12;
    /// ASLR region size.
    pub const ASLR_REGION_SIZE: u64 = 13;
    /// Stack region base.
    pub const STACK_REGION_ADDRESS: u64 = 14;
    /// Stack region size.
    pub const STACK_REGION_SIZE: u64 = 15;
    /// System-resource (personal mm heap) size declared by the NPDM.
    pub const SYSTEM_RESOURCE_SIZE_TOTAL: u64 = 16;
    /// System-resource size currently in use.
    pub const SYSTEM_RESOURCE_SIZE_USED: u64 = 17;
    /// The process's title (program) id.
    pub const PROGRAM_ID: u64 = 18;
    /// The process's user exception-context page address (a zeroed TLS entry).
    pub const USER_EXCEPTION_CONTEXT_ADDRESS: u64 = 20;
    /// Total non-system memory (the personal mm heap is carved out of total).
    pub const TOTAL_NON_SYSTEM_MEMORY_SIZE: u64 = 21;
    /// Used non-system memory (== used).
    pub const USED_NON_SYSTEM_MEMORY_SIZE: u64 = 22;
    /// `1` if the process was launched as an application (vs an applet or
    /// sysmodule). C# `KProcess.IsApplication`, set from the
    /// `ProcessCreationFlags.IsApplication` flag the application loader passes.
    pub const IS_APPLICATION: u64 = 23;
    /// Remaining free thread slots under the process resource limit.
    pub const FREE_THREAD_COUNT: u64 = 24;
    /// Thread execution tick count (`sub_id = -1` or core id `0..=3`).
    pub const THREAD_TICK_COUNT: u64 = 25;
    /// `1` if the queried SVC id (`subId`) is permitted by the process's
    /// capabilities. C# gates `subId` to `SynchronizePreemptionState` (`0x36`).
    pub const IS_SVC_PERMITTED: u64 = 26;
    /// Firmware 15+ I/O region hint (`InfoType::IoRegionHint`).
    pub const IO_REGION_HINT: u64 = 27;
    /// Extra alias-region size.
    pub const ALIAS_REGION_EXTRA_SIZE: u64 = 28;
    /// Switch 2 (`Ounce`) extended alias/transfer region address (`0x1D`).
    pub const SWITCH2_EXT_REGION_ADDRESS: u64 = 29;
    /// Switch 2 (`Ounce`) extended alias/transfer region size (`0x1E`).
    pub const SWITCH2_EXT_REGION_SIZE: u64 = 30;
    /// Switch 2 (`Ounce`) reserved info id `31` (`0x1F`).
    pub const SWITCH2_RESERVED_31: u64 = 31;
    /// Switch 2 (`Ounce`) reserved info id `32` (`0x20`).
    pub const SWITCH2_RESERVED_32: u64 = 32;
    /// Switch 2 (`Ounce`) granule/page-size hint `33` (`0x21`).
    pub const SWITCH2_PAGE_GRANULE: u64 = 33;
}

/// Errors from servicing an SVC.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SvcError {
    /// The process's capabilities do not grant this SVC.
    #[error("svc {0:#x} is not permitted for this process")]
    NotPermitted(u32),
    /// The SVC depends on a subsystem from a later phase (page table / services).
    #[error("svc {0:#x} is not yet implemented")]
    NotImplemented(u32),
    /// The SVC number is unknown.
    #[error("unknown svc {0:#x}")]
    Unknown(u32),
    /// An argument (handle/index) was invalid.
    #[error("invalid svc argument")]
    InvalidArgument,
    /// `svcWaitSynchronization` received a handle that does not name a
    /// waitable object. Carries `{handle:#x} -> <handle-table entry>` so the
    /// stop report identifies the object kind (or its absence) directly.
    #[error("unwaitable handle: {0}")]
    UnwaitableHandle(String),
    /// There is no current thread/process context.
    #[error("no current kernel context")]
    NoContext,
}

/// The CPU/guest view the kernel needs while servicing an SVC: registers and
/// guest memory. Backed by the JIT in Phase 6; tests use a mock.
pub trait GuestContext {
    /// Reads guest register `index`.
    fn read_register(&self, index: usize) -> u64;
    /// Writes guest register `index`.
    fn write_register(&mut self, index: usize, value: u64);
    /// Reads `len` bytes of guest memory at `address`.
    fn read_memory(&self, address: u64, len: usize) -> Vec<u8>;
    /// Writes `data` to guest memory at `address`.
    fn write_memory(&mut self, address: u64, data: &[u8]);

    /// Reads `buf.len()` bytes of guest memory at `address` into `buf` (bytes a
    /// short read does not cover become `0`). Contexts with direct access to
    /// guest memory override this to avoid allocating.
    fn read_memory_into(&self, address: u64, buf: &mut [u8]) {
        let bytes = self.read_memory(address, buf.len());
        let len = bytes.len().min(buf.len());
        buf[..len].copy_from_slice(&bytes[..len]);
        buf[len..].fill(0);
    }

    /// Atomically reads a 4-byte-aligned 32-bit little-endian guest word with
    /// `Acquire` ordering. Default fallback reads 4 bytes (for single-threaded
    /// test mocks).
    fn atomic_load_u32(&self, address: u64) -> Option<u32> {
        let bytes = self.read_memory(address, 4);
        (bytes.len() >= 4).then(|| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Atomically reads an 8-byte-aligned 64-bit little-endian guest word with
    /// `Acquire` ordering (used by Horizon 19.0.0+ `WaitIfEqual64`).
    fn atomic_load_u64(&self, address: u64) -> Option<u64> {
        let bytes = self.read_memory(address, 8);
        (bytes.len() >= 8).then(|| {
            u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        })
    }

    /// Atomically reads a 4-byte-aligned 32-bit little-endian guest word with
    /// `SeqCst` ordering for Dekker-paired `svcWaitForAddress` checks without
    /// a redundant `MFENCE`/`DMB ISH` after `fetch_add(1, SeqCst)`.
    /// Default fallback issues `fence(SeqCst)` before [`Self::atomic_load_u32`].
    fn atomic_load_u32_seqcst(&self, address: u64) -> Option<u32> {
        std::sync::atomic::fence(Ordering::SeqCst);
        self.atomic_load_u32(address)
    }

    /// Atomically reads an 8-byte-aligned 64-bit little-endian guest word with
    /// `SeqCst` ordering (Horizon 19.0.0+ `WaitIfEqual64`).
    /// Default fallback issues `fence(SeqCst)` before [`Self::atomic_load_u64`].
    fn atomic_load_u64_seqcst(&self, address: u64) -> Option<u64> {
        std::sync::atomic::fence(Ordering::SeqCst);
        self.atomic_load_u64(address)
    }

    /// Atomically writes a 4-byte-aligned 32-bit little-endian guest word with
    /// `Release` ordering.
    fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
        self.write_memory(address, &value.to_le_bytes());
        true
    }

    /// Atomically compares and exchanges a 4-byte-aligned 32-bit little-endian
    /// guest word (`AcqRel` / `Acquire`), matching C#
    /// `Interlocked.CompareExchange` on guest memory.
    fn atomic_compare_exchange_u32(
        &mut self,
        address: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        let observed = self.atomic_load_u32(address)?;
        if observed == current {
            self.atomic_store_u32(address, new);
            Some(Ok(observed))
        } else {
            Some(Err(observed))
        }
    }
}

/// Read a 32-bit guest mutex lock word at `address` (little-endian, `Acquire`).
/// An unmapped/short read yields `0`.
fn read_lock_word(guest: &impl GuestContext, address: u64) -> u32 {
    guest.atomic_load_u32(address).unwrap_or(0)
}

/// Encode a kernel [`Result`](ryujinx_horizon_common::Result) as the raw value an
/// SVC returns in `X0` (the 32-bit error code, zero-extended).
fn result_code_x0(result: ryujinx_horizon_common::Result) -> u64 {
    u64::from(u32::from_ne_bytes(result.error_code().to_ne_bytes()))
}

/// Debug-printable wrapper around an [`EventSignalHook`](crate::threading::event::EventSignalHook).
#[derive(Clone)]
struct SignalHook(crate::threading::event::EventSignalHook);

impl std::fmt::Debug for SignalHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SignalHook(..)")
    }
}

/// Lock-decoupled handle to a process's page table, shared physical memory
/// pool, and atomic memory accounting.
///
/// Allows pure memory-management SVCs (`0x01..0x06`, `0x2A..0x2D`, `0x5A`,
/// `0x5B`, `0x5F`, `0x80`, `0x90`, `0x91`) to perform `BTreeMap` updates and
/// host `mmap`/`munmap`/`mprotect` syscalls without ever contending on the
/// global [`KernelContext`] scheduler lock.
#[derive(Debug)]
pub struct ProcessMemoryHandle {
    page_table: KPageTable,
    memory_manager: Arc<PlMutex<KMemoryManager>>,
    accounting: Arc<ProcessMemoryAccounting>,
}

impl Clone for ProcessMemoryHandle {
    fn clone(&self) -> Self {
        Self {
            page_table: self.page_table.shared_clone(),
            memory_manager: Arc::clone(&self.memory_manager),
            accounting: Arc::clone(&self.accounting),
        }
    }
}

impl ProcessMemoryHandle {
    /// Returns `true` if `number` is a pure memory-management SVC that can run
    /// directly through [`Self::handle_memory_svc`] without touching
    /// [`KernelContext`], `ServerManager`, `space`, or `exit`.
    #[inline]
    #[must_use]
    pub const fn is_decoupled_memory_svc(number: u32) -> bool {
        matches!(
            number,
            svc::SET_HEAP_SIZE
                | svc::SET_MEMORY_PERMISSION
                | svc::SET_MEMORY_ATTRIBUTE
                | svc::MAP_MEMORY
                | svc::UNMAP_MEMORY
                | svc::QUERY_MEMORY
                | svc::MAP_PHYSICAL_MEMORY_UNSAFE
                | svc::UNMAP_PHYSICAL_MEMORY_UNSAFE
                | svc::MAP_PHYSICAL_MEMORY
                | svc::UNMAP_PHYSICAL_MEMORY
                | svc::FLUSH_ENTIRE_DATA_CACHE
                | svc::FLUSH_DATA_CACHE
                | svc::FLUSH_PROCESS_DATA_CACHE
                | svc::SET_GPU_MEMORY_ATTRIBUTE
                | svc::MAP_INSECURE_MEMORY
                | svc::UNMAP_INSECURE_MEMORY
        )
    }

    /// Grows or shrinks the process heap to `new_size` (`svcSetHeapSize`),
    /// strictly obeying lock order `page_table -> memory_manager`.
    ///
    /// # Errors
    ///
    /// Returns an HOS kernel result code (`INVALID_SIZE`, `OUT_OF_MEMORY`, or a
    /// page-table backend error).
    pub fn set_heap_size(&self, new_size: u64) -> Result<u64, ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;

        if (new_size & (PAGE_SIZE - 1)) != 0 || new_size >= (1u64 << 34) {
            return Err(kernel_result::INVALID_SIZE);
        }

        let layout = self.page_table.layout();
        let heap_base = layout.heap_region_start;
        let heap_capacity = layout
            .heap_region_end
            .saturating_sub(layout.heap_region_start);
        if new_size > heap_capacity {
            return Err(kernel_result::OUT_OF_MEMORY);
        }

        let res = self.page_table.update_heap_locked(
            heap_base,
            &self.accounting.heap_size,
            new_size,
            |pages| {
                self.memory_manager
                    .lock()
                    .region_mut(0)
                    .ok_or(kernel_result::OUT_OF_MEMORY)?
                    .allocate_pages(pages)
                    .map_err(|_| kernel_result::OUT_OF_MEMORY)
            },
        );
        match res {
            Ok(Some(freed)) => {
                if !freed.is_empty() {
                    let mut mm = self.memory_manager.lock();
                    for node in freed.nodes() {
                        mm.decrement_pages_reference_count(node.address, node.pages_count);
                    }
                    drop(mm);
                }
                Ok(heap_base)
            }
            Ok(None) => Ok(heap_base),
            Err((err, Some(allocated))) => {
                let mut mm = self.memory_manager.lock();
                for node in allocated.nodes() {
                    mm.decrement_pages_reference_count(node.address, node.pages_count);
                }
                drop(mm);
                Err(err)
            }
            Err((err, None)) => Err(err),
        }
    }

    /// Validates arguments for `svcMapPhysicalMemory` / `svcUnmapPhysicalMemory`
    /// and their unsafe/insecure variants.
    fn validate_physical_memory_args(
        &self,
        address: u64,
        size: u64,
        require_system_resource: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        if address % PAGE_SIZE != 0 {
            return Err(kernel_result::INVALID_ADDRESS);
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            return Err(kernel_result::INVALID_SIZE);
        }
        let Some(end_addr) = address.checked_add(size) else {
            return Err(kernel_result::INVALID_MEM_RANGE);
        };
        if require_system_resource
            && self.accounting.system_resource_size.load(Ordering::Acquire) == 0
        {
            return Err(kernel_result::INVALID_STATE);
        }
        let layout = self.page_table.layout();
        let inside_addr_space =
            address >= layout.addr_space_start && end_addr <= layout.addr_space_end;
        let inside_alias_region =
            address >= layout.alias_region_start && end_addr <= layout.alias_region_end;
        if !inside_addr_space || !inside_alias_region {
            return Err(kernel_result::INVALID_MEM_RANGE);
        }
        Ok(())
    }

    /// Single-pass `svcMapPhysicalMemory` (`0x2C`, `0x2A`, `0x90`), strictly
    /// obeying lock order `page_table -> memory_manager`.
    ///
    /// # Errors
    ///
    /// Returns an HOS kernel result code on validation, OOM, or backend failure.
    pub fn map_physical_memory(
        &self,
        address: u64,
        size: u64,
        require_system_resource: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        self.validate_physical_memory_args(address, size, require_system_resource)?;
        let mut pt = self.page_table.shared_clone();
        match pt.map_physical_memory_fused(address, size, |pages| {
            self.memory_manager
                .lock()
                .region_mut(0)
                .ok_or(kernel_result::OUT_OF_MEMORY)?
                .allocate_pages(pages)
                .map_err(|_| kernel_result::OUT_OF_MEMORY)
        }) {
            Ok(mapped_pages) => {
                if mapped_pages > 0 {
                    self.accounting
                        .physical_memory_size
                        .fetch_add(mapped_pages.saturating_mul(PAGE_SIZE), Ordering::AcqRel);
                }
                Ok(())
            }
            Err((err, Some(allocated))) => {
                let mut mm = self.memory_manager.lock();
                for node in allocated.nodes() {
                    mm.decrement_pages_reference_count(node.address, node.pages_count);
                }
                drop(mm);
                Err(err)
            }
            Err((err, None)) => Err(err),
        }
    }

    /// Single-pass `svcUnmapPhysicalMemory` (`0x2D`, `0x2B`, `0x91`).
    ///
    /// # Errors
    ///
    /// Returns an HOS kernel result code on validation or backend failure.
    pub fn unmap_physical_memory(
        &self,
        address: u64,
        size: u64,
        require_system_resource: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.validate_physical_memory_args(address, size, require_system_resource)?;
        let mut pt = self.page_table.shared_clone();
        let (freed, unmapped_pages) = pt.unmap_physical_memory_with_count(address, size)?;
        if unmapped_pages > 0 {
            let delta = unmapped_pages.saturating_mul(PAGE_SIZE);
            let mut cur = self.accounting.physical_memory_size.load(Ordering::Acquire);
            loop {
                let next = cur.saturating_sub(delta);
                match self.accounting.physical_memory_size.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }
        if !freed.is_empty() {
            let mut mm = self.memory_manager.lock();
            for node in freed.nodes() {
                mm.decrement_pages_reference_count(node.address, node.pages_count);
            }
            drop(mm);
        }
        Ok(())
    }

    /// Writes `MemoryInfo` for the address in `X2` to `X0` (`svcQueryMemory`).
    pub fn query_memory_svc(&self, guest: &mut impl GuestContext) {
        static SVC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let info_ptr = guest.read_register(0);
        let address = guest.read_register(2);
        let info = self.page_table.query_memory(address);

        if *SVC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_SVC_TRACE").is_some()) {
            eprintln!(
                "[querymem] addr={address:#x} -> base={:#x} size={:#x} state={} perm={:#x}",
                info.address,
                info.size,
                info.state.index(),
                info.permission.bits(),
            );
        }
        let mut buf = [0u8; 0x28];
        buf[0..8].copy_from_slice(&info.address.to_le_bytes());
        buf[8..16].copy_from_slice(&info.size.to_le_bytes());
        buf[16..20].copy_from_slice(&u32::from(info.state.index()).to_le_bytes());
        buf[20..24].copy_from_slice(&u32::from(info.attribute.bits()).to_le_bytes());
        buf[24..28].copy_from_slice(&info.permission.bits().to_le_bytes());
        buf[28..32].copy_from_slice(&(info.ipc_ref_count as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(info.device_ref_count as u32).to_le_bytes());
        guest.write_memory(info_ptr, &buf);
        guest.write_register(0, 0);
        guest.write_register(1, 0);
    }

    /// Services a 64-bit decoupled memory-management SVC without acquiring
    /// [`KernelContext`]. Returns `true` if `number` was handled.
    #[allow(clippy::too_many_lines)]
    pub fn handle_memory_svc(&self, number: u32, guest: &mut impl GuestContext) -> bool {
        match number {
            svc::SET_HEAP_SIZE => {
                let size = guest.read_register(1);
                match self.set_heap_size(size) {
                    Ok(base) => {
                        guest.write_register(0, 0);
                        guest.write_register(1, base);
                    }
                    Err(err) => {
                        guest.write_register(0, result_code_x0(err));
                        guest.write_register(1, 0);
                    }
                }
                true
            }
            svc::SET_MEMORY_PERMISSION => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let permission =
                    KMemoryPermission::from_bits_truncate(guest.read_register(2) as u32);
                let mut pt = self.page_table.shared_clone();
                let res = pt.set_memory_permission(address, size, permission);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                true
            }
            svc::SET_MEMORY_ATTRIBUTE => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let mask = MemoryAttribute::from_bits_truncate(guest.read_register(2) as u8);
                let value = MemoryAttribute::from_bits_truncate(guest.read_register(3) as u8);
                let mut pt = self.page_table.shared_clone();
                let res = pt.set_memory_attribute(address, size, mask, value);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                true
            }
            svc::SET_GPU_MEMORY_ATTRIBUTE => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                if (address & (PAGE_SIZE - 1)) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_ADDRESS),
                    );
                } else if size == 0 || (size & (PAGE_SIZE - 1)) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_SIZE),
                    );
                } else {
                    guest.write_register(0, 0);
                }
                true
            }
            svc::MAP_MEMORY => {
                let dst = guest.read_register(0);
                let src = guest.read_register(1);
                let size = guest.read_register(2);
                let mut pt = self.page_table.shared_clone();
                let res = pt.map_memory(dst, src, size);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                true
            }
            svc::UNMAP_MEMORY => {
                let dst = guest.read_register(0);
                let src = guest.read_register(1);
                let size = guest.read_register(2);
                let mut pt = self.page_table.shared_clone();
                let res = pt.unmap_memory(dst, src, size);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                true
            }
            svc::QUERY_MEMORY => {
                self.query_memory_svc(guest);
                true
            }
            svc::MAP_PHYSICAL_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.map_physical_memory(address, size, true) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                true
            }
            svc::UNMAP_PHYSICAL_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.unmap_physical_memory(address, size, true) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                true
            }
            svc::MAP_PHYSICAL_MEMORY_UNSAFE | svc::MAP_INSECURE_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.map_physical_memory(address, size, false) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                true
            }
            svc::UNMAP_PHYSICAL_MEMORY_UNSAFE | svc::UNMAP_INSECURE_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.unmap_physical_memory(address, size, false) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                true
            }
            svc::FLUSH_ENTIRE_DATA_CACHE
            | svc::FLUSH_DATA_CACHE
            | svc::FLUSH_PROCESS_DATA_CACHE => {
                guest.write_register(0, 0);
                true
            }
            _ => false,
        }
    }

    /// Services a 32-bit (`AArch32`) decoupled memory-management SVC without
    /// acquiring [`KernelContext`]. Returns `true` if `number` was handled.
    pub fn handle_memory_svc_32(&self, number: u32, guest: &mut impl GuestContext) -> bool {
        if !Self::is_decoupled_memory_svc(number) {
            return false;
        }
        let unpacked = unpack_a32_svc_regs(number, guest);
        let mut adapter = A32SvcAdapter {
            inner: guest,
            regs: unpacked,
        };
        let handled = self.handle_memory_svc(number, &mut adapter);
        if handled {
            pack_a32_svc_regs(number, &adapter.regs, adapter.inner);
        }
        handled
    }
}

/// Direct-indexed thread table for `tid < 4096` (O(1) array indexing with zero
/// hashing) backed by a [`FastIntMap`] overflow table for higher [`ThreadId`]s.
#[derive(Debug, Default)]
struct ThreadTable {
    direct: Vec<Option<KThread>>,
    overflow: FastIntMap<ThreadId, KThread>,
}

impl ThreadTable {
    const DIRECT_LIMIT: usize = 4096;

    /// Drop-in compatible with `HashMap::get(&tid)`.
    #[inline]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn get(&self, tid: &ThreadId) -> Option<&KThread> {
        let idx = *tid as usize;
        if idx < self.direct.len() {
            self.direct[idx].as_ref()
        } else if idx < Self::DIRECT_LIMIT {
            None
        } else {
            self.overflow.get(tid)
        }
    }

    /// Drop-in compatible with `HashMap::get_mut(&tid)`.
    #[inline]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn get_mut(&mut self, tid: &ThreadId) -> Option<&mut KThread> {
        let idx = *tid as usize;
        if idx < self.direct.len() {
            self.direct[idx].as_mut()
        } else if idx < Self::DIRECT_LIMIT {
            None
        } else {
            self.overflow.get_mut(tid)
        }
    }

    fn insert(&mut self, tid: ThreadId, thread: KThread) -> Option<KThread> {
        let idx = tid as usize;
        if idx < Self::DIRECT_LIMIT {
            if idx >= self.direct.len() {
                self.direct.resize_with(idx + 1, || None);
            }
            self.direct[idx].replace(thread)
        } else {
            self.overflow.insert(tid, thread)
        }
    }

    fn remove(&mut self, tid: ThreadId) -> Option<KThread> {
        let idx = tid as usize;
        if idx < Self::DIRECT_LIMIT {
            self.direct.get_mut(idx).and_then(Option::take)
        } else {
            self.overflow.remove(&tid)
        }
    }

    #[cfg(test)]
    fn values(&self) -> impl Iterator<Item = &KThread> {
        self.direct
            .iter()
            .filter_map(Option::as_ref)
            .chain(self.overflow.values())
    }
}

/// Owns all kernel objects and dispatches SVCs.
#[derive(Debug)]
pub struct KernelContext {
    /// The CPU scheduler.
    pub scheduler: KScheduler,
    /// Physical memory pools (heap/process pages are allocated from here).
    /// Shared behind `Arc<PlMutex<_>>` so decoupled memory SVCs can allocate/free
    /// physical pages without taking the global kernel lock.
    memory_manager: Arc<PlMutex<KMemoryManager>>,
    processes: FastIntMap<u64, KProcess>,
    threads: ThreadTable,
    /// Open handles naming each thread (absent when there are none), so an
    /// exited thread is reaped once its last handle closes.
    thread_handle_refs: FastIntMap<ThreadId, u32>,
    events: HashMap<u64, KEvent>,
    /// Externally-owned (HLE service) events, shared with the service host via
    /// `Arc<Mutex<…>>` so a signal on either side is observed by the other. An IPC
    /// reply that hands the guest a service event ([`register_service_event`])
    /// registers it here under a process handle, so `svcWaitSynchronization` can
    /// wait on it exactly like a kernel-created event.
    ///
    /// [`register_service_event`]: Self::register_service_event
    service_events: HashMap<u64, Arc<Mutex<crate::threading::event::KReadableEvent>>>,
    /// Optional host-side callback attached to every registered service event so
    /// asynchronous signals (`vsync`, `nvdrv` syncpoints, `binder`, `audren`)
    /// wake the coordinator immediately instead of waiting for a poll tick.
    event_signal_hook: Option<SignalHook>,
    /// Whether `svcSignalEvent` queues guest-signal listeners in
    /// `pending_guest_signals` instead of calling them inline.
    defer_guest_signals: bool,
    /// Listeners awaiting [`take_guest_signals`](Self::take_guest_signals).
    pending_guest_signals: Vec<SignalHook>,
    sessions: HashMap<u64, crate::ipc::KSession>,
    /// Shared-memory objects created via `svcCreateSharedMemory`.
    shared_memories: HashMap<u64, KSharedMemory>,
    /// Transfer-memory objects (a process donates a range of its own memory),
    /// keyed by kernel object id and referenced by a process handle.
    transfer_memories: HashMap<u64, KTransferMemory>,
    /// Code-memory objects (`svcCreateCodeMemory` / `svcControlCodeMemory`) used
    /// by dynamic JITs (e.g. *Super Mario 3D All-Stars* N64/GC/Wii emulators).
    code_memories: HashMap<u64, KCodeMemory>,
    /// Configured unsafe physical memory limit (`svcSetUnsafeLimit`).
    unsafe_memory_limit: u64,
    arbiter: KAddressArbiter,
    /// 64-shard address-keyed mutex/condvar table for the host-thread executor.
    sync_table: Arc<SyncTable>,
    /// Address-keyed mutexes for direct `handle_svc` / preemptive engine paths.
    mutex_locks: FastIntMap<u64, MutexLock>,
    /// The userspace mutex tag each thread last presented (its thread handle, as
    /// written into a lock word). Recorded on `svcArbitrateLock` /
    /// `svcWaitProcessWideKeyAtomic` so the kernel can write the correct owner
    /// tag into a lock word when handing a mutex to the next waiter.
    user_mutex_tags: FastIntMap<ThreadId, u32>,
    /// Each condition-variable waiter's mutex lock-word address (C#
    /// `KThread.MutexAddress`), recorded on `svcWaitProcessWideKeyAtomic`. On
    /// `svcSignalProcessWideKey` the kernel re-acquires this mutex for the woken
    /// thread (`TryAcquireMutex`): the woken thread must come back owning it, so
    /// the next userspace lock-word ownership check passes.
    condvar_mutex_address: FastIntMap<ThreadId, u64>,
    /// Threads parked on a timed condition variable whose pending wait result is
    /// `TimedOut` -- inserted ONLY when `timeout > 0`. A `SignalProcessWideKey`
    /// that wakes a thread removes it here (its result becomes `Success`); a
    /// timeout wake leaves it (the result stays `TimedOut`).
    condvar_timed_out: FastIntSet<ThreadId>,
    /// Threads woken from `try_acquire_mutex` because the lock-word owner handle
    /// was invalid; reported as `INVALID_HANDLE` via [`take_condvar_result`].
    condvar_invalid_handle: FastIntSet<ThreadId>,
    /// Threads parked on an address arbiter (`svcWaitForAddress`) whose pending
    /// wait result is `TimedOut` -- the default per `KAddressArbiter`
    /// (`ObjSyncResult = TimedOut`). A `svcSignalToAddress` that wakes a thread
    /// removes it here (its result becomes `Success`); a timeout wake leaves it.
    /// The CPU runtime reads it via [`take_arbiter_result`](Self::take_arbiter_result).
    arbiter_timed_out: FastIntSet<ThreadId>,
    /// In-flight blocking `svcWaitSynchronization`s: the parked thread mapped to
    /// its ordered wait-target list and (once a signal completes the wait) the
    /// index to report. Mirrors C# `KThread.WaitSyncObjects`/`ObjSyncResult`;
    /// the CPU runtime finalises `X0`/`X1` on wake via
    /// [`take_sync_result`](Self::take_sync_result).
    sync_waits: FastIntMap<ThreadId, SyncWait>,
    /// Threads blocked off-core inside `svcSendSyncRequest` waiting on an HLE
    /// service event (e.g. Switch 2 `GsvSyncptSession` failing-fence wait).
    /// Separate from `sync_waits` so `svcCancelSynchronization` does not
    /// interfere with an internal IPC wait and waking leaves `X0` intact.
    ipc_event_waits: FastIntMap<ThreadId, Arc<Mutex<crate::threading::event::KReadableEvent>>>,
    /// Threads blocked in a positive-duration `svcSleepThread(ns)` awaiting
    /// wakeup from the kernel timer (`KTimeManager`).
    sleeping_threads: FastIntSet<ThreadId>,
    /// The last `DEBUG_OUTPUT_ENTRIES` strings emitted via `svcOutputDebugString`.
    pub debug_output: VecDeque<String>,
    next_pid: u64,
    next_tid: ThreadId,
    next_object_id: u64,
    /// Last reported system tick (guarantees strict monotonicity even across
    /// sub-52ns back-to-back reads).
    system_tick: u64,
    /// Monotonic context-switch tick incremented whenever a core's selected
    /// thread changes (used for `KThread.last_scheduled_time` in load-balancing).
    sched_clock: u64,
    /// Bitmask of virtual cores whose scheduled queue or pinning state changed
    /// since the last [`Self::select_scheduled_threads`] call. Non-scheduling
    /// SVCs skip rescheduling when `0`; scheduling SVCs touch only dirty cores.
    sched_dirty_cores: u8,
    /// Bitmask of virtual cores that currently have no selected runnable thread
    /// (`scheduler.current(core).is_none()`). When `0`, Pass 2 idle-core
    /// affinity load balancing is skipped in O(1).
    idle_cores_mask: u8,
    /// Number of runnable threads, i.e. those currently enqueued in the
    /// scheduler (scheduled or only suggested).
    runnable_threads: usize,
    /// Number of threads currently preemption-pinned via `try_pin_thread`.
    /// When `0`, scheduler selection skips all per-core `pinned_threads`
    /// lookups in O(1).
    pinned_thread_count: usize,
    /// Number of live (non-terminated) threads whose dynamic `priority < 2`.
    /// When `0`, `scheduler_yield_hints` computes `yield_to_any_noop` without
    /// any `self.threads.get` lookups.
    low_prio_thread_count: usize,
    /// Configured application physical memory pool size in bytes (`4/6/8/12 GiB`
    /// DRAM arrangement).
    application_pool_size: u64,
    /// Free contiguous physical spans inside `SHARED_MEMORY_POOL_BASE` for
    /// `svcMapSharedMemory` backing so shared-memory regions never physically
    /// alias `APPLICATION_POOL_BASE` heap pages.
    shared_memory_free: Vec<(u64, u64)>,
    /// Active `(pid, va) -> (pa, size)` shared-memory physical backing records
    /// so `unmap_shared_memory` reclaims physical spans cleanly.
    shared_memory_mappings: HashMap<(u64, u64), (u64, u64)>,
}

/// Bit 30 of a userspace mutex lock word: set when threads are still queued
/// behind the owner (the nnSDK reads the owner tag as `word & 0xBFFF_FFFF`).
pub const MUTEX_HAS_LISTENERS_MASK: u32 = 0x4000_0000;

/// What one `svcWaitSynchronization` handle resolved to. In C# every
/// `KSynchronizationObject` is waitable; the kinds a game's handles actually
/// name are events and threads (a thread is permanently signalled once it
/// exits -- `KThread.IsSignaled()` reads `_hasExited`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitTarget {
    /// A kernel-created or HLE service event, by kernel object id.
    Event(u64),
    /// A thread, signalled by its termination.
    Thread(ThreadId),
}

/// The `KernelResult::TimedOut` code as the `u32` a guest reads from `W0`.
const fn timed_out_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::TIMED_OUT
            .error_code()
            .to_ne_bytes(),
    )
}

/// The `KernelResult::InvalidHandle` code as the `u32` a guest reads from `W0`.
const fn invalid_handle_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_HANDLE
            .error_code()
            .to_ne_bytes(),
    )
}

/// The `KernelResult::Cancelled` code as the `u32` a guest reads from `W0`.
const fn cancelled_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::CANCELLED
            .error_code()
            .to_ne_bytes(),
    )
}

/// C# `KThread.MaxWaitSyncObjects`: the most handles one
/// `svcWaitSynchronization` accepts.
const MAX_WAIT_SYNC_OBJECTS: usize = 64;

/// The longest string one `svcOutputDebugString` accepts, in bytes.
const MAX_DEBUG_STRING_SIZE: u64 = 64 * 1024;

/// How many strings [`KernelContext::debug_output`] keeps.
const DEBUG_OUTPUT_ENTRIES: usize = 256;

/// Wait targets kept inline before a [`WaitTargets`] spills to the heap; guests
/// rarely wait on more than a few handles.
const INLINE_WAIT_TARGETS: usize = 8;

/// An ordered wait-target list that does not allocate for typical waits.
struct WaitTargets {
    inline: [WaitTarget; INLINE_WAIT_TARGETS],
    inline_len: usize,
    /// The whole list instead, when it exceeds [`INLINE_WAIT_TARGETS`].
    spilled: Vec<WaitTarget>,
}

impl WaitTargets {
    fn new(targets: &[WaitTarget]) -> Self {
        let mut list = Self {
            inline: [WaitTarget::Event(0); INLINE_WAIT_TARGETS],
            inline_len: 0,
            spilled: Vec::new(),
        };
        if targets.len() <= INLINE_WAIT_TARGETS {
            list.inline[..targets.len()].copy_from_slice(targets);
            list.inline_len = targets.len();
        } else {
            list.spilled.extend_from_slice(targets);
        }
        list
    }

    fn as_slice(&self) -> &[WaitTarget] {
        if self.spilled.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spilled
        }
    }
}

impl std::fmt::Debug for WaitTargets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_slice(), f)
    }
}

/// One thread's in-flight blocking `svcWaitSynchronization`.
#[derive(Debug)]
struct SyncWait {
    /// The wait targets, in the guest handle array's order.
    targets: WaitTargets,
    /// `None` while parked (a timeout wake leaves it -- the result defaults to
    /// `TimedOut`); the signalled target's handle index once a signal completed
    /// the wait (the result becomes `Success`).
    signaled_index: Option<u64>,
    /// Set by `svcCancelSynchronization` on a parked wait: the woken thread's
    /// result becomes `Cancelled` (C# `KThread.CancelSynchronization` setting
    /// `ObjSyncResult = KernelResult.Cancelled`).
    cancelled: bool,
}

/// State of an address-keyed mutex arbitrated by the kernel.
///
/// On the faithful executor path (`handle_svc`), the kernel tracks only the
/// `waiters`: the owner lives in the guest lock word and is taken/released by
/// the userspace CAS fast path without entering the kernel (so a kernel-held
/// owner would always be stale) -- this mirrors Horizon, where
/// `svcArbitrateLock`/`svcArbitrateUnlock` consult and rewrite the guest lock
/// word. The preemptive engine (`ryujinx-cpu`) instead lets the kernel own the
/// mutex outright (no userspace CAS), using `owner`.
#[derive(Debug, Default)]
struct MutexLock {
    /// Current owner on the kernel-owned (preemptive) path, or `None` when free.
    /// Unused by the faithful `handle_svc` path (the owner is the guest word).
    owner: Option<ThreadId>,
    /// Owner tracked solely while `waiters` is non-empty on the faithful
    /// `svcArbitrateLock` / `TryAcquireMutex` path (when `MUTEX_HAS_LISTENERS_MASK`
    /// is set in guest memory), driving Horizon mutex priority inheritance.
    pi_owner: Option<ThreadId>,
    /// Threads blocked waiting to acquire, in enqueue order (zero alloc for `<= 4`).
    waiters: InlineWaiters<ThreadId>,
}

/// Lock-free cooperative-yield hints computed after [`KernelContext::select_scheduled_threads`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerYieldHints {
    /// `true` iff core `c` has `>= 2` runnable threads at its selected thread's
    /// priority (`svcSleepThread(0)` must rotate).
    pub same_prio: [bool; crate::constants::MAX_CPU_CORES_COUNT],
    /// `true` iff any runnable thread is not currently selected on a virtual core.
    pub has_unselected: bool,
    /// `true` iff `!has_unselected` and `selected[c]` would immediately return
    /// to core `c` under `svcSleepThread(-2)`.
    pub yield_to_any_noop: [bool; crate::constants::MAX_CPU_CORES_COUNT],
    /// `true` iff core `c` has a same-priority sibling OR an unselected
    /// runnable thread eligible to migrate to core `c` with
    /// `prio <= selected_prio[c]` (`svcSleepThread(-1)` may rotate or pull work).
    pub eligible_yield_neg1: [bool; crate::constants::MAX_CPU_CORES_COUNT],
    /// `true` iff core `c` has another runnable thread either scheduled on
    /// core `c` (`scheduled_count(c) > 1`) or eligible to migrate onto core `c`
    /// via Pass-2 idle-core load balancing if `selected[c]` blocks.
    pub has_unselected_for_core: [bool; crate::constants::MAX_CPU_CORES_COUNT],
}

/// Snapshot of a thread's scheduling metadata passed into
/// [`KernelContext::enqueue_thread_in_scheduler_known`] to avoid redundant
/// `self.threads.get` hash lookups on wake paths.
#[derive(Clone, Copy)]
struct EnqueueThreadInfo {
    prio: usize,
    core: usize,
    valid: bool,
    mask: u64,
}

impl EnqueueThreadInfo {
    const fn from_thread(t: &KThread) -> Self {
        Self {
            prio: t.priority,
            core: t.active_core,
            valid: t.active_core_valid,
            mask: t.affinity_mask,
        }
    }
}

/// Checks whether `thread`'s current `active_core` already has scheduled work
/// and, if so, redirects `thread.active_core` directly onto an idle allowed
/// core in `thread.affinity_mask` (avoiding both a duplicate `threads.get_mut`
/// lookup and Pass-2 migration churn).
fn redirect_thread_to_idle_core(
    scheduler: &KScheduler,
    processes: &FastIntMap<u64, KProcess>,
    pinned_thread_count: usize,
    thread: &mut KThread,
) {
    let cores = scheduler.cores().min(64);
    if thread.is_pinned
        || thread.priority < 2
        || !thread.active_core_valid
        || thread.active_core >= cores
        || thread.affinity_mask.count_ones() <= 1
        || !scheduler.queue().has_scheduled(thread.active_core)
    {
        return;
    }
    let mut rem = thread.affinity_mask & !(1u64 << thread.active_core);
    while rem != 0 {
        let c2 = rem.trailing_zeros() as usize;
        if c2 >= cores {
            break;
        }
        rem &= rem - 1;
        let pinned_on_c2 = pinned_thread_count > 0
            && processes
                .get(&thread.owner_process_id)
                .and_then(|p| p.pinned_threads.get(c2).copied().flatten())
                .is_some();
        if !scheduler.queue().has_scheduled(c2) && !pinned_on_c2 {
            thread.active_core = c2;
            return;
        }
    }
}

/// Physical base of the single application memory pool. A `memfd`-backed,
/// demand-paged offset (see `ryujinx-cpu`'s `HostMappedAddressSpace`); it lies in
/// the address space's otherwise-unmapped TLS/IO reserve, so its physical page
/// offsets never collide with the identity-backed code/stack/heap regions.
const APPLICATION_POOL_BASE: u64 = 0x8400_0000;

/// Application memory pool size, mirroring C#
/// `KSystemControl.GetApplicationPoolSize(MemoryArrange.MemoryArrange8GiB)` =
/// `6964 MiB`. Modern retail games map their entire non-system memory
/// (`TotalNonSystemMemorySize` ~= the 6 GiB heap region minus the personal mm
/// heap) as a physical-memory heap arena in one `svcMapPhysicalMemory` call, so
/// the pool must match the 8 GiB arrangement Ryujinx runs such titles under --
/// a 4/6 GiB-arrangement pool (3285/4916 MiB) cannot back the ~6 GiB request.
/// The backing object is sparse, so the unused tail costs no host memory.
const APPLICATION_POOL_SIZE: u64 = 6964 * 1024 * 1024;

/// Physical base of the dedicated shared-memory backing pool (`512 MiB` above
/// the maximum 12 GiB application pool `0x8400_0000 + 10240 MiB = 0x3_0400_0000`).
/// Disjoint from both identity-backed code/stack/TLS regions (32-bit `< 1 GiB`,
/// 36-bit `< 2 GiB`, 39-bit code `< 2 GiB` and stack/TLS `>= 64 GiB`) and the
/// application heap pool (`0x8400_0000..0x3_0400_0000`), preventing shared
/// memory mapped at ASLR addresses (e.g. `0xB800_0000..0xFC00_0000` on 32-bit
/// titles like *Mario Kart 8 Deluxe*) from physically overwriting live heap RAM.
const SHARED_MEMORY_POOL_BASE: u64 = 0x3_0400_0000;

/// Size of the dedicated shared-memory backing pool (`512 MiB`, sparse).
const SHARED_MEMORY_POOL_SIZE: u64 = 512 * 1024 * 1024;

/// Maps a Switch DRAM size (`4`, `6`, `8`, or `12` GiB) to the kernel's
/// application physical memory pool size in bytes.
///
/// Mirrors Horizon's `KSystemControl::GetApplicationPoolSize`
/// (`MemoryArrange4GiB` = 3285 MiB, `MemoryArrange6GiB` = 4916 MiB,
/// `MemoryArrange8GiB` = 6964 MiB, and `MemoryArrange12GiB` = 10240 MiB for
/// HD texture packs / heavy mods).
#[must_use]
pub const fn dram_pool_size_bytes(dram_gib: u32) -> u64 {
    match dram_gib {
        4 => 3285 * 1024 * 1024,
        6 => 4916 * 1024 * 1024,
        12 => 10_240 * 1024 * 1024,
        _ => APPLICATION_POOL_SIZE,
    }
}

impl KernelContext {
    /// Creates a kernel context for `cores` CPU cores using the default 8 GiB
    /// DRAM arrangement.
    #[must_use]
    pub fn new(cores: usize) -> Self {
        Self::with_dram_gib(cores, 8)
    }

    /// Creates a kernel context for `cores` CPU cores with an explicit Switch
    /// DRAM size (`4`, `6`, `8`, or `12` GiB).
    #[must_use]
    pub fn with_dram_gib(cores: usize, dram_gib: u32) -> Self {
        let application_pool_size = dram_pool_size_bytes(dram_gib);
        let pool = KMemoryRegionManager::new(APPLICATION_POOL_BASE, application_pool_size);
        let arbiter = KAddressArbiter::new();
        let sync_table = Arc::new(SyncTable::new(
            arbiter.condvar_bucket_counts(),
            arbiter.arbiter_bucket_counts(),
        ));
        let active_cores = cores.min(crate::constants::MAX_CPU_CORES_COUNT);
        let all_cores_mask = ((1u16 << active_cores) - 1) as u8;
        Self {
            scheduler: KScheduler::new(cores),
            memory_manager: Arc::new(PlMutex::new(KMemoryManager::new(vec![pool]))),
            processes: FastIntMap::default(),
            threads: ThreadTable::default(),
            thread_handle_refs: FastIntMap::default(),
            events: HashMap::new(),
            service_events: HashMap::new(),
            event_signal_hook: None,
            defer_guest_signals: false,
            pending_guest_signals: Vec::new(),
            sessions: HashMap::new(),
            shared_memories: HashMap::new(),
            transfer_memories: HashMap::new(),
            code_memories: HashMap::new(),
            unsafe_memory_limit: application_pool_size,
            arbiter,
            sync_table,
            mutex_locks: FastIntMap::default(),
            user_mutex_tags: FastIntMap::default(),
            condvar_mutex_address: FastIntMap::default(),
            condvar_timed_out: FastIntSet::default(),
            condvar_invalid_handle: FastIntSet::default(),
            arbiter_timed_out: FastIntSet::default(),
            sync_waits: FastIntMap::default(),
            ipc_event_waits: FastIntMap::default(),
            sleeping_threads: FastIntSet::default(),
            debug_output: VecDeque::new(),
            next_pid: 1,
            next_tid: 1,
            next_object_id: 1,
            system_tick: 0,
            sched_clock: 0,
            sched_dirty_cores: all_cores_mask,
            idle_cores_mask: all_cores_mask,
            runnable_threads: 0,
            pinned_thread_count: 0,
            low_prio_thread_count: 0,
            application_pool_size,
            shared_memory_free: vec![(SHARED_MEMORY_POOL_BASE, SHARED_MEMORY_POOL_SIZE)],
            shared_memory_mappings: HashMap::new(),
        }
    }

    /// Allocate a contiguous `size`-byte physical run from the dedicated
    /// shared-memory backing pool (first-fit).
    fn alloc_shared_memory_pa(&mut self, size: u64) -> Result<u64, ryujinx_horizon_common::Result> {
        for idx in 0..self.shared_memory_free.len() {
            let (base, len) = self.shared_memory_free[idx];
            if len >= size {
                if len == size {
                    self.shared_memory_free.remove(idx);
                } else {
                    self.shared_memory_free[idx] = (base + size, len - size);
                }
                return Ok(base);
            }
        }
        Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY)
    }

    /// Return a previously allocated `[pa, pa + size)` span to the shared-memory
    /// free list, coalescing adjacent spans.
    fn free_shared_memory_pa(&mut self, pa: u64, size: u64) {
        if size == 0 {
            return;
        }
        let pos = self
            .shared_memory_free
            .partition_point(|&(start, _)| start < pa);
        self.shared_memory_free.insert(pos, (pa, size));
        // Coalesce with next span.
        if pos + 1 < self.shared_memory_free.len() {
            let (cur_s, cur_l) = self.shared_memory_free[pos];
            let (next_s, next_l) = self.shared_memory_free[pos + 1];
            if cur_s + cur_l == next_s {
                self.shared_memory_free[pos] = (cur_s, cur_l + next_l);
                self.shared_memory_free.remove(pos + 1);
            }
        }
        // Coalesce with previous span.
        if pos > 0 {
            let (prev_s, prev_l) = self.shared_memory_free[pos - 1];
            let (cur_s, cur_l) = self.shared_memory_free[pos];
            if prev_s + prev_l == cur_s {
                self.shared_memory_free[pos - 1] = (prev_s, prev_l + cur_l);
                self.shared_memory_free.remove(pos);
            }
        }
    }

    /// Shared atomic arbiter waiter-count buckets (`ARBITER_BUCKETS`) for
    /// lock-free Dekker-safe `svcSignalToAddress(Signal)` fast paths.
    #[must_use]
    pub fn arbiter_bucket_counts(
        &self,
    ) -> Arc<[std::sync::atomic::AtomicU32; crate::threading::address_arbiter::ARBITER_BUCKETS]>
    {
        self.arbiter.arbiter_bucket_counts()
    }

    /// Shared condition-variable buckets for the lock-free
    /// `svcSignalProcessWideKey` path
    /// ([`try_signal_idle_condvar`](crate::threading::address_arbiter::try_signal_idle_condvar)).
    #[must_use]
    pub fn condvar_bucket_counts(
        &self,
    ) -> Arc<[std::sync::atomic::AtomicU32; crate::threading::address_arbiter::ARBITER_BUCKETS]>
    {
        self.arbiter.condvar_bucket_counts()
    }

    /// Returns the shared 64-shard synchronization table for `0x1A..0x1D` and
    /// `0x34..0x35`.
    #[must_use]
    pub fn sync_table(&self) -> Arc<SyncTable> {
        Arc::clone(&self.sync_table)
    }

    /// Returns a lock-decoupled memory-management handle for process `pid`
    /// (allowing `0x01..0x06`, `0x2A..0x2D`, `0x90..0x91` to execute without
    /// acquiring the global kernel lock).
    #[must_use]
    pub fn process_memory_handle(&self, pid: u64) -> Option<ProcessMemoryHandle> {
        let process = self.processes.get(&pid)?;
        Some(ProcessMemoryHandle {
            page_table: process.page_table.shared_clone(),
            memory_manager: Arc::clone(&self.memory_manager),
            accounting: Arc::clone(&process.memory_accounting),
        })
    }

    /// Attaches the mailbox `tid`'s wakers publish its wait results to, so the
    /// woken host thread need not re-enter the kernel for them. Without one,
    /// results stay queued for [`take_condvar_result`](Self::take_condvar_result)
    /// and its siblings.
    pub fn attach_wait_result_slot(&mut self, tid: ThreadId, slot: Arc<WaitResultSlot>) {
        if let Some(thread) = self.threads.get_mut(&tid) {
            slot.begin(thread.wait_generation);
            thread.wait_result_slot = Some(slot);
        }
    }

    /// Attaches an opaque host-runtime state object to `tid` so scheduler
    /// reconciliation reads per-thread wake/preemption handles with zero extra
    /// locks while holding [`KernelContext`].
    pub fn attach_thread_host_data(&mut self, tid: ThreadId, data: Arc<dyn Any + Send + Sync>) {
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.host_data = Some(data);
        }
    }

    /// Detaches any host-runtime state object attached to `tid`, reaping the
    /// thread if it has already exited and no handle names it.
    pub fn clear_thread_host_data(&mut self, tid: ThreadId) {
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.host_data = None;
        }
        self.reap_exited_thread(tid);
    }

    /// Returns the host-runtime state object attached to `tid`, if any.
    #[must_use]
    pub fn thread_host_data(&self, tid: ThreadId) -> Option<&(dyn Any + Send + Sync)> {
        self.threads.get(&tid).and_then(|t| t.host_data.as_deref())
    }

    /// Returns the shared `Arc` handle to the host-runtime state object attached
    /// to `tid`, if any.
    #[must_use]
    pub fn thread_host_data_arc(&self, tid: ThreadId) -> Option<&Arc<dyn Any + Send + Sync>> {
        self.threads.get(&tid).and_then(|t| t.host_data.as_ref())
    }

    /// Attaches a lock-free `base_priority` mirror for `tid` (used by the
    /// executor's zero-lock no-op `svcSetThreadPriority` fast path).
    pub fn attach_cached_base_prio(&mut self, tid: ThreadId, slot: Arc<AtomicU8>) {
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.cached_base_prio = Some(slot);
            thread.sync_cached_base_prio();
        }
    }

    /// Returns `pid`'s immutable allowed thread priorities bitmask (`0` = all).
    #[must_use]
    pub fn process_allowed_thread_prios_mask(&self, pid: u64) -> u64 {
        self.processes
            .get(&pid)
            .map_or(0, |p| p.capabilities.allowed_thread_prios_mask)
    }

    /// Packs `pid`'s immutable SVC capability bits `0..128` into a `u128` mask
    /// for zero-lock capability checks on lock-free SVC fast paths.
    #[must_use]
    pub fn process_permitted_svcs_mask(&self, pid: u64) -> u128 {
        let Some(process) = self.processes.get(&pid) else {
            return 0;
        };
        let mut mask = 0u128;
        for svc_id in 0..128usize {
            if process.capabilities.is_svc_permitted(svc_id) {
                mask |= 1u128 << svc_id;
            }
        }
        mask
    }

    /// Whether scheduler queues or pinning state changed since the last
    /// [`Self::select_scheduled_threads`] call.
    #[inline]
    #[must_use]
    pub const fn is_sched_dirty(&self) -> bool {
        self.sched_dirty_cores != 0
    }

    /// Bitmask of virtual cores whose scheduler queue or pinning state changed
    /// since the last selection pass (`0` when clean).
    #[inline]
    #[must_use]
    pub const fn sched_dirty_cores(&self) -> u8 {
        self.sched_dirty_cores
    }

    #[inline]
    const fn all_cores_mask(&self) -> u8 {
        let cores = self.scheduler.cores();
        let clamped = if cores < crate::constants::MAX_CPU_CORES_COUNT {
            cores
        } else {
            crate::constants::MAX_CPU_CORES_COUNT
        };
        ((1u16 << clamped) - 1) as u8
    }

    #[inline]
    const fn mark_core_dirty(&mut self, core: usize) {
        if core < crate::constants::MAX_CPU_CORES_COUNT {
            self.sched_dirty_cores |= 1u8 << core;
        }
    }

    #[inline]
    const fn mark_all_cores_dirty(&mut self) {
        self.sched_dirty_cores |= self.all_cores_mask();
    }

    /// Computes lock-free cooperative-yield hints after [`Self::select_scheduled_threads`]:
    /// - `same_prio[c]`: `true` iff core `c` has `>= 2` runnable threads at its
    ///   selected thread's priority (`svcSleepThread(0)` must rotate).
    /// - `has_unselected`: `true` iff any runnable thread is not currently
    ///   selected on a virtual core.
    /// - `yield_to_any_noop[c]`: `true` iff `!has_unselected` and `selected[c]`
    ///   would immediately return to core `c` under `svcSleepThread(-2)`.
    /// - `eligible_yield_neg1[c]`: `true` iff core `c` has a same-priority
    ///   sibling OR an unselected unpinned suggested thread eligible for core `c`
    ///   with `prio <= selected_prio[c]` (`svcSleepThread(-1)` may rotate or pull).
    #[must_use]
    pub fn scheduler_yield_hints(
        &self,
        selected: &[Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT],
    ) -> SchedulerYieldHints {
        self.scheduler_yield_hints_dirty(selected, self.all_cores_mask(), true)
    }

    /// Dirty-core-aware variant of [`Self::scheduler_yield_hints`]:
    /// - Evaluates `same_prio[c]` only for cores in `touched_mask` when
    ///   `has_unselected` is `true` (when `!has_unselected`, every core has at
    ///   most one runnable thread so `same_prio` is guaranteed all `false`).
    /// - Skips scanning the global `suggested` queue (`fill_eligible_yield_neg1`)
    ///   completely when `compute_yield_neg1` is `false` (i.e. before the title
    ///   has ever invoked `svcSleepThread(-1)`).
    #[must_use]
    pub fn scheduler_yield_hints_dirty(
        &self,
        selected: &[Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT],
        touched_mask: u8,
        compute_yield_neg1: bool,
    ) -> SchedulerYieldHints {
        let cores = self
            .scheduler
            .cores()
            .min(crate::constants::MAX_CPU_CORES_COUNT);
        // Every selected thread is runnable and selected on one core only, so
        // any runnable thread beyond that number is waiting for a core.
        let selected_count = selected[..cores].iter().flatten().count();
        let has_unselected = self.runnable_threads > selected_count;
        let mut same_prio = [false; crate::constants::MAX_CPU_CORES_COUNT];
        let mut yield_to_any_noop = [false; crate::constants::MAX_CPU_CORES_COUNT];
        let mut eligible_yield_neg1 = [false; crate::constants::MAX_CPU_CORES_COUNT];
        let mut has_unselected_for_core = [false; crate::constants::MAX_CPU_CORES_COUNT];
        if has_unselected {
            let mut tm = touched_mask;
            while tm != 0 {
                let c = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                if c < cores {
                    same_prio[c] = self.scheduler.queue().highest_scheduled_bucket_len(c) > 1;
                }
            }
            self.fill_has_unselected_for_core(cores, &mut has_unselected_for_core);
            if compute_yield_neg1 {
                for (c, slot) in eligible_yield_neg1.iter_mut().enumerate().take(cores) {
                    *slot = if (touched_mask & (1u8 << c)) != 0 {
                        same_prio[c]
                    } else {
                        self.scheduler.queue().highest_scheduled_bucket_len(c) > 1
                    };
                }
                self.fill_eligible_yield_neg1(cores, selected, &mut eligible_yield_neg1);
            }
        } else {
            debug_assert!(
                (0..cores).all(|c| self.scheduler.queue().highest_scheduled_bucket_len(c) <= 1)
            );
            if self.low_prio_thread_count == 0 {
                for (slot, sel) in yield_to_any_noop
                    .iter_mut()
                    .zip(selected.iter())
                    .take(cores)
                {
                    *slot = sel.is_some();
                }
            } else {
                for c in 0..cores {
                    yield_to_any_noop[c] = selected[c].is_some_and(|tid| {
                        self.threads
                            .get(&tid)
                            .is_some_and(|t| t.is_pinned || t.priority >= 2)
                    });
                }
            }
        }
        SchedulerYieldHints {
            same_prio,
            has_unselected,
            yield_to_any_noop,
            eligible_yield_neg1,
            has_unselected_for_core,
        }
    }

    /// Populates `has_unselected_for_core[c]` across `0..cores` when at least
    /// one runnable thread is unselected: `true` iff core `c` has another
    /// scheduled runnable thread (`scheduled_count(c) > 1`) OR an eligible
    /// suggested thread that Pass-2 idle-core load balancing would migrate onto
    /// core `c` if `selected[c]` blocks.
    fn fill_has_unselected_for_core(
        &self,
        cores: usize,
        has_unselected_for_core: &mut [bool; crate::constants::MAX_CPU_CORES_COUNT],
    ) {
        let mut need_mask: u8 = 0;
        for (c, slot) in has_unselected_for_core.iter_mut().enumerate().take(cores) {
            if self.scheduler.queue().scheduled_count(c) > 1 {
                *slot = true;
            } else if self.scheduler.queue().has_suggested(c) {
                need_mask |= 1u8 << c;
            }
        }
        if need_mask == 0 {
            return;
        }
        self.scheduler.queue().for_each_suggested_up_to_prio(
            PRIORITIES_COUNT - 1,
            |prio, s, core_mask| {
                if prio < 2 {
                    return true;
                }
                let mut cand_cores = (core_mask as u8) & need_mask;
                if cand_cores == 0 {
                    return true;
                }
                let Some(st) = self.threads.get(&s) else {
                    return true;
                };
                if st.is_pinned {
                    return true;
                }
                let can_supply = !st.active_core_valid
                    || self.scheduler.current(st.active_core) != Some(s)
                    || self.scheduler.queue().scheduled_count(st.active_core) > 1;
                if !can_supply {
                    return true;
                }
                while cand_cores != 0 {
                    let c = cand_cores.trailing_zeros() as usize;
                    cand_cores &= cand_cores - 1;
                    if !self.core_has_pinned_for_process(st.owner_process_id, c) {
                        has_unselected_for_core[c] = true;
                        need_mask &= !(1u8 << c);
                    }
                }
                need_mask != 0
            },
        );
    }

    /// Populates `eligible_yield_neg1[c]` for cores that do not already have a
    /// same-priority sibling when at least one runnable thread is unselected.
    fn fill_eligible_yield_neg1(
        &self,
        cores: usize,
        selected: &[Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT],
        eligible_yield_neg1: &mut [bool; crate::constants::MAX_CPU_CORES_COUNT],
    ) {
        let mut sel_prio = [0usize; crate::constants::MAX_CPU_CORES_COUNT];
        let mut need_mask: u8 = 0;
        let mut max_needed_prio: usize = 0;
        for c in 0..cores {
            if eligible_yield_neg1[c] {
                continue;
            }
            let Some(tid) = selected[c] else {
                continue;
            };
            let p = self
                .threads
                .get(&tid)
                .map_or(PRIORITIES_COUNT - 1, |t| t.priority);
            sel_prio[c] = p;
            need_mask |= 1u8 << c;
            max_needed_prio = max_needed_prio.max(p);
        }
        if need_mask == 0 {
            return;
        }
        self.scheduler.queue().for_each_suggested_up_to_prio(
            max_needed_prio,
            |prio, s, core_mask| {
                let mut cand_cores = (core_mask as u8) & need_mask;
                if cand_cores == 0 {
                    return true;
                }
                let Some(st) = self.threads.get(&s) else {
                    return true;
                };
                if st.is_pinned {
                    return true;
                }
                if st.active_core_valid {
                    let sel = self.scheduler.current(st.active_core);
                    if sel == Some(s) {
                        return true;
                    }
                    if self.low_prio_thread_count > 0 {
                        let sc_prio = sel
                            .and_then(|f| self.threads.get(&f))
                            .map_or(PRIORITIES_COUNT, |f| f.priority);
                        if sc_prio < 2 {
                            return true;
                        }
                    }
                }
                while cand_cores != 0 {
                    let c = cand_cores.trailing_zeros() as usize;
                    cand_cores &= cand_cores - 1;
                    if prio <= sel_prio[c]
                        && !self.core_has_pinned_for_process(st.owner_process_id, c)
                    {
                        eligible_yield_neg1[c] = true;
                        need_mask &= !(1u8 << c);
                    }
                }
                need_mask != 0
            },
        );
    }

    /// Configured application physical memory pool size in bytes.
    #[must_use]
    pub const fn application_pool_size(&self) -> u64 {
        self.application_pool_size
    }

    /// Registers a callback invoked with `(physical_address, pages_count)`
    /// whenever physical pages reach zero kernel references and are returned to
    /// the free pool.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn set_physical_page_free_hook(&mut self, hook: &Arc<dyn Fn(u64, u64) + Send + Sync>) {
        self.memory_manager.lock().set_on_free_pages(hook);
    }

    /// Current monotonic 19.2 MHz Switch system tick (`CNTFREQ_EL0`).
    ///
    /// Shares the exact same epoch and JIT-stall compensation as
    /// `MRS CNTPCT_EL0` via [`ryujinx_common::performance_counter::PerformanceCounter::guest_system_tick`].
    fn current_system_tick(&mut self) -> u64 {
        let now_ticks =
            ryujinx_common::performance_counter::PerformanceCounter::guest_system_tick();
        self.system_tick = now_ticks.max(self.system_tick.saturating_add(1));
        self.system_tick
    }

    /// Closes a handle in `pid`'s kernel handle table and releases any owned
    /// kernel object (session, event, transfer memory) associated with it.
    /// Returns `true` if `handle` existed in the process handle table.
    pub fn close_handle(&mut self, pid: u64, handle: i32) -> bool {
        let obj = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle));
        let closed = self
            .processes
            .get_mut(&pid)
            .is_some_and(|p| p.handle_table.close_handle(handle));
        if closed {
            if let Some(obj) = obj {
                match obj {
                    KObjectId::Session(id) => {
                        self.sessions.remove(&id);
                    }
                    KObjectId::TransferMemory(id) => {
                        if let Some(tmem) = self.transfer_memories.remove(&id) {
                            if !tmem.is_mapped() && tmem.size() > 0 {
                                if let Some(creator) = self.processes.get_mut(&tmem.creator_pid()) {
                                    let _ = creator
                                        .page_table
                                        .unborrow_transfer_memory(tmem.address(), tmem.size());
                                }
                            }
                        }
                    }
                    KObjectId::CodeMemory(id) => {
                        if let Some(cmem) = self.code_memories.remove(&id) {
                            if !cmem.is_mapped() && !cmem.is_owner_mapped() && cmem.size_bytes() > 0
                            {
                                if let Some(owner) = self.processes.get_mut(&cmem.owner_pid()) {
                                    let _ = owner
                                        .page_table
                                        .unborrow_code_memory(cmem.address(), cmem.size_bytes());
                                }
                            }
                        }
                    }
                    KObjectId::Event(id) => {
                        self.service_events.remove(&id);
                    }
                    KObjectId::SharedMemory(id) => {
                        if let Some(shmem) = self.shared_memories.remove(&id) {
                            let mut mm = self.memory_manager.lock();
                            for node in shmem.page_list().nodes() {
                                mm.decrement_pages_reference_count(node.address, node.pages_count);
                            }
                            drop(mm);
                        }
                    }
                    KObjectId::Thread(tid) => {
                        self.sync_table.unregister_thread_handle(handle);
                        if let Some(refs) = self.thread_handle_refs.get_mut(&tid) {
                            *refs -= 1;
                            if *refs == 0 {
                                self.thread_handle_refs.remove(&tid);
                            }
                        }
                        self.reap_exited_thread(tid);
                    }
                    KObjectId::Process(_) => {}
                }
            }
        }
        closed
    }

    /// Looks up a process.
    #[must_use]
    pub fn process(&self, pid: u64) -> Option<&KProcess> {
        self.processes.get(&pid)
    }

    /// Looks up a mutable process (used by HLE services such as `ldr:ro` to map
    /// process code memory).
    #[must_use]
    pub fn process_mut(&mut self, pid: u64) -> Option<&mut KProcess> {
        self.processes.get_mut(&pid)
    }

    /// Resolves a `KTransferMemory` handle in `pid` to its guest `(address, size)`
    /// region without closing the handle (used by `ILibraryAppletCreator`
    /// `CreateTransferMemoryStorage` / `CreateHandleStorage`).
    #[must_use]
    pub fn transfer_memory_region(&self, pid: u64, handle: i32) -> Option<(u64, u64)> {
        let obj = self.processes.get(&pid)?.handle_table.get_object(handle)?;
        let KObjectId::TransferMemory(id) = obj else {
            return None;
        };
        let tmem = self.transfer_memories.get(&id)?;
        Some((tmem.address(), tmem.size()))
    }

    /// Looks up a thread.
    #[must_use]
    pub fn thread(&self, tid: ThreadId) -> Option<&KThread> {
        self.threads.get(&tid)
    }

    /// Kernel validation and state transition for `svcSetThreadActivity` (SVC 0x32),
    /// mirroring C# `Syscall.SetThreadActivity` + `KThread.SetActivity`.
    ///
    /// # Errors
    ///
    /// Returns Horizon `INVALID_HANDLE`, `INVALID_THREAD`, or `INVALID_STATE` on
    /// invalid arguments or redundant pause/resume transitions.
    pub fn set_thread_activity(
        &mut self,
        pid: u64,
        current_tid: ThreadId,
        handle: i32,
        pause: bool,
    ) -> Result<ThreadId, ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        let Some(target) = self.resolve_thread(pid, handle) else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        if target == current_tid {
            return Err(kernel_result::INVALID_THREAD);
        }
        let Some(thread) = self.threads.get_mut(&target) else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        if thread.owner_process_id != pid {
            return Err(kernel_result::INVALID_HANDLE);
        }
        let mut enqueue_info: Option<EnqueueThreadInfo> = None;
        let mut dequeue_info: Option<(usize, usize, bool, u64)> = None;
        if !thread.terminated {
            if pause {
                if thread.activity_paused {
                    return Err(kernel_result::INVALID_STATE);
                }
                let was_runnable = thread.is_runnable();
                thread.activity_paused = true;
                thread.sched_state = ThreadSchedState::from_bits(
                    thread.sched_state.bits() | ThreadSchedState::THREAD_PAUSE_FLAG,
                );
                if was_runnable {
                    dequeue_info = Some((
                        thread.priority,
                        thread.active_core,
                        thread.active_core_valid,
                        thread.affinity_mask,
                    ));
                }
            } else {
                if !thread.activity_paused {
                    return Err(kernel_result::INVALID_STATE);
                }
                let was_runnable = thread.is_runnable();
                thread.activity_paused = false;
                thread.sched_state = ThreadSchedState::from_bits(
                    thread.sched_state.bits() & !ThreadSchedState::THREAD_PAUSE_FLAG,
                );
                if !was_runnable && thread.is_runnable() {
                    redirect_thread_to_idle_core(
                        &self.scheduler,
                        &self.processes,
                        self.pinned_thread_count,
                        thread,
                    );
                    enqueue_info = Some(EnqueueThreadInfo::from_thread(thread));
                }
            }
        }
        if let Some((prio, core, valid, mask)) = dequeue_info {
            self.dequeue_thread_from_scheduler(target, prio, core, valid, mask);
        } else if let Some(info) = enqueue_info {
            self.enqueue_thread_in_scheduler_known(target, info, false, true);
        }
        Ok(target)
    }

    /// Kernel validation for `svcGetThreadContext3` (SVC 0x33), mirroring C#
    /// `Syscall.GetThreadContext3` + `KThread.GetThreadContext3`.
    ///
    /// # Errors
    ///
    /// Returns Horizon `INVALID_HANDLE`, `INVALID_THREAD`, or `INVALID_STATE`
    /// (if the target thread is not currently paused via `svcSetThreadActivity`).
    pub fn validate_get_thread_context3(
        &self,
        pid: u64,
        current_tid: ThreadId,
        handle: i32,
    ) -> Result<ThreadId, ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        let Some(target) = self.resolve_thread(pid, handle) else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        if target == current_tid {
            return Err(kernel_result::INVALID_THREAD);
        }
        let Some(thread) = self.threads.get(&target) else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        if thread.owner_process_id != pid {
            return Err(kernel_result::INVALID_HANDLE);
        }
        if !thread.activity_paused {
            return Err(kernel_result::INVALID_STATE);
        }
        Ok(target)
    }

    /// Describes why `tid` is currently blocked (which kernel wait primitive and
    /// on what guest address / event), or `None` if it is on no wait list.
    /// Bring-up diagnostic only -- classifies a parked thread so a boot stall can
    /// be read as "wrongly parked (a dropped wake)" versus "waiting on an external
    /// event the HLE never drives".
    #[must_use]
    pub fn describe_thread_wait(&self, tid: ThreadId) -> Option<String> {
        if let Some(desc) = self.sync_table.describe_wait(tid) {
            return Some(desc);
        }
        if let Some(addr) = self.arbiter.condvar_wait_address(tid) {
            let mutex = self
                .condvar_mutex_address
                .get(&tid)
                .copied()
                .unwrap_or_default();
            return Some(format!("condvar-wait cond_var={addr:#x} mutex={mutex:#x}"));
        }
        if let Some(addr) = self.arbiter.arbiter_wait_address(tid) {
            return Some(format!("arbiter-wait address={addr:#x}"));
        }
        if let Some(addr) = self.threads.get(&tid).and_then(|t| t.waiting_mutex) {
            return Some(format!("mutex-lock waiter on lock_word={addr:#x}"));
        }
        if let Some((id, kind)) = self
            .events
            .iter()
            .find(|(_, e)| e.readable.has_waiter(tid))
            .map(|(id, _)| (*id, "kernel"))
            .or_else(|| {
                self.service_events
                    .iter()
                    .find(|(_, e)| {
                        e.lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .has_waiter(tid)
                    })
                    .map(|(id, _)| (*id, "service"))
            })
        {
            return Some(format!(
                "sync-wait event id={id} kind={kind} signaled={}",
                self.event_is_signaled(id)
            ));
        }
        // A blocking `svcWaitSynchronization` with no event registration left
        // is waiting purely on thread exits (a join).
        if let Some(wait) = self.sync_waits.get(&tid) {
            return Some(format!("sync-wait targets={:?}", wait.targets));
        }
        if let Some(ev) = self.ipc_event_waits.get(&tid) {
            let signaled = ev
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_signaled();
            return Some(format!("ipc-event-wait signaled={signaled}"));
        }
        None
    }

    /// Looks up a session by kernel-object id.
    #[must_use]
    pub fn session(&self, id: u64) -> Option<&crate::ipc::KSession> {
        self.sessions.get(&id)
    }

    /// Creates a started process from its identity and capabilities.
    ///
    /// # Errors
    ///
    /// Propagates handle-table sizing errors from [`KProcess::new`].
    pub fn create_process(
        &mut self,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        let pid = self.next_pid;
        self.next_pid += 1;
        let mut process = KProcess::new(pid, title_id, name, capabilities)?;
        process.state = ProcessState::Started;
        self.processes.insert(pid, process);
        Ok(pid)
    }

    /// Creates a started process whose page table is bound to `backend` -- the
    /// real host-mapped guest memory (Phase 6). The memory syscalls
    /// (`svcSetHeapSize`, `svcMapMemory`, ...) then operate on actual pages and
    /// can alias them, rather than tracking bookkeeping alone.
    ///
    /// # Errors
    ///
    /// Propagates handle-table sizing errors from [`KProcess::new_with_backend`].
    pub fn create_process_with_backend(
        &mut self,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
        backend: Box<dyn PageTableBackend>,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        let pid = self.next_pid;
        self.next_pid += 1;
        let mut process = KProcess::new_with_backend(pid, title_id, name, capabilities, backend)?;
        process.state = ProcessState::Started;
        self.processes.insert(pid, process);
        Ok(pid)
    }

    /// Creates a started process whose page table is bound to `backend` and uses
    /// the supplied address-space `layout` -- the image-derived layout a loaded
    /// program needs (its code region sized to the image), shared with the JIT's
    /// host-mapped address space so both page tables agree on region boundaries.
    ///
    /// # Errors
    ///
    /// Propagates handle-table sizing errors from
    /// [`KProcess::new_with_backend_and_layout`].
    pub fn create_process_with_backend_and_layout(
        &mut self,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
        backend: Box<dyn PageTableBackend>,
        layout: crate::memory::AddressSpaceLayout,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        let pid = self.next_pid;
        self.next_pid += 1;
        let mut process = KProcess::new_with_backend_and_layout(
            pid,
            title_id,
            name,
            capabilities,
            backend,
            layout,
        )?;
        process.state = ProcessState::Started;
        self.processes.insert(pid, process);
        Ok(pid)
    }

    /// Generates a process handle for thread `tid` in process `pid` -- the main
    /// thread handle the kernel hands a freshly started process in `X1`.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown or
    /// its handle table is exhausted.
    pub fn generate_thread_handle(
        &mut self,
        pid: u64,
        tid: ThreadId,
    ) -> Result<i32, ryujinx_horizon_common::Result> {
        let handle = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?
            .handle_table
            .generate_handle(KObjectId::Thread(tid))?;
        self.sync_table.register_thread_handle(handle, tid);
        *self.thread_handle_refs.entry(tid).or_insert(0) += 1;
        Ok(handle)
    }

    /// Maps `pages` identity-backed pages at `va` into process `pid`'s page table
    /// with the given `state` and `permission` -- the loader places a program's
    /// code/stack/TLS through this so the memory syscalls (`svcQueryMemory`, ...)
    /// report the real layout. Identity-backed (physical address == `va`) so the
    /// mapping is consistent with the shared host reservation the JIT executes
    /// against: committing the pages here makes them readable by the JIT, and the
    /// process page table is then the single authority on the region's state.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown or the
    /// range is invalid for `state` or already mapped.
    pub fn map_process_region(
        &mut self,
        pid: u64,
        va: u64,
        pages: u64,
        state: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let process = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?;
        let mut list = KPageList::new();
        list.add_range(va, pages);
        process.page_table.map_pages(va, &list, state, permission)
    }

    /// Unmaps a previously-mapped region (such as a retiring worker thread's
    /// `THREAD_LOCAL` page) from `pid`'s page table so the virtual address can
    /// be reused.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown or
    /// the range does not match `state`.
    pub fn unmap_process_region(
        &mut self,
        pid: u64,
        va: u64,
        pages: u64,
        state: MemoryState,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let process = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?;
        process.page_table.unmap_pages(va, pages, state).map(|_| ())
    }

    /// Maps a kernel-created `KSharedMemory` handle (from `svcCreateSharedMemory`)
    /// into `pid`'s page table. Returns `None` if `handle` does not refer to a
    /// kernel-owned `KSharedMemory` (allowing callers to check HLE service
    /// shared memories separately).
    pub fn map_kernel_shared_memory(
        &mut self,
        pid: u64,
        handle: i32,
        va: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Option<Result<(), ryujinx_horizon_common::Result>> {
        let KObjectId::SharedMemory(id) =
            self.processes.get(&pid)?.handle_table.get_object(handle)?
        else {
            return None;
        };
        let shmem = self.shared_memories.get(&id)?.clone();
        let process = self.processes.get_mut(&pid)?;
        Some(shmem.map_into_process(&mut process.page_table, va, size, pid, permission))
    }

    /// Unmaps a kernel-created `KSharedMemory` handle from `pid`'s page table.
    /// Returns `None` if `handle` does not refer to a kernel-owned `KSharedMemory`.
    pub fn unmap_kernel_shared_memory(
        &mut self,
        pid: u64,
        handle: i32,
        va: u64,
        size: u64,
    ) -> Option<Result<(), ryujinx_horizon_common::Result>> {
        let KObjectId::SharedMemory(id) =
            self.processes.get(&pid)?.handle_table.get_object(handle)?
        else {
            return None;
        };
        let shmem = self.shared_memories.get(&id)?.clone();
        let process = self.processes.get_mut(&pid)?;
        Some(shmem.unmap_from_process(&mut process.page_table, va, size))
    }

    /// Finds an unmapped TLS page range of `pages` pages inside `pid`'s
    /// TLS/IO region starting from `start_hint` (wrapping around if needed).
    #[must_use]
    pub fn find_free_tls_page(
        &self,
        pid: u64,
        start_hint: u64,
        pages: u64,
        limit: u64,
    ) -> Option<u64> {
        let process = self.processes.get(&pid)?;
        process
            .page_table
            .find_free_tls_region(start_hint, pages, limit)
    }

    /// Sets the permission of `[va, va + size)` in `pid`'s address space,
    /// preserving each block's memory state -- the `svcSetProcessMemoryPermission`
    /// / C# `KProcess.MemoryManager.SetProcessMemoryPermission` path. Used after a
    /// loaded image's bytes are written, to apply faithful per-segment
    /// permissions (text `R-X`, rodata `R--`) without faulting the initial write.
    ///
    /// # Errors
    ///
    /// Returns an error if `pid` is unknown or the range is not fully mapped.
    pub fn set_process_memory_permission(
        &mut self,
        pid: u64,
        va: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let process = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?;
        process
            .page_table
            .set_memory_permission(va, size, permission)
    }

    /// Set a process's system-resource (personal mm heap) size in bytes -- the
    /// NPDM `system_resource_size`, reported by `svcGetInfo`
    /// `SystemResourceSizeTotal`. The loader calls this after creating the process
    /// (a process that declares none keeps the default `0`).
    pub fn set_process_system_resource_size(&mut self, pid: u64, size: u64) {
        if let Some(process) = self.processes.get_mut(&pid) {
            process
                .memory_accounting
                .system_resource_size
                .store(size, Ordering::Release);
        }
    }

    /// Set a process's non-heap committed memory (loaded image + main-thread
    /// stack), reported as part of `svcGetInfo` `UsedMemorySize`. The loader calls
    /// this after mapping the image and stack.
    pub fn set_process_image_and_stack_size(&mut self, pid: u64, size: u64) {
        if let Some(process) = self.processes.get_mut(&pid) {
            process.image_and_stack_size = size;
        }
    }

    /// Mark a process as an application (the booted title), so `svcGetInfo`
    /// `IsApplication` reports `1`. C# sets this from the
    /// `ProcessCreationFlags.IsApplication` flag the application loader passes; the
    /// loader calls this after creating the process for a real program image.
    pub fn set_process_is_application(&mut self, pid: u64, is_application: bool) {
        if let Some(process) = self.processes.get_mut(&pid) {
            process.is_application = is_application;
        }
    }

    /// Sets `pid`'s default CPU core (from `main.npdm` `DefaultCpuId`), used for
    /// the main thread and for `svcCreateThread` / `svcSetThreadCoreMask` with
    /// `IDEAL_CORE_USE_PROCESS_VALUE` (`-2`).
    pub fn set_process_default_cpu_core(&mut self, pid: u64, core: usize) {
        let clamped = core.min(self.scheduler.cores().saturating_sub(1));
        if let Some(process) = self.processes.get_mut(&pid) {
            process.default_cpu_core = clamped;
        }
    }

    /// Record the guest address of the process's user exception-context page (a
    /// zeroed TLS-region entry the loader allocates + maps), reported by
    /// `svcGetInfo` `UserExceptionContextAddress`. C# `KProcess.ParseProcessInfo`
    /// allocates this via `AllocateThreadLocalStorage`; here the executor's TLS
    /// allocator maps the page and hands its address to this setter.
    pub fn set_process_user_exception_context_address(&mut self, pid: u64, address: u64) {
        if let Some(process) = self.processes.get_mut(&pid) {
            process.user_exception_context_address = address;
        }
    }

    /// Maps a service-owned shared-memory region into `pid`'s address space at
    /// `va` as [`MemoryState::SHARED_MEMORY`] (`svcMapSharedMemory`). The region
    /// is backed by contiguous physical pages allocated from the dedicated
    /// `SHARED_MEMORY_POOL_BASE` pool (disjoint from the application heap pool)
    /// so ASLR shared-memory mappings can never physically alias live heap pages.
    ///
    /// The pages are mapped **read-write** so the owning service can populate the
    /// region; the caller tightens the protection to the guest's requested
    /// permission with [`protect_shared_memory`](Self::protect_shared_memory) once
    /// the bytes are written. `size` must be a non-zero multiple of the page size.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown,
    /// `size` is not a non-zero page multiple, the shared-memory pool is full,
    /// or the target range is not free.
    pub fn map_shared_memory(
        &mut self,
        pid: u64,
        va: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        if size == 0 || size % PAGE_SIZE != 0 {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_SIZE);
        }
        if !self.processes.contains_key(&pid) {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_HANDLE);
        }
        let pa = self.alloc_shared_memory_pa(size)?;
        let mut list = KPageList::new();
        list.add_range(pa, size / PAGE_SIZE);
        let map_res = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?
            .page_table
            .map_pages(
                va,
                &list,
                MemoryState::SHARED_MEMORY,
                KMemoryPermission::READ_AND_WRITE,
            );
        if let Err(err) = map_res {
            self.free_shared_memory_pa(pa, size);
            return Err(err);
        }
        self.shared_memory_mappings.insert((pid, va), (pa, size));
        Ok(())
    }

    /// Sets the protection of a mapped region in `pid` to `permission` -- used to
    /// tighten a freshly-populated shared-memory region to the guest's requested
    /// permission (`svcMapSharedMemory`'s final permission argument). `size` must
    /// be a non-zero multiple of the page size.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown,
    /// `size` is not a non-zero page multiple, or the range is not fully mapped.
    pub fn protect_shared_memory(
        &mut self,
        pid: u64,
        va: u64,
        size: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        if size == 0 || size % PAGE_SIZE != 0 {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_SIZE);
        }
        self.processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?
            .page_table
            .set_memory_permission(va, size, permission)
    }

    /// Unmaps a shared-memory region previously mapped by
    /// [`map_shared_memory`](Self::map_shared_memory) (`svcUnmapSharedMemory`),
    /// returning the range to the unmapped state. `va` and `size` must be those of
    /// the mapping: a partial unmap would free physical pages still in use.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::Result`] if the process is unknown, no
    /// shared memory was mapped at `va`, or `size` is not the size it was mapped
    /// with.
    pub fn unmap_shared_memory(
        &mut self,
        pid: u64,
        va: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        if size == 0 || size % PAGE_SIZE != 0 {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_SIZE);
        }
        let process = self
            .processes
            .get_mut(&pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_HANDLE)?;
        let &(pa, mapped_size) = self
            .shared_memory_mappings
            .get(&(pid, va))
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_MEM_STATE)?;
        if size != mapped_size {
            return Err(ryujinx_horizon_common::kernel_result::INVALID_SIZE);
        }
        process
            .page_table
            .unmap_pages(va, size / PAGE_SIZE, MemoryState::SHARED_MEMORY)?;
        self.shared_memory_mappings.remove(&(pid, va));
        self.free_shared_memory_pa(pa, size);
        Ok(())
    }

    /// Creates a thread in `pid` (initially paused) and registers it.
    #[allow(clippy::too_many_arguments)]
    pub fn create_thread(
        &mut self,
        pid: u64,
        name: impl Into<String>,
        entrypoint: u64,
        argument: u64,
        stack_top: u64,
        priority: usize,
        core: usize,
    ) -> ThreadId {
        let tid = self.next_tid;
        self.next_tid += 1;
        let thread = KThread::new(
            tid, pid, name, entrypoint, argument, stack_top, priority, core,
        );
        if let Some(process) = self.processes.get_mut(&pid) {
            process.add_thread(tid);
        }
        if priority < 2 {
            self.low_prio_thread_count += 1;
        }
        self.threads.insert(tid, thread);
        self.sync_table
            .sync_thread_priority(tid, priority, priority, false);
        tid
    }

    #[inline]
    const fn adjust_low_prio_count(&mut self, old_prio: usize, new_prio: usize) {
        let was_low = old_prio < 2;
        let is_low = new_prio < 2;
        if !was_low && is_low {
            self.low_prio_thread_count += 1;
        } else if was_low && !is_low {
            self.low_prio_thread_count = self.low_prio_thread_count.saturating_sub(1);
        }
    }

    /// Makes a registered thread runnable (schedules it).
    pub fn start_thread(&mut self, tid: ThreadId) {
        let enqueue_info = {
            let Some(thread) = self.threads.get_mut(&tid) else {
                return;
            };
            if thread.terminated || thread.sched_state.low() == ThreadSchedState::RUNNING.low() {
                return;
            }
            let was_runnable = thread.is_runnable();
            let high = thread.sched_state.high();
            thread.sched_state =
                ThreadSchedState::from_bits(high | ThreadSchedState::RUNNING.low());
            if !was_runnable && thread.is_runnable() {
                redirect_thread_to_idle_core(
                    &self.scheduler,
                    &self.processes,
                    self.pinned_thread_count,
                    thread,
                );
                Some(EnqueueThreadInfo::from_thread(thread))
            } else {
                None
            }
        };
        if let Some(info) = enqueue_info {
            self.enqueue_thread_in_scheduler_known(tid, info, false, true);
        }
    }

    /// Terminates thread `tid` (e.g. when a worker thread returns via the exit
    /// sentinel without invoking `svcExitThread`), removing it from the
    /// scheduler queues and waking any joiners.
    pub fn terminate_thread_by_id(&mut self, tid: ThreadId) {
        self.terminate_thread(tid);
    }

    /// Insert `tid` into its `active_core` scheduled queue (if valid) and into
    /// the suggested queues of all other cores allowed by its `affinity_mask`.
    fn enqueue_thread_in_scheduler(&mut self, tid: ThreadId, prepend: bool) {
        let Some(info) = self.threads.get_mut(&tid).map(|thread| {
            if !prepend {
                redirect_thread_to_idle_core(
                    &self.scheduler,
                    &self.processes,
                    self.pinned_thread_count,
                    thread,
                );
            }
            EnqueueThreadInfo::from_thread(thread)
        }) else {
            return;
        };
        self.enqueue_thread_in_scheduler_known(tid, info, prepend, false);
    }

    /// Insert `tid` using pre-fetched scheduling metadata `info`.
    ///
    /// When `fresh` is `true`, the caller guarantees `tid` is transitioning
    /// from a non-runnable state and is not present in any priority queue,
    /// bypassing linear duplicate scans via `schedule_fresh` / `suggest_fresh`.
    fn enqueue_thread_in_scheduler_known(
        &mut self,
        tid: ThreadId,
        info: EnqueueThreadInfo,
        prepend: bool,
        fresh: bool,
    ) {
        self.runnable_threads += 1;
        let cores = self.scheduler.cores().min(64);
        let cores_mask = if cores >= 64 {
            u64::MAX
        } else {
            (1u64 << cores) - 1
        };
        let has_scheduled_before =
            info.valid && info.core < cores && self.scheduler.queue().has_scheduled(info.core);
        if info.valid && info.core < cores {
            self.mark_core_dirty(info.core);
            if prepend {
                self.scheduler
                    .queue_mut()
                    .schedule_prepend(info.prio, info.core, tid);
            } else if fresh {
                self.scheduler
                    .queue_mut()
                    .schedule_fresh(info.prio, info.core, tid);
            } else {
                self.scheduler.make_runnable(tid, info.prio, info.core);
            }
        } else {
            self.mark_all_cores_dirty();
        }
        if self.idle_cores_mask != 0 && has_scheduled_before {
            self.sched_dirty_cores |= self.idle_cores_mask;
        }
        let exclude = if info.valid && info.core < cores {
            1u64 << info.core
        } else {
            0
        };
        let suggest_mask = (info.mask & cores_mask) & !exclude;
        if suggest_mask != 0 {
            if fresh {
                self.scheduler
                    .queue_mut()
                    .suggest_mask_fresh(info.prio, suggest_mask, tid);
            } else {
                self.scheduler
                    .queue_mut()
                    .suggest_mask(info.prio, suggest_mask, tid);
            }
        }
    }

    /// Remove `tid` from its scheduled queue (if valid) and the global
    /// suggested queue described by `(prio, core, valid, mask)`.
    fn dequeue_thread_from_scheduler(
        &mut self,
        tid: ThreadId,
        prio: usize,
        core: usize,
        valid: bool,
        mask: u64,
    ) {
        self.runnable_threads = self.runnable_threads.saturating_sub(1);
        let cores = self.scheduler.cores().min(64);
        if valid && core < cores {
            self.mark_core_dirty(core);
            self.scheduler.make_unrunnable(tid, prio, core);
        } else {
            self.mark_all_cores_dirty();
        }
        let cores_mask = if cores >= 64 {
            u64::MAX
        } else {
            (1u64 << cores) - 1
        };
        let exclude = if valid && core < cores {
            1u64 << core
        } else {
            0
        };
        if ((mask & cores_mask) & !exclude) != 0 {
            self.scheduler.queue_mut().unsuggest_all(prio, tid);
        }
    }

    /// Move a runnable thread `tid` to `dst_core` (`Some(core)` to schedule on
    /// `core`, `None` to detach onto suggested queues), mirroring C#
    /// `KPriorityQueue.TransferToCore`.
    fn transfer_thread_to_core(&mut self, tid: ThreadId, dst_core: Option<usize>) {
        let Some((prio, src_core, src_valid, mask)) = self.threads.get(&tid).map(|t| {
            (
                t.priority,
                t.active_core,
                t.active_core_valid,
                t.affinity_mask,
            )
        }) else {
            return;
        };
        let src = src_valid.then_some(src_core);
        if src == dst_core {
            return;
        }
        if let Some(s) = src {
            self.mark_core_dirty(s);
        }
        if let Some(d) = dst_core {
            self.mark_core_dirty(d);
        } else {
            self.mark_all_cores_dirty();
        }
        if let Some(thread) = self.threads.get_mut(&tid) {
            if let Some(d) = dst_core {
                thread.active_core = d;
                thread.active_core_valid = true;
            } else {
                thread.active_core_valid = false;
            }
        }
        let cores = self.scheduler.cores().min(64);
        let remove_mask = dst_core.filter(|&d| d < cores).map_or(0, |d| 1u64 << d);
        let add_mask = src
            .filter(|&s| s < cores && ((mask >> s) & 1) != 0)
            .map_or(0, |s| 1u64 << s);
        if let Some(s) = src {
            self.scheduler.make_unrunnable(tid, prio, s);
        }
        if remove_mask != 0 || add_mask != 0 {
            self.scheduler
                .queue_mut()
                .update_suggested_cores(prio, tid, add_mask, remove_mask);
        }
        if let Some(d) = dst_core {
            self.scheduler.make_runnable(tid, prio, d);
        }
    }

    /// Recomputes dynamic priority for `tid` and any upstream mutex owners
    /// after an external sharded waiter removal (e.g. thread retirement).
    pub fn recompute_priority_inheritance(&mut self, tid: ThreadId) {
        self.update_priority_inheritance(tid, None);
    }

    pub(crate) fn update_priority_inheritance_pub(
        &mut self,
        start_tid: ThreadId,
        prepend_tid: Option<ThreadId>,
    ) {
        self.update_priority_inheritance(start_tid, prepend_tid);
    }

    /// Computes `tid`'s effective dynamic priority across `base_prio`, any
    /// kernel-owned `held_contended_mutexes`, and all sharded mutex waiters
    /// currently held by `tid`.
    fn compute_effective_priority(&self, tid: ThreadId, base_prio: usize) -> usize {
        let mut highest = base_prio;
        if let Some(thread) = self.threads.get(&tid) {
            if !thread.held_contended_mutexes.is_empty() {
                for addr in thread.held_contended_mutexes.iter() {
                    if let Some(lock) = self.mutex_locks.get(&addr) {
                        for &waiter in lock.waiters.iter() {
                            if let Some(wp) = self.threads.get(&waiter).map(|w| w.priority) {
                                if wp < highest {
                                    highest = wp;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.sync_table.for_each_held_waiter(tid, |waiter| {
            if let Some(wp) = self.threads.get(&waiter).map(|w| w.priority) {
                if wp < highest {
                    highest = wp;
                }
            }
        });
        highest
    }

    /// Updates `tid`'s dynamic priority in the thread table, scheduler queues,
    /// low-priority accounting, and lock-free [`SyncTable`] priority mirror.
    fn apply_thread_priority_change(
        &mut self,
        tid: ThreadId,
        old_prio: usize,
        highest: usize,
        prepend_tid: Option<ThreadId>,
    ) {
        let Some((base_prio, is_pinned, runnable, terminated, core, valid, mask)) =
            self.threads.get(&tid).map(|t| {
                (
                    t.base_priority,
                    t.is_pinned,
                    t.is_runnable(),
                    t.terminated,
                    t.active_core,
                    t.active_core_valid,
                    t.affinity_mask,
                )
            })
        else {
            return;
        };
        if runnable {
            self.dequeue_thread_from_scheduler(tid, old_prio, core, valid, mask);
        }
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.priority = highest;
        }
        if !terminated {
            self.adjust_low_prio_count(old_prio, highest);
        }
        self.sync_table
            .sync_thread_priority(tid, highest, base_prio, is_pinned);
        if runnable {
            self.enqueue_thread_in_scheduler(tid, prepend_tid == Some(tid));
        }
    }

    /// Recompute dynamic priority for `start_tid` and any upstream mutex owners
    /// it blocks on (Horizon OS mutex priority inheritance, mirroring C#
    /// `KThread.UpdatePriorityInheritance`) in O(deg) using per-thread
    /// `held_contended_mutexes` and [`SyncTable`] held-waiter lists.
    fn update_priority_inheritance(&mut self, start_tid: ThreadId, prepend_tid: Option<ThreadId>) {
        let mut current = Some(start_tid);
        for _ in 0..64 {
            let Some(tid) = current else {
                break;
            };
            let Some((base_prio, initial_prio, runnable)) = self
                .threads
                .get(&tid)
                .map(|t| (t.base_priority, t.priority, t.is_runnable()))
            else {
                break;
            };
            let mut old_prio = initial_prio;
            let mut highest = self.compute_effective_priority(tid, base_prio);
            if highest != old_prio {
                self.apply_thread_priority_change(tid, old_prio, highest, prepend_tid);
                old_prio = highest;
            }
            // Dekker barrier paired with `SyncTable`'s shard-only waiter
            // removals (`pop_mutex_handoff`, `assign_mutex_pi_owner`,
            // `timeout_mutex_in_shard`): each removal clears `tid`'s held
            // waiters (`inline_ctrl` / `overflow_count`) before `fence(SeqCst)`
            // and then calls `may_be_pi_boosted(tid)` (`priority`/`base_priority`
            // `SeqCst` loads). Whenever `tid` remains PI-boosted (`highest <
            // base_prio`), `sync_thread_priority` has already published the
            // boosted pair; executing `fence(SeqCst)` and re-scanning
            // `for_each_held_waiter(tid)` ensures that either the unlock
            // observes `may_be_pi_boosted(tid) == true` and schedules a kernel
            // deboost, or we observe the removal here and drop the stale boost
            // immediately.
            if highest < base_prio {
                for _ in 0..4 {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let recheck = self.compute_effective_priority(tid, base_prio);
                    if recheck == highest {
                        break;
                    }
                    self.apply_thread_priority_change(tid, old_prio, recheck, prepend_tid);
                    old_prio = recheck;
                    highest = recheck;
                    if highest >= base_prio {
                        break;
                    }
                }
            }
            if highest == initial_prio {
                break;
            }
            // A runnable thread cannot be blocked in any mutex waiter queue.
            if runnable {
                break;
            }
            // Propagate transitively in O(1) if `tid` is itself waiting on a mutex.
            current = self
                .sync_table
                .waiting_owner(tid)
                .or_else(|| {
                    self.threads
                        .get(&tid)
                        .and_then(|t| t.waiting_mutex)
                        .and_then(|addr| self.mutex_locks.get(&addr))
                        .and_then(|lock| lock.pi_owner)
                })
                .filter(|&owner| owner != tid);
        }
    }

    /// `true` if `tid` is currently preemption-pinned on any core of `pid`.
    #[must_use]
    pub fn is_thread_pinned(&self, pid: u64, tid: ThreadId) -> bool {
        self.pinned_thread_count > 0
            && self
                .threads
                .get(&tid)
                .is_some_and(|t| t.is_pinned && t.owner_process_id == pid)
            && self
                .processes
                .get(&pid)
                .is_some_and(|p| p.pinned_threads.contains(&Some(tid)))
    }

    /// Pin `tid` to `core` for Horizon OS user-mode preemption disable
    /// (`TLS[0x100] UserDisableCount != 0`, mirroring C# `KProcess.PinThread` +
    /// `KThread.Pin`). Returns `true` iff this call newly pinned `tid` (so the
    /// caller should set `TLS[0x102] UserInterruptFlag = 1`).
    pub fn try_pin_thread(&mut self, pid: u64, core: usize, tid: ThreadId) -> bool {
        let cores = self
            .scheduler
            .cores()
            .min(crate::constants::MAX_CPU_CORES_COUNT);
        if core >= cores {
            return false;
        }
        let Some(allowed_mask) = self.processes.get(&pid).and_then(|p| {
            p.pinned_threads[core]
                .is_none()
                .then_some(p.capabilities.allowed_thread_prios_mask)
        }) else {
            return false;
        };
        let Some((was_runnable, old_prio, old_core, old_valid, old_mask)) =
            self.threads.get(&tid).and_then(|t| {
                (!t.terminated && !t.is_pinned && t.owner_process_id == pid).then_some((
                    t.is_runnable(),
                    t.priority,
                    t.active_core,
                    t.active_core_valid,
                    t.affinity_mask,
                ))
            })
        else {
            return false;
        };
        let boost_prio = if allowed_mask != 0 {
            (allowed_mask.trailing_zeros() as usize).saturating_sub(1)
        } else {
            2
        };
        if was_runnable {
            self.dequeue_thread_from_scheduler(tid, old_prio, old_core, old_valid, old_mask);
        }
        if let Some(process) = self.processes.get_mut(&pid) {
            process.pinned_threads[core] = Some(tid);
        }
        self.pinned_thread_count += 1;
        self.mark_core_dirty(core);
        if old_valid {
            self.mark_core_dirty(old_core);
        }
        let mut new_prio = old_prio;
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.is_pinned = true;
            thread.pinned_core = Some(core);
            thread.pinned_saved_base_priority = thread.base_priority;
            thread.pinned_saved_preferred_core = thread.preferred_core;
            thread.pinned_saved_affinity_mask = thread.affinity_mask;
            thread.active_core = core;
            thread.active_core_valid = true;
            thread.preferred_core = i32::try_from(core).unwrap_or(0);
            thread.affinity_mask = 1u64 << core;
            thread.base_priority = thread.base_priority.min(boost_prio);
            if thread.base_priority < thread.priority {
                thread.priority = thread.base_priority;
            }
            new_prio = thread.priority;
            thread.sync_cached_base_prio();
            self.sync_table
                .sync_thread_priority(tid, thread.priority, thread.base_priority, true);
        }
        self.adjust_low_prio_count(old_prio, new_prio);
        if was_runnable {
            self.enqueue_thread_in_scheduler(tid, true);
        }
        self.update_priority_inheritance(tid, Some(tid));
        true
    }

    /// Unpin a preemption-pinned thread `tid` of process `pid`, restoring its
    /// saved priority, preferred core, and affinity mask (mirroring Horizon OS
    /// `KProcess.UnpinThread` + `KThread.Unpin`). Returns `true` if `tid` was
    /// pinned and has now been unpinned.
    pub fn unpin_thread(&mut self, pid: u64, tid: ThreadId) -> bool {
        let Some((
            was_runnable,
            old_prio,
            old_core,
            old_valid,
            old_mask,
            pinned_core,
            saved_base_prio,
            saved_pref_core,
            saved_affinity,
        )) = self.threads.get(&tid).and_then(|t| {
            (t.is_pinned && t.owner_process_id == pid).then_some((
                t.is_runnable(),
                t.priority,
                t.active_core,
                t.active_core_valid,
                t.affinity_mask,
                t.pinned_core,
                t.pinned_saved_base_priority,
                t.pinned_saved_preferred_core,
                t.pinned_saved_affinity_mask,
            ))
        })
        else {
            return false;
        };
        if let Some(process) = self.processes.get_mut(&pid) {
            if let Some(pc) = pinned_core {
                if pc < process.pinned_threads.len() && process.pinned_threads[pc] == Some(tid) {
                    process.pinned_threads[pc] = None;
                }
            }
            for slot in &mut process.pinned_threads {
                if *slot == Some(tid) {
                    *slot = None;
                }
            }
        }
        self.pinned_thread_count = self.pinned_thread_count.saturating_sub(1);
        self.mark_all_cores_dirty();
        if was_runnable {
            self.dequeue_thread_from_scheduler(tid, old_prio, old_core, old_valid, old_mask);
        }
        let mut adjust_low_prio = false;
        if let Some(thread) = self.threads.get_mut(&tid) {
            adjust_low_prio = !thread.terminated;
            thread.is_pinned = false;
            thread.pinned_core = None;
            thread.preferred_core = saved_pref_core;
            thread.affinity_mask = saved_affinity;
            thread.base_priority = saved_base_prio;
            thread.priority = saved_base_prio;
            if saved_affinity != 0
                && (!thread.active_core_valid || ((saved_affinity >> thread.active_core) & 1) == 0)
            {
                if saved_pref_core >= 0 && ((saved_affinity >> (saved_pref_core as u32)) & 1) != 0 {
                    thread.active_core = saved_pref_core as usize;
                } else {
                    thread.active_core = 63 - saved_affinity.leading_zeros() as usize;
                }
                thread.active_core_valid = true;
            }
            thread.sync_cached_base_prio();
            self.sync_table
                .sync_thread_priority(tid, thread.priority, thread.base_priority, false);
        }
        if adjust_low_prio {
            self.adjust_low_prio_count(old_prio, saved_base_prio);
        }
        if was_runnable {
            self.enqueue_thread_in_scheduler(tid, false);
        }
        self.update_priority_inheritance(tid, None);
        true
    }

    fn core_has_pinned_for_process(&self, pid: u64, core: usize) -> bool {
        self.pinned_thread_count > 0
            && self
                .processes
                .get(&pid)
                .and_then(|p| p.pinned_threads.get(core).copied().flatten())
                .is_some()
    }

    /// Returns another runnable thread scheduled on the same active virtual core
    /// as `tid`, of equal or higher priority (a lower number), that `wanted`
    /// accepts. Used to model Horizon OS blocking IPC round-trips when a
    /// freshly-started worker thread shares `tid`'s core.
    #[must_use]
    pub fn other_runnable_on_same_core(
        &self,
        tid: ThreadId,
        mut wanted: impl FnMut(ThreadId) -> bool,
    ) -> Option<ThreadId> {
        let (my_core, my_prio) = self
            .threads
            .get(&tid)
            .filter(|t| t.active_core_valid)
            .map(|t| (t.active_core, t.priority))?;
        let queue = self.scheduler.queue();
        // Scheduled threads come highest priority first.
        (0..queue.scheduled_count(my_core))
            .map_while(|index| queue.scheduled_element_at(my_core, index))
            .take_while(|other| {
                self.threads
                    .get(other)
                    .is_some_and(|t| t.priority <= my_prio)
            })
            .find(|&other| other != tid && wanted(other))
    }

    /// Run Horizon OS 2-pass multi-core selection (`KScheduler.SelectThreadsImpl`),
    /// selecting at most one runnable thread per active virtual core (`0..cores`)
    /// with idle-core affinity load-balancing.
    pub fn select_scheduled_threads(
        &mut self,
    ) -> [Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT] {
        self.select_scheduled_threads_dirty().0
    }

    /// Like [`Self::select_scheduled_threads`], also returning the bitmask of
    /// virtual cores evaluated during this selection pass (skipping clean busy
    /// cores in O(1)).
    pub fn select_scheduled_threads_dirty(
        &mut self,
    ) -> (
        [Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT],
        u8,
    ) {
        let cores = self
            .scheduler
            .cores()
            .min(crate::constants::MAX_CPU_CORES_COUNT);
        let cores_mask = self.all_cores_mask();
        let dirty = self.sched_dirty_cores & cores_mask;
        self.sched_dirty_cores = 0;
        let mut touched_mask = dirty;

        // Pass 1: select highest-priority scheduled thread ONLY on dirty cores,
        // respecting per-core Horizon preemption pinning (`KScheduler.cs:75-91`).
        let mut pass1_mask = dirty;
        while pass1_mask != 0 {
            let core = pass1_mask.trailing_zeros() as usize;
            pass1_mask &= pass1_mask - 1;
            let prev = self.scheduler.current(core);
            let mut next = self.scheduler.select(core);
            if self.pinned_thread_count > 0 {
                if let Some(sel_tid) = next {
                    if let Some(pid) = self.threads.get(&sel_tid).map(|t| t.owner_process_id) {
                        if let Some(pinned_tid) = self
                            .processes
                            .get(&pid)
                            .and_then(|p| p.pinned_threads.get(core).copied().flatten())
                        {
                            if pinned_tid != sel_tid {
                                let pinned_runnable = self
                                    .threads
                                    .get(&pinned_tid)
                                    .is_some_and(KThread::is_runnable);
                                next = pinned_runnable.then_some(pinned_tid);
                                self.scheduler.set_current(core, next);
                            }
                        }
                    }
                }
            }
            if next.is_some() {
                self.idle_cores_mask &= !(1u8 << core);
            } else {
                self.idle_cores_mask |= 1u8 << core;
            }
            if prev != next {
                self.sched_clock = self.sched_clock.wrapping_add(1);
                if let Some(prev_tid) = prev {
                    if let Some(t) = self.threads.get_mut(&prev_tid) {
                        t.last_scheduled_time = self.sched_clock;
                    }
                }
            }
        }

        // Pass 2: idle-core affinity load balancing (skipped in O(1) when all
        // active cores are busy, or when every runnable thread is already
        // selected on a busy core so no unselected/secondary candidate exists).
        let busy_cores = (cores_mask & !self.idle_cores_mask).count_ones() as usize;
        if (self.idle_cores_mask & cores_mask) != 0 && self.runnable_threads > busy_cores {
            self.load_balance_idle_cores(cores_mask, &mut touched_mask);
            self.sched_dirty_cores = 0;
        }

        let selected =
            std::array::from_fn(|c| (c < cores).then(|| self.scheduler.current(c)).flatten());
        (selected, touched_mask & cores_mask)
    }

    /// Pass 2 of Horizon OS multi-core selection: migrate eligible suggested
    /// threads onto idle cores (`self.idle_cores_mask & cores_mask`).
    fn load_balance_idle_cores(&mut self, cores_mask: u8, touched_mask: &mut u8) {
        let mut idle_mask = self.idle_cores_mask & cores_mask;
        while idle_mask != 0 {
            let core = idle_mask.trailing_zeros() as usize;
            idle_mask &= idle_mask - 1;
            if self.scheduler.queue().has_scheduled(core)
                || !self.scheduler.queue().has_suggested(core)
            {
                continue;
            }
            let mut src_cores_highest_prio = [0usize; crate::constants::MAX_CPU_CORES_COUNT];
            let mut src_cores_len = 0usize;
            let mut dst: Option<ThreadId> = None;
            self.scheduler.queue().for_each_suggested(core, |s| {
                let Some((s_core, s_valid, s_pinned, s_pid)) = self.threads.get(&s).map(|t| {
                    (
                        t.active_core,
                        t.active_core_valid,
                        t.is_pinned,
                        t.owner_process_id,
                    )
                }) else {
                    return true;
                };
                if s_pinned || self.core_has_pinned_for_process(s_pid, core) {
                    return true;
                }
                if !s_valid || self.scheduler.current(s_core) != Some(s) {
                    dst = Some(s);
                    return false;
                }
                if !src_cores_highest_prio[..src_cores_len].contains(&s_core)
                    && src_cores_len < src_cores_highest_prio.len()
                {
                    src_cores_highest_prio[src_cores_len] = s_core;
                    src_cores_len += 1;
                }
                true
            });
            if let Some(dst_tid) = dst {
                // Skip load balancing for kernel-dispatcher priorities < 2.
                if self
                    .threads
                    .get(&dst_tid)
                    .is_some_and(|t| t.priority >= 2 && !t.is_pinned)
                {
                    let src_core = self
                        .threads
                        .get(&dst_tid)
                        .and_then(|t| t.active_core_valid.then_some(t.active_core));
                    self.transfer_thread_to_core(dst_tid, Some(core));
                    if self.scheduler.select(core).is_some() {
                        self.idle_cores_mask &= !(1u8 << core);
                    }
                    *touched_mask |= 1u8 << core;
                    if let Some(sc) = src_core {
                        if sc < crate::constants::MAX_CPU_CORES_COUNT {
                            *touched_mask |= 1u8 << sc;
                        }
                    }
                }
                continue;
            }
            // All candidates are currently selected on their source cores:
            // migrate one whose source core has a second runnable thread waiting.
            for &src_core in &src_cores_highest_prio[..src_cores_len] {
                if let Some(second) = self.scheduler.queue().scheduled_element_at(src_core, 1) {
                    if let Some(orig) = self.scheduler.current(src_core) {
                        let can_migrate = self.threads.get(&orig).is_some_and(|t| {
                            t.priority >= 2
                                && !t.is_pinned
                                && !self.core_has_pinned_for_process(t.owner_process_id, core)
                        });
                        if can_migrate {
                            self.transfer_thread_to_core(orig, Some(core));
                            self.scheduler.set_current(src_core, Some(second));
                            if self.scheduler.select(core).is_some() {
                                self.idle_cores_mask &= !(1u8 << core);
                            }
                            *touched_mask |= 1u8 << core;
                            if src_core < crate::constants::MAX_CPU_CORES_COUNT {
                                *touched_mask |= 1u8 << src_core;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Perform the Horizon OS 10 ms preemption timer rotation across all cores
    /// (priority 59 on application cores `0..cores-1` and priority 63 on the
    /// system core `cores - 1`), mirroring C# `KScheduler.PreemptionThreadLoop`
    /// and `RotateScheduledQueue`.
    pub fn rotate_preemption_queues(&mut self) {
        self.mark_all_cores_dirty();
        let cores = self.scheduler.cores();
        for core in 0..cores {
            let prio = if core + 1 == cores { 63 } else { 59 };
            let selected = self.scheduler.queue().highest_scheduled_at_prio(core, prio);
            let next = selected.and_then(|t| self.scheduler.queue_mut().reschedule(prio, core, t));
            let next_last_time = next
                .and_then(|t| self.threads.get(&t))
                .map_or(u64::MAX, |t| t.last_scheduled_time);
            // Helper: find first unselected suggested thread eligible for migration.
            let find_candidate = |k: &Self,
                                  predicate: &dyn Fn(usize) -> bool|
             -> Option<ThreadId> {
                let mut found = None;
                k.scheduler.queue().for_each_suggested(core, |s| {
                    let Some(st) = k.threads.get(&s) else {
                        return true;
                    };
                    if st.is_pinned || k.core_has_pinned_for_process(st.owner_process_id, core) {
                        return true;
                    }
                    if st.active_core_valid {
                        let first = k.scheduler.queue().highest_scheduled(st.active_core);
                        let first_prio = first
                            .and_then(|f| k.threads.get(&f))
                            .map_or(PRIORITIES_COUNT, |f| f.priority);
                        if first == Some(s) || first_prio < 2 {
                            return true;
                        }
                    }
                    if (next == selected
                        || next.is_none()
                        || next_last_time >= st.last_scheduled_time)
                        && predicate(st.priority)
                    {
                        found = Some(s);
                        return false;
                    }
                    true
                });
                found
            };
            if let Some(dst) = find_candidate(self, &|p| p == prio) {
                self.transfer_thread_to_core(dst, Some(core));
            }
            if let Some(best_prio) = self
                .scheduler
                .queue()
                .highest_scheduled(core)
                .and_then(|b| self.threads.get(&b))
                .map(|b| b.priority)
            {
                if best_prio >= prio {
                    if let Some(dst) = find_candidate(self, &|p| p < best_prio) {
                        self.transfer_thread_to_core(dst, Some(core));
                    }
                }
            }
        }
    }

    /// Put `current_tid` into timed sleep (identical to `svcSleepThread(timeout > 0)`),
    /// used when a synchronous HLE IPC service requests an off-core blocking delay
    /// (such as `bsd:u` `Poll`). The caller schedules the corresponding timer wakeup.
    pub fn sleep_thread_timed(&mut self, current_tid: ThreadId) {
        self.sleeping_threads.insert(current_tid);
        self.block_thread_timed(current_tid, true);
    }

    /// Park `current_tid` off-core waiting on an HLE service event (used by
    /// blocking IPC services such as Switch 2 `GsvSyncptSession` failing-fence
    /// waits so the calling guest thread yields its virtual core without holding
    /// global kernel/server locks and wakes immediately via
    /// [`reconcile_sync_waits`](Self::reconcile_sync_waits) when `readable`
    /// signals).
    ///
    /// Returns `false` without blocking if `readable` is already signalled.
    pub fn wait_on_readable_event(
        &mut self,
        current_tid: ThreadId,
        readable: Arc<Mutex<crate::threading::event::KReadableEvent>>,
        timed: bool,
    ) -> bool {
        let already_signaled = {
            let mut ev = readable.lock().unwrap_or_else(PoisonError::into_inner);
            if ev.is_signaled() {
                true
            } else {
                if let Some(ref hook) = self.event_signal_hook {
                    ev.set_on_signal(Arc::clone(&hook.0));
                }
                ev.add_waiter(current_tid);
                false
            }
        };
        if already_signaled {
            return false;
        }
        self.ipc_event_waits.insert(current_tid, readable);
        self.block_thread_timed(current_tid, timed);
        true
    }

    /// Execute Horizon `svcSleepThread(timeout <= 0)` cooperative yields:
    /// `0` = `Yield`, `-1` = `YieldWithLoadBalancing`, `-2` = `YieldToAnyThread`
    /// (mirrors C# `KScheduler.Yield*`).
    fn yield_thread_with_mode(&mut self, current_tid: ThreadId, timeout: i64) {
        let Some((runnable, prio, core, valid, pinned)) = self.threads.get(&current_tid).map(|t| {
            (
                t.is_runnable(),
                t.priority,
                t.active_core,
                t.active_core_valid,
                t.is_pinned,
            )
        }) else {
            return;
        };
        if !runnable || !valid {
            return;
        }
        match timeout {
            0 => {
                // YieldWithoutLoadBalancing: rotate `current_tid` to back of its priority queue.
                // Skip dirtying `core` when this thread is the sole runnable at its priority
                // and already selected (no-op yield).
                let next = self
                    .scheduler
                    .queue_mut()
                    .reschedule(prio, core, current_tid);
                if next != Some(current_tid) || self.scheduler.current(core) != Some(current_tid) {
                    self.mark_core_dirty(core);
                }
            }
            -1 => {
                // YieldWithLoadBalancing (`KScheduler.cs:540-607`).
                let next = self
                    .scheduler
                    .queue_mut()
                    .reschedule(prio, core, current_tid)
                    .unwrap_or(current_tid);
                let (next_prio, next_time) = self
                    .threads
                    .get(&next)
                    .map_or((prio, 0), |t| (t.priority, t.last_scheduled_time));
                let mut dst: Option<ThreadId> = None;
                self.scheduler.queue().for_each_suggested(core, |s| {
                    let Some(st) = self.threads.get(&s) else {
                        return true;
                    };
                    if st.is_pinned || self.core_has_pinned_for_process(st.owner_process_id, core) {
                        return true;
                    }
                    if st.active_core_valid {
                        let sel = self.scheduler.current(st.active_core);
                        let sel_prio = sel
                            .and_then(|f| self.threads.get(&f))
                            .map_or(PRIORITIES_COUNT, |f| f.priority);
                        if sel == Some(s) || sel_prio < 2 {
                            return true;
                        }
                    }
                    if (st.last_scheduled_time <= next_time || st.priority < next_prio)
                        && st.priority <= prio
                    {
                        dst = Some(s);
                        return false;
                    }
                    true
                });
                if let Some(dst_tid) = dst {
                    self.transfer_thread_to_core(dst_tid, Some(core));
                } else if next != current_tid || self.scheduler.current(core) != Some(current_tid) {
                    self.mark_core_dirty(core);
                }
            }
            _ => {
                // `-2` (or any other negative): `YieldToAnyThread` (`KScheduler.cs:609-670`).
                if pinned {
                    return;
                }
                self.transfer_thread_to_core(current_tid, None);
                if !self.scheduler.queue().has_scheduled(core)
                    && self.scheduler.queue().has_suggested(core)
                {
                    let mut candidate: Option<ThreadId> = None;
                    self.scheduler.queue().for_each_suggested(core, |s| {
                        let Some(st) = self.threads.get(&s) else {
                            return true;
                        };
                        if !st.active_core_valid
                            || st.is_pinned
                            || self.core_has_pinned_for_process(st.owner_process_id, core)
                        {
                            return true;
                        }
                        let first = self.scheduler.queue().highest_scheduled(st.active_core);
                        if first == Some(s) {
                            return true;
                        }
                        let first_prio = first
                            .and_then(|f| self.threads.get(&f))
                            .map_or(PRIORITIES_COUNT, |f| f.priority);
                        if first.is_none() || first_prio >= 2 {
                            candidate = Some(s);
                        }
                        false
                    });
                    if let Some(dst_tid) = candidate {
                        self.transfer_thread_to_core(dst_tid, Some(core));
                    }
                }
            }
        }
    }

    /// Services SVC `number` issued by thread `current_tid`.
    ///
    /// # Errors
    ///
    /// Returns [`SvcError`] for missing context, capability denial, unimplemented
    /// or unknown SVCs, or invalid arguments.
    #[allow(clippy::too_many_lines)]
    pub fn handle_svc(
        &mut self,
        number: u32,
        guest: &mut impl GuestContext,
        current_tid: ThreadId,
    ) -> Result<(), SvcError> {
        let pid = self
            .threads
            .get(&current_tid)
            .ok_or(SvcError::NoContext)?
            .owner_process_id;
        let permitted = self
            .processes
            .get(&pid)
            .ok_or(SvcError::NoContext)?
            .capabilities
            .is_svc_permitted(number as usize);
        if !permitted {
            return Err(SvcError::NotPermitted(number));
        }

        match number {
            svc::SET_HEAP_SIZE => {
                let size = guest.read_register(1);
                match self.set_heap_size(pid, size) {
                    Ok(base) => {
                        guest.write_register(0, 0);
                        guest.write_register(1, base);
                    }
                    Err(err) => {
                        guest.write_register(0, result_code_x0(err));
                        guest.write_register(1, 0);
                    }
                }
                Ok(())
            }
            svc::SET_MEMORY_PERMISSION => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let permission =
                    KMemoryPermission::from_bits_truncate(guest.read_register(2) as u32);
                let res = self
                    .processes
                    .get_mut(&pid)
                    .ok_or(SvcError::NoContext)?
                    .page_table
                    .set_memory_permission(address, size, permission);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                Ok(())
            }
            svc::SET_MEMORY_ATTRIBUTE => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let mask = MemoryAttribute::from_bits_truncate(guest.read_register(2) as u8);
                let value = MemoryAttribute::from_bits_truncate(guest.read_register(3) as u8);
                let res = self
                    .processes
                    .get_mut(&pid)
                    .ok_or(SvcError::NoContext)?
                    .page_table
                    .set_memory_attribute(address, size, mask, value);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                Ok(())
            }
            svc::SET_GPU_MEMORY_ATTRIBUTE => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                if (address & (PAGE_SIZE - 1)) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_ADDRESS),
                    );
                } else if size == 0 || (size & (PAGE_SIZE - 1)) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_SIZE),
                    );
                } else {
                    guest.write_register(0, 0);
                }
                Ok(())
            }
            svc::MAP_MEMORY => {
                let dst = guest.read_register(0);
                let src = guest.read_register(1);
                let size = guest.read_register(2);
                let res = self
                    .processes
                    .get_mut(&pid)
                    .ok_or(SvcError::NoContext)?
                    .page_table
                    .map_memory(dst, src, size);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                Ok(())
            }
            svc::UNMAP_MEMORY => {
                let dst = guest.read_register(0);
                let src = guest.read_register(1);
                let size = guest.read_register(2);
                let res = self
                    .processes
                    .get_mut(&pid)
                    .ok_or(SvcError::NoContext)?
                    .page_table
                    .unmap_memory(dst, src, size);
                guest.write_register(0, res.err().map_or(0, result_code_x0));
                Ok(())
            }
            svc::QUERY_MEMORY => self.svc_query_memory(guest, pid),
            svc::OUTPUT_DEBUG_STRING => {
                self.svc_output_debug_string(guest);
                Ok(())
            }
            svc::EXIT_PROCESS => {
                self.exit_process(pid);
                Ok(())
            }
            svc::EXIT_THREAD => {
                self.terminate_thread(current_tid);
                Ok(())
            }
            svc::CREATE_THREAD => self.svc_create_thread(guest, pid),
            svc::START_THREAD => {
                let handle = guest.read_register(0) as i32;
                let Some(target) = self.resolve_thread(pid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                self.start_thread(target);
                guest.write_register(0, 0);
                Ok(())
            }
            svc::SLEEP_THREAD => {
                // C# `Syscall.SleepThread(long timeout)`:
                // - `timeout <= 0`: yield without/with core migration (0, -1, -2).
                // - `timeout > 0`: block the thread until the `KTimeManager`
                //   timer wakes it after `timeout` nanoseconds.
                let timeout = guest.read_register(0) as i64;
                if timeout > 0 {
                    self.sleeping_threads.insert(current_tid);
                    self.block_thread_timed(current_tid, true);
                } else {
                    self.yield_thread_with_mode(current_tid, timeout);
                }
                Ok(())
            }
            svc::GET_THREAD_PRIORITY => {
                let handle = guest.read_register(1) as i32;
                let Some(target) = self.resolve_thread_or_self(pid, current_tid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    guest.write_register(1, 0);
                    return Ok(());
                };
                let prio = self.threads.get(&target).map_or(0, |t| t.priority);
                guest.write_register(0, 0);
                guest.write_register(1, prio as u64);
                Ok(())
            }
            svc::SET_THREAD_PRIORITY => {
                let handle = guest.read_register(0) as i32;
                let prio = guest.read_register(1) as usize;
                let Some(target) = self.resolve_thread_or_self(pid, current_tid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                let allowed_prios = self
                    .processes
                    .get(&pid)
                    .map_or(0, |p| p.capabilities.allowed_thread_prios_mask);
                if prio >= PRIORITIES_COUNT
                    || (allowed_prios != 0 && ((allowed_prios >> prio) & 1) == 0)
                {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_PRIORITY),
                    );
                    return Ok(());
                }
                let mut base_changed = false;
                if let Some(thread) = self.threads.get_mut(&target) {
                    let mut saved_changed = false;
                    if thread.is_pinned {
                        if thread.pinned_saved_base_priority != prio {
                            thread.pinned_saved_base_priority = prio;
                            saved_changed = true;
                        }
                        if prio < thread.base_priority {
                            thread.base_priority = prio;
                            base_changed = true;
                        }
                    } else if thread.base_priority != prio {
                        thread.base_priority = prio;
                        base_changed = true;
                    }
                    if base_changed || saved_changed {
                        thread.sync_cached_base_prio();
                        self.sync_table.sync_thread_priority(
                            target,
                            thread.priority,
                            thread.base_priority,
                            thread.is_pinned,
                        );
                    }
                }
                if base_changed {
                    self.update_priority_inheritance(target, Some(current_tid));
                }
                guest.write_register(0, 0);
                Ok(())
            }
            svc::GET_CURRENT_PROCESSOR_NUMBER => {
                let core = self.threads.get(&current_tid).map_or(0, |t| t.active_core);
                guest.write_register(0, core as u64);
                Ok(())
            }
            svc::GET_THREAD_CORE_MASK => {
                let handle = guest.read_register(2) as i32;
                let Some(target) = self.resolve_thread_or_self(pid, current_tid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    guest.write_register(1, 0);
                    guest.write_register(2, 0);
                    return Ok(());
                };
                let Some(thread) = self.threads.get(&target) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    guest.write_register(1, 0);
                    guest.write_register(2, 0);
                    return Ok(());
                };
                let (pref_core, mask) = if thread.is_pinned {
                    (
                        thread.pinned_saved_preferred_core,
                        thread.pinned_saved_affinity_mask,
                    )
                } else {
                    (thread.preferred_core, thread.affinity_mask)
                };
                guest.write_register(0, 0);
                guest.write_register(1, u64::from(pref_core as u32));
                guest.write_register(2, mask);
                Ok(())
            }
            svc::SET_THREAD_CORE_MASK => {
                use ryujinx_horizon_common::kernel_result;
                let handle = guest.read_register(0) as i32;
                let raw_core = guest.read_register(1) as u32 as i32;
                let mut mask = guest.read_register(2);
                let (default_core, allowed_cores) = self.processes.get(&pid).map_or((0, 0), |p| {
                    (p.default_cpu_core, p.capabilities.allowed_cpu_cores_mask)
                });
                let effective_core = if raw_core == IDEAL_CORE_USE_PROCESS_VALUE {
                    mask = 1u64 << default_core;
                    i32::try_from(default_core).unwrap_or(0)
                } else {
                    if allowed_cores != 0 && (mask & !allowed_cores) != 0 {
                        guest.write_register(0, result_code_x0(kernel_result::INVALID_CPU_CORE));
                        return Ok(());
                    }
                    if mask == 0 {
                        guest.write_register(0, result_code_x0(kernel_result::INVALID_COMBINATION));
                        return Ok(());
                    }
                    if raw_core >= 0 && (raw_core as usize) < self.scheduler.cores() {
                        if ((mask >> (raw_core as u32)) & 1) == 0 {
                            guest.write_register(
                                0,
                                result_code_x0(kernel_result::INVALID_COMBINATION),
                            );
                            return Ok(());
                        }
                    } else if raw_core != IDEAL_CORE_DONT_UPDATE && raw_core != IDEAL_CORE_DONT_CARE
                    {
                        guest.write_register(0, result_code_x0(kernel_result::INVALID_CPU_CORE));
                        return Ok(());
                    }
                    raw_core
                };
                let Some(target) = self.resolve_thread_or_self(pid, current_tid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                let old_sched = self.threads.get(&target).map(|t| {
                    (
                        t.is_runnable(),
                        t.priority,
                        t.active_core,
                        t.active_core_valid,
                        t.affinity_mask,
                    )
                });
                let mut sched_changed = false;
                if let Some(thread) = self.threads.get_mut(&target) {
                    let current_pref = if thread.is_pinned {
                        thread.pinned_saved_preferred_core
                    } else {
                        thread.preferred_core
                    };
                    let final_pref = if effective_core == IDEAL_CORE_DONT_UPDATE {
                        if current_pref >= 0 && ((mask >> (current_pref as u32)) & 1) == 0 {
                            guest.write_register(
                                0,
                                result_code_x0(kernel_result::INVALID_COMBINATION),
                            );
                            return Ok(());
                        }
                        current_pref
                    } else {
                        effective_core
                    };
                    if thread.is_pinned {
                        thread.pinned_saved_preferred_core = final_pref;
                        thread.pinned_saved_affinity_mask = mask;
                    } else {
                        let old_affinity = thread.affinity_mask;
                        let old_core = thread.active_core;
                        let old_valid = thread.active_core_valid;
                        thread.preferred_core = final_pref;
                        thread.affinity_mask = mask;
                        if old_affinity != mask
                            && mask != 0
                            && (!thread.active_core_valid || (mask >> thread.active_core) & 1 == 0)
                        {
                            thread.active_core = if final_pref >= 0 {
                                final_pref as usize
                            } else {
                                63 - mask.leading_zeros() as usize
                            };
                            thread.active_core_valid = true;
                        }
                        sched_changed = old_affinity != thread.affinity_mask
                            || old_core != thread.active_core
                            || old_valid != thread.active_core_valid;
                    }
                }
                if sched_changed {
                    if let Some((true, prio, old_core, old_valid, old_mask)) = old_sched {
                        self.dequeue_thread_from_scheduler(
                            target, prio, old_core, old_valid, old_mask,
                        );
                        self.enqueue_thread_in_scheduler(target, false);
                    }
                }
                guest.write_register(0, 0);
                Ok(())
            }
            svc::CREATE_SESSION => {
                use ryujinx_horizon_common::kernel_result;
                let id = self.next_object_id;
                self.next_object_id += 1;
                self.sessions.insert(id, crate::ipc::KSession::new());
                let process = self.processes.get_mut(&pid).ok_or(SvcError::NoContext)?;
                let Ok(server) = process.handle_table.generate_handle(KObjectId::Session(id))
                else {
                    self.sessions.remove(&id);
                    guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
                    guest.write_register(1, 0);
                    guest.write_register(2, 0);
                    return Ok(());
                };
                let Ok(client) = process.handle_table.generate_handle(KObjectId::Session(id))
                else {
                    process.handle_table.close_handle(server);
                    self.sessions.remove(&id);
                    guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
                    guest.write_register(1, 0);
                    guest.write_register(2, 0);
                    return Ok(());
                };
                guest.write_register(0, 0);
                guest.write_register(1, server as u64);
                guest.write_register(2, client as u64);
                Ok(())
            }
            svc::CREATE_EVENT => self.svc_create_event(guest, pid),
            svc::SIGNAL_EVENT => {
                let handle = guest.read_register(0) as i32;
                let code = match self.svc_signal_event(pid, handle) {
                    Ok(()) => 0,
                    Err(_) => u64::from(invalid_handle_code()),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::CLEAR_EVENT => {
                let handle = guest.read_register(0) as i32;
                let Some(id) = self.resolve_event(pid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                // Both kernel-created and HLE service events clear: in C# every
                // event is a `KEvent`, so `nn::os` clearing a service-vended
                // system event (vsync, style-set updates) really un-latches it.
                if let Some(event) = self.events.get_mut(&id) {
                    event.clear();
                } else if let Some(event) = self.service_events.get(&id) {
                    event.lock().unwrap_or_else(PoisonError::into_inner).clear();
                }
                guest.write_register(0, 0);
                Ok(())
            }
            svc::RESET_SIGNAL => {
                // C# `Syscall.ResetSignal` -> `KReadableEvent.ClearIfSignaled`:
                // returns `Success` only if the event was actually signalled
                // (clearing it atomically), and `KernelResult.InvalidState`
                // (0xFA01) when it was not signalled. `nn::os::TryWaitSystemEvent`
                // relies on `InvalidState` to detect unsignalled events without
                // spinning forever.
                let handle = guest.read_register(0) as i32;
                let Some(id) = self.resolve_event(pid, handle) else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                let was_signaled = if let Some(event) = self.events.get_mut(&id) {
                    event.readable.clear_if_signaled()
                } else if let Some(event) = self.service_events.get(&id) {
                    event
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .clear_if_signaled()
                } else {
                    false
                };
                if was_signaled {
                    guest.write_register(0, 0);
                } else {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_STATE),
                    );
                }
                Ok(())
            }
            svc::WAIT_SYNCHRONIZATION => {
                self.svc_wait_synchronization(guest, pid, current_tid);
                Ok(())
            }
            svc::CANCEL_SYNCHRONIZATION => {
                // C# `Syscall.CancelSynchronization` (Syscall.cs:2921): resolve
                // the thread handle, then cancel its in-flight (or arm its next)
                // cancellable wait.
                let handle = guest.read_register(0) as i32;
                let target = if handle == SELF_THREAD_HANDLE {
                    Some(current_tid)
                } else {
                    self.resolve_thread(pid, handle)
                };
                let Some(target) = target else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    return Ok(());
                };
                self.cancel_synchronization(target);
                guest.write_register(0, 0);
                Ok(())
            }
            svc::ARBITRATE_LOCK => {
                // C# `KAddressArbiter.ArbitrateLock`. The guest mutex is owned in
                // userspace (a CAS on the lock word, no SVC); the kernel is only
                // asked to block when the fast path saw contention. X0 is the
                // current owner's handle, X1 the lock-word address, X2 the
                // requester's mutex tag (its thread handle).
                let owner_handle = guest.read_register(0) as u32;
                let address = guest.read_register(1);
                let requester_tag = guest.read_register(2) as u32;
                if (address & 3) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_ADDRESS),
                    );
                    return Ok(());
                }
                let Some(mutex_value) = guest.atomic_load_u32(address) else {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_MEM_STATE),
                    );
                    return Ok(());
                };
                // Only block if the lock word still names `owner_handle` with the
                // has-listeners bit. If the owner already released it (the word
                // changed), acquisition succeeds immediately and the guest retries
                // its userspace CAS -- blocking here would deadlock.
                if mutex_value == (owner_handle | MUTEX_HAS_LISTENERS_MASK) {
                    // Nobody would ever unlock the mutex of a closed handle.
                    let Some(owner_tid) =
                        self.resolve_thread(pid, i32::from_ne_bytes(owner_handle.to_ne_bytes()))
                    else {
                        guest.write_register(0, u64::from(invalid_handle_code()));
                        return Ok(());
                    };
                    self.user_mutex_tags.insert(current_tid, requester_tag);
                    self.arbitrate_lock_wait_with_owner(address, current_tid, Some(owner_tid));
                }
                guest.write_register(0, 0);
                Ok(())
            }
            svc::ARBITRATE_UNLOCK => {
                // C# `KAddressArbiter.ArbitrateUnlock`: hand the mutex to its
                // highest-priority waiter (waking it) and atomically write the
                // new owner's tag into the guest lock word (or 0 when no
                // waiters remain) so the woken thread returns owning the lock.
                let address = guest.read_register(0);
                let mutex_value = self.mutex_unlock(address, Some(current_tid));
                guest.atomic_store_u32(address, mutex_value);
                guest.write_register(0, 0);
                Ok(())
            }
            svc::WAIT_PROCESS_WIDE_KEY_ATOMIC => {
                // Condition-variable wait (Horizon `WaitProcessWideKeyAtomic`):
                // enforce 4-byte alignment, atomically release the held mutex,
                // publish `*cond_var = 1` ONLY when blocking (`timeout != 0`),
                // and return `TimedOut` immediately when `timeout == 0`.
                let mutex = guest.read_register(0);
                let cond_var = guest.read_register(1);
                let tag = guest.read_register(2) as u32;
                let timeout = guest.read_register(3) as i64;
                if (mutex & 3) != 0 || (cond_var & 3) != 0 {
                    guest.write_register(
                        0,
                        result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_ADDRESS),
                    );
                    return Ok(());
                }
                let mutex_value = self.condvar_wait(mutex, cond_var, tag, current_tid, timeout);
                if timeout != 0 {
                    guest.atomic_store_u32(cond_var, 1);
                }
                guest.atomic_store_u32(mutex, mutex_value);
                if timeout == 0 {
                    guest.write_register(0, u64::from(timed_out_code()));
                } else {
                    guest.write_register(0, 0);
                }
                Ok(())
            }
            svc::SIGNAL_PROCESS_WIDE_KEY => {
                let address = guest.read_register(0);
                let count = guest.read_register(1) as i32;
                self.signal_process_wide_key_with_caller(guest, address, count, Some(current_tid));
                guest.write_register(0, 0);
                Ok(())
            }
            svc::GET_SYSTEM_TICK => {
                let tick = self.current_system_tick();
                guest.write_register(0, tick);
                Ok(())
            }
            svc::GET_PROCESS_ID => {
                // C# `Syscall.GetProcessId` (Syscall.cs:31): the handle in `W1`
                // names a process (or the current-process pseudo-handle), or a
                // thread whose owner process is reported; anything else is a
                // guest-visible `InvalidHandle`. The previous arm ignored the
                // handle and always reported the caller's pid.
                let handle = guest.read_register(1) as i32;
                let target = if handle == SELF_PROCESS_HANDLE {
                    Some(pid)
                } else if handle == SELF_THREAD_HANDLE {
                    // C#: `GetKProcess` misses, `GetKThread` maps the pseudo-handle
                    // to the current thread, whose owner is the current process.
                    Some(pid)
                } else {
                    match self
                        .processes
                        .get(&pid)
                        .and_then(|p| p.handle_table.get_object(handle))
                    {
                        Some(KObjectId::Process(target_pid)) => Some(target_pid),
                        Some(KObjectId::Thread(tid)) => {
                            self.threads.get(&tid).map(|t| t.owner_process_id)
                        }
                        _ => None,
                    }
                };
                if let Some(target_pid) = target {
                    guest.write_register(0, 0);
                    guest.write_register(1, target_pid);
                } else {
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    guest.write_register(1, 0);
                }
                Ok(())
            }
            svc::GET_THREAD_ID => {
                // C# `Syscall.GetThreadId` (Syscall.cs:2727): resolve the handle
                // in `W1` via the process handle table (`GetKThread`, which also
                // maps the current-thread pseudo-handle) and return THAT thread's
                // unique id -- not the caller's. Games key per-thread registries
                // on this id: the nnSdk fills `ThreadType+0x1B8` by calling
                // `svcGetThreadId(new thread's handle)` from the CREATOR thread
                // (`ThreadManagerImplByHorizon::CreateThread`), so answering with
                // the caller's id aliased every created thread to its creator --
                // Z-A's thread-object registry then handed all four Havok pool
                // workers one shared object and the startup handshake deadlocked.
                let handle = guest.read_register(1) as i32;
                let target = if handle == SELF_THREAD_HANDLE {
                    Some(current_tid)
                } else {
                    self.resolve_thread(pid, handle)
                };
                if let Some(tid) = target {
                    guest.write_register(0, 0);
                    guest.write_register(1, u64::from(tid));
                } else {
                    // C#: `threadUid = 0` + `InvalidHandle`.
                    guest.write_register(0, u64::from(invalid_handle_code()));
                    guest.write_register(1, 0);
                }
                Ok(())
            }
            svc::CLOSE_HANDLE => {
                let handle = guest.read_register(0) as i32;
                let closed = self.close_handle(pid, handle);
                guest.write_register(
                    0,
                    if closed {
                        0
                    } else {
                        u64::from(invalid_handle_code())
                    },
                );
                Ok(())
            }
            svc::GET_INFO => {
                self.svc_get_info(guest, pid, current_tid);
                Ok(())
            }
            svc::SET_THREAD_ACTIVITY => {
                let handle = guest.read_register(0) as i32;
                let pause = guest.read_register(1) != 0;
                let code = match self.set_thread_activity(pid, current_tid, handle, pause) {
                    Ok(_) => 0u64,
                    Err(res) => result_code_x0(res),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::WAIT_FOR_ADDRESS => {
                // C# `Syscall.WaitForAddress` -> `KAddressArbiter.WaitForAddress*`.
                // X0 = address, X1 = ArbitrationType, X2 = value (i32 for 0..=2, u64 for 3), X3 = timeout.
                let address = guest.read_register(0);
                let arb_type = guest.read_register(1) as u32;
                let value = guest.read_register(2);
                let timeout = guest.read_register(3) as i64;
                self.svc_wait_for_address(guest, current_tid, address, arb_type, value, timeout);
                Ok(())
            }
            svc::SIGNAL_TO_ADDRESS => {
                // C# `Syscall.SignalToAddress` -> `KAddressArbiter.Signal*`.
                // X0 = address, X1 = SignalType, X2 = value (i32), X3 = count (i32).
                let address = guest.read_register(0);
                let sig_type = guest.read_register(1) as u32;
                let value = guest.read_register(2) as i32;
                let count = guest.read_register(3) as i32;
                self.svc_signal_to_address(guest, address, sig_type, value, count);
                Ok(())
            }
            svc::SYNCHRONIZE_PREEMPTION_STATE => {
                self.unpin_thread(pid, current_tid);
                guest.write_register(0, 0);
                Ok(())
            }
            svc::CREATE_TRANSFER_MEMORY => self.svc_create_transfer_memory(guest, pid),
            svc::CREATE_CODE_MEMORY => self.svc_create_code_memory(guest, pid),
            svc::CONTROL_CODE_MEMORY => {
                self.svc_control_code_memory(guest, pid);
                Ok(())
            }
            svc::MAP_PHYSICAL_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.map_physical_memory_inner(pid, address, size, true) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::UNMAP_PHYSICAL_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.unmap_physical_memory_inner(pid, address, size, true) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::MAP_PHYSICAL_MEMORY_UNSAFE | svc::MAP_INSECURE_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.map_physical_memory_inner(pid, address, size, false) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::UNMAP_PHYSICAL_MEMORY_UNSAFE | svc::UNMAP_INSECURE_MEMORY => {
                let address = guest.read_register(0);
                let size = guest.read_register(1);
                let code = match self.unmap_physical_memory_inner(pid, address, size, false) {
                    Ok(()) => 0,
                    Err(rc) => u64::from(rc.error_code() as u32),
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::SET_UNSAFE_LIMIT => {
                use ryujinx_horizon_common::kernel_result;
                let size = guest.read_register(0);
                let code = if size % PAGE_SIZE != 0 {
                    result_code_x0(kernel_result::INVALID_SIZE)
                } else if size > self.application_pool_size {
                    result_code_x0(kernel_result::RES_LIMIT_EXCEEDED)
                } else {
                    self.unsafe_memory_limit = size;
                    0
                };
                guest.write_register(0, code);
                Ok(())
            }
            svc::GET_RESOURCE_LIMIT_LIMIT_VALUE
            | svc::GET_RESOURCE_LIMIT_CURRENT_VALUE
            | svc::GET_RESOURCE_LIMIT_PEAK_VALUE => {
                self.svc_get_resource_limit_value(number, guest, pid);
                Ok(())
            }
            svc::CREATE_SHARED_MEMORY => self.svc_create_shared_memory(guest, pid),
            svc::MAP_TRANSFER_MEMORY => {
                self.svc_map_transfer_memory(guest, pid);
                Ok(())
            }
            svc::UNMAP_TRANSFER_MEMORY => {
                self.svc_unmap_transfer_memory(guest, pid);
                Ok(())
            }
            svc::SET_PROCESS_MEMORY_PERMISSION => {
                self.svc_set_process_memory_permission(guest, pid);
                Ok(())
            }
            svc::MAP_PROCESS_CODE_MEMORY => {
                self.svc_map_process_code_memory(guest, pid);
                Ok(())
            }
            svc::UNMAP_PROCESS_CODE_MEMORY => {
                self.svc_unmap_process_code_memory(guest, pid);
                Ok(())
            }
            svc::FLUSH_ENTIRE_DATA_CACHE
            | svc::FLUSH_DATA_CACHE
            | svc::FLUSH_PROCESS_DATA_CACHE => {
                // Host RAM is coherent across CPU/GPU threads; mirrors C#
                // `Syscall.FlushProcessDataCache` returning `Result.Success`.
                guest.write_register(0, 0);
                Ok(())
            }
            svc::BREAK => Ok(()),
            // Shared-memory map/unmap (`0x13/0x14`) and IPC (`0x21/0x22`) are
            // serviced by the HLE executor before reaching here.
            0x13..=0x14 | 0x1F | 0x21..=0x22 | 0x41..=0x4A | 0x4D..=0x78 => {
                Err(SvcError::NotImplemented(number))
            }
            other => Err(SvcError::Unknown(other)),
        }
    }

    /// Dispatch a supervisor call using the Switch `AArch32` register ABI
    /// (mirrors C# `SyscallDispatch.Dispatch32` / `SyscallGenerator.RegisterAllocatorA32`).
    ///
    /// Unpacks 32-bit guest registers (`R0..R7`, combining split 64-bit register
    /// pairs and `out`-param `R0` reuse) into the canonical 64-bit register view,
    /// delegates to [`handle_svc`](Self::handle_svc), and packs results (splitting
    /// 64-bit outputs across `(lo, hi)` pairs and zeroing unused `R0..R3`) back
    /// into the 32-bit guest context.
    ///
    /// # Errors
    ///
    /// Propagates any [`SvcError`] returned by [`handle_svc`](Self::handle_svc).
    pub fn handle_svc_32(
        &mut self,
        number: u32,
        guest: &mut impl GuestContext,
        current_tid: ThreadId,
    ) -> Result<(), SvcError> {
        let unpacked = unpack_a32_svc_regs(number, guest);
        let mut adapter = A32SvcAdapter {
            inner: guest,
            regs: unpacked,
        };
        let outcome = self.handle_svc(number, &mut adapter, current_tid);
        if outcome.is_ok() {
            pack_a32_svc_regs(number, &adapter.regs, adapter.inner);
        }
        outcome
    }

    // --- SVC implementations ---

    /// Grows or shrinks the process heap to `new_size`, allocating/freeing pages
    /// and (un)mapping them as `Heap`.
    fn set_heap_size(
        &self,
        pid: u64,
        new_size: u64,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        let mem = self
            .process_memory_handle(pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_STATE)?;
        mem.set_heap_size(new_size)
    }

    /// `svcMapPhysicalMemory` (SVC 0x2c) and its unsafe/insecure variants.
    fn map_physical_memory_inner(
        &self,
        pid: u64,
        address: u64,
        size: u64,
        require_system_resource: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mem = self
            .process_memory_handle(pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_STATE)?;
        mem.map_physical_memory(address, size, require_system_resource)
    }

    /// `svcUnmapPhysicalMemory` (SVC 0x2d) and its unsafe/insecure variants.
    fn unmap_physical_memory_inner(
        &self,
        pid: u64,
        address: u64,
        size: u64,
        require_system_resource: bool,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mem = self
            .process_memory_handle(pid)
            .ok_or(ryujinx_horizon_common::kernel_result::INVALID_STATE)?;
        mem.unmap_physical_memory(address, size, require_system_resource)
    }

    /// Writes the `MemoryInfo` for the queried address into guest memory.
    fn svc_query_memory(&self, guest: &mut impl GuestContext, pid: u64) -> Result<(), SvcError> {
        let mem = self.process_memory_handle(pid).ok_or(SvcError::NoContext)?;
        mem.query_memory_svc(guest);
        Ok(())
    }

    fn svc_output_debug_string(&mut self, guest: &mut impl GuestContext) {
        static SVC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ptr = guest.read_register(0);
        let len = guest.read_register(1);
        if len > MAX_DEBUG_STRING_SIZE {
            guest.write_register(
                0,
                result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_SIZE),
            );
            return;
        }
        let bytes = guest.read_memory(ptr, len as usize);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        // The guest's diagnostic channel; surface it like C# `Logger` does.
        if *SVC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_SVC_TRACE").is_some()) {
            eprintln!("[guest] {text}");
        }
        if self.debug_output.len() == DEBUG_OUTPUT_ENTRIES {
            self.debug_output.pop_front();
        }
        self.debug_output.push_back(text);
        guest.write_register(0, 0);
    }

    fn svc_create_thread(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
    ) -> Result<(), SvcError> {
        use ryujinx_horizon_common::kernel_result;
        let entry = guest.read_register(1);
        let arg = guest.read_register(2);
        let stack = guest.read_register(3);
        let priority = guest.read_register(4) as usize;
        // The cpuid is a signed `i32`: `-2` (`IdealCoreUseProcessValue`) means the
        // process's default core; a concrete id must be a valid core. Mirrors C#
        // `Syscall.CreateThread`.
        let raw_core = guest.read_register(5) as u32 as i32;
        let process = self.processes.get(&pid).ok_or(SvcError::NoContext)?;
        let allowed_cores = process.capabilities.allowed_cpu_cores_mask;
        let allowed_prios = process.capabilities.allowed_thread_prios_mask;
        let core = if raw_core == IDEAL_CORE_USE_PROCESS_VALUE {
            process.default_cpu_core
        } else if raw_core >= 0 {
            raw_core as usize
        } else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_CPU_CORE));
            guest.write_register(1, 0);
            return Ok(());
        };
        if core >= self.scheduler.cores()
            || (allowed_cores != 0 && ((allowed_cores >> core) & 1) == 0)
        {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_CPU_CORE));
            guest.write_register(1, 0);
            return Ok(());
        }
        if priority >= PRIORITIES_COUNT
            || (allowed_prios != 0 && ((allowed_prios >> priority) & 1) == 0)
        {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_PRIORITY));
            guest.write_register(1, 0);
            return Ok(());
        }
        let tid = self.create_thread(pid, "thread", entry, arg, stack, priority, core);
        let Ok(handle) = self.generate_thread_handle(pid, tid) else {
            // Nothing can name the thread, so it can never start: drop it.
            self.terminate_thread(tid);
            guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
            guest.write_register(1, 0);
            return Ok(());
        };
        guest.write_register(0, 0);
        guest.write_register(1, handle as u64);
        Ok(())
    }

    /// `svcCreateTransferMemory(out handle, address, size, permission)`: create a
    /// transfer-memory object over the calling process's own `[address, size)`
    /// range, borrowing those pages at `permission`, and return its handle.
    /// Mirrors C# `Syscall.CreateTransferMemory`, returning Horizon kernel
    /// `Result` codes in `x0` rather than aborting on guest validation errors.
    fn svc_create_transfer_memory(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
    ) -> Result<(), SvcError> {
        use ryujinx_horizon_common::kernel_result;
        let address = guest.read_register(1);
        let size = guest.read_register(2);
        let raw_perm = guest.read_register(3) as u32;
        let permission = KMemoryPermission::from_bits_truncate(raw_perm);

        // Validate like C# `Syscall.CreateTransferMemory`.
        if address % PAGE_SIZE != 0 {
            guest.write_register(
                0,
                u64::from(kernel_result::INVALID_ADDRESS.error_code() as u32),
            );
            guest.write_register(1, 0);
            return Ok(());
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(
                0,
                u64::from(kernel_result::INVALID_SIZE.error_code() as u32),
            );
            guest.write_register(1, 0);
            return Ok(());
        }
        if address.checked_add(size).is_none() {
            guest.write_register(
                0,
                u64::from(kernel_result::INVALID_MEM_STATE.error_code() as u32),
            );
            guest.write_register(1, 0);
            return Ok(());
        }
        if raw_perm & !KMemoryPermission::READ_AND_WRITE.bits() != 0
            || permission == KMemoryPermission::WRITE
        {
            guest.write_register(
                0,
                u64::from(kernel_result::INVALID_PERMISSION.error_code() as u32),
            );
            guest.write_register(1, 0);
            return Ok(());
        }

        let page_list = match self
            .processes
            .get_mut(&pid)
            .ok_or(SvcError::NoContext)?
            .page_table
            .borrow_transfer_memory(address, size, permission)
        {
            Ok(pages) => pages,
            Err(err) => {
                guest.write_register(0, u64::from(err.error_code() as u32));
                guest.write_register(1, 0);
                return Ok(());
            }
        };

        let id = self.next_object_id;
        self.next_object_id += 1;
        let Ok(handle) = self
            .processes
            .get_mut(&pid)
            .ok_or(SvcError::NoContext)?
            .handle_table
            .generate_handle(KObjectId::TransferMemory(id))
        else {
            if let Some(process) = self.processes.get_mut(&pid) {
                let _ = process.page_table.unborrow_transfer_memory(address, size);
            }
            guest.write_register(
                0,
                u64::from(kernel_result::HANDLE_TABLE_FULL.error_code() as u32),
            );
            guest.write_register(1, 0);
            return Ok(());
        };
        self.transfer_memories.insert(
            id,
            KTransferMemory::new_borrowed(pid, address, size, page_list, permission),
        );
        guest.write_register(0, 0);
        guest.write_register(1, handle as u64);
        Ok(())
    }

    /// `svcCreateCodeMemory(out handle, address, size)` (`0x4B`): borrow a
    /// `CodeMemoryAllowed` RW region for JIT code-memory aliasing. Mirrors C#
    /// `Syscall.CreateCodeMemory`.
    fn svc_create_code_memory(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
    ) -> Result<(), SvcError> {
        use ryujinx_horizon_common::kernel_result;
        let address = guest.read_register(1);
        let size = guest.read_register(2);

        if address % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            guest.write_register(1, 0);
            return Ok(());
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            guest.write_register(1, 0);
            return Ok(());
        }
        if address.checked_add(size).is_none_or(|end| end <= address) {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_MEM_STATE));
            guest.write_register(1, 0);
            return Ok(());
        }

        let inside = self
            .processes
            .get(&pid)
            .ok_or(SvcError::NoContext)?
            .page_table
            .inside_addr_space(address, size);
        if !inside {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_MEM_STATE));
            guest.write_register(1, 0);
            return Ok(());
        }

        // Validate the ENTIRE `[address, address + size)` range before filling
        // with `0xFF`, so a partially unmapped/RO range is rejected without
        // mutating or faulting guest memory.
        let page_list = {
            let process = self.processes.get_mut(&pid).ok_or(SvcError::NoContext)?;
            if !process.page_table.can_borrow_code_memory(address, size) {
                guest.write_register(0, result_code_x0(kernel_result::INVALID_MEM_STATE));
                guest.write_register(1, 0);
                return Ok(());
            }
            let fill_chunk = [0xFFu8; 0x4000];
            let mut offset = 0u64;
            while offset < size {
                let chunk_len = ((size - offset) as usize).min(fill_chunk.len());
                guest.write_memory(address + offset, &fill_chunk[..chunk_len]);
                offset += chunk_len as u64;
            }
            match process.page_table.borrow_code_memory(address, size) {
                Ok(pages) => pages,
                Err(err) => {
                    guest.write_register(0, result_code_x0(err));
                    guest.write_register(1, 0);
                    return Ok(());
                }
            }
        };

        let id = self.next_object_id;
        self.next_object_id += 1;
        let Ok(handle) = self
            .processes
            .get_mut(&pid)
            .ok_or(SvcError::NoContext)?
            .handle_table
            .generate_handle(KObjectId::CodeMemory(id))
        else {
            if let Some(process) = self.processes.get_mut(&pid) {
                let _ = process.page_table.unborrow_code_memory(address, size);
            }
            guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
            guest.write_register(1, 0);
            return Ok(());
        };
        self.code_memories
            .insert(id, KCodeMemory::new_borrowed(pid, address, page_list));
        guest.write_register(0, 0);
        guest.write_register(1, handle as u64);
        Ok(())
    }

    /// `svcControlCodeMemory(handle, op, address, size, permission)` (`0x4C`):
    /// map or unmap a `KCodeMemory` object as writable (`Map`/`Unmap`) or
    /// executable (`MapToOwner`/`UnmapFromOwner`). Mirrors C# `Syscall.ControlCodeMemory`.
    fn svc_control_code_memory(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let op = guest.read_register(1) as u32;
        let address = guest.read_register(2);
        let size = guest.read_register(3);
        let raw_perm = guest.read_register(4) as u32;
        let permission = KMemoryPermission::from_bits_truncate(raw_perm);

        let Some(KObjectId::CodeMemory(id)) = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle))
        else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };

        let Some(mut cmem) = self.code_memories.remove(&id) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };

        let result = (|| -> Result<(), ryujinx_horizon_common::Result> {
            let process = self
                .processes
                .get_mut(&pid)
                .ok_or(kernel_result::INVALID_HANDLE)?;
            match op {
                // CodeMemoryOperation::Map (0): RW writable view.
                0 => {
                    if !process
                        .page_table
                        .can_contain(address, size, MemoryState::CODE_WRITABLE)
                    {
                        return Err(kernel_result::INVALID_MEM_RANGE);
                    }
                    if raw_perm != KMemoryPermission::READ_AND_WRITE.bits() {
                        return Err(kernel_result::INVALID_PERMISSION);
                    }
                    cmem.map(&mut process.page_table, address, size, permission)
                }
                // CodeMemoryOperation::MapToOwner (1): R or RX view in owner process.
                1 => {
                    let owner = self
                        .processes
                        .get_mut(&cmem.owner_pid())
                        .ok_or(kernel_result::INVALID_HANDLE)?;
                    if !owner
                        .page_table
                        .can_contain(address, size, MemoryState::CODE_READ_ONLY)
                    {
                        return Err(kernel_result::INVALID_MEM_RANGE);
                    }
                    if raw_perm != KMemoryPermission::READ.bits()
                        && raw_perm != KMemoryPermission::READ_AND_EXECUTE.bits()
                    {
                        return Err(kernel_result::INVALID_PERMISSION);
                    }
                    cmem.map_to_owner(&mut owner.page_table, address, size, permission)
                }
                // CodeMemoryOperation::Unmap (2): unmap RW view.
                2 => {
                    if !process
                        .page_table
                        .can_contain(address, size, MemoryState::CODE_WRITABLE)
                    {
                        return Err(kernel_result::INVALID_MEM_RANGE);
                    }
                    if raw_perm != KMemoryPermission::NONE.bits() {
                        return Err(kernel_result::INVALID_PERMISSION);
                    }
                    cmem.unmap(&mut process.page_table, address, size)
                }
                // CodeMemoryOperation::UnmapFromOwner (3): unmap R/RX view from owner.
                3 => {
                    let owner = self
                        .processes
                        .get_mut(&cmem.owner_pid())
                        .ok_or(kernel_result::INVALID_HANDLE)?;
                    if !owner
                        .page_table
                        .can_contain(address, size, MemoryState::CODE_READ_ONLY)
                    {
                        return Err(kernel_result::INVALID_MEM_RANGE);
                    }
                    if raw_perm != KMemoryPermission::NONE.bits() {
                        return Err(kernel_result::INVALID_PERMISSION);
                    }
                    cmem.unmap_from_owner(&mut owner.page_table, address, size)
                }
                _ => Err(kernel_result::INVALID_ENUM_VALUE),
            }
        })();

        self.code_memories.insert(id, cmem);
        guest.write_register(0, result.err().map_or(0, result_code_x0));
    }

    /// Map a guest `KCodeMemory` handle for HLE `jit:u` (`CreateJitEnvironment`):
    /// maps an owner view (`RX` if `executable`, else `R`) at `user_va` and a
    /// writable alias (`RW`) over the exact same physical pages at `sys_va`,
    /// returning `(user_va, sys_va)`.
    ///
    /// # Errors
    ///
    /// Returns a Horizon kernel [`ryujinx_horizon_common::Result`] if the handle
    /// is invalid, the size does not match, or address space is exhausted.
    pub fn map_jit_code_memory(
        &mut self,
        pid: u64,
        handle: i32,
        size: u64,
        executable: bool,
    ) -> Result<(u64, u64), ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        const GUARD: u64 = 0x4000;

        let Some(KObjectId::CodeMemory(id)) = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle))
        else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        let Some(mut cmem) = self.code_memories.remove(&id) else {
            return Err(kernel_result::INVALID_HANDLE);
        };

        let result = (|| -> Result<(u64, u64), ryujinx_horizon_common::Result> {
            let owner = self
                .processes
                .get_mut(&cmem.owner_pid())
                .ok_or(kernel_result::INVALID_HANDLE)?;
            let user_va = owner
                .page_table
                .find_free_code_region(size, GUARD)
                .ok_or(kernel_result::OUT_OF_MEMORY)?;
            let user_perm = if executable {
                KMemoryPermission::READ_AND_EXECUTE
            } else {
                KMemoryPermission::READ
            };
            cmem.map_to_owner(&mut owner.page_table, user_va, size, user_perm)?;

            let process = self
                .processes
                .get_mut(&pid)
                .ok_or(kernel_result::INVALID_HANDLE)?;
            let Some(sys_va) = process.page_table.find_free_code_region(size, GUARD) else {
                if let Some(owner) = self.processes.get_mut(&cmem.owner_pid()) {
                    let _ = cmem.unmap_from_owner(&mut owner.page_table, user_va, size);
                }
                return Err(kernel_result::OUT_OF_MEMORY);
            };
            if let Err(err) = cmem.map(
                &mut process.page_table,
                sys_va,
                size,
                KMemoryPermission::READ_AND_WRITE,
            ) {
                if let Some(owner) = self.processes.get_mut(&cmem.owner_pid()) {
                    let _ = cmem.unmap_from_owner(&mut owner.page_table, user_va, size);
                }
                return Err(err);
            }
            Ok((user_va, sys_va))
        })();

        self.code_memories.insert(id, cmem);
        result
    }

    /// Map a guest `KTransferMemory` handle as `RW` at a free virtual address for
    /// HLE `jit:u` (`IJitEnvironment::LoadPlugin`), returning the mapped `sys_va`.
    ///
    /// # Errors
    ///
    /// Returns a Horizon kernel [`ryujinx_horizon_common::Result`] if the handle
    /// is invalid, the size exceeds the transfer memory, or mapping fails.
    pub fn map_jit_transfer_memory(
        &mut self,
        pid: u64,
        handle: i32,
        size: u64,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        const GUARD: u64 = 0x4000;

        let Some(KObjectId::TransferMemory(id)) = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle))
        else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        let Some(tmem) = self.transfer_memories.get(&id) else {
            return Err(kernel_result::INVALID_HANDLE);
        };
        let pages = tmem.page_list().clone();
        let total_size = pages.pages_count().saturating_mul(PAGE_SIZE);
        if total_size == 0 || size > total_size {
            return Err(kernel_result::INVALID_SIZE);
        }
        let process = self
            .processes
            .get_mut(&pid)
            .ok_or(kernel_result::INVALID_HANDLE)?;
        let sys_va = process
            .page_table
            .find_free_code_region(total_size, GUARD)
            .ok_or(kernel_result::OUT_OF_MEMORY)?;
        process.page_table.map_pages(
            sys_va,
            &pages,
            MemoryState::TRANSFER_MEMORY,
            KMemoryPermission::READ_AND_WRITE,
        )?;
        Ok(sys_va)
    }

    /// Allocate and map `size` bytes of `RW` physical pages at a free address in
    /// `pid`'s address space to host a `jit:u` plugin NRO, stack, and scratch heap.
    ///
    /// # Errors
    ///
    /// Returns [`ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY`] or a
    /// page-table error if allocation or mapping fails.
    pub fn alloc_jit_sandbox(
        &mut self,
        pid: u64,
        size: u64,
    ) -> Result<u64, ryujinx_horizon_common::Result> {
        use ryujinx_horizon_common::kernel_result;
        const GUARD: u64 = 0x4000;

        let pages = size.div_ceil(PAGE_SIZE).max(1);
        let aligned_size = pages.saturating_mul(PAGE_SIZE);
        let list = self
            .memory_manager
            .lock()
            .region_mut(0)
            .ok_or(kernel_result::OUT_OF_MEMORY)?
            .allocate_pages(pages)
            .map_err(|_| kernel_result::OUT_OF_MEMORY)?;
        let map_res = (|| -> Result<u64, ryujinx_horizon_common::Result> {
            let process = self
                .processes
                .get_mut(&pid)
                .ok_or(kernel_result::INVALID_STATE)?;
            let va = process
                .page_table
                .find_free_code_region(aligned_size, GUARD)
                .ok_or(kernel_result::OUT_OF_MEMORY)?;
            process.page_table.map_pages(
                va,
                &list,
                MemoryState::CODE_WRITABLE,
                KMemoryPermission::READ_AND_WRITE,
            )?;
            Ok(va)
        })();
        if map_res.is_err() {
            let mut mm = self.memory_manager.lock();
            for node in list.nodes() {
                mm.decrement_pages_reference_count(node.address, node.pages_count);
            }
            drop(mm);
        }
        map_res
    }

    /// Register an HLE service event (its shared readable half) under a fresh
    /// process handle, returning that handle. The handle is a genuine kernel event
    /// Installs a host-side wake callback on all current and future HLE service
    /// events so `ServiceEvent::signal` wakes parked `svcWaitSynchronization`
    /// threads immediately without waiting for a periodic coordinator poll.
    pub fn set_event_signal_hook(&mut self, hook: crate::threading::event::EventSignalHook) {
        for ev in self.service_events.values() {
            ev.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .set_on_signal(Arc::clone(&hook));
        }
        self.event_signal_hook = Some(SignalHook(hook));
    }

    /// Selects whether `svcSignalEvent` queues guest-signal listeners (GSV
    /// doorbells) for [`take_guest_signals`](Self::take_guest_signals) instead of
    /// calling them inline. A caller that guards this context with a lock should
    /// defer them: a listener may do lengthy shared-memory work.
    pub const fn set_defer_guest_signals(&mut self, defer: bool) {
        self.defer_guest_signals = defer;
    }

    /// Takes the guest-signal listeners queued by `svcSignalEvent`, for the
    /// caller to invoke once it no longer holds this context.
    #[must_use]
    pub fn take_guest_signals(&mut self) -> Vec<crate::threading::event::EventSignalHook> {
        self.pending_guest_signals
            .drain(..)
            .map(|hook| hook.0)
            .collect()
    }

    /// Registers an HLE service event in `pid`'s handle table and returns its
    /// handle: the guest waits on it through `svcWaitSynchronization` exactly like
    /// a kernel-created event, and a host-side signal on the shared event is
    /// observed here. The CPU<->service bridge calls this for each event an IPC
    /// reply hands back, so the guest's copy handle is kernel-resolvable.
    ///
    /// # Errors
    ///
    /// Returns [`SvcError::NoContext`] if the process is unknown, or
    /// [`SvcError::InvalidArgument`] if its handle table is exhausted.
    pub fn register_service_event(
        &mut self,
        pid: u64,
        readable: Arc<Mutex<crate::threading::event::KReadableEvent>>,
    ) -> Result<i32, SvcError> {
        if let Some(ref hook) = self.event_signal_hook {
            readable
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .set_on_signal(Arc::clone(&hook.0));
        }
        let id = self.next_object_id;
        self.next_object_id += 1;
        let handle = self
            .processes
            .get_mut(&pid)
            .ok_or(SvcError::NoContext)?
            .handle_table
            .generate_handle(KObjectId::Event(id))
            .map_err(|_| SvcError::InvalidArgument)?;
        self.service_events.insert(id, readable);
        Ok(handle)
    }

    fn svc_create_event(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
    ) -> Result<(), SvcError> {
        use ryujinx_horizon_common::kernel_result;
        let id = self.next_object_id;
        self.next_object_id += 1;
        self.events.insert(id, KEvent::new());
        let process = self.processes.get_mut(&pid).ok_or(SvcError::NoContext)?;
        let Ok(write_handle) = process.handle_table.generate_handle(KObjectId::Event(id)) else {
            self.events.remove(&id);
            guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
            guest.write_register(1, 0);
            guest.write_register(2, 0);
            return Ok(());
        };
        let Ok(read_handle) = process.handle_table.generate_handle(KObjectId::Event(id)) else {
            process.handle_table.close_handle(write_handle);
            self.events.remove(&id);
            guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
            guest.write_register(1, 0);
            guest.write_register(2, 0);
            return Ok(());
        };
        guest.write_register(0, 0);
        guest.write_register(1, write_handle as u64);
        guest.write_register(2, read_handle as u64);
        Ok(())
    }

    /// `svcCreateSharedMemory(out handle, size, owner_perm, user_perm)` (`0x50`).
    fn svc_create_shared_memory(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
    ) -> Result<(), SvcError> {
        use ryujinx_horizon_common::kernel_result;
        let size = guest.read_register(1);
        let owner_raw = guest.read_register(2) as u32;
        let user_raw = guest.read_register(3) as u32;
        let owner_perm = KMemoryPermission::from_bits_truncate(owner_raw);
        let user_perm = KMemoryPermission::from_bits_truncate(user_raw);

        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            guest.write_register(1, 0);
            return Ok(());
        }
        let valid_owner = owner_raw == KMemoryPermission::READ.bits()
            || owner_raw == KMemoryPermission::READ_AND_WRITE.bits();
        let valid_user = user_raw == KMemoryPermission::NONE.bits()
            || user_raw == KMemoryPermission::READ.bits()
            || user_raw == KMemoryPermission::READ_AND_WRITE.bits()
            || user_raw == KMemoryPermission::DONT_CARE.bits();
        if !valid_owner || !valid_user {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_PERMISSION));
            guest.write_register(1, 0);
            return Ok(());
        }

        let pages = size / PAGE_SIZE;
        let Ok(page_list) = self
            .memory_manager
            .lock()
            .region_mut(0)
            .ok_or(kernel_result::OUT_OF_MEMORY)
            .and_then(|r| r.allocate_pages(pages))
        else {
            guest.write_register(0, result_code_x0(kernel_result::OUT_OF_MEMORY));
            guest.write_register(1, 0);
            return Ok(());
        };

        let id = self.next_object_id;
        self.next_object_id += 1;
        let Ok(handle) = self
            .processes
            .get_mut(&pid)
            .ok_or(SvcError::NoContext)?
            .handle_table
            .generate_handle(KObjectId::SharedMemory(id))
        else {
            let mut mm = self.memory_manager.lock();
            for node in page_list.nodes() {
                mm.decrement_pages_reference_count(node.address, node.pages_count);
            }
            drop(mm);
            guest.write_register(0, result_code_x0(kernel_result::HANDLE_TABLE_FULL));
            guest.write_register(1, 0);
            return Ok(());
        };
        self.shared_memories.insert(
            id,
            KSharedMemory::new(page_list, pid, owner_perm, user_perm),
        );
        guest.write_register(0, 0);
        guest.write_register(1, handle as u64);
        Ok(())
    }

    /// `svcMapTransferMemory(handle, address, size, permission)` (`0x51`).
    fn svc_map_transfer_memory(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let address = guest.read_register(1);
        let size = guest.read_register(2);
        let raw_perm = guest.read_register(3) as u32;
        let perm = KMemoryPermission::from_bits_truncate(raw_perm);

        if address % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            return;
        }
        let Some(KObjectId::TransferMemory(id)) = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle))
        else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let Some(mut tmem) = self.transfer_memories.remove(&id) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let res = if perm != tmem.permission() {
            Err(kernel_result::INVALID_PERMISSION)
        } else if let Some(process) = self.processes.get_mut(&pid) {
            tmem.map_into_process(&mut process.page_table, address, size)
        } else {
            Err(kernel_result::INVALID_HANDLE)
        };
        self.transfer_memories.insert(id, tmem);
        guest.write_register(0, res.err().map_or(0, result_code_x0));
    }

    /// `svcUnmapTransferMemory(handle, address, size)` (`0x52`).
    fn svc_unmap_transfer_memory(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let address = guest.read_register(1);
        let size = guest.read_register(2);
        if address % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            return;
        }
        let Some(KObjectId::TransferMemory(id)) = self
            .processes
            .get(&pid)
            .and_then(|p| p.handle_table.get_object(handle))
        else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let Some(mut tmem) = self.transfer_memories.remove(&id) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let res = if let Some(process) = self.processes.get_mut(&pid) {
            tmem.unmap_from_process(&mut process.page_table, address, size)
        } else {
            Err(kernel_result::INVALID_HANDLE)
        };
        self.transfer_memories.insert(id, tmem);
        guest.write_register(0, res.err().map_or(0, result_code_x0));
    }

    /// Resolve a process handle (`SELF_PROCESS_HANDLE` or process table entry).
    fn resolve_process(&self, pid: u64, handle: i32) -> Option<u64> {
        if handle == SELF_PROCESS_HANDLE {
            Some(pid)
        } else {
            match self.processes.get(&pid)?.handle_table.get_object(handle)? {
                KObjectId::Process(target_pid) => Some(target_pid),
                _ => None,
            }
        }
    }

    /// `svcSetProcessMemoryPermission(process_handle, address, size, perm)` (`0x73`).
    fn svc_set_process_memory_permission(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let address = guest.read_register(1);
        let size = guest.read_register(2);
        let perm = KMemoryPermission::from_bits_truncate(guest.read_register(3) as u32);
        if address % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            return;
        }
        let Some(target_pid) = self.resolve_process(pid, handle) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let res = self
            .processes
            .get_mut(&target_pid)
            .ok_or(kernel_result::INVALID_HANDLE)
            .and_then(|p| {
                p.page_table
                    .set_process_memory_permission(address, size, perm)
            });
        guest.write_register(0, res.err().map_or(0, result_code_x0));
    }

    /// `svcMapProcessCodeMemory(process_handle, dst, src, size)` (`0x77`).
    fn svc_map_process_code_memory(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let dst = guest.read_register(1);
        let src = guest.read_register(2);
        let size = guest.read_register(3);
        if dst % PAGE_SIZE != 0 || src % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            return;
        }
        let Some(target_pid) = self.resolve_process(pid, handle) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let res = self
            .processes
            .get_mut(&target_pid)
            .ok_or(kernel_result::INVALID_HANDLE)
            .and_then(|p| p.page_table.map_process_code_memory(dst, src, size));
        guest.write_register(0, res.err().map_or(0, result_code_x0));
    }

    /// `svcUnmapProcessCodeMemory(process_handle, dst, src, size)` (`0x78`).
    fn svc_unmap_process_code_memory(&mut self, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let handle = guest.read_register(0) as i32;
        let dst = guest.read_register(1);
        let src = guest.read_register(2);
        let size = guest.read_register(3);
        if dst % PAGE_SIZE != 0 || src % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        if size == 0 || size % PAGE_SIZE != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_SIZE));
            return;
        }
        let Some(target_pid) = self.resolve_process(pid, handle) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            return;
        };
        let res = self
            .processes
            .get_mut(&target_pid)
            .ok_or(kernel_result::INVALID_HANDLE)
            .and_then(|p| p.page_table.unmap_process_code_memory(dst, src, size));
        guest.write_register(0, res.err().map_or(0, result_code_x0));
    }

    /// `svcGetResourceLimit{Limit,Current,Peak}Value` (`0x30`, `0x31`, `0x37`).
    fn svc_get_resource_limit_value(&self, number: u32, guest: &mut impl GuestContext, pid: u64) {
        use ryujinx_horizon_common::kernel_result;
        let resource = guest.read_register(2) as u32;
        let Some(process) = self.processes.get(&pid) else {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_HANDLE));
            guest.write_register(1, 0);
            return;
        };
        // Switch default application resource limits (LimitableResource enum):
        // 0=PhysicalMemory, 1=Threads, 2=Events, 3=TransferMemory, 4=Sessions.
        let value = match (number, resource) {
            (svc::GET_RESOURCE_LIMIT_LIMIT_VALUE, 0) => Ok(self.application_pool_size),
            (svc::GET_RESOURCE_LIMIT_LIMIT_VALUE, 1) => Ok(608),
            (svc::GET_RESOURCE_LIMIT_LIMIT_VALUE, 2) => Ok(700),
            (svc::GET_RESOURCE_LIMIT_LIMIT_VALUE, 3) => Ok(128),
            (svc::GET_RESOURCE_LIMIT_LIMIT_VALUE, 4) => Ok(894),
            (svc::GET_RESOURCE_LIMIT_CURRENT_VALUE | svc::GET_RESOURCE_LIMIT_PEAK_VALUE, 0) => {
                Ok(process.image_and_stack_size + process.heap_size())
            }
            (svc::GET_RESOURCE_LIMIT_CURRENT_VALUE | svc::GET_RESOURCE_LIMIT_PEAK_VALUE, 1) => {
                Ok(process.thread_ids.len() as u64)
            }
            (svc::GET_RESOURCE_LIMIT_CURRENT_VALUE | svc::GET_RESOURCE_LIMIT_PEAK_VALUE, 2) => {
                Ok((self.events.len() + self.service_events.len()) as u64)
            }
            (svc::GET_RESOURCE_LIMIT_CURRENT_VALUE | svc::GET_RESOURCE_LIMIT_PEAK_VALUE, 3) => {
                Ok(self.transfer_memories.len() as u64)
            }
            (svc::GET_RESOURCE_LIMIT_CURRENT_VALUE | svc::GET_RESOURCE_LIMIT_PEAK_VALUE, 4) => {
                Ok(self.sessions.len() as u64)
            }
            _ => Err(kernel_result::INVALID_ENUM_VALUE),
        };
        match value {
            Ok(v) => {
                guest.write_register(0, 0);
                guest.write_register(1, v);
            }
            Err(err) => {
                guest.write_register(0, result_code_x0(err));
                guest.write_register(1, 0);
            }
        }
    }

    fn svc_signal_event(&mut self, pid: u64, handle: i32) -> Result<(), SvcError> {
        let id = self
            .resolve_event(pid, handle)
            .ok_or(SvcError::InvalidArgument)?;
        // The coordinator wake hook is not needed: this call holds the scheduler
        // and wakes the event's waiters itself.
        let (mut woken, guest_hook) = if let Some(ev) = self.events.get_mut(&id) {
            (ev.signal(), None)
        } else if let Some(ev) = self.service_events.get(&id) {
            let (woken, _, guest_hook) = ev
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .signal_from_guest();
            (woken, guest_hook)
        } else {
            (Vec::new(), None)
        };
        if let Some(doorbell) = guest_hook {
            if self.defer_guest_signals {
                self.pending_guest_signals.push(SignalHook(doorbell));
            } else {
                doorbell();
            }
        }
        // Threads parked in `svcWaitSynchronization` learn which handle
        // signalled (and leave the wait's other targets) before waking.
        woken.retain(|&tid| {
            self.complete_sync_wait(tid, WaitTarget::Event(id))
                || self.ipc_event_waits.remove(&tid).is_some()
        });
        self.wake_threads(&woken);
        Ok(())
    }

    fn svc_wait_synchronization(
        &mut self,
        guest: &mut impl GuestContext,
        pid: u64,
        current_tid: ThreadId,
    ) {
        static SVC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let handles_ptr = guest.read_register(1);
        let count = guest.read_register(2) as usize;

        // More handles than a wait accepts are rejected before anything is read.
        if count > MAX_WAIT_SYNC_OBJECTS {
            let code = ryujinx_horizon_common::kernel_result::MAXIMUM_EXCEEDED.error_code();
            guest.write_register(0, u64::from(u32::from_ne_bytes(code.to_ne_bytes())));
            return;
        }
        let mut handle_buf = [0u8; MAX_WAIT_SYNC_OBJECTS * 4];
        let bytes = &mut handle_buf[..count * 4];
        if count > 0 {
            guest.read_memory_into(handles_ptr, bytes);
        }

        // Resolve each handle to a waitable: an event, or a thread (signalled by
        // its exit -- the `svcWaitSynchronization` form of a thread join).
        let mut target_buf = [WaitTarget::Event(0); MAX_WAIT_SYNC_OBJECTS];
        let targets = &mut target_buf[..count];
        for (chunk, slot) in bytes.chunks_exact(4).zip(targets.iter_mut()) {
            let handle = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let Some(target) = self.resolve_waitable(pid, handle) else {
                guest.write_register(0, u64::from(invalid_handle_code()));
                guest.write_register(1, 0);
                return;
            };
            *slot = target;
        }

        if *SVC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_SVC_TRACE").is_some()) {
            for (chunk, target) in bytes.chunks_exact(4).zip(targets.iter()) {
                let handle = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let kind = match target {
                    WaitTarget::Event(id) if self.events.contains_key(id) => "kernel event",
                    WaitTarget::Event(_) => "service event",
                    WaitTarget::Thread(_) => "thread",
                };
                eprintln!(
                    "[wait] tid={current_tid} handle={handle:#x} -> {target:?} kind={kind} signaled={}",
                    self.target_is_signaled(*target)
                );
            }
        }

        // If any is already signalled, return its index immediately.
        if let Some(index) = targets.iter().position(|t| self.target_is_signaled(*t)) {
            guest.write_register(0, 0);
            guest.write_register(1, index as u64);
            return;
        }

        // A zero timeout polls: nothing is signalled, so report `TimedOut`
        // without parking (C# `KSynchronization.WaitFor`).
        let timeout = i64::from_ne_bytes(guest.read_register(3).to_ne_bytes());
        if timeout == 0 {
            guest.write_register(0, u64::from(timed_out_code()));
            return;
        }

        // An armed `svcCancelSynchronization` cancels the wait before it parks
        // (C# `KSynchronization.WaitFor` checking `SyncCancelled` ahead of the
        // wait registration).
        if self
            .threads
            .get(&current_tid)
            .is_some_and(|t| t.sync_cancelled)
        {
            if let Some(thread) = self.threads.get_mut(&current_tid) {
                thread.sync_cancelled = false;
            }
            guest.write_register(0, u64::from(cancelled_code()));
            return;
        }

        // Otherwise block: register the thread on every event target, record
        // the wait, and deschedule. The completing signal (or thread exit, or
        // the CPU runtime's timeout) finalises `X0`/`X1` on wake through
        // [`take_sync_result`](Self::take_sync_result).
        let targets = &*targets;
        for (index, target) in targets.iter().enumerate() {
            let WaitTarget::Event(id) = *target else {
                continue;
            };
            if self.event_add_waiter(id, current_tid) {
                continue;
            }
            // A host thread signaled this event after the check above, when no
            // waiter was registered for it to wake: complete the wait here.
            self.remove_wait_registrations(&targets[..index], current_tid);
            guest.write_register(0, 0);
            guest.write_register(1, index as u64);
            return;
        }
        self.sync_waits.insert(
            current_tid,
            SyncWait {
                targets: WaitTargets::new(targets),
                signaled_index: None,
                cancelled: false,
            },
        );
        self.block_thread_for(current_tid, timeout > 0, WaitKind::Sync);
    }

    /// Deregisters `tid` from every event among `targets`.
    fn remove_wait_registrations(&mut self, targets: &[WaitTarget], tid: ThreadId) {
        for target in targets {
            if let WaitTarget::Event(id) = target {
                self.event_remove_waiter(*id, tid);
            }
        }
    }

    /// C# `KThread.CancelSynchronization` (KThread.cs:744): a thread parked in
    /// a cancellable `svcWaitSynchronization` wakes with `Cancelled`; a thread
    /// not currently waiting has the flag armed so its next wait cancels
    /// immediately.
    fn cancel_synchronization(&mut self, tid: ThreadId) {
        let waiting = self
            .sync_waits
            .get(&tid)
            .is_some_and(|wait| wait.signaled_index.is_none());
        // Taken out while its registrations are dropped, then put back for
        // `take_sync_result`.
        let wait = waiting.then(|| self.sync_waits.remove(&tid)).flatten();
        if let Some(mut wait) = wait {
            wait.cancelled = true;
            self.remove_wait_registrations(wait.targets.as_slice(), tid);
            self.sync_waits.insert(tid, wait);
            self.wake_threads(&[tid]);
        } else if let Some(thread) = self.threads.get_mut(&tid) {
            thread.sync_cancelled = true;
        }
    }

    /// Resolves a `svcWaitSynchronization` handle to its wait target.
    fn resolve_waitable(&self, pid: u64, handle: i32) -> Option<WaitTarget> {
        match self.processes.get(&pid)?.handle_table.get_object(handle)? {
            KObjectId::Event(id) => Some(WaitTarget::Event(id)),
            KObjectId::Thread(tid) => Some(WaitTarget::Thread(tid)),
            _ => None,
        }
    }

    /// Whether a wait target is currently signalled: an event's latch, or --
    /// for a thread -- whether it has terminated (a thread absent from the
    /// table has been reaped after exiting, so it counts as signalled too).
    fn target_is_signaled(&self, target: WaitTarget) -> bool {
        match target {
            WaitTarget::Event(id) => self.event_is_signaled(id),
            WaitTarget::Thread(tid) => self.threads.get(&tid).is_none_or(|t| t.terminated),
        }
    }

    /// Marks `tid`'s parked `svcWaitSynchronization` as completed by `target`:
    /// records the handle index to report and deregisters the thread from the
    /// wait's event targets (their waiter lists must not keep waking a thread
    /// whose wait already completed). Returns whether `tid` was waiting on
    /// `target`.
    fn complete_sync_wait(&mut self, tid: ThreadId, target: WaitTarget) -> bool {
        let Some(index) = self
            .sync_waits
            .get(&tid)
            .and_then(|wait| wait.targets.as_slice().iter().position(|t| *t == target))
        else {
            return false;
        };
        // Taken out while its registrations are dropped, then put back for
        // `take_sync_result`.
        let Some(mut wait) = self.sync_waits.remove(&tid) else {
            return false;
        };
        wait.signaled_index = Some(index as u64);
        self.remove_wait_registrations(wait.targets.as_slice(), tid);
        self.sync_waits.insert(tid, wait);
        true
    }

    /// Completes and wakes any parked `svcWaitSynchronization` whose target
    /// became signalled outside an SVC -- an HLE service thread signalling a
    /// service event (vsync, style-set updates) has no scheduler access, so
    /// the CPU runtime calls this periodically to deliver those signals. (In
    /// C# every event is a kernel `KEvent` whose `Signal()` runs the
    /// scheduler directly; this reconciliation is the HLE-host equivalent.)
    ///
    /// Returns `true` if at least one waiting thread was woken.
    pub fn reconcile_sync_waits(&mut self) -> bool {
        if self.sync_waits.is_empty() && self.ipc_event_waits.is_empty() {
            return false;
        }
        let mut woke_any = false;
        if !self.sync_waits.is_empty() {
            let mut stack_buf = [(0 as ThreadId, WaitTarget::Thread(0)); 16];
            let mut stack_len = 0usize;
            let mut overflow: Vec<(ThreadId, WaitTarget)> = Vec::new();
            for (&tid, wait) in &self.sync_waits {
                if wait.signaled_index.is_some() {
                    continue;
                }
                if let Some(&target) = wait
                    .targets
                    .as_slice()
                    .iter()
                    .find(|t| self.target_is_signaled(**t))
                {
                    if stack_len < stack_buf.len() {
                        stack_buf[stack_len] = (tid, target);
                        stack_len += 1;
                    } else {
                        overflow.push((tid, target));
                    }
                }
            }
            if stack_len > 0 {
                let mut wake_tids = [0 as ThreadId; 16];
                for i in 0..stack_len {
                    let (tid, target) = stack_buf[i];
                    self.complete_sync_wait(tid, target);
                    wake_tids[i] = tid;
                }
                self.wake_threads(&wake_tids[..stack_len]);
                if !overflow.is_empty() {
                    let mut overflow_tids = Vec::with_capacity(overflow.len());
                    for &(tid, target) in &overflow {
                        self.complete_sync_wait(tid, target);
                        overflow_tids.push(tid);
                    }
                    self.wake_threads(&overflow_tids);
                }
                woke_any = true;
            }
        }
        if !self.ipc_event_waits.is_empty() {
            let mut stack_buf = [0 as ThreadId; 16];
            let mut stack_len = 0usize;
            let mut overflow: Vec<ThreadId> = Vec::new();
            for (&tid, ev) in &self.ipc_event_waits {
                if ev
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_signaled()
                {
                    if stack_len < stack_buf.len() {
                        stack_buf[stack_len] = tid;
                        stack_len += 1;
                    } else {
                        overflow.push(tid);
                    }
                }
            }
            if stack_len > 0 {
                for &tid in &stack_buf[..stack_len] {
                    self.end_ipc_event_wait(tid);
                }
                self.wake_threads(&stack_buf[..stack_len]);
                if !overflow.is_empty() {
                    for &tid in &overflow {
                        self.end_ipc_event_wait(tid);
                    }
                    self.wake_threads(&overflow);
                }
                woke_any = true;
            }
        }
        woke_any
    }

    /// Reads-and-clears the completed `svcWaitSynchronization` result for `tid`
    /// once it wakes: `(Success, index)` if a signal completed the wait, or
    /// `(TimedOut, 0)` if the timer woke it -- in which case its stale waiter
    /// registrations are removed. Mirrors C# `KThread.ObjSyncResult` +
    /// `KSynchronizationObject.RemoveWaitingThread`.
    pub fn take_sync_result(&mut self, tid: ThreadId) -> (u32, u64) {
        let Some(wait) = self.sync_waits.remove(&tid) else {
            return (timed_out_code(), 0);
        };
        if wait.cancelled {
            // `svcCancelSynchronization` woke the wait; its targets were already
            // deregistered by `cancel_synchronization`.
            return (cancelled_code(), 0);
        }
        if let Some(index) = wait.signaled_index {
            return (0, index);
        }
        self.remove_wait_registrations(wait.targets.as_slice(), tid);
        (timed_out_code(), 0)
    }

    /// Ends `tid`'s off-core IPC wait, if any, deregistering it from the event.
    fn end_ipc_event_wait(&mut self, tid: ThreadId) -> bool {
        let Some(event) = self.ipc_event_waits.remove(&tid) else {
            return false;
        };
        event
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove_waiter(tid);
        true
    }

    #[allow(clippy::too_many_lines)]
    fn svc_get_info(&mut self, guest: &mut impl GuestContext, pid: u64, current_tid: ThreadId) {
        use ryujinx_horizon_common::kernel_result;
        static GETINFO_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

        let info_id = guest.read_register(1);
        let handle = guest.read_register(2) as u32 as i32;
        let sub_id = guest.read_register(3);

        // Pre-compute current 19.2 MHz tick if queried.
        let tick_now = if info_id == info::THREAD_TICK_COUNT {
            self.current_system_tick()
        } else {
            0
        };
        let current_core = self
            .threads
            .get(&current_tid)
            .map_or(0usize, |t| t.active_core);

        let outcome: Result<u64, ryujinx_horizon_common::Result> =
            self.processes
                .get(&pid)
                .map_or(Err(kernel_result::INVALID_HANDLE), |process| {
                    let layout = process.page_table.layout();
                    let total_memory = (layout.heap_region_end - layout.heap_region_start)
                        .min(self.application_pool_size);
                    let used_memory = process
                        .image_and_stack_size
                        .saturating_add(process.heap_size())
                        .saturating_add(process.physical_memory_size());
                    let system_resource = process.system_resource_size();
                    match info_id {
                        info::CORE_MASK => Ok(process.capabilities.allowed_cpu_cores_mask),
                        info::PRIORITY_MASK => Ok(process.capabilities.allowed_thread_prios_mask),
                        info::ALIAS_REGION_ADDRESS => Ok(layout.alias_region_start),
                        info::ALIAS_REGION_SIZE => {
                            Ok(layout.alias_region_end - layout.alias_region_start)
                        }
                        info::HEAP_REGION_ADDRESS => Ok(layout.heap_region_start),
                        info::HEAP_REGION_SIZE => {
                            Ok(layout.heap_region_end - layout.heap_region_start)
                        }
                        info::TOTAL_MEMORY_SIZE => Ok(total_memory),
                        info::USED_MEMORY_SIZE | info::USED_NON_SYSTEM_MEMORY_SIZE => {
                            Ok(used_memory)
                        }
                        info::TOTAL_NON_SYSTEM_MEMORY_SIZE => {
                            Ok(total_memory.saturating_sub(system_resource))
                        }
                        info::SYSTEM_RESOURCE_SIZE_TOTAL => Ok(system_resource),
                        info::SYSTEM_RESOURCE_SIZE_USED
                        | info::IO_REGION_HINT
                        | info::SWITCH2_EXT_REGION_SIZE
                        | info::SWITCH2_RESERVED_31
                        | info::SWITCH2_RESERVED_32 => Ok(0),
                        info::ASLR_REGION_ADDRESS => Ok(layout.aslr_region_start),
                        info::ASLR_REGION_SIZE => {
                            Ok(layout.aslr_region_end - layout.aslr_region_start)
                        }
                        info::STACK_REGION_ADDRESS => Ok(layout.stack_region_start),
                        info::STACK_REGION_SIZE => {
                            Ok(layout.stack_region_end - layout.stack_region_start)
                        }
                        info::PROGRAM_ID => Ok(process.title_id),
                        info::USER_EXCEPTION_CONTEXT_ADDRESS => {
                            Ok(process.user_exception_context_address)
                        }
                        info::ALIAS_REGION_EXTRA_SIZE => Ok(layout.alias_region_extra_size),
                        info::SWITCH2_EXT_REGION_ADDRESS => Ok(layout.alias_region_end),
                        info::SWITCH2_PAGE_GRANULE => Ok(PAGE_SIZE),
                        info::IS_APPLICATION => Ok(u64::from(process.is_application)),
                        info::FREE_THREAD_COUNT => {
                            // Switch default application thread resource limit = 608.
                            const DEFAULT_THREAD_LIMIT: usize = 608;
                            Ok(
                                DEFAULT_THREAD_LIMIT.saturating_sub(process.thread_ids.len())
                                    as u64,
                            )
                        }
                        info::DEBUGGER_ATTACHED | info::RESOURCE_LIMIT => {
                            if handle != 0 {
                                Err(kernel_result::INVALID_HANDLE)
                            } else if sub_id != 0 {
                                Err(kernel_result::INVALID_COMBINATION)
                            } else {
                                Ok(0)
                            }
                        }
                        info::IDLE_TICK_COUNT => {
                            let sub_i64 = i64::from_ne_bytes(sub_id.to_ne_bytes());
                            if handle != 0 {
                                Err(kernel_result::INVALID_HANDLE)
                            } else if sub_i64 != -1 && sub_id != current_core as u64 {
                                Err(kernel_result::INVALID_COMBINATION)
                            } else {
                                Ok(0)
                            }
                        }
                        info::RANDOM_ENTROPY => {
                            if handle != 0 {
                                Err(kernel_result::INVALID_HANDLE)
                            } else if sub_id > 3 {
                                Err(kernel_result::INVALID_COMBINATION)
                            } else {
                                Ok(process.random_entropy[sub_id as usize])
                            }
                        }
                        info::THREAD_TICK_COUNT => {
                            let sub_i64 = i64::from_ne_bytes(sub_id.to_ne_bytes());
                            let max_core = i64::try_from(self.scheduler.cores().saturating_sub(1))
                                .unwrap_or(3);
                            if !(-1..=max_core).contains(&sub_i64) {
                                Err(kernel_result::INVALID_COMBINATION)
                            } else if handle != SELF_THREAD_HANDLE
                                && self.resolve_thread(pid, handle).is_none()
                            {
                                Err(kernel_result::INVALID_HANDLE)
                            } else if sub_i64 != -1 && sub_id != current_core as u64 {
                                Ok(0)
                            } else {
                                Ok(tick_now)
                            }
                        }
                        info::IS_SVC_PERMITTED => {
                            if handle != 0 && handle != SELF_PROCESS_HANDLE {
                                Err(kernel_result::INVALID_HANDLE)
                            } else {
                                Ok(u64::from(
                                    process.capabilities.is_svc_permitted(sub_id as usize),
                                ))
                            }
                        }
                        _ => Err(kernel_result::INVALID_ENUM_VALUE),
                    }
                });

        let getinfo_trace =
            *GETINFO_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GETINFO_TRACE").is_some());
        match outcome {
            Ok(value) => {
                if getinfo_trace {
                    eprintln!("[getinfo] info={info_id:#x} subid={sub_id:#x} -> value={value:#x}");
                }
                guest.write_register(0, 0);
                guest.write_register(1, value);
            }
            Err(err) => {
                if getinfo_trace {
                    eprintln!(
                        "[getinfo] info={info_id:#x} subid={sub_id:#x} -> err={:#x}",
                        err.error_code()
                    );
                }
                guest.write_register(0, result_code_x0(err));
                guest.write_register(1, 0);
            }
        }
    }

    // --- helpers ---

    fn resolve_thread(&self, pid: u64, handle: i32) -> Option<ThreadId> {
        match self.processes.get(&pid)?.handle_table.get_object(handle)? {
            KObjectId::Thread(tid) => Some(tid),
            _ => None,
        }
    }

    fn resolve_thread_or_self(
        &self,
        pid: u64,
        current_tid: ThreadId,
        handle: i32,
    ) -> Option<ThreadId> {
        if handle == SELF_THREAD_HANDLE {
            Some(current_tid)
        } else {
            self.resolve_thread(pid, handle)
        }
    }

    fn resolve_event(&self, pid: u64, handle: i32) -> Option<u64> {
        match self.processes.get(&pid)?.handle_table.get_object(handle)? {
            KObjectId::Event(id) => Some(id),
            _ => None,
        }
    }

    /// Whether the event `id` (a kernel-created or an HLE service event) is
    /// currently signalled.
    fn event_is_signaled(&self, id: u64) -> bool {
        if let Some(event) = self.events.get(&id) {
            return event.readable.is_signaled();
        }
        self.service_events.get(&id).is_some_and(|e| {
            e.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_signaled()
        })
    }

    /// Register `tid` as waiting on the event `id` (a kernel-created or an HLE
    /// service event), or return `false` if a service event turns out to be
    /// signaled already.
    ///
    /// A host-side signal has no scheduler access: it only fires the wake hook,
    /// and only when it finds a waiter. Checking the latch and registering under
    /// one hold of the event lock leaves no gap for such a signal to slip into.
    fn event_add_waiter(&mut self, id: u64, tid: ThreadId) -> bool {
        if let Some(event) = self.events.get_mut(&id) {
            event.readable.add_waiter(tid);
        } else if let Some(event) = self.service_events.get(&id) {
            let mut event = event.lock().unwrap_or_else(PoisonError::into_inner);
            if event.is_signaled() {
                return false;
            }
            event.add_waiter(tid);
        }
        true
    }

    /// Deregisters `tid` from the event `id`'s waiter list (a completed or
    /// timed-out multi-wait leaves the targets that did not signal it).
    fn event_remove_waiter(&mut self, id: u64, tid: ThreadId) {
        if let Some(event) = self.events.get_mut(&id) {
            event.readable.remove_waiter(tid);
        } else if let Some(event) = self.service_events.get(&id) {
            event
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove_waiter(tid);
        }
    }

    fn wake_threads(&mut self, threads: &[ThreadId]) {
        for &tid in threads {
            let enqueue_info = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                // Only a state change re-queues (C# `SetNewSchedFlags` bails on
                // an unchanged state): a redundant wake -- e.g. an event signal
                // racing a wait timeout that already woke the thread -- must
                // not push a duplicate ready-queue entry. An exited thread
                // stays down (C# keeps the `TerminationPending` bit high).
                if thread.terminated || thread.sched_state.low() == ThreadSchedState::RUNNING.low()
                {
                    continue;
                }
                let next_gen = self.sync_table.advance_wake_gen(tid);
                let was_runnable = thread.is_runnable();
                let high = thread.sched_state.high();
                thread.sched_state =
                    ThreadSchedState::from_bits(high | ThreadSchedState::RUNNING.low());
                thread.wait_generation = next_gen;
                thread.wait_has_timeout = false;
                if !was_runnable && thread.is_runnable() {
                    redirect_thread_to_idle_core(
                        &self.scheduler,
                        &self.processes,
                        self.pinned_thread_count,
                        thread,
                    );
                    Some(EnqueueThreadInfo::from_thread(thread))
                } else {
                    None
                }
            };
            if let Some(info) = enqueue_info {
                self.enqueue_thread_in_scheduler_known(tid, info, false, true);
            }
            self.publish_wait_result(tid);
        }
    }

    #[cfg(test)]
    fn wake_sharded_waiter(&mut self, tid: ThreadId, condvar_result: u32) {
        let should_wake = self.threads.get(&tid).is_some_and(|t| {
            !t.terminated && t.sched_state.low() != ThreadSchedState::RUNNING.low()
        });
        if !should_wake {
            return;
        }
        let next_gen = self.sync_table.advance_wake_gen(tid);
        self.wake_sharded_waiter_with_gen(tid, condvar_result, next_gen);
    }

    /// Wakes a thread parked in a sharded `0x1A`/`0x1C`/`0x34` wait, using the
    /// `wake_gen` that [`SyncTable`] already advanced while holding the owning
    /// `SyncShard` before dropping it, and publishes `wait_result` (`0`,
    /// `TIMED_OUT`, or `INVALID_HANDLE`) directly to its [`WaitResultSlot`]
    /// (and fallback result sets if unattached).
    ///
    /// Ignores stale wakes whose `wake_gen <= thread.wait_generation` (for
    /// example, a delayed wake from an earlier `0x1C`/`0x34` wait that already
    /// observed the advanced `wake_gen` and moved on to a newer wait).
    pub(crate) fn wake_sharded_waiter_with_gen(
        &mut self,
        tid: ThreadId,
        wait_result: u32,
        wake_gen: u64,
    ) {
        let (enqueue_info, fallback_kind) = {
            let Some(thread) = self.threads.get_mut(&tid) else {
                return;
            };
            if thread.terminated
                || thread.sched_state.low() == ThreadSchedState::RUNNING.low()
                || wake_gen <= thread.wait_generation
            {
                return;
            }
            let was_runnable = thread.is_runnable();
            let high = thread.sched_state.high();
            thread.sched_state =
                ThreadSchedState::from_bits(high | ThreadSchedState::RUNNING.low());
            thread.wait_generation = wake_gen;
            let had_timeout = thread.wait_has_timeout;
            thread.wait_has_timeout = false;
            let kind = std::mem::take(&mut thread.wait_kind);
            // Publish directly through `&thread.wait_result_slot` (zero
            // `Arc::clone`/`Arc::drop` inside `kernel.lock()`), and skip
            // `slot.finish` completely for untimed `WaitKind::Plain` (`0x1A`/`0x1B`).
            let fallback_kind = thread.wait_result_slot.as_ref().map_or(Some(kind), |slot| {
                if kind != WaitKind::Plain || had_timeout {
                    let completion = match kind {
                        WaitKind::CondVar | WaitKind::Arbiter => Some((wait_result, 0)),
                        WaitKind::Plain | WaitKind::Sync => None,
                    };
                    slot.finish(wake_gen, completion);
                }
                None
            });
            let enqueue_info = if !was_runnable && thread.is_runnable() {
                redirect_thread_to_idle_core(
                    &self.scheduler,
                    &self.processes,
                    self.pinned_thread_count,
                    thread,
                );
                Some(EnqueueThreadInfo::from_thread(thread))
            } else {
                None
            };
            (enqueue_info, fallback_kind)
        };
        if let Some(info) = enqueue_info {
            self.enqueue_thread_in_scheduler_known(tid, info, false, true);
        }
        match fallback_kind {
            Some(WaitKind::CondVar) => {
                if wait_result == timed_out_code() {
                    self.condvar_timed_out.insert(tid);
                } else if wait_result == invalid_handle_code() {
                    self.condvar_invalid_handle.insert(tid);
                } else {
                    self.condvar_timed_out.remove(&tid);
                    self.condvar_invalid_handle.remove(&tid);
                }
            }
            Some(WaitKind::Arbiter) => {
                if wait_result == timed_out_code() {
                    self.arbiter_timed_out.insert(tid);
                } else {
                    self.arbiter_timed_out.remove(&tid);
                }
            }
            _ => {}
        }
    }

    /// Completes a sharded `0x1C`/`0x34` timeout for `(tid, generation)` after
    /// [`SyncTable`] has already removed `tid` from its shard queue and
    /// advanced its `wake_gen` to `wake_gen`.
    pub(crate) fn complete_sharded_timeout_with_gen(
        &mut self,
        tid: ThreadId,
        generation: u64,
        wake_gen: u64,
    ) -> bool {
        let matches = self.threads.get(&tid).is_some_and(|t| {
            !t.is_runnable()
                && !t.terminated
                && t.wait_has_timeout
                && t.wait_generation == generation
        });
        if !matches {
            return false;
        }
        self.wake_sharded_waiter_with_gen(tid, timed_out_code(), wake_gen);
        true
    }

    /// Stores the just-woken `tid`'s wait result in its attached
    /// [`WaitResultSlot`]. The caller has already recorded how the wait ended,
    /// and the thread cannot run before this context's lock is released.
    fn publish_wait_result(&mut self, tid: ThreadId) {
        let Some((slot, kind, generation)) = self.threads.get_mut(&tid).and_then(|t| {
            let kind = std::mem::take(&mut t.wait_kind);
            t.wait_result_slot
                .clone()
                .map(|slot| (slot, kind, t.wait_generation))
        }) else {
            return;
        };
        let completion = match kind {
            WaitKind::Plain => None,
            WaitKind::CondVar => Some((self.take_condvar_result(tid), 0)),
            WaitKind::Arbiter => Some((self.take_arbiter_result(tid), 0)),
            WaitKind::Sync => Some(self.take_sync_result(tid)),
        };
        slot.finish(generation, completion);
    }

    /// Kernel-owned mutex acquire used by the **preemptive** engine
    /// (`ryujinx-cpu`), whose guest programs do not run a userspace CAS fast
    /// path. Returns `true` if acquired immediately, or `false` if `tid` was
    /// enqueued+blocked (the caller parks until [`arbitrate_unlock`] hands it
    /// over). The faithful `handle_svc` path uses `arbitrate_lock_wait`
    /// instead (it consults the guest lock word).
    ///
    /// [`arbitrate_unlock`]: Self::arbitrate_unlock
    pub fn arbitrate_lock(&mut self, address: u64, tid: ThreadId) -> bool {
        let acquired = {
            let lock = self.mutex_locks.entry(address).or_default();
            if lock.owner.is_none() {
                lock.owner = Some(tid);
                true
            } else {
                lock.waiters.push(tid);
                false
            }
        };
        if !acquired {
            if let Some(thread) = self.threads.get_mut(&tid) {
                thread.waiting_mutex = Some(address);
            }
            self.block_thread(tid);
        }
        acquired
    }

    /// Kernel-owned mutex release used by the **preemptive** engine.
    /// Hands the lock to the next FIFO waiter (if any), making it runnable, and
    /// returns the woken thread id so the caller can unpark its host thread. The
    /// faithful `handle_svc` path uses `mutex_unlock` instead.
    pub fn arbitrate_unlock(&mut self, address: u64, _tid: ThreadId) -> Option<ThreadId> {
        let next = {
            let lock = self.mutex_locks.entry(address).or_default();
            if let Some(next) = lock.waiters.pop_front() {
                lock.owner = Some(next);
                Some(next)
            } else {
                lock.owner = None;
                None
            }
        };
        if let Some(next) = next {
            if let Some(thread) = self.threads.get_mut(&next) {
                thread.waiting_mutex = None;
            }
            self.wake_threads(&[next]);
        }
        next
    }

    /// Enqueue `tid` as a waiter on the address-keyed mutex and block
    /// (deschedule) it. The "should I block?" decision -- comparing the guest
    /// lock word against `ownerHandle | HasListenersMask` -- is made by the SVC
    /// handler (which owns guest memory), mirroring C# `ArbitrateLock`. The CPU
    /// runtime then parks the host thread until [`mutex_unlock`] makes `tid`
    /// runnable again.
    ///
    /// [`mutex_unlock`]: Self::mutex_unlock
    fn arbitrate_lock_wait_with_owner(
        &mut self,
        address: u64,
        tid: ThreadId,
        owner_tid: Option<ThreadId>,
    ) {
        let old_pi_owner = {
            let lock = self.mutex_locks.entry(address).or_default();
            let old = lock.pi_owner;
            if owner_tid.is_some() {
                lock.pi_owner = owner_tid;
            }
            lock.waiters.push(tid);
            old
        };
        if let Some(thread) = self.threads.get_mut(&tid) {
            thread.waiting_mutex = Some(address);
        }
        if let Some(owner) = owner_tid {
            if let Some(old) = old_pi_owner {
                if old != owner {
                    if let Some(t) = self.threads.get_mut(&old) {
                        t.held_contended_mutexes.remove(address);
                    }
                }
            }
            if let Some(t) = self.threads.get_mut(&owner) {
                t.held_contended_mutexes.insert(address);
            }
        }
        self.block_thread(tid);
        if let Some(owner) = owner_tid {
            // Fast O(1) guard: priority inheritance can only lower `owner`'s
            // priority value if the newly blocked waiter has strictly higher
            // priority (`waiter.priority < owner.priority`).
            let waiter_prio = self.threads.get(&tid).map_or(usize::MAX, |t| t.priority);
            let owner_prio = self.threads.get(&owner).map_or(0, |t| t.priority);
            if waiter_prio < owner_prio {
                self.update_priority_inheritance(owner, None);
            }
        }
    }

    /// C# `KAddressArbiter.MutexUnlock` / `KThread.RelinquishMutex`: hand the
    /// address-keyed mutex to its highest-priority waiter (if any), making it
    /// runnable, and return the value to write into the guest lock word -- the
    /// new owner's mutex tag, with the has-listeners bit when further waiters
    /// remain, or `0` when the queue is now empty.
    fn mutex_unlock(&mut self, address: u64, current_tid: Option<ThreadId>) -> u32 {
        let (old_pi_owner, next, more_waiters, min_remaining_prio) =
            self.take_highest_priority_waiter(address);
        let Some(next) = next else {
            if let Some(old) = old_pi_owner {
                if self
                    .threads
                    .get(&old)
                    .is_some_and(|t| t.priority != t.base_priority)
                {
                    self.update_priority_inheritance(old, current_tid);
                }
            }
            return 0;
        };
        // C# `KAddressArbiter.MutexUnlock` sets `newOwnerThread.ObjSyncResult = Success`:
        // if `next` was queued by `try_acquire_mutex` after `SignalProcessWideKey`,
        // handing over the mutex completes its condvar wait with `Success`.
        if !self.condvar_timed_out.is_empty() {
            self.condvar_timed_out.remove(&next);
        }
        self.wake_threads(&[next]);
        if let Some(old) = old_pi_owner {
            // C# `KThread.AdjustSchedulingForNewPriority`: when the currently
            // running thread de-boosts its dynamic priority on mutex unlock, it
            // MUST be prepended (`SchedulePrepend`) to its base-priority queue
            // so same-priority siblings on the same core cannot preempt it.
            if self
                .threads
                .get(&old)
                .is_some_and(|t| t.priority != t.base_priority)
            {
                self.update_priority_inheritance(old, current_tid);
            }
        }
        if more_waiters
            && self
                .threads
                .get(&next)
                .is_some_and(|t| min_remaining_prio < t.priority)
        {
            self.update_priority_inheritance(next, current_tid);
        }
        let tag = self.user_mutex_tags.get(&next).copied().unwrap_or(0);
        if more_waiters {
            tag | MUTEX_HAS_LISTENERS_MASK
        } else {
            tag
        }
    }

    /// Remove `tid` from whichever address-keyed mutex waiter queue holds it,
    /// returning whether it was present in O(1) via `KThread::waiting_mutex`.
    /// Mirrors C# `KThread.RemoveMutexWaiter`.
    fn remove_mutex_waiter(&mut self, tid: ThreadId) -> bool {
        let Some(address) = self
            .threads
            .get_mut(&tid)
            .and_then(|t| t.waiting_mutex.take())
        else {
            return false;
        };
        let mut removed = false;
        let mut affected_owner = None;
        let mut remove_from_owner_held = false;
        let mut remove_entry = false;
        if let Some(lock) = self.mutex_locks.get_mut(&address) {
            let before = lock.waiters.len();
            lock.waiters.retain(|&t| t != tid);
            if lock.waiters.len() != before {
                removed = true;
                affected_owner = lock.pi_owner;
                if lock.waiters.is_empty() {
                    lock.pi_owner = None;
                    remove_from_owner_held = true;
                    remove_entry = lock.owner.is_none();
                }
            }
        }
        if remove_entry {
            self.mutex_locks.remove(&address);
        }
        if let Some(owner) = affected_owner {
            if remove_from_owner_held {
                if let Some(t) = self.threads.get_mut(&owner) {
                    t.held_contended_mutexes.remove(address);
                }
            }
            self.update_priority_inheritance(owner, None);
        }
        removed
    }

    /// Remove and return `(old_pi_owner, highest_prio_waiter, more_waiters,
    /// min_remaining_prio)` for `address` in a single map lookup with zero heap
    /// allocations, updating `pi_owner`, `held_contended_mutexes`, and
    /// `waiting_mutex` in place.
    fn take_highest_priority_waiter(
        &mut self,
        address: u64,
    ) -> (Option<ThreadId>, Option<ThreadId>, bool, usize) {
        let Some(lock) = self.mutex_locks.get_mut(&address) else {
            return (None, None, false, usize::MAX);
        };
        let old_pi_owner = lock.pi_owner;
        if lock.waiters.is_empty() {
            if lock.owner.is_none() {
                self.mutex_locks.remove(&address);
            } else {
                lock.pi_owner = None;
            }
            if let Some(old) = old_pi_owner {
                if let Some(t) = self.threads.get_mut(&old) {
                    t.held_contended_mutexes.remove(address);
                }
            }
            return (old_pi_owner, None, false, usize::MAX);
        }
        let best = if lock.waiters.len() == 1 {
            lock.waiters.pop_front().expect("len == 1")
        } else {
            let mut best_idx = 0usize;
            let mut best_prio = self
                .threads
                .get(&lock.waiters.get(0))
                .map_or(usize::MAX, |t| t.priority);
            for (i, &wtid) in lock.waiters.iter().enumerate().skip(1) {
                let p = self.threads.get(&wtid).map_or(usize::MAX, |t| t.priority);
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            lock.waiters.remove(best_idx)
        };
        let more_waiters = !lock.waiters.is_empty();
        let min_remaining_prio = if more_waiters {
            lock.pi_owner = Some(best);
            lock.waiters
                .iter()
                .map(|wtid| self.threads.get(wtid).map_or(usize::MAX, |t| t.priority))
                .min()
                .unwrap_or(usize::MAX)
        } else {
            lock.pi_owner = None;
            if lock.owner.is_none() {
                self.mutex_locks.remove(&address);
            }
            usize::MAX
        };
        if let Some(t) = self.threads.get_mut(&best) {
            t.waiting_mutex = None;
        }
        if let Some(old) = old_pi_owner {
            if !more_waiters || old != best {
                if let Some(t) = self.threads.get_mut(&old) {
                    t.held_contended_mutexes.remove(address);
                }
            }
        }
        if more_waiters {
            if let Some(t) = self.threads.get_mut(&best) {
                t.held_contended_mutexes.insert(address);
            }
        }
        (old_pi_owner, Some(best), more_waiters, min_remaining_prio)
    }

    /// Kernel-side of `svcWaitProcessWideKeyAtomic`: record this thread's mutex
    /// `tag`, release the userspace `mutex` it holds (handing it to the next
    /// arbitrated waiter), register `tid` as a condition-variable waiter on
    /// `cond_var`, and block (deschedule) it. Returns the value the caller stores
    /// into the released mutex's lock word; the caller also writes `1` to the
    /// condvar word and -- on the CPU runtime -- parks the host thread until a
    /// signal makes `tid` runnable. Mirrors the kernel actions of
    /// `KAddressArbiter.WaitProcessWideKeyAtomic` (the guest-memory writes are the
    /// caller's, since the kernel does not own guest memory here).
    pub fn condvar_wait(
        &mut self,
        mutex: u64,
        cond_var: u64,
        tag: u32,
        tid: ThreadId,
        timeout: i64,
    ) -> u32 {
        self.user_mutex_tags.insert(tid, tag);
        let mutex_value = self.release_user_mutex(mutex, Some(tid));
        // Only finite positive timeouts can time out: infinite (`< 0`) and
        // non-blocking zero (`0`) waits never time out and must not insert into
        // `condvar_timed_out` (avoiding both HashSet churn and leaks on `0`).
        if timeout > 0 {
            self.condvar_timed_out.insert(tid);
        }
        // A zero timeout releases the mutex and returns `TimedOut` immediately
        // without blocking or registering `tid` in `_condVarThreads`.
        if timeout != 0 {
            self.condvar_mutex_address.insert(tid, mutex);
            let prio = self.threads.get(&tid).map_or(0, |t| t.priority);
            self.arbiter.wait_condvar(cond_var, tid, prio);
            self.block_thread_for(tid, timeout > 0, WaitKind::CondVar);
        }
        mutex_value
    }

    /// Kernel-side of `svcSignalProcessWideKey`: wake up to `count` waiters on the
    /// condition variable `address` (`count < 0` wakes all), making them runnable.
    /// Returns the woken thread ids -- so the CPU runtime can unpark their host
    /// threads -- and whether the wait list is now empty (the caller then clears
    /// the condvar word). Mirrors the kernel actions of
    /// `KAddressArbiter.SignalProcessWideKey`.
    pub fn condvar_signal(&mut self, address: u64, count: i32) -> (Vec<ThreadId>, bool) {
        let woken = self.arbiter.signal_condvar(address, count);
        // A signalled waiter's result is `Success` -- clear its `TimedOut` default.
        for &tid in &woken {
            self.condvar_timed_out.remove(&tid);
        }
        self.wake_threads(&woken);
        let drained = self.arbiter.condvar_waiter_count(address) == 0;
        (woken, drained)
    }

    /// Kernel-side of `svcSignalProcessWideKey` on the faithful executor path
    /// (C# `KAddressArbiter.SignalProcessWideKey`): wake up to `count` threads
    /// waiting on the condition variable `address` (`count < 0` = all) and, for
    /// each, **re-acquire its mutex** (`try_acquire_mutex`). A condvar wait
    /// released the waiter's mutex, so on wake the kernel must hand it back --
    /// otherwise the woken thread returns NOT owning the lock and the nnSDK's
    /// next lock-word ownership assert (`lockWord & 0x7fffffff == threadTag`)
    /// aborts the application. The condvar word is cleared to `0` only when no
    /// thread is woken (it otherwise stays set until a signal finds it empty),
    /// matching C#'s `if (validThreads == 0) KernelToUser(address, 0)`.
    pub fn signal_process_wide_key<G: GuestContext>(
        &mut self,
        guest: &mut G,
        address: u64,
        count: i32,
    ) {
        self.signal_process_wide_key_with_caller(guest, address, count, None);
    }

    fn signal_process_wide_key_with_caller<G: GuestContext>(
        &mut self,
        guest: &mut G,
        address: u64,
        count: i32,
        current_tid: Option<ThreadId>,
    ) {
        // `signal_condvar_each` removes the waiters in priority order without
        // heap allocation for the common `<= 8` case; `try_acquire_mutex` makes
        // each runnable only once it owns (or is queued to own) its mutex.
        let mut stack_buf = [0 as ThreadId; 8];
        let mut stack_len = 0usize;
        let mut overflow: Vec<ThreadId> = Vec::new();
        self.arbiter.signal_condvar_each(address, count, |tid| {
            if stack_len < stack_buf.len() {
                stack_buf[stack_len] = tid;
                stack_len += 1;
            } else {
                overflow.push(tid);
            }
        });
        if stack_len == 0 {
            guest.atomic_store_u32(address, 0);
            return;
        }
        for &tid in &stack_buf[..stack_len] {
            self.try_acquire_mutex(guest, tid, current_tid);
        }
        for &tid in &overflow {
            self.try_acquire_mutex(guest, tid, current_tid);
        }
    }

    /// C# `KAddressArbiter.TryAcquireMutex`: re-acquire, for a condition-variable
    /// waiter `tid` the kernel just woke, the mutex it released when it began to
    /// wait. Uses a hardware compare-and-swap loop (`Interlocked.CompareExchange`)
    /// so a concurrent userspace fast-path unlock (`LDAXR`/`STLXR` writing `0`)
    /// can never be clobbered by a stale `owner | MUTEX_HAS_LISTENERS_MASK` write.
    fn try_acquire_mutex<G: GuestContext>(
        &mut self,
        guest: &mut G,
        tid: ThreadId,
        current_tid: Option<ThreadId>,
    ) {
        let Some(address) = self.condvar_mutex_address.remove(&tid) else {
            // No recorded mutex (a wait that did not hold one): just resume.
            self.condvar_timed_out.remove(&tid);
            self.wake_threads(&[tid]);
            return;
        };
        let tag = self.user_mutex_tags.get(&tid).copied().unwrap_or(0);
        let process_id = self.threads.get(&tid).map(|t| t.owner_process_id);
        loop {
            let Some(mutex_value) = guest.atomic_load_u32(address) else {
                // Invalid/unmapped address: match C# InvalidMemState resume.
                self.condvar_timed_out.remove(&tid);
                self.wake_threads(&[tid]);
                return;
            };
            let owner_tid = if mutex_value == 0 {
                None
            } else {
                let owner_handle = mutex_value & !MUTEX_HAS_LISTENERS_MASK;
                let resolved = process_id.and_then(|pid| {
                    self.resolve_thread(pid, i32::from_ne_bytes(owner_handle.to_ne_bytes()))
                });
                let Some(owner) = resolved else {
                    // Invalid owner handle in mutex word: match C#
                    // `KAddressArbiter.TryAcquireMutex` by resuming with
                    // `InvalidHandle` without setting `HAS_LISTENERS`.
                    self.condvar_timed_out.remove(&tid);
                    self.condvar_invalid_handle.insert(tid);
                    self.wake_threads(&[tid]);
                    return;
                };
                Some(owner)
            };
            let new_value = if mutex_value == 0 {
                tag
            } else {
                mutex_value | MUTEX_HAS_LISTENERS_MASK
            };
            match guest.atomic_compare_exchange_u32(address, mutex_value, new_value) {
                Some(Ok(_)) => {
                    if let Some(owner) = owner_tid {
                        // Mutex is held: `HAS_LISTENERS` is atomically set on the live
                        // owner tag; keep `tid` parked until `svcArbitrateUnlock`
                        // hands off ownership (or `TimeUp` cancels the wait).
                        let old_pi_owner = {
                            let lock = self.mutex_locks.entry(address).or_default();
                            let old = lock.pi_owner;
                            lock.pi_owner = Some(owner);
                            lock.waiters.push(tid);
                            old
                        };
                        if let Some(t) = self.threads.get_mut(&tid) {
                            t.waiting_mutex = Some(address);
                        }
                        if let Some(old) = old_pi_owner {
                            if old != owner {
                                if let Some(t) = self.threads.get_mut(&old) {
                                    t.held_contended_mutexes.remove(address);
                                }
                            }
                        }
                        if let Some(t) = self.threads.get_mut(&owner) {
                            t.held_contended_mutexes.insert(address);
                        }
                        // Fast O(1) PI guard matching `arbitrate_lock_wait_with_owner`.
                        let waiter_prio = self.threads.get(&tid).map_or(usize::MAX, |t| t.priority);
                        let owner_prio = self.threads.get(&owner).map_or(0, |t| t.priority);
                        if waiter_prio < owner_prio {
                            self.update_priority_inheritance(owner, current_tid);
                        }
                    } else {
                        // Mutex was free: `tid` now owns it and resumes with `Success`.
                        self.condvar_timed_out.remove(&tid);
                        self.wake_threads(&[tid]);
                    }
                    return;
                }
                Some(Err(_)) => {}
                None => {
                    self.condvar_timed_out.remove(&tid);
                    self.wake_threads(&[tid]);
                    return;
                }
            }
        }
    }

    /// Returns `tid`'s current monotonic wait generation (used to tag
    /// `KTimeManager` future invocations so stale timer callbacks cannot time
    /// out a subsequent wait on the same thread).
    #[must_use]
    pub fn current_wait_generation(&self, tid: ThreadId) -> u64 {
        self.threads.get(&tid).map_or(0, |t| t.wait_generation)
    }

    /// Fire a wait timeout for `tid` (the `KTimeManager` worker's `TimeUp`)
    /// only if `tid` is still blocked in the exact finite-timeout wait tagged
    /// with `generation`.
    pub fn condvar_timeout_with_memory_for_generation<G: GuestContext>(
        &mut self,
        _guest: &mut G,
        tid: ThreadId,
        generation: u64,
    ) -> bool {
        self.condvar_timeout_for_generation(tid, generation)
    }

    /// Fire a wait timeout for `tid` only if `tid` is still blocked in the
    /// exact finite-timeout wait tagged with `generation`.
    pub fn condvar_timeout_for_generation(&mut self, tid: ThreadId, generation: u64) -> bool {
        let matches = self.threads.get(&tid).is_some_and(|t| {
            !t.is_runnable()
                && !t.terminated
                && t.wait_has_timeout
                && t.wait_generation == generation
        });
        if !matches {
            return false;
        }
        self.condvar_timeout(tid)
    }

    /// Fire a wait timeout for `tid` (the `KTimeManager` worker's `TimeUp`).
    ///
    /// Matches C# `KThread.TimeUp` + `KAddressArbiter.WaitProcessWideKeyAtomic`:
    /// on timeout the kernel does **not** re-acquire the mutex (Horizon returns
    /// `TimedOut` without holding the mutex so userspace `nn::os` re-locks it
    /// itself; re-acquiring here would cause `nn::os::TimedWaitConditionVariable`
    /// to self-deadlock on its own thread tag).
    pub fn condvar_timeout_with_memory<G: GuestContext>(
        &mut self,
        _guest: &mut G,
        tid: ThreadId,
    ) -> bool {
        self.condvar_timeout(tid)
    }

    /// Fire a wait timeout for `tid` (C# `KThread.TimeUp`). Removes `tid` from
    /// any sleep, condvar, contended-condvar mutex wait, arbiter wait, or sync
    /// wait and wakes it with `TimedOut`. Refuses to wake an infinite wait
    /// (`wait_has_timeout == false`).
    pub fn condvar_timeout(&mut self, tid: ThreadId) -> bool {
        if !self
            .threads
            .get(&tid)
            .is_some_and(|t| !t.is_runnable() && !t.terminated && t.wait_has_timeout)
        {
            return false;
        }
        if self.sleeping_threads.remove(&tid) {
            self.wake_threads(&[tid]);
            return true;
        }
        if self.arbiter.remove_condvar_waiter(tid) {
            self.condvar_mutex_address.remove(&tid);
            self.wake_threads(&[tid]);
            return true;
        }
        if self.condvar_timed_out.contains(&tid) && self.remove_mutex_waiter(tid) {
            self.condvar_mutex_address.remove(&tid);
            self.wake_threads(&[tid]);
            return true;
        }
        if self.arbiter.remove_arbiter_waiter(tid) {
            self.wake_threads(&[tid]);
            return true;
        }
        if self.end_ipc_event_wait(tid) {
            self.wake_threads(&[tid]);
            return true;
        }
        if self
            .sync_waits
            .get(&tid)
            .is_some_and(|wait| wait.signaled_index.is_none())
        {
            self.wake_threads(&[tid]);
            return true;
        }
        false
    }

    /// Take and clear `tid`'s condition-variable wait result for the CPU runtime
    /// to store in the guest result register: `0` (Success) if a signal woke it,
    /// or the `TimedOut` error code if its timeout elapsed first. Mirrors returning
    /// `KThread.ObjSyncResult` from `WaitProcessWideKeyAtomic`.
    pub fn take_condvar_result(&mut self, tid: ThreadId) -> u32 {
        if self.condvar_invalid_handle.remove(&tid) {
            self.condvar_timed_out.remove(&tid);
            u32::from_ne_bytes(
                ryujinx_horizon_common::kernel_result::INVALID_HANDLE
                    .error_code()
                    .to_ne_bytes(),
            )
        } else if self.condvar_timed_out.remove(&tid) {
            u32::from_ne_bytes(
                ryujinx_horizon_common::kernel_result::TIMED_OUT
                    .error_code()
                    .to_ne_bytes(),
            )
        } else {
            0
        }
    }

    /// Kernel-side of `svcWaitForAddress` (C# `KAddressArbiter.WaitForAddress*`):
    /// compare the signed guest word at `address` per `arb_type`, and -- if the
    /// thread must block -- register it as an arbiter waiter (highest-priority
    /// first), mark its default result `TimedOut`, and deschedule it. The CPU
    /// runtime then parks the host thread (arming a `KTimeManager` future
    /// invocation for a finite timeout) until a `svcSignalToAddress` or the
    /// timeout wakes it, and reads the result via [`take_arbiter_result`]. Writes
    /// the SVC result into `X0` for every non-blocking outcome (the value did not
    /// match, `timeout == 0`, or a bad address/type).
    ///
    /// [`take_arbiter_result`]: Self::take_arbiter_result
    fn svc_wait_for_address<G: GuestContext>(
        &mut self,
        guest: &mut G,
        tid: ThreadId,
        address: u64,
        arb_type: u32,
        raw_value: u64,
        timeout: i64,
    ) {
        use ryujinx_horizon_common::kernel_result;
        let kind = match arb_type {
            0 => ArbitrationType::WaitIfLessThan,
            1 => ArbitrationType::DecrementAndWaitIfLessThan,
            2 => ArbitrationType::WaitIfEqual,
            3 => ArbitrationType::WaitIfEqual64,
            _ => {
                guest.write_register(0, result_code_x0(kernel_result::INVALID_ENUM_VALUE));
                return;
            }
        };
        if kind == ArbitrationType::WaitIfEqual64 {
            if address & 0x7 != 0 {
                guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
                return;
            }
        } else if address & 0x3 != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        // Dekker SeqCst entry: announce this waiter BEFORE reading guest memory
        // so a concurrent lock-free `svcSignalToAddress(Signal)` cannot observe
        // bucket == 0 after modifying `*address`.
        let bucket = self.arbiter.begin_arbiter_wait_check(address);
        let condition = if kind == ArbitrationType::WaitIfEqual64 {
            let current = guest.atomic_load_u64(address).unwrap_or(0);
            current == raw_value
        } else {
            let value = raw_value as i32;
            let current = if kind == ArbitrationType::DecrementAndWaitIfLessThan {
                // Horizon OS / Mesosphere `DecrementIfLessThan`: atomically
                // decrement `*address` ONLY when `cur < value`, returning the
                // pre-decrement value. When `cur >= value`, leave `*address`
                // untouched and return `InvalidState`.
                loop {
                    let raw = read_lock_word(guest, address);
                    let cur = i32::from_ne_bytes(raw.to_ne_bytes());
                    if cur >= value {
                        break cur;
                    }
                    let dec = cur.wrapping_sub(1);
                    let next_raw = u32::from_ne_bytes(dec.to_ne_bytes());
                    match guest.atomic_compare_exchange_u32(address, raw, next_raw) {
                        Some(Ok(_)) | None => break cur,
                        Some(Err(_)) => {}
                    }
                }
            } else {
                i32::from_ne_bytes(read_lock_word(guest, address).to_ne_bytes())
            };
            match kind {
                ArbitrationType::WaitIfLessThan | ArbitrationType::DecrementAndWaitIfLessThan => {
                    current < value
                }
                ArbitrationType::WaitIfEqual => current == value,
                ArbitrationType::WaitIfEqual64 => unreachable!(),
            }
        };
        if !condition {
            self.arbiter.cancel_arbiter_wait_check(bucket);
            guest.write_register(0, result_code_x0(kernel_result::INVALID_STATE));
            return;
        }
        if timeout == 0 {
            self.arbiter.cancel_arbiter_wait_check(bucket);
            guest.write_register(0, result_code_x0(kernel_result::TIMED_OUT));
            return;
        }
        let prio = self.threads.get(&tid).map_or(0, |t| t.priority);
        self.arbiter
            .register_arbiter_waiter_precounted(address, tid, prio);
        if timeout > 0 {
            self.arbiter_timed_out.insert(tid);
        }
        self.block_thread_for(tid, timeout > 0, WaitKind::Arbiter);
        // `X0` is finalised by the CPU runtime via `take_arbiter_result` on wake
        // (or set to `0` lock-free when `timeout < 0`, since timeout is impossible).
    }

    /// Kernel-side of `svcSignalToAddress` (C# `KAddressArbiter.Signal*`): wake up
    /// to `count` arbiter waiters on `address` (`count <= 0` per the C# wake rule),
    /// optionally first compare-and-modifying the guest word. Writes the SVC result
    /// into `X0`.
    fn svc_signal_to_address<G: GuestContext>(
        &mut self,
        guest: &mut G,
        address: u64,
        sig_type: u32,
        value: i32,
        count: i32,
    ) {
        use ryujinx_horizon_common::kernel_result;
        if address & 0x3 != 0 {
            guest.write_register(0, result_code_x0(kernel_result::INVALID_ADDRESS));
            return;
        }
        let result = match sig_type {
            // Signal: wake unconditionally.
            0 => {
                self.wake_arbiter_threads(address, count);
                ryujinx_horizon_common::Result::SUCCESS
            }
            // SignalAndIncrementIfEqual: atomic CAS `if *addr == value { *addr += 1; wake }`.
            1 => {
                let expected = u32::from_ne_bytes(value.to_ne_bytes());
                let next = u32::from_ne_bytes(value.wrapping_add(1).to_ne_bytes());
                if matches!(
                    guest.atomic_compare_exchange_u32(address, expected, next),
                    Some(Ok(_))
                ) {
                    self.wake_arbiter_threads(address, count);
                    ryujinx_horizon_common::Result::SUCCESS
                } else {
                    kernel_result::INVALID_STATE
                }
            }
            // SignalAndModifyIfEqual: the addend depends on the waiter count vs the
            // signal count -- decrement when waiters will be drained, increment when
            // there are none (C# `SignalAndModifyIfEqual`).
            2 => {
                let waiting =
                    i32::try_from(self.arbiter.arbiter_waiter_count(address)).unwrap_or(i32::MAX);
                let addend = if waiting > 0 {
                    if count <= 0 {
                        -2
                    } else if waiting <= count {
                        -1
                    } else {
                        0
                    }
                } else {
                    1
                };
                let expected = u32::from_ne_bytes(value.to_ne_bytes());
                let next = u32::from_ne_bytes(value.wrapping_add(addend).to_ne_bytes());
                if matches!(
                    guest.atomic_compare_exchange_u32(address, expected, next),
                    Some(Ok(_))
                ) {
                    self.wake_arbiter_threads(address, count);
                    ryujinx_horizon_common::Result::SUCCESS
                } else {
                    kernel_result::INVALID_STATE
                }
            }
            _ => kernel_result::INVALID_ENUM_VALUE,
        };
        guest.write_register(0, result_code_x0(result));
    }

    /// Wake up to `count` address-arbiter waiters on `address` (`count < 0` = all),
    /// clearing each woken thread's `TimedOut` default (its result becomes
    /// `Success`) and making it runnable.
    fn wake_arbiter_threads(&mut self, address: u64, count: i32) {
        let mut stack_buf = [0 as ThreadId; 8];
        let mut stack_len = 0usize;
        let mut overflow: Vec<ThreadId> = Vec::new();
        self.arbiter.signal_each(address, count, |tid| {
            if stack_len < stack_buf.len() {
                stack_buf[stack_len] = tid;
                stack_len += 1;
            } else {
                overflow.push(tid);
            }
        });
        if stack_len == 0 {
            return;
        }
        if !self.arbiter_timed_out.is_empty() {
            for &tid in &stack_buf[..stack_len] {
                self.arbiter_timed_out.remove(&tid);
            }
            for &tid in &overflow {
                self.arbiter_timed_out.remove(&tid);
            }
        }
        self.wake_threads(&stack_buf[..stack_len]);
        if !overflow.is_empty() {
            self.wake_threads(&overflow);
        }
    }

    /// Take and clear `tid`'s `svcWaitForAddress` result for the CPU runtime to
    /// store in `X0`: `0` (Success) if a `svcSignalToAddress` woke it, or the
    /// `TimedOut` error code if its timeout elapsed first.
    pub fn take_arbiter_result(&mut self, tid: ThreadId) -> u32 {
        if self.arbiter_timed_out.remove(&tid) {
            u32::from_ne_bytes(
                ryujinx_horizon_common::kernel_result::TIMED_OUT
                    .error_code()
                    .to_ne_bytes(),
            )
        } else {
            0
        }
    }

    /// Release the userspace mutex held by the thread parking on a condition
    /// variable and return the value to store into its lock word -- the
    /// condition-variable wait's mutex handoff, identical to an
    /// `svcArbitrateUnlock` ([`mutex_unlock`]). Mirrors the `MutexUnlock` call in
    /// `KAddressArbiter.WaitProcessWideKeyAtomic`.
    ///
    /// [`mutex_unlock`]: Self::mutex_unlock
    fn release_user_mutex(&mut self, address: u64, current_tid: Option<ThreadId>) -> u32 {
        self.mutex_unlock(address, current_tid)
    }

    fn block_thread(&mut self, tid: ThreadId) {
        self.block_thread_timed(tid, false);
    }

    fn block_thread_timed(&mut self, tid: ThreadId, has_timeout: bool) {
        self.block_thread_for(tid, has_timeout, WaitKind::Plain);
    }

    /// Deschedules `tid` until its wait of the given `kind` ends.
    fn block_thread_for(&mut self, tid: ThreadId, has_timeout: bool, kind: WaitKind) {
        let generation = self.sync_table.advance_wake_gen(tid);
        self.block_thread_for_gen(tid, has_timeout, kind, generation);
    }

    /// Deschedules `tid` for a sharded wait tagged with monotonic `generation`
    /// only if no concurrent sharded wake or timeout has already advanced
    /// `sync_table.current_wake_gen(tid)` past `generation` after the shard
    /// lock was released. Returns `true` iff `tid` was blocked.
    pub(crate) fn block_sharded_waiter_for_gen(
        &mut self,
        tid: ThreadId,
        has_timeout: bool,
        kind: WaitKind,
        generation: u64,
    ) -> bool {
        if self.sync_table.current_wake_gen(tid) != generation {
            return false;
        }
        self.block_thread_for_gen(tid, has_timeout, kind, generation);
        true
    }

    /// Deschedules `tid` for a wait already tagged with monotonic `generation`.
    pub(crate) fn block_thread_for_gen(
        &mut self,
        tid: ThreadId,
        has_timeout: bool,
        kind: WaitKind,
        generation: u64,
    ) {
        let info = {
            let Some(thread) = self.threads.get_mut(&tid) else {
                return;
            };
            let was_runnable = thread.is_runnable();
            let high = thread.sched_state.high();
            thread.sched_state = ThreadSchedState::from_bits(high | ThreadSchedState::PAUSED.low());
            thread.wait_generation = generation;
            thread.wait_has_timeout = has_timeout;
            thread.wait_kind = kind;
            if kind != WaitKind::Plain || has_timeout {
                if let Some(slot) = &thread.wait_result_slot {
                    slot.begin(thread.wait_generation);
                }
            }
            was_runnable.then_some((
                thread.priority,
                thread.active_core,
                thread.active_core_valid,
                thread.affinity_mask,
            ))
        };
        if let Some((prio, core, valid, mask)) = info {
            self.dequeue_thread_from_scheduler(tid, prio, core, valid, mask);
        }
    }

    fn terminate_thread(&mut self, tid: ThreadId) {
        if let Some(owner_pid) = self
            .threads
            .get(&tid)
            .and_then(|t| t.is_pinned.then_some(t.owner_process_id))
        {
            self.unpin_thread(owner_pid, tid);
        }
        let mut dec_low_prio = false;
        let info = self.threads.get_mut(&tid).and_then(|thread| {
            if !thread.terminated && thread.priority < 2 {
                dec_low_prio = true;
            }
            let was_runnable = thread.is_runnable();
            thread.terminated = true;
            thread.sched_state = ThreadSchedState::TERMINATION_PENDING;
            was_runnable.then_some((
                thread.priority,
                thread.active_core,
                thread.active_core_valid,
                thread.affinity_mask,
            ))
        });
        if dec_low_prio {
            self.low_prio_thread_count = self.low_prio_thread_count.saturating_sub(1);
        }
        if let Some((prio, core, valid, mask)) = info {
            self.dequeue_thread_from_scheduler(tid, prio, core, valid, mask);
        }
        self.end_ipc_event_wait(tid);
        self.remove_mutex_waiter(tid);
        self.arbiter.remove_arbiter_waiter(tid);
        self.arbiter.remove_condvar_waiter(tid);
        // A dead waiter left on an event would keep waking the coordinator.
        let _ = self.take_sync_result(tid);
        // A thread is a waitable object signalled by its termination (C#
        // `KThread.ExitImpl` sets `_hasExited` and calls `Signal()`): complete
        // any `svcWaitSynchronization` joins parked on it and wake the joiners.
        let joiners: Vec<ThreadId> = self
            .sync_waits
            .iter()
            .filter(|(_, wait)| wait.targets.as_slice().contains(&WaitTarget::Thread(tid)))
            .map(|(joiner, _)| *joiner)
            .collect();
        for joiner in &joiners {
            self.complete_sync_wait(*joiner, WaitTarget::Thread(tid));
        }
        self.wake_threads(&joiners);
        self.reap_exited_thread(tid);
    }

    /// Forgets an exited thread once nothing can name it any more: its last
    /// handle is closed and its host thread, if any, has detached. Whichever of
    /// the two happens last reaps it, so a long session's thread table stays as
    /// small as its live thread count. The main thread identifies its process
    /// and is kept. Thread ids are never reused.
    fn reap_exited_thread(&mut self, tid: ThreadId) {
        if self.thread_handle_refs.contains_key(&tid) {
            return;
        }
        let Some(pid) = self
            .threads
            .get(&tid)
            .filter(|t| t.terminated && t.host_data.is_none())
            .map(|t| t.owner_process_id)
        else {
            return;
        };
        if let Some(process) = self.processes.get_mut(&pid) {
            if process.main_thread_id == Some(tid) {
                return;
            }
            process.remove_thread(tid);
        }
        self.threads.remove(tid);
        self.user_mutex_tags.remove(&tid);
        self.condvar_mutex_address.remove(&tid);
        self.condvar_timed_out.remove(&tid);
        self.condvar_invalid_handle.remove(&tid);
        self.arbiter_timed_out.remove(&tid);
        self.sleeping_threads.remove(&tid);
    }

    fn exit_process(&mut self, pid: u64) {
        let thread_ids = self
            .processes
            .get(&pid)
            .map(|p| p.thread_ids.clone())
            .unwrap_or_default();
        for tid in thread_ids {
            self.terminate_thread(tid);
        }
        if let Some(process) = self.processes.get_mut(&pid) {
            process.state = ProcessState::Exited;
        }
    }
}

/// Adapter translating 32-bit `AArch32` register layout into the canonical
/// 64-bit register view shared by [`KernelContext::handle_svc_32`] and
/// [`ProcessMemoryHandle::handle_memory_svc_32`].
struct A32SvcAdapter<'a, G: GuestContext> {
    inner: &'a mut G,
    regs: [u64; 8],
}

impl<G: GuestContext> GuestContext for A32SvcAdapter<'_, G> {
    fn read_register(&self, index: usize) -> u64 {
        self.regs.get(index).copied().unwrap_or(0)
    }
    fn write_register(&mut self, index: usize, value: u64) {
        if let Some(slot) = self.regs.get_mut(index) {
            *slot = value;
        }
    }
    fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
        self.inner.read_memory(address, len)
    }
    fn write_memory(&mut self, address: u64, data: &[u8]) {
        self.inner.write_memory(address, data);
    }
    fn read_memory_into(&self, address: u64, buf: &mut [u8]) {
        self.inner.read_memory_into(address, buf);
    }
    fn atomic_load_u32(&self, address: u64) -> Option<u32> {
        self.inner.atomic_load_u32(address)
    }
    fn atomic_load_u64(&self, address: u64) -> Option<u64> {
        self.inner.atomic_load_u64(address)
    }
    fn atomic_load_u32_seqcst(&self, address: u64) -> Option<u32> {
        self.inner.atomic_load_u32_seqcst(address)
    }
    fn atomic_load_u64_seqcst(&self, address: u64) -> Option<u64> {
        self.inner.atomic_load_u64_seqcst(address)
    }
    fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
        self.inner.atomic_store_u32(address, value)
    }
    fn atomic_compare_exchange_u32(
        &mut self,
        address: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        self.inner
            .atomic_compare_exchange_u32(address, current, new)
    }
}

/// Unpack `AArch32` SVC input registers (`R0..R7`, combining split 64-bit pairs
/// and `out`-param `R0` reuse) into the canonical 64-bit register view expected
/// by [`KernelContext::handle_svc`]. Mirrors C# `SyscallGenerator.RegisterAllocatorA32`.
fn unpack_a32_svc_regs(number: u32, guest: &impl GuestContext) -> [u64; 8] {
    let r = |idx: usize| guest.read_register(idx) & 0xFFFF_FFFF;
    let pair = |lo: usize, hi: usize| r(lo) | (r(hi) << 32);

    let mut regs = [r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7)];
    match number {
        // CreateThread(out handle, entry, arg, stack, priority, coreId):
        // out skips R0; entry=R1, arg=R2, stack=R3, priority=R0 (reused), core=R4.
        svc::CREATE_THREAD => {
            regs[1] = r(1);
            regs[2] = r(2);
            regs[3] = r(3);
            regs[4] = r(0);
            regs[5] = r(4);
        }
        svc::SLEEP_THREAD => {
            regs[0] = pair(0, 1);
        }
        svc::SET_THREAD_CORE_MASK => {
            regs[0] = r(0);
            regs[1] = r(1);
            regs[2] = pair(2, 3);
        }
        // WaitSynchronization(out index, ptr, count, i64 timeout) and
        // GetInfo(out u64 value, u32 id, i32 handle, u64 subId):
        // out skips R0; arg1=R1, arg2=R2, arg3=(R0, R3).
        svc::WAIT_SYNCHRONIZATION | svc::GET_INFO => {
            regs[1] = r(1);
            regs[2] = r(2);
            regs[3] = pair(0, 3);
        }
        // WaitProcessWideKeyAtomic / WaitForAddress: timeout=(R3, R4).
        svc::WAIT_PROCESS_WIDE_KEY_ATOMIC | svc::WAIT_FOR_ADDRESS => {
            regs[0] = r(0);
            regs[1] = r(1);
            regs[2] = r(2);
            regs[3] = pair(3, 4);
        }
        // ControlCodeMemory(handle, op, u64 address, u64 size, u32 perm):
        // R0=handle, R1=op, (R2,R3)=address, (R4,R5)=size, R6=perm.
        svc::CONTROL_CODE_MEMORY => {
            regs[0] = r(0);
            regs[1] = r(1);
            regs[2] = pair(2, 3);
            regs[3] = pair(4, 5);
            regs[4] = r(6);
        }
        // SetProcessMemoryPermission(proc, u64 addr, u64 size, u32 perm):
        // RegisterAllocatorA32: proc=R0, addr=(R2,R3), size=(R1,R4), perm=R5.
        svc::SET_PROCESS_MEMORY_PERMISSION => {
            regs[0] = r(0);
            regs[1] = pair(2, 3);
            regs[2] = pair(1, 4);
            regs[3] = r(5);
        }
        // MapProcessCodeMemory / UnmapProcessCodeMemory(proc, u64 dst, u64 src, u64 size):
        // RegisterAllocatorA32: proc=R0, dst=(R2,R3), src=(R1,R4), size=(R5,R6).
        svc::MAP_PROCESS_CODE_MEMORY | svc::UNMAP_PROCESS_CODE_MEMORY => {
            regs[0] = r(0);
            regs[1] = pair(2, 3);
            regs[2] = pair(1, 4);
            regs[3] = pair(5, 6);
        }
        _ => {}
    }
    regs
}

/// Pack canonical 64-bit SVC output registers back into `AArch32` (`R0..R3`),
/// splitting 64-bit outputs across `(lo, hi)` pairs and zeroing unused `R0..R3`.
fn pack_a32_svc_regs(number: u32, out: &[u64; 8], guest: &mut impl GuestContext) {
    match number {
        svc::GET_SYSTEM_TICK => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, out[0] >> 32);
            guest.write_register(2, 0);
            guest.write_register(3, 0);
        }
        svc::GET_PROCESS_ID
        | svc::GET_THREAD_ID
        | svc::GET_INFO
        | svc::GET_RESOURCE_LIMIT_LIMIT_VALUE
        | svc::GET_RESOURCE_LIMIT_CURRENT_VALUE
        | svc::GET_RESOURCE_LIMIT_PEAK_VALUE => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, out[1] & 0xFFFF_FFFF);
            guest.write_register(2, out[1] >> 32);
            guest.write_register(3, 0);
        }
        svc::GET_THREAD_CORE_MASK => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, out[1] & 0xFFFF_FFFF);
            guest.write_register(2, out[2] & 0xFFFF_FFFF);
            guest.write_register(3, out[2] >> 32);
        }
        svc::CREATE_SESSION | svc::CREATE_EVENT => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, out[1] & 0xFFFF_FFFF);
            guest.write_register(2, out[2] & 0xFFFF_FFFF);
            guest.write_register(3, 0);
        }
        svc::SET_HEAP_SIZE
        | svc::QUERY_MEMORY
        | svc::CREATE_THREAD
        | svc::GET_THREAD_PRIORITY
        | svc::WAIT_SYNCHRONIZATION
        | svc::CREATE_TRANSFER_MEMORY
        | svc::CREATE_SHARED_MEMORY
        | svc::CREATE_CODE_MEMORY => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, out[1] & 0xFFFF_FFFF);
            guest.write_register(2, 0);
            guest.write_register(3, 0);
        }
        svc::SLEEP_THREAD => {
            guest.write_register(0, 0);
            guest.write_register(1, 0);
            guest.write_register(2, 0);
            guest.write_register(3, 0);
        }
        svc::EXIT_PROCESS | svc::EXIT_THREAD | svc::BREAK => {}
        _ => {
            guest.write_register(0, out[0] & 0xFFFF_FFFF);
            guest.write_register(1, 0);
            guest.write_register(2, 0);
            guest.write_register(3, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GuestContext, KernelContext, MUTEX_HAS_LISTENERS_MASK, SELF_PROCESS_HANDLE,
        SELF_THREAD_HANDLE, SvcError, cancelled_code, info, invalid_handle_code, read_lock_word,
        result_code_x0, svc, timed_out_code,
    };
    use crate::memory::{KMemoryPermission, MemoryState};
    use crate::process::{KObjectId, KProcessCapabilities, ProcessState};

    struct MockGuest {
        registers: [u64; 8],
        memory: Vec<u8>,
        memory_base: u64,
    }

    impl MockGuest {
        fn new() -> Self {
            Self {
                registers: [0; 8],
                memory: vec![0; 0x1000],
                memory_base: 0x1000,
            }
        }
    }

    impl GuestContext for MockGuest {
        fn read_register(&self, index: usize) -> u64 {
            self.registers[index]
        }
        fn write_register(&mut self, index: usize, value: u64) {
            self.registers[index] = value;
        }
        fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
            let start = (address - self.memory_base) as usize;
            self.memory[start..start + len].to_vec()
        }
        fn write_memory(&mut self, address: u64, data: &[u8]) {
            let start = (address - self.memory_base) as usize;
            self.memory[start..start + data.len()].copy_from_slice(data);
        }
    }

    fn all_svcs() -> KProcessCapabilities {
        KProcessCapabilities {
            svc_access_mask: [0xff; super::super::constants::SUPERVISOR_CALL_COUNT / 8],
            ..KProcessCapabilities::default()
        }
    }

    fn kernel_with_thread() -> (KernelContext, u64, u32) {
        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(0x0100_0000_0000_8000, "App", all_svcs())
            .unwrap();
        let tid = kernel.create_thread(pid, "main", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(tid);
        (kernel, pid, tid)
    }

    #[test]
    fn get_thread_id_reports_the_handles_thread_not_the_caller() {
        // C# `Syscall.GetThreadId` resolves the HANDLE argument; a creator asking
        // for a new thread's id must get THAT thread's unique id. (Z-A keys its
        // per-thread object registry on this: the old caller-id stub aliased all
        // Havok pool workers to one object and deadlocked the pool handshake.)
        let (mut kernel, pid, main_tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        let worker = kernel.create_thread(pid, "worker", 0x8000_1000, 0, 0x9100_0000, 44, 0);
        let handle = kernel
            .generate_thread_handle(pid, worker)
            .expect("worker handle");

        // Asked from MAIN with the worker's handle: the worker's id, not main's.
        guest.write_register(1, handle as u64);
        kernel
            .handle_svc(svc::GET_THREAD_ID, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(guest.read_register(1), u64::from(worker));
        assert_ne!(guest.read_register(1), u64::from(main_tid));

        // The pseudo-handle names the calling thread.
        guest.write_register(1, SELF_THREAD_HANDLE as u64);
        kernel
            .handle_svc(svc::GET_THREAD_ID, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(1), u64::from(main_tid));

        // An unknown handle is a guest-visible InvalidHandle with uid 0 (C#:
        // `threadUid = 0; return KernelResult.InvalidHandle`).
        guest.write_register(1, 0xBAD0_0001);
        kernel
            .handle_svc(svc::GET_THREAD_ID, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), u64::from(invalid_handle_code()));
        assert_eq!(guest.read_register(1), 0);
    }

    #[test]
    fn get_process_id_resolves_process_and_thread_handles() {
        // C# `Syscall.GetProcessId`: a thread handle reports its owner process;
        // an unknown handle is InvalidHandle.
        let (mut kernel, pid, main_tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        let worker = kernel.create_thread(pid, "worker", 0x8000_1000, 0, 0x9100_0000, 44, 0);
        let handle = kernel
            .generate_thread_handle(pid, worker)
            .expect("worker handle");

        guest.write_register(1, handle as u64);
        kernel
            .handle_svc(svc::GET_PROCESS_ID, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(guest.read_register(1), pid);

        guest.write_register(1, 0xBAD0_0001);
        kernel
            .handle_svc(svc::GET_PROCESS_ID, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), u64::from(invalid_handle_code()));
        assert_eq!(guest.read_register(1), 0);
    }

    #[test]
    fn reset_signal_returns_invalid_state_when_event_unsignaled() {
        // C# `KReadableEvent.ClearIfSignaled`: `svcResetSignal` succeeds once
        // for a signalled event (clearing it) and returns `InvalidState`
        // (0xFA01) when unsignalled, whereas `svcClearEvent` always succeeds.
        let (mut kernel, _pid, main_tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        let writable = guest.read_register(1);
        let readable = guest.read_register(2);

        // Initially unsignalled -> ResetSignal returns InvalidState.
        guest.write_register(0, readable);
        kernel
            .handle_svc(svc::RESET_SIGNAL, &mut guest, main_tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_STATE)
        );

        // Signal -> first ResetSignal succeeds and clears; second returns InvalidState.
        guest.write_register(0, writable);
        kernel
            .handle_svc(svc::SIGNAL_EVENT, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        guest.write_register(0, readable);
        kernel
            .handle_svc(svc::RESET_SIGNAL, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        guest.write_register(0, readable);
        kernel
            .handle_svc(svc::RESET_SIGNAL, &mut guest, main_tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_STATE)
        );

        // ClearEvent always succeeds even when unsignalled.
        guest.write_register(0, readable);
        kernel
            .handle_svc(svc::CLEAR_EVENT, &mut guest, main_tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
    }

    #[test]
    fn cancel_synchronization_wakes_a_parked_wait_with_cancelled() {
        // C# `KThread.CancelSynchronization`: a parked `svcWaitSynchronization`
        // wakes with `Cancelled` and its result reports no signalled handle.
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        let waiter = kernel.create_thread(pid, "waiter", 0x8000_1000, 0, 0x9100_0000, 44, 0);
        kernel.start_thread(waiter);
        let waiter_handle = kernel
            .generate_thread_handle(pid, waiter)
            .expect("waiter handle");

        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let read_handle = guest.read_register(2) as i32;
        guest.memory[..4].copy_from_slice(&read_handle.to_le_bytes());
        guest.write_register(1, 0x1000); // handles ptr
        guest.write_register(2, 1); // count
        guest.write_register(3, u64::MAX); // infinite timeout
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, waiter)
            .unwrap();
        assert!(
            !kernel.threads.get(&waiter).unwrap().is_runnable(),
            "waiter parked"
        );

        guest.write_register(0, waiter_handle as u64);
        kernel
            .handle_svc(svc::CANCEL_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert!(
            kernel.threads.get(&waiter).unwrap().is_runnable(),
            "waiter woken"
        );
        assert_eq!(kernel.take_sync_result(waiter), (cancelled_code(), 0));
    }

    #[test]
    fn cancel_synchronization_arms_the_next_wait() {
        // C#: cancelling a thread that is not waiting sets `SyncCancelled`; its
        // next cancellable wait returns `Cancelled` without parking, and the
        // flag is consumed.
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        guest.write_register(0, SELF_THREAD_HANDLE as u64);
        kernel
            .handle_svc(svc::CANCEL_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let read_handle = guest.read_register(2) as i32;
        guest.memory[..4].copy_from_slice(&read_handle.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), u64::from(cancelled_code()));
        assert!(
            kernel.threads.get(&tid).unwrap().is_runnable(),
            "cancelled without parking"
        );

        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert!(
            !kernel.threads.get(&tid).unwrap().is_runnable(),
            "flag consumed; parks now"
        );
    }

    #[test]
    fn get_info_reports_the_process_address_space_layout() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        // Snapshot the expected layout values before the mutable SVC call.
        let (alias_start, alias_size, heap_start, stack_start) = {
            let l = kernel.process(pid).unwrap().page_table.layout();
            (
                l.alias_region_start,
                l.alias_region_end - l.alias_region_start,
                l.heap_region_start,
                l.stack_region_start,
            )
        };
        assert!(
            alias_start != 0 && alias_size != 0,
            "default layout has a real alias region"
        );

        let mut guest = MockGuest::new();
        let query = |kernel: &mut KernelContext, guest: &mut MockGuest, id: u64| -> u64 {
            guest.write_register(1, id);
            kernel.handle_svc(svc::GET_INFO, guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0, "GetInfo {id} succeeds");
            guest.read_register(1)
        };

        assert_eq!(
            query(&mut kernel, &mut guest, super::info::ALIAS_REGION_ADDRESS),
            alias_start
        );
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::ALIAS_REGION_SIZE),
            alias_size
        );
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::HEAP_REGION_ADDRESS),
            heap_start
        );
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::STACK_REGION_ADDRESS),
            stack_start
        );
        // ProgramId still reports the title id; an unmodelled id reports zero.
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::PROGRAM_ID),
            0x0100_0000_0000_8000
        );
        assert_eq!(query(&mut kernel, &mut guest, 9 /* ResourceLimit */), 0);
    }

    /// `svcGetInfo(UserExceptionContextAddress)` reports the address the loader
    /// recorded (C# `KProcess.UserExceptionContextAddress`). The guest crt0 reads
    /// it and writes its exception context there; a fall-through `0` made a real
    /// retail game (Pokémon Let's Go) SIGSEGV writing to a near-null page during
    /// init, before it opened a single service.
    #[test]
    fn get_info_reports_the_user_exception_context_address() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let query = |kernel: &mut KernelContext, guest: &mut MockGuest, id: u64| -> u64 {
            guest.write_register(1, id);
            kernel.handle_svc(svc::GET_INFO, guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0, "GetInfo {id} succeeds");
            guest.read_register(1)
        };

        // Unset: reports 0 (a bare process the loader never wired one for).
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::USER_EXCEPTION_CONTEXT_ADDRESS
            ),
            0
        );

        // Once the loader records the mapped TLS-region page, GetInfo returns it.
        kernel.set_process_user_exception_context_address(pid, 0x8000_2000);
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::USER_EXCEPTION_CONTEXT_ADDRESS
            ),
            0x8000_2000
        );
    }

    /// `svcGetInfo` reports the process's system-resource (personal-mm-heap) size,
    /// and carves it out of `TotalNonSystemMemorySize` -- a retail game's memory
    /// init reads `SystemResourceSizeTotal` and aborts if it is wrong.
    #[test]
    fn get_info_reports_the_system_resource_size() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let query = |kernel: &mut KernelContext, guest: &mut MockGuest, id: u64| -> u64 {
            guest.write_register(1, id);
            kernel.handle_svc(svc::GET_INFO, guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0);
            guest.read_register(1)
        };

        // Defaults to zero (a process that declares no system resource).
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::SYSTEM_RESOURCE_SIZE_TOTAL
            ),
            0
        );
        let total = query(
            &mut kernel,
            &mut guest,
            super::info::TOTAL_NON_SYSTEM_MEMORY_SIZE,
        );

        // After the loader sets it, GetInfo reports it and the non-system total
        // shrinks by exactly that amount.
        kernel.set_process_system_resource_size(pid, 0x20_0000);
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::SYSTEM_RESOURCE_SIZE_TOTAL
            ),
            0x20_0000,
        );
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::TOTAL_NON_SYSTEM_MEMORY_SIZE
            ),
            total - 0x20_0000,
        );
        // SystemResourceSizeUsed (17) is not modelled -> zero.
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::SYSTEM_RESOURCE_SIZE_USED
            ),
            0
        );

        // UsedMemorySize is image + main-thread stack + heap (C# GetMemoryUsage).
        // Before the loader records the image/stack it is just the heap (0 here);
        // after, it includes them -- a game queries it during memory init.
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::USED_MEMORY_SIZE),
            0
        );
        kernel.set_process_image_and_stack_size(pid, 0x0100_0000);
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::USED_MEMORY_SIZE),
            0x0100_0000
        );
        assert_eq!(
            query(
                &mut kernel,
                &mut guest,
                super::info::USED_NON_SYSTEM_MEMORY_SIZE
            ),
            0x0100_0000,
        );
    }

    #[test]
    fn get_info_reports_application_flag_and_svc_permission() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let query = |kernel: &mut KernelContext, guest: &mut MockGuest, id: u64, sub: u64| -> u64 {
            guest.write_register(1, id);
            guest.write_register(3, sub);
            kernel.handle_svc(svc::GET_INFO, guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0);
            guest.read_register(1)
        };

        // IsApplication defaults to 0 and reads back 1 once the loader marks the
        // process as the application (C# KProcess.IsApplication).
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::IS_APPLICATION, 0),
            0
        );
        kernel.set_process_is_application(pid, true);
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::IS_APPLICATION, 1),
            1
        );

        // IsSvcPermitted consults the process SVC capability bitmap for `subId`
        // (SynchronizePreemptionState, 0x36); this process grants every SVC.
        assert_eq!(
            query(&mut kernel, &mut guest, super::info::IS_SVC_PERMITTED, 0x36),
            1
        );
    }

    #[test]
    fn boot_thread_outputs_and_exits() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        assert_eq!(kernel.scheduler.current(0), None);
        assert_eq!(kernel.scheduler.select(0), Some(tid));

        let mut guest = MockGuest::new();
        let msg = b"Hello from guest";
        guest.memory[..msg.len()].copy_from_slice(msg);
        guest.write_register(0, 0x1000);
        guest.write_register(1, msg.len() as u64);
        kernel
            .handle_svc(svc::OUTPUT_DEBUG_STRING, &mut guest, tid)
            .unwrap();
        kernel
            .handle_svc(svc::EXIT_PROCESS, &mut guest, tid)
            .unwrap();

        assert_eq!(kernel.debug_output, vec!["Hello from guest".to_owned()]);
        assert_eq!(kernel.process(pid).unwrap().state, ProcessState::Exited);
        assert_eq!(kernel.scheduler.select(0), None);
    }

    #[test]
    fn create_and_start_thread_via_svc() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        guest.write_register(1, 0x8010_0000); // entry
        guest.write_register(4, 40); // priority
        guest.write_register(5, 1); // core
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .unwrap();
        let handle = guest.read_register(1) as i32;
        assert_ne!(handle, 0);

        // The new thread isn't runnable until started.
        assert_eq!(kernel.scheduler.select(1), None);
        guest.write_register(0, handle as u64);
        kernel
            .handle_svc(svc::START_THREAD, &mut guest, tid)
            .unwrap();
        assert!(kernel.scheduler.select(1).is_some());
    }

    #[test]
    fn event_wait_then_signal_wakes_thread() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        // Create an event; X1 = write handle, X2 = read handle.
        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let write_handle = guest.read_register(1) as i32;
        let read_handle = guest.read_register(2) as i32;

        // Wait on the (unsignalled) read handle: the thread blocks.
        guest.memory[..4].copy_from_slice(&read_handle.to_le_bytes());
        guest.write_register(1, 0x1000); // handles ptr
        guest.write_register(2, 1); // count
        guest.write_register(3, u64::MAX); // infinite timeout (0 would poll)
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        // The waiting thread was descheduled.
        assert_eq!(kernel.scheduler.select(0), None);

        // Signalling the event wakes it.
        guest.write_register(0, write_handle as u64);
        kernel
            .handle_svc(svc::SIGNAL_EVENT, &mut guest, tid)
            .unwrap();
        assert_eq!(kernel.scheduler.select(0), Some(tid));

        // The completed wait reports `Success` and the signalled handle's index.
        assert_eq!(kernel.take_sync_result(tid), (0, 0));
    }

    /// `svcWaitSynchronization` on a thread handle is a join: the wait parks
    /// until the target exits (C# `KThread.IsSignaled()` = `_hasExited`), then
    /// completes with `Success` and the handle's index.
    #[test]
    fn wait_synchronization_on_a_thread_handle_joins_its_exit() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let worker = kernel.create_thread(pid, "worker", 0x8000_0000, 0, 0x9800_0000, 44, 0);
        kernel.start_thread(worker);
        let worker_handle = kernel.generate_thread_handle(pid, worker).unwrap();

        let mut guest = MockGuest::new();
        guest.memory[..4].copy_from_slice(&worker_handle.to_le_bytes());
        guest.write_register(1, 0x1000); // handles ptr
        guest.write_register(2, 1); // count
        guest.write_register(3, u64::MAX); // infinite timeout
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert!(!kernel.thread(tid).unwrap().is_runnable(), "joiner parked");

        // The worker exits: the joiner wakes with `Success` at index 0.
        kernel
            .handle_svc(svc::EXIT_THREAD, &mut guest, worker)
            .unwrap();
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "joiner woken by the exit"
        );
        assert_eq!(kernel.take_sync_result(tid), (0, 0));
    }

    /// A wait on an already-exited thread returns immediately (a terminated
    /// thread stays signalled, like C#'s permanent `_hasExited`).
    #[test]
    fn wait_synchronization_on_an_exited_thread_returns_immediately() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let worker = kernel.create_thread(pid, "worker", 0x8000_0000, 0, 0x9800_0000, 44, 0);
        kernel.start_thread(worker);
        let worker_handle = kernel.generate_thread_handle(pid, worker).unwrap();

        let mut guest = MockGuest::new();
        kernel
            .handle_svc(svc::EXIT_THREAD, &mut guest, worker)
            .unwrap();

        guest.memory[..4].copy_from_slice(&worker_handle.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0, "Success without parking");
        assert_eq!(guest.read_register(1), 0, "signalled handle index");
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "the waiter never parked"
        );
    }

    /// Creates a thread through `svcCreateThread`, returning its handle and id.
    fn svc_spawn_thread(
        kernel: &mut KernelContext,
        guest: &mut MockGuest,
        pid: u64,
        tid: u32,
    ) -> (i32, u32) {
        guest.write_register(1, 0x8000_0000); // entry
        guest.write_register(2, 0); // argument
        guest.write_register(3, 0x9800_0000); // stack top
        guest.write_register(4, 44); // priority
        guest.write_register(5, 0); // core
        kernel.handle_svc(svc::CREATE_THREAD, guest, tid).unwrap();
        assert_eq!(guest.read_register(0), 0);
        let handle = guest.read_register(1) as i32;
        (handle, kernel.resolve_thread(pid, handle).unwrap())
    }

    /// Short-lived threads leave nothing behind once they have exited and their
    /// handle is closed, in either order.
    #[test]
    fn exited_threads_are_reaped_once_their_last_handle_closes() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let baseline = kernel.threads.values().count();
        assert_eq!(kernel.process(pid).unwrap().thread_ids, vec![tid]);

        // Far more threads than the handle table or the thread limit could hold.
        for round in 0..5000 {
            let (handle, worker) = svc_spawn_thread(&mut kernel, &mut guest, pid, tid);
            kernel.start_thread(worker);
            if round % 2 == 0 {
                kernel
                    .handle_svc(svc::EXIT_THREAD, &mut guest, worker)
                    .unwrap();
                // An open handle still names the exited thread, for joins.
                assert!(kernel.thread(worker).is_some_and(|t| t.terminated));
                assert!(kernel.close_handle(pid, handle));
            } else {
                assert!(kernel.close_handle(pid, handle));
                // A live thread outlives its handle.
                assert!(kernel.thread(worker).is_some_and(|t| !t.terminated));
                kernel
                    .handle_svc(svc::EXIT_THREAD, &mut guest, worker)
                    .unwrap();
            }
            assert!(kernel.thread(worker).is_none());
        }

        assert_eq!(kernel.threads.values().count(), baseline);
        assert_eq!(kernel.process(pid).unwrap().thread_ids, vec![tid]);
        assert!(kernel.thread_handle_refs.is_empty());
        assert!(kernel.thread(tid).unwrap().is_runnable());
    }

    /// A thread named by two handles survives until both are closed, and one
    /// whose host thread is still unwinding until that detaches.
    #[test]
    fn exited_threads_outlive_every_handle_and_their_host_thread() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let (first, worker) = svc_spawn_thread(&mut kernel, &mut guest, pid, tid);
        let second = kernel.generate_thread_handle(pid, worker).unwrap();
        kernel.start_thread(worker);
        kernel.attach_thread_host_data(worker, std::sync::Arc::new(()));
        kernel
            .handle_svc(svc::EXIT_THREAD, &mut guest, worker)
            .unwrap();

        assert!(kernel.close_handle(pid, first));
        assert!(kernel.thread(worker).is_some(), "a handle is still open");
        assert!(kernel.close_handle(pid, second));
        assert!(
            kernel.thread(worker).is_some(),
            "its host thread is still attached"
        );
        kernel.clear_thread_host_data(worker);
        assert!(kernel.thread(worker).is_none());
        assert_eq!(kernel.process(pid).unwrap().thread_ids, vec![tid]);
    }

    /// A thread whose handle could not be allocated is not left behind.
    #[test]
    fn create_thread_with_a_full_handle_table_leaves_no_thread() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        while kernel.generate_thread_handle(pid, tid).is_ok() {}
        let mut guest = MockGuest::new();
        guest.write_register(1, 0x8000_0000);
        guest.write_register(3, 0x9800_0000);
        guest.write_register(4, 44);
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::HANDLE_TABLE_FULL)
        );
        assert_eq!(kernel.process(pid).unwrap().thread_ids, vec![tid]);
    }

    /// A thread started while paused only becomes runnable on resume.
    #[test]
    fn a_thread_started_while_paused_runs_once_resumed() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let worker = kernel.create_thread(pid, "worker", 0x8000_0000, 0, 0x9800_0000, 44, 1);
        let handle = kernel.generate_thread_handle(pid, worker).unwrap();

        assert_eq!(
            kernel.set_thread_activity(pid, tid, handle, true),
            Ok(worker)
        );
        kernel.start_thread(worker);
        assert!(!kernel.thread(worker).unwrap().is_runnable());
        assert_eq!(
            kernel.set_thread_activity(pid, tid, handle, false),
            Ok(worker)
        );
        assert!(kernel.thread(worker).unwrap().is_runnable());
        assert_eq!(kernel.select_scheduled_threads()[1], Some(worker));
    }

    /// Only an equal or higher priority thread on the caller's own core can
    /// stand in for it.
    #[test]
    fn other_runnable_on_same_core_respects_priority() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let spawn = |kernel: &mut KernelContext, priority, core| {
            let worker =
                kernel.create_thread(pid, "worker", 0x8000_0000, 0, 0x9800_0000, priority, core);
            kernel.start_thread(worker);
            worker
        };
        spawn(&mut kernel, 45, 0);
        spawn(&mut kernel, 30, 1);
        assert_eq!(kernel.other_runnable_on_same_core(tid, |_| true), None);

        let equal = spawn(&mut kernel, 44, 0);
        assert_eq!(
            kernel.other_runnable_on_same_core(tid, |_| true),
            Some(equal)
        );
        let higher = spawn(&mut kernel, 30, 0);
        assert_eq!(
            kernel.other_runnable_on_same_core(tid, |_| true),
            Some(higher)
        );
        // A rejected thread does not hide the next candidate.
        assert_eq!(
            kernel.other_runnable_on_same_core(tid, |other| other != higher),
            Some(equal)
        );
    }

    /// A zero timeout polls: nothing signalled reports `TimedOut` without
    /// parking (C# `KSynchronization.WaitFor`).
    #[test]
    fn wait_synchronization_zero_timeout_polls() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let read_handle = guest.read_register(2) as i32;

        guest.memory[..4].copy_from_slice(&read_handle.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, 0); // poll
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0xEA01, "TimedOut");
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "a poll never parks"
        );
    }

    /// More handles than C# `KThread.MaxWaitSyncObjects` (64) is rejected with
    /// `MaximumExceeded` before any handle is read.
    #[test]
    fn wait_synchronization_rejects_too_many_handles() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        guest.write_register(1, 0x1000);
        guest.write_register(2, 65);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0xEE01, "MaximumExceeded");
    }

    /// A multi-object wait completed by one event reports that handle's index
    /// and deregisters the thread from the wait's other targets, so their later
    /// signals cannot wake a thread that is no longer waiting.
    #[test]
    fn wait_synchronization_completion_reports_index_and_deregisters_the_rest() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let a_read = guest.read_register(2) as i32;
        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let (b_write, b_read) = (guest.read_register(1) as i32, guest.read_register(2) as i32);

        guest.memory[..4].copy_from_slice(&a_read.to_le_bytes());
        guest.memory[4..8].copy_from_slice(&b_read.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 2);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert!(!kernel.thread(tid).unwrap().is_runnable(), "waiter parked");

        // Signal the second event: the wait completes at index 1 and leaves
        // event A's waiter list.
        guest.write_register(0, b_write as u64);
        kernel
            .handle_svc(svc::SIGNAL_EVENT, &mut guest, tid)
            .unwrap();
        assert!(kernel.thread(tid).unwrap().is_runnable(), "waiter woken");
        assert_eq!(kernel.take_sync_result(tid), (0, 1));
        let a_id = kernel.resolve_event(pid, a_read).unwrap();
        assert!(
            !kernel.events.get(&a_id).unwrap().readable.has_waiter(tid),
            "the wait deregistered from the event that did not signal"
        );
    }

    /// A `svcWaitSynchronization` timeout (the `KTimeManager` fire) wakes the
    /// waiter with `TimedOut` and removes its stale waiter registrations.
    #[test]
    fn wait_synchronization_timeout_reports_timed_out_and_deregisters() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        kernel
            .handle_svc(svc::CREATE_EVENT, &mut guest, tid)
            .unwrap();
        let read_handle = guest.read_register(2) as i32;

        guest.memory[..4].copy_from_slice(&read_handle.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, 1_000_000); // 1ms -- parks with a timer armed
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
        assert!(!kernel.thread(tid).unwrap().is_runnable(), "waiter parked");

        assert!(kernel.condvar_timeout(tid), "still waiting -> timed out");
        assert!(kernel.thread(tid).unwrap().is_runnable(), "timeout woke it");
        assert_eq!(kernel.take_sync_result(tid), (0xEA01, 0));
        let id = kernel.resolve_event(pid, read_handle).unwrap();
        assert!(
            !kernel.events.get(&id).unwrap().readable.has_waiter(tid),
            "the timed-out wait deregistered its waiter entry"
        );
        assert!(
            !kernel.condvar_timeout(tid),
            "a redundant timer fire is a no-op"
        );
    }

    /// `svcWaitProcessWideKeyAtomic` must atomically release the held mutex and
    /// publish a waiter on the condition variable; without both, a producer's
    /// userspace fast path can neither acquire the lock nor learn it must signal.
    #[test]
    fn condition_variable_wait_releases_mutex_and_flags_waiters() {
        let (mut kernel, pid, producer) = kernel_with_thread();
        let consumer = kernel.create_thread(pid, "consumer", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(consumer);

        let mut guest = MockGuest::new();
        let (mutex, cond_var) = (0x1000u64, 0x1004u64);
        let tag = 0x2000_0001u32;
        // The consumer holds the userspace mutex (its tag fills the lock word).
        guest.memory[0..4].copy_from_slice(&tag.to_le_bytes());

        // Consumer parks on the condition variable (infinite timeout).
        guest.write_register(0, mutex);
        guest.write_register(1, cond_var);
        guest.write_register(2, u64::from(tag));
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, consumer)
            .unwrap();

        assert!(
            !kernel.thread(consumer).unwrap().is_runnable(),
            "consumer parked"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[0..4].try_into().unwrap()),
            0,
            "the mutex lock word is released so a producer can acquire it"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[4..8].try_into().unwrap()),
            1,
            "the condvar word flags that there is a waiter to signal"
        );

        // Producer signals one waiter: the consumer wakes AND the kernel
        // re-acquires its mutex (writes its tag back into the now-free lock
        // word), so it returns owning the lock -- the nnSDK ownership assert on
        // the next condvar op then passes.
        guest.write_register(0, cond_var);
        guest.write_register(1, 1);
        kernel
            .handle_svc(svc::SIGNAL_PROCESS_WIDE_KEY, &mut guest, producer)
            .unwrap();

        assert!(
            kernel.thread(consumer).unwrap().is_runnable(),
            "consumer woken"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[0..4].try_into().unwrap()),
            tag,
            "the woken thread re-acquires the mutex (its tag is restored to the lock word)"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[4..8].try_into().unwrap()),
            1,
            "the condvar word stays set after a wake (C# clears only when nothing is woken)"
        );

        // A second signal finds no waiters: now the condvar word is cleared.
        guest.write_register(0, cond_var);
        guest.write_register(1, 1);
        kernel
            .handle_svc(svc::SIGNAL_PROCESS_WIDE_KEY, &mut guest, producer)
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(guest.memory[4..8].try_into().unwrap()),
            0,
            "the condvar word clears on a signal that wakes nobody"
        );
    }

    /// When a condvar-woken thread's mutex is still held by another thread, the
    /// kernel does not let it run: it flags the lock word with the has-listeners
    /// bit and parks the woken thread as a mutex waiter until the owner's
    /// `svcArbitrateUnlock` hands it the lock (C# `TryAcquireMutex` contended
    /// path).
    #[test]
    fn condvar_signal_reacquires_contended_mutex_keeps_thread_parked() {
        const HAS_LISTENERS: u32 = 0x4000_0000;

        let (mut kernel, pid, owner) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);

        let mut guest = MockGuest::new();
        let (mutex, cond_var) = (0x1000u64, 0x1004u64);
        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );

        // The waiter parks on the condition variable, releasing the mutex.
        guest.memory[0..4].copy_from_slice(&waiter_tag.to_le_bytes());
        guest.write_register(0, mutex);
        guest.write_register(1, cond_var);
        guest.write_register(2, u64::from(waiter_tag));
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, waiter)
            .unwrap();

        // Meanwhile another thread takes the mutex (its tag fills the lock word).
        guest.memory[0..4].copy_from_slice(&owner_tag.to_le_bytes());

        // Signal: the waiter cannot run -- the mutex is owned. The kernel sets the
        // has-listeners bit and keeps the waiter parked.
        guest.write_register(0, cond_var);
        guest.write_register(1, 1);
        kernel
            .handle_svc(svc::SIGNAL_PROCESS_WIDE_KEY, &mut guest, owner)
            .unwrap();
        assert!(
            !kernel.thread(waiter).unwrap().is_runnable(),
            "the woken thread stays parked while the mutex is contended"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[0..4].try_into().unwrap()),
            owner_tag | HAS_LISTENERS,
            "the lock word gains the has-listeners bit"
        );

        // The owner unlocks: the mutex is handed to the parked waiter (its tag
        // fills the lock word) and it is woken.
        guest.write_register(0, mutex);
        kernel
            .handle_svc(svc::ARBITRATE_UNLOCK, &mut guest, owner)
            .unwrap();
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "the unlock hands the mutex to the parked waiter and wakes it"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[0..4].try_into().unwrap()),
            waiter_tag,
            "the unlock writes the woken thread's tag into the lock word"
        );
    }

    /// The faithful `svcArbitrateLock`/`svcArbitrateUnlock` protocol: the kernel
    /// blocks a contender only while the guest lock word still names the owner
    /// with the has-listeners bit, and a release hands the mutex to the waiter by
    /// writing its tag into the word and waking it.
    #[test]
    fn arbitrate_lock_consults_lock_word_and_unlock_hands_off() {
        const HAS_LISTENERS: u32 = 0x4000_0000;

        let (mut kernel, pid, owner) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);

        let mutex = 0x1000u64;
        let [owner_tag, waiter_tag] = [owner, waiter].map(|tid| {
            let handle = kernel.generate_thread_handle(pid, tid).unwrap();
            u32::from_ne_bytes(handle.to_ne_bytes())
        });
        let mut guest = MockGuest::new();

        // The owner already released the mutex (lock word no longer names it):
        // the contender must NOT block -- it returns to retry its userspace CAS.
        // (The pre-fix kernel-owned model blocked here, deadlocking the boot.)
        guest.memory[0..4].copy_from_slice(&0u32.to_le_bytes());
        guest.write_register(0, u64::from(owner_tag));
        guest.write_register(1, mutex);
        guest.write_register(2, u64::from(waiter_tag));
        kernel
            .handle_svc(svc::ARBITRATE_LOCK, &mut guest, waiter)
            .unwrap();
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "no block when the lock word no longer names the owner"
        );

        // Contended: the lock word is `owner_tag | HasListeners`, so the
        // contender blocks.
        guest.memory[0..4].copy_from_slice(&(owner_tag | HAS_LISTENERS).to_le_bytes());
        guest.write_register(0, u64::from(owner_tag));
        guest.write_register(1, mutex);
        guest.write_register(2, u64::from(waiter_tag));
        kernel
            .handle_svc(svc::ARBITRATE_LOCK, &mut guest, waiter)
            .unwrap();
        assert!(
            !kernel.thread(waiter).unwrap().is_runnable(),
            "blocks while the lock word names the owner with the has-listeners bit"
        );

        // The owner unlocks: the mutex is handed to the waiter (its tag fills the
        // lock word, has-listeners clear) and it is woken.
        guest.write_register(0, mutex);
        kernel
            .handle_svc(svc::ARBITRATE_UNLOCK, &mut guest, owner)
            .unwrap();
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "the waiter is woken by the unlock"
        );
        assert_eq!(
            u32::from_le_bytes(guest.memory[0..4].try_into().unwrap()),
            waiter_tag,
            "the unlock writes the new owner's tag into the guest lock word"
        );
    }

    #[test]
    fn arbitrate_lock_rejects_dead_owners_and_invalid_addresses() {
        /// Registers, and no memory at all.
        struct UnmappedGuest([u64; 3]);
        impl GuestContext for UnmappedGuest {
            fn read_register(&self, index: usize) -> u64 {
                self.0[index]
            }
            fn write_register(&mut self, index: usize, value: u64) {
                self.0[index] = value;
            }
            fn read_memory(&self, _address: u64, _len: usize) -> Vec<u8> {
                Vec::new()
            }
            fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
        }

        let (mut kernel, pid, owner) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);
        let owner_handle = kernel.generate_thread_handle(pid, owner).unwrap();
        let owner_tag = u32::from_ne_bytes(owner_handle.to_ne_bytes());
        let mut guest = MockGuest::new();
        let word = (owner_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes();
        let lock = |kernel: &mut KernelContext, guest: &mut MockGuest, address: u64| {
            guest.write_memory(address, &word);
            guest.write_register(0, u64::from(owner_tag));
            guest.write_register(1, address);
            kernel
                .handle_svc(svc::ARBITRATE_LOCK, guest, waiter)
                .unwrap();
            guest.read_register(0)
        };

        assert_eq!(
            lock(&mut kernel, &mut guest, 0x1002),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_ADDRESS)
        );
        assert!(kernel.close_handle(pid, owner_handle));
        assert_eq!(
            lock(&mut kernel, &mut guest, 0x1000),
            u64::from(invalid_handle_code())
        );
        let mut unmapped = UnmappedGuest([u64::from(owner_tag), 0x1000, 0]);
        kernel
            .handle_svc(svc::ARBITRATE_LOCK, &mut unmapped, waiter)
            .unwrap();
        assert_eq!(
            unmapped.0[0],
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_MEM_STATE)
        );
        assert!(kernel.thread(waiter).unwrap().is_runnable());
    }

    /// A condition-variable wait that times out (no signal beat the timer) wakes
    /// with the `TimedOut` result.
    #[test]
    fn condvar_timeout_wakes_with_timed_out_result() {
        let (mut kernel, pid, _other) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);

        // A finite (non-zero) timeout parks the thread.
        kernel.condvar_wait(0x1000, 0x1004, 0x2000_0001, waiter, 1_000_000);
        assert!(
            !kernel.thread(waiter).unwrap().is_runnable(),
            "waiter parked"
        );

        // The timer fires: the waiter wakes, its result is TimedOut.
        assert!(kernel.condvar_timeout(waiter), "still waiting -> timed out");
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "waiter woken by timeout"
        );
        assert_ne!(kernel.take_condvar_result(waiter), 0, "result is TimedOut");
        assert!(
            !kernel.condvar_timeout(waiter),
            "a redundant timer fire is a no-op"
        );
    }

    /// A signal that beats the timer wakes the waiter with `Success` (0); the late
    /// timer fire is then a no-op.
    #[test]
    fn condvar_signal_beats_timeout_returns_success() {
        let (mut kernel, pid, _other) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);

        kernel.condvar_wait(0x1000, 0x1004, 0x2000_0001, waiter, 1_000_000);
        let (woken, _) = kernel.condvar_signal(0x1004, 1);
        assert_eq!(woken, vec![waiter], "signal woke the waiter");
        assert_eq!(kernel.take_condvar_result(waiter), 0, "result is Success");
        assert!(
            !kernel.condvar_timeout(waiter),
            "the timer after a signal is a no-op"
        );
    }

    /// A zero timeout releases the mutex without parking the thread or leaking
    /// into `condvar_timed_out`; the SVC reports `TimedOut` directly in `X0`.
    #[test]
    fn condvar_zero_timeout_does_not_park() {
        let (mut kernel, pid, _other) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(waiter);

        kernel.condvar_wait(0x1000, 0x1004, 0x2000_0001, waiter, 0);
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "zero timeout does not park"
        );
        assert!(
            !kernel.condvar_timed_out.contains(&waiter),
            "zero timeout must not leak into condvar_timed_out"
        );
        let mut guest = MockGuest::new();
        guest.write_register(0, 0x1000);
        guest.write_register(1, 0x1004);
        guest.write_register(2, 0x2000_0001);
        guest.write_register(3, 0);
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, waiter)
            .unwrap();
        assert_eq!(guest.read_register(0), u64::from(timed_out_code()));
        assert!(!kernel.condvar_timed_out.contains(&waiter));
    }

    // --- svcWaitForAddress / svcSignalToAddress (KAddressArbiter) -------------

    fn read_i32(guest: &MockGuest, address: u64) -> i32 {
        let b = guest.read_memory(address, 4);
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    fn invalid_state_x0() -> u64 {
        super::result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_STATE)
    }

    /// `WaitIfEqual` parks the thread when the guest word matches; a `Signal`
    /// (`svcSignalToAddress` type 0) wakes it with `Success`.
    #[test]
    fn wait_for_address_if_equal_blocks_then_signal_wakes() {
        let (mut kernel, pid, signaller) = kernel_with_thread();
        let waiter = kernel.create_thread(pid, "waiter", 0x8000_0000, 0, 0x9100_0000, 44, 0);
        kernel.start_thread(waiter);
        let addr = 0x1000u64; // guest word is 0
        let mut guest = MockGuest::new();
        guest.write_register(0, addr);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 0); // value (matches)
        guest.write_register(3, 1_000_000); // finite timeout -> parks
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, waiter)
            .unwrap();
        assert!(
            !kernel.thread(waiter).unwrap().is_runnable(),
            "matching value parks the waiter"
        );

        let mut sig = MockGuest::new();
        sig.write_register(0, addr);
        sig.write_register(1, 0); // Signal
        sig.write_register(3, 1); // count
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut sig, signaller)
            .unwrap();
        assert_eq!(sig.read_register(0), 0, "signal succeeds");
        assert!(
            kernel.thread(waiter).unwrap().is_runnable(),
            "signal woke the waiter"
        );
        assert_eq!(
            kernel.take_arbiter_result(waiter),
            0,
            "woken by signal -> Success"
        );
    }

    /// `WaitIfEqual` with a non-matching word returns `InvalidState` and does not
    /// park.
    #[test]
    fn wait_for_address_value_mismatch_returns_invalid_state() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_memory(addr, &7i32.to_le_bytes());
        guest.write_register(0, addr);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 0); // compare to 0 (mismatch)
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, tid)
            .unwrap();
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "no park on mismatch"
        );
        assert_eq!(guest.read_register(0), invalid_state_x0());
    }

    /// A matching `WaitIfEqual` with `timeout == 0` returns `TimedOut` without
    /// parking (C# `if (timeout == 0) return TimedOut;`).
    #[test]
    fn wait_for_address_zero_timeout_times_out() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_register(0, addr);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 0); // matches
        guest.write_register(3, 0); // timeout 0
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, tid)
            .unwrap();
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "zero timeout does not park"
        );
        assert_ne!(guest.read_register(0), 0, "zero timeout returns TimedOut");
    }

    /// `DecrementAndWaitIfLessThan` decrements the guest word and parks only
    /// when the pre-decrement value is `< value`; when `cur >= value` it leaves
    /// memory untouched and returns `InvalidState` (Horizon OS / Mesosphere
    /// `DecrementIfLessThan`).
    #[test]
    fn wait_for_address_decrement_modifies_memory_and_blocks() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_memory(addr, &1i32.to_le_bytes());
        guest.write_register(0, addr);
        guest.write_register(1, 1); // DecrementAndWaitIfLessThan
        guest.write_register(2, 1); // 1 < 1 is false -> InvalidState, no decrement
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), invalid_state_x0());
        assert_eq!(
            read_i32(&guest, addr),
            1,
            "word unchanged when cur >= value"
        );
        assert!(kernel.thread(tid).unwrap().is_runnable(), "did not park");

        guest.write_memory(addr, &0i32.to_le_bytes());
        guest.write_register(0, addr);
        guest.write_register(1, 1); // DecrementAndWaitIfLessThan
        guest.write_register(2, 1); // value: 0 < 1 -> decrements and blocks
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, tid)
            .unwrap();
        assert_eq!(read_i32(&guest, addr), -1, "guest word decremented");
        assert!(
            !kernel.thread(tid).unwrap().is_runnable(),
            "0 < 1 parks the waiter"
        );
    }

    /// `SignalAndModifyByWaitingCountIfEqual` uses `-1` when `waiting <= count`
    /// (all waiters drained), `0` when waiters remain, `-2` when `count <= 0`
    /// (waking all waiters, including `count == 0`), and `+1` when none wait.
    #[test]
    fn signal_and_modify_by_waiting_count_and_zero_count_wakes_all() {
        let (mut kernel, pid, t1) = kernel_with_thread();
        let t2 = kernel.create_thread(pid, "t2", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        let sig = kernel.create_thread(pid, "sig", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(t2);
        kernel.start_thread(sig);

        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_memory(addr, &2i32.to_le_bytes());

        // Park t1 and t2 on `addr` (`*addr == 2`).
        for t in [t1, t2] {
            guest.write_register(0, addr);
            guest.write_register(1, 2); // WaitIfEqual
            guest.write_register(2, 2);
            guest.write_register(3, -1i64 as u64);
            kernel
                .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, t)
                .unwrap();
        }
        assert!(!kernel.thread(t1).unwrap().is_runnable());
        assert!(!kernel.thread(t2).unwrap().is_runnable());

        // Signal 1 of 2 (`waiting=2 > count=1`): addend=0, wakes 1.
        guest.write_register(0, addr);
        guest.write_register(1, 2); // SignalAndModifyIfEqual
        guest.write_register(2, 2);
        guest.write_register(3, 1);
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, sig)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(read_i32(&guest, addr), 2, "waiters remain -> addend 0");
        assert!(kernel.thread(t1).unwrap().is_runnable());
        assert!(!kernel.thread(t2).unwrap().is_runnable());

        // Signal 1 of 1 (`waiting=1 <= count=1`): addend=-1, wakes last waiter.
        guest.write_register(0, addr);
        guest.write_register(1, 2);
        guest.write_register(2, 2);
        guest.write_register(3, 1);
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, sig)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(
            read_i32(&guest, addr),
            1,
            "all waiters drained -> addend -1"
        );
        assert!(kernel.thread(t2).unwrap().is_runnable());

        // Re-park both on `*addr == 1` and broadcast with `count == 0`: addend=-2, wakes both.
        for t in [t1, t2] {
            guest.write_register(0, addr);
            guest.write_register(1, 2);
            guest.write_register(2, 1);
            guest.write_register(3, -1i64 as u64);
            kernel
                .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, t)
                .unwrap();
        }
        guest.write_register(0, addr);
        guest.write_register(1, 2);
        guest.write_register(2, 1);
        guest.write_register(3, 0); // count == 0 -> wake all!
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, sig)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(read_i32(&guest, addr), -1, "count <= 0 -> addend -2");
        assert!(kernel.thread(t1).unwrap().is_runnable());
        assert!(kernel.thread(t2).unwrap().is_runnable());
    }

    /// `SignalAndIncrementIfEqual` increments the guest word when it matches and
    /// returns `Success`; a mismatch leaves memory and returns `InvalidState`.
    #[test]
    fn signal_and_increment_if_equal() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_memory(addr, &5i32.to_le_bytes());
        guest.write_register(0, addr);
        guest.write_register(1, 1); // SignalAndIncrementIfEqual
        guest.write_register(2, 5); // matches
        guest.write_register(3, 1); // count
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0, "increment-if-equal succeeds");
        assert_eq!(read_i32(&guest, addr), 6, "matching word incremented");

        guest.write_register(0, addr); // X0 was overwritten by the result above
        guest.write_register(2, 99); // now a mismatch
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            invalid_state_x0(),
            "mismatch -> InvalidState"
        );
        assert_eq!(
            read_i32(&guest, addr),
            6,
            "mismatch leaves memory unchanged"
        );
    }

    /// A finite-timeout `svcWaitForAddress` whose timer fires (no signal) wakes
    /// with `TimedOut`, routed through the shared `condvar_timeout` timer path.
    #[test]
    fn wait_for_address_timeout_wakes_timed_out() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let addr = 0x1000u64;
        let mut guest = MockGuest::new();
        guest.write_register(0, addr);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 0); // matches -> parks
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, tid)
            .unwrap();
        assert!(!kernel.thread(tid).unwrap().is_runnable(), "parked");
        assert!(kernel.condvar_timeout(tid), "still waiting -> timed out");
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "woken by timeout"
        );
        assert_ne!(kernel.take_arbiter_result(tid), 0, "result is TimedOut");
        assert!(
            !kernel.condvar_timeout(tid),
            "a redundant timer fire is a no-op"
        );
    }

    #[test]
    fn ids_and_tick_and_unimplemented() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        guest.write_register(1, SELF_PROCESS_HANDLE as u64);
        kernel
            .handle_svc(svc::GET_PROCESS_ID, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(guest.read_register(1), pid);
        guest.write_register(1, SELF_THREAD_HANDLE as u64);
        kernel
            .handle_svc(svc::GET_THREAD_ID, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(guest.read_register(1), u64::from(tid));

        let t1 = {
            kernel
                .handle_svc(svc::GET_SYSTEM_TICK, &mut guest, tid)
                .unwrap();
            guest.read_register(0)
        };
        kernel
            .handle_svc(svc::GET_SYSTEM_TICK, &mut guest, tid)
            .unwrap();
        assert!(guest.read_register(0) > t1);

        // A device/debug SVC from a later subsystem is still NotImplemented.
        assert_eq!(
            kernel.handle_svc(0x41, &mut guest, tid),
            Err(SvcError::NotImplemented(0x41))
        );
        // MapMemory (0x04) is wired now: against the bookkeeping-only NullBackend
        // process used here, aliasing an unmapped source is rejected as an
        // invalid argument (not "unimplemented").
        guest.write_register(
            0,
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .layout()
                .stack_region_start,
        );
        guest.write_register(
            1,
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .layout()
                .heap_region_start,
        );
        guest.write_register(2, 0x1000);
        kernel
            .handle_svc(svc::MAP_MEMORY, &mut guest, tid)
            .expect("returns Horizon result in X0");
        assert_ne!(
            guest.read_register(0),
            0,
            "mapping unmapped source returns non-zero Horizon kernel Result in X0"
        );
    }

    #[test]
    fn memory_svcs_heap_query_permission() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        // Grow the heap to 16 pages.
        guest.write_register(1, 0x1_0000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        let heap_base = guest.read_register(1);
        assert_ne!(heap_base, 0);

        // QueryMemory at the heap base reports Heap state (index 0x5).
        guest.write_register(0, 0x1000); // info struct pointer
        guest.write_register(2, heap_base); // queried address
        kernel
            .handle_svc(svc::QUERY_MEMORY, &mut guest, tid)
            .unwrap();
        let info = guest.read_memory(0x1000, 0x28);
        let queried_addr = u64::from_le_bytes(info[0..8].try_into().unwrap());
        let state = u32::from_le_bytes(info[16..20].try_into().unwrap());
        assert_eq!(queried_addr, heap_base);
        assert_eq!(state, 0x5);

        // Change the heap permission to read-only.
        guest.write_register(0, heap_base);
        guest.write_register(1, 0x1_0000);
        guest.write_register(2, u64::from(KMemoryPermission::READ.bits()));
        kernel
            .handle_svc(svc::SET_MEMORY_PERMISSION, &mut guest, tid)
            .unwrap();

        guest.write_register(0, 0x1000);
        guest.write_register(2, heap_base);
        kernel
            .handle_svc(svc::QUERY_MEMORY, &mut guest, tid)
            .unwrap();
        let info = guest.read_memory(0x1000, 0x28);
        let perm = u32::from_le_bytes(info[24..28].try_into().unwrap());
        assert_eq!(perm, KMemoryPermission::READ.bits());

        // Shrink the heap back to 0.
        guest.write_register(1, 0);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        guest.write_register(0, 0x1000);
        guest.write_register(2, heap_base);
        kernel
            .handle_svc(svc::QUERY_MEMORY, &mut guest, tid)
            .unwrap();
        let info = guest.read_memory(0x1000, 0x28);
        let state = u32::from_le_bytes(info[16..20].try_into().unwrap());
        assert_eq!(state, 0x0); // Unmapped again

        // Oversized heap probe (e.g. binary-search memory sizing) must return
        // OutOfMemory in X0 with X1=0 rather than aborting via SvcError.
        guest.write_register(1, 0x1_C000_0000); // 7 GiB > 6964 MiB pool
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY)
        );
        assert_eq!(guest.read_register(1), 0);

        // Unaligned heap size returns InvalidSize in X0.
        guest.write_register(1, 0x123);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_SIZE)
        );
        assert_eq!(guest.read_register(1), 0);
    }

    #[test]
    fn map_physical_memory_backs_then_unmaps_the_alias_region() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        // Physical mapping requires a non-zero personal mm heap.
        kernel.set_process_system_resource_size(pid, 0x10_0000);
        let mut guest = MockGuest::new();

        let alias_start = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .alias_region_start;
        let size = 0x4000u64; // 4 pages

        let state_at =
            |k: &KernelContext, addr: u64| k.process(pid).unwrap().page_table.query_memory(addr);
        assert_eq!(state_at(&kernel, alias_start).state, MemoryState::UNMAPPED);

        // The guest reloads the address/size arguments before each SVC (the
        // result code is returned in x0, clobbering the address there).
        let load_args = |guest: &mut MockGuest| {
            guest.write_register(0, alias_start);
            guest.write_register(1, size);
        };

        // Map physical memory into the alias region.
        load_args(&mut guest);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        let info = state_at(&kernel, alias_start);
        assert_eq!(info.state, MemoryState::HEAP);
        assert_eq!(info.permission, KMemoryPermission::READ_AND_WRITE);
        assert_eq!(info.size, size);

        // `svcGetInfo(UsedMemorySize / UsedNonSystemMemorySize)` accounts for
        // alias-region physical mappings (`KProcess.GetMemoryUsage`).
        for info_id in [
            super::info::USED_MEMORY_SIZE,
            super::info::USED_NON_SYSTEM_MEMORY_SIZE,
        ] {
            guest.write_register(1, info_id);
            kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0);
            assert_eq!(guest.read_register(1), size);
        }

        // Mapping the same, already-backed range again is a success no-op and
        // must not double-count `UsedMemorySize`.
        load_args(&mut guest);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(state_at(&kernel, alias_start).state, MemoryState::HEAP);
        guest.write_register(1, super::info::USED_NON_SYSTEM_MEMORY_SIZE);
        kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
        assert_eq!(guest.read_register(1), size);

        // Unmap restores the range to unmapped and releases `UsedMemorySize`.
        load_args(&mut guest);
        kernel
            .handle_svc(svc::UNMAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(state_at(&kernel, alias_start).state, MemoryState::UNMAPPED);
        guest.write_register(1, super::info::USED_NON_SYSTEM_MEMORY_SIZE);
        kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
        assert_eq!(guest.read_register(1), 0);
    }

    #[test]
    fn map_physical_memory_validates_arguments() {
        use ryujinx_horizon_common::kernel_result;
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        let layout = *kernel.process(pid).unwrap().page_table.layout();
        let alias_start = layout.alias_region_start;
        let rc_u64 = |r: ryujinx_horizon_common::Result| u64::from(r.error_code() as u32);

        // With no personal mm heap declared, returns KernelResult::InvalidState in x0.
        guest.write_register(0, alias_start);
        guest.write_register(1, 0x1000);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), rc_u64(kernel_result::INVALID_STATE));

        kernel.set_process_system_resource_size(pid, 0x10_0000);

        // A misaligned address returns InvalidAddress in x0.
        guest.write_register(0, alias_start + 1);
        guest.write_register(1, 0x1000);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            rc_u64(kernel_result::INVALID_ADDRESS)
        );

        // A zero size returns InvalidSize in x0.
        guest.write_register(0, alias_start);
        guest.write_register(1, 0);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), rc_u64(kernel_result::INVALID_SIZE));

        // A range outside the alias region (the heap region) returns InvalidMemRange in x0.
        guest.write_register(0, layout.heap_region_start);
        guest.write_register(1, 0x1000);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            rc_u64(kernel_result::INVALID_MEM_RANGE)
        );

        // Requesting more than the entire physical pool returns OutOfMemory in x0.
        guest.write_register(0, alias_start);
        guest.write_register(1, 8 * 1024 * 1024 * 1024);
        kernel
            .handle_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), rc_u64(kernel_result::OUT_OF_MEMORY));
    }

    #[test]
    fn create_transfer_memory_validates_arguments() {
        use std::collections::BTreeMap;

        use ryujinx_horizon_common::kernel_result;

        use crate::memory::{KPageList, PAGE_SIZE, PageTableBackend};

        #[derive(Debug, Default)]
        struct TestTrackingBackend {
            map: BTreeMap<u64, u64>,
        }
        impl PageTableBackend for TestTrackingBackend {
            fn map_pages(
                &mut self,
                va: u64,
                page_list: &KPageList,
                _permission: KMemoryPermission,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                let mut cur = va;
                for node in page_list.nodes() {
                    for i in 0..node.pages_count {
                        self.map.insert(cur, node.address + i * PAGE_SIZE);
                        cur += PAGE_SIZE;
                    }
                }
                Ok(())
            }
            fn unmap(
                &mut self,
                va: u64,
                pages_count: u64,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                for i in 0..pages_count {
                    self.map.remove(&(va + i * PAGE_SIZE));
                }
                Ok(())
            }
            fn reprotect(
                &mut self,
                _va: u64,
                _pages_count: u64,
                _permission: KMemoryPermission,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                Ok(())
            }
            fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
                let mut list = KPageList::new();
                for i in 0..pages_count {
                    if let Some(&pa) = self.map.get(&(va + i * PAGE_SIZE)) {
                        list.add_range(pa, 1);
                    }
                }
                list
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process_with_backend(
                0x0100_0000_0000_8000,
                "App",
                all_svcs(),
                Box::new(TestTrackingBackend::default()),
            )
            .unwrap();
        let tid = kernel.create_thread(pid, "main", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(tid);
        let mut guest = MockGuest::new();
        let aligned = 0x8000_0000u64;

        // Write-only permission is rejected (only None / R / RW are valid).
        guest.write_register(1, aligned);
        guest.write_register(2, 0x1000);
        guest.write_register(3, u64::from(KMemoryPermission::WRITE.bits()));
        kernel
            .handle_svc(svc::CREATE_TRANSFER_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            u64::from(kernel_result::INVALID_PERMISSION.error_code() as u32)
        );

        // Unaligned address and zero/!page size return exact kernel Results.
        guest.write_register(3, u64::from(KMemoryPermission::READ.bits()));
        guest.write_register(1, aligned + 1);
        kernel
            .handle_svc(svc::CREATE_TRANSFER_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            u64::from(kernel_result::INVALID_ADDRESS.error_code() as u32)
        );
        guest.write_register(1, aligned);
        guest.write_register(2, 0);
        kernel
            .handle_svc(svc::CREATE_TRANSFER_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            u64::from(kernel_result::INVALID_SIZE.error_code() as u32)
        );

        // Closing a transfer-memory handle unborrows the pages so the same heap
        // range can be re-borrowed cleanly.
        let heap = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .heap_region_start;
        guest.write_register(1, 0x2000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        guest.write_register(1, heap);
        guest.write_register(2, 0x2000);
        guest.write_register(3, u64::from(KMemoryPermission::NONE.bits()));
        kernel
            .handle_svc(svc::CREATE_TRANSFER_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        let handle = guest.read_register(1) as i32;
        assert_ne!(handle, 0);

        // Closing the handle restores RW + NONE so a second CreateTransferMemory succeeds.
        assert!(kernel.close_handle(pid, handle));
        guest.write_register(1, heap);
        guest.write_register(2, 0x2000);
        guest.write_register(3, u64::from(KMemoryPermission::READ.bits()));
        kernel
            .handle_svc(svc::CREATE_TRANSFER_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
    }

    #[test]
    fn code_memory_create_map_unmap_and_close_round_trip() {
        use std::collections::BTreeMap;

        use crate::memory::{KPageList, PAGE_SIZE, PageTableBackend};

        #[derive(Debug, Default)]
        struct TrackingBackend {
            map: BTreeMap<u64, u64>,
        }
        impl PageTableBackend for TrackingBackend {
            fn map_pages(
                &mut self,
                va: u64,
                page_list: &KPageList,
                _permission: KMemoryPermission,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                let mut cur = va;
                for node in page_list.nodes() {
                    for i in 0..node.pages_count {
                        self.map.insert(cur, node.address + i * PAGE_SIZE);
                        cur += PAGE_SIZE;
                    }
                }
                Ok(())
            }
            fn unmap(
                &mut self,
                va: u64,
                pages_count: u64,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                for i in 0..pages_count {
                    self.map.remove(&(va + i * PAGE_SIZE));
                }
                Ok(())
            }
            fn reprotect(
                &mut self,
                _va: u64,
                _pages_count: u64,
                _permission: KMemoryPermission,
            ) -> Result<(), ryujinx_horizon_common::Result> {
                Ok(())
            }
            fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
                let mut list = KPageList::new();
                for i in 0..pages_count {
                    if let Some(&pa) = self.map.get(&(va + i * PAGE_SIZE)) {
                        list.add_range(pa, 1);
                    }
                }
                list
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process_with_backend(
                0x0100_0000_0000_8000,
                "App",
                all_svcs(),
                Box::new(TrackingBackend::default()),
            )
            .unwrap();
        let tid = kernel.create_thread(pid, "main", 0x8000_0000, 0, 0x9000_0000, 44, 0);
        kernel.start_thread(tid);
        let mut guest = MockGuest::new();

        let layout = *kernel.process(pid).unwrap().page_table.layout();
        let heap = layout.heap_region_start;
        guest.memory_base = heap;
        guest.memory = vec![0; 0x2000];
        guest.write_register(1, 0x2000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        // CreateCodeMemory(out handle, heap, 0x2000).
        guest.write_register(1, heap);
        guest.write_register(2, 0x2000);
        kernel
            .handle_svc(svc::CREATE_CODE_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        let handle = guest.read_register(1) as i32;
        assert_ne!(handle, 0);
        assert!(guest.memory.iter().all(|&b| b == 0xFF));

        // Pick two free regions inside the user address space outside heap & alias.
        let writable_addr = layout.aslr_region_start;
        let exec_addr = layout.aslr_region_start + 0x1_0000;

        // ControlCodeMemory(handle, Map=0, writable_addr, 0x2000, RW).
        guest.write_register(0, handle as u64);
        guest.write_register(1, 0);
        guest.write_register(2, writable_addr);
        guest.write_register(3, 0x2000);
        guest.write_register(4, u64::from(KMemoryPermission::READ_AND_WRITE.bits()));
        kernel
            .handle_svc(svc::CONTROL_CODE_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .query_memory(writable_addr)
                .state,
            MemoryState::CODE_WRITABLE
        );

        // ControlCodeMemory(handle, MapToOwner=1, exec_addr, 0x2000, RX).
        guest.write_register(0, handle as u64);
        guest.write_register(1, 1);
        guest.write_register(2, exec_addr);
        guest.write_register(3, 0x2000);
        guest.write_register(4, u64::from(KMemoryPermission::READ_AND_EXECUTE.bits()));
        kernel
            .handle_svc(svc::CONTROL_CODE_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .query_memory(exec_addr)
                .state,
            MemoryState::CODE_READ_ONLY
        );

        // Unmap both aliases and close the handle -> source heap restored to RW.
        guest.write_register(0, handle as u64);
        guest.write_register(1, 2); // Unmap
        guest.write_register(2, writable_addr);
        guest.write_register(3, 0x2000);
        guest.write_register(4, 0);
        kernel
            .handle_svc(svc::CONTROL_CODE_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        guest.write_register(0, handle as u64);
        guest.write_register(1, 3); // UnmapFromOwner
        guest.write_register(2, exec_addr);
        guest.write_register(3, 0x2000);
        guest.write_register(4, 0);
        kernel
            .handle_svc(svc::CONTROL_CODE_MEMORY, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);

        assert!(kernel.close_handle(pid, handle));
        let restored = kernel.process(pid).unwrap().page_table.query_memory(heap);
        assert_eq!(restored.permission, KMemoryPermission::READ_AND_WRITE);
        assert_eq!(restored.attribute, crate::memory::MemoryAttribute::NONE);
    }

    #[test]
    fn create_thread_resolves_ideal_core_and_validates() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        guest.write_register(1, 0x8010_0000); // entry
        guest.write_register(4, 40); // priority

        // cpuid = -2 (IdealCoreUseProcessValue) resolves to the process default
        // core (0) and succeeds.
        guest.write_register(5, 0xFFFF_FFFE); // -2
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .unwrap();
        assert_ne!(guest.read_register(1) as i32, 0, "got a thread handle");

        // A concrete in-range core succeeds.
        guest.write_register(5, 1);
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .unwrap();
        assert_ne!(guest.read_register(1) as i32, 0);

        // An out-of-range core and any other negative cpuid return Horizon
        // `InvalidCpuCore` in X0 (rather than aborting the process).
        guest.write_register(5, 99);
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .expect("returns Horizon result in X0");
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_CPU_CORE)
        );
        guest.write_register(5, 0xFFFF_FFFF); // -1 (not a CreateThread sentinel)
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .expect("returns Horizon result in X0");
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_CPU_CORE)
        );
    }

    #[test]
    fn debug_output_is_bounded() {
        let (mut kernel, _pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();
        guest.memory.resize(0x1_0001, b'x');
        let mut output = |guest: &mut MockGuest, len: u64| {
            guest.write_register(0, 0x1000);
            guest.write_register(1, len);
            kernel
                .handle_svc(svc::OUTPUT_DEBUG_STRING, guest, tid)
                .unwrap();
            guest.read_register(0)
        };

        // Oversized strings are rejected unread: the mock panics out of bounds.
        let invalid_size = result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_SIZE);
        for len in [0x1_0001, 1 << 40, u64::MAX] {
            assert_eq!(output(&mut guest, len), invalid_size);
        }
        assert_eq!(output(&mut guest, 0x1_0000), 0);
        assert_eq!(output(&mut guest, 0), 0);

        for index in 0..300u32 {
            guest.write_memory(0x1000, format!("{index:03}").as_bytes());
            assert_eq!(output(&mut guest, 3), 0);
        }
        assert_eq!(kernel.debug_output.len(), 256);
        assert_eq!(kernel.debug_output.front().unwrap(), "044");
        assert_eq!(kernel.debug_output.back().unwrap(), "299");
    }

    #[test]
    fn partial_shared_memory_unmaps_are_rejected() {
        use ryujinx_horizon_common::kernel_result;

        let (mut kernel, pid, _tid) = kernel_with_thread();
        let va = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .stack_region_start;
        kernel.map_shared_memory(pid, va, 0x3000).unwrap();
        kernel.map_shared_memory(pid, va + 0x3000, 0x1000).unwrap();
        let free = kernel.shared_memory_free.clone();

        for (address, size, expected) in [
            (va, 0x1000, kernel_result::INVALID_SIZE),
            // Both mappings at once.
            (va, 0x4000, kernel_result::INVALID_SIZE),
            (va, u64::MAX - 0xFFF, kernel_result::INVALID_SIZE),
            (va + 0x1000, 0x2000, kernel_result::INVALID_MEM_STATE),
            (va + 0x4000, 0x1000, kernel_result::INVALID_MEM_STATE),
        ] {
            assert_eq!(
                kernel.unmap_shared_memory(pid, address, size),
                Err(expected),
                "{address:#x} {size:#x}"
            );
        }
        let page_table = &kernel.process(pid).unwrap().page_table;
        for page in 0..4 {
            assert_eq!(
                page_table.query_memory(va + page * 0x1000).state,
                MemoryState::SHARED_MEMORY
            );
        }
        assert_eq!(kernel.shared_memory_free, free);

        kernel.unmap_shared_memory(pid, va, 0x3000).unwrap();
        assert_eq!(
            kernel.unmap_shared_memory(pid, va, 0x3000),
            Err(kernel_result::INVALID_MEM_STATE)
        );
        kernel
            .unmap_shared_memory(pid, va + 0x3000, 0x1000)
            .unwrap();
        assert!(kernel.shared_memory_mappings.is_empty());
    }

    #[test]
    fn map_and_unmap_shared_memory_region() {
        let (mut kernel, pid, _tid) = kernel_with_thread();
        // Shared memory must be placed outside the heap and alias regions (the
        // guest's VA allocator picks such free space); the stack region qualifies.
        let va = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .stack_region_start;

        // Mapped read-write for population, then tightened to the guest's request.
        kernel
            .map_shared_memory(pid, va, 0x2000)
            .expect("map shared memory");
        {
            let info = kernel.process(pid).unwrap().page_table.query_memory(va);
            assert_eq!(info.state, MemoryState::SHARED_MEMORY);
            assert_eq!(info.permission, KMemoryPermission::READ_AND_WRITE);
        }
        kernel
            .protect_shared_memory(pid, va, 0x2000, KMemoryPermission::READ)
            .expect("protect shared memory");
        assert_eq!(
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .query_memory(va)
                .permission,
            KMemoryPermission::READ
        );

        kernel
            .unmap_shared_memory(pid, va, 0x2000)
            .expect("unmap shared memory");
        assert_eq!(
            kernel
                .process(pid)
                .unwrap()
                .page_table
                .query_memory(va)
                .state,
            MemoryState::UNMAPPED
        );

        // A non-page-aligned (or zero) size is rejected before touching the table.
        assert!(kernel.map_shared_memory(pid, va, 0x800).is_err());
        assert!(kernel.map_shared_memory(pid, va, 0).is_err());
    }

    #[test]
    fn shared_memory_pool_allocates_disjoint_from_application_heap_and_coalesces() {
        let (mut kernel, pid, _tid) = kernel_with_thread();
        let va1 = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .stack_region_start;
        let va2 = va1 + 0x4000;

        kernel
            .map_shared_memory(pid, va1, 0x2000)
            .expect("map first shmem");
        kernel
            .map_shared_memory(pid, va2, 0x4000)
            .expect("map second shmem");

        let (pa1, sz1) = kernel.shared_memory_mappings[&(pid, va1)];
        let (pa2, sz2) = kernel.shared_memory_mappings[&(pid, va2)];
        assert!(pa1 >= super::SHARED_MEMORY_POOL_BASE);
        assert_eq!(sz1, 0x2000);
        assert_eq!(pa2, pa1 + 0x2000);
        assert_eq!(sz2, 0x4000);

        // Unmapping both regions returns and coalesces the entire pool.
        kernel
            .unmap_shared_memory(pid, va1, 0x2000)
            .expect("unmap first");
        kernel
            .unmap_shared_memory(pid, va2, 0x4000)
            .expect("unmap second");
        assert_eq!(
            kernel.shared_memory_free,
            vec![(
                super::SHARED_MEMORY_POOL_BASE,
                super::SHARED_MEMORY_POOL_SIZE
            )]
        );
    }

    #[test]
    fn create_session_and_core_mask_via_svc() {
        let (mut kernel, pid, tid) = kernel_with_thread();
        let mut guest = MockGuest::new();

        // CreateSession returns server + client handles to one live session.
        kernel
            .handle_svc(svc::CREATE_SESSION, &mut guest, tid)
            .unwrap();
        let server = guest.read_register(1) as i32;
        let client = guest.read_register(2) as i32;
        assert_ne!(server, 0);
        assert_ne!(client, 0);
        for handle in [server, client] {
            match kernel.process(pid).unwrap().handle_table.get_object(handle) {
                Some(KObjectId::Session(id)) => assert!(kernel.session(id).is_some()),
                other => panic!("expected a session handle, got {other:?}"),
            }
        }

        // Create a thread (to get a handle), then round-trip its core mask.
        guest.write_register(1, 0x8010_0000);
        guest.write_register(4, 40);
        guest.write_register(5, 0);
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, tid)
            .unwrap();
        let thread_handle = guest.read_register(1) as i32;

        // Passing a preferred core not present in the affinity mask is rejected
        // with `InvalidCombination` (matching Horizon `svcSetThreadCoreMask`).
        guest.write_register(0, thread_handle as u64);
        guest.write_register(1, 2); // preferred core 2
        guest.write_register(2, 0b1010); // missing bit 2
        kernel
            .handle_svc(svc::SET_THREAD_CORE_MASK, &mut guest, tid)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(ryujinx_horizon_common::kernel_result::INVALID_COMBINATION)
        );

        guest.write_register(0, thread_handle as u64);
        guest.write_register(1, 2); // preferred core
        guest.write_register(2, 0b1110); // affinity mask (includes core 2)
        kernel
            .handle_svc(svc::SET_THREAD_CORE_MASK, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        guest.write_register(2, thread_handle as u64);
        kernel
            .handle_svc(svc::GET_THREAD_CORE_MASK, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(1), 2);
        assert_eq!(guest.read_register(2), 0b1110);
    }

    #[test]
    fn set_thread_core_mask_updates_active_core_and_handles_sentinels() {
        // `svcGetCurrentProcessorNumber` reports the thread's assigned core
        // (`active_core`); pinning a thread to a new core via `SetThreadCoreMask`
        // must move it, so the guest sees its real core. Mirrors C#
        // `KThread.SetCoreAndAffinityMask` (which has no preemptive scheduler here,
        // so `active_core` tracks the assignment).
        let (mut kernel, pid, main) = kernel_with_thread();
        let mut guest = MockGuest::new();
        guest.write_register(1, 0x8010_0000); // entry
        guest.write_register(4, 40); // priority
        guest.write_register(5, 0); // created on core 0
        kernel
            .handle_svc(svc::CREATE_THREAD, &mut guest, main)
            .unwrap();
        let handle = guest.read_register(1) as i32;
        let target = kernel.resolve_thread(pid, handle).unwrap();
        assert_eq!(kernel.threads.get(&target).unwrap().active_core, 0);

        // Pin to core 1 (affinity = bit 1): the active core (0) is no longer in
        // the affinity, so it migrates to the new preferred core.
        let pin = |k: &mut KernelContext, g: &mut MockGuest, core: u64, mask: u64| {
            g.write_register(0, handle as u64);
            g.write_register(1, core);
            g.write_register(2, mask);
            k.handle_svc(svc::SET_THREAD_CORE_MASK, g, main).unwrap();
        };
        pin(&mut kernel, &mut guest, 1, 0b10);
        assert_eq!(kernel.threads.get(&target).unwrap().active_core, 1);
        guest.write_register(0, 0); // current thread = the target via tid
        kernel
            .handle_svc(svc::GET_CURRENT_PROCESSOR_NUMBER, &mut guest, target)
            .unwrap();
        assert_eq!(
            guest.read_register(0),
            1,
            "GetCurrentProcessorNumber reports the new core"
        );

        // `-3` (IdealCoreDontUpdate) keeps the preferred core; widening the
        // affinity to include core 1 leaves the (still-permitted) active core put.
        pin(&mut kernel, &mut guest, 0xFFFF_FFFD, 0b111);
        assert_eq!(kernel.threads.get(&target).unwrap().active_core, 1);
        assert_eq!(kernel.threads.get(&target).unwrap().preferred_core, 1);

        // `-1` (IdealCoreDontCare) with an affinity excluding the active core
        // moves it to the highest permitted core AND preserves `-1` in
        // `GetThreadCoreMask` so games inheriting parent masks via
        // `GetThreadCoreMask` -> `SetThreadCoreMask` never get an invalid
        // `(old_core, new_mask)` combination (Splatoon 3 v10.1.0 regression).
        pin(&mut kernel, &mut guest, 0xFFFF_FFFF, 0b1100);
        assert_eq!(kernel.threads.get(&target).unwrap().active_core, 3);
        assert_eq!(kernel.threads.get(&target).unwrap().preferred_core, -1);

        guest.write_register(2, handle as u64);
        kernel
            .handle_svc(svc::GET_THREAD_CORE_MASK, &mut guest, main)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        let inherited_core = guest.read_register(1);
        let inherited_mask = guest.read_register(2);
        assert_eq!(inherited_core, 0xFFFF_FFFF);
        assert_eq!(inherited_mask, 0b1100);

        pin(&mut kernel, &mut guest, inherited_core, inherited_mask);
        assert_eq!(
            guest.read_register(0),
            0,
            "inheriting IdealCoreDontCare via GetThreadCoreMask -> SetThreadCoreMask must succeed"
        );
    }

    #[test]
    fn unpermitted_svc_is_rejected() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(
                0x0100_0000_0000_8000,
                "App",
                KProcessCapabilities::default(),
            )
            .unwrap();
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        let mut guest = MockGuest::new();
        assert_eq!(
            kernel.handle_svc(svc::EXIT_PROCESS, &mut guest, tid),
            Err(SvcError::NotPermitted(svc::EXIT_PROCESS))
        );
    }

    #[test]
    fn sleep_thread_positive_timeout_blocks_until_timer_wakes() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        kernel.start_thread(tid);
        let mut guest = MockGuest::new();

        // Zero / negative timeout is a cooperative yield (thread stays runnable).
        guest.write_register(0, 0);
        kernel
            .handle_svc(svc::SLEEP_THREAD, &mut guest, tid)
            .unwrap();
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "timeout=0 yields without blocking"
        );

        // Positive timeout blocks the thread until the timer fires.
        guest.write_register(0, 10_000_000); // 10 ms
        kernel
            .handle_svc(svc::SLEEP_THREAD, &mut guest, tid)
            .unwrap();
        assert!(
            !kernel.thread(tid).unwrap().is_runnable(),
            "positive timeout blocks thread"
        );
        assert!(kernel.condvar_timeout(tid), "timer wakes sleeping thread");
        assert!(
            kernel.thread(tid).unwrap().is_runnable(),
            "woken thread is runnable again"
        );
    }

    #[test]
    fn get_system_tick_tracks_19_2mhz_clock_monotonically() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        let mut guest = MockGuest::new();

        kernel
            .handle_svc(svc::GET_SYSTEM_TICK, &mut guest, tid)
            .unwrap();
        let t0 = guest.read_register(0);
        std::thread::sleep(std::time::Duration::from_millis(10));
        kernel
            .handle_svc(svc::GET_SYSTEM_TICK, &mut guest, tid)
            .unwrap();
        let t1 = guest.read_register(0);
        // 10ms at 19.2 MHz is 192,000 ticks; assert at least 50,000 (plenty of margin).
        assert!(
            t1.saturating_sub(t0) >= 50_000,
            "expected ~192k ticks in 10ms at 19.2MHz, got {}",
            t1.saturating_sub(t0)
        );
    }

    #[test]
    fn get_info_random_entropy_and_unknown_enum_error() {
        use ryujinx_horizon_common::kernel_result;

        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        let mut guest = MockGuest::new();

        let mut any_nonzero = false;
        for sub in 0..4u64 {
            guest.write_register(1, info::RANDOM_ENTROPY);
            guest.write_register(2, 0);
            guest.write_register(3, sub);
            kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0, "RandomEntropy[{sub}] succeeds");
            any_nonzero |= guest.read_register(1) != 0;
        }
        assert!(any_nonzero, "process random entropy must not be all zeros");

        // sub_id = 4 -> InvalidCombination
        guest.write_register(1, info::RANDOM_ENTROPY);
        guest.write_register(2, 0);
        guest.write_register(3, 4);
        kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(kernel_result::INVALID_COMBINATION)
        );

        // Unknown info_id -> InvalidEnumValue (not silent 0!)
        guest.write_register(1, 999);
        guest.write_register(2, 0);
        guest.write_register(3, 0);
        kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
        assert_eq!(
            guest.read_register(0),
            result_code_x0(kernel_result::INVALID_ENUM_VALUE)
        );
    }

    #[test]
    fn condvar_timeout_does_not_reacquire_mutex_matching_horizon_abi() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        let holder = kernel.create_thread(pid, "holder", 0, 0, 0, 44, 0);
        kernel.start_thread(waiter);
        kernel.start_thread(holder);
        let mut guest = MockGuest::new();

        let mutex_addr = 0x1000u64;
        let condvar_addr = 0x1004u64;
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let holder_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, holder)
                .unwrap()
                .to_ne_bytes(),
        );

        // Waiter holds mutex and enters WaitProcessWideKeyAtomic (releases mutex -> 0).
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        guest.write_register(0, mutex_addr);
        guest.write_register(1, condvar_addr);
        guest.write_register(2, u64::from(waiter_tag));
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, waiter)
            .unwrap();
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(read_lock_word(&guest, mutex_addr), 0);

        // Timeout fires while mutex is free: Horizon / C# KThread.TimeUp wakes the
        // waiter immediately with `TimedOut` WITHOUT writing `waiter_tag` into the
        // mutex (userspace `nn::os::TimedWaitConditionVariable` re-locks it itself).
        assert!(kernel.condvar_timeout_with_memory(&mut guest, waiter));
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(
            read_lock_word(&guest, mutex_addr),
            0,
            "mutex stays unlocked on timeout"
        );
        assert_eq!(kernel.take_condvar_result(waiter), timed_out_code());

        // Second scenario: signalled while contended, then timer fires before unlock
        // (C# KAddressArbiter.cs:179): removes waiter from mutex queue and wakes
        // with TimedOut without taking ownership.
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        guest.write_register(0, mutex_addr);
        guest.write_register(1, condvar_addr);
        guest.write_register(2, u64::from(waiter_tag));
        guest.write_register(3, 1_000_000);
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, waiter)
            .unwrap();
        guest.write_memory(mutex_addr, &holder_tag.to_le_bytes());
        guest.write_register(0, condvar_addr);
        guest.write_register(1, 1);
        kernel
            .handle_svc(svc::SIGNAL_PROCESS_WIDE_KEY, &mut guest, holder)
            .unwrap();
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(
            read_lock_word(&guest, mutex_addr),
            holder_tag | MUTEX_HAS_LISTENERS_MASK
        );
        assert!(kernel.condvar_timeout_with_memory(&mut guest, waiter));
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.take_condvar_result(waiter), timed_out_code());
    }

    #[test]
    fn condvar_zero_timeout_does_not_leak_condvar_waiter() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        kernel.start_thread(waiter);
        let mut guest = MockGuest::new();

        let mutex_addr = 0x1000u64;
        let condvar_addr = 0x1004u64;
        let tag = 0x0008_0001u32;
        guest.write_memory(mutex_addr, &tag.to_le_bytes());
        guest.write_register(0, mutex_addr);
        guest.write_register(1, condvar_addr);
        guest.write_register(2, u64::from(tag));
        guest.write_register(3, 0); // zero timeout
        kernel
            .handle_svc(svc::WAIT_PROCESS_WIDE_KEY_ATOMIC, &mut guest, waiter)
            .unwrap();
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(guest.read_register(0), u64::from(timed_out_code()));
        assert!(!kernel.condvar_timed_out.contains(&waiter));
        assert_eq!(kernel.arbiter.condvar_waiter_count(condvar_addr), 0);
    }

    #[test]
    fn stale_timer_generation_cannot_timeout_subsequent_infinite_or_finite_wait() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "App", all_svcs()).unwrap();
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        kernel.start_thread(waiter);

        // Wait #1: finite condvar wait (1 ms).
        kernel.condvar_wait(0x1000, 0x1004, 0x2000_0001, waiter, 1_000_000);
        let gen1 = kernel.current_wait_generation(waiter);

        // Woken early by signal (racing a `KTimeManager` timer already popped for `gen1`).
        let (woken, _) = kernel.condvar_signal(0x1004, 1);
        assert_eq!(woken, vec![waiter]);
        assert_eq!(kernel.take_condvar_result(waiter), 0);

        // Wait #2: infinite `nn::os::WaitEvent` condvar wait (`timeout = -1`).
        kernel.condvar_wait(0x1000, 0x1008, 0x2000_0001, waiter, -1);
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        // Neither a stale `gen1` timer nor even an untagged `condvar_timeout` may wake an infinite wait!
        assert!(!kernel.condvar_timeout_for_generation(waiter, gen1));
        assert!(!kernel.condvar_timeout(waiter));
        assert!(!kernel.thread(waiter).unwrap().is_runnable());

        // Wake Wait #2 by signal, then enter Wait #3 (a NEW finite wait).
        let (woken2, _) = kernel.condvar_signal(0x1008, 1);
        assert_eq!(woken2, vec![waiter]);
        assert_eq!(kernel.take_condvar_result(waiter), 0);

        kernel.condvar_wait(0x1000, 0x100C, 0x2000_0001, waiter, 5_000_000);
        let gen3 = kernel.current_wait_generation(waiter);
        assert_ne!(gen1, gen3);
        // Stale timer from `gen1` must NOT prematurely time out `gen3`!
        assert!(!kernel.condvar_timeout_for_generation(waiter, gen1));
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        // Matching timer for `gen3` DOES time out `gen3`.
        assert!(kernel.condvar_timeout_for_generation(waiter, gen3));
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.take_condvar_result(waiter), timed_out_code());
    }

    #[test]
    fn scheduler_selects_one_per_core_and_balances_affinity() {
        // Two threads pinned exclusively to core 1 at equal priority 40 (exact
        // Link's Awakening movie extractor feeder scenario): only ONE runs on
        // core 1 at a time, and non-preemptively stays selected until it blocks
        // or yields — while a multi-core-affinity thread automatically balances
        // onto an idle core 2.
        let (mut kernel, pid, main) = kernel_with_thread();
        let feeder_v = kernel.create_thread(pid, "feeder_v", 0x1000, 0, 0x2000, 40, 1);
        let feeder_a = kernel.create_thread(pid, "feeder_a", 0x1000, 0, 0x3000, 40, 1);
        let worker_any = kernel.create_thread(pid, "worker_any", 0x1000, 0, 0x4000, 44, 0);
        // Allow `worker_any` on cores 0, 1, 2.
        kernel.threads.get_mut(&worker_any).unwrap().affinity_mask = 0b111;
        kernel.start_thread(feeder_v);
        kernel.start_thread(feeder_a);
        kernel.start_thread(worker_any);

        let sel = kernel.select_scheduled_threads();
        assert_eq!(sel[0], Some(main));
        assert_eq!(sel[1], Some(feeder_v));
        assert_eq!(
            sel[2],
            Some(worker_any),
            "idle core 2 pulls suggested affinity thread from core 0"
        );
        assert_eq!(sel[3], None);
        // `feeder_a` is pinned solely to core 1 -> must NOT run concurrently with `feeder_v`.
        assert!(!sel.contains(&Some(feeder_a)));

        // Re-selecting without blocking or yielding keeps `feeder_v` on core 1.
        assert_eq!(kernel.select_scheduled_threads()[1], Some(feeder_v));

        // Explicit `svcSleepThread(0)` yield rotates `feeder_v` -> `feeder_a`.
        let mut guest = MockGuest::new();
        guest.write_register(0, 0);
        kernel
            .handle_svc(svc::SLEEP_THREAD, &mut guest, feeder_v)
            .unwrap();
        assert_eq!(kernel.select_scheduled_threads()[1], Some(feeder_a));
    }

    #[test]
    fn scheduler_requeues_on_priority_core_activity_and_pi() {
        let (mut kernel, pid, main) = kernel_with_thread();
        // `low` (prio 44) and `mid` (prio 42) share core 0; `high` (prio 40) on core 1.
        let low = main; // prio 44 on core 0
        let mid = kernel.create_thread(pid, "mid", 0x1000, 0, 0x2000, 42, 0);
        let high = kernel.create_thread(pid, "high", 0x1000, 0, 0x3000, 40, 1);
        let low_h = kernel.generate_thread_handle(pid, low).unwrap();
        let mid_h = kernel.generate_thread_handle(pid, mid).unwrap();
        let high_h = kernel.generate_thread_handle(pid, high).unwrap();
        kernel.start_thread(mid);
        kernel.start_thread(high);

        // `mid` (prio 42) preempts `low` (prio 44) on core 0.
        let sel = kernel.select_scheduled_threads();
        assert_eq!(sel[0], Some(mid));
        assert_eq!(sel[1], Some(high));

        // `high` blocks on a userspace mutex owned by `low`: priority inheritance
        // boosts `low` to prio 40, preempting `mid` on core 0!
        let mut guest = MockGuest::new();
        let low_tag = u32::from_ne_bytes(low_h.to_ne_bytes());
        let high_tag = u32::from_ne_bytes(high_h.to_ne_bytes());
        guest.write_memory(0x1000, &(low_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes());
        guest.write_register(0, u64::from(low_tag));
        guest.write_register(1, 0x1000);
        guest.write_register(2, u64::from(high_tag));
        kernel
            .handle_svc(svc::ARBITRATE_LOCK, &mut guest, high)
            .unwrap();
        assert_eq!(kernel.thread(low).unwrap().priority, 40);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(low));

        // `low` unlocks the mutex: `low` returns to prio 44, `high` wakes on core 1,
        // and `mid` (prio 42) resumes on core 0.
        guest.write_register(0, 0x1000);
        kernel
            .handle_svc(svc::ARBITRATE_UNLOCK, &mut guest, low)
            .unwrap();
        assert_eq!(kernel.thread(low).unwrap().priority, 44);
        let sel2 = kernel.select_scheduled_threads();
        assert_eq!(sel2[0], Some(mid));
        assert_eq!(sel2[1], Some(high));

        // `svcSetThreadActivity(mid, pause=true)` unschedules `mid`, so `low` runs on core 0.
        kernel.set_thread_activity(pid, high, mid_h, true).unwrap();
        assert_eq!(kernel.select_scheduled_threads()[0], Some(low));
        kernel.set_thread_activity(pid, high, mid_h, false).unwrap();
        assert_eq!(kernel.select_scheduled_threads()[0], Some(mid));

        // `svcSetThreadPriority(low, 30)` moves `low` ahead of `mid` in scheduler.
        guest.write_register(0, low_h as u64);
        guest.write_register(1, 30);
        kernel
            .handle_svc(svc::SET_THREAD_PRIORITY, &mut guest, high)
            .unwrap();
        assert_eq!(kernel.select_scheduled_threads()[0], Some(low));

        // `svcSetThreadCoreMask(low, core=2, mask=0b100)` migrates runnable `low` to core 2.
        guest.write_register(0, low_h as u64);
        guest.write_register(1, 2);
        guest.write_register(2, 0b100);
        kernel
            .handle_svc(svc::SET_THREAD_CORE_MASK, &mut guest, high)
            .unwrap();
        let sel3 = kernel.select_scheduled_threads();
        assert_eq!(sel3[0], Some(mid));
        assert_eq!(sel3[2], Some(low));
    }

    #[test]
    fn scheduler_preemption_rotates_priority_59_only() {
        let (mut kernel, pid, _main) = kernel_with_thread();
        let a = kernel.create_thread(pid, "a59", 0x1000, 0, 0x2000, 59, 1);
        let b = kernel.create_thread(pid, "b59", 0x1000, 0, 0x3000, 59, 1);
        let c = kernel.create_thread(pid, "c40", 0x1000, 0, 0x4000, 40, 2);
        let d = kernel.create_thread(pid, "d40", 0x1000, 0, 0x5000, 40, 2);
        kernel.start_thread(a);
        kernel.start_thread(b);
        kernel.start_thread(c);
        kernel.start_thread(d);

        let sel1 = kernel.select_scheduled_threads();
        assert_eq!(sel1[1], Some(a));
        assert_eq!(sel1[2], Some(c));

        kernel.rotate_preemption_queues();
        let sel2 = kernel.select_scheduled_threads();
        assert_eq!(sel2[1], Some(b), "priority 59 rotates on 10ms quantum");
        assert_eq!(
            sel2[2],
            Some(c),
            "priority 40 does NOT rotate on 10ms quantum"
        );
    }

    #[test]
    fn mutex_unlock_pi_deboost_prepends_current_thread_ahead_of_same_prio_sibling() {
        // Regression test for Paper Mario: The Thousand-Year Door boot crash:
        // When `loader` (prio 44, core 0) is boosted to prio 28 by a higher-prio
        // waiter `audio` (prio 28, core 1) and then unlocks that mutex while
        // `main` (prio 44, core 0) is queued behind it, Horizon OS
        // (`KThread.AdjustSchedulingForNewPriority`) MUST prepend `loader` back
        // to the front of core 0's prio-44 queue rather than yielding to `main`.
        let (mut kernel, pid, main) = kernel_with_thread(); // prio 44, core 0
        let loader = kernel.create_thread(pid, "loader", 0x1000, 0, 0x2000, 44, 0);
        let audio = kernel.create_thread(pid, "audio", 0x1000, 0, 0x3000, 28, 1);
        let loader_h = kernel.generate_thread_handle(pid, loader).unwrap();
        let audio_h = kernel.generate_thread_handle(pid, audio).unwrap();
        kernel.start_thread(loader);
        kernel.start_thread(audio);

        // Put `loader` ahead of `main` on core 0 (e.g. `main` blocked then woke).
        kernel.block_thread(main);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(loader));
        kernel.wake_threads(&[main]);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(loader));

        // `audio` (prio 28, core 1) blocks on mutex owned by `loader`, boosting
        // `loader` from prio 44 -> 28.
        let mut guest = MockGuest::new();
        let loader_tag = u32::from_ne_bytes(loader_h.to_ne_bytes());
        let audio_tag = u32::from_ne_bytes(audio_h.to_ne_bytes());
        guest.write_memory(
            0x1000,
            &(loader_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        guest.write_register(0, u64::from(loader_tag));
        guest.write_register(1, 0x1000);
        guest.write_register(2, u64::from(audio_tag));
        kernel
            .handle_svc(svc::ARBITRATE_LOCK, &mut guest, audio)
            .unwrap();
        assert_eq!(kernel.thread(loader).unwrap().priority, 28);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(loader));

        // `loader` unlocks the mutex -> priority drops 28 -> 44, and `loader`
        // MUST remain selected on core 0 ahead of same-priority `main`.
        guest.write_register(0, 0x1000);
        kernel
            .handle_svc(svc::ARBITRATE_UNLOCK, &mut guest, loader)
            .unwrap();
        assert_eq!(kernel.thread(loader).unwrap().priority, 44);
        let sel = kernel.select_scheduled_threads();
        assert_eq!(
            sel[0],
            Some(loader),
            "PI de-boost on svcArbitrateUnlock must prepend current thread ahead of same-prio sibling"
        );
        assert_eq!(sel[1], Some(audio));
    }

    #[test]
    fn reconcile_sync_waits_reports_woke_and_beats_timeout() {
        let (mut kernel, pid, waiter) = kernel_with_thread();
        let event = std::sync::Arc::new(std::sync::Mutex::new(
            crate::threading::KReadableEvent::new(),
        ));
        let handle = kernel
            .register_service_event(pid, std::sync::Arc::clone(&event))
            .unwrap();
        let mut guest = MockGuest::new();
        guest.write_memory(0x1000, &handle.to_le_bytes());
        guest.write_register(1, 0x1000);
        guest.write_register(2, 1);
        guest.write_register(3, 5_000_000); // 5 ms finite timeout
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, waiter)
            .unwrap();
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert!(!kernel.reconcile_sync_waits());

        // Host signals the service event right as the timer races:
        // calling `reconcile_sync_waits` first delivers `Success` (0) instead of `TimedOut`.
        let wait_gen = kernel.current_wait_generation(waiter);
        event.lock().unwrap().signal();
        assert!(kernel.reconcile_sync_waits());
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert!(!kernel.condvar_timeout_for_generation(waiter, wait_gen));
        assert_eq!(kernel.take_sync_result(waiter), (0, 0));
    }

    #[test]
    fn wait_on_readable_event_wakes_on_signal_or_timeout() {
        let (mut kernel, _pid, waiter) = kernel_with_thread();
        let event = std::sync::Arc::new(std::sync::Mutex::new(
            crate::threading::KReadableEvent::new(),
        ));

        // Unsignalled event parks the thread off-core and wakes via `reconcile_sync_waits`.
        assert!(kernel.wait_on_readable_event(waiter, std::sync::Arc::clone(&event), true));
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert!(!kernel.reconcile_sync_waits());
        event.lock().unwrap().signal();
        assert!(kernel.reconcile_sync_waits());
        assert!(kernel.thread(waiter).unwrap().is_runnable());

        // Already-signalled event does not block at all.
        assert!(!kernel.wait_on_readable_event(waiter, std::sync::Arc::clone(&event), true));
        assert!(kernel.thread(waiter).unwrap().is_runnable());

        // Timeout cleans up the parked wait and wakes the thread.
        event.lock().unwrap().clear();
        assert!(kernel.wait_on_readable_event(waiter, std::sync::Arc::clone(&event), true));
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        let wait_gen = kernel.current_wait_generation(waiter);
        assert!(kernel.condvar_timeout_for_generation(waiter, wait_gen));
        assert!(kernel.thread(waiter).unwrap().is_runnable());
    }

    /// Issues a blocking `svcWaitSynchronization` on `handles` from `tid`.
    fn wait_on_handles(kernel: &mut KernelContext, tid: u32, handles: &[i32], timeout: u64) {
        let mut guest = MockGuest::new();
        for (i, handle) in handles.iter().enumerate() {
            guest.write_memory(0x1000 + i as u64 * 4, &handle.to_le_bytes());
        }
        guest.write_register(1, 0x1000);
        guest.write_register(2, handles.len() as u64);
        guest.write_register(3, timeout);
        kernel
            .handle_svc(svc::WAIT_SYNCHRONIZATION, &mut guest, tid)
            .unwrap();
    }

    /// With a result slot attached, every wake publishes the wait's outcome under
    /// the kernel lock, matching what `take_*_result` reports without one.
    #[test]
    fn wakes_publish_wait_results_to_the_attached_slot() {
        let (mut kernel, pid, waiter) = kernel_with_thread();
        let slot = std::sync::Arc::new(crate::threading::WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));
        let events: Vec<_> = (0..10)
            .map(|_| {
                std::sync::Arc::new(std::sync::Mutex::new(
                    crate::threading::KReadableEvent::new(),
                ))
            })
            .collect();
        let handles: Vec<i32> = events
            .iter()
            .map(|e| {
                kernel
                    .register_service_event(pid, std::sync::Arc::clone(e))
                    .unwrap()
            })
            .collect();

        // Signaled: the index is reported and every registration is dropped,
        // including for a list long enough to spill to the heap.
        wait_on_handles(&mut kernel, waiter, &handles, u64::MAX);
        assert_eq!(slot.generation(), kernel.current_wait_generation(waiter));
        assert_eq!(slot.take(), None, "still parked");
        assert!(events[9].lock().unwrap().signal_from_host().is_none());
        assert!(kernel.reconcile_sync_waits());
        assert_eq!(slot.generation(), kernel.current_wait_generation(waiter));
        assert_eq!(slot.take(), Some((0, 9)));
        assert!(events.iter().all(|e| e.lock().unwrap().waiter_count() == 0));

        // Timed out: the stale timer's generation no longer matches the slot.
        wait_on_handles(&mut kernel, waiter, &handles[..1], 5_000_000);
        let timer_generation = kernel.current_wait_generation(waiter);
        assert_eq!(slot.generation(), timer_generation);
        assert!(kernel.condvar_timeout_for_generation(waiter, timer_generation));
        assert_eq!(slot.take(), Some((timed_out_code(), 0)));
        assert_ne!(slot.generation(), timer_generation);
        assert_eq!(events[0].lock().unwrap().waiter_count(), 0);

        // Condition variable and arbiter waits.
        let mut guest = MockGuest::new();
        kernel.condvar_wait(0x1100, 0x1200, 1, waiter, -1);
        kernel.signal_process_wide_key(&mut guest, 0x1200, 1);
        assert_eq!(slot.take(), Some((0, 0)));
        guest.write_register(0, 0x1300);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 0);
        guest.write_register(3, 5_000_000);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, waiter)
            .unwrap();
        assert!(kernel.condvar_timeout(waiter));
        assert_eq!(slot.take(), Some((timed_out_code(), 0)));

        // A sleep reports nothing.
        kernel.sleep_thread_timed(waiter);
        assert!(kernel.condvar_timeout(waiter));
        assert_eq!(slot.take(), None);
    }

    /// A guest signal wakes both kinds of waiter on a service event directly, and
    /// a deferred doorbell listener only runs once the caller takes it.
    #[test]
    fn guest_signal_wakes_ipc_waiters_and_defers_the_doorbell() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (mut kernel, pid, waiter) = kernel_with_thread();
        let signaler = kernel.create_thread(pid, "signaler", 0x1000, 0, 0x8000, 44, 1);
        kernel.start_thread(signaler);
        let rings = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&rings);
        let event = std::sync::Arc::new(std::sync::Mutex::new(
            crate::threading::KReadableEvent::new(),
        ));
        event
            .lock()
            .unwrap()
            .set_on_guest_signal(std::sync::Arc::new(move || {
                counter.fetch_add(1, Ordering::Relaxed);
            }));
        let handle = kernel
            .register_service_event(pid, std::sync::Arc::clone(&event))
            .unwrap();
        kernel.set_defer_guest_signals(true);

        assert!(kernel.wait_on_readable_event(waiter, std::sync::Arc::clone(&event), false));
        let mut guest = MockGuest::new();
        guest.write_register(0, handle as u64);
        kernel
            .handle_svc(svc::SIGNAL_EVENT, &mut guest, signaler)
            .unwrap();
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert!(!kernel.reconcile_sync_waits(), "nothing left to deliver");
        assert_eq!(rings.load(Ordering::Relaxed), 0, "deferred");
        let listeners = kernel.take_guest_signals();
        assert_eq!(listeners.len(), 1);
        for listener in listeners {
            listener();
        }
        assert_eq!(rings.load(Ordering::Relaxed), 1);
        assert!(kernel.take_guest_signals().is_empty());
    }

    #[test]
    fn preemption_pinning_prevents_priority_inversion_until_svc_0x36() {
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX << 28;
        let pid = kernel.create_process(1, "pin_test", caps).unwrap();
        let low = kernel.create_thread(pid, "worker", 0x1000, 0, 0x8000, 58, 0);
        let high = kernel.create_thread(pid, "main", 0x2000, 0, 0x9000, 44, 0);
        kernel.start_thread(low);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(low));

        // Higher-priority `high` becomes runnable on core 0 while `low` holds a
        // user spinlock (`TLS[0x100] != 0`): pinning `low` keeps it running on
        // core 0 until it issues `svcSynchronizePreemptionState` (`SVC 0x36`).
        kernel.start_thread(high);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(high));
        assert!(kernel.try_pin_thread(pid, 0, low));
        assert!(kernel.is_thread_pinned(pid, low));
        assert!(!kernel.try_pin_thread(pid, 0, low));
        assert_eq!(kernel.thread(low).unwrap().priority, 27);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(low));

        // `low` releases the spinlock and calls `SVC 0x36` -> unpinned, priority
        // restored to 58, and `high` immediately takes core 0.
        let mut guest = MockGuest::new();
        kernel
            .handle_svc(svc::SYNCHRONIZE_PREEMPTION_STATE, &mut guest, low)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert!(!kernel.is_thread_pinned(pid, low));
        assert_eq!(kernel.thread(low).unwrap().priority, 58);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(high));
    }

    #[test]
    fn preemption_pinning_blocks_migration_and_clears_on_terminate() {
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        let pid = kernel.create_process(1, "pin_mig", caps).unwrap();
        let worker = kernel.create_thread(pid, "worker", 0x1000, 0, 0x8000, 50, 0);
        let sibling = kernel.create_thread(pid, "sibling", 0x2000, 0, 0x9000, 40, 1);
        kernel.start_thread(worker);
        kernel.start_thread(sibling);
        // Allow `sibling` on cores 0 and 1.
        let mut guest = MockGuest::new();
        guest.write_register(0, SELF_THREAD_HANDLE as u64);
        guest.write_register(1, 1);
        guest.write_register(2, 0b11);
        kernel
            .handle_svc(svc::SET_THREAD_CORE_MASK, &mut guest, sibling)
            .unwrap();

        assert!(kernel.try_pin_thread(pid, 0, worker));
        // If the pinned thread blocks, core 0 must NOT load-balance `sibling`
        // onto core 0 while `worker` owns the pin.
        kernel.sleep_thread_timed(worker);
        let sel = kernel.select_scheduled_threads();
        assert_eq!(sel[0], None);
        assert_eq!(sel[1], Some(sibling));

        // Terminating a pinned thread releases the per-core pin cleanly.
        kernel.terminate_thread_by_id(worker);
        assert!(!kernel.is_thread_pinned(pid, worker));
        assert_eq!(kernel.process(pid).unwrap().pinned_threads[0], None);
    }

    #[test]
    fn preemption_pinning_preserves_deferred_priority_and_core_mask_updates() {
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX << 28;
        let pid = kernel.create_process(1, "pin_defer", caps).unwrap();
        let tid = kernel.create_thread(pid, "worker", 0x1000, 0, 0x8000, 50, 0);
        kernel.start_thread(tid);
        assert!(kernel.try_pin_thread(pid, 0, tid));

        let mut guest = MockGuest::new();
        // Change priority and core mask while pinned: active core stays 0,
        // `svcGetThreadCoreMask` sees the new saved values, and unpinning
        // applies both saved values.
        guest.write_register(0, SELF_THREAD_HANDLE as u64);
        guest.write_register(1, 42);
        kernel
            .handle_svc(svc::SET_THREAD_PRIORITY, &mut guest, tid)
            .unwrap();
        guest.write_register(0, SELF_THREAD_HANDLE as u64);
        guest.write_register(1, 2);
        guest.write_register(2, 0b0100);
        kernel
            .handle_svc(svc::SET_THREAD_CORE_MASK, &mut guest, tid)
            .unwrap();
        assert_eq!(kernel.thread(tid).unwrap().active_core, 0);
        assert_eq!(kernel.thread(tid).unwrap().priority, 27);

        guest.write_register(2, SELF_THREAD_HANDLE as u64);
        kernel
            .handle_svc(svc::GET_THREAD_CORE_MASK, &mut guest, tid)
            .unwrap();
        assert_eq!(guest.read_register(1), 2);
        assert_eq!(guest.read_register(2), 0b0100);

        kernel
            .handle_svc(svc::SYNCHRONIZE_PREEMPTION_STATE, &mut guest, tid)
            .unwrap();
        assert_eq!(kernel.thread(tid).unwrap().priority, 42);
        assert_eq!(kernel.thread(tid).unwrap().active_core, 2);
        assert_eq!(kernel.thread(tid).unwrap().affinity_mask, 0b0100);
    }

    #[test]
    fn extended_dram_modes_configure_pool_and_get_info() {
        for (dram_gib, expected_pool) in [
            (4, 3285 * 1024 * 1024),
            (6, 4916 * 1024 * 1024),
            (8, 6964 * 1024 * 1024),
            (12, 10_240 * 1024 * 1024),
        ] {
            let mut kernel = KernelContext::with_dram_gib(4, dram_gib);
            assert_eq!(kernel.application_pool_size(), expected_pool);
            let mut caps = KProcessCapabilities::default();
            caps.svc_access_mask.fill(0xFF);
            let layout =
                crate::memory::program_address_space_layout_with_dram(0x20_0000, dram_gib >= 12);
            let pid = kernel
                .create_process_with_backend_and_layout(
                    1,
                    "dram_test",
                    caps,
                    Box::new(crate::memory::NullBackend),
                    layout,
                )
                .unwrap();
            let tid = kernel.create_thread(pid, "main", 0x1000, 0, 0x8000, 44, 0);
            kernel.start_thread(tid);
            let mut guest = MockGuest::new();
            guest.write_register(1, super::info::TOTAL_MEMORY_SIZE);
            guest.write_register(2, SELF_PROCESS_HANDLE as u64);
            guest.write_register(3, 0);
            kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0);
            let expected_total =
                (layout.heap_region_end - layout.heap_region_start).min(expected_pool);
            assert_eq!(guest.read_register(1), expected_total);
        }
    }

    #[test]
    fn switch2_get_info_ids_and_six_core_tick_count() {
        let mut kernel = KernelContext::with_dram_gib(6, 12);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_cpu_cores_mask = 0x3F;
        let layout = crate::memory::program_address_space_layout_switch2(0x20_0000);
        let pid = kernel
            .create_process_with_backend_and_layout(
                0x0400_4860_24DE_C000,
                "s2_test",
                caps,
                Box::new(crate::memory::NullBackend),
                layout,
            )
            .unwrap();
        let tid = kernel.create_thread(pid, "main", 0x1000, 0, 0x8000, 44, 5);
        kernel.start_thread(tid);
        let mut guest = MockGuest::new();

        for (id, expected) in [
            (
                super::info::SWITCH2_EXT_REGION_ADDRESS,
                layout.alias_region_end,
            ),
            (super::info::SWITCH2_EXT_REGION_SIZE, 0),
            (super::info::SWITCH2_RESERVED_31, 0),
            (super::info::SWITCH2_RESERVED_32, 0),
            (super::info::SWITCH2_PAGE_GRANULE, crate::memory::PAGE_SIZE),
        ] {
            guest.write_register(1, id);
            guest.write_register(2, SELF_PROCESS_HANDLE as u64);
            guest.write_register(3, 0);
            kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
            assert_eq!(guest.read_register(0), 0, "info id {id} failed");
            assert_eq!(guest.read_register(1), expected, "info id {id} mismatch");
        }

        // Core 5 must be valid for THREAD_TICK_COUNT on a 6-core Switch 2 kernel.
        guest.write_register(1, super::info::THREAD_TICK_COUNT);
        guest.write_register(2, SELF_THREAD_HANDLE as u64);
        guest.write_register(3, 5);
        kernel.handle_svc(svc::GET_INFO, &mut guest, tid).unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert!(guest.read_register(1) > 0);
    }

    #[test]
    fn scheduler_yield_hints_and_arbiter_buckets_stay_consistent() {
        use crate::threading::address_arbiter::arbiter_bucket_index;
        use std::sync::atomic::Ordering;

        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        let pid = kernel.create_process(1, "hints", caps).unwrap();
        let t0 = kernel.create_thread(pid, "t0", 0x1000, 0, 0x8000, 30, 0);
        let t1 = kernel.create_thread(pid, "t1", 0x1000, 0, 0x9000, 40, 0);
        kernel.start_thread(t0);
        assert!(kernel.is_sched_dirty());
        let sel = kernel.select_scheduled_threads();
        assert!(!kernel.is_sched_dirty());
        let hints = kernel.scheduler_yield_hints(&sel);
        assert!(!hints.same_prio[0]);
        assert!(!hints.has_unselected);
        assert!(hints.yield_to_any_noop[0]);
        assert!(!hints.eligible_yield_neg1[0]);

        // Starting a lower-priority sibling on core 0 marks `has_unselected`,
        // while `same_prio[0]` and `eligible_yield_neg1[0]` remain false
        // (prio 40 > selected prio 30, and only 1 thread at prio 30).
        kernel.start_thread(t1);
        assert!(kernel.is_sched_dirty());
        let sel2 = kernel.select_scheduled_threads();
        let hints2 = kernel.scheduler_yield_hints(&sel2);
        assert!(!hints2.same_prio[0]);
        assert!(hints2.has_unselected);
        assert!(!hints2.yield_to_any_noop[0]);
        assert!(!hints2.eligible_yield_neg1[0]);

        // A runnable thread detached from every core (`YieldToAnyThread`) still
        // counts as unselected, and blocking or exiting removes it again.
        kernel.sleep_thread_timed(t1);
        let sel3 = kernel.select_scheduled_threads();
        assert!(!kernel.scheduler_yield_hints(&sel3).has_unselected);
        kernel.condvar_timeout(t1);
        kernel.transfer_thread_to_core(t1, None);
        let sel4 = kernel.select_scheduled_threads();
        assert_eq!(sel4[0], Some(t0));
        assert!(kernel.scheduler_yield_hints(&sel4).has_unselected);
        assert!(!kernel.scheduler_yield_hints(&sel4).eligible_yield_neg1[0]);

        // An unselected thread with `prio <= selected_prio[0]` eligible for
        // core 0 sets `eligible_yield_neg1[0]`, and `svcSleepThread(-1)` only
        // dirties core 0 (and migrated source core if any), not all cores.
        let t_hi_other = kernel.create_thread(pid, "t_hi_other", 0x1000, 0, 0xA000, 20, 1);
        let t_mid_other = kernel.create_thread(pid, "t_mid_other", 0x1000, 0, 0xB000, 30, 1);
        kernel.threads.get_mut(&t_mid_other).unwrap().affinity_mask = 0b0011;
        kernel.start_thread(t_hi_other);
        kernel.start_thread(t_mid_other);
        let sel_neg1 = kernel.select_scheduled_threads();
        assert_eq!(sel_neg1[0], Some(t0));
        assert_eq!(sel_neg1[1], Some(t_hi_other));
        assert!(kernel.scheduler_yield_hints(&sel_neg1).eligible_yield_neg1[0]);
        assert!(!kernel.scheduler_yield_hints(&sel_neg1).eligible_yield_neg1[1]);
        // When `compute_yield_neg1 == false`, `scheduler_yield_hints_dirty`
        // skips scanning `suggested` and evaluates `same_prio` only for `touched_mask`.
        let skipped = kernel.scheduler_yield_hints_dirty(&sel_neg1, 1u8 << 1, false);
        assert!(skipped.has_unselected);
        assert!(!skipped.eligible_yield_neg1[0]);
        assert!(!skipped.eligible_yield_neg1[1]);
        // `svcSleepThread(-1)` on core 1 (no eligible peer for prio 20 and sole
        // runnable at its priority) is a no-op and leaves `sched_dirty_cores() == 0`.
        kernel.yield_thread_with_mode(t_hi_other, -1);
        assert_eq!(kernel.sched_dirty_cores(), 0);
        let _ = kernel.select_scheduled_threads();
        kernel.terminate_thread_by_id(t_mid_other);
        kernel.terminate_thread_by_id(t_hi_other);

        kernel.terminate_thread_by_id(t1);
        let sel5 = kernel.select_scheduled_threads();
        assert!(!kernel.scheduler_yield_hints(&sel5).has_unselected);
        let t1 = kernel.create_thread(pid, "t1b", 0x1000, 0, 0x9000, 40, 0);
        kernel.start_thread(t1);

        // Verify Dekker waiter-bucket tracking through `svc_wait_for_address` + `svc_signal_to_address`.
        let buckets = kernel.arbiter_bucket_counts();
        let addr = 0x1020u64;
        let b = arbiter_bucket_index(addr);
        let mut guest = MockGuest::new();
        guest.write_memory(addr, &42u32.to_le_bytes());

        // Predicate fails (`42 != 7`) -> bucket returns to 0 immediately.
        guest.write_register(0, addr);
        guest.write_register(1, 2); // WaitIfEqual
        guest.write_register(2, 7);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, t0)
            .unwrap();
        assert_ne!(guest.read_register(0), 0);
        assert_eq!(buckets[b].load(Ordering::SeqCst), 0);

        // Predicate holds (`42 == 42`) with infinite timeout -> blocks and bucket becomes 1.
        guest.write_register(0, addr);
        guest.write_register(1, 2);
        guest.write_register(2, 42);
        guest.write_register(3, u64::MAX);
        kernel
            .handle_svc(svc::WAIT_FOR_ADDRESS, &mut guest, t0)
            .unwrap();
        assert_eq!(buckets[b].load(Ordering::SeqCst), 1);

        // Signal wakes t0 -> bucket drops back to 0.
        guest.write_register(0, addr);
        guest.write_register(1, 0); // Signal
        guest.write_register(2, 0);
        guest.write_register(3, 1);
        kernel
            .handle_svc(svc::SIGNAL_TO_ADDRESS, &mut guest, t1)
            .unwrap();
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(buckets[b].load(Ordering::SeqCst), 0);
    }

    struct CountingSyncHooks<'a> {
        kernel: &'a mut KernelContext,
        calls: usize,
    }

    impl crate::threading::sync_shards::KernelSyncHooks for CountingSyncHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            self.calls += 1;
            f(self.kernel);
        }
    }

    #[test]
    fn sharded_sync_held_mutex_bypass_and_timeout() {
        use crate::threading::sync_shards::CondVarWaitRequest;
        use crate::threading::wait_result::WaitResultSlot;

        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "sharded_cv", all_svcs()).unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);

        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );

        let slot = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let cond_addr = 0x1140u64;

        // 1. Waiter blocks in `0x1C` with finite timeout; mutex becomes free (0).
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        let out = sync_table.condvar_wait(
            &mut guest,
            &mut hooks,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        assert!(out.blocked);
        assert_eq!(read_lock_word(&guest, mutex_addr), 0);
        assert_eq!(read_lock_word(&guest, cond_addr), 1);
        assert!(!hooks.kernel.thread(waiter).unwrap().is_runnable());

        // 2. Owner holds mutex in userspace and calls `0x1D`: because
        // `waiter` (prio 44) >= `owner` (prio 40), `0x1D` takes the
        // ticket-safe held-mutex scheduler bypass with ZERO kernel locks.
        guest.write_memory(mutex_addr, &owner_tag.to_le_bytes());
        hooks.calls = 0;
        sync_table.condvar_signal(&mut guest, &mut hooks, owner, cond_addr, 1);
        assert_eq!(
            hooks.calls, 0,
            "0x1D held-mutex transfer with waiter_prio >= owner_prio must bypass kernel.lock()"
        );
        assert_eq!(
            read_lock_word(&guest, mutex_addr),
            owner_tag | MUTEX_HAS_LISTENERS_MASK
        );
        assert!(!hooks.kernel.thread(waiter).unwrap().is_runnable());

        // 3. Timeout fires while `waiter` is parked on the held mutex:
        // removes it from the mutex shard and wakes it with `TIMED_OUT`.
        let timed = sync_table.try_timeout_for_generation(&mut hooks, waiter, out.wait_gen);
        assert_eq!(timed, Some(true));
        assert!(hooks.kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((timed_out_code(), 0)));
    }

    #[test]
    fn sharded_sync_pi_boost_restore_and_uncontended_unlock() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "sharded_pi", all_svcs()).unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let high_waiter = kernel.create_thread(pid, "waiter_high", 0, 0, 0, 20, 0);
        kernel.start_thread(owner);
        kernel.start_thread(high_waiter);

        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let high_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, high_waiter)
                .unwrap()
                .to_ne_bytes(),
        );

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };

        // High-priority waiter (prio 20) contends on mutex held by `owner` (prio 40):
        // PI boosts `owner` to 20, and `0x1B` unlock hands off mutex and restores `owner` to 40.
        guest.write_memory(
            mutex_addr,
            &(owner_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        let blocked = sync_table.arbitrate_lock(
            &guest,
            &mut hooks,
            high_waiter,
            owner_tag,
            mutex_addr,
            high_tag,
        );
        assert!(blocked);
        assert_eq!(hooks.kernel.thread(owner).unwrap().priority, 20);

        sync_table.arbitrate_unlock(&mut guest, &mut hooks, owner, mutex_addr);
        assert_eq!(read_lock_word(&guest, mutex_addr), high_tag);
        assert!(hooks.kernel.thread(high_waiter).unwrap().is_runnable());
        assert_eq!(hooks.kernel.thread(owner).unwrap().priority, 40);

        // Uncontended `0x1B` with zero waiters bypasses `kernel.lock()`.
        hooks.calls = 0;
        sync_table.arbitrate_unlock(&mut guest, &mut hooks, high_waiter, mutex_addr);
        assert_eq!(hooks.calls, 0);
        assert_eq!(read_lock_word(&guest, mutex_addr), 0);
    }

    struct RacingWakeHooks<'a> {
        kernel: &'a mut KernelContext,
        target: super::ThreadId,
        injected: bool,
    }

    impl crate::threading::sync_shards::KernelSyncHooks for RacingWakeHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            if !self.injected {
                self.injected = true;
                // Simulate redundant wakes racing between `advance_wake_gen`
                // inside `condvar_wait` and `block_thread_for_gen` while
                // `target` is still `RUNNING`.
                self.kernel.wake_threads(&[self.target]);
                self.kernel.wake_sharded_waiter(self.target, 0);
            }
            f(self.kernel);
        }
    }

    #[test]
    fn redundant_wake_on_running_thread_does_not_strand_sharded_timeout() {
        use crate::threading::sync_shards::CondVarWaitRequest;
        use crate::threading::wait_result::WaitResultSlot;

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "wake_gen_race", all_svcs())
            .unwrap();
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        kernel.start_thread(waiter);

        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let slot = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let cond_addr = 0x1140u64;
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());

        let mut hooks = RacingWakeHooks {
            kernel: &mut kernel,
            target: waiter,
            injected: false,
        };
        let out = sync_table.condvar_wait(
            &mut guest,
            &mut hooks,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        assert!(hooks.injected);
        assert!(out.blocked);
        assert!(!hooks.kernel.thread(waiter).unwrap().is_runnable());

        let timed = sync_table.try_timeout_for_generation(&mut hooks, waiter, out.wait_gen);
        assert_eq!(timed, Some(true));
        assert!(hooks.kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((timed_out_code(), 0)));
    }

    #[test]
    fn sharded_sync_pi_owner_transfer_deboosts_old_owner() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "pi_transfer", all_svcs()).unwrap();
        let first_owner = kernel.create_thread(pid, "first_owner", 0, 0, 0, 40, 0);
        let second_owner = kernel.create_thread(pid, "second_owner", 0, 0, 0, 40, 0);
        let high_waiter = kernel.create_thread(pid, "high", 0, 0, 0, 20, 0);
        let low_waiter = kernel.create_thread(pid, "low", 0, 0, 0, 44, 0);
        kernel.start_thread(first_owner);
        kernel.start_thread(second_owner);
        kernel.start_thread(high_waiter);
        kernel.start_thread(low_waiter);

        let first_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, first_owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let second_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, second_owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let high_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, high_waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let low_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, low_waiter)
                .unwrap()
                .to_ne_bytes(),
        );

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };

        // Boost `first_owner` from 40 to 20 via `high_waiter`.
        guest.write_memory(
            mutex_addr,
            &(first_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        assert!(sync_table.arbitrate_lock(
            &guest,
            &mut hooks,
            high_waiter,
            first_tag,
            mutex_addr,
            high_tag,
        ));
        assert_eq!(hooks.kernel.thread(first_owner).unwrap().priority, 20);

        // Lock word changes to `second_owner`; when `low_waiter` contends, PI
        // ownership transfers away from `first_owner` and de-boosts it to 40.
        guest.write_memory(
            mutex_addr,
            &(second_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        assert!(sync_table.arbitrate_lock(
            &guest, &mut hooks, low_waiter, second_tag, mutex_addr, low_tag,
        ));
        assert_eq!(hooks.kernel.thread(first_owner).unwrap().priority, 40);
    }

    #[test]
    fn decoupled_process_memory_handle_maps_and_unmaps_without_kernel_lock() {
        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "mem_decoupled", all_svcs())
            .unwrap();
        kernel.set_process_system_resource_size(pid, 0x10_0000);
        let handle = kernel.process_memory_handle(pid).unwrap();
        let alias = kernel
            .process(pid)
            .unwrap()
            .page_table
            .layout()
            .alias_region_start;

        // Run 0x2C (MapPhysicalMemory), 0x06 (QueryMemory), and 0x2D (UnmapPhysicalMemory)
        // strictly through the decoupled handle without borrowing `kernel`.
        let mut guest = MockGuest::new();
        guest.write_register(0, alias);
        guest.write_register(1, 4 * crate::memory::PAGE_SIZE);
        assert!(handle.handle_memory_svc(svc::MAP_PHYSICAL_MEMORY, &mut guest));
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(
            kernel.process(pid).unwrap().physical_memory_size(),
            4 * crate::memory::PAGE_SIZE
        );

        // QueryMemory reflects the Heap mapping (output buffer inside MockGuest's 0x1000..0x2000).
        guest.write_register(0, 0x1200);
        guest.write_register(2, alias);
        assert!(handle.handle_memory_svc(svc::QUERY_MEMORY, &mut guest));
        assert_eq!(guest.read_register(0), 0);
        let info_bytes = guest.read_memory(0x1200, 0x28);
        let state_idx = u32::from_le_bytes(info_bytes[16..20].try_into().unwrap());
        assert_eq!(state_idx, u32::from(MemoryState::HEAP.index()));

        // UnmapPhysicalMemory clears accounting back to 0.
        guest.write_register(0, alias);
        guest.write_register(1, 4 * crate::memory::PAGE_SIZE);
        assert!(handle.handle_memory_svc(svc::UNMAP_PHYSICAL_MEMORY, &mut guest));
        assert_eq!(guest.read_register(0), 0);
        assert_eq!(kernel.process(pid).unwrap().physical_memory_size(), 0);
    }

    #[test]
    fn direct_idle_core_wake_and_scheduler_counters_stay_exact() {
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX;
        let pid = kernel.create_process(1, "sched_fast", caps).unwrap();

        let busy = kernel.create_thread(pid, "busy", 0x1000, 0, 0x8000, 40, 0);
        let multi = kernel.create_thread(pid, "multi", 0x1000, 0, 0x9000, 44, 0);
        kernel.threads.get_mut(&multi).unwrap().affinity_mask = 0b0111;
        kernel.start_thread(busy);
        assert_eq!(kernel.select_scheduled_threads()[0], Some(busy));

        // Waking `multi` while core 0 has `busy` selected places `multi`
        // directly onto idle core 1 without Pass-2 migration.
        kernel.start_thread(multi);
        assert_eq!(kernel.thread(multi).unwrap().active_core, 1);
        let sel = kernel.select_scheduled_threads();
        assert_eq!(sel[0], Some(busy));
        assert_eq!(sel[1], Some(multi));
        assert_eq!(kernel.pinned_thread_count, 0);
        assert_eq!(kernel.low_prio_thread_count, 0);
        let yield_any = kernel.scheduler_yield_hints(&sel).yield_to_any_noop;
        assert_eq!(&yield_any[..4], &[true, true, false, false]);

        // Low priority (< 2) toggles `low_prio_thread_count` and disables
        // `yield_to_any_noop` for that core.
        let low_p = kernel.create_thread(pid, "low_p", 0x1000, 0, 0xA000, 1, 2);
        assert_eq!(kernel.low_prio_thread_count, 1);
        kernel.start_thread(low_p);
        let sel2 = kernel.select_scheduled_threads();
        assert_eq!(sel2[2], Some(low_p));
        let yield_any2 = kernel.scheduler_yield_hints(&sel2).yield_to_any_noop;
        assert!(yield_any2[0] && yield_any2[1] && !yield_any2[2]);

        // Pinning `multi` on core 1 boosts its priority to 0 (allowed_mask = u64::MAX),
        // updating both `pinned_thread_count` and `low_prio_thread_count`. When
        // `multi` sleeps, core 1 has no scheduled thread yet remains pinned, so
        // waking `multi2` (mask `0b1011`, core 0 busy) must skip pinned core 1
        // and place directly onto idle core 3.
        assert!(kernel.try_pin_thread(pid, 1, multi));
        assert_eq!(kernel.pinned_thread_count, 1);
        assert_eq!(kernel.low_prio_thread_count, 2);
        kernel.sleep_thread_timed(multi);
        let multi2 = kernel.create_thread(pid, "multi2", 0x1000, 0, 0xB000, 44, 0);
        kernel.threads.get_mut(&multi2).unwrap().affinity_mask = 0b1011;
        kernel.start_thread(multi2);
        assert_eq!(kernel.thread(multi2).unwrap().active_core, 3);

        assert!(kernel.unpin_thread(pid, multi));
        assert_eq!(kernel.pinned_thread_count, 0);
        assert_eq!(kernel.low_prio_thread_count, 1);

        // Terminating `low_p` twice must decrement `low_prio_thread_count` only once.
        kernel.terminate_thread_by_id(low_p);
        assert_eq!(kernel.low_prio_thread_count, 0);
        kernel.terminate_thread_by_id(low_p);
        assert_eq!(kernel.low_prio_thread_count, 0);
    }

    #[test]
    fn sharded_unlock_and_free_signal_block_racing_timeout_after_shard_drop() {
        use crate::threading::sync_shards::{CondVarWaitRequest, KernelSyncHooks, SyncTable};
        use crate::threading::wait_result::WaitResultSlot;

        struct PanicSyncHooks;
        impl KernelSyncHooks for PanicSyncHooks {
            fn with_kernel(&mut self, _f: impl FnOnce(&mut KernelContext)) {
                panic!("racing timeout must return Some(false) lock-free without KernelContext");
            }
        }

        struct RacingTimeoutHooks<'a> {
            kernel: &'a mut KernelContext,
            sync_table: &'a SyncTable,
            tid: super::ThreadId,
            wait_gen: u64,
            checked: bool,
        }
        impl KernelSyncHooks for RacingTimeoutHooks<'_> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                if !self.checked {
                    self.checked = true;
                    let mut panic_hooks = PanicSyncHooks;
                    assert_eq!(
                        self.sync_table.try_timeout_for_generation(
                            &mut panic_hooks,
                            self.tid,
                            self.wait_gen,
                        ),
                        Some(false),
                        "racing timeout after shard drop must see advanced wake_gen"
                    );
                }
                f(self.kernel);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "race_drop", all_svcs()).unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);
        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let slot = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let cond_addr = 0x1140u64;

        // Case 1: `0x1C` -> `0x1D` (held mutex) -> `0x1B` unlock drops shard
        // before `with_kernel`; racing timeout in that window gets `Some(false)`.
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        let out1 = sync_table.condvar_wait(
            &mut guest,
            &mut counting,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        guest.write_memory(mutex_addr, &owner_tag.to_le_bytes());
        sync_table.condvar_signal(&mut guest, &mut counting, owner, cond_addr, 1);

        let mut racing = RacingTimeoutHooks {
            kernel: &mut kernel,
            sync_table: &sync_table,
            tid: waiter,
            wait_gen: out1.wait_gen,
            checked: false,
        };
        sync_table.arbitrate_unlock(&mut guest, &mut racing, owner, mutex_addr);
        assert!(racing.checked);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((0, 0)));

        // Case 2: `0x1C` -> `0x1D` (free mutex `0`) drops shard before
        // `with_kernel`; racing timeout in that window also gets `Some(false)`.
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        let out2 = sync_table.condvar_wait(
            &mut guest,
            &mut counting,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        assert_eq!(read_lock_word(&guest, mutex_addr), 0);

        let mut racing2 = RacingTimeoutHooks {
            kernel: &mut kernel,
            sync_table: &sync_table,
            tid: waiter,
            wait_gen: out2.wait_gen,
            checked: false,
        };
        sync_table.condvar_signal(&mut guest, &mut racing2, owner, cond_addr, 1);
        assert!(racing2.checked);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((0, 0)));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sharded_condvar_wait_shard_drop_races_with_signal_unlock_and_inline_pi() {
        use crate::threading::sync_shards::{CondVarWaitRequest, KernelSyncHooks};
        use crate::threading::wait_result::WaitResultSlot;

        struct InjectRaceHooks<'a, F: FnMut(&mut KernelContext)> {
            kernel: &'a mut KernelContext,
            injected: bool,
            on_before_kernel: F,
        }
        impl<F: FnMut(&mut KernelContext)> KernelSyncHooks for InjectRaceHooks<'_, F> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                if !self.injected {
                    self.injected = true;
                    (self.on_before_kernel)(self.kernel);
                }
                f(self.kernel);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "cv_drop_race", all_svcs())
            .unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        let high = kernel.create_thread(pid, "high", 0, 0, 0, 20, 2);
        let higher = kernel.create_thread(pid, "higher", 0, 0, 0, 10, 3);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);
        kernel.start_thread(high);
        kernel.start_thread(higher);

        let tag_of = |k: &mut KernelContext, tid| {
            u32::from_ne_bytes(k.generate_thread_handle(pid, tid).unwrap().to_ne_bytes())
        };
        let owner_tag = tag_of(&mut kernel, owner);
        let waiter_tag = tag_of(&mut kernel, waiter);
        let high_tag = tag_of(&mut kernel, high);
        let higher_tag = tag_of(&mut kernel, higher);

        let slot = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));

        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;
        let cond_addr = 0x1140u64;

        // Case 1: `0x1C` drops `shard_b` before `with_kernel`, while `waiter`'s
        // mutex unlock must also wake `high`; a racing `0x1D` + `0x1B` completes
        // before `0x1C` enters `KernelContext`. Verify `0x1C` returns unblocked
        // with `result_x0 == 0` AND `high` is still woken cleanly.
        guest.write_memory(
            mutex_addr,
            &(waiter_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        assert!(sync_table.arbitrate_lock(
            &guest,
            &mut counting,
            high,
            waiter_tag,
            mutex_addr,
            high_tag,
        ));
        assert!(!kernel.thread(high).unwrap().is_runnable());

        let sync_for_race = std::sync::Arc::clone(&sync_table);
        let mut race_guest = MockGuest::new();
        let mut race_hooks = InjectRaceHooks {
            kernel: &mut kernel,
            injected: false,
            on_before_kernel: |k| {
                // `0x1C` already handed `mutex_addr` to `high` and dropped both
                // shards; simulate `0x1D` moving `waiter` onto `mutex_addr` and
                // `0x1B` unlocking it to wake `waiter` before `0x1C` locks kernel.
                race_guest.write_memory(mutex_addr, &high_tag.to_le_bytes());
                let mut h = CountingSyncHooks {
                    kernel: k,
                    calls: 0,
                };
                sync_for_race.condvar_signal(&mut race_guest, &mut h, owner, cond_addr, 1);
                sync_for_race.arbitrate_unlock(&mut race_guest, &mut h, high, mutex_addr);
            },
        };
        let out = sync_table.condvar_wait(
            &mut guest,
            &mut race_hooks,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        assert!(race_hooks.injected);
        assert!(
            !out.blocked,
            "racing 0x1D+0x1B must prevent 0x1C from blocking"
        );
        assert_eq!(out.result_x0, 0);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert!(kernel.thread(high).unwrap().is_runnable());
        assert_eq!(read_lock_word(&race_guest, mutex_addr), waiter_tag);

        // Case 2: Stale delayed `wake_sharded_waiter_with_gen` from Wait #1 must
        // NOT spuriously wake a newer Wait #2 with a higher `wait_gen`.
        let stale_wake_gen = sync_table.current_wake_gen(waiter);
        guest.write_memory(mutex_addr, &waiter_tag.to_le_bytes());
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        let out2 = sync_table.condvar_wait(
            &mut guest,
            &mut counting,
            waiter,
            CondVarWaitRequest {
                mutex: mutex_addr,
                cond_var: cond_addr,
                tag: waiter_tag,
                timeout: 5_000_000,
            },
        );
        assert!(out2.blocked);
        assert!(out2.wait_gen > stale_wake_gen);
        kernel.wake_sharded_waiter_with_gen(waiter, 0, stale_wake_gen);
        assert!(
            !kernel.thread(waiter).unwrap().is_runnable(),
            "stale wake_gen must not wake a newer wait"
        );
        // Clean up Wait #2 via signal.
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        sync_table.condvar_signal(&mut guest, &mut counting, owner, cond_addr, 1);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((0, 0)));

        // Case 3: Inline 1-slot `HeldWaiter` fast path + overflow PI recomputation.
        let pi_mutex = 0x1200u64;
        guest.write_memory(
            pi_mutex,
            &(owner_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        let mut counting = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        // 1st waiter (`high`, prio 20) lands in lock-free inline slot.
        assert!(sync_table.arbitrate_lock(
            &guest,
            &mut counting,
            high,
            owner_tag,
            pi_mutex,
            high_tag,
        ));
        assert_eq!(counting.kernel.thread(owner).unwrap().priority, 20);
        // 2nd waiter (`higher`, prio 10) spills to overflow and boosts owner to 10.
        assert!(sync_table.arbitrate_lock(
            &guest,
            &mut counting,
            higher,
            owner_tag,
            pi_mutex,
            higher_tag,
        ));
        assert_eq!(counting.kernel.thread(owner).unwrap().priority, 10);
        // Removing `higher` from overflow must recompute PI from `high` in the
        // lock-free inline slot (20), NOT drop all the way to base priority 40.
        assert_eq!(sync_table.remove_thread_waiter(higher), Some(owner));
        counting.kernel.recompute_priority_inheritance(owner);
        assert_eq!(counting.kernel.thread(owner).unwrap().priority, 20);
        // Unlocking wakes `high` from the inline slot and restores `owner` to 40.
        sync_table.arbitrate_unlock(&mut guest, &mut counting, owner, pi_mutex);
        assert_eq!(kernel.thread(owner).unwrap().priority, 40);
        assert!(kernel.thread(high).unwrap().is_runnable());
    }

    #[test]
    fn direct_indexed_thread_table_and_dirty_core_selection() {
        let mut table = super::ThreadTable::default();
        for &tid in &[1u32, 42, 4095, 4096, 100_000] {
            let t =
                crate::threading::KThread::new(tid, 1, format!("t{tid}"), 0x1000, 0, 0x8000, 32, 0);
            assert!(table.insert(tid, t).is_none());
        }
        assert!(table.get(&0).is_none());
        assert!(table.get(&4094).is_none());
        assert!(table.get(&4097).is_none());
        for &tid in &[1u32, 42, 4095, 4096, 100_000] {
            assert_eq!(table.get(&tid).unwrap().id, tid);
            table.get_mut(&tid).unwrap().priority = 20;
            assert_eq!(table.get(&tid).unwrap().priority, 20);
        }
        assert_eq!(table.values().count(), 5);

        // Verify dirty-core fast path skips clean busy cores while still
        // load-balancing onto idle cores when a second thread wakes on core 0.
        let mut kernel = KernelContext::new(4);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        let pid = kernel.create_process(1, "dirty", caps).unwrap();
        let t0 = kernel.create_thread(pid, "t0", 0x1000, 0, 0x8000, 30, 0);
        let t1 = kernel.create_thread(pid, "t1", 0x1000, 0, 0x9000, 30, 1);
        let t2 = kernel.create_thread(pid, "t2", 0x1000, 0, 0xA000, 30, 2);
        let t3 = kernel.create_thread(pid, "t3", 0x1000, 0, 0xB000, 30, 3);
        for tid in [t0, t1, t2, t3] {
            kernel.start_thread(tid);
        }
        let (sel, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(&sel[..4], &[Some(t0), Some(t1), Some(t2), Some(t3)]);
        assert_eq!(kernel.sched_dirty_cores(), 0);
        assert_eq!(kernel.idle_cores_mask, 0);

        // Blocking ONLY `t2` on core 2 dirties ONLY bit 2 (`0b0100`).
        kernel.sleep_thread_timed(t2);
        assert_eq!(kernel.sched_dirty_cores(), 1u8 << 2);
        let (sel2, touched2) = kernel.select_scheduled_threads_dirty();
        assert_eq!(touched2, 1u8 << 2);
        assert_eq!(&sel2[..4], &[Some(t0), Some(t1), None, Some(t3)]);
        assert_eq!(kernel.idle_cores_mask, 1u8 << 2);

        // Starting a multi-core-affinity sibling `t4` on core 0 while core 2 is
        // idle must trigger Pass 2 load-balancing onto idle core 2.
        let t4 = kernel.create_thread(pid, "t4", 0x1000, 0, 0xC000, 30, 0);
        kernel.threads.get_mut(&t4).unwrap().affinity_mask = 0b1111;
        kernel.start_thread(t4);
        let (sel3, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(sel3[0], Some(t0));
        assert_eq!(sel3[2], Some(t4));
        assert_eq!(kernel.idle_cores_mask, 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sharded_arbiter_wait_all_types_and_signal_modes() {
        use std::sync::atomic::Ordering;

        use crate::threading::address_arbiter::arbiter_bucket_index;
        use crate::threading::sync_shards::ArbiterWaitRequest;
        use crate::threading::wait_result::WaitResultSlot;

        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "sharded_arb", all_svcs()).unwrap();
        let low = kernel.create_thread(pid, "low", 0, 0, 0, 44, 0);
        let high = kernel.create_thread(pid, "high", 0, 0, 0, 20, 1);
        let tie = kernel.create_thread(pid, "tie", 0, 0, 0, 44, 2);
        kernel.start_thread(low);
        kernel.start_thread(high);
        kernel.start_thread(tie);

        let slot_low = std::sync::Arc::new(WaitResultSlot::new());
        let slot_high = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(low, std::sync::Arc::clone(&slot_low));
        kernel.attach_wait_result_slot(high, std::sync::Arc::clone(&slot_high));
        // `tie` deliberately has no attached `WaitResultSlot` to exercise the
        // `arbiter_timed_out` fallback path too.

        let sync_table = kernel.sync_table();
        let buckets = kernel.arbiter_bucket_counts();
        let mut guest = MockGuest::new();
        let addr = 0x1100u64;
        let bucket = arbiter_bucket_index(addr);

        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };

        // 1. `WaitIfLessThan` (`0`): `*addr = 3 < 5` blocks; priority order wakes `high` first.
        guest.write_memory(addr, &3i32.to_le_bytes());
        let o_low = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            low,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 0,
                raw_value: 5,
                timeout: 5_000_000,
            },
        );
        let o_high = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            high,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 0,
                raw_value: 5,
                timeout: -1,
            },
        );
        let o_tie = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            tie,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 0,
                raw_value: 5,
                timeout: 5_000_000,
            },
        );
        assert!(o_low.blocked && o_high.blocked && o_tie.blocked);
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 3);

        // `Signal` (`0`) with count=1 wakes highest priority (`high`).
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 0, 0, 1),
            0
        );
        assert!(hooks.kernel.thread(high).unwrap().is_runnable());
        assert!(!hooks.kernel.thread(low).unwrap().is_runnable());
        assert!(!hooks.kernel.thread(tie).unwrap().is_runnable());
        assert_eq!(slot_high.take(), Some((0, 0)));
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 2);

        // `SignalAndModifyIfEqual` (`2`) with `waiting=2 > count=1`: addend=0, wakes FIFO `low`.
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 2, 3, 1),
            0
        );
        assert_eq!(read_lock_word(&guest, addr), 3);
        assert!(hooks.kernel.thread(low).unwrap().is_runnable());
        assert!(!hooks.kernel.thread(tie).unwrap().is_runnable());
        assert_eq!(slot_low.take(), Some((0, 0)));
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 1);

        // `SignalAndModifyIfEqual` (`2`) with `waiting=1 <= count=1`: addend=-1, wakes `tie`.
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 2, 3, 1),
            0
        );
        assert_eq!(read_lock_word(&guest, addr), 2);
        assert!(hooks.kernel.thread(tie).unwrap().is_runnable());
        assert_eq!(hooks.kernel.take_arbiter_result(tie), 0);
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);

        // `SignalAndModifyIfEqual` (`2`) with `waiting=0`: addend=+1 and 0 kernel calls.
        hooks.calls = 0;
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 2, 2, 1),
            0
        );
        assert_eq!(hooks.calls, 0);
        assert_eq!(read_lock_word(&guest, addr), 3);

        // 2. `DecrementAndWaitIfLessThan` (`1`): `*addr = 3 < 5` decrements to `2` and blocks;
        //    `timeout == 0` with `*addr = 2 < 5` decrements to `1` and returns `TIMED_OUT`
        //    with zero kernel calls.
        let o_dec = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            low,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 1,
                raw_value: 5,
                timeout: -1,
            },
        );
        assert!(o_dec.blocked);
        assert_eq!(read_lock_word(&guest, addr), 2);
        hooks.calls = 0;
        let o_zero = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            high,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 1,
                raw_value: 5,
                timeout: 0,
            },
        );
        assert!(!o_zero.blocked);
        assert_eq!(o_zero.result_x0, u64::from(timed_out_code()));
        assert_eq!(hooks.calls, 0);
        assert_eq!(read_lock_word(&guest, addr), 1);

        // `SignalAndModifyIfEqual` (`2`) with `waiting=1` and `count <= 0`: addend=-2 (`1 + -2 = -1`).
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 2, 1, -1),
            0
        );
        assert_eq!(
            i32::from_ne_bytes(read_lock_word(&guest, addr).to_ne_bytes()),
            -1
        );
        assert!(hooks.kernel.thread(low).unwrap().is_runnable());
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);

        // 3. `WaitIfEqual` (`2`) + `SignalAndIncrementIfEqual` (`1`): mismatch returns
        //    `INVALID_STATE` with 0 kernel calls; match increments and wakes.
        guest.write_memory(addr, &42i32.to_le_bytes());
        let o_eq = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            low,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 2,
                raw_value: 42,
                timeout: -1,
            },
        );
        assert!(o_eq.blocked);
        hooks.calls = 0;
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 1, 99, 1),
            invalid_state_x0()
        );
        assert_eq!(hooks.calls, 0);
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr, 1, 42, 1),
            0
        );
        assert_eq!(read_lock_word(&guest, addr), 43);
        assert!(hooks.kernel.thread(low).unwrap().is_runnable());
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);

        // 4. `WaitIfEqual64` (`3`): compares full 64-bit word.
        let addr64 = 0x1180u64;
        let val64 = 0x1234_5678_9ABC_DEF0u64;
        guest.write_memory(addr64, &val64.to_le_bytes());
        let o_64_mismatch = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            high,
            ArbiterWaitRequest {
                address: addr64,
                arb_type: 3,
                raw_value: val64 ^ (1u64 << 40),
                timeout: -1,
            },
        );
        assert!(!o_64_mismatch.blocked);
        assert_eq!(o_64_mismatch.result_x0, invalid_state_x0());
        let o_64 = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            high,
            ArbiterWaitRequest {
                address: addr64,
                arb_type: 3,
                raw_value: val64,
                timeout: -1,
            },
        );
        assert!(o_64.blocked);
        assert_eq!(
            sync_table.arbiter_signal(&mut guest, &mut hooks, addr64, 0, 0, 1),
            0
        );
        assert!(hooks.kernel.thread(high).unwrap().is_runnable());
        assert_eq!(
            buckets[arbiter_bucket_index(addr64)].load(Ordering::Acquire),
            0
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sharded_arbiter_timeout_retirement_and_racing_signal() {
        use std::sync::atomic::Ordering;

        use crate::threading::address_arbiter::arbiter_bucket_index;
        use crate::threading::sync_shards::{ArbiterWaitRequest, KernelSyncHooks};
        use crate::threading::wait_result::WaitResultSlot;

        struct RaceSignalHooks<'a, F: FnMut(&mut KernelContext)> {
            kernel: &'a mut KernelContext,
            injected: bool,
            on_before_kernel: F,
        }
        impl<F: FnMut(&mut KernelContext)> KernelSyncHooks for RaceSignalHooks<'_, F> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                if !self.injected {
                    self.injected = true;
                    (self.on_before_kernel)(self.kernel);
                }
                f(self.kernel);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel.create_process(1, "arb_life", all_svcs()).unwrap();
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        let unattached = kernel.create_thread(pid, "unattached", 0, 0, 0, 44, 1);
        kernel.start_thread(waiter);
        kernel.start_thread(unattached);

        let slot = std::sync::Arc::new(WaitResultSlot::new());
        kernel.attach_wait_result_slot(waiter, std::sync::Arc::clone(&slot));

        let sync_table = kernel.sync_table();
        let buckets = kernel.arbiter_bucket_counts();
        let mut guest = MockGuest::new();
        let addr = 0x1140u64;
        let bucket = arbiter_bucket_index(addr);
        guest.write_memory(addr, &7i32.to_le_bytes());

        // Case 1: Timed wait -> `describe_thread_wait` -> `try_timeout_for_generation`
        // wakes with `TIMED_OUT`, decrements bucket, and rejects stale timeout.
        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        let out = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            waiter,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 2,
                raw_value: 7,
                timeout: 1_000_000,
            },
        );
        assert!(out.blocked);
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 1);
        assert_eq!(
            hooks.kernel.describe_thread_wait(waiter).as_deref(),
            Some("sharded_arbiter(0x1140)")
        );
        assert_eq!(
            sync_table.try_timeout_for_generation(&mut hooks, waiter, out.wait_gen),
            Some(true)
        );
        assert!(hooks.kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(slot.take(), Some((timed_out_code(), 0)));
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);
        assert_eq!(
            sync_table.try_timeout_for_generation(&mut hooks, waiter, out.wait_gen),
            Some(false)
        );

        // Case 1b: Timeout fallback when `WaitResultSlot` is not attached sets `arbiter_timed_out`.
        let out_un = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            unattached,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 2,
                raw_value: 7,
                timeout: 1_000_000,
            },
        );
        assert!(out_un.blocked);
        assert_eq!(
            sync_table.try_timeout_for_generation(&mut hooks, unattached, out_un.wait_gen),
            Some(true)
        );
        assert_eq!(
            hooks.kernel.take_arbiter_result(unattached),
            timed_out_code()
        );
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);

        // Case 2: Thread retirement (`remove_thread_waiter`) removes arbiter waiter and decrements bucket.
        let out_ret = sync_table.arbiter_wait(
            &mut guest,
            &mut hooks,
            waiter,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 2,
                raw_value: 7,
                timeout: -1,
            },
        );
        assert!(out_ret.blocked);
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 1);
        assert_eq!(sync_table.remove_thread_waiter(waiter), None);
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);
        hooks.kernel.wake_threads(&[waiter]);

        // Case 3: Racing `arbiter_signal` during shard-drop window before `block_sharded_waiter_for_gen`
        // proves shard was dropped and leaves waiter unblocked with `result_x0 == 0`.
        let sync_for_race = std::sync::Arc::clone(&sync_table);
        let mut sig_guest = MockGuest::new();
        let mut race_hooks = RaceSignalHooks {
            kernel: &mut kernel,
            injected: false,
            on_before_kernel: |k| {
                let mut h = CountingSyncHooks {
                    kernel: k,
                    calls: 0,
                };
                assert_eq!(
                    sync_for_race.arbiter_signal(&mut sig_guest, &mut h, addr, 0, 0, 1),
                    0
                );
            },
        };
        let raced = sync_table.arbiter_wait(
            &mut guest,
            &mut race_hooks,
            waiter,
            ArbiterWaitRequest {
                address: addr,
                arb_type: 2,
                raw_value: 7,
                timeout: 5_000_000,
            },
        );
        assert!(race_hooks.injected);
        assert!(!raced.blocked);
        assert_eq!(raced.result_x0, 0);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(buckets[bucket].load(Ordering::Acquire), 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sharded_arbitrate_lock_preserves_pi_atomicity_across_priority_races() {
        use crate::threading::sync_shards::KernelSyncHooks;

        struct RacingPrioHooks<'a, F: FnMut(&mut KernelContext)> {
            kernel: &'a mut KernelContext,
            injected: bool,
            on_before_kernel: F,
        }
        impl<F: FnMut(&mut KernelContext)> KernelSyncHooks for RacingPrioHooks<'_, F> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                if !self.injected {
                    self.injected = true;
                    (self.on_before_kernel)(self.kernel);
                }
                f(self.kernel);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "lock_pi_race", all_svcs())
            .unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        // `waiter` starts with lower urgency (`44 >= 40`), so mirrored
        // `slot.priority` indicates no PI before `arbitrate_lock` locks kernel.
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);

        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let sync_table = kernel.sync_table();
        let mut guest = MockGuest::new();
        let mutex_addr = 0x1100u64;

        // Case 1 (Window A): concurrent `svcSetThreadPriority(waiter, 20)` runs
        // under `KernelContext` while `waiter` is already registered on
        // `mutex_addr` yet still runnable (`update_priority_inheritance` stops
        // at `waiter.is_runnable() == true`). Keeping `SyncShard` held and
        // checking live kernel priorities inside `arbitrate_lock` must still
        // boost `owner` to `20` before any unlock can observe it.
        guest.write_memory(
            mutex_addr,
            &(owner_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        let mut waiter_boost_hooks = RacingPrioHooks {
            kernel: &mut kernel,
            injected: false,
            on_before_kernel: |k| {
                let mut svc_guest = MockGuest::new();
                svc_guest.write_register(0, u64::from(waiter_tag));
                svc_guest.write_register(1, 20);
                k.handle_svc(svc::SET_THREAD_PRIORITY, &mut svc_guest, owner)
                    .unwrap();
                assert_eq!(svc_guest.read_register(0), 0);
                // Confirm `update_priority_inheritance` stopped while `waiter`
                // was still runnable so `arbitrate_lock` must close the race.
                assert_eq!(k.thread(owner).unwrap().priority, 40);
            },
        };
        let blocked_after_boost = sync_table.arbitrate_lock(
            &guest,
            &mut waiter_boost_hooks,
            waiter,
            owner_tag,
            mutex_addr,
            waiter_tag,
        );
        assert!(waiter_boost_hooks.injected);
        assert!(blocked_after_boost);
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 20);

        let mut hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        sync_table.arbitrate_unlock(&mut guest, &mut hooks, owner, mutex_addr);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 40);
        assert_eq!(read_lock_word(&guest, mutex_addr), waiter_tag);

        // Case 2 (Window B): reset `waiter` to `44` (`>= owner`'s `40`), then
        // race `svcSetThreadPriority(owner, 52)` before `arbitrate_lock` enters
        // `KernelContext`. `owner` must inherit `waiter`'s `44` and return to
        // `52` on `arbitrate_unlock`.
        let mut reset_guest = MockGuest::new();
        reset_guest.write_register(0, u64::from(waiter_tag));
        reset_guest.write_register(1, 44);
        kernel
            .handle_svc(svc::SET_THREAD_PRIORITY, &mut reset_guest, owner)
            .unwrap();
        assert_eq!(reset_guest.read_register(0), 0);

        guest.write_memory(
            mutex_addr,
            &(owner_tag | MUTEX_HAS_LISTENERS_MASK).to_le_bytes(),
        );
        let mut owner_demote_hooks = RacingPrioHooks {
            kernel: &mut kernel,
            injected: false,
            on_before_kernel: |k| {
                let mut svc_guest = MockGuest::new();
                svc_guest.write_register(0, u64::from(owner_tag));
                svc_guest.write_register(1, 52);
                k.handle_svc(svc::SET_THREAD_PRIORITY, &mut svc_guest, waiter)
                    .unwrap();
                assert_eq!(svc_guest.read_register(0), 0);
            },
        };
        let blocked_after_demote = sync_table.arbitrate_lock(
            &guest,
            &mut owner_demote_hooks,
            waiter,
            owner_tag,
            mutex_addr,
            waiter_tag,
        );
        assert!(owner_demote_hooks.injected);
        assert!(blocked_after_demote);
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 44);

        let mut unlock_hooks = CountingSyncHooks {
            kernel: &mut kernel,
            calls: 0,
        };
        sync_table.arbitrate_unlock(&mut guest, &mut unlock_hooks, owner, mutex_addr);
        assert!(kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 52);
        assert_eq!(read_lock_word(&guest, mutex_addr), waiter_tag);
    }

    #[test]
    fn idle_load_balance_o1_guard_and_noop_yield_dirty_cores() {
        let mut kernel = KernelContext::new(4);

        let pid = kernel.create_process(1, "yield_guard", all_svcs()).unwrap();
        let t0 = kernel.create_thread(pid, "t0", 0x1000, 0, 0x8000, 30, 0);
        let t1 = kernel.create_thread(pid, "t1", 0x1000, 0, 0x9000, 30, 1);
        kernel.threads.get_mut(&t0).unwrap().affinity_mask = 0b1111;
        kernel.threads.get_mut(&t1).unwrap().affinity_mask = 0b1111;
        kernel.start_thread(t0);
        kernel.start_thread(t1);

        // With 2 runnable threads on 2 busy cores and 2 idle cores (`runnable_threads == busy_cores`),
        // Pass 2 load balancing is skipped in O(1) without spuriously moving `t0` or `t1`.
        let (sel, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(&sel[..4], &[Some(t0), Some(t1), None, None]);
        assert_eq!(kernel.sched_dirty_cores(), 0);

        let hints = kernel.scheduler_yield_hints(&sel);
        assert!(!hints.has_unselected);
        assert!(!hints.same_prio[0]);
        assert!(hints.yield_to_any_noop[0]);
        assert!(!hints.has_unselected_for_core[0]);
        assert!(!hints.has_unselected_for_core[1]);

        // No-op cooperative yields (`0` and `-1`) must not mark any core dirty.
        kernel.yield_thread_with_mode(t0, 0);
        assert_eq!(kernel.sched_dirty_cores(), 0);
        kernel.yield_thread_with_mode(t0, -1);
        assert_eq!(kernel.sched_dirty_cores(), 0);

        // Starting a 3rd multi-core-affinity runnable thread on busy core 0 makes
        // `runnable_threads (3) > busy_cores (2)` so Pass 2 migrates it onto idle core 2.
        let t2 = kernel.create_thread(pid, "t2", 0x1000, 0, 0xA000, 30, 0);
        kernel.threads.get_mut(&t2).unwrap().affinity_mask = 0b1111;
        kernel.start_thread(t2);
        let (sel2, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(&sel2[..4], &[Some(t0), Some(t1), Some(t2), None]);

        // Detaching a runnable thread (`transfer_thread_to_core(t2, None)`) leaves
        // `runnable_threads (3) > busy_cores (2)` so Pass 2 immediately places it on an idle core.
        kernel.transfer_thread_to_core(t2, None);
        let (sel3, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(sel3.iter().flatten().count(), 3);
        assert!(sel3.contains(&Some(t2)));

        // Fill the remaining idle core so all 4 cores are busy, then add a
        // same-priority sibling pinned to core 0; `yield_thread_with_mode(t0, 0)`
        // must dirty ONLY core 0 and rotate to the sibling.
        let idle_core = (0..4).find(|&c| sel3[c].is_none()).unwrap();
        let t_idle = kernel.create_thread(pid, "t_idle", 0x1000, 0, 0xB000, 30, idle_core);
        kernel.start_thread(t_idle);
        let (sel_full, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(sel_full[0], Some(t0));
        assert_eq!(sel_full.iter().flatten().count(), 4);

        let t3 = kernel.create_thread(pid, "t3", 0x1000, 0, 0xC000, 30, 0);
        kernel.start_thread(t3);
        let (sel4, _) = kernel.select_scheduled_threads_dirty();
        assert_eq!(sel4[0], Some(t0));
        let hints4 = kernel.scheduler_yield_hints(&sel4);
        assert!(hints4.same_prio[0]);
        assert!(hints4.has_unselected_for_core[0]);
        // `t0` has affinity `0b1111` and core 0 has `scheduled_count(0) > 1`, so
        // if core 1/2/3 becomes idle Pass 2 can migrate `t0` onto it to let `t3` run.
        assert!(hints4.has_unselected_for_core[1]);

        kernel.yield_thread_with_mode(t0, 0);
        assert_eq!(kernel.sched_dirty_cores(), 1u8 << 0);
        let (sel5, touched) = kernel.select_scheduled_threads_dirty();
        assert_eq!(touched, 1u8 << 0);
        assert_eq!(sel5[0], Some(t3));

        // When `t0` and `t3` are both single-core-pinned to core 0, core 1..3
        // cannot pull work from core 0, so `has_unselected_for_core[1]` is false
        // while `has_unselected_for_core[0]` remains true.
        kernel.threads.get_mut(&t0).unwrap().affinity_mask = 1u64 << 0;
        kernel.scheduler.queue_mut().unsuggest_all(30, t0);
        let hints5 = kernel.scheduler_yield_hints(&sel5);
        assert!(hints5.has_unselected);
        assert!(hints5.has_unselected_for_core[0]);
        assert!(!hints5.has_unselected_for_core[1]);
    }
}
