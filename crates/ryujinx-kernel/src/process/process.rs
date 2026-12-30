// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Process object. A focused port of C# `KProcess` binding together the page
//! table, handle table, capabilities, thread list, and lifecycle state.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ryujinx_horizon_common::Result as ResultCode;

use super::capabilities::KProcessCapabilities;
use super::handle_table::KHandleTable;
use super::state::ProcessState;
use crate::memory::address_space::{
    AddressSpaceConfig, AddressSpaceType, create_user_address_space,
};
use crate::memory::{KPageTable, NullBackend, PageTableBackend};
use crate::threading::ThreadId;

/// Builds the default 39-bit user address-space layout (used until a loaded
/// program supplies its real code size / address-space type).
fn default_layout() -> crate::memory::address_space::AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
        as_type: AddressSpaceType::Addr64Bit,
        addr_space_start: 0,
        addr_space_end: 0x80_0000_0000,
        code_address: 0x800_0000,
        code_size: 0x10_0000,
        memory_12gib: false,
        reserved_address_space_size: u64::MAX,
        enable_alias_region_extra_size: false,
        aslr_offsets: [0; 4],
    })
    .expect("default address-space layout is always valid")
}

/// A reference to a kernel object held by a process handle table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KObjectId {
    /// A thread.
    Thread(ThreadId),
    /// A process.
    Process(u64),
    /// An event (by kernel object id).
    Event(u64),
    /// A shared-memory object (by kernel object id).
    SharedMemory(u64),
    /// A transfer-memory object (by kernel object id).
    TransferMemory(u64),
    /// A code-memory object (by kernel object id).
    CodeMemory(u64),
    /// A session (by kernel object id).
    Session(u64),
}

/// Shared lock-free accounting for process memory sizes.
///
/// Allows decoupled memory SVCs (`0x01..0x06`, `0x2A..0x2D`, `0x90..0x91`) to
/// update `svcGetInfo` counters without holding the global kernel lock.
#[derive(Debug, Default)]
#[allow(clippy::struct_field_names)]
pub(crate) struct ProcessMemoryAccounting {
    pub(crate) heap_size: AtomicU64,
    pub(crate) physical_memory_size: AtomicU64,
    pub(crate) system_resource_size: AtomicU64,
}

/// A process: its identity, capabilities, page table, handle table, threads,
/// and state.
#[derive(Debug)]
pub struct KProcess {
    /// Process id.
    pub pid: u64,
    /// Title id.
    pub title_id: u64,
    /// Process name.
    pub name: String,
    /// Lifecycle state.
    pub state: ProcessState,
    /// Default CPU core for new threads.
    pub default_cpu_core: usize,
    /// Parsed kernel capabilities.
    pub capabilities: KProcessCapabilities,
    /// The process virtual-memory page table.
    pub page_table: KPageTable,
    /// Lock-free shared accounting for heap / physical-memory / system-resource sizes.
    pub(crate) memory_accounting: Arc<ProcessMemoryAccounting>,
    /// The committed memory that is *not* heap: the loaded image plus the main
    /// thread stack. Fixed at load. `svcGetInfo` `UsedMemorySize` reports this plus
    /// the heap (C# `KProcess.GetMemoryUsage` = image + main-thread stack + heap).
    pub image_and_stack_size: u64,
    /// `true` when the process was launched as an application (the booted title)
    /// rather than an applet or sysmodule. C# `KProcess.IsApplication`, set from
    /// `ProcessCreationFlags.IsApplication`; reported by `svcGetInfo` `IsApplication`.
    pub is_application: bool,
    /// The guest address of the process's user exception-context page (a zeroed
    /// TLS-region entry). C# `KProcess.UserExceptionContextAddress`, allocated by
    /// `AllocateThreadLocalStorage` in `ParseProcessInfo` and reported by
    /// `svcGetInfo` `UserExceptionContextAddress`; the guest crt0 seeds its
    /// exception-handling context there, so a `0` here faults the guest.
    pub user_exception_context_address: u64,
    /// The process handle table.
    pub handle_table: KHandleTable<KObjectId>,
    /// Ids of threads owned by this process.
    pub thread_ids: Vec<ThreadId>,
    /// The main thread, once created.
    pub main_thread_id: Option<ThreadId>,
    /// Per-core preemption-pinned threads (`KProcess.PinnedThreads`): when a
    /// thread has Horizon TLS `UserDisableCount != 0` on a core and is
    /// interrupted or enters a syscall, it is pinned here until
    /// `svcSynchronizePreemptionState` (`SVC 0x36`) unpins it.
    pub pinned_threads: [Option<ThreadId>; crate::constants::MAX_CPU_CORES_COUNT],
    /// Four 64-bit random entropy words seeded at process creation, returned by
    /// `svcGetInfo(InfoType::RandomEntropy, sub_id = 0..=3)` (C#
    /// `KProcess.RandomEntropy`).
    pub random_entropy: [u64; 4],
}

/// Generate four 64-bit process entropy words from OS randomness (falling back
/// to `RandomState` + `SystemTime` mixing if `/dev/urandom` is unavailable).
fn generate_process_entropy(pid: u64, title_id: u64) -> [u64; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher as _, Hasher as _};

    let mut raw = [0u8; 32];
    #[cfg(unix)]
    {
        use std::io::Read as _;
        if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
            if file.read_exact(&mut raw).is_ok() {
                let words = [
                    u64::from_le_bytes(raw[0..8].try_into().unwrap_or([0; 8])),
                    u64::from_le_bytes(raw[8..16].try_into().unwrap_or([0; 8])),
                    u64::from_le_bytes(raw[16..24].try_into().unwrap_or([0; 8])),
                    u64::from_le_bytes(raw[24..32].try_into().unwrap_or([0; 8])),
                ];
                if words != [0; 4] {
                    return words;
                }
            }
        }
    }
    let _ = &mut raw;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    std::array::from_fn(|i| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(pid);
        h.write_u64(title_id);
        h.write_u128(nanos);
        h.write_usize(i);
        h.finish().max(1)
    })
}

impl KProcess {
    /// Creates a process from its identity and parsed capabilities, sizing the
    /// handle table per the capabilities and giving it a default address space.
    ///
    /// # Errors
    ///
    /// Returns an error if the handle-table size requested by the capabilities
    /// is invalid.
    pub fn new(
        pid: u64,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
    ) -> Result<Self, ResultCode> {
        Self::new_with_backend(pid, title_id, name, capabilities, Box::new(NullBackend))
    }

    /// Creates a process whose page table is bound to `backend` -- the real
    /// host-mapped guest memory (Phase 6), so the memory syscalls operate on
    /// actual pages rather than bookkeeping alone. The address-space layout is
    /// the default 39-bit user layout (it must match the backend's reservation).
    ///
    /// # Errors
    ///
    /// Returns an error if the handle-table size requested by the capabilities
    /// is invalid.
    pub fn new_with_backend(
        pid: u64,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
        backend: Box<dyn PageTableBackend>,
    ) -> Result<Self, ResultCode> {
        Self::new_with_backend_and_layout(
            pid,
            title_id,
            name,
            capabilities,
            backend,
            default_layout(),
        )
    }

    /// Creates a process whose page table is bound to `backend` and uses the
    /// supplied address-space `layout`. A loaded program sizes its code region
    /// to the image (see [`program_address_space_layout`]); the JIT's
    /// host-mapped space must bind to the very same layout so the two page
    /// tables over the shared backing store agree on region boundaries.
    ///
    /// [`program_address_space_layout`]: crate::memory::program_address_space_layout
    ///
    /// # Errors
    ///
    /// Returns an error if the handle-table size requested by the capabilities
    /// is invalid.
    pub fn new_with_backend_and_layout(
        pid: u64,
        title_id: u64,
        name: impl Into<String>,
        capabilities: KProcessCapabilities,
        backend: Box<dyn PageTableBackend>,
        layout: crate::memory::address_space::AddressSpaceLayout,
    ) -> Result<Self, ResultCode> {
        let handle_table = KHandleTable::new(capabilities.handle_table_size)?;
        Ok(Self {
            pid,
            title_id,
            name: name.into(),
            state: ProcessState::Created,
            default_cpu_core: 0,
            capabilities,
            page_table: KPageTable::new(layout, backend),
            memory_accounting: Arc::new(ProcessMemoryAccounting::default()),
            image_and_stack_size: 0,
            is_application: false,
            user_exception_context_address: 0,
            handle_table,
            thread_ids: Vec::new(),
            main_thread_id: Option::None,
            pinned_threads: [None; crate::constants::MAX_CPU_CORES_COUNT],
            random_entropy: generate_process_entropy(pid, title_id),
        })
    }

    /// Registers a thread as belonging to this process (the first becomes the
    /// main thread).
    pub fn add_thread(&mut self, thread_id: ThreadId) {
        if self.main_thread_id.is_none() {
            self.main_thread_id = Some(thread_id);
        }
        self.thread_ids.push(thread_id);
    }

    /// Removes a (terminated) thread from the process.
    pub fn remove_thread(&mut self, thread_id: ThreadId) {
        self.thread_ids.retain(|&t| t != thread_id);
    }

    /// `true` if the process has fully exited.
    #[must_use]
    pub const fn has_exited(&self) -> bool {
        matches!(self.state, ProcessState::Exited)
    }

    /// Current heap size in bytes (`svcSetHeapSize`).
    #[must_use]
    pub fn heap_size(&self) -> u64 {
        self.memory_accounting.heap_size.load(Ordering::Acquire)
    }

    /// Total alias-region physical memory mapped in bytes.
    #[must_use]
    pub fn physical_memory_size(&self) -> u64 {
        self.memory_accounting
            .physical_memory_size
            .load(Ordering::Acquire)
    }

    /// Configured personal-mm-heap / system-resource size in bytes.
    #[must_use]
    pub fn system_resource_size(&self) -> u64 {
        self.memory_accounting
            .system_resource_size
            .load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::{KObjectId, KProcess};
    use crate::process::capabilities::KProcessCapabilities;
    use crate::process::state::ProcessState;

    #[test]
    fn create_and_track_threads() {
        let caps = KProcessCapabilities::default();
        let mut process = KProcess::new(1, 0x0100_0000_0000_8000, "Application", caps).unwrap();
        assert_eq!(process.state, ProcessState::Created);

        process.add_thread(10);
        process.add_thread(11);
        assert_eq!(process.main_thread_id, Some(10));
        assert_eq!(process.thread_ids, vec![10, 11]);

        process.remove_thread(10);
        assert_eq!(process.thread_ids, vec![11]);

        // The handle table accepts kernel-object references.
        let handle = process
            .handle_table
            .generate_handle(KObjectId::Thread(11))
            .unwrap();
        assert_eq!(
            process.handle_table.get_object(handle),
            Some(KObjectId::Thread(11))
        );
    }
}
