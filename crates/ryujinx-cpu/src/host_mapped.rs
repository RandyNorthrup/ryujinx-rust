//! Host-mapped guest address space with a shared backing store (M6.3 + M6.5).
//!
//! This is the real `MemoryManagerHostMapped`-style backend: guest physical
//! memory lives in a single shared **backing object** (an anonymous `memfd`),
//! and a contiguous host-virtual **reservation** covers the guest virtual
//! address range with `PROT_NONE` reserved holes. Mapping a range
//! (`KPageTable::map_pages` -> [`HostPageTableBackend`]) maps the backing object
//! at the page's physical offset into the reservation at the page's virtual
//! address, with `MAP_SHARED | MAP_FIXED`; unmapping restores the `PROT_NONE`
//! reserved hole. Because the backing object is shared, the **same physical page
//! can be mapped at two virtual addresses** -- which is exactly what the
//! memory-aliasing syscalls (`svcMapMemory`/`svcUnmapMemory`) need.
//!
//! The JIT reads/writes guest memory as `memory_base + va` (see
//! [`native_memory_base`](HostMappedAddressSpace::native_memory_base)); a mapped
//! page is plain shared memory reached with no per-access checks, and the
//! kernel demand-pages it (the `memfd` page is faulted in lazily by the OS).
//! Accesses to unmapped (reserved-hole) addresses fault as genuine guest access
//! violations.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use armeilleure::memory::{MemoryManager, MemoryManagerType};
use armeilleure::state::V128;
use ryujinx_kernel::memory::{
    AddressSpaceConfig, AddressSpaceLayout, AddressSpaceType, KMemoryPermission, KPageList,
    KPageTable, MemoryState, PAGE_SIZE, PageTableBackend, create_user_address_space,
};

const PAGE: usize = PAGE_SIZE as usize;

/// Translates a kernel permission to an `mmap`/`mprotect` protection mask. Guest
/// execute permission is not propagated to the host: the JIT translates guest
/// code rather than executing these pages directly.
const fn prot_of(permission: KMemoryPermission) -> libc::c_int {
    let mut prot = 0;
    if permission.contains(KMemoryPermission::READ) {
        prot |= libc::PROT_READ;
    }
    if permission.contains(KMemoryPermission::WRITE) {
        prot |= libc::PROT_WRITE;
    }
    if prot == 0 { libc::PROT_NONE } else { prot }
}

// ---------------------------------------------------------------------------
// Host reservation + shared backing store
// ---------------------------------------------------------------------------

/// A host-virtual reservation backed by a shared `memfd`. The reservation spans
/// the guest virtual range `[0, size)`; the backing object holds guest physical
/// memory addressed by physical offset.
struct HostReservation {
    /// Host base of the reservation; guest VA `va` lives at `base + va`.
    base: *mut u8,
    /// Reservation size in bytes (covers the guest VA range used).
    size: usize,
    /// Shared backing object (anonymous `memfd`); physical address = file offset.
    backing_fd: libc::c_int,
    /// Backing object size in bytes.
    backing_size: usize,
    /// Live `va_page -> pa` mappings (the authority for `is_mapped` and physical
    /// region recovery). Guarded by a mutex; map/unmap run under the kernel lock,
    /// queries are infrequent (not on the JIT access path).
    mappings: Mutex<BTreeMap<u64, u64>>,
}

// SAFETY: the reservation is a raw region addressed by offset; concurrent guest
// access is synchronized by the owner, and the mapping table is mutex-guarded.
unsafe impl Send for HostReservation {}
unsafe impl Sync for HostReservation {}

impl HostReservation {
    /// Reserves `size` bytes of host VA (`PROT_NONE` reserved hole) backed by a
    /// `backing_size`-byte shared `memfd`.
    fn new(size: usize, backing_size: usize) -> Self {
        assert!(size % PAGE == 0 && size > 0, "size must be page-aligned");
        assert!(backing_size % PAGE == 0 && backing_size > 0);

        // SAFETY: anonymous PROT_NONE reservation; no physical commit. The
        // reservation is carved into shared views by `map`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "PROT_NONE reservation failed");

        // SAFETY: create an anonymous shared backing object sized for the guest
        // physical address space; pages are faulted in lazily (sparse).
        let backing_fd = unsafe {
            let name = c"ryujinx-guest-dram";
            libc::memfd_create(name.as_ptr(), 0)
        };
        assert!(backing_fd >= 0, "memfd_create failed");
        // SAFETY: size the backing object; sparse until pages are written.
        let backing_off = libc::off_t::try_from(backing_size).expect("backing size fits off_t");
        let truncated = unsafe { libc::ftruncate(backing_fd, backing_off) };
        assert_eq!(truncated, 0, "ftruncate of backing object failed");

        Self {
            base: ptr.cast::<u8>(),
            size,
            backing_fd,
            backing_size,
            mappings: Mutex::new(BTreeMap::new()),
        }
    }

    /// JIT `NativeContext` memory base: guest VA `va` is reached at `base + va`.
    fn native_memory_base(&self) -> u64 {
        self.base as u64
    }

    const fn contains(&self, va: u64) -> bool {
        (va as usize) < self.size
    }

    /// Host pointer for guest address `va` (caller ensures it is mapped).
    const fn host_ptr(&self, va: u64) -> *mut u8 {
        // SAFETY: `va` is within the reservation.
        unsafe { self.base.add(va as usize) }
    }

    /// Maps the physical pages of `page_list` at virtual address `va`, with the
    /// given protection. The same physical pages may be mapped at more than one
    /// `va` (aliasing). Records each `va_page -> pa`.
    fn map(
        &self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let prot = prot_of(permission);
        let mut current_va = va;
        let mut to_insert: Vec<(u64, u64)> = Vec::new();
        for node in page_list.nodes() {
            let len = node.pages_count as usize * PAGE;
            let offset = libc::off_t::try_from(node.address)
                .map_err(|_| ryujinx_horizon_common::kernel_result::INVALID_MEM_RANGE)?;
            // SAFETY: maps the shared backing at physical offset `node.address`
            // over the reserved hole at `base + current_va`. MAP_FIXED
            // atomically replaces it.
            let mapped = unsafe {
                libc::mmap(
                    self.base.add(current_va as usize).cast(),
                    len,
                    prot,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    self.backing_fd,
                    offset,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(ryujinx_horizon_common::kernel_result::OUT_OF_MEMORY);
            }
            for i in 0..node.pages_count {
                to_insert.push((current_va + i * PAGE_SIZE, node.address + i * PAGE_SIZE));
            }
            current_va += node.pages_count * PAGE_SIZE;
        }
        // Record the mappings only after all host views are installed.
        self.mappings
            .lock()
            .expect("mappings poisoned")
            .extend(to_insert);
        Ok(())
    }

    /// Unmaps `pages_count` pages at `va`, restoring the `PROT_NONE` reserved hole
    /// and returning the physical page runs that backed the range.
    fn unmap(&self, va: u64, pages_count: u64) -> KPageList {
        let mut freed = KPageList::new();
        {
            let mut mappings = self.mappings.lock().expect("mappings poisoned");
            for i in 0..pages_count {
                if let Some(pa) = mappings.remove(&(va + i * PAGE_SIZE)) {
                    freed.add_range(pa, 1);
                }
            }
        }
        let len = pages_count as usize * PAGE;
        // SAFETY: restores an anonymous PROT_NONE reserved hole over the range,
        // dropping the shared view so a future map starts from a clean state.
        unsafe {
            libc::mmap(
                self.base.add(va as usize).cast(),
                len,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            );
        }
        freed
    }

    /// Changes the protection of `pages_count` pages at `va`.
    fn reprotect(&self, va: u64, pages_count: u64, permission: KMemoryPermission) {
        let len = pages_count as usize * PAGE;
        // SAFETY: `[va, va + len)` lies within the reservation and is mapped.
        unsafe {
            libc::mprotect(self.base.add(va as usize).cast(), len, prot_of(permission));
        }
    }

    /// Changes the host protection of the page-aligned span covering
    /// `[va, va + len)` to a raw `mprotect` mask. The memory-tracking
    /// write-protection primitive (C# `MemoryBlock.Reprotect` as used by
    /// `MemoryTracking`); never grants `PROT_EXEC` -- the JIT does not execute
    /// from the guest reservation.
    fn reprotect_span(&self, va: u64, len: usize, prot: libc::c_int) {
        let start = (va as usize) & !(PAGE - 1);
        let end = (va as usize + len + PAGE - 1) & !(PAGE - 1);
        // SAFETY: the span lies within the fixed reservation; `mprotect` on
        // unmapped holes inside it fails harmlessly (checked by callers via
        // `is_mapped` where it matters), and is async-signal-safe.
        unsafe {
            libc::mprotect(self.base.add(start).cast(), end - start, prot);
        }
    }

    /// Recovers the physical page runs backing `[va, va + pages_count * page)`.
    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
        let mappings = self.mappings.lock().expect("mappings poisoned");
        let mut list = KPageList::new();
        for i in 0..pages_count {
            if let Some(&pa) = mappings.get(&(va + i * PAGE_SIZE)) {
                list.add_range(pa, 1);
            }
        }
        list
    }

    /// `true` if `va`'s page is currently mapped.
    fn is_mapped(&self, va: u64) -> bool {
        self.mappings
            .lock()
            .expect("mappings poisoned")
            .contains_key(&(va - va % PAGE_SIZE))
    }
}

impl HostReservation {
    /// Copies `buf.len()` bytes at guest `va` into `buf`, page by page; unmapped
    /// pages read as zeros. The mapping lock is held across the copy (the guard
    /// temporary lives to the end of the statement), so a concurrent `unmap`
    /// (which removes the entries under the same lock before restoring the
    /// `PROT_NONE` hole) cannot pull a page out from under it.
    fn read_bytes(&self, va: u64, buf: &mut [u8]) {
        self.read_bytes_locked(&self.mappings.lock().expect("mappings poisoned"), va, buf);
    }

    /// The copy loop of [`Self::read_bytes`], running under the mapping lock.
    fn read_bytes_locked(&self, mappings: &BTreeMap<u64, u64>, va: u64, buf: &mut [u8]) {
        let mut off = 0usize;
        while off < buf.len() {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur % PAGE_SIZE) as usize;
            let chunk = (PAGE - page_off).min(buf.len() - off);
            if self.contains(cur) && mappings.contains_key(&(cur - cur % PAGE_SIZE)) {
                // SAFETY: the page is mapped within the reservation (checked
                // above under the mapping lock) and `chunk` does not cross its
                // page boundary; the destination range lies within `buf`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.host_ptr(cur),
                        buf.as_mut_ptr().add(off),
                        chunk,
                    );
                }
            } else {
                buf[off..off + chunk].fill(0);
            }
            off += chunk;
        }
    }

    /// Writes `data` at guest `va`, page by page; unmapped pages are skipped.
    /// The mapping lock is held across the copy (see [`Self::read_bytes`]).
    fn write_bytes(&self, va: u64, data: &[u8]) {
        self.write_bytes_locked(&self.mappings.lock().expect("mappings poisoned"), va, data);
    }

    /// The copy loop of [`Self::write_bytes`], running under the mapping lock.
    fn write_bytes_locked(&self, mappings: &BTreeMap<u64, u64>, va: u64, data: &[u8]) {
        let mut off = 0usize;
        while off < data.len() {
            let cur = va.wrapping_add(off as u64);
            let page_off = (cur % PAGE_SIZE) as usize;
            let chunk = (PAGE - page_off).min(data.len() - off);
            if self.contains(cur) && mappings.contains_key(&(cur - cur % PAGE_SIZE)) {
                // SAFETY: the page is mapped within the reservation (checked
                // above under the mapping lock) and `chunk` does not cross its
                // page boundary; the source range lies within `data`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(off),
                        self.host_ptr(cur),
                        chunk,
                    );
                }
            }
            off += chunk;
        }
    }
}

impl core::fmt::Debug for HostReservation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostReservation")
            .field("base", &self.base)
            .field("size", &self.size)
            .field("backing_size", &self.backing_size)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Guest memory view
// ---------------------------------------------------------------------------

/// A long-lived, thread-safe window onto the guest memory of a
/// [`HostMappedAddressSpace`].
///
/// For host subsystems that outlive any single service request -- the GPU
/// executor reading pushbuffers and writing engine semaphores while guest
/// threads keep running.
///
/// Access goes through the same shared host reservation the JIT executes
/// against (guest VA `va` lives at host `base + va`), so a write is immediately
/// visible to guest code polling those bytes -- the visibility C# gets from
/// sharing one `IVirtualMemoryManager` reference between the CPU and
/// `Ryujinx.Graphics.Gpu`. Unmapped pages read as zeros and are skipped on
/// write, matching the `ryujinx-horizon` `GuestMemory` contract (the C#
/// analogue throws `InvalidMemoryRegionException`; services there swallow it
/// per-request, which a detached host thread cannot).
#[derive(Clone, Debug)]
pub struct GuestMemoryView {
    reservation: Arc<HostReservation>,
}

impl GuestMemoryView {
    /// `true` if guest `va`'s page is currently mapped.
    #[must_use]
    pub fn is_mapped(&self, va: u64) -> bool {
        self.reservation.contains(va) && self.reservation.is_mapped(va)
    }

    /// Host base of the reservation: guest VA `va` lives at host `base + va`
    /// (the JIT `NativeContext` memory base).
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        self.reservation.native_memory_base()
    }

    /// Read `buf.len()` bytes at guest `va`; unmapped pages read as zeros.
    pub fn read(&self, va: u64, buf: &mut [u8]) {
        self.reservation.read_bytes(va, buf);
    }

    /// Read `size` bytes at guest `va` into a new buffer; unmapped pages read
    /// as zeros.
    #[must_use]
    pub fn read_vec(&self, va: u64, size: usize) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        self.reservation.read_bytes(va, &mut buf);
        buf
    }

    /// Write `data` at guest `va`; unmapped pages are skipped.
    pub fn write(&self, va: u64, data: &[u8]) {
        self.reservation.write_bytes(va, data);
    }

    /// Total byte span of the guest reservation (for fault-window registration).
    #[must_use]
    pub fn reservation_size(&self) -> u64 {
        self.reservation.size as u64
    }

    /// Changes the host protection of the pages covering `[va, va + size)`.
    ///
    /// The memory-tracking write-interception primitive: tracked-but-clean
    /// regions drop `WRITE` (or all access) so the next guest store faults into
    /// the tracking handler, exactly like C# `MemoryTracking` calling
    /// `MemoryBlock.Reprotect`. `EXECUTE` is never granted -- JIT-compiled code
    /// does not live in the guest reservation.
    pub fn reprotect(&self, va: u64, size: u64, permission: ryujinx_memory::MemoryPermission) {
        use ryujinx_memory::MemoryPermission;
        let mut prot = 0;
        if permission.contains(MemoryPermission::READ) {
            prot |= libc::PROT_READ;
        }
        if permission.contains(MemoryPermission::WRITE) {
            prot |= libc::PROT_WRITE;
        }
        if prot == 0 {
            prot = libc::PROT_NONE;
        }
        self.reservation
            .reprotect_span(va, usize::try_from(size).unwrap_or(usize::MAX), prot);
    }
}

impl Drop for HostReservation {
    fn drop(&mut self) {
        // SAFETY: base/size came from a successful mmap; backing_fd from memfd.
        unsafe {
            libc::munmap(self.base.cast(), self.size);
            libc::close(self.backing_fd);
        }
    }
}

// ---------------------------------------------------------------------------
// Page-table backend
// ---------------------------------------------------------------------------

/// A [`PageTableBackend`] over a shared [`HostReservation`]: it performs the real
/// host mapping/unmapping and recovers physical regions for aliasing.
#[derive(Debug)]
struct HostPageTableBackend {
    reservation: Arc<HostReservation>,
}

impl PageTableBackend for HostPageTableBackend {
    fn map_pages(
        &mut self,
        va: u64,
        page_list: &KPageList,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.map(va, page_list, permission)
    }

    fn unmap(&mut self, va: u64, pages_count: u64) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.unmap(va, pages_count);
        Ok(())
    }

    fn reprotect(
        &mut self,
        va: u64,
        pages_count: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.reservation.reprotect(va, pages_count, permission);
        Ok(())
    }

    fn get_physical_regions(&self, va: u64, pages_count: u64) -> KPageList {
        self.reservation.get_physical_regions(va, pages_count)
    }
}

// ---------------------------------------------------------------------------
// Public address space
// ---------------------------------------------------------------------------

/// Builds the default 39-bit user address-space layout used by the standalone
/// address space.
fn default_layout() -> ryujinx_kernel::memory::AddressSpaceLayout {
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

/// An independent host read-write `MAP_SHARED` view over a range of the guest
/// `memfd` backing object.
///
/// Allows host HLE services (HID, time, etc.) to update shared-memory pages
/// directly in place while the guest mapping retains its requested protection
/// (e.g. `PROT_READ`) with zero `mprotect` toggling or concurrent guest races.
pub struct HostSharedMemoryView {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `ptr` points to an owned `MAP_SHARED` host mapping valid for `len`
// bytes until `Drop`; exclusive access to `&mut [u8]` is enforced by `&mut self`
// (or an enclosing `Mutex`).
unsafe impl Send for HostSharedMemoryView {}
// SAFETY: `&self` does not expose unsynchronized mutation.
unsafe impl Sync for HostSharedMemoryView {}

impl HostSharedMemoryView {
    /// Mutable byte slice over the host-mapped shared-memory alias.
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was mapped with `PROT_READ | PROT_WRITE` for
        // `self.len` bytes and remains valid until `Drop`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for HostSharedMemoryView {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come from a successful `libc::mmap`
        // in `HostMappedAddressSpace::map_host_rw_alias`.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
    }
}

/// A host-mapped guest address space: a shared backing store governed by a
/// [`KPageTable`]. Guest physical memory can be aliased at multiple virtual
/// addresses (`svcMapMemory`).
pub struct HostMappedAddressSpace {
    reservation: Arc<HostReservation>,
    page_table: KPageTable,
}

impl HostMappedAddressSpace {
    /// Reserve a host-mapped space whose heap holds at least `pages` pages, based
    /// at the layout's heap-region start.
    ///
    /// # Panics
    ///
    /// Panics if `pages` is zero or the reservation/layout cannot be created.
    #[must_use]
    pub fn new(pages: usize) -> Self {
        assert!(pages > 0, "address space needs at least one page");
        Self::with_layout(default_layout())
    }

    /// Reserve a host-mapped space governed by the supplied address-space
    /// `layout` -- the image-derived layout a loaded program needs (its code
    /// region sized to the image). The kernel process servicing the program's
    /// syscalls must bind to the *same* layout (see
    /// [`shared_backend`](Self::shared_backend)) so both page tables over the
    /// shared backing store agree on region boundaries.
    ///
    /// # Panics
    ///
    /// Panics if the reservation cannot be created.
    #[must_use]
    pub fn with_layout(layout: AddressSpaceLayout) -> Self {
        // The reservation (and its identity-offset backing object) spans the whole
        // guest address space, not just up to the heap region: a guest can map
        // shared memory (`svcMapSharedMemory`) anywhere outside heap/alias --
        // Pokémon Scarlet maps the `time:u` block above the heap, ~195 GiB in --
        // and that VA must be both reserved and backed. The reservation is
        // `PROT_NONE` and the backing object is sparse, so the unused span costs no
        // physical memory.
        let reservation_size = usize::try_from(layout.addr_space_end)
            .expect("guest address-space size fits the host address space");
        let reservation = Arc::new(HostReservation::new(reservation_size, reservation_size));
        let backend = HostPageTableBackend {
            reservation: Arc::clone(&reservation),
        };
        Self {
            reservation,
            page_table: KPageTable::new(layout, Box::new(backend)),
        }
    }

    /// Lowest guest virtual address of the heap region.
    #[must_use]
    pub const fn guest_base(&self) -> u64 {
        self.page_table.layout().heap_region_start
    }

    /// JIT `NativeContext` memory base (`host_base`, since the reservation spans
    /// guest VA from zero).
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        self.reservation.native_memory_base()
    }

    /// The byte span of the host reservation backing this space. Guest VA `0`
    /// maps to [`native_memory_base`](Self::native_memory_base), so a host fault
    /// in `[base, base + address_space_size())` is a guest memory access and one
    /// outside it is a genuine host bug -- the guest-fault handler
    /// ([`ryujinx_cpu::guest_fault`](crate::guest_fault)) uses this window to
    /// tell the two apart.
    #[must_use]
    pub const fn address_space_size(&self) -> u64 {
        self.page_table.layout().addr_space_end
    }

    /// The governing page table.
    #[must_use]
    pub const fn page_table(&self) -> &KPageTable {
        &self.page_table
    }

    /// Mutable access to the governing page table (for syscall handlers).
    pub const fn page_table_mut(&mut self) -> &mut KPageTable {
        &mut self.page_table
    }

    /// A page-table backend sharing this space's backing store, so a kernel
    /// process's own [`KPageTable`] can map/alias the very same guest memory the
    /// JIT accesses here.
    #[must_use]
    pub fn shared_backend(&self) -> Box<dyn PageTableBackend> {
        Box::new(HostPageTableBackend {
            reservation: Arc::clone(&self.reservation),
        })
    }

    /// A long-lived [`GuestMemoryView`] over this space's guest memory, for
    /// host subsystems (the GPU executor) that read and write guest memory
    /// outside any request scope and concurrently with guest execution.
    #[must_use]
    pub fn memory_view(&self) -> GuestMemoryView {
        GuestMemoryView {
            reservation: Arc::clone(&self.reservation),
        }
    }

    /// Create an independent host `PROT_READ | PROT_WRITE` `MAP_SHARED` alias
    /// over the physical `memfd` pages backing identity-mapped guest shared
    /// memory `[guest_va, guest_va + size)`. Returns `None` if the size/offset
    /// is invalid or `mmap` fails.
    #[must_use]
    pub fn map_host_rw_alias(&self, guest_va: u64, size: u64) -> Option<HostSharedMemoryView> {
        let len = usize::try_from(size).ok()?;
        if len == 0 || len % PAGE != 0 {
            return None;
        }
        let offset = libc::off_t::try_from(guest_va).ok()?;
        if (guest_va as usize).saturating_add(len) > self.reservation.backing_size {
            return None;
        }
        // SAFETY: `self.reservation.backing_fd` is a valid `memfd` sized to
        // `backing_size`; mapping `[offset, offset + len)` with `MAP_SHARED`
        // yields an independent host RW alias sharing the exact same physical
        // pages as the guest mapping.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.reservation.backing_fd,
                offset,
            )
        };
        if ptr == libc::MAP_FAILED {
            None
        } else {
            Some(HostSharedMemoryView {
                ptr: ptr.cast::<u8>(),
                len,
            })
        }
    }

    /// Map `pages` heap pages at `va` (identity-backed: physical address = `va`).
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the range is invalid or already mapped.
    pub fn map_heap(
        &mut self,
        va: u64,
        pages: u64,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.map_region(va, pages, MemoryState::HEAP, permission)
    }

    /// Map `pages` pages at `va` with the given memory `state` and `permission`
    /// (identity-backed: physical address = `va`). Used to lay a loaded program
    /// into its address space -- the image into the code region, the stack into
    /// the stack region, and the thread-local page into the TLS region -- each
    /// with the state the kernel expects for that region.
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the range is invalid for `state` or already
    /// mapped.
    pub fn map_region(
        &mut self,
        va: u64,
        pages: u64,
        state: MemoryState,
        permission: KMemoryPermission,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        let mut list = KPageList::new();
        list.add_range(va, pages);
        self.page_table.map_pages(va, &list, state, permission)
    }

    /// `svcMapMemory`: alias the `size` bytes at `src` into the unmapped `dst`
    /// (in the stack region). The same physical pages back both addresses.
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the ranges are not in the required states.
    pub fn map_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.page_table.map_memory(dst, src, size)
    }

    /// `svcUnmapMemory`: the inverse of [`map_memory`](Self::map_memory).
    ///
    /// # Errors
    ///
    /// Returns the kernel error if the ranges are not aliases in the required
    /// states.
    pub fn unmap_memory(
        &mut self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), ryujinx_horizon_common::Result> {
        self.page_table.unmap_memory(dst, src, size)
    }
}

impl MemoryManager for HostMappedAddressSpace {
    fn address_space_bits(&self) -> i32 {
        let top = self.reservation.size as u64;
        i32::try_from(64 - top.leading_zeros()).unwrap_or(64)
    }

    fn page_table_pointer(&self) -> *const u8 {
        self.reservation.base
    }

    fn manager_type(&self) -> MemoryManagerType {
        MemoryManagerType::HostMapped
    }

    fn read_u8(&self, va: u64) -> u8 {
        // SAFETY: a mapped page is plain shared memory; the OS demand-pages the
        // backing object on first touch.
        unsafe { self.reservation.host_ptr(va).read() }
    }
    fn read_u16(&self, va: u64) -> u16 {
        u16::from_le_bytes([self.read_u8(va), self.read_u8(va + 1)])
    }
    fn read_u32(&self, va: u64) -> u32 {
        // SAFETY: a mapped page is plain shared memory; unaligned little-endian
        // load matches guest ARMv8 memory semantics without byte-tearing.
        u32::from_le(unsafe { self.reservation.host_ptr(va).cast::<u32>().read_unaligned() })
    }
    fn read_u64(&self, va: u64) -> u64 {
        // SAFETY: as `read_u32`.
        u64::from_le(unsafe { self.reservation.host_ptr(va).cast::<u64>().read_unaligned() })
    }
    fn read_v128(&self, va: u64) -> V128 {
        V128::from_u64(self.read_u64(va), self.read_u64(va + 8))
    }

    fn write_u8(&mut self, va: u64, value: u8) {
        // SAFETY: as `read_u8`; the page is mapped shared memory.
        unsafe { self.reservation.host_ptr(va).write(value) }
    }
    fn write_u16(&mut self, va: u64, value: u16) {
        // SAFETY: as `read_u32`.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u16>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_u32(&mut self, va: u64, value: u32) {
        // SAFETY: as `read_u32`; avoids byte-tearing visible to concurrent JIT threads.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u32>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_u64(&mut self, va: u64, value: u64) {
        // SAFETY: as `read_u32`.
        unsafe {
            self.reservation
                .host_ptr(va)
                .cast::<u64>()
                .write_unaligned(value.to_le());
        }
    }
    fn write_v128(&mut self, va: u64, value: V128) {
        self.write_u64(va, value.get_u64_e0());
        self.write_u64(va + 8, value.get_u64_e1());
    }

    fn is_mapped(&self, va: u64) -> bool {
        self.reservation.contains(va) && self.reservation.is_mapped(va)
    }

    fn signal_memory_tracking(&self, _va: u64, _size: u64, _write: bool) {}

    fn atomic_load_u32(&self, va: u64) -> Option<u32> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: `self.reservation.base` is page-aligned (`mmap`) and `va` is
        // 4-byte aligned and mapped, so `host_ptr(va)` is aligned and valid for
        // an atomic 32-bit load concurrent with JIT `LOCK CMPXCHG`.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(u32::from_le(atom.load(Ordering::Acquire)))
    }

    fn atomic_store_u32(&mut self, va: u64, value: u32) -> bool {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return false;
        }
        // SAFETY: as `atomic_load_u32`; `Release` orders prior state writes
        // before releasing a guest userspace lock word.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        atom.store(value.to_le(), Ordering::Release);
        true
    }

    fn atomic_compare_exchange_u32(
        &mut self,
        va: u64,
        current: u32,
        new: u32,
    ) -> Option<Result<u32, u32>> {
        if (va & 3) != 0 || !self.reservation.contains(va) || !self.reservation.is_mapped(va) {
            return None;
        }
        // SAFETY: as `atomic_load_u32`; hardware CAS against concurrent JIT
        // `LDAXR`/`STLXR` threads, matching C# `Interlocked.CompareExchange`.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*self.reservation.host_ptr(va).cast::<AtomicU32>() };
        Some(
            atom.compare_exchange(
                current.to_le(),
                new.to_le(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(u32::from_le)
            .map_err(u32::from_le),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::HostMappedAddressSpace;
    use armeilleure::memory::MemoryManager;
    use ryujinx_kernel::memory::{KMemoryPermission, PAGE_SIZE};

    #[test]
    fn maps_and_round_trips_shared_memory() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map two pages");

        space.write_u64(base, 0xFEED_FACE_1234_5678);
        assert_eq!(space.read_u64(base), 0xFEED_FACE_1234_5678);
        space.write_u32(base + PAGE_SIZE, 0xABCD_1234);
        assert_eq!(space.read_u32(base + PAGE_SIZE), 0xABCD_1234);
    }

    #[test]
    fn memory_view_shares_the_reservation_and_survives_the_space() {
        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map two pages");
        let view = space.memory_view();

        // A view write is visible to the space (same backing bytes), spanning
        // a page boundary.
        let payload: Vec<u8> = (0..64u8).collect();
        view.write(base + PAGE_SIZE - 32, &payload);
        assert_eq!(space.read_u8(base + PAGE_SIZE - 32), 0);
        assert_eq!(space.read_u8(base + PAGE_SIZE - 31), 1);
        assert_eq!(space.read_u8(base + PAGE_SIZE + 31), 63);

        // A space write is visible to the view.
        space.write_u32(base, 0xDEAD_BEEF);
        assert_eq!(view.read_vec(base, 4), 0xDEAD_BEEFu32.to_le_bytes());

        // Unmapped guest memory reads as zeros and swallows writes.
        let unmapped = base + 64 * PAGE_SIZE;
        assert!(!view.is_mapped(unmapped));
        view.write(unmapped, &[1, 2, 3, 4]);
        assert_eq!(view.read_vec(unmapped, 4), vec![0, 0, 0, 0]);

        // A read straddling a mapped->unmapped boundary zero-fills the
        // unmapped tail.
        let straddle = base + 2 * PAGE_SIZE - 2;
        space.write_u8(straddle, 0xAA);
        space.write_u8(straddle + 1, 0xBB);
        assert_eq!(view.read_vec(straddle, 4), vec![0xAA, 0xBB, 0, 0]);

        // The view keeps the reservation alive after the space is dropped.
        drop(space);
        assert_eq!(view.read_vec(base, 4), 0xDEAD_BEEFu32.to_le_bytes());
    }

    #[test]
    fn jit_guest_access_reaches_mapped_memory() {
        use armeilleure::state::NativeContext;
        use armeilleure::translation::Translator;

        // Guest at 0x9000_0000:  STR X1,[X0] ; LDR X2,[X0] ; RET
        const CODE: [u32; 3] = [0xF900_0001, 0xF940_0002, 0xD65F_03C0];

        let mut space = HostMappedAddressSpace::new(8);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map one page");

        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(0, base);
        ctx.set_x(1, 0x0102_0304_0506_0708);
        ctx.set_x(30, 0);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, |a: u64| {
                usize::try_from(a.checked_sub(0x9000_0000)? / 4)
                    .ok()
                    .and_then(|i| CODE.get(i).copied())
            })
            .expect("translate");
        // SAFETY: matching guest ABI; the store/load hit the mapped page.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(2),
            0x0102_0304_0506_0708,
            "LDR reads the stored value"
        );
        assert_eq!(space.read_u64(base), 0x0102_0304_0506_0708);
    }

    #[test]
    fn is_mapped_follows_the_page_table() {
        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        assert!(!space.is_mapped(base));
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map one page");
        assert!(space.is_mapped(base));
        assert!(!space.is_mapped(base + PAGE_SIZE));
    }

    #[test]
    fn map_memory_aliases_physical_pages_across_two_virtual_addresses() {
        let mut space = HostMappedAddressSpace::new(8);
        let heap_base = space.guest_base();
        let stack_base = space.page_table().layout().stack_region_start;

        // Map one heap page and write a sentinel.
        space
            .map_heap(heap_base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap page");
        space.write_u64(heap_base, 0xDEAD_BEEF_CAFE_BABE);

        // Alias it into the stack region. The source is now borrowed (its access
        // is revoked), but the destination sees the very same physical bytes.
        space
            .map_memory(stack_base, heap_base, PAGE_SIZE)
            .expect("svcMapMemory");
        assert_eq!(
            space.read_u64(stack_base),
            0xDEAD_BEEF_CAFE_BABE,
            "the alias reads the source's bytes (real physical aliasing)"
        );

        // Write through the alias while the source is borrowed.
        space.write_u64(stack_base + 0x10, 0x0BAD_F00D_0000_1111);

        // Unmap the alias; the source is restored to read-write and -- because
        // the two were true aliases of one physical page -- the write made
        // through the alias is visible at the source.
        space
            .unmap_memory(stack_base, heap_base, PAGE_SIZE)
            .expect("svcUnmapMemory");
        assert!(!space.is_mapped(stack_base));
        assert_eq!(
            space.read_u64(heap_base + 0x10),
            0x0BAD_F00D_0000_1111,
            "the source sees the alias's write (true physical sharing)"
        );
        assert_eq!(space.read_u64(heap_base), 0xDEAD_BEEF_CAFE_BABE);
    }

    /// A minimal guest context exposing only registers (the memory-mapping SVCs
    /// touch registers, not guest memory).
    struct RegGuest {
        regs: [u64; 32],
    }

    impl ryujinx_kernel::kernel::GuestContext for RegGuest {
        fn read_register(&self, index: usize) -> u64 {
            self.regs[index]
        }
        fn write_register(&mut self, index: usize, value: u64) {
            self.regs[index] = value;
        }
        fn read_memory(&self, _address: u64, len: usize) -> Vec<u8> {
            vec![0; len]
        }
        fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
    }

    #[test]
    fn svc_map_memory_aliases_real_guest_memory_through_the_kernel() {
        use ryujinx_kernel::kernel::{GuestContext as _, KernelContext, svc};
        use ryujinx_kernel::process::KProcessCapabilities;

        // A host-mapped space, and a kernel process whose page table is bound to
        // that same backing store -- so the kernel's memory SVCs operate on the
        // real guest pages the space exposes.
        let mut space = HostMappedAddressSpace::new(64);
        let heap_base = space.guest_base();
        let stack_base = space.page_table().layout().stack_region_start;

        let mut kernel = KernelContext::new(1);
        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xff);
        let pid = kernel
            .create_process_with_backend(0x0100_0000_0000_8000, "App", caps, space.shared_backend())
            .expect("process");
        let tid = kernel.create_thread(pid, "main", 0, 0, 0, 44, 0);
        kernel.start_thread(tid);

        let mut guest = RegGuest { regs: [0; 32] };

        // svcSetHeapSize: grow the heap by one page (allocated from the pool and
        // mapped into the shared backing).
        guest.write_register(1, 0x1000);
        kernel
            .handle_svc(svc::SET_HEAP_SIZE, &mut guest, tid)
            .expect("set heap size");
        assert_eq!(guest.read_register(1), heap_base);

        // Write a sentinel into the real heap page.
        space.write_u64(heap_base, 0xA5A5_5A5A_DEAD_BEEF);

        // svcMapMemory: alias the heap page into the stack region.
        guest.write_register(0, stack_base);
        guest.write_register(1, heap_base);
        guest.write_register(2, 0x1000);
        kernel
            .handle_svc(svc::MAP_MEMORY, &mut guest, tid)
            .expect("svcMapMemory");

        // The alias -- set up entirely through the kernel SVC path -- reads the
        // same physical bytes: end-to-end real memory aliasing.
        assert_eq!(space.read_u64(stack_base), 0xA5A5_5A5A_DEAD_BEEF);
        assert!(space.is_mapped(stack_base));

        // svcUnmapMemory reverses it.
        guest.write_register(0, stack_base);
        guest.write_register(1, heap_base);
        guest.write_register(2, 0x1000);
        kernel
            .handle_svc(svc::UNMAP_MEMORY, &mut guest, tid)
            .expect("svcUnmapMemory");
        assert!(!space.is_mapped(stack_base));
    }
}
