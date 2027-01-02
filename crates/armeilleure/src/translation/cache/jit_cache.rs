// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! JIT code cache: maps compiled functions into executable memory.
//!
//! Mirrors the C# `JitCache` class. Allocates large RWX regions and uses
//! [`CacheMemoryAllocator`] for sub-allocation. Platform-specific icache
//! invalidation is handled by [`super::jit_cache_invalidation`].

use std::marker::PhantomData;
use std::sync::Mutex;

use ryujinx_memory::memory_block::MemoryBlock;
use ryujinx_memory::{MemoryAllocationFlags, MemoryError};

use super::cache_entry::CacheEntry;
use super::cache_memory_allocator::CacheMemoryAllocator;
use crate::codegen::compiled_function::CompiledFunction;
use crate::codegen::unwinding::UnwindInfo;

/// Default cache region size: 128 MiB.
const CACHE_SIZE: usize = 128 * 1024 * 1024;

/// Code alignment in bytes.
///
/// Cranelift aligns 128-bit constants relative to the start of the function and,
/// on hosts without AVX, reads them through legacy-SSE memory operands that fault
/// when misaligned. Regions are page-aligned and every allocation size is rounded
/// up to this value, so every function starts on a multiple of it.
pub const CODE_ALIGNMENT: usize = 16;

/// Most regions a cache may have, so that every [`CacheEntry`] offset fits an `i32`.
const MAX_REGIONS: usize = (1 << 31) / CACHE_SIZE;

/// Why code could not be mapped into the cache.
#[derive(Debug, thiserror::Error)]
pub enum JitCacheError {
    /// The code is larger than a whole region.
    #[error("{0} bytes of code do not fit into a JIT cache region")]
    TooLarge(usize),
    /// Every region the cache may have is in use.
    #[error("the JIT cache is full")]
    Full,
    /// The host did not provide memory for another region.
    #[error("executable memory allocation failed for JIT cache region: {0}")]
    Allocation(#[from] MemoryError),
}

/// Lets the current thread write to the cache for as long as it is alive.
///
/// Apple Silicon never lets a thread both write and execute `MAP_JIT` memory: each
/// thread switches its own view between the two, and a write while it is executable
/// faults. Other hosts map the regions RWX and need nothing. The thread must not
/// run code from the cache while it holds this.
struct JitWriteGuard {
    /// The mode is per thread, so the guard must be dropped where it was created.
    _not_send: PhantomData<*const ()>,
}

impl JitWriteGuard {
    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(clippy::missing_const_for_fn)
    )]
    fn new() -> Self {
        Self::set_write_protected(false);
        Self {
            _not_send: PhantomData,
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn set_write_protected(protected: bool) {
        // SAFETY: only changes how this thread may access `MAP_JIT` memory.
        unsafe { libc::pthread_jit_write_protect_np(libc::c_int::from(protected)) };
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    const fn set_write_protected(_protected: bool) {}
}

impl Drop for JitWriteGuard {
    fn drop(&mut self) {
        Self::set_write_protected(true);
    }
}

/// A single allocated executable cache region backed by OS RWX memory.
struct CacheRegion {
    /// Underlying platform executable allocation (`mmap` on Unix, `VirtualAlloc` on Windows).
    block: MemoryBlock,
    /// Base pointer of the region (cached from `block.pointer()`).
    ptr: *mut u8,
    /// Total size of the region in bytes.
    size: usize,
}

// SAFETY: The underlying MemoryBlock is owned exclusively by this CacheRegion.
// Thread safety is provided by the Mutex inside JitCache.
unsafe impl Send for CacheRegion {}

impl CacheRegion {
    /// Allocate a new executable memory region.
    fn new(size: usize) -> Result<Self, JitCacheError> {
        let block = MemoryBlock::new(size, MemoryAllocationFlags::JIT)?;
        let ptr = block.pointer();
        Ok(Self { block, ptr, size })
    }
}

impl Drop for CacheRegion {
    fn drop(&mut self) {
        let _ = &self.block;
    }
}

/// Inner state protected by the mutex.
struct CacheInner {
    regions: Vec<CacheRegion>,
    allocators: Vec<CacheMemoryAllocator>,
    entries: Vec<CacheEntry>,
    active_region: usize,
    /// Size of every region in bytes.
    region_size: usize,
}

/// Thread-safe JIT code cache.
///
/// Maps compiled functions into executable memory regions, tracking their
/// location for later lookup or unmapping.
pub struct JitCache {
    inner: Mutex<CacheInner>,
}

impl JitCache {
    /// Create and initialise a new JIT cache.
    ///
    /// # Panics
    ///
    /// Panics if the host does not provide memory for the first region.
    #[must_use]
    pub fn new() -> Self {
        Self::with_region_size(CACHE_SIZE).expect("failed to create the JIT cache")
    }

    fn with_region_size(region_size: usize) -> Result<Self, JitCacheError> {
        let region = CacheRegion::new(region_size)?;
        let allocator = CacheMemoryAllocator::new(region_size as i32);
        Ok(Self {
            inner: Mutex::new(CacheInner {
                regions: vec![region],
                allocators: vec![allocator],
                entries: Vec::new(),
                active_region: 0,
                region_size,
            }),
        })
    }

    /// Map a compiled function into the cache and return a pointer to it.
    ///
    /// The returned pointer is valid for execution until [`unmap`](Self::unmap)
    /// is called for the same address.
    ///
    /// # Errors
    ///
    /// Returns [`JitCacheError`] if there is no room for the code. The cache stays
    /// usable.
    pub fn map(&self, func: &CompiledFunction) -> Result<*const u8, JitCacheError> {
        self.map_with_unwind(func.code(), func.unwind_info().clone())
    }

    /// Map raw position-independent native machine code bytes into executable
    /// cache memory (used by on-disk PPTC load).
    ///
    /// # Errors
    ///
    /// As for [`map`](Self::map).
    pub fn map_bytes(&self, code: &[u8]) -> Result<*const u8, JitCacheError> {
        self.map_with_unwind(code, UnwindInfo::default())
    }

    /// Map a batch of raw position-independent machine code slices under a
    /// single lock acquisition (used by warm-boot PPTC loading to avoid tens of
    /// thousands of redundant mutex lock/unlock pairs).
    ///
    /// Stops at the first slice there is no room for, so the result may be shorter
    /// than `slices`.
    #[must_use]
    pub fn map_bytes_batch(&self, slices: &[&[u8]]) -> Vec<*const u8> {
        let mut inner = self.inner.lock().expect("JitCache lock poisoned");
        inner.entries.reserve(slices.len());
        let guard = JitWriteGuard::new();
        slices
            .iter()
            .map_while(|code| Self::map_inner(&mut inner, &guard, code, UnwindInfo::default()).ok())
            .collect()
    }

    fn map_with_unwind(
        &self,
        code: &[u8],
        unwind_info: UnwindInfo,
    ) -> Result<*const u8, JitCacheError> {
        let mut inner = self.inner.lock().expect("JitCache lock poisoned");
        Self::map_inner(&mut inner, &JitWriteGuard::new(), code, unwind_info)
    }

    fn map_inner(
        inner: &mut CacheInner,
        _guard: &JitWriteGuard,
        code: &[u8],
        unwind_info: UnwindInfo,
    ) -> Result<*const u8, JitCacheError> {
        let code_size = Self::align_code_size(code.len());
        let (region_index, offset) = Self::allocate_inner(inner, code_size)?;

        // SAFETY: `offset` was returned by the allocator and is within the
        // region. `code_size >= code.len()`. The region is currently writable
        // (RWX, or by the guard). We hold `inner` exclusively, so there are no
        // concurrent writes to this range.
        let dst = unsafe {
            let dst = inner.regions[region_index].ptr.add(offset as usize);
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());

            // Invalidate icache on architectures that need it.
            #[cfg(target_arch = "aarch64")]
            super::jit_cache_invalidation::invalidate(dst, code_size);

            dst.cast_const()
        };

        let entry = CacheEntry::new(
            Self::global_offset(region_index, offset),
            code_size as i32,
            unwind_info,
        );

        // Insert sorted by offset (fast-path O(1) append on monotonic bump allocations).
        if inner.entries.last().is_none_or(|last| *last <= entry) {
            inner.entries.push(entry);
        } else {
            let pos = inner.entries.binary_search(&entry).unwrap_or_else(|i| i);
            inner.entries.insert(pos, entry);
        }

        Ok(dst)
    }

    /// Unmap a previously mapped function, freeing its cache space.
    pub fn unmap(&self, pointer: *const u8) {
        let mut inner = self.inner.lock().expect("JitCache lock poisoned");

        // Find which region this pointer belongs to.
        let (region_index, local_offset) = match Self::find_region(&inner, pointer) {
            Some(r) => r,
            None => return,
        };

        let global_off = Self::global_offset(region_index, local_offset as i32);

        let search = CacheEntry::new(global_off, 0, UnwindInfo::default());
        if let Ok(idx) = inner.entries.binary_search(&search) {
            let entry = inner.entries.remove(idx);
            inner.allocators[region_index].free(local_offset as i32, entry.size());
        }
    }

    /// Look up a cache entry by pointer.
    pub fn try_find(&self, pointer: *const u8) -> Option<CacheEntry> {
        let inner = self.inner.lock().expect("JitCache lock poisoned");
        let (region_index, local_offset) = Self::find_region(&inner, pointer)?;
        let global_off = Self::global_offset(region_index, local_offset as i32);
        let search = CacheEntry::new(global_off, 0, UnwindInfo::default());
        inner
            .entries
            .binary_search(&search)
            .ok()
            .map(|idx| inner.entries[idx].clone())
    }

    /// Reserve `code_size` bytes, returning the region index and the offset in it.
    ///
    /// Must not panic: the caller holds the lock, which would be poisoned.
    fn allocate_inner(
        inner: &mut CacheInner,
        code_size: usize,
    ) -> Result<(usize, i32), JitCacheError> {
        if code_size > inner.region_size {
            return Err(JitCacheError::TooLarge(code_size));
        }

        // Try the active region first.
        let offset = inner.allocators[inner.active_region].allocate(code_size as i32);
        if offset >= 0 {
            return Ok((inner.active_region, offset));
        }

        // Try other regions.
        for i in 0..inner.allocators.len() {
            if i == inner.active_region {
                continue;
            }
            let offset = inner.allocators[i].allocate(code_size as i32);
            if offset >= 0 {
                inner.active_region = i;
                return Ok((i, offset));
            }
        }

        // Allocate a new region.
        if inner.regions.len() >= MAX_REGIONS {
            return Err(JitCacheError::Full);
        }
        let new_region = CacheRegion::new(inner.region_size)?;
        let mut new_alloc = CacheMemoryAllocator::new(inner.region_size as i32);
        let offset = new_alloc.allocate(code_size as i32);
        let idx = inner.regions.len();
        inner.regions.push(new_region);
        inner.allocators.push(new_alloc);
        inner.active_region = idx;
        Ok((idx, offset))
    }

    fn find_region(inner: &CacheInner, pointer: *const u8) -> Option<(usize, usize)> {
        for (i, region) in inner.regions.iter().enumerate() {
            let base = region.ptr as usize;
            let end = base + region.size;
            let addr = pointer as usize;
            if addr >= base && addr < end {
                return Some((i, addr - base));
            }
        }
        None
    }

    const fn global_offset(region_index: usize, local_offset: i32) -> i32 {
        // For simplicity, encode region index in upper bits. Since offsets
        // fit within CACHE_SIZE (128M = 27 bits), we have room.
        // But CacheEntry::offset is i32, so we just use local offset
        // combined with region index * CACHE_SIZE.
        //
        // Note: with i32 this limits us to `MAX_REGIONS` (16) regions, which is 2GB
        // total. This matches the C# design.
        (region_index as i32) * (CACHE_SIZE as i32) + local_offset
    }

    const fn align_code_size(size: usize) -> usize {
        (size + (CODE_ALIGNMENT - 1)) & !(CODE_ALIGNMENT - 1)
    }
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::compiled_function::CompiledFunction;
    use crate::codegen::linking::RelocInfo;

    fn make_func(code: &[u8]) -> CompiledFunction {
        CompiledFunction::new(
            code.to_vec(),
            UnwindInfo::default(),
            RelocInfo::new(Vec::new()),
        )
    }

    #[test]
    fn map_returns_nonnull_pointer() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3]); // ret
        let ptr = cache.map(&func).unwrap();
        assert!(!ptr.is_null());
    }

    #[test]
    fn map_copies_code() {
        let cache = JitCache::new();
        let code = [0x48, 0x89, 0xC0, 0xC3]; // mov rax,rax; ret
        let func = make_func(&code);
        let ptr = cache.map(&func).unwrap();

        // SAFETY: we just mapped this code, the pointer is valid.
        let mapped = unsafe { std::slice::from_raw_parts(ptr, code.len()) };
        assert_eq!(mapped, &code);
    }

    #[test]
    fn map_multiple_non_overlapping() {
        let cache = JitCache::new();
        let f1 = make_func(&[0xC3]);
        let f2 = make_func(&[0x90, 0xC3]);
        let p1 = cache.map(&f1).unwrap();
        let p2 = cache.map(&f2).unwrap();
        assert_ne!(p1, p2);
        // The pointers should be at least CODE_ALIGNMENT apart.
        let diff = (p2 as usize).abs_diff(p1 as usize);
        assert!(diff >= CODE_ALIGNMENT);
    }

    #[test]
    fn unmap_and_reuse() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3; 64]);
        let p1 = cache.map(&func).unwrap();
        cache.unmap(p1);
        // After unmap the space should be reusable.
        let p2 = cache.map(&func).unwrap();
        assert_eq!(p1, p2);
    }

    #[test]
    fn try_find_mapped() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3; 8]);
        let ptr = cache.map(&func).unwrap();
        let entry = cache.try_find(ptr);
        assert!(entry.is_some());
        let e = entry.unwrap();
        assert!(e.size() >= 8);
    }

    #[test]
    fn try_find_unmapped() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3]);
        let ptr = cache.map(&func).unwrap();
        cache.unmap(ptr);
        assert!(cache.try_find(ptr).is_none());
    }

    #[test]
    fn oversized_code_is_an_error_and_leaves_the_cache_usable() {
        let cache = JitCache::with_region_size(4096).unwrap();
        let big = vec![0xC3; 4097];
        assert!(matches!(
            cache.map_bytes(&big),
            Err(JitCacheError::TooLarge(4112))
        ));
        // Exactly one region's worth still fits, in the first region.
        let ptr = cache.map_bytes(&big[..4096]).unwrap();
        assert!(cache.try_find(ptr).is_some());
        assert_eq!(cache.inner.lock().unwrap().regions.len(), 1);
    }

    #[test]
    fn failed_region_allocation_is_an_error_and_does_not_poison_the_lock() {
        let cache = JitCache::with_region_size(4096).unwrap();
        let first = cache.map_bytes(&[0xC3; 4096]).unwrap();
        // No host can provide a region this large.
        cache.inner.lock().unwrap().region_size = usize::MAX / 2;
        assert!(matches!(
            cache.map_bytes(&[0xC3]),
            Err(JitCacheError::Allocation(_))
        ));
        assert!(!cache.inner.is_poisoned());
        // The state is intact: freed space is found again.
        cache.unmap(first);
        assert_eq!(cache.map_bytes(&[0xC3; 64]).unwrap(), first);
    }

    #[test]
    fn full_cache_is_an_error_and_a_batch_keeps_what_fits() {
        let cache = JitCache::with_region_size(4096).unwrap();
        let code = [0xC3; 4096];
        let ptrs = cache.map_bytes_batch(&vec![&code[..]; MAX_REGIONS + 3]);
        assert_eq!(ptrs.len(), MAX_REGIONS);
        assert!(matches!(cache.map_bytes(&[0xC3]), Err(JitCacheError::Full)));
        // SAFETY: `ptrs` are live mappings of `code.len()` bytes.
        let last = unsafe { std::slice::from_raw_parts(ptrs[MAX_REGIONS - 1], code.len()) };
        assert_eq!(last, code);

        cache.unmap(ptrs[3]);
        assert_eq!(cache.map_bytes(&code).unwrap(), ptrs[3]);
    }

    #[test]
    fn every_region_offset_fits_an_entry() {
        let last = JitCache::global_offset(MAX_REGIONS - 1, CACHE_SIZE as i32 - 1);
        assert_eq!(last, i32::MAX);
    }
}
