// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! JIT code cache: maps compiled functions into executable memory.
//!
//! Mirrors the C# `JitCache` class. Allocates large RWX regions and uses
//! [`CacheMemoryAllocator`] for sub-allocation. Platform-specific icache
//! invalidation is handled by [`super::jit_cache_invalidation`].

use std::sync::Mutex;

use ryujinx_memory::MemoryAllocationFlags;
use ryujinx_memory::memory_block::MemoryBlock;

use super::cache_entry::CacheEntry;
use super::cache_memory_allocator::CacheMemoryAllocator;
use crate::codegen::compiled_function::CompiledFunction;

/// Default cache region size: 128 MiB.
const CACHE_SIZE: usize = 128 * 1024 * 1024;

/// Code alignment in bytes.
///
/// Cranelift aligns 128-bit constants relative to the start of the function and,
/// on hosts without AVX, reads them through legacy-SSE memory operands that fault
/// when misaligned. Regions are page-aligned and every allocation size is rounded
/// up to this value, so every function starts on a multiple of it.
const CODE_ALIGNMENT: usize = 16;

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
    fn new(size: usize) -> Self {
        let block = MemoryBlock::new(size, MemoryAllocationFlags::JIT)
            .expect("executable memory allocation failed for JIT cache region");
        let ptr = block.pointer();
        Self { block, ptr, size }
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
    #[must_use]
    pub fn new() -> Self {
        let region = CacheRegion::new(CACHE_SIZE);
        let allocator = CacheMemoryAllocator::new(CACHE_SIZE as i32);
        Self {
            inner: Mutex::new(CacheInner {
                regions: vec![region],
                allocators: vec![allocator],
                entries: Vec::new(),
                active_region: 0,
            }),
        }
    }

    /// Map a compiled function into the cache and return a pointer to it.
    ///
    /// The returned pointer is valid for execution until [`unmap`](Self::unmap)
    /// is called for the same address.
    pub fn map(&self, func: &CompiledFunction) -> *const u8 {
        self.map_with_unwind(func.code(), func.unwind_info().clone())
    }

    /// Map raw position-independent native machine code bytes into executable
    /// cache memory (used by on-disk PPTC load).
    pub fn map_bytes(&self, code: &[u8]) -> *const u8 {
        self.map_with_unwind(code, crate::codegen::unwinding::UnwindInfo::default())
    }

    /// Map a batch of raw position-independent machine code slices under a
    /// single lock acquisition (used by warm-boot PPTC loading to avoid tens of
    /// thousands of redundant mutex lock/unlock pairs).
    #[must_use]
    pub fn map_bytes_batch(&self, slices: &[&[u8]]) -> Vec<*const u8> {
        let mut inner = self.inner.lock().expect("JitCache lock poisoned");
        inner.entries.reserve(slices.len());
        let mut ptrs = Vec::with_capacity(slices.len());
        for &code in slices {
            let code_size = Self::align_code_size(code.len());
            let (region_index, offset) = Self::allocate_inner(&mut inner, code_size);
            let dst = {
                let region = &inner.regions[region_index];
                // SAFETY: `offset` was returned by the allocator within `region`
                // and `code_size >= code.len()`. We hold `inner` exclusively.
                unsafe {
                    let dst = region.ptr.add(offset as usize);
                    std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
                    #[cfg(target_arch = "aarch64")]
                    super::jit_cache_invalidation::invalidate(dst, code_size);
                    dst.cast_const()
                }
            };
            let entry = CacheEntry::new(
                Self::global_offset(region_index, offset),
                code_size as i32,
                crate::codegen::unwinding::UnwindInfo::default(),
            );
            if inner.entries.last().is_none_or(|last| *last <= entry) {
                inner.entries.push(entry);
            } else {
                let pos = inner.entries.binary_search(&entry).unwrap_or_else(|i| i);
                inner.entries.insert(pos, entry);
            }
            ptrs.push(dst);
        }
        ptrs
    }

    fn map_with_unwind(
        &self,
        code: &[u8],
        unwind_info: crate::codegen::unwinding::UnwindInfo,
    ) -> *const u8 {
        let code_size = Self::align_code_size(code.len());

        let mut inner = self.inner.lock().expect("JitCache lock poisoned");

        let (region_index, offset) = Self::allocate_inner(&mut inner, code_size);

        let region = &inner.regions[region_index];

        // SAFETY: `offset` was returned by the allocator and is within the
        // region. `code_size >= code.len()`. The region is currently writable
        // (RWX). We hold the lock so no concurrent writes to this range.
        unsafe {
            let dst = region.ptr.add(offset as usize);
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());

            // Invalidate icache on architectures that need it.
            #[cfg(target_arch = "aarch64")]
            super::jit_cache_invalidation::invalidate(dst, code_size);
        }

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

        // SAFETY: valid offset within the region.
        unsafe { inner.regions[region_index].ptr.add(offset as usize) }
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

        let search = CacheEntry::new(
            global_off,
            0,
            crate::codegen::unwinding::UnwindInfo::default(),
        );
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
        let search = CacheEntry::new(
            global_off,
            0,
            crate::codegen::unwinding::UnwindInfo::default(),
        );
        inner
            .entries
            .binary_search(&search)
            .ok()
            .map(|idx| inner.entries[idx].clone())
    }

    fn allocate_inner(inner: &mut CacheInner, code_size: usize) -> (usize, i32) {
        // Try the active region first.
        let offset = inner.allocators[inner.active_region].allocate(code_size as i32);
        if offset >= 0 {
            return (inner.active_region, offset);
        }

        // Try other regions.
        for i in 0..inner.allocators.len() {
            if i == inner.active_region {
                continue;
            }
            let offset = inner.allocators[i].allocate(code_size as i32);
            if offset >= 0 {
                inner.active_region = i;
                return (i, offset);
            }
        }

        // Allocate a new region.
        let new_region = CacheRegion::new(CACHE_SIZE);
        let mut new_alloc = CacheMemoryAllocator::new(CACHE_SIZE as i32);
        let offset = new_alloc.allocate(code_size as i32);
        assert!(offset >= 0, "Fresh region too small for code");
        let idx = inner.regions.len();
        inner.regions.push(new_region);
        inner.allocators.push(new_alloc);
        inner.active_region = idx;
        (idx, offset)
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
        // Note: with i32 this limits us to ~16 regions, which is ~2GB total.
        // This matches the C# design.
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
    use crate::codegen::unwinding::UnwindInfo;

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
        let ptr = cache.map(&func);
        assert!(!ptr.is_null());
    }

    #[test]
    fn map_copies_code() {
        let cache = JitCache::new();
        let code = [0x48, 0x89, 0xC0, 0xC3]; // mov rax,rax; ret
        let func = make_func(&code);
        let ptr = cache.map(&func);

        // SAFETY: we just mapped this code, the pointer is valid.
        let mapped = unsafe { std::slice::from_raw_parts(ptr, code.len()) };
        assert_eq!(mapped, &code);
    }

    #[test]
    fn map_multiple_non_overlapping() {
        let cache = JitCache::new();
        let f1 = make_func(&[0xC3]);
        let f2 = make_func(&[0x90, 0xC3]);
        let p1 = cache.map(&f1);
        let p2 = cache.map(&f2);
        assert_ne!(p1, p2);
        // The pointers should be at least CODE_ALIGNMENT apart.
        let diff = (p2 as usize).abs_diff(p1 as usize);
        assert!(diff >= CODE_ALIGNMENT);
    }

    #[test]
    fn unmap_and_reuse() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3; 64]);
        let p1 = cache.map(&func);
        cache.unmap(p1);
        // After unmap the space should be reusable.
        let p2 = cache.map(&func);
        assert_eq!(p1, p2);
    }

    #[test]
    fn try_find_mapped() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3; 8]);
        let ptr = cache.map(&func);
        let entry = cache.try_find(ptr);
        assert!(entry.is_some());
        let e = entry.unwrap();
        assert!(e.size() >= 8);
    }

    #[test]
    fn try_find_unmapped() {
        let cache = JitCache::new();
        let func = make_func(&[0xC3]);
        let ptr = cache.map(&func);
        cache.unmap(ptr);
        assert!(cache.try_find(ptr).is_none());
    }
}
