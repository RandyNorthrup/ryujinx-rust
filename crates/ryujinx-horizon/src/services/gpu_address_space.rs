// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GPU virtual address space manager -- the core of `/dev/nvhost-as-gpu`.
//!
//! The guest reserves GPU virtual-address regions (`AllocSpace`) and maps the
//! memory behind `nvmap` handles into them (`MapBufferEx`), building the GPU
//! page table the channel submits against. This is the allocator + mapping
//! registry core; the ioctl dispatch is a wrapper over it.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Nv.NvDrvServices.NvHostAsGpu`.

use std::collections::BTreeMap;

/// GPU page size (the small-page granularity).
pub const GPU_PAGE_SIZE: u64 = 0x1000;

/// A buffer mapping in the GPU address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMapping {
    /// The `nvmap` handle whose memory is mapped.
    pub nvmap_handle: u32,
    /// Byte offset into the handle's memory.
    pub buffer_offset: u64,
    /// Mapped size in bytes.
    pub size: u64,
}

/// Errors from address-space operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AddressSpaceError {
    /// No free region large enough is available.
    #[error("GPU address space exhausted")]
    OutOfSpace,
    /// The requested fixed address is unavailable or unaligned.
    #[error("requested GPU address is unavailable")]
    BadAddress,
    /// No mapping exists at the given address.
    #[error("no GPU mapping at address")]
    NotMapped,
}

/// A GPU virtual address space: a coalescing free-list allocator over
/// `[base, base + size)` plus a registry of buffer mappings keyed by GPU VA.
#[derive(Debug)]
pub struct GpuAddressSpace {
    base: u64,
    limit: u64,
    /// Free GPU VA spans (`start -> size`), kept non-overlapping and coalesced.
    free_regions: BTreeMap<u64, u64>,
    /// Regions allocated automatically by [`map_auto`](Self::map_auto), so
    /// [`unmap`](Self::unmap) returns their GPU VA span to the free list while
    /// explicit [`alloc_space`](Self::alloc_space) reservations stay reserved
    /// until [`free_space`](Self::free_space) is called.
    auto_allocs: BTreeMap<u64, u64>,
    mappings: BTreeMap<u64, GpuMapping>,
}

impl GpuAddressSpace {
    /// Create an address space spanning `[base, base + size)`.
    #[must_use]
    pub fn new(base: u64, size: u64) -> Self {
        let mut free_regions = BTreeMap::new();
        if size > 0 {
            free_regions.insert(base, size);
        }
        Self {
            base,
            limit: base.saturating_add(size),
            free_regions,
            auto_allocs: BTreeMap::new(),
            mappings: BTreeMap::new(),
        }
    }

    /// Reserve a `size`-byte region aligned to `align` (rounded up to a GPU
    /// page). Returns its GPU virtual address. Mirrors `AllocSpace`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::OutOfSpace`] if no aligned region fits.
    pub fn alloc_space(&mut self, size: u64, align: u64) -> Result<u64, AddressSpaceError> {
        let align = align.max(GPU_PAGE_SIZE);
        let size = align_up(size, GPU_PAGE_SIZE);
        let found = self
            .free_regions
            .iter()
            .find_map(|(&span_start, &span_size)| {
                let span_end = span_start.checked_add(span_size)?;
                let va = align_up(span_start, align);
                let end = va.checked_add(size)?;
                (end <= span_end && end <= self.limit).then_some((span_start, span_end, va, end))
            });
        let Some((span_start, span_end, va, end)) = found else {
            return Err(AddressSpaceError::OutOfSpace);
        };
        if size > 0 {
            self.free_regions.remove(&span_start);
            if va > span_start {
                self.free_regions.insert(span_start, va - span_start);
            }
            if span_end > end {
                self.free_regions.insert(end, span_end - end);
            }
        }
        Ok(va)
    }

    /// Reserve a fixed GPU VA span `[gpu_va, gpu_va + size)` from the free list.
    /// Mirrors `AllocSpace` with `AddressSpaceFlags.FixedOffset`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::BadAddress`] if `gpu_va` is unaligned/out of range or
    /// [`AddressSpaceError::OutOfSpace`] if any part of the span is already in use.
    pub fn alloc_space_fixed(&mut self, gpu_va: u64, size: u64) -> Result<u64, AddressSpaceError> {
        if gpu_va & (GPU_PAGE_SIZE - 1) != 0 {
            return Err(AddressSpaceError::BadAddress);
        }
        let size = align_up(size, GPU_PAGE_SIZE);
        let end = gpu_va
            .checked_add(size)
            .ok_or(AddressSpaceError::BadAddress)?;
        if end > self.limit {
            return Err(AddressSpaceError::OutOfSpace);
        }
        let containing = self
            .free_regions
            .iter()
            .find_map(|(&span_start, &span_size)| {
                let span_end = span_start.checked_add(span_size)?;
                (span_start <= gpu_va && end <= span_end).then_some((span_start, span_end))
            });
        let Some((span_start, span_end)) = containing else {
            return Err(AddressSpaceError::OutOfSpace);
        };
        if size > 0 {
            self.free_regions.remove(&span_start);
            if gpu_va > span_start {
                self.free_regions.insert(span_start, gpu_va - span_start);
            }
            if span_end > end {
                self.free_regions.insert(end, span_end - end);
            }
        }
        Ok(gpu_va)
    }

    /// Release a previously reserved GPU VA span `[gpu_va, gpu_va + size)` back
    /// to the free list, coalescing with adjacent free regions. Mirrors
    /// `FreeSpace`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::BadAddress`] if `gpu_va` is unaligned or out of bounds.
    pub fn free_space(&mut self, gpu_va: u64, size: u64) -> Result<(), AddressSpaceError> {
        let size = align_up(size, GPU_PAGE_SIZE);
        if size == 0 {
            return Ok(());
        }
        let end = gpu_va
            .checked_add(size)
            .ok_or(AddressSpaceError::BadAddress)?;
        if gpu_va % GPU_PAGE_SIZE != 0 || gpu_va < self.base || end > self.limit {
            return Err(AddressSpaceError::BadAddress);
        }

        let mut merged_start = gpu_va;
        let mut merged_end = end;

        // Merge with an overlapping or immediately preceding free region.
        if let Some((&prev_start, &prev_size)) = self.free_regions.range(..=gpu_va).next_back() {
            let prev_end = prev_start.saturating_add(prev_size);
            if prev_end >= merged_start {
                merged_start = prev_start;
                merged_end = merged_end.max(prev_end);
                self.free_regions.remove(&prev_start);
            }
        }

        // Merge with all overlapping or immediately following free regions.
        let following: Vec<(u64, u64)> = self
            .free_regions
            .range(merged_start..=merged_end)
            .map(|(&s, &len)| (s, len))
            .collect();
        for (s, len) in following {
            merged_end = merged_end.max(s.saturating_add(len));
            self.free_regions.remove(&s);
        }

        self.free_regions
            .insert(merged_start, merged_end - merged_start);
        Ok(())
    }

    /// Map a buffer at a caller-chosen GPU VA (e.g. into a previously reserved
    /// region). The address must be page-aligned and within bounds. Mirrors the
    /// fixed-offset form of `MapBufferEx`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::BadAddress`] if `gpu_va` is unaligned or out of range.
    pub fn map_fixed(&mut self, gpu_va: u64, mapping: GpuMapping) -> Result<(), AddressSpaceError> {
        if gpu_va % GPU_PAGE_SIZE != 0 || gpu_va < self.base || gpu_va >= self.limit {
            return Err(AddressSpaceError::BadAddress);
        }
        self.mappings.insert(gpu_va, mapping);
        Ok(())
    }

    /// Allocate space for and map a buffer in one step using default 4 KiB
    /// alignment, returning its GPU VA. Mirrors the auto-allocating form of
    /// `MapBufferEx`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::OutOfSpace`] if no region fits.
    pub fn map_auto(&mut self, mapping: GpuMapping) -> Result<u64, AddressSpaceError> {
        self.map_auto_aligned(mapping, GPU_PAGE_SIZE)
    }

    /// Allocate space for and map a buffer in one step with at least `align`
    /// byte alignment (e.g., 64 KiB or 128 KiB big-page size from
    /// `MapBufferEx`), returning its GPU VA.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::OutOfSpace`] if no aligned region fits.
    pub fn map_auto_aligned(
        &mut self,
        mapping: GpuMapping,
        align: u64,
    ) -> Result<u64, AddressSpaceError> {
        let align = align.max(GPU_PAGE_SIZE);
        let alloc_size = align_up(mapping.size, align);
        let va = self.alloc_space(alloc_size, align)?;
        self.auto_allocs.insert(va, alloc_size);
        self.mappings.insert(va, mapping);
        Ok(va)
    }

    /// Remove the mapping at `gpu_va`, returning it. Reclaims the GPU VA span
    /// if it was auto-allocated via [`map_auto`](Self::map_auto). Mirrors
    /// `UnmapBuffer`.
    ///
    /// # Errors
    ///
    /// [`AddressSpaceError::NotMapped`] if nothing is mapped there.
    pub fn unmap(&mut self, gpu_va: u64) -> Result<GpuMapping, AddressSpaceError> {
        let mapping = self
            .mappings
            .remove(&gpu_va)
            .ok_or(AddressSpaceError::NotMapped)?;
        if let Some(alloc_size) = self.auto_allocs.remove(&gpu_va) {
            let _ = self.free_space(gpu_va, alloc_size);
        }
        Ok(mapping)
    }

    /// Remove or trim every mapping overlapping `[gpu_va, gpu_va + size)`,
    /// reclaiming auto-allocated spans for fully removed entries and preserving
    /// any prefix/suffix portions outside the unmapped span.
    ///
    /// Used when coalesced `/dev/nvhost-as-gpu` `Remap` (`0x0d` / `0x14`)
    /// unmaps or overwrites span multiple separately-mapped regions or subranges
    /// of a larger mapping so no stale entries remain in the software registry.
    pub fn unmap_range(&mut self, gpu_va: u64, size: u64) -> usize {
        if size == 0 {
            return 0;
        }
        let end = gpu_va.saturating_add(size);
        let mut removed = 0usize;

        // 1. Check for a mapping starting strictly before `gpu_va` that extends
        //    into `[gpu_va, end)`.
        let prev_overlap =
            self.mappings
                .range(..gpu_va)
                .next_back()
                .and_then(|(&start, &mapping)| {
                    let map_end = start.saturating_add(mapping.size);
                    (map_end > gpu_va).then_some((start, mapping, map_end))
                });
        if let Some((start, mut mapping, map_end)) = prev_overlap {
            let prefix_len = gpu_va - start;
            mapping.size = prefix_len;
            self.mappings.insert(start, mapping);
            if map_end > end {
                let suffix_off = end - start;
                self.mappings.insert(
                    end,
                    GpuMapping {
                        nvmap_handle: mapping.nvmap_handle,
                        buffer_offset: mapping.buffer_offset.saturating_add(suffix_off),
                        size: map_end - end,
                    },
                );
            }
            if let Some(alloc_size) = self.auto_allocs.remove(&start) {
                let alloc_end = start.saturating_add(alloc_size);
                self.auto_allocs.insert(start, prefix_len);
                let free_end = end.min(alloc_end);
                if free_end > gpu_va {
                    let _ = self.free_space(gpu_va, free_end - gpu_va);
                }
                if map_end > end && alloc_end > end {
                    self.auto_allocs.insert(end, alloc_end - end);
                } else if alloc_end > free_end {
                    let _ = self.free_space(free_end, alloc_end - free_end);
                }
            }
            removed += 1;
        }

        // 2. Remove every mapping starting inside `[gpu_va, end)`, preserving
        //    any tail that extends past `end` (and keeping its `auto_allocs`
        //    span reserved so later `map_auto` calls cannot overlap it).
        if self.mappings.range(gpu_va..end).next().is_some() {
            let keys: Vec<u64> = self
                .mappings
                .range(gpu_va..end)
                .map(|(&start, _)| start)
                .collect();
            for key in keys {
                if let Some(mapping) = self.mappings.remove(&key) {
                    removed += 1;
                    let map_end = key.saturating_add(mapping.size);
                    let has_suffix = map_end > end;
                    if has_suffix {
                        let suffix_off = end - key;
                        self.mappings.insert(
                            end,
                            GpuMapping {
                                nvmap_handle: mapping.nvmap_handle,
                                buffer_offset: mapping.buffer_offset.saturating_add(suffix_off),
                                size: map_end - end,
                            },
                        );
                    }
                    if let Some(alloc_size) = self.auto_allocs.remove(&key) {
                        let alloc_end = key.saturating_add(alloc_size);
                        if has_suffix && alloc_end > end {
                            let _ = self.free_space(key, end - key);
                            self.auto_allocs.insert(end, alloc_end - end);
                        } else {
                            let _ = self.free_space(key, alloc_size);
                        }
                    }
                }
            }
        }
        removed
    }

    /// Resolve a GPU VA to its mapping (the handle + byte offset within it),
    /// accounting for an offset into a mapped region.
    #[must_use]
    pub fn translate(&self, gpu_va: u64) -> Option<(u32, u64)> {
        // The last mapping starting at or before `gpu_va`.
        let (&start, mapping) = self.mappings.range(..=gpu_va).next_back()?;
        let offset = gpu_va - start;
        if offset < mapping.size {
            Some((mapping.nvmap_handle, mapping.buffer_offset + offset))
        } else {
            None
        }
    }

    /// Number of active mappings.
    #[must_use]
    pub fn mapping_count(&self) -> usize {
        self.mappings.len()
    }
}

/// Round `value` up to a multiple of `align` (a power of two or any non-zero).
const fn align_up(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    value.div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::{AddressSpaceError, GPU_PAGE_SIZE, GpuAddressSpace, GpuMapping};

    #[test]
    fn allocates_aligned_non_overlapping_regions() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x1000_0000);
        let a = space.alloc_space(0x1500, 0x1000).expect("alloc a");
        let b = space.alloc_space(0x800, 0x1000).expect("alloc b");

        assert_eq!(a, 0x1_0000_0000);
        // `a` rounded up to 2 pages (0x2000), so `b` starts after it.
        assert_eq!(b, 0x1_0000_2000);
        assert!(b >= a + 0x1500);
    }

    #[test]
    fn map_auto_then_translate() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x10_0000);
        let mapping = GpuMapping {
            nvmap_handle: 7,
            buffer_offset: 0x200,
            size: 0x4000,
        };
        let va = space.map_auto(mapping).expect("map");
        assert_eq!(space.mapping_count(), 1);

        // Start of the region resolves to the handle's base offset.
        assert_eq!(space.translate(va), Some((7, 0x200)));
        // 0x1000 into the region adds to the buffer offset.
        assert_eq!(space.translate(va + 0x1000), Some((7, 0x200 + 0x1000)));
        // Past the end is unmapped.
        assert_eq!(space.translate(va + 0x4000), None);
    }

    #[test]
    fn map_fixed_requires_aligned_in_range_address() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x10_0000);
        let mapping = GpuMapping {
            nvmap_handle: 1,
            buffer_offset: 0,
            size: 0x1000,
        };

        assert_eq!(
            space.map_fixed(0x1_0000_0123, mapping),
            Err(AddressSpaceError::BadAddress)
        );
        assert!(space.map_fixed(0x1_0000_5000, mapping).is_ok());
        assert_eq!(space.translate(0x1_0000_5000), Some((1, 0)));
    }

    #[test]
    fn unmap_removes_the_mapping() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x10_0000);
        let va = space
            .map_auto(GpuMapping {
                nvmap_handle: 3,
                buffer_offset: 0,
                size: GPU_PAGE_SIZE,
            })
            .unwrap();
        assert!(space.unmap(va).is_ok());
        assert_eq!(space.mapping_count(), 0);
        assert_eq!(space.unmap(va), Err(AddressSpaceError::NotMapped));
    }

    #[test]
    fn free_space_and_unmap_reclaim_and_coalesce_va_regions() {
        // Tight 4-page address space: allocating and freeing must reuse VA space.
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 4 * GPU_PAGE_SIZE);
        let a = space.alloc_space(2 * GPU_PAGE_SIZE, GPU_PAGE_SIZE).unwrap();
        let b = space.alloc_space(2 * GPU_PAGE_SIZE, GPU_PAGE_SIZE).unwrap();
        assert_eq!(
            space.alloc_space(GPU_PAGE_SIZE, GPU_PAGE_SIZE),
            Err(AddressSpaceError::OutOfSpace)
        );

        // Free both adjacent halves; they coalesce into a single 4-page span.
        space.free_space(a, 2 * GPU_PAGE_SIZE).unwrap();
        space.free_space(b, 2 * GPU_PAGE_SIZE).unwrap();
        let full = space.alloc_space(4 * GPU_PAGE_SIZE, GPU_PAGE_SIZE).unwrap();
        assert_eq!(full, 0x1_0000_0000);
        space.free_space(full, 4 * GPU_PAGE_SIZE).unwrap();

        // Repeated map_auto + unmap cycles never exhaust the 4-page space.
        for i in 0..16u32 {
            let va = space
                .map_auto(GpuMapping {
                    nvmap_handle: i,
                    buffer_offset: 0,
                    size: 4 * GPU_PAGE_SIZE,
                })
                .expect("map_auto reuses reclaimed VA");
            assert_eq!(va, 0x1_0000_0000);
            space.unmap(va).unwrap();
        }
    }

    #[test]
    fn map_auto_aligned_respects_big_page_alignment() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x100_0000);
        // First map a single 4 KiB page, leaving free space starting at 0x1_0000_1000.
        let small = space
            .map_auto(GpuMapping {
                nvmap_handle: 1,
                buffer_offset: 0,
                size: 0x1000,
            })
            .expect("small map");
        assert_eq!(small, 0x1_0000_0000);

        // Next map a 64 KiB big-page buffer (like deko3d): must align to 0x10000!
        let big64 = space
            .map_auto_aligned(
                GpuMapping {
                    nvmap_handle: 2,
                    buffer_offset: 0,
                    size: 0x87_0000,
                },
                0x10000,
            )
            .expect("64 KiB aligned map");
        assert_eq!(big64 % 0x10000, 0);
        assert!(big64 >= 0x1_0001_0000);

        // Next map a 128 KiB big-page buffer: must align to 0x20000!
        let big128 = space
            .map_auto_aligned(
                GpuMapping {
                    nvmap_handle: 3,
                    buffer_offset: 0,
                    size: 0x20_0000,
                },
                0x20000,
            )
            .expect("128 KiB aligned map");
        assert_eq!(big128 % 0x20000, 0);
    }

    #[test]
    fn unmap_range_splitting_auto_alloc_preserves_live_suffix_from_reuse() {
        let mut space = GpuAddressSpace::new(0x1_0000_0000, 0x10_0000);
        // Auto-map 4 pages at `[0x1_0000_0000, 0x1_0000_4000)`.
        let base = space
            .map_auto(GpuMapping {
                nvmap_handle: 7,
                buffer_offset: 0,
                size: 0x4000,
            })
            .expect("auto map");
        assert_eq!(base, 0x1_0000_0000);

        // Punch the middle page `[+0x1000, +0x2000)`: prefix `[0, 0x1000)` and
        // suffix `[0x2000, 0x4000)` must remain mapped and protected from reuse.
        assert_eq!(space.unmap_range(base + 0x1000, 0x1000), 1);
        assert_eq!(space.translate(base), Some((7, 0)));
        assert_eq!(space.translate(base + 0x1000), None);
        assert_eq!(space.translate(base + 0x2000), Some((7, 0x2000)));

        // Re-allocating 0x2000 must NOT overlap the live suffix at `[+0x2000, +0x4000)`.
        let next = space
            .map_auto(GpuMapping {
                nvmap_handle: 8,
                buffer_offset: 0,
                size: 0x2000,
            })
            .expect("second auto map");
        assert!(
            next >= base + 0x4000,
            "new auto allocation {next:#x} overlapped surviving suffix"
        );

        // Unmapping the prefix of the surviving suffix (`[+0x2000, +0x3000)`)
        // must also keep `[+0x3000, +0x4000)` reserved against reuse.
        assert_eq!(space.unmap_range(base + 0x2000, 0x1000), 1);
        assert_eq!(space.translate(base + 0x2000), None);
        assert_eq!(space.translate(base + 0x3000), Some((7, 0x3000)));
        let reused = space
            .map_auto(GpuMapping {
                nvmap_handle: 9,
                buffer_offset: 0,
                size: 0x2000,
            })
            .expect("third auto map");
        assert!(
            reused + 0x2000 <= base + 0x3000 || reused >= base + 0x4000,
            "third auto allocation {reused:#x} overlapped surviving tail"
        );
    }
}
