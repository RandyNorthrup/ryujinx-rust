// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Device memory for buffers and images.
//!
//! `gpu_allocator` 0.27 takes block sizes in its `AllocatorCreateDesc`, but its
//! `Allocator::new` drops them and always uses `AllocationSizes::default()`: 256 MiB
//! device-local and 64 MiB host-visible blocks. On a 4 GiB card the unused parts of
//! those blocks add up to several hundred MiB. The allocator here accepts the same
//! allocation descriptions and honors the block sizes it is given.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;

use ash::vk;
use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};
use gpu_allocator::{AllocationError, MemoryLocation};

/// Address of a persistent mapping.
#[derive(Clone, Copy)]
struct MappedPtr(NonNull<c_void>);

// SAFETY: the mapping belongs to the memory block, not to a thread, and stays valid
// until the block is freed. Dereferencing the address is `unsafe` for the caller.
unsafe impl Send for MappedPtr {}
// SAFETY: as above; a shared `MappedPtr` only hands out the address.
unsafe impl Sync for MappedPtr {}

/// Memory backing one buffer or image.
///
/// Has to be given back to the allocator it came from. Dropping it instead keeps the
/// range reserved until that allocator is destroyed.
pub struct Allocation {
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    mapped: Option<MappedPtr>,
    properties: vk::MemoryPropertyFlags,
    type_index: usize,
    block_index: usize,
}

impl Allocation {
    /// The memory object to bind, together with [`Self::offset`]. Other allocations
    /// may share it.
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Byte offset of this allocation within [`Self::memory`].
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Size in bytes.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Property flags of the backing memory type.
    #[must_use]
    pub const fn memory_properties(&self) -> vk::MemoryPropertyFlags {
        self.properties
    }

    /// Address of the first byte, if the memory is host visible.
    #[must_use]
    pub fn mapped_ptr(&self) -> Option<NonNull<c_void>> {
        self.mapped.map(|MappedPtr(ptr)| ptr)
    }

    /// The mapped bytes, if the memory is host visible.
    #[must_use]
    pub fn mapped_slice(&self) -> Option<&[u8]> {
        let len = usize::try_from(self.size).ok()?;
        // SAFETY: the mapping covers `size` bytes and outlives the allocation.
        self.mapped_ptr()
            .map(|ptr| unsafe { std::slice::from_raw_parts(ptr.cast::<u8>().as_ptr(), len) })
    }

    /// The mapped bytes for writing, if the memory is host visible.
    #[must_use]
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        let len = usize::try_from(self.size).ok()?;
        // SAFETY: as in `mapped_slice`; `&mut self` rules out other slices.
        self.mapped_ptr()
            .map(|ptr| unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>().as_ptr(), len) })
    }
}

/// Best-fit allocator over the byte range `0..size`.
struct RangeAllocator {
    /// Free ranges as `offset -> size`. Adjacent ones are always merged.
    free: BTreeMap<u64, u64>,
    /// Allocated ranges as `offset -> (size, name)`.
    used: BTreeMap<u64, (u64, &'static str)>,
    /// Sum of all free ranges.
    free_bytes: u64,
}

impl RangeAllocator {
    fn new(size: u64) -> Self {
        Self {
            free: BTreeMap::from([(0, size)]),
            used: BTreeMap::new(),
            free_bytes: size,
        }
    }

    /// Reserve `size` bytes at a multiple of `align` and return their offset.
    fn allocate(&mut self, size: u64, align: u64, name: &'static str) -> Option<u64> {
        if size > self.free_bytes {
            return None;
        }
        let (start, len, offset) = self
            .free
            .iter()
            .filter_map(|(&start, &len)| {
                let offset = start.next_multiple_of(align);
                (offset + size <= start + len).then_some((start, len, offset))
            })
            .min_by_key(|&(_, len, _)| len)?;
        self.free.remove(&start);
        if offset > start {
            self.free.insert(start, offset - start);
        }
        let (end, free_end) = (offset + size, start + len);
        if end < free_end {
            self.free.insert(end, free_end - end);
        }
        self.used.insert(offset, (size, name));
        self.free_bytes -= size;
        Some(offset)
    }

    /// Give back the range at `offset`. Returns `false` if none is allocated there.
    fn free(&mut self, offset: u64) -> bool {
        let Some((size, _)) = self.used.remove(&offset) else {
            return false;
        };
        self.free_bytes += size;
        let mut start = offset;
        let mut end = offset + size;
        if let Some(next) = self.free.remove(&end) {
            end += next;
        }
        if let Some((&prev, &len)) = self.free.range(..offset).next_back() {
            if prev + len == offset {
                start = prev;
            }
        }
        self.free.insert(start, end - start);
        true
    }

    fn is_empty(&self) -> bool {
        self.used.is_empty()
    }
}

/// One `VkDeviceMemory` object.
struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    mapped: Option<MappedPtr>,
    /// Whether the block was sized for a single allocation and is freed with it.
    exclusive: bool,
    ranges: RangeAllocator,
}

/// All blocks of one memory type.
struct MemoryPool {
    properties: vk::MemoryPropertyFlags,
    heap_index: u32,
    heap_size: u64,
    /// Size of blocks shared between allocations.
    block_size: u64,
    /// Freed slots stay behind as `None`, keeping the other indices valid.
    blocks: Vec<Option<Block>>,
}

impl MemoryPool {
    /// Place an allocation into the first shared block with room for it. Filling early
    /// blocks first lets later ones run empty and be freed.
    fn suballocate(
        &mut self,
        type_index: usize,
        requirements: &vk::MemoryRequirements,
        granularity: u64,
        name: &'static str,
    ) -> Option<Allocation> {
        // An image and a buffer in the same `bufferImageGranularity` page would alias,
        // so every allocation covers whole pages.
        let align = requirements.alignment.max(granularity);
        let size = requirements.size.next_multiple_of(granularity);
        self.blocks
            .iter_mut()
            .enumerate()
            .filter_map(|(index, block)| Some((index, block.as_mut()?)))
            .filter(|(_, block)| !block.exclusive)
            .find_map(|(block_index, block)| {
                let offset = block.ranges.allocate(size, align, name)?;
                let mapped = block.mapped.and_then(|MappedPtr(base)| {
                    let delta = usize::try_from(offset).ok()?;
                    // SAFETY: `offset` lies within the mapped block.
                    let ptr = unsafe { base.cast::<u8>().add(delta) };
                    Some(MappedPtr(ptr.cast()))
                });
                Some(Allocation {
                    memory: block.memory,
                    offset,
                    size: requirements.size,
                    mapped,
                    properties: self.properties,
                    type_index,
                    block_index,
                })
            })
    }

    /// Store `block` in a free slot and return its index.
    fn insert(&mut self, block: Block) -> usize {
        if let Some(index) = self.blocks.iter().position(Option::is_none) {
            self.blocks[index] = Some(block);
            index
        } else {
            self.blocks.push(Some(block));
            self.blocks.len() - 1
        }
    }

    /// Bytes allocated from the driver.
    fn reserved_bytes(&self) -> u64 {
        self.blocks.iter().flatten().map(|block| block.size).sum()
    }

    /// Remove all blocks without allocations.
    fn take_empty_blocks(&mut self) -> impl Iterator<Item = Block> + '_ {
        self.blocks
            .iter_mut()
            .filter_map(|slot| slot.take_if(|block| block.ranges.is_empty()))
    }

    /// Remove the block at `index`, which just became empty, unless it is worth
    /// keeping. `heap_reserved` is what all pools allocated from the same heap.
    ///
    /// One empty shared block is kept, so a resource that comes and goes does not
    /// allocate device memory every time. Not on a heap that is filling up, though:
    /// images too large for a shared block need that memory more.
    fn release_block(&mut self, index: usize, heap_reserved: u64) -> Option<Block> {
        let slot = self.blocks.get(index)?.as_ref()?;
        let heap_tight = heap_reserved >= self.heap_size / 4 * 3;
        let surplus = slot.exclusive
            || heap_tight
            || self
                .blocks
                .iter()
                .flatten()
                .filter(|block| !block.exclusive && block.ranges.is_empty())
                .count()
                > 1;
        if surplus {
            self.blocks[index].take()
        } else {
            None
        }
    }
}

/// Live allocations and the memory held for them.
pub(crate) struct MemoryReport {
    /// Name and size of every live allocation.
    pub(crate) allocations: Vec<(&'static str, u64)>,
    /// Bytes in live allocations.
    pub(crate) allocated_bytes: u64,
    /// Bytes allocated from the driver.
    pub(crate) reserved_bytes: u64,
    /// Number of `VkDeviceMemory` objects.
    pub(crate) block_count: usize,
}

/// Allocates device memory, sharing blocks between small resources.
pub(crate) struct Allocator {
    device: ash::Device,
    /// One pool per memory type, in memory-type order.
    pools: Vec<MemoryPool>,
    /// The device's `bufferImageGranularity`.
    granularity: u64,
    /// Whether buffers may have their device address taken.
    device_address: bool,
}

impl Allocator {
    /// Create an allocator whose shared blocks are `host_block_size` bytes in
    /// host-visible memory types and `device_block_size` bytes in all others.
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        device_address: bool,
        device_block_size: u64,
        host_block_size: u64,
    ) -> Self {
        // SAFETY: `physical_device` belongs to `instance`.
        let (props, limits) = unsafe {
            (
                instance.get_physical_device_memory_properties(physical_device),
                instance
                    .get_physical_device_properties(physical_device)
                    .limits,
            )
        };
        let pools = props
            .memory_types_as_slice()
            .iter()
            .map(|ty| MemoryPool {
                properties: ty.property_flags,
                heap_index: ty.heap_index,
                heap_size: props.memory_heaps[ty.heap_index as usize].size,
                block_size: if ty
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                {
                    host_block_size
                } else {
                    device_block_size
                },
                blocks: Vec::new(),
            })
            .collect();
        Self {
            device: device.clone(),
            pools,
            granularity: limits.buffer_image_granularity.max(1),
            device_address,
        }
    }

    /// Allocate memory for `desc`. Dedicated allocations and those too large to share
    /// a block get a memory object of exactly their size.
    pub(crate) fn allocate(
        &mut self,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<Allocation, AllocationError> {
        let requirements = &desc.requirements;
        if requirements.size == 0 || !requirements.alignment.is_power_of_two() {
            return Err(AllocationError::InvalidAllocationCreateDesc);
        }
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let (preferred, required) = match desc.location {
            MemoryLocation::GpuOnly => (device_local, device_local),
            MemoryLocation::CpuToGpu => (host | device_local, host),
            MemoryLocation::GpuToCpu => (host | vk::MemoryPropertyFlags::HOST_CACHED, host),
            MemoryLocation::Unknown => (
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::empty(),
            ),
        };
        let type_bits = requirements.memory_type_bits;
        let type_index = self
            .find_type(type_bits, preferred)
            .or_else(|| self.find_type(type_bits, required))
            .ok_or(AllocationError::NoCompatibleMemoryTypeFound)?;
        let result = self.allocate_from(type_index, desc);
        if result.is_err() && desc.location == MemoryLocation::CpuToGpu {
            // The host-visible part of VRAM is small on many cards.
            if let Some(fallback) = self
                .find_type(type_bits, required)
                .filter(|&fallback| fallback != type_index)
            {
                return self.allocate_from(fallback, desc);
            }
        }
        result
    }

    /// First memory type allowed by `type_bits` that has all of `flags`.
    fn find_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<usize> {
        self.pools
            .iter()
            .enumerate()
            .position(|(i, pool)| (type_bits >> i) & 1 != 0 && pool.properties.contains(flags))
    }

    fn allocate_from(
        &mut self,
        type_index: usize,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<Allocation, AllocationError> {
        let requirements = &desc.requirements;
        let granularity = self.granularity;
        let pool = &mut self.pools[type_index];
        if requirements.size > pool.heap_size {
            return Err(AllocationError::OutOfMemory);
        }
        let block_size = pool.block_size;
        if desc.allocation_scheme == AllocationScheme::GpuAllocatorManaged
            && requirements.size.next_multiple_of(granularity) <= block_size / 2
        {
            if let Some(allocation) =
                pool.suballocate(type_index, requirements, granularity, desc.name)
            {
                return Ok(allocation);
            }
            let block = self.create_block(type_index, block_size, None)?;
            let pool = &mut self.pools[type_index];
            pool.insert(block);
            return pool
                .suballocate(type_index, requirements, granularity, desc.name)
                .ok_or(AllocationError::OutOfMemory);
        }

        let mut block =
            self.create_block(type_index, requirements.size, Some(desc.allocation_scheme))?;
        block.ranges.allocate(requirements.size, 1, desc.name);
        let (memory, mapped) = (block.memory, block.mapped);
        let pool = &mut self.pools[type_index];
        Ok(Allocation {
            memory,
            offset: 0,
            size: requirements.size,
            mapped,
            properties: pool.properties,
            type_index,
            block_index: pool.insert(block),
        })
    }

    /// Allocate a memory object, freeing unused blocks if there is no room for it.
    /// `exclusive` holds the allocation scheme of a block made for one resource.
    fn create_block(
        &mut self,
        type_index: usize,
        size: u64,
        exclusive: Option<AllocationScheme>,
    ) -> Result<Block, AllocationError> {
        match self.try_create_block(type_index, size, exclusive) {
            Err(AllocationError::OutOfMemory) if self.reclaim_empty_blocks() > 0 => {
                self.try_create_block(type_index, size, exclusive)
            }
            result => result,
        }
    }

    fn try_create_block(
        &self,
        type_index: usize,
        size: u64,
        exclusive: Option<AllocationScheme>,
    ) -> Result<Block, AllocationError> {
        let mut address_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated_info = match exclusive {
            Some(AllocationScheme::DedicatedBuffer(buffer)) => {
                Some(vk::MemoryDedicatedAllocateInfo::default().buffer(buffer))
            }
            Some(AllocationScheme::DedicatedImage(image)) => {
                Some(vk::MemoryDedicatedAllocateInfo::default().image(image))
            }
            Some(AllocationScheme::GpuAllocatorManaged) | None => None,
        };
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(u32::try_from(type_index).unwrap_or(0));
        if self.device_address {
            info = info.push_next(&mut address_info);
        }
        if let Some(dedicated_info) = dedicated_info.as_mut() {
            info = info.push_next(dedicated_info);
        }
        // SAFETY: valid allocate info; the memory is freed with its block.
        let memory = unsafe { self.device.allocate_memory(&info, None) }.map_err(|e| match e {
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_TOO_MANY_OBJECTS => AllocationError::OutOfMemory,
            _ => AllocationError::Internal(format!("vkAllocateMemory failed: {e:?}")),
        })?;

        let host_visible = self.pools[type_index]
            .properties
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let mapped = if host_visible {
            // SAFETY: `memory` is host visible and not mapped yet.
            let ptr = unsafe {
                self.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format!("{e:?}"))
            .and_then(|ptr| NonNull::new(ptr).ok_or_else(|| "null address".to_owned()));
            match ptr {
                Ok(ptr) => Some(MappedPtr(ptr)),
                Err(e) => {
                    // SAFETY: nothing was bound to `memory`.
                    unsafe { self.device.free_memory(memory, None) };
                    return Err(AllocationError::FailedToMap(e));
                }
            }
        } else {
            None
        };
        Ok(Block {
            memory,
            size,
            mapped,
            exclusive: exclusive.is_some(),
            ranges: RangeAllocator::new(size),
        })
    }

    /// Return `allocation` for reuse. The caller has destroyed the resource bound to it.
    #[allow(clippy::needless_pass_by_value)] // Consumed: the range may be reused at once.
    pub(crate) fn free(&mut self, allocation: Allocation) -> Result<(), AllocationError> {
        let unknown = || AllocationError::Internal("freed memory is not allocated".to_owned());
        let pool = self
            .pools
            .get_mut(allocation.type_index)
            .ok_or_else(unknown)?;
        let slot = pool
            .blocks
            .get_mut(allocation.block_index)
            .ok_or_else(unknown)?;
        let block = slot
            .as_mut()
            .filter(|block| block.memory == allocation.memory)
            .ok_or_else(unknown)?;
        if !block.ranges.free(allocation.offset) {
            return Err(unknown());
        }
        if !block.ranges.is_empty() {
            return Ok(());
        }
        let heap_index = pool.heap_index;
        let heap_reserved = self
            .pools
            .iter()
            .filter(|pool| pool.heap_index == heap_index)
            .map(MemoryPool::reserved_bytes)
            .sum();
        let pool = &mut self.pools[allocation.type_index];
        if let Some(block) = pool.release_block(allocation.block_index, heap_reserved) {
            // SAFETY: no resource is bound to the block anymore.
            unsafe { self.device.free_memory(block.memory, None) };
        }
        Ok(())
    }

    /// Free every block without allocations. Returns the number of bytes given back
    /// to the driver.
    pub(crate) fn reclaim_empty_blocks(&mut self) -> u64 {
        let mut reclaimed = 0;
        for block in self
            .pools
            .iter_mut()
            .flat_map(MemoryPool::take_empty_blocks)
        {
            // SAFETY: no resource is bound to the block.
            unsafe { self.device.free_memory(block.memory, None) };
            reclaimed += block.size;
        }
        reclaimed
    }

    /// Summarize live allocations and reserved memory.
    pub(crate) fn report(&self) -> MemoryReport {
        let blocks = || {
            self.pools
                .iter()
                .flat_map(|pool| pool.blocks.iter().flatten())
        };
        let allocations: Vec<_> = blocks()
            .flat_map(|block| block.ranges.used.values())
            .map(|&(size, name)| (name, size))
            .collect();
        MemoryReport {
            allocated_bytes: allocations.iter().map(|&(_, size)| size).sum(),
            reserved_bytes: blocks().map(|block| block.size).sum(),
            block_count: blocks().count(),
            allocations,
        }
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        let blocks = self.pools.iter_mut().flat_map(|pool| pool.blocks.drain(..));
        for block in blocks.flatten() {
            // SAFETY: the allocator is dropped before the device, once the GPU is
            // idle. Freeing memory also unmaps it.
            unsafe { self.device.free_memory(block.memory, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, MemoryPool, RangeAllocator};
    use ash::vk;

    const MIB: u64 = 1024 * 1024;

    /// A pool on a 4 GiB heap with 16 MiB shared blocks.
    fn make_pool() -> MemoryPool {
        MemoryPool {
            properties: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
            heap_size: 4096 * MIB,
            block_size: 16 * MIB,
            blocks: Vec::new(),
        }
    }

    fn make_block(size: u64, exclusive: bool) -> Block {
        Block {
            memory: vk::DeviceMemory::null(),
            size,
            mapped: None,
            exclusive,
            ranges: RangeAllocator::new(size),
        }
    }

    #[test]
    fn dedicated_blocks_are_released_at_once() {
        let mut pool = make_pool();
        let index = pool.insert(make_block(170 * MIB, true));
        assert_eq!(pool.reserved_bytes(), 170 * MIB);
        let released = pool.release_block(index, 170 * MIB);
        assert_eq!(released.map(|block| block.size), Some(170 * MIB));
        assert_eq!(pool.reserved_bytes(), 0);
        assert!(pool.release_block(index, 0).is_none(), "already gone");
    }

    #[test]
    fn one_empty_shared_block_is_kept_while_the_heap_has_room() {
        let mut pool = make_pool();
        let first = pool.insert(make_block(16 * MIB, false));
        let second = pool.insert(make_block(16 * MIB, false));
        assert!(pool.release_block(second, 32 * MIB).is_some());
        assert!(pool.release_block(first, 16 * MIB).is_none());
        assert_eq!(pool.reserved_bytes(), 16 * MIB);

        // From three quarters of the heap on, none is.
        assert!(pool.release_block(first, 3072 * MIB - 1).is_none());
        assert!(pool.release_block(first, 3072 * MIB).is_some());
        assert_eq!(pool.reserved_bytes(), 0);
    }

    #[test]
    fn reclaiming_takes_only_empty_blocks() {
        let mut pool = make_pool();
        let mut used = make_block(16 * MIB, false);
        assert!(used.ranges.allocate(4096, 1, "x").is_some());
        let used = pool.insert(used);
        pool.insert(make_block(16 * MIB, false));
        pool.insert(make_block(8 * MIB, false));

        let reclaimed: u64 = pool.take_empty_blocks().map(|block| block.size).sum();
        assert_eq!(reclaimed, 24 * MIB);
        assert_eq!(pool.reserved_bytes(), 16 * MIB);
        assert!(pool.blocks[used].is_some());
    }

    #[test]
    fn ranges_are_aligned_and_padding_stays_usable() {
        let mut ranges = RangeAllocator::new(1024);
        assert_eq!(ranges.allocate(10, 1, "a"), Some(0));
        assert_eq!(ranges.allocate(256, 256, "b"), Some(256));
        // The gap in front of `b` is the smallest range this fits.
        assert_eq!(ranges.allocate(100, 4, "c"), Some(12));
        assert_eq!(ranges.free_bytes, 1024 - 10 - 256 - 100);
    }

    #[test]
    fn freed_neighbors_merge_in_any_order() {
        for order in [[0u64, 1, 2], [2, 1, 0], [0, 2, 1], [1, 0, 2]] {
            let mut ranges = RangeAllocator::new(300);
            for i in 0..3 {
                assert_eq!(ranges.allocate(100, 1, "part"), Some(i * 100));
            }
            assert_eq!(ranges.allocate(1, 1, "full"), None);
            for i in order {
                assert!(ranges.free(i * 100));
            }
            assert!(ranges.is_empty());
            assert_eq!(ranges.allocate(300, 1, "whole"), Some(0));
        }
    }

    #[test]
    fn best_fit_keeps_large_ranges_intact() {
        let mut ranges = RangeAllocator::new(1000);
        for (size, offset) in [(100, 0), (50, 100), (500, 150)] {
            assert_eq!(ranges.allocate(size, 1, "x"), Some(offset));
        }
        assert!(ranges.free(0));
        // Free: 100 bytes at 0 and 350 bytes at 650.
        assert_eq!(ranges.allocate(80, 1, "small"), Some(0));
        assert_eq!(ranges.allocate(350, 1, "large"), Some(650));
    }

    #[test]
    fn a_range_cannot_be_freed_twice() {
        let mut ranges = RangeAllocator::new(64);
        assert_eq!(ranges.allocate(64, 1, "x"), Some(0));
        assert!(ranges.free(0));
        assert!(!ranges.free(0));
        assert_eq!(ranges.free_bytes, 64);
    }
}
