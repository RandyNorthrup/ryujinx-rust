// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Device memory for buffers and images.
//!
//! `gpu_allocator` 0.27 takes block sizes in its `AllocatorCreateDesc`, but its
//! `Allocator::new` drops them and always uses `AllocationSizes::default()`: 256 MiB
//! device-local and 64 MiB host-visible blocks. On a 4 GiB card the unused parts of
//! those blocks add up to several hundred MiB. The allocator here accepts the same
//! allocation descriptions and honors the block sizes it is given.
//!
//! A failed allocation is expensive for the caller: it waits for the GPU to go idle and
//! may then place the resource in system memory for good. The allocator therefore uses
//! smaller blocks the less memory is left, and only reports a failure once not even a
//! block of the requested size fits.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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
    /// True when this allocation spilled out of `DEVICE_LOCAL` VRAM into system memory.
    is_spilled: bool,
    /// True when this allocation is a `DEVICE_LOCAL` pure read-only sampled texture
    /// counted toward `VulkanDevice::vram_sampled_texture_bytes`.
    is_sampled_vram: bool,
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

    /// Whether this allocation spilled out of `DEVICE_LOCAL` VRAM into system memory.
    #[must_use]
    pub const fn is_spilled(&self) -> bool {
        self.is_spilled
    }

    /// Mark this allocation as spilled into system memory for live spill accounting.
    pub(crate) const fn mark_spilled(&mut self) {
        self.is_spilled = true;
    }

    /// Whether this allocation is a `DEVICE_LOCAL` pure read-only sampled texture
    /// counted toward the sampled-texture VRAM budget cap.
    #[must_use]
    pub const fn is_sampled_vram(&self) -> bool {
        self.is_sampled_vram
    }

    /// Mark this allocation as counted in `VulkanDevice::vram_sampled_texture_bytes`.
    pub const fn set_sampled_vram(&mut self) {
        self.is_sampled_vram = true;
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
    /// The same free ranges as `(size, offset)`, to find the best fit without
    /// visiting all of them.
    free_by_size: BTreeSet<(u64, u64)>,
    /// Allocated ranges as `offset -> (size, name)`.
    used: BTreeMap<u64, (u64, &'static str)>,
    /// Sum of all free ranges.
    free_bytes: u64,
}

impl RangeAllocator {
    fn new(size: u64) -> Self {
        Self {
            free: BTreeMap::from([(0, size)]),
            free_by_size: BTreeSet::from([(size, 0)]),
            used: BTreeMap::new(),
            free_bytes: size,
        }
    }

    fn insert_free(&mut self, start: u64, len: u64) {
        self.free.insert(start, len);
        self.free_by_size.insert((len, start));
    }

    fn remove_free(&mut self, start: u64, len: u64) {
        self.free.remove(&start);
        self.free_by_size.remove(&(len, start));
    }

    /// Reserve `size` bytes at a multiple of `align` and return their offset.
    fn allocate(&mut self, size: u64, align: u64, name: &'static str) -> Option<u64> {
        let (len, start, offset) =
            self.free_by_size
                .range((size, 0)..)
                .find_map(|&(len, start)| {
                    let offset = start.next_multiple_of(align);
                    (offset - start <= len - size).then_some((len, start, offset))
                })?;
        self.remove_free(start, len);
        if offset > start {
            self.insert_free(start, offset - start);
        }
        let (end, free_end) = (offset + size, start + len);
        if end < free_end {
            self.insert_free(end, free_end - end);
        }
        self.used.insert(offset, (size, name));
        self.free_bytes -= size;
        Some(offset)
    }

    /// Give back the range at `offset` and return its size, or `None` if none is
    /// allocated there.
    fn free(&mut self, offset: u64) -> Option<u64> {
        let (size, _) = self.used.remove(&offset)?;
        self.free_bytes += size;
        let mut start = offset;
        let mut end = offset + size;
        if let Some(&next) = self.free.get(&end) {
            self.remove_free(end, next);
            end += next;
        }
        if let Some((&prev, &len)) = self.free.range(..offset).next_back() {
            if prev + len == offset {
                self.remove_free(prev, len);
                start = prev;
            }
        }
        self.insert_free(start, end - start);
        Some(size)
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
    heap_index: usize,
    /// Size of blocks shared between allocations while the heap has room.
    block_size: u64,
    /// Freed slots stay behind as `None`, keeping the other indices valid.
    blocks: Vec<Option<Block>>,
    /// Indices of the `None` slots.
    vacant: Vec<usize>,
    /// Shared blocks with allocations as `(free bytes, index)`, fullest first.
    shared: BTreeSet<(u64, usize)>,
    /// An empty shared block kept for the next allocation.
    spare: Option<usize>,
}

impl MemoryPool {
    const fn new(properties: vk::MemoryPropertyFlags, heap_index: usize, block_size: u64) -> Self {
        Self {
            properties,
            heap_index,
            block_size,
            blocks: Vec::new(),
            vacant: Vec::new(),
            shared: BTreeSet::new(),
            spare: None,
        }
    }

    /// Place an allocation into the fullest shared block with room for it. Emptier ones
    /// are left alone, so they can run empty and be freed.
    fn suballocate(&mut self, size: u64, align: u64, name: &'static str) -> Option<(usize, u64)> {
        let blocks = &mut self.blocks;
        let fullest = self.shared.range((size, 0)..).copied();
        let ((old_free, index), offset) = fullest
            .chain(self.spare.map(|index| (0, index)))
            .find_map(|entry| {
                let block = blocks[entry.1].as_mut()?;
                Some((entry, block.ranges.allocate(size, align, name)?))
            })?;
        if self.spare == Some(index) {
            self.spare = None;
        } else {
            self.shared.remove(&(old_free, index));
        }
        self.list_shared(index);
        Some((index, offset))
    }

    /// List the shared block at `index` for further allocations.
    fn list_shared(&mut self, index: usize) {
        if let Some(block) = &self.blocks[index] {
            self.shared.insert((block.ranges.free_bytes, index));
        }
    }

    /// Store `block` in a vacant slot and return its index.
    fn insert(&mut self, block: Block) -> usize {
        if let Some(index) = self.vacant.pop() {
            self.blocks[index] = Some(block);
            index
        } else {
            self.blocks.push(Some(block));
            self.blocks.len() - 1
        }
    }

    /// Remove the block at `index`, which must not be listed in `shared` or `spare`.
    fn take(&mut self, index: usize) -> Option<Block> {
        let block = self.blocks[index].take()?;
        self.vacant.push(index);
        Some(block)
    }

    /// Give back the range of `allocation`. Returns whether its block is empty now and
    /// how large the range was, which can be more than the allocation asked for.
    /// An empty shared block is then neither listed in `shared` nor the `spare`.
    fn free_range(&mut self, allocation: &Allocation) -> Option<(bool, u64)> {
        let index = allocation.block_index;
        let block = self.blocks.get_mut(index)?.as_mut()?;
        let old_free = block.ranges.free_bytes;
        if block.memory != allocation.memory {
            return None;
        }
        let freed = block.ranges.free(allocation.offset)?;
        let is_empty = block.ranges.is_empty();
        if !block.exclusive {
            self.shared.remove(&(old_free, index));
            if !is_empty {
                self.list_shared(index);
            }
        }
        Some((is_empty, freed))
    }

    /// Choose what to do with the shared block at `index`, which just ran empty: the
    /// largest empty block of at most `max_spare` bytes is kept, so a resource that
    /// comes and goes does not allocate device memory every time. Returns the others.
    fn retire(&mut self, index: usize, max_spare: u64) -> Vec<Block> {
        let empty = [self.spare, Some(index)].into_iter().flatten();
        let size = |&index: &usize| self.blocks[index].as_ref().map_or(0, |block| block.size);
        let spare = empty
            .clone()
            .filter(|index| size(index) <= max_spare)
            .max_by_key(size);
        self.spare = spare;
        empty
            .filter(|&index| spare != Some(index))
            .filter_map(|index| self.take(index))
            .collect()
    }

    /// Remove the empty block kept by [`Self::retire`].
    fn take_spare(&mut self) -> Option<Block> {
        let index = self.spare.take()?;
        self.take(index)
    }
}

/// Usage of one heap by this process and how much of it the process may use.
#[derive(Clone, Copy, Default)]
pub(crate) struct HeapBudget {
    usage: u64,
    budget: u64,
}

/// One `VkMemoryHeap`.
struct Heap {
    size: u64,
    device_local: bool,
    /// Bytes this allocator holds on the heap.
    reserved: u64,
    /// The part of `reserved` that is in use. The rest is free space in shared blocks.
    allocated: u64,
    /// What the driver last reported.
    driver: Option<HeapBudget>,
    /// Smallest block that did not fit, and [`Self::headroom`] at that time.
    failed: Option<(u64, u64)>,
}

impl Heap {
    /// Bytes that can probably still be allocated. Much of the memory in use may not come
    /// from this allocator (sparse textures, swapchains, pipelines, other processes), so
    /// the driver's numbers take precedence over what is reserved here.
    fn headroom(&self) -> u64 {
        self.driver.map_or_else(
            || self.size.saturating_sub(self.reserved),
            |driver| driver.budget.saturating_sub(driver.usage),
        )
    }

    /// Whether the heap is nearly full.
    fn is_tight(&self) -> bool {
        self.driver.map_or_else(
            || self.reserved >= self.size / 4 * 3,
            |driver| self.headroom() < driver.budget / 8,
        )
    }

    /// Size of the largest block worth trying to allocate. The driver may refuse a block
    /// that should fit, and until memory is given back it will do so again.
    fn largest_block(&self) -> u64 {
        let headroom = self.headroom();
        match self.failed {
            Some((size, headroom_then)) if headroom <= headroom_then => headroom.min(size - 1),
            _ => headroom,
        }
    }
}

/// Why a memory object could not be allocated.
pub(crate) enum BlockError {
    /// The heap is full.
    OutOfMemory,
    /// The device's `maxMemoryAllocationCount` is reached.
    TooManyObjects,
    Other(AllocationError),
}

impl From<BlockError> for AllocationError {
    fn from(error: BlockError) -> Self {
        match error {
            BlockError::OutOfMemory | BlockError::TooManyObjects => Self::OutOfMemory,
            BlockError::Other(error) => error,
        }
    }
}

/// Where an [`Allocator`] gets its memory objects from.
pub(crate) trait MemorySource {
    /// Allocate `size` bytes of a memory type, and map them if they are host visible.
    /// `scheme` names the only resource that will use the memory, if there is one.
    fn allocate(
        &self,
        type_index: usize,
        size: u64,
        scheme: Option<AllocationScheme>,
    ) -> Result<(vk::DeviceMemory, Option<NonNull<c_void>>), BlockError>;

    /// Free `memory`, which no resource is bound to anymore.
    fn free(&self, memory: vk::DeviceMemory);

    /// Current usage of all heaps, or `None` if the driver cannot tell.
    fn budgets(&self) -> Option<[HeapBudget; vk::MAX_MEMORY_HEAPS]>;
}

/// Allocates memory from a Vulkan device.
pub(crate) struct VulkanMemory {
    instance: ash::Instance,
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    /// Whether buffers may have their device address taken.
    device_address: bool,
    /// Whether `VK_EXT_memory_budget` is supported.
    reports_budget: bool,
    /// Bit mask of the host-visible memory types.
    host_visible_types: u32,
}

impl MemorySource for VulkanMemory {
    fn allocate(
        &self,
        type_index: usize,
        size: u64,
        scheme: Option<AllocationScheme>,
    ) -> Result<(vk::DeviceMemory, Option<NonNull<c_void>>), BlockError> {
        let mut address_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated_info = match scheme {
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
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                BlockError::OutOfMemory
            }
            vk::Result::ERROR_TOO_MANY_OBJECTS => BlockError::TooManyObjects,
            _ => BlockError::Other(AllocationError::Internal(format!(
                "vkAllocateMemory failed: {e:?}"
            ))),
        })?;
        if (self.host_visible_types >> type_index) & 1 == 0 {
            return Ok((memory, None));
        }
        // SAFETY: `memory` is host visible and not mapped yet.
        let ptr = unsafe {
            self.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("{e:?}"))
        .and_then(|ptr| NonNull::new(ptr).ok_or_else(|| "null address".to_owned()));
        match ptr {
            Ok(ptr) => Ok((memory, Some(ptr))),
            Err(e) => {
                self.free(memory);
                Err(BlockError::Other(AllocationError::FailedToMap(e)))
            }
        }
    }

    fn free(&self, memory: vk::DeviceMemory) {
        // SAFETY: allocated by `allocate`, and the caller vouches that it is unused.
        // Freeing memory also unmaps it.
        unsafe { self.device.free_memory(memory, None) };
    }

    fn budgets(&self) -> Option<[HeapBudget; vk::MAX_MEMORY_HEAPS]> {
        if !self.reports_budget {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `physical_device` belongs to `instance` and supports the extension.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut props);
        }
        Some(std::array::from_fn(|heap| HeapBudget {
            usage: budget_props.heap_usage[heap],
            budget: budget_props.heap_budget[heap],
        }))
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

/// Shared blocks take at most this fraction of the memory left, if one step down to a
/// smaller size is enough for that.
const MAX_BLOCK_SHARE: u64 = 256;

/// Each step down to a smaller shared block divides its size by this.
const BLOCK_SHRINK: u64 = 4;

/// Shared blocks do not get smaller than this, unless only the requested size fits.
const MIN_SHARED_BLOCK: u64 = 1024 * 1024;

/// Flags to look for in a memory type for `location`: the preferred ones, and those it
/// cannot do without.
fn location_flags(location: MemoryLocation) -> (vk::MemoryPropertyFlags, vk::MemoryPropertyFlags) {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    match location {
        MemoryLocation::GpuOnly => (device_local, device_local),
        MemoryLocation::CpuToGpu => (host | device_local, host),
        MemoryLocation::GpuToCpu => (host | vk::MemoryPropertyFlags::HOST_CACHED, host),
        MemoryLocation::Unknown => (
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::empty(),
        ),
    }
}

/// Allocates device memory, sharing blocks between small resources.
pub(crate) struct Allocator<M: MemorySource = VulkanMemory> {
    source: M,
    /// One pool per memory type, in memory-type order.
    pools: Vec<MemoryPool>,
    heaps: Vec<Heap>,
    /// The device's `bufferImageGranularity`.
    granularity: u64,
    /// The device's `maxMemoryAllocationCount`.
    max_blocks: usize,
    /// Number of memory objects held.
    block_count: usize,
    /// The heap whose free bytes are published in `free_vram`.
    primary_heap: Option<usize>,
    /// [`Self::device_local_free_bytes`] of `primary_heap`, for readers without access
    /// to the allocator.
    free_vram: Arc<AtomicU64>,
}

impl Allocator {
    /// Create an allocator whose shared blocks are `host_block_size` bytes in
    /// host-visible memory types and `device_block_size` bytes in all others.
    /// `primary_heap` is the largest `DEVICE_LOCAL` heap.
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        device_address: bool,
        device_block_size: u64,
        host_block_size: u64,
        primary_heap: Option<usize>,
    ) -> Self {
        // SAFETY: `physical_device` belongs to `instance`.
        let (props, limits, extensions) = unsafe {
            (
                instance.get_physical_device_memory_properties(physical_device),
                instance
                    .get_physical_device_properties(physical_device)
                    .limits,
                instance
                    .enumerate_device_extension_properties(physical_device)
                    .unwrap_or_default(),
            )
        };
        let host_visible_types = props
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(_, ty)| {
                ty.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .fold(0, |mask, (i, _)| mask | 1 << i);
        let source = VulkanMemory {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            device_address,
            reports_budget: extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME)),
            host_visible_types,
        };
        Self::with_source(
            source,
            &props,
            &limits,
            device_block_size,
            host_block_size,
            primary_heap,
        )
    }
}

impl<M: MemorySource> Allocator<M> {
    fn with_source(
        source: M,
        props: &vk::PhysicalDeviceMemoryProperties,
        limits: &vk::PhysicalDeviceLimits,
        device_block_size: u64,
        host_block_size: u64,
        primary_heap: Option<usize>,
    ) -> Self {
        let pools = props
            .memory_types_as_slice()
            .iter()
            .map(|ty| {
                let host_visible = ty
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                MemoryPool::new(
                    ty.property_flags,
                    ty.heap_index as usize,
                    if host_visible {
                        host_block_size
                    } else {
                        device_block_size
                    },
                )
            })
            .collect();
        let heaps = props
            .memory_heaps_as_slice()
            .iter()
            .map(|heap| Heap {
                size: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                reserved: 0,
                allocated: 0,
                driver: None,
                failed: None,
            })
            .collect();
        Self {
            source,
            pools,
            heaps,
            granularity: limits.buffer_image_granularity.max(1),
            max_blocks: usize::try_from(limits.max_memory_allocation_count).unwrap_or(usize::MAX),
            block_count: 0,
            primary_heap,
            free_vram: Arc::default(),
        }
    }

    /// Allocate memory for `desc`. Dedicated allocations and those too large to share
    /// a block get a memory object of exactly their size.
    pub(crate) fn allocate(
        &mut self,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<Allocation, AllocationError> {
        let result = self.allocate_from_any(desc);
        self.publish_free_vram();
        result
    }

    /// Allocate memory for `desc` from a shared block that is already there, or return
    /// `None` if none has room or `desc` is not meant to share one. Never calls the
    /// driver, so it takes no memory from anything else.
    pub(crate) fn try_suballocate_existing(
        &mut self,
        desc: &AllocationCreateDesc<'static>,
    ) -> Option<Allocation> {
        let (type_index, _) = self.choose_type(desc).ok()?;
        let (size, align) = self.shared_range(type_index, desc)?;
        let (block_index, offset) = self.pools[type_index].suballocate(size, align, desc.name)?;
        let allocation = self.hand_out(type_index, block_index, offset, size, desc);
        self.publish_free_vram();
        allocation
    }

    /// The memory type that suits `desc` best, and the flags any other one has to have.
    fn choose_type(
        &self,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<(usize, vk::MemoryPropertyFlags), AllocationError> {
        let requirements = &desc.requirements;
        if requirements.size == 0 || !requirements.alignment.is_power_of_two() {
            return Err(AllocationError::InvalidAllocationCreateDesc);
        }
        let (preferred, required) = location_flags(desc.location);
        let type_bits = requirements.memory_type_bits;
        self.find_type(type_bits, preferred)
            .or_else(|| self.find_type(type_bits, required))
            .map(|type_index| (type_index, required))
            .ok_or(AllocationError::NoCompatibleMemoryTypeFound)
    }

    fn allocate_from_any(
        &mut self,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<Allocation, AllocationError> {
        let (mut type_index, required) = self.choose_type(desc)?;
        let type_bits = desc.requirements.memory_type_bits;
        if desc.location == MemoryLocation::CpuToGpu {
            // Host-visible VRAM is a window into the memory that textures need, and
            // uploads for them can be as large as the textures themselves.
            self.refresh_budgets();
            if self.is_tight(type_index) {
                type_index = self
                    .find_type(type_bits & self.system_memory_types(), required)
                    .unwrap_or(type_index);
            }
        }
        let result = self.allocate_from(type_index, desc);
        if result.is_ok() || !required.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return result;
        }
        // Use any memory the CPU can write before giving up. Command recording allocates
        // staging memory while holding the recorder lock, which the caller's recovery
        // from a failure would take again.
        let mut untried = type_bits & !(1 << type_index);
        while let Some(other) = self.find_type(untried, required) {
            untried &= !(1 << other);
            if let Ok(allocation) = self.allocate_from(other, desc) {
                return Ok(allocation);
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

    /// Bit mask of the memory types outside of device-local heaps.
    fn system_memory_types(&self) -> u32 {
        self.pools
            .iter()
            .enumerate()
            .filter(|(_, pool)| !self.heaps[pool.heap_index].device_local)
            .fold(0, |mask, (i, _)| mask | 1 << i)
    }

    /// Size and alignment of the range `desc` takes up in a shared block, or `None` if
    /// it gets a memory object of its own.
    fn shared_range(
        &self,
        type_index: usize,
        desc: &AllocationCreateDesc<'static>,
    ) -> Option<(u64, u64)> {
        // An image and a buffer in the same `bufferImageGranularity` page would alias,
        // so every allocation in a shared block covers whole pages.
        let align = desc.requirements.alignment.max(self.granularity);
        let size = desc.requirements.size.next_multiple_of(self.granularity);
        let shared = desc.allocation_scheme == AllocationScheme::GpuAllocatorManaged
            && size <= self.pools[type_index].block_size / 2;
        shared.then_some((size, align))
    }

    fn allocate_from(
        &mut self,
        type_index: usize,
        desc: &AllocationCreateDesc<'static>,
    ) -> Result<Allocation, AllocationError> {
        let requirements = &desc.requirements;
        let pool = &mut self.pools[type_index];
        if requirements.size > self.heaps[pool.heap_index].size {
            return Err(AllocationError::OutOfMemory);
        }
        let range = self.shared_range(type_index, desc);
        let place = range
            .and_then(|(size, align)| self.pools[type_index].suballocate(size, align, desc.name));
        let size = range.map_or(requirements.size, |(size, _)| size);
        let (block_index, offset) = if let Some(place) = place {
            place
        } else {
            let mut block = if range.is_some() {
                self.create_shared_block(type_index, size)?
            } else {
                self.create_block(type_index, size, Some(desc.allocation_scheme))?
            };
            block.ranges.allocate(size, 1, desc.name);
            let pool = &mut self.pools[type_index];
            let index = pool.insert(block);
            if range.is_some() {
                pool.list_shared(index);
            }
            (index, 0)
        };
        self.hand_out(type_index, block_index, offset, size, desc)
            .ok_or(AllocationError::OutOfMemory)
    }

    /// Describe the range of `size` bytes just reserved for `desc` to the caller, and
    /// count it as allocated.
    fn hand_out(
        &mut self,
        type_index: usize,
        block_index: usize,
        offset: u64,
        size: u64,
        desc: &AllocationCreateDesc<'static>,
    ) -> Option<Allocation> {
        let pool = &self.pools[type_index];
        let block = pool.blocks[block_index].as_ref()?;
        self.heaps[pool.heap_index].allocated += size;
        Some(Allocation {
            memory: block.memory,
            offset,
            size: desc.requirements.size,
            mapped: block.mapped.and_then(|MappedPtr(base)| {
                let delta = usize::try_from(offset).ok()?;
                // SAFETY: `offset` lies within the mapped block.
                let ptr = unsafe { base.cast::<u8>().add(delta) };
                Some(MappedPtr(ptr.cast()))
            }),
            properties: pool.properties,
            type_index,
            block_index,
            is_spilled: false,
            is_sampled_vram: false,
        })
    }

    /// Heaps limiting what can be allocated from a memory type. The host-visible part
    /// of VRAM is a heap of its own, but takes its memory from the one for all of VRAM.
    fn limiting_heaps(&self, type_index: usize) -> impl Iterator<Item = &Heap> {
        let own = &self.heaps[self.pools[type_index].heap_index];
        self.heaps
            .iter()
            .filter(|heap| heap.device_local == own.device_local && heap.size >= own.size)
    }

    fn is_tight(&self, type_index: usize) -> bool {
        self.limiting_heaps(type_index).any(Heap::is_tight)
    }

    /// Ask the driver how full the heaps are. Takes about a microsecond.
    fn refresh_budgets(&mut self) {
        if let Some(budgets) = self.source.budgets() {
            for (heap, budget) in self.heaps.iter_mut().zip(budgets) {
                heap.driver = Some(budget).filter(|budget| budget.budget > 0);
            }
        }
    }

    /// Allocate a block to be shared, with room for at least `needed` bytes. The fuller
    /// the heap, the smaller the block: less of it goes unused, it runs empty sooner,
    /// and it still fits where one of the regular size does not.
    fn create_shared_block(&mut self, type_index: usize, needed: u64) -> Result<Block, BlockError> {
        let shrink = |size: u64| {
            let smaller = size / BLOCK_SHRINK;
            if smaller < MIN_SHARED_BLOCK {
                needed
            } else {
                smaller.max(needed)
            }
        };
        self.refresh_budgets();
        let limiting = |limit: fn(&Heap) -> u64| {
            let heaps = self.limiting_heaps(type_index);
            heaps.map(limit).min().unwrap_or(u64::MAX)
        };
        let mut size = self.pools[type_index].block_size;
        if size > limiting(Heap::headroom) / MAX_BLOCK_SHARE
            && self.block_count < self.max_blocks / 2
        {
            size = shrink(size);
        }
        // Skip sizes that are bound to fail.
        let largest = limiting(Heap::largest_block);
        while size > largest && size > needed {
            size = shrink(size);
        }
        loop {
            match self.create_block(type_index, size, None) {
                Err(BlockError::OutOfMemory) if size > needed => size = shrink(size),
                result => return result,
            }
        }
    }

    /// Allocate a memory object, freeing unused blocks if there is no room for it.
    /// `scheme` holds the allocation scheme of a block made for one resource.
    fn create_block(
        &mut self,
        type_index: usize,
        size: u64,
        scheme: Option<AllocationScheme>,
    ) -> Result<Block, BlockError> {
        let heap_index = self.pools[type_index].heap_index;
        let mut result = self.source.allocate(type_index, size, scheme);
        let reclaimed = match result {
            Err(BlockError::OutOfMemory) => {
                let device_local = self.heaps[heap_index].device_local;
                self.reclaim(|heap| heap.device_local == device_local)
            }
            Err(BlockError::TooManyObjects) => self.reclaim(|_| true),
            _ => 0,
        };
        if reclaimed > 0 {
            result = self.source.allocate(type_index, size, scheme);
        }
        if matches!(result, Err(BlockError::OutOfMemory)) {
            self.refresh_budgets();
            let heap = &mut self.heaps[heap_index];
            let known_failure = heap.largest_block().saturating_add(1);
            heap.failed = Some((size.min(known_failure), heap.headroom()));
        }
        let (memory, mapped) = result?;
        self.heaps[heap_index].reserved += size;
        self.block_count += 1;
        Ok(Block {
            memory,
            size,
            mapped: mapped.map(MappedPtr),
            exclusive: scheme.is_some(),
            ranges: RangeAllocator::new(size),
        })
    }

    /// Return `allocation` for reuse. The caller has destroyed the resource bound to it.
    #[allow(clippy::needless_pass_by_value)] // Consumed: the range may be reused at once.
    pub(crate) fn free(&mut self, allocation: Allocation) -> Result<(), AllocationError> {
        let (type_index, block_index) = (allocation.type_index, allocation.block_index);
        let (is_empty, freed) = self
            .pools
            .get_mut(type_index)
            .and_then(|pool| pool.free_range(&allocation))
            .ok_or_else(|| AllocationError::Internal("freed memory is not allocated".to_owned()))?;
        self.heaps[self.pools[type_index].heap_index].allocated -= freed;
        if is_empty {
            self.release_empty_block(type_index, block_index);
        }
        self.publish_free_vram();
        Ok(())
    }

    /// Free the block at `block_index`, which just ran empty, or keep it as the spare.
    fn release_empty_block(&mut self, type_index: usize, block_index: usize) {
        let exclusive = self.pools[type_index].blocks[block_index]
            .as_ref()
            .is_some_and(|block| block.exclusive);
        if exclusive {
            if let Some(block) = self.pools[type_index].take(block_index) {
                self.release_block(type_index, &block);
            }
            return;
        }
        self.refresh_budgets();
        // Once a heap runs low, a render target needs the memory more than the next
        // small texture needs a block that is ready.
        let max_spare = if self.is_tight(type_index) {
            0
        } else {
            u64::MAX
        };
        for block in self.pools[type_index].retire(block_index, max_spare) {
            self.release_block(type_index, &block);
        }
    }

    /// Give `block` back to the driver after it was removed from its pool.
    fn release_block(&mut self, type_index: usize, block: &Block) {
        self.source.free(block.memory);
        let heap_index = self.pools[type_index].heap_index;
        self.heaps[heap_index].reserved -= block.size;
        self.block_count -= 1;
    }

    /// Free the empty blocks on the heaps `covers` accepts. Returns their size.
    fn reclaim(&mut self, covers: impl Fn(&Heap) -> bool) -> u64 {
        let mut reclaimed = 0;
        for type_index in 0..self.pools.len() {
            let pool = &mut self.pools[type_index];
            if !covers(&self.heaps[pool.heap_index]) {
                continue;
            }
            if let Some(block) = pool.take_spare() {
                self.release_block(type_index, &block);
                reclaimed += block.size;
            }
        }
        reclaimed
    }

    /// Free every block without allocations. Returns the number of bytes given back
    /// to the driver.
    pub(crate) fn reclaim_empty_blocks(&mut self) -> u64 {
        // Called once unused resources were destroyed, some with memory of their own.
        for heap in &mut self.heaps {
            heap.failed = None;
        }
        let reclaimed = self.reclaim(|_| true);
        self.publish_free_vram();
        reclaimed
    }

    /// Bytes on the `DEVICE_LOCAL` heap `primary_heap_index`, or on all of them if it is
    /// `None`, that are held but not in use: free space in shared blocks.
    pub(crate) fn device_local_free_bytes(&self, primary_heap_index: Option<usize>) -> u64 {
        self.heaps
            .iter()
            .enumerate()
            .filter(|&(index, heap)| {
                heap.device_local && primary_heap_index.is_none_or(|primary| primary == index)
            })
            .map(|(_, heap)| heap.reserved.saturating_sub(heap.allocated))
            .sum()
    }

    /// The current [`Self::device_local_free_bytes`] of the primary heap, which can be
    /// read without waiting for the allocator.
    pub(crate) fn free_vram(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.free_vram)
    }

    fn publish_free_vram(&self) {
        let free = self.device_local_free_bytes(self.primary_heap);
        self.free_vram.store(free, Ordering::Relaxed);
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
            reserved_bytes: self.heaps.iter().map(|heap| heap.reserved).sum(),
            block_count: self.block_count,
            allocations,
        }
    }
}

impl<M: MemorySource> Drop for Allocator<M> {
    fn drop(&mut self) {
        // The allocator is dropped before the device, once the GPU is idle.
        for block in self
            .pools
            .iter()
            .flat_map(|pool| pool.blocks.iter().flatten())
        {
            self.source.free(block.memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Allocation, Allocator, BLOCK_SHRINK, BlockError, HeapBudget, MemorySource, RangeAllocator,
    };
    use ash::vk::{self, Handle as _};
    use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};
    use gpu_allocator::{AllocationError, MemoryLocation};
    use std::collections::{HashMap, VecDeque};
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    const MIB: u64 = 1024 * 1024;
    const DEVICE_BLOCK: u64 = 16 * MIB;
    const HOST_BLOCK: u64 = 8 * MIB;

    // Memory types and heaps as reported for a GTX 1650.
    const SYSTEM: usize = 0;
    const VRAM: usize = 1;
    const VRAM_OTHER: usize = 2;
    const HOST: usize = 3;
    const HOST_CACHED: usize = 4;
    const BAR: usize = 5;
    const TYPE_HEAPS: [usize; 6] = [1, 0, 0, 1, 1, 2];
    const VRAM_HEAP: usize = 0;
    const HOST_HEAP: usize = 1;
    const BAR_HEAP: usize = 2;
    const ALL_TYPES: u32 = 0b11_1111;

    /// A 351,744-byte texture, the one that spilled with 14 MiB of VRAM left.
    const SMALL_TEXTURE: u64 = 351_744;

    struct DriverState {
        next_handle: u64,
        /// Memory type, size and mapped bytes of each live memory object.
        live: HashMap<u64, (usize, u64, Vec<u64>)>,
        /// VRAM in use that does not come from the allocator.
        foreign_vram: u64,
        vram_budget: u64,
        host_budget: u64,
        max_objects: usize,
        reports_budget: bool,
        /// Whether to provide real memory for mappings.
        backs_mappings: bool,
        allocate_calls: usize,
        budget_calls: usize,
    }

    impl DriverState {
        fn used(&self, heap: usize) -> u64 {
            let on_heap = |ty: usize| TYPE_HEAPS[ty] == heap;
            let blocks = self.live.values().filter(|block| on_heap(block.0));
            blocks.map(|block| block.1).sum()
        }

        /// VRAM left, which the host-visible window shares.
        fn free_vram(&self) -> u64 {
            let used = self.used(VRAM_HEAP) + self.used(BAR_HEAP) + self.foreign_vram;
            self.vram_budget.saturating_sub(used)
        }

        fn free_on(&self, heap: usize) -> u64 {
            match heap {
                VRAM_HEAP => self.free_vram(),
                BAR_HEAP => self.free_vram().min(246 * MIB - self.used(BAR_HEAP)),
                _ => self.host_budget.saturating_sub(self.used(HOST_HEAP)),
            }
        }
    }

    /// A driver that fails once a heap's budget is used up, like NVIDIA's on Linux.
    #[derive(Clone)]
    struct FakeDriver(Arc<Mutex<DriverState>>);

    impl FakeDriver {
        fn with<R>(&self, f: impl FnOnce(&mut DriverState) -> R) -> R {
            f(&mut self.0.lock().expect("driver state"))
        }

        fn vram(&self) -> u64 {
            self.with(|state| state.used(VRAM_HEAP))
        }

        /// Leave `bytes` of VRAM to the allocator.
        fn leave_vram(&self, bytes: u64) {
            self.with(|state| {
                state.foreign_vram = 0;
                state.foreign_vram = state.free_vram() - bytes;
            });
        }

        /// Number of `vkAllocateMemory` calls made by `f`.
        fn calls(&self, f: impl FnOnce()) -> usize {
            let before = self.with(|state| state.allocate_calls);
            f();
            self.with(|state| state.allocate_calls) - before
        }
    }

    impl MemorySource for FakeDriver {
        fn allocate(
            &self,
            type_index: usize,
            size: u64,
            _: Option<AllocationScheme>,
        ) -> Result<(vk::DeviceMemory, Option<NonNull<c_void>>), BlockError> {
            self.with(|state| {
                state.allocate_calls += 1;
                if state.live.len() >= state.max_objects {
                    return Err(BlockError::TooManyObjects);
                }
                if size > state.free_on(TYPE_HEAPS[type_index]) {
                    return Err(BlockError::OutOfMemory);
                }
                let host_visible = type_index >= HOST;
                let words = if host_visible && state.backs_mappings {
                    usize::try_from(size.div_ceil(8)).expect("size")
                } else {
                    0
                };
                let mut backing = vec![0u64; words];
                let mapped = host_visible.then(|| NonNull::from(backing.as_mut_slice()).cast());
                state.next_handle += 1;
                let handle = state.next_handle;
                state.live.insert(handle, (type_index, size, backing));
                Ok((vk::DeviceMemory::from_raw(handle), mapped))
            })
        }

        fn free(&self, memory: vk::DeviceMemory) {
            let known = self.with(|state| state.live.remove(&memory.as_raw()));
            assert!(known.is_some(), "freed unknown memory");
        }

        fn budgets(&self) -> Option<[HeapBudget; vk::MAX_MEMORY_HEAPS]> {
            self.with(|state| {
                state.budget_calls += 1;
                state.reports_budget.then(|| {
                    std::array::from_fn(|heap| {
                        if heap > BAR_HEAP {
                            return HeapBudget::default();
                        }
                        let foreign = if heap == VRAM_HEAP {
                            state.foreign_vram
                        } else {
                            0
                        };
                        let usage = state.used(heap) + foreign;
                        HeapBudget {
                            usage,
                            budget: usage + state.free_on(heap),
                        }
                    })
                })
            })
        }
    }

    fn make_allocator() -> (Allocator<FakeDriver>, FakeDriver) {
        use vk::MemoryPropertyFlags as Flags;
        let coherent = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        let flags = [
            Flags::empty(),
            Flags::DEVICE_LOCAL,
            Flags::DEVICE_LOCAL,
            coherent,
            coherent | Flags::HOST_CACHED,
            coherent | Flags::DEVICE_LOCAL,
        ];
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 6,
            memory_heap_count: 3,
            ..Default::default()
        };
        for (i, (flags, heap)) in flags.into_iter().zip(TYPE_HEAPS).enumerate() {
            props.memory_types[i] = vk::MemoryType {
                property_flags: flags,
                heap_index: u32::try_from(heap).expect("heap"),
            };
        }
        let heaps = [
            (4096, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (11_926, vk::MemoryHeapFlags::empty()),
            (246, vk::MemoryHeapFlags::DEVICE_LOCAL),
        ];
        for (i, (mib, flags)) in heaps.into_iter().enumerate() {
            props.memory_heaps[i] = vk::MemoryHeap {
                size: mib * MIB,
                flags,
            };
        }
        let limits = vk::PhysicalDeviceLimits {
            buffer_image_granularity: 1024,
            max_memory_allocation_count: u32::MAX,
            ..Default::default()
        };
        let driver = FakeDriver(Arc::new(Mutex::new(DriverState {
            next_handle: 0,
            live: HashMap::new(),
            foreign_vram: 0,
            vram_budget: 3206 * MIB,
            host_budget: 11_926 * MIB,
            max_objects: usize::MAX,
            reports_budget: true,
            backs_mappings: false,
            allocate_calls: 0,
            budget_calls: 0,
        })));
        let allocator = Allocator::with_source(
            driver.clone(),
            &props,
            &limits,
            DEVICE_BLOCK,
            HOST_BLOCK,
            Some(VRAM_HEAP),
        );
        (allocator, driver)
    }

    fn describe(
        size: u64,
        type_bits: u32,
        location: MemoryLocation,
        scheme: AllocationScheme,
    ) -> AllocationCreateDesc<'static> {
        AllocationCreateDesc {
            name: "test",
            requirements: vk::MemoryRequirements {
                size,
                alignment: 1024,
                memory_type_bits: type_bits,
            },
            location,
            linear: false,
            allocation_scheme: scheme,
        }
    }

    /// Allocate a texture that may share its block.
    fn texture(
        allocator: &mut Allocator<FakeDriver>,
        size: u64,
    ) -> Result<Allocation, AllocationError> {
        allocator.allocate(&describe(
            size,
            1 << SYSTEM | 1 << VRAM,
            MemoryLocation::GpuOnly,
            AllocationScheme::GpuAllocatorManaged,
        ))
    }

    /// Allocate a texture in a block that is already there.
    fn texture_in_existing_block(
        allocator: &mut Allocator<FakeDriver>,
        size: u64,
    ) -> Option<Allocation> {
        allocator.try_suballocate_existing(&describe(
            size,
            1 << SYSTEM | 1 << VRAM,
            MemoryLocation::GpuOnly,
            AllocationScheme::GpuAllocatorManaged,
        ))
    }

    /// Allocate a render target with memory of its own.
    fn dedicated(
        allocator: &mut Allocator<FakeDriver>,
        size: u64,
    ) -> Result<Allocation, AllocationError> {
        allocator.allocate(&describe(
            size,
            1 << SYSTEM | 1 << VRAM,
            MemoryLocation::GpuOnly,
            AllocationScheme::DedicatedImage(vk::Image::null()),
        ))
    }

    fn host(
        allocator: &mut Allocator<FakeDriver>,
        size: u64,
        location: MemoryLocation,
    ) -> Result<Allocation, AllocationError> {
        let scheme = AllocationScheme::GpuAllocatorManaged;
        allocator.allocate(&describe(size, ALL_TYPES, location, scheme))
    }

    /// Check the allocator's bookkeeping against its blocks and the driver.
    fn check_consistency(allocator: &Allocator<FakeDriver>, driver: &FakeDriver) {
        let mut reserved = vec![0; allocator.heaps.len()];
        let mut free = vec![0; allocator.heaps.len()];
        let mut block_count = 0;
        for pool in &allocator.pools {
            for (index, block) in pool.blocks.iter().enumerate() {
                let Some(block) = block else {
                    assert!(pool.vacant.contains(&index));
                    continue;
                };
                block_count += 1;
                reserved[pool.heap_index] += block.size;
                free[pool.heap_index] += block.ranges.free_bytes;
                let entry = (block.ranges.free_bytes, index);
                let is_empty = block.ranges.is_empty();
                assert_eq!(pool.shared.contains(&entry), !block.exclusive && !is_empty);
                assert_eq!(pool.spare == Some(index), is_empty);
            }
            assert!(pool.shared.len() + pool.vacant.len() <= pool.blocks.len());
        }
        assert_eq!(allocator.block_count, block_count);
        assert_eq!(driver.with(|state| state.live.len()), block_count);
        for (heap, reserved) in reserved.into_iter().enumerate() {
            assert_eq!(allocator.heaps[heap].reserved, reserved);
            assert_eq!(driver.with(|state| state.used(heap)), reserved);
        }
        for (heap, &free) in allocator.heaps.iter().zip(&free) {
            assert_eq!(heap.reserved - heap.allocated, free);
        }
        let primary = allocator.device_local_free_bytes(Some(VRAM_HEAP));
        assert_eq!(primary, free[VRAM_HEAP]);
        assert_eq!(allocator.free_vram.load(Ordering::Relaxed), primary);
        assert_eq!(
            allocator.device_local_free_bytes(None),
            free[VRAM_HEAP] + free[BAR_HEAP]
        );
    }

    /// Reproducible pseudorandom numbers.
    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % bound as u64).expect("in range")
        }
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
                assert_eq!(ranges.free(i * 100), Some(100));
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
        assert_eq!(ranges.free(0), Some(100));
        // Free: 100 bytes at 0 and 350 bytes at 650.
        assert_eq!(ranges.allocate(80, 1, "small"), Some(0));
        assert_eq!(ranges.allocate(350, 1, "large"), Some(650));
    }

    #[test]
    fn a_range_cannot_be_freed_twice() {
        let mut ranges = RangeAllocator::new(64);
        assert_eq!(ranges.allocate(64, 1, "x"), Some(0));
        assert_eq!(ranges.free(0), Some(64));
        assert_eq!(ranges.free(0), None);
        assert_eq!(ranges.free_bytes, 64);
    }

    #[test]
    fn random_ranges_never_overlap_and_always_merge() {
        const SIZE: u64 = 1 << 20;
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut ranges = RangeAllocator::new(SIZE);
        let mut live: Vec<(u64, u64)> = Vec::new();
        for _ in 0..4000 {
            if live.is_empty() || random.below(5) < 3 {
                let size = random.below(9000) as u64 + 1;
                let align = 1 << random.below(13);
                if let Some(offset) = ranges.allocate(size, align, "x") {
                    assert_eq!(offset % align, 0);
                    live.push((offset, size));
                }
            } else {
                let (offset, size) = live.swap_remove(random.below(live.len()));
                assert_eq!(ranges.free(offset), Some(size));
            }
            // Used and free ranges cover everything exactly once, without two free
            // ranges next to each other.
            let used = ranges.used.iter().map(|(&at, &(len, _))| (at, len, false));
            let free = ranges.free.iter().map(|(&at, &len)| (at, len, true));
            let mut all: Vec<_> = used.chain(free).collect();
            all.sort_unstable();
            let (mut end, mut was_free) = (0, false);
            for (at, len, is_free) in all {
                assert_eq!(at, end);
                assert!(!(is_free && was_free), "unmerged range at {at}");
                (end, was_free) = (at + len, is_free);
            }
            assert_eq!(end, SIZE);
            let by_size = ranges.free.iter().map(|(&at, &len)| (len, at)).collect();
            assert_eq!(ranges.free_by_size, by_size);
            assert_eq!(ranges.free_bytes, ranges.free.values().sum::<u64>());
        }
        for (offset, size) in live {
            assert_eq!(ranges.free(offset), Some(size));
        }
        assert_eq!(ranges.free.iter().next(), Some((&0, &SIZE)));
    }

    #[test]
    fn dedicated_memory_is_released_at_once() {
        let (mut allocator, driver) = make_allocator();
        let target = dedicated(&mut allocator, 170 * MIB).expect("render target");
        assert_eq!(driver.vram(), 170 * MIB);
        allocator.free(target).expect("free");
        assert_eq!(driver.vram(), 0);
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn one_empty_shared_block_is_kept() {
        let (mut allocator, driver) = make_allocator();
        // Two blocks, each filled by two textures.
        let textures: Vec<_> = (0..4)
            .map(|_| texture(&mut allocator, 2 * MIB).expect("texture"))
            .collect();
        assert_eq!(allocator.block_count, 2);
        for allocation in textures {
            allocator.free(allocation).expect("free");
            check_consistency(&allocator, &driver);
        }
        assert_eq!(allocator.block_count, 1);

        // It serves the next texture without another call into the driver.
        let calls = driver.calls(|| {
            for _ in 0..100 {
                let transient = texture(&mut allocator, 2 * MIB).expect("texture");
                allocator.free(transient).expect("free");
            }
        });
        assert_eq!(calls, 0);
        assert_eq!(
            allocator.reclaim_empty_blocks(),
            DEVICE_BLOCK / BLOCK_SHRINK
        );
        assert_eq!(driver.vram(), 0);
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn existing_blocks_are_used_without_calling_the_driver() {
        let (mut allocator, driver) = make_allocator();
        assert!(texture_in_existing_block(&mut allocator, SMALL_TEXTURE).is_none());
        let first = texture(&mut allocator, SMALL_TEXTURE).expect("texture");
        let vram = driver.vram();
        assert_eq!(vram, DEVICE_BLOCK / BLOCK_SHRINK);

        // Not even a full heap matters.
        driver.leave_vram(0);
        let budget_calls = driver.with(|state| state.budget_calls);
        let mut textures = vec![first];
        let calls = driver.calls(|| {
            while let Some(allocation) = texture_in_existing_block(&mut allocator, SMALL_TEXTURE) {
                assert_eq!(allocation.size(), SMALL_TEXTURE);
                assert_eq!(allocation.memory(), textures[0].memory());
                let flags = allocation.memory_properties();
                assert!(flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
                textures.push(allocation);
                check_consistency(&allocator, &driver);
            }
        });
        assert_eq!(calls, 0);
        assert_eq!(driver.with(|state| state.budget_calls), budget_calls);
        assert_eq!(driver.vram(), vram);
        let range = SMALL_TEXTURE.next_multiple_of(1024);
        assert_eq!(textures.len() as u64, vram / range, "filled up");

        for allocation in textures {
            allocator.free(allocation).expect("free");
        }
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn a_spare_block_counts_as_existing() {
        let (mut allocator, driver) = make_allocator();
        let transient = texture(&mut allocator, 2 * MIB).expect("texture");
        allocator.free(transient).expect("free");
        assert_eq!(allocator.block_count, 1);
        let calls = driver.calls(|| {
            let allocation = texture_in_existing_block(&mut allocator, 2 * MIB).expect("spare");
            check_consistency(&allocator, &driver);
            allocator.free(allocation).expect("free");
        });
        assert_eq!(calls, 0);
        assert_eq!(allocator.block_count, 1);
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn only_resources_that_share_blocks_go_into_existing_ones() {
        let (mut allocator, driver) = make_allocator();
        // An empty block with room for everything below.
        let large = texture(&mut allocator, DEVICE_BLOCK / 2).expect("texture");
        allocator.free(large).expect("free");
        let managed = AllocationScheme::GpuAllocatorManaged;
        let dedicated = AllocationScheme::DedicatedImage(vk::Image::null());
        let gpu = MemoryLocation::GpuOnly;
        let rejected = [
            describe(4096, 1 << VRAM, gpu, dedicated),
            describe(DEVICE_BLOCK / 2 + 1, 1 << VRAM, gpu, managed),
            describe(0, 1 << VRAM, gpu, managed),
            // No memory type to choose from, and one without blocks.
            describe(4096, 1 << SYSTEM, gpu, managed),
            describe(4096, 1 << VRAM_OTHER, gpu, managed),
        ];
        for desc in rejected {
            assert!(allocator.try_suballocate_existing(&desc).is_none());
        }
        let mut unaligned = describe(4096, 1 << VRAM, gpu, managed);
        unaligned.requirements.alignment = 3;
        assert!(allocator.try_suballocate_existing(&unaligned).is_none());

        let desc = describe(4096, 1 << VRAM, gpu, managed);
        let allocation = allocator.try_suballocate_existing(&desc).expect("room");
        allocator.free(allocation).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn free_bytes_in_shared_vram_blocks_are_published() {
        let (mut allocator, driver) = make_allocator();
        let published = allocator.free_vram();
        let free = || published.load(Ordering::Relaxed);
        assert_eq!(free(), 0);

        // Memory objects of their own have no free space.
        let target = dedicated(&mut allocator, 170 * MIB + 1).expect("render target");
        assert_eq!(free(), 0);
        // Nor does host-visible VRAM count, which is on another heap.
        let staging = host(&mut allocator, 4096, MemoryLocation::CpuToGpu).expect("staging");
        assert!(driver.with(|state| state.used(BAR_HEAP)) > 0);
        assert_eq!(free(), 0);
        assert!(allocator.device_local_free_bytes(None) > 0);

        // Ranges in shared blocks cover whole pages.
        let block = DEVICE_BLOCK / BLOCK_SHRINK;
        let small = texture(&mut allocator, 1025).expect("texture");
        assert_eq!(free(), block - 2048);
        let other = texture_in_existing_block(&mut allocator, 1024).expect("room");
        assert_eq!(free(), block - 3072);
        allocator.free(small).expect("free");
        assert_eq!(free(), block - 1024);
        allocator.free(other).expect("free");
        assert_eq!(free(), block, "kept as the spare");
        check_consistency(&allocator, &driver);

        allocator.reclaim_empty_blocks();
        assert_eq!(free(), 0);
        for allocation in [target, staging] {
            allocator.free(allocation).expect("free");
        }
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn empty_blocks_are_not_kept_when_vram_runs_low() {
        let (mut allocator, driver) = make_allocator();
        // Larger than the blocks small textures share on this card.
        let size = DEVICE_BLOCK / BLOCK_SHRINK + MIB;
        let large = texture(&mut allocator, size).expect("texture");
        // Most VRAM is used by something else, so little is reserved here. That must
        // not hide how full the heap is.
        driver.leave_vram(56 * MIB);
        allocator.free(large).expect("free");
        assert_eq!(driver.vram(), 0);

        // Not even a small one, so a render target can have all that is left without
        // anything being reclaimed first.
        let small = texture(&mut allocator, SMALL_TEXTURE).expect("texture");
        assert_eq!(driver.vram(), DEVICE_BLOCK / BLOCK_SHRINK);
        allocator.free(small).expect("free");
        assert_eq!(driver.vram(), 0);
        assert_eq!(allocator.block_count, 0);
        let rest = driver.with(|state| state.free_vram());
        let target = dedicated(&mut allocator, rest).expect("render target");
        assert_eq!(driver.vram(), rest);
        allocator.free(target).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn a_spare_block_is_released_with_the_next_one_when_vram_runs_low() {
        let (mut allocator, driver) = make_allocator();
        // Two blocks, each filled by two textures.
        let mut textures: Vec<_> = (0..4)
            .map(|_| texture(&mut allocator, 2 * MIB).expect("texture"))
            .collect();
        for allocation in textures.drain(..2) {
            allocator.free(allocation).expect("free");
        }
        assert_eq!(allocator.block_count, 2, "kept while there is room");

        driver.leave_vram(56 * MIB);
        for allocation in textures {
            allocator.free(allocation).expect("free");
        }
        assert_eq!(allocator.block_count, 0);
        assert_eq!(driver.vram(), 0);
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn heaps_without_a_budget_count_what_is_reserved() {
        let (mut allocator, driver) = make_allocator();
        driver.with(|state| {
            state.reports_budget = false;
            state.vram_budget = 4096 * MIB;
        });
        let large = DEVICE_BLOCK / BLOCK_SHRINK + MIB;
        let first = texture(&mut allocator, large).expect("texture");
        allocator.free(first).expect("free");
        assert_eq!(driver.vram(), DEVICE_BLOCK, "kept while there is room");

        let filler = dedicated(&mut allocator, 3072 * MIB).expect("filler");
        let second = texture(&mut allocator, large).expect("texture");
        allocator.free(second).expect("free");
        assert_eq!(driver.vram(), 3072 * MIB);
        allocator.free(filler).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn small_textures_fit_where_a_regular_block_does_not() {
        for reports_budget in [true, false] {
            let (mut allocator, driver) = make_allocator();
            driver.leave_vram(3 * MIB);
            driver.with(|state| state.reports_budget = reports_budget);
            let textures: Vec<_> = (0..6)
                .map(|_| texture(&mut allocator, SMALL_TEXTURE).expect("fits"))
                .collect();
            for allocation in &textures {
                let flags = allocation.memory_properties();
                assert!(flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
            }
            assert!(driver.vram() <= 3 * MIB);
            for allocation in textures {
                allocator.free(allocation).expect("free");
            }
            check_consistency(&allocator, &driver);
        }
    }

    #[test]
    fn a_full_heap_is_noticed_with_few_driver_calls() {
        let (mut allocator, driver) = make_allocator();
        driver.with(|state| state.reports_budget = false);
        driver.leave_vram(0);
        // The driver's refusals are the only hint: 16, 4 and 1 MiB, then the exact size.
        let calls = driver.calls(|| {
            assert!(texture(&mut allocator, SMALL_TEXTURE).is_err());
        });
        assert!(calls <= 4, "{calls} calls");
        let calls = driver.calls(|| {
            for _ in 0..10 {
                assert!(texture(&mut allocator, SMALL_TEXTURE).is_err());
            }
        });
        assert_eq!(calls, 10, "sizes that failed are not tried again");

        // With a budget there is nothing to find out.
        driver.with(|state| state.reports_budget = true);
        let calls = driver.calls(|| {
            assert!(texture(&mut allocator, SMALL_TEXTURE).is_err());
        });
        assert_eq!(calls, 1);

        // Regular blocks are back once there is room, whoever freed it.
        driver.leave_vram(1024 * MIB);
        let allocation = texture(&mut allocator, SMALL_TEXTURE).expect("fits again");
        assert_eq!(driver.vram(), DEVICE_BLOCK / BLOCK_SHRINK);
        allocator.free(allocation).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn running_out_of_vram_releases_empty_vram_blocks_only() {
        let (mut allocator, driver) = make_allocator();
        let scheme = AllocationScheme::GpuAllocatorManaged;
        let empty_types = [VRAM, VRAM_OTHER, HOST_CACHED, BAR];
        for ty in empty_types {
            let desc = describe(4096, 1 << ty, MemoryLocation::Unknown, scheme);
            let allocation = allocator.allocate(&desc).expect("allocation");
            allocator.free(allocation).expect("free");
        }
        let host_bytes = driver.with(|state| state.used(HOST_HEAP));
        assert!(host_bytes > 0);
        assert_eq!(allocator.block_count, empty_types.len());

        // Needs the memory of all three, including the one in the host-visible window.
        let free = driver.with(|state| state.free_vram() + state.used(BAR_HEAP));
        let size = free + driver.vram();
        let target = dedicated(&mut allocator, size).expect("render target");
        assert_eq!(driver.vram(), size);
        assert_eq!(driver.with(|state| state.used(HOST_HEAP)), host_bytes);
        allocator.free(target).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn readback_memory_falls_back_to_any_host_visible_heap() {
        let (mut allocator, driver) = make_allocator();
        driver.with(|state| state.host_budget = 0);
        let staging = host(&mut allocator, 16 * MIB, MemoryLocation::GpuToCpu);
        let staging = staging.expect("host-visible VRAM is left");
        assert!(staging.mapped_ptr().is_some());
        assert_eq!(driver.with(|state| state.used(BAR_HEAP)), 16 * MIB);
        allocator.free(staging).expect("free");

        // Only a device without any memory left reports a failure.
        driver.leave_vram(0);
        assert!(host(&mut allocator, 16 * MIB, MemoryLocation::GpuToCpu).is_err());
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn uploads_leave_scarce_vram_to_textures() {
        let (mut allocator, driver) = make_allocator();
        let mut upload = |bar_bytes: u64| {
            let staging = host(&mut allocator, 60 * MIB, MemoryLocation::CpuToGpu);
            let staging = staging.expect("staging");
            assert!(staging.mapped_ptr().is_some());
            assert_eq!(driver.with(|state| state.used(BAR_HEAP)), bar_bytes);
            allocator.free(staging).expect("free");
        };
        upload(60 * MIB);
        driver.leave_vram(100 * MIB);
        upload(0);
        // Without system memory, host-visible VRAM still has to do.
        driver.with(|state| state.host_budget = 0);
        upload(60 * MIB);
    }

    #[test]
    fn the_object_limit_is_handled_by_releasing_empty_blocks() {
        let (mut allocator, driver) = make_allocator();
        let buffer = host(&mut allocator, 4096, MemoryLocation::GpuToCpu).expect("buffer");
        allocator.free(buffer).expect("free");
        assert_eq!(allocator.block_count, 1);
        driver.with(|state| state.max_objects = 1);
        let allocation = texture(&mut allocator, 4096).expect("texture");
        assert_eq!(allocator.block_count, 1);
        assert!(dedicated(&mut allocator, MIB).is_err());
        allocator.free(allocation).expect("free");
        check_consistency(&allocator, &driver);
    }

    #[test]
    fn unknown_allocations_are_rejected() {
        let (mut allocator, driver) = make_allocator();
        let (mut other, _other_driver) = make_allocator();
        let foreign = texture(&mut other, 4096).expect("texture");
        assert!(allocator.free(foreign).is_err(), "no such block");

        let kept = texture(&mut allocator, 4096).expect("texture");
        let copy = Allocation {
            mapped: None,
            ..kept
        };
        allocator.free(kept).expect("free");
        assert!(allocator.free(copy).is_err(), "already freed");
        check_consistency(&allocator, &driver);

        for (size, alignment) in [(0, 1024), (4096, 3)] {
            let mut desc = describe(
                size,
                ALL_TYPES,
                MemoryLocation::GpuOnly,
                AllocationScheme::GpuAllocatorManaged,
            );
            desc.requirements.alignment = alignment;
            assert!(allocator.allocate(&desc).is_err());
        }
    }

    /// Replace textures for a while with 2.1 GiB of them live and 870 MiB of the 3,206
    /// MiB budget used by others, as in a game that streams textures.
    #[test]
    fn streaming_under_pressure_wastes_little_and_leaks_nothing() {
        const LIVE: u64 = 2100 * MIB;
        const SIZES: [u64; 12] = [
            5632, 22_016, 22_016, 87_552, 87_552, 351_744, 351_744, 700_416, 1_400_320, 2_798_592,
            5_594_624, 16_777_216,
        ];
        let (mut allocator, driver) = make_allocator();
        driver.with(|state| state.foreign_vram = 870 * MIB);
        let mut random = Random(0xD1B5_4A32_D192_ED03);
        let mut live: VecDeque<Allocation> = VecDeque::new();
        let (mut live_bytes, mut failures, mut most_unused) = (0, 0, 0);
        for step in 0..12_000 {
            let size = SIZES[random.below(SIZES.len())];
            while live_bytes + size > LIVE {
                // Mostly old textures, but not in order.
                let index = random.below(live.len()).min(random.below(live.len()));
                let evicted = live.remove(index).expect("in range");
                live_bytes -= evicted.size();
                allocator.free(evicted).expect("free");
            }
            let allocation = if size >= 4 * MIB {
                dedicated(&mut allocator, size)
            } else {
                texture(&mut allocator, size)
            };
            match allocation {
                Ok(allocation) => {
                    live_bytes += size;
                    live.push_back(allocation);
                }
                Err(_) => failures += 1,
            }
            most_unused = most_unused.max(driver.vram() - live_bytes);
            if step % 500 == 0 {
                check_consistency(&allocator, &driver);
            }
        }
        // 236 MiB are left for unused parts of blocks.
        assert_eq!(failures, 0, "{} MiB unused", most_unused / MIB);
        let report = allocator.report();
        assert_eq!(report.allocations.len(), live.len());
        assert_eq!(report.reserved_bytes, driver.vram());

        for allocation in live {
            allocator.free(allocation).expect("free");
        }
        check_consistency(&allocator, &driver);
        assert!(driver.vram() <= DEVICE_BLOCK / BLOCK_SHRINK, "one spare");
        allocator.reclaim_empty_blocks();
        assert_eq!(allocator.report().block_count, 0);
        assert_eq!(driver.vram(), 0);
    }

    #[test]
    fn threads_never_share_memory() {
        let (allocator, driver) = make_allocator();
        driver.with(|state| {
            state.backs_mappings = true;
            // Little enough for some allocations to fail and blocks to come and go.
            state.host_budget = 12 * MIB;
            state.vram_budget = 4 * MIB;
        });
        let allocator = Mutex::new(allocator);
        std::thread::scope(|scope| {
            for thread in 1..=6u8 {
                let allocator = &allocator;
                scope.spawn(move || {
                    let mut random = Random(u64::from(thread) * 0x9E37_79B9);
                    let mut live: VecDeque<Allocation> = VecDeque::new();
                    for round in 0..600 {
                        let size = 1 + random.below(300_000) as u64;
                        let result = host(
                            &mut allocator.lock().expect("allocator"),
                            size,
                            MemoryLocation::GpuToCpu,
                        );
                        if let Ok(mut allocation) = result {
                            allocation.mapped_slice_mut().expect("mapped").fill(thread);
                            live.push_back(allocation);
                        }
                        if live.len() > 8 || round % 7 == 0 {
                            if let Some(allocation) = live.pop_front() {
                                let bytes = allocation.mapped_slice().expect("mapped");
                                assert!(bytes.iter().all(|&byte| byte == thread));
                                let mut allocator = allocator.lock().expect("allocator");
                                allocator.free(allocation).expect("free");
                            }
                        }
                        if round % 100 == 0 {
                            allocator.lock().expect("allocator").reclaim_empty_blocks();
                        }
                    }
                    for allocation in live {
                        let mut allocator = allocator.lock().expect("allocator");
                        allocator.free(allocation).expect("free");
                    }
                });
            }
        });
        let mut allocator = allocator.into_inner().expect("allocator");
        check_consistency(&allocator, &driver);
        allocator.reclaim_empty_blocks();
        assert!(driver.with(|state| state.live.is_empty()));
    }

    #[test]
    fn dropping_the_allocator_frees_everything() {
        let (mut allocator, driver) = make_allocator();
        let _leaked = [
            texture(&mut allocator, 4096).expect("texture"),
            dedicated(&mut allocator, MIB).expect("render target"),
        ];
        let empty = host(&mut allocator, 4096, MemoryLocation::GpuToCpu).expect("buffer");
        allocator.free(empty).expect("free");
        drop(allocator);
        assert!(driver.with(|state| state.live.is_empty()));
    }
}
