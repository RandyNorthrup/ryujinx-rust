// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The memory of sparse images.
//!
//! Blocks get memory when something is uploaded to them. They lose it again once the
//! guest has unmapped everything in them and the GPU is done with the work that could
//! still read it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;

use crate::VulkanError;
use crate::device::VulkanDevice;

/// `(layer, level, x, y, width, height)` in texels.
pub type SparseRegion = (u32, u32, u32, u32, u32, u32);

/// A part of a slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseChunk {
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
}

/// A single raw `VkDeviceMemory` allocation carved into chunks.
struct SparseSlab {
    memory: vk::DeviceMemory,
    size: u64,
    /// Free `(offset, size)` ranges by offset. There is always something between two.
    free: Vec<(u64, u64)>,
    /// What the sparse timeline has to reach before nothing is bound to the free ranges.
    unbound_at: u64,
}

impl SparseSlab {
    fn is_empty(&self) -> bool {
        self.free == [(0, self.size)]
    }

    /// Takes the first `size` free bytes.
    fn take(&mut self, size: u64) -> Option<SparseChunk> {
        let idx = self.free.iter().position(|&(_, free)| free >= size)?;
        let (offset, free) = self.free[idx];
        if free == size {
            self.free.remove(idx);
        } else {
            self.free[idx] = (offset + size, free - size);
        }
        Some(SparseChunk {
            memory: self.memory,
            offset,
            size,
        })
    }

    fn give_back(&mut self, chunk: SparseChunk) {
        let SparseChunk {
            mut offset,
            mut size,
            ..
        } = chunk;
        let mut idx = self.free.partition_point(|&(start, _)| start < offset);
        if let Some(&(_, next)) = self.free.get(idx).filter(|next| next.0 == offset + size) {
            size += next;
            self.free.remove(idx);
        }
        if idx > 0 && self.free[idx - 1].0 + self.free[idx - 1].1 == offset {
            idx -= 1;
            offset = self.free[idx].0;
            size += self.free[idx].1;
            self.free.remove(idx);
        }
        self.free.insert(idx, (offset, size));
    }
}

/// The slabs of an image.
#[derive(Default)]
struct SparseSlabs(Vec<SparseSlab>);

impl SparseSlabs {
    /// Returns `size` bytes, which have to be a multiple of `align`. Takes them from a
    /// new slab made with `allocate` if there is no room left.
    fn alloc(
        &mut self,
        size: u64,
        align: u64,
        low_vram: bool,
        allocate: impl FnOnce(u64) -> Result<vk::DeviceMemory, VulkanError>,
    ) -> Result<SparseChunk, VulkanError> {
        // Filling up the first ones leaves the others empty, so that they can be freed.
        if let Some(chunk) = self.0.iter_mut().find_map(|slab| slab.take(size)) {
            return Ok(chunk);
        }
        // Grow slabs from 4 MiB -> 8 MiB -> 16 MiB (capped at 8 MiB on <= 6 GiB
        // GPUs to limit sparse slack) so small sparse textures use minimal VRAM
        // while large virtual textures stay well under `maxMemoryAllocationCount`.
        let target_slab: u64 = match self.0.len() {
            0 => 4 * 1024 * 1024,
            1 => 8 * 1024 * 1024,
            _ if low_vram => 8 * 1024 * 1024,
            _ => 16 * 1024 * 1024,
        };
        let slab_size = size.max(target_slab).next_multiple_of(align);
        let memory = allocate(slab_size)?;
        self.0.push(SparseSlab {
            memory,
            size: slab_size,
            free: if size < slab_size {
                vec![(size, slab_size - size)]
            } else {
                Vec::new()
            },
            unbound_at: 0,
        });
        Ok(SparseChunk {
            memory,
            offset: 0,
            size,
        })
    }

    /// Gives back `chunk`, which nothing is bound to once the sparse timeline is at
    /// `unbound_at`.
    fn free(&mut self, chunk: SparseChunk, unbound_at: u64) {
        let slab = self.0.iter_mut().find(|slab| slab.memory == chunk.memory);
        if let Some(slab) = slab {
            slab.give_back(chunk);
            slab.unbound_at = slab.unbound_at.max(unbound_at);
        }
    }

    /// Takes the memory of the empty slabs that `is_reached` says nothing is bound to.
    fn take_empty(&mut self, is_reached: impl Fn(u64) -> bool) -> Vec<vk::DeviceMemory> {
        let mut memory = Vec::new();
        self.0.retain(|slab| {
            let is_kept = !slab.is_empty() || !is_reached(slab.unbound_at);
            if !is_kept {
                memory.push(slab.memory);
            }
            is_kept
        });
        memory
    }

    fn has_empty(&self) -> bool {
        self.0.iter().any(SparseSlab::is_empty)
    }

    /// Bytes of all slabs, in use or not.
    fn size(&self) -> u64 {
        self.0.iter().map(|slab| slab.size).sum()
    }
}

/// What memory is bound to as a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SparseBlock {
    /// Column `x` and row `y` in the blocks of a layer and level.
    Tile {
        layer: u32,
        level: u32,
        x: u32,
        y: u32,
    },
    /// The small levels of a layer, or of all layers if they share them (then it is 0).
    MipTail { layer: u32 },
}

/// How the blocks of a sparse image are laid out.
#[derive(Clone, Copy)]
pub struct SparseLayout {
    pub aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub block_alignment: u64,
    pub granularity: vk::Extent3D,
    pub mip_tail_first_lod: u32,
    pub mip_tail_size: u64,
    pub mip_tail_offset: u64,
    pub mip_tail_stride: u64,
    pub single_mip_tail: bool,
}

impl SparseLayout {
    /// Calls `f` with every block that has a part in `region`.
    fn for_each_block(&self, region: SparseRegion, mut f: impl FnMut(SparseBlock)) {
        let (layer, level, x, y, width, height) = region;
        if layer >= self.layers || width == 0 || height == 0 {
            return;
        }
        if level >= self.mip_tail_first_lod {
            if self.mip_tail_size > 0 {
                let layer = if self.single_mip_tail { 0 } else { layer };
                f(SparseBlock::MipTail { layer });
            }
            return;
        }
        let gx = self.granularity.width.max(1);
        let gy = self.granularity.height.max(1);
        let mip_w = (self.width >> level).max(1);
        let mip_h = (self.height >> level).max(1);
        for by in y / gy..y.saturating_add(height).min(mip_h).div_ceil(gy) {
            for bx in x / gx..x.saturating_add(width).min(mip_w).div_ceil(gx) {
                f(SparseBlock::Tile {
                    layer,
                    level,
                    x: bx,
                    y: by,
                });
            }
        }
    }

    /// Bytes of memory that `block` takes.
    const fn block_size(&self, block: SparseBlock) -> u64 {
        match block {
            SparseBlock::Tile { .. } => self.block_alignment,
            SparseBlock::MipTail { .. } => self.mip_tail_size,
        }
    }
}

/// Binds for a `vkQueueBindSparse`.
#[derive(Default)]
struct SparseBinds {
    image: Vec<vk::SparseImageMemoryBind>,
    opaque: Vec<vk::SparseMemoryBind>,
}

impl SparseBinds {
    /// Has `block` bound to `memory` at `offset`, or unbound if it is null.
    fn push(
        &mut self,
        layout: &SparseLayout,
        block: SparseBlock,
        memory: vk::DeviceMemory,
        offset: u64,
    ) {
        match block {
            SparseBlock::MipTail { layer } => {
                let stride = u64::from(layer).saturating_mul(layout.mip_tail_stride);
                self.opaque.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(layout.mip_tail_offset.saturating_add(stride))
                        .size(layout.mip_tail_size)
                        .memory(memory)
                        .memory_offset(offset),
                );
            }
            SparseBlock::Tile { layer, level, x, y } => {
                let gx = layout.granularity.width.max(1);
                let gy = layout.granularity.height.max(1);
                let mip_w = (layout.width >> level).max(1);
                let mip_h = (layout.height >> level).max(1);
                let ox = x.saturating_mul(gx);
                let oy = y.saturating_mul(gy);
                self.image.push(
                    vk::SparseImageMemoryBind::default()
                        .subresource(
                            vk::ImageSubresource::default()
                                .aspect_mask(layout.aspect)
                                .mip_level(level)
                                .array_layer(layer),
                        )
                        .offset(vk::Offset3D {
                            x: i32::try_from(ox).unwrap_or(i32::MAX),
                            y: i32::try_from(oy).unwrap_or(i32::MAX),
                            z: 0,
                        })
                        .extent(vk::Extent3D {
                            width: gx.min(mip_w.saturating_sub(ox)).max(1),
                            height: gy.min(mip_h.saturating_sub(oy)).max(1),
                            depth: 1,
                        })
                        .memory(memory)
                        .memory_offset(offset),
                );
            }
        }
    }
}

/// Memory that is bound to a block.
struct SparseBinding {
    chunk: SparseChunk,
    /// How many of the uploaded regions have a part in the block. Without any, it was
    /// bound for something else, and keeps its memory.
    regions: u32,
}

/// On-demand physical memory allocator & page-binding tracker for a Vulkan
/// `SPARSE_BINDING | SPARSE_RESIDENCY` 2D / 2D-array image.
pub struct SparseImageState {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    layout: SparseLayout,
    mem_type_index: u32,
    fallback_mem_type_index: Option<u32>,
    slabs: SparseSlabs,
    bindings: HashMap<SparseBlock, SparseBinding>,
    /// Uploaded regions that are still mapped by the guest.
    regions: HashSet<SparseRegion>,
    /// Blocks to unbind, with the submission that may be the last one to need them.
    unused: HashMap<SparseBlock, u64>,
    /// What the sparse timeline is at once everything is bound or unbound.
    last_bind: u64,
    /// Whether the image was passed to [`VulkanDevice::queue_sparse_release`].
    is_queued: bool,
}

/// What is left of a [`SparseImageState`] once its image is not used anymore.
pub struct RetiredSparseMemory {
    pub slabs: Vec<vk::DeviceMemory>,
    pub bytes: u64,
    /// What the sparse timeline has to reach before the image can be destroyed.
    pub last_bind: u64,
}

impl SparseImageState {
    pub fn new(
        device: Arc<VulkanDevice>,
        image: vk::Image,
        layout: SparseLayout,
        mem_type_index: u32,
        fallback_mem_type_index: Option<u32>,
    ) -> Self {
        Self {
            device,
            image,
            layout,
            mem_type_index,
            fallback_mem_type_index,
            slabs: SparseSlabs::default(),
            bindings: HashMap::new(),
            regions: HashSet::new(),
            unused: HashMap::new(),
            last_bind: 0,
            is_queued: false,
        }
    }

    fn alloc_chunk(&mut self, size: u64) -> Result<SparseChunk, VulkanError> {
        let align = self.layout.block_alignment.max(65_536);
        let low_vram = self.device.is_low_vram_device();
        let aligned = size.max(1).next_multiple_of(align);
        self.slabs.alloc(aligned, align, low_vram, |slab_size| {
            self.device.allocate_sparse_memory_resilient(
                slab_size,
                self.mem_type_index,
                self.fallback_mem_type_index,
            )
        })
    }

    /// Binds `count` mip tails of the metadata that the driver keeps for the image, which
    /// stay bound as long as it exists. Nothing changes if that fails.
    pub fn bind_metadata(
        &mut self,
        count: u32,
        size: u64,
        offset: u64,
        stride: u64,
    ) -> Result<(), VulkanError> {
        let mut chunks = Vec::with_capacity(count as usize);
        let mut binds = Vec::with_capacity(count as usize);
        let mut bound = Ok(());
        for layer in 0..count {
            let chunk = match self.alloc_chunk(size) {
                Ok(chunk) => chunk,
                Err(err) => {
                    bound = Err(err);
                    break;
                }
            };
            chunks.push(chunk);
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(offset.saturating_add(u64::from(layer).saturating_mul(stride)))
                    .size(size)
                    .memory(chunk.memory)
                    .memory_offset(chunk.offset)
                    .flags(vk::SparseMemoryBindFlags::METADATA),
            );
        }
        let bound = bound.and_then(|()| {
            self.device
                .bind_sparse_image_memory(self.image, &[], &binds)
        });
        match bound {
            Ok(value) => {
                self.last_bind = value;
                Ok(())
            }
            Err(err) => {
                self.take_back(chunks);
                Err(err)
            }
        }
    }

    /// Gives back `chunks` after a bind that failed.
    fn take_back(&mut self, chunks: Vec<SparseChunk>) {
        for chunk in chunks {
            self.slabs.free(chunk, 0);
        }
        self.free_empty_slabs();
    }

    /// Ensures every sparse block and mip-tail touched by `regions` has resident
    /// device-local backing memory, submitting at most one batched `vkQueueBindSparse`.
    /// Nothing changes if that fails.
    pub fn ensure_regions_bound(&mut self, regions: &[SparseRegion]) -> Result<(), VulkanError> {
        let layout = self.layout;
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        for &region in regions {
            layout.for_each_block(region, |block| {
                if !self.bindings.contains_key(&block) && seen.insert(block) {
                    missing.push(block);
                }
            });
        }
        if !missing.is_empty() {
            self.bind_blocks(&missing)?;
        }
        // The data must not get lost with the memory.
        if !self.unused.is_empty() {
            for &region in regions {
                layout.for_each_block(region, |block| {
                    self.unused.remove(&block);
                });
            }
        }
        Ok(())
    }

    fn bind_blocks(&mut self, blocks: &[SparseBlock]) -> Result<(), VulkanError> {
        let layout = self.layout;
        let mut chunks = Vec::with_capacity(blocks.len());
        let mut binds = SparseBinds::default();
        let mut bound = Ok(());
        for &block in blocks {
            match self.alloc_chunk(layout.block_size(block)) {
                Ok(chunk) => {
                    binds.push(&layout, block, chunk.memory, chunk.offset);
                    chunks.push(chunk);
                }
                Err(err) => {
                    bound = Err(err);
                    break;
                }
            }
        }
        let bound = bound.and_then(|()| {
            self.device
                .bind_sparse_image_memory(self.image, &binds.image, &binds.opaque)
        });
        match bound {
            Ok(value) => {
                self.last_bind = value;
                let bindings = chunks
                    .into_iter()
                    .map(|chunk| SparseBinding { chunk, regions: 0 });
                self.bindings.extend(blocks.iter().copied().zip(bindings));
                Ok(())
            }
            Err(err) => {
                self.take_back(chunks);
                Err(err)
            }
        }
    }

    /// Like [`Self::ensure_regions_bound`], for regions that keep their memory until they
    /// are passed to [`Self::unmap_regions`].
    pub fn map_regions(&mut self, regions: &[SparseRegion]) -> Result<(), VulkanError> {
        self.ensure_regions_bound(regions)?;
        let layout = self.layout;
        for &region in regions {
            if self.regions.insert(region) {
                layout.for_each_block(region, |block| {
                    if let Some(binding) = self.bindings.get_mut(&block) {
                        binding.regions += 1;
                    }
                });
            }
        }
        Ok(())
    }

    /// Has the blocks that only `regions` needed unbound after the submission that is
    /// recorded now. Returns whether the image has to be passed to
    /// [`VulkanDevice::queue_sparse_release`].
    pub fn unmap_regions(&mut self, regions: &[SparseRegion]) -> bool {
        let layout = self.layout;
        let submission = self.device.current_submission_id_fast();
        for region in regions {
            if !self.regions.remove(region) {
                continue;
            }
            layout.for_each_block(*region, |block| {
                if let Some(binding) = self.bindings.get_mut(&block) {
                    binding.regions = binding.regions.saturating_sub(1);
                    if binding.regions == 0 {
                        self.unused.insert(block, submission);
                    }
                }
            });
        }
        self.needs_release() && !std::mem::replace(&mut self.is_queued, true)
    }

    fn needs_release(&self) -> bool {
        !self.unused.is_empty() || self.slabs.has_empty()
    }

    /// Unbinds the unused blocks that no unfinished submission needs, and frees the slabs
    /// that became empty by earlier calls. Returns whether there is more to do later.
    pub fn release_unused(&mut self) -> bool {
        let retired = self.device.retired_submission_id_fast();
        let blocks: Vec<SparseBlock> = self
            .unused
            .iter()
            .filter(|&(_, &submission)| submission <= retired)
            .map(|(&block, _)| block)
            .collect();
        if !blocks.is_empty() {
            if let Err(err) = self.unbind_blocks(&blocks) {
                tracing::debug!(%err, blocks = blocks.len(), "unbinding sparse memory failed");
            }
        }
        self.free_empty_slabs();
        self.is_queued = self.needs_release();
        self.is_queued
    }

    fn unbind_blocks(&mut self, blocks: &[SparseBlock]) -> Result<(), VulkanError> {
        let mut binds = SparseBinds::default();
        for &block in blocks {
            binds.push(&self.layout, block, vk::DeviceMemory::null(), 0);
        }
        // Work that was submitted later does not need the blocks, but may use the image.
        let value =
            self.device
                .unbind_sparse_image_memory(self.image, &binds.image, &binds.opaque)?;
        self.last_bind = value;
        for block in blocks {
            self.unused.remove(block);
            if let Some(binding) = self.bindings.remove(block) {
                self.slabs.free(binding.chunk, value);
            }
        }
        Ok(())
    }

    fn free_empty_slabs(&mut self) {
        let device = &self.device;
        for memory in self
            .slabs
            .take_empty(|value| device.is_sparse_bind_done(value))
        {
            // SAFETY: nothing is bound to the memory anymore, and the GPU had finished
            // everything that could use it before it was unbound.
            unsafe { device.free_sparse_memory(memory) };
        }
    }

    /// Takes all memory, to free it together with the image.
    pub fn retire(&mut self) -> RetiredSparseMemory {
        self.bindings.clear();
        self.regions.clear();
        self.unused.clear();
        let slabs = std::mem::take(&mut self.slabs);
        RetiredSparseMemory {
            bytes: slabs.size(),
            slabs: slabs.0.into_iter().map(|slab| slab.memory).collect(),
            last_bind: self.last_bind,
        }
    }

    /// Bytes of memory that are allocated, and those that are bound to blocks.
    #[cfg(test)]
    pub fn memory_usage(&self) -> (u64, u64) {
        let bound = self.bindings.values().map(|binding| binding.chunk.size);
        (self.slabs.size(), bound.sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    const KIB_64: u64 = 65_536;
    const MIB: u64 = 1024 * 1024;

    fn memory(raw: u64) -> vk::DeviceMemory {
        vk::DeviceMemory::from_raw(raw)
    }

    /// Takes `size` bytes of `slabs`, which may use memory `raw` for a new one.
    fn alloc(slabs: &mut SparseSlabs, size: u64, raw: u64) -> SparseChunk {
        slabs
            .alloc(size, KIB_64, true, |_| Ok(memory(raw)))
            .expect("alloc")
    }

    #[test]
    fn freed_chunks_are_merged_and_reused() {
        let mut slabs = SparseSlabs::default();
        let chunks: Vec<SparseChunk> = (0..4).map(|_| alloc(&mut slabs, KIB_64, 1)).collect();
        let offsets: Vec<u64> = chunks.iter().map(|chunk| chunk.offset).collect();
        assert_eq!(offsets, [0, KIB_64, 2 * KIB_64, 3 * KIB_64]);
        assert_eq!(slabs.size(), 4 * MIB);
        let rest = (4 * KIB_64, 4 * MIB - 4 * KIB_64);
        assert_eq!(slabs.0[0].free, [rest]);

        // Separate at first, and together as soon as what is between them is free.
        slabs.free(chunks[0], 0);
        slabs.free(chunks[2], 0);
        assert_eq!(slabs.0[0].free, [(0, KIB_64), (2 * KIB_64, KIB_64), rest]);
        slabs.free(chunks[1], 0);
        assert_eq!(slabs.0[0].free, [(0, 3 * KIB_64), rest]);
        assert_eq!(alloc(&mut slabs, 2 * KIB_64, 2).offset, 0);
        assert_eq!(slabs.0[0].free, [(2 * KIB_64, KIB_64), rest]);
        assert!(!slabs.has_empty());
        slabs.free(chunks[3], 0);
        slabs.free(
            SparseChunk {
                size: 2 * KIB_64,
                ..chunks[0]
            },
            0,
        );
        assert!(slabs.has_empty());
    }

    #[test]
    fn slabs_are_freed_once_they_are_empty_and_unbound() {
        let mut slabs = SparseSlabs::default();
        let first = alloc(&mut slabs, 4 * MIB, 1);
        let second = alloc(&mut slabs, KIB_64, 2);
        let third = alloc(&mut slabs, 8 * MIB, 3);
        assert_eq!(slabs.size(), 20 * MIB);
        assert_eq!(slabs.take_empty(|_| true), []);

        slabs.free(third, 4);
        slabs.free(second, 5);
        assert_eq!(slabs.take_empty(|value| value <= 3), []);
        assert_eq!(slabs.take_empty(|value| value <= 4), [memory(3)]);
        // Memory that is free but not unbound yet can be used again.
        assert_eq!(alloc(&mut slabs, KIB_64, 4), second);
        assert_eq!(slabs.take_empty(|_| true), []);
        slabs.free(second, 7);
        slabs.free(first, 6);
        assert_eq!(slabs.take_empty(|value| value <= 6), [memory(1)]);
        assert_eq!(slabs.take_empty(|value| value <= 7), [memory(2)]);
        assert_eq!(slabs.size(), 0);
    }

    #[test]
    fn slabs_stay_small_until_there_are_several() {
        for (low_vram, expected) in [(true, [4, 8, 8, 8]), (false, [4, 8, 16, 16])] {
            let mut slabs = SparseSlabs::default();
            let mut sizes = Vec::new();
            for raw in 1.. {
                let chunk = slabs.alloc(4 * MIB, KIB_64, low_vram, |size| {
                    sizes.push(size / MIB);
                    Ok(memory(raw))
                });
                chunk.expect("alloc");
                if sizes.len() == expected.len() {
                    break;
                }
            }
            assert_eq!(sizes, expected);
        }
        // A failure leaves nothing behind.
        let mut slabs = SparseSlabs::default();
        let failed = slabs.alloc(KIB_64, KIB_64, true, |_| {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into())
        });
        assert!(failed.is_err());
        assert_eq!(slabs.size(), 0);
    }

    #[test]
    fn regions_cover_the_blocks_they_overlap() {
        let layout = SparseLayout {
            aspect: vk::ImageAspectFlags::COLOR,
            width: 1000,
            height: 600,
            layers: 2,
            block_alignment: KIB_64,
            granularity: vk::Extent3D {
                width: 256,
                height: 256,
                depth: 1,
            },
            mip_tail_first_lod: 2,
            mip_tail_size: KIB_64,
            mip_tail_offset: 0,
            mip_tail_stride: 0,
            single_mip_tail: false,
        };
        let blocks = |layout: &SparseLayout, region| {
            let mut blocks = Vec::new();
            layout.for_each_block(region, |block| blocks.push(block));
            blocks
        };
        let tile = |layer, level, x, y| SparseBlock::Tile { layer, level, x, y };
        assert_eq!(
            blocks(&layout, (1, 0, 0, 0, 320, 256)),
            [tile(1, 0, 0, 0), tile(1, 0, 1, 0)]
        );
        assert_eq!(
            blocks(&layout, (0, 1, 256, 256, 512, 512)),
            [tile(0, 1, 1, 1)]
        );
        assert_eq!(
            blocks(&layout, (1, 2, 0, 0, 250, 150)),
            [SparseBlock::MipTail { layer: 1 }]
        );
        assert_eq!(blocks(&layout, (2, 0, 0, 0, 256, 256)), []);
        assert_eq!(blocks(&layout, (0, 0, 0, 0, 0, 256)), []);
        let shared = SparseLayout {
            single_mip_tail: true,
            ..layout
        };
        assert_eq!(
            blocks(&shared, (1, 3, 0, 0, 125, 75)),
            [SparseBlock::MipTail { layer: 0 }]
        );
    }
}
