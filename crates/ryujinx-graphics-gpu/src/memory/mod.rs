// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU memory management -- buffers, virtual memory, caching.

/// GPU-resident 2-level Host-BDA page table for `PhysicalStorageBuffer64`.
pub mod bda_page_table;
/// GPU buffer -- core type for vertex/index/uniform/storage data.
pub mod buffer;
mod buffer_backing_state;
mod buffer_bounds;
/// Buffer cache -- creation, lookup, merging of GPU buffers.
pub mod buffer_cache;
/// Buffer manager -- orchestrates buffer binding for pipelines.
pub mod buffer_manager;
/// Buffer migration tracking.
pub mod buffer_migration;
/// GPU-modified buffer range tracking.
pub mod buffer_modified_range_list;
/// Buffer pre-flush -- copy-ahead optimization for frequently flushed ranges.
pub mod buffer_pre_flush;
mod buffer_stage;
/// Buffer texture binding types.
pub mod buffer_texture_binding;
pub mod buffer_updater;
pub mod counter_cache;
/// GPU region handle -- multi-handle dirty tracking for GPU VA.
pub mod gpu_region_handle;
mod index_buffer;
/// GPU memory manager with 2-level page table.
pub mod memory_manager;
/// Multi-range buffer -- sparse virtual buffer backed by physical buffers.
pub mod multi_range_buffer;
/// Multi-range writable block adapter.
pub mod multi_range_writable_block;
/// Physical memory bridge (CPU <-> GPU).
pub mod physical_memory;
mod pte_kind;
mod resource_kind;
pub mod support_buffer_updater;
mod unmap_event_args;
mod vertex_buffer;
/// Virtual range cache -- GPU VA to physical address translation cache.
pub mod virtual_range_cache;

pub use buffer::Buffer;
pub use buffer::BufferContextOps;
pub use buffer::BufferRendererOps;
pub use buffer_backing_state::{BufferBackingState, BufferBackingType};
pub use buffer_bounds::BufferBounds;
pub use buffer_cache::BufferCache;
pub use buffer_manager::BufferManager;
pub use buffer_migration::{BufferFlushAction, BufferMigration, BufferMigrationSpan};
pub use buffer_modified_range_list::{BufferModifiedRange, BufferModifiedRangeList};
pub use buffer_stage::{BufferStage, BufferStageUtils};
pub use buffer_texture_binding::{BufferTextureArrayBinding, BufferTextureBinding};
pub use gpu_region_handle::GpuRegionHandle;
pub use index_buffer::IndexBuffer;
pub use memory_manager::{
    MemoryManager, PAGE_MASK, PAGE_SIZE, PT_PAGE_BITS, PTE_UNMAPPED, PhysicalMemoryOps,
    UnmapHandler,
};
pub use multi_range_buffer::MultiRangeBuffer;
pub use physical_memory::{CpuMemoryBackend, PhysicalMemory};
pub use pte_kind::PteKind;
pub use resource_kind::ResourceKind;
pub use unmap_event_args::UnmapEventArgs;
pub use vertex_buffer::VertexBuffer;
pub use virtual_range_cache::VirtualRangeCache;
