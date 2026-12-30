// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader cache and GPU accessor subsystem.

pub mod disk_cache;
pub mod hash_table;

mod cached_shader_bindings;
mod cached_shader_program;
mod cached_shader_stage;
mod compute_shader_cache_hash_table;
mod gpu_accessor;
mod gpu_accessor_base;
mod gpu_accessor_state;
mod gpu_channel_compute_state;
mod gpu_channel_graphics_state;
mod gpu_channel_pool_state;
mod resource_counts;
mod shader_addresses;
mod shader_as_compute;
mod shader_cache;
mod shader_cache_hash_table;
mod shader_cache_state;
mod shader_code_accessor;
mod shader_code_watch;
mod shader_dump_paths;
mod shader_dumper;
mod shader_info_builder;
mod shader_specialization_list;
mod shader_specialization_state;
mod transform_feedback_descriptor;

pub use cached_shader_bindings::CachedShaderBindings;
pub use cached_shader_program::{AmpereMeshProgram, CachedShaderProgram};
pub(crate) use cached_shader_program::{
    COMPUTE_SB_BULK_CAP, COMPUTE_SB_BULK2_CAP, ComputeSbDescSource,
};
pub use cached_shader_stage::CachedShaderStage;
pub use compute_shader_cache_hash_table::ComputeShaderCacheHashTable;
pub use gpu_accessor::GpuAccessor;
pub use gpu_accessor_base::GpuAccessorBase;
pub use gpu_accessor_state::GpuAccessorState;
pub use gpu_channel_compute_state::GpuChannelComputeState;
pub use gpu_channel_graphics_state::{GpuChannelGraphicsState, TessMode};
pub use gpu_channel_pool_state::GpuChannelPoolState;
pub use resource_counts::ResourceCounts;
pub use shader_addresses::ShaderAddresses;
pub use shader_as_compute::ShaderAsCompute;
pub use shader_cache::{AmpereMeshKey, ShaderCache};
pub use shader_cache_hash_table::{CachedGraphicsGuestCode, ShaderCacheHashTable};
pub use shader_cache_state::ShaderCacheState;
pub use shader_code_accessor::ShaderCodeAccessor;
pub use shader_dump_paths::ShaderDumpPaths;
pub use shader_dumper::ShaderDumper;
pub use shader_info_builder::ShaderInfoBuilder;
pub use shader_specialization_list::ShaderSpecializationList;
pub use shader_specialization_state::ShaderSpecializationState;
pub use transform_feedback_descriptor::TransformFeedbackDescriptor;
