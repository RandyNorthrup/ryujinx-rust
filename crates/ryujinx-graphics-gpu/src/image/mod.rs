// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU image management -- textures, samplers, pools, format mapping.

pub mod auto_delete_cache;
mod eviction_history;
mod format_info;
pub mod format_table;
/// Bounded host-RAM cache of CPU-decoded ASTC payloads.
pub(crate) mod host_data_cache;
pub(crate) mod lru_list;
mod partial_upload;
pub mod pool;
pub mod pool_cache;
mod read_buffer;
mod reduction_filter;
pub mod sampler;
mod sampler_descriptor;
mod sampler_min_filter;
mod sampler_mip_filter;
pub mod sampler_pool;
pub mod sampler_pool_cache;
pub(crate) mod sparse_virtual_texture;
/// GPU cached texture type.
pub mod texture;
mod texture_binding_info;
/// Draw-time texture/sampler binding layer.
pub mod texture_bindings_manager;
/// Central texture cache -- find/create textures + upscale classification.
pub mod texture_cache;
/// Texture format compatibility checks.
pub mod texture_compatibility;
mod texture_component;
/// Host texture creation utility.
pub mod texture_create_info_factory;
/// Two-way copy dependency between texture group handles.
mod texture_dependency;
mod texture_descriptor;
mod texture_descriptor_type;
/// Texture group -- manages tracking for storage texture slices.
pub mod texture_group;
/// Tracking handle for a texture group slice range.
mod texture_group_handle;
mod texture_info;
/// Top-level texture manager (engine-facing binding facade).
pub mod texture_manager;
mod texture_match_quality;
mod texture_msaa_mode;
/// Texture pool -- guest descriptor decoding + (later) cache-backed lookup.
pub mod texture_pool;
/// Texture pool cache -- per-channel texture pools keyed by address.
pub mod texture_pool_cache;
mod texture_scale_mode;
mod texture_search_flags;
mod texture_target;
mod texture_view_compatibility;

pub use format_info::FormatInfo;
pub use reduction_filter::ReductionFilter;
pub use sampler_descriptor::SamplerDescriptor;
pub use sampler_min_filter::SamplerMinFilter;
pub use sampler_mip_filter::SamplerMipFilter;
pub use texture_binding_info::TextureBindingInfo;
pub use texture_component::{TextureComponent, TextureComponentConverter};
pub use texture_descriptor::TextureDescriptor;
pub use texture_descriptor_type::TextureDescriptorType;
pub use texture_info::TextureInfo;
pub use texture_match_quality::TextureMatchQuality;
pub use texture_msaa_mode::{TextureMsaaMode, TextureMsaaModeConverter};
pub use texture_scale_mode::TextureScaleMode;
pub use texture_search_flags::TextureSearchFlags;
pub use texture_target::{TextureTarget, TextureTargetConverter};
pub use texture_view_compatibility::TextureViewCompatibility;

/// Interface for texture descriptors.
pub trait ITextureDescriptor {
    /// Unpacks the format field.
    fn unpack_format(&self) -> u32;
    /// Unpacks the texture target.
    fn unpack_texture_target(&self) -> TextureTarget;
    /// Returns `true` if the texture is sRGB.
    fn unpack_srgb(&self) -> bool;
    /// Returns `true` if texture coordinates are normalized.
    fn unpack_texture_coord_normalized(&self) -> bool;
}
