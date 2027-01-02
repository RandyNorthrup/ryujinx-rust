// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Vulkan backend for the GAL (graphics abstraction layer).
//!
//! Built on [`ash`]. [`VulkanDevice`] brings up the
//! instance/device/queue/allocator; the GAL `Renderer` implementation and the
//! resource/pipeline/render-pass machinery are layered on top.
//!
//! This crate contains `unsafe` FFI to the Vulkan API; every `unsafe` block
//! carries a SAFETY comment explaining the invariants it relies on.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

pub mod buffer;
pub mod cb_pool;
mod checkpoints;
mod compile_gate;
mod compute_prewarm;
pub mod device;
mod driver_cache;
pub mod effects;
pub mod format_table;
mod graphics_prewarm;
pub mod hud;
pub mod loading_splash;
pub mod memory;
mod msaa_copy;
pub mod pipeline;
pub mod pipeline_cache;
pub mod program;
pub mod queries;
pub mod render_pass;
pub mod renderer;
pub mod resources;
pub mod sampler;
mod shaders;
mod sparse_image;
pub mod swapchain;
pub mod texture;

pub use buffer::VulkanBuffer;
pub use device::{
    PrewarmDrainOutcome, PrewarmProgress, VulkanDevice, VulkanDriverFingerprint, VulkanError,
};
pub use driver_cache::{
    VkPipelineCacheHeader, parse_vk_pipeline_cache_header, prune_stale_pipeline_caches,
};
pub use hud::{HUD_HEIGHT, HUD_WIDTH, HudMetadata, HudOverlay};
pub use loading_splash::{
    LoadingSplashConfig, LoadingSplashOverlay, PROBE_HEIGHT, PROBE_WIDTH, SPLASH_HEIGHT,
    SPLASH_WIDTH, is_frame_non_blank_rgba,
};
pub use pipeline::VulkanPipeline;
pub use program::VulkanProgram;
pub use queries::{DrawQuery, VulkanCounters, VulkanQueryPool};
pub use renderer::VulkanRenderer;
pub use resources::{VulkanCounterEvent, VulkanImageArray, VulkanTextureArray, VulkanWindow};
pub use sampler::VulkanSampler;
pub use swapchain::VulkanSwapchain;
pub use texture::VulkanTexture;

// Embedded triangle SPIR-V (fullscreen-triangle vertex + solid-green fragment),
// re-exported for cross-crate GPU integration tests (e.g. the gpu crate's
// `ThreeDClass` draw test) that need a ready-made backend program.
#[doc(hidden)]
pub use shaders::{
    IMAGE_STORE_FRAG_SPV, TEXEL_BUFFER_FRAG_SPV, TEXTURED_FRAG_SPV, TEXTURED_VERT_SPV, TF_VERT_SPV,
    TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV, UBO_FRAG_SPV,
};
