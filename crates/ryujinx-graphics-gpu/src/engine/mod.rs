// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU engine subsystem -- 3D, compute, 2D, DMA, FIFO, and macro engines.

/// Production `ProcessorContext` owning the engine subchannel classes.
pub mod channel_context;
/// Hardware reset register table for newly opened Maxwell GPU channels.
pub mod channel_initialization;
pub mod compute;
pub mod conditional_render_enabled;
pub mod device_state_with_shadow;
pub mod dma;
pub mod gpfifo;
pub mod guest_write_journal;
pub mod inline_to_memory;
mod mapped_size_cache;
pub mod mme;
pub mod set_mme_shadow_ram_control_mode;
pub mod shader_texture;
pub mod shadow_state;
pub mod threed;
pub mod twod;
pub mod types;

#[cfg(test)]
pub(crate) mod test_utils;

pub use conditional_render_enabled::ConditionalRenderEnabled;
pub use device_state_with_shadow::DeviceStateWithShadow;
pub use set_mme_shadow_ram_control_mode::SetMmeShadowRamControlMode;
pub use shadow_state::IShadowState;

/// Whether video decode surface tracing is enabled (`RYUJINX_VDEC_TRACE`).
///
/// Cached: an environment lookup costs hundreds of nanoseconds on Windows, too
/// much for the per-command-buffer and per-copy paths that check this.
fn vdec_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_VDEC_TRACE").is_some())
}
