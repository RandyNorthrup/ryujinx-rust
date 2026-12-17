// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 3D engine types and state.

pub mod blender;
pub mod compute_draw;
pub mod conditional_rendering;
pub mod constant_buffer_updater;
pub mod draw_manager;
pub mod draw_state;
pub mod ib_streamer;
pub mod indirect_draw_type;
pub mod render_target_update_flags;
pub mod semaphore_updater;
pub mod specialization_state_updater;
pub mod state_enums;
pub mod state_gal_structs;
pub mod state_structs;
pub mod state_update_tracker;
pub mod state_updater;
pub mod threed_class;
pub mod threed_class_state;

pub use draw_manager::{DrawManager, EngineContext};
pub use indirect_draw_type::IndirectDrawType;
pub use render_target_update_flags::RenderTargetUpdateFlags;
pub use state_enums::{
    BlendUcodeEnable, Condition, ShaderType, VertexAttribSize, VertexAttribType,
    ViewVolumeClipControl, YControl,
};
pub use state_gal_structs::{
    BlendState, BlendStateCommon, FaceState, IndexBufferState, LogicalOpState, RtColorState,
    RtDepthStencilState, StencilBackTestState, StencilTestState,
};
pub use state_structs::{
    ClearColors, DepthBiasState, PoolState, PrimitiveRestartState, RgbHalf, RtColorMask, RtControl,
    ScissorState, ScreenScissorState, ShaderState, Size3D, StencilBackMasks, TessMode,
    TfBufferState, TfState, UniformBufferState, VertexAttribState, VertexBufferDrawState,
    VertexBufferState, ViewportExtents, ViewportTransform,
};
pub use state_updater::{StateUpdater, StateUpdaterDeps};
pub use threed_class::ThreeDClass;
pub use threed_class_state::ThreedClassState;
