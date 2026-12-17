// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Configuration types and enumerations.
//!
//! Corresponds to C# `Ryujinx.Common.Configuration`.

mod anti_aliasing;
mod app_data_manager;
mod aspect_ratio;
mod backend_threading;
mod dirty_hack;
mod dlc;
mod graphics_backend;
mod graphics_debug_level;
mod hide_cursor_mode;
mod memory_manager_mode;
mod mods;
mod scaling_filter;
mod title_update;
mod vsync_mode;

pub use anti_aliasing::AntiAliasing;
pub use app_data_manager::{AppDataManager, LaunchMode};
pub use aspect_ratio::AspectRatio;
pub use backend_threading::BackendThreading;
pub use dirty_hack::{DirtyHack, DirtyHacks, EnabledDirtyHack};
pub use dlc::{DownloadableContentContainer, DownloadableContentNca};
pub use graphics_backend::GraphicsBackend;
pub use graphics_debug_level::GraphicsDebugLevel;
pub use hide_cursor_mode::HideCursorMode;
pub use memory_manager_mode::MemoryManagerMode;
pub use mods::Mod;
pub use scaling_filter::ScalingFilter;
pub use title_update::TitleUpdateMetadata;
pub use vsync_mode::VSyncMode;
