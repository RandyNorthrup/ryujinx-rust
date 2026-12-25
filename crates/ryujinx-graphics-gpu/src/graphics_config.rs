// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::configuration::AspectRatio;

/// GPU texture-cache VRAM eviction strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VramUsageMode {
    /// Tight eviction budget (25% VRAM, max 1.5 GiB) for 4–8 GiB GPUs / iGPUs
    /// and leak prevention during long play sessions.
    Conservative,
    /// Default balanced budget (40% VRAM, max 4 GiB).
    #[default]
    Balanced,
    /// Keeps more textures resident (60% VRAM, max 6 GiB) to minimize re-uploads.
    Aggressive,
    /// High-capacity budget (75% VRAM, max 12 GiB) for 2x–4x scaling & HD texture packs.
    HighEnd,
}

/// General GPU and graphics configuration.
///
/// In Rust this is a plain struct rather than C#'s static class. Passed by
/// reference where needed.
#[derive(Debug, Clone)]
pub struct GraphicsConfig {
    /// Resolution scale.
    pub res_scale: f32,
    /// When `true`, dynamically targets true native 4K (`3840x2160`) output:
    /// native 4K Switch 2 games stay at `1.0x`, while sub-4K Switch 2 (`1620p`,
    /// `1440p`, `1080p`) and Switch 1 (`1080p`, `900p`, `720p`) titles scale
    /// cleanly to exact `3840x2160` without overscaling native 4K surfaces.
    pub target_4k: bool,
    /// Max anisotropy. Values range from 0--16. Set to -1 to let the game decide.
    pub max_anisotropy: f32,
    /// Base directory used to write shader code dumps. `None` disables dumping.
    pub shaders_dump_path: Option<String>,
    /// Fast GPU time: calculates internal GPU time ticks as if the GPU was
    /// capable of processing commands almost instantly, instead of using the
    /// host timer. This can avoid lower resolution on some games when GPU
    /// performance is poor.
    pub fast_gpu_time: bool,
    /// Enables fast 2D engine texture copies entirely on CPU when possible.
    /// Reduces stuttering and texture count in games that copy textures for
    /// streaming.
    pub fast_2d_copy: bool,
    /// Enables the JIT compiler for GPU macro code.
    pub enable_macro_jit: bool,
    /// Enables high-level emulation of common GPU macro code.
    pub enable_macro_hle: bool,
    /// Title id of the current running game. Used by the shader cache.
    pub title_id: Option<String>,
    /// Root data directory under which `games/<tid>/cache/shader` is stored.
    /// `None` uses the process working directory.
    pub cache_dir: Option<std::path::PathBuf>,
    /// Enables the shader cache.
    pub enable_shader_cache: bool,
    /// Enables background/async shader & `VK_EXT_graphics_pipeline_library` pipeline compilation.
    pub enable_async_shader_compile: bool,
    /// Optional async skip-draw mode: skips drawing for 1 frame
    /// while a brand-new GPL shader library compiles off the GPU thread.
    pub skip_draw_while_compiling: bool,
    /// Automatically profile host GPU/VRAM/CPU at startup and adapt runtime
    /// resolution scale with hysteresis to hit `auto_target_fps`.
    pub auto_performance_tune: bool,
    /// Target frame rate in Hz for `auto_performance_tune` (`30`, `60`, `120`, `144`).
    pub auto_target_fps: u32,
    /// Enables shader SPIR-V compilation on Vulkan.
    pub enable_spirv_compilation_on_vulkan: bool,
    /// Enables recompression of compressed textures not natively supported by
    /// the host.
    pub enable_texture_recompression: bool,
    /// Enables color space passthrough, if available.
    pub enable_color_space_passthrough: bool,
    /// VRAM cache budget & eviction mode.
    pub vram_usage_mode: VramUsageMode,
    /// Target presentation aspect ratio (`4:3`, `16:9`, `16:10`, `21:9`, `32:9`, `Stretched`).
    pub aspect_ratio: AspectRatio,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            res_scale: 1.0,
            target_4k: false,
            max_anisotropy: -1.0,
            shaders_dump_path: None,
            fast_gpu_time: true,
            fast_2d_copy: true,
            enable_macro_jit: true,
            enable_macro_hle: true,
            title_id: None,
            cache_dir: None,
            enable_shader_cache: false,
            enable_async_shader_compile: true,
            skip_draw_while_compiling: false,
            auto_performance_tune: false,
            auto_target_fps: 60,
            enable_spirv_compilation_on_vulkan: true,
            enable_texture_recompression: true,
            enable_color_space_passthrough: false,
            vram_usage_mode: VramUsageMode::Balanced,
            aspect_ratio: AspectRatio::Fixed16x9,
        }
    }
}
