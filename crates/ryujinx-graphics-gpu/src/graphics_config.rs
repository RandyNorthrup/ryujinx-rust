/// General GPU and graphics configuration.
///
/// In Rust this is a plain struct rather than C#'s static class. Passed by
/// reference where needed.
#[derive(Debug, Clone)]
pub struct GraphicsConfig {
    /// Resolution scale.
    pub res_scale: f32,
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
    /// Enables shader SPIR-V compilation on Vulkan.
    pub enable_spirv_compilation_on_vulkan: bool,
    /// Enables recompression of compressed textures not natively supported by
    /// the host.
    pub enable_texture_recompression: bool,
    /// Enables color space passthrough, if available.
    pub enable_color_space_passthrough: bool,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            res_scale: 1.0,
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
            enable_spirv_compilation_on_vulkan: true,
            enable_texture_recompression: false,
            enable_color_space_passthrough: false,
        }
    }
}
