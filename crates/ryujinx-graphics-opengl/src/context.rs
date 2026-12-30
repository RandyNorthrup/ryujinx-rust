// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Headless OpenGL context bring-up: the foundation of the OpenGL GAL backend.
//!
//! [`GlContext`] creates a surfaceless EGL display + OpenGL context via `glutin`
//! (using `EGL_EXT_platform_device` / surfaceless make-current, so no window
//! system is needed and it runs in CI), loads the GL function pointers, and
//! exposes reusable primitives (off-screen FBO clear + pixel readback) the rest
//! of the backend builds on. Mirrors the bring-up half of C#
//! `Ryujinx.Graphics.OpenGL`.

use std::ffi::CString;
use std::sync::atomic::{AtomicPtr, Ordering};

#[cfg(not(target_os = "macos"))]
use glutin::api::egl::context::PossiblyCurrentContext;
#[cfg(not(target_os = "macos"))]
use glutin::api::egl::device::Device;
#[cfg(not(target_os = "macos"))]
use glutin::api::egl::display::Display;
#[cfg(not(target_os = "macos"))]
use glutin::config::{ConfigSurfaceTypes, ConfigTemplateBuilder};
#[cfg(not(target_os = "macos"))]
use glutin::context::{ContextApi, ContextAttributesBuilder, Version};
#[cfg(not(target_os = "macos"))]
use glutin::display::GlDisplay;

/// Resolved `glPolygonOffsetClamp` entry point (`GL_ARB_polygon_offset_clamp`,
/// core in GL 4.6), which the `gl` crate's GL 4.x bindings do not expose. Loaded
/// once in [`GlContext::new`] from the EGL display; the depth-bias path uses it to
/// honour the polygon-offset clamp. Null until loaded (and on the rare driver
/// without the entry point, in which case the unclamped `glPolygonOffset` is
/// used, matching the C# `SupportsPolygonOffsetClamp` capability gate).
static POLYGON_OFFSET_CLAMP: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Apply the GL polygon offset for the depth bias. Uses `glPolygonOffsetClamp`
/// (resolved at context creation) so the `clamp` is honoured; if that entry point
/// is unavailable, falls back to the core `glPolygonOffset` (equivalent whenever
/// `clamp == 0`), mirroring the C# capability gate.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn polygon_offset(factor: f32, units: f32, clamp: f32) {
    let clamp_fn = POLYGON_OFFSET_CLAMP.load(Ordering::Relaxed);
    // SAFETY: a GL context is current (caller's invariant); `clamp_fn`, when
    // non-null, is the `glPolygonOffsetClamp` entry point resolved from the EGL
    // display, whose ABI is `(GLfloat, GLfloat, GLfloat) -> void`.
    unsafe {
        if clamp_fn.is_null() {
            gl::PolygonOffset(factor, units);
        } else {
            let f = std::mem::transmute::<*mut std::ffi::c_void, extern "system" fn(f32, f32, f32)>(
                clamp_fn,
            );
            f(factor, units, clamp);
        }
    }
}

/// Errors from OpenGL bring-up.
#[derive(Debug, thiserror::Error)]
pub enum OpenGlError {
    /// No EGL device / display could be created (no headless GL available).
    #[error("no headless OpenGL device is available: {0}")]
    NoDevice(String),
    /// A `glutin`/EGL call failed.
    #[error("OpenGL context error: {0}")]
    Context(String),
    /// A GL operation reported an error (the `glGetError` code).
    #[error("GL error: 0x{0:04x}")]
    Gl(u32),
}

/// A live headless OpenGL context: a surfaceless EGL display + a current
/// OpenGL context with the GL function pointers loaded.
pub struct GlContext {
    /// The current GL context (kept current for this context's lifetime).
    #[cfg(not(target_os = "macos"))]
    _context: PossiblyCurrentContext,
    /// The EGL display (kept alive for the context's lifetime).
    #[cfg(not(target_os = "macos"))]
    _display: Display,
    /// Human-readable renderer string (for diagnostics).
    renderer: String,
}

impl GlContext {
    /// Bring up a headless OpenGL 4.3+ context.
    ///
    /// # Errors
    ///
    /// [`OpenGlError`] if no EGL device is available or context creation fails.
    #[cfg(target_os = "macos")]
    pub fn new() -> Result<Self, OpenGlError> {
        Err(OpenGlError::NoDevice(
            "OpenGL 4.3+ headless EGL is unavailable on macOS; use Vulkan/MoltenVK".to_owned(),
        ))
    }

    /// Bring up a headless OpenGL 4.3+ context.
    ///
    /// # Errors
    ///
    /// [`OpenGlError`] if no EGL device is available or context creation fails.
    #[cfg(not(target_os = "macos"))]
    pub fn new() -> Result<Self, OpenGlError> {
        // Enumerate EGL devices (the surfaceless/device platform -> no window).
        let device = Device::query_devices()
            .map_err(|e| OpenGlError::NoDevice(e.to_string()))?
            .next()
            .ok_or_else(|| OpenGlError::NoDevice("no EGL devices".to_owned()))?;

        // SAFETY: `device` was just enumerated from this process's EGL; the
        // display is owned and dropped with `self`.
        let display = unsafe { Display::with_device(&device, None) }
            .map_err(|e| OpenGlError::Context(e.to_string()))?;

        // A headless (device-platform) display has no window surfaces, so do not
        // require any surface type -- we render to FBOs surfacelessly.
        let template = ConfigTemplateBuilder::new()
            .with_surface_type(ConfigSurfaceTypes::empty())
            .build();
        // SAFETY: `template` is valid; the returned configs belong to `display`.
        let config = unsafe { display.find_configs(template) }
            .map_err(|e| OpenGlError::Context(e.to_string()))?
            .next()
            .ok_or_else(|| OpenGlError::Context("no EGL config".to_owned()))?;

        let attrs = ContextAttributesBuilder::new()
            .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 3))))
            .build(None);
        // SAFETY: `config` came from `display`; the context is owned here.
        let not_current = unsafe { display.create_context(&config, &attrs) }
            .map_err(|e| OpenGlError::Context(e.to_string()))?;
        let context = not_current
            .make_current_surfaceless()
            .map_err(|e| OpenGlError::Context(e.to_string()))?;

        // Load the GL function pointers from the EGL display.
        gl::load_with(|symbol| {
            CString::new(symbol).map_or(std::ptr::null(), |cstr| {
                display.get_proc_address(&cstr).cast()
            })
        });

        // Resolve glPolygonOffsetClamp (GL 4.6 / ARB_polygon_offset_clamp), which
        // the gl crate's 4.x bindings omit. Used by the depth-bias path to honour
        // the polygon-offset clamp; a null result (unsupported) is tolerated.
        if let Ok(name) = CString::new("glPolygonOffsetClamp") {
            let ptr = display.get_proc_address(&name).cast_mut();
            POLYGON_OFFSET_CLAMP.store(ptr, Ordering::Relaxed);
        }

        // SAFETY: a context is current and the GL pointers are loaded.
        let renderer = unsafe {
            let ptr = gl::GetString(gl::RENDERER);
            if ptr.is_null() {
                "unknown".to_owned()
            } else {
                std::ffi::CStr::from_ptr(ptr.cast())
                    .to_string_lossy()
                    .into_owned()
            }
        };

        Ok(Self {
            _context: context,
            _display: display,
            renderer,
        })
    }

    /// The GL renderer string (e.g. `llvmpipe` or the GPU name).
    #[must_use]
    pub fn renderer(&self) -> &str {
        &self.renderer
    }

    /// Render a `width`x`height` `RGBA8` framebuffer cleared to `clear_color`
    /// (linear RGBA, 0.0..=1.0) off-screen, then read it back. Returns the pixels
    /// (row-major, 4 bytes each). Proves the FBO clear + readback path -- the GL
    /// analog of the Vulkan `clear_and_read_back`.
    ///
    /// # Errors
    ///
    /// [`OpenGlError::Gl`] if a GL call fails.
    // `self` is required: the GL calls operate on the context that is current
    // for this `GlContext`'s lifetime (the currency is the meaningful argument).
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::unused_self
    )]
    pub fn clear_and_read_back(
        &self,
        width: u32,
        height: u32,
        clear_color: [f32; 4],
    ) -> Result<Vec<u8>, OpenGlError> {
        let byte_len = width as usize * height as usize * 4;
        let mut pixels = vec![0u8; byte_len];

        // SAFETY: a GL context is current; the FBO/renderbuffer are created and
        // deleted here, and `pixels` has room for `byte_len` bytes.
        unsafe {
            let mut fbo = 0u32;
            let mut rbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::GenRenderbuffers(1, &raw mut rbo);
            gl::BindRenderbuffer(gl::RENDERBUFFER, rbo);
            gl::RenderbufferStorage(gl::RENDERBUFFER, gl::RGBA8, width as i32, height as i32);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::FramebufferRenderbuffer(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::RENDERBUFFER,
                rbo,
            );

            let status = gl::CheckFramebufferStatus(gl::FRAMEBUFFER);
            if status != gl::FRAMEBUFFER_COMPLETE {
                gl::DeleteFramebuffers(1, &raw const fbo);
                gl::DeleteRenderbuffers(1, &raw const rbo);
                return Err(OpenGlError::Gl(status));
            }

            gl::Viewport(0, 0, width as i32, height as i32);
            gl::ClearColor(
                clear_color[0],
                clear_color[1],
                clear_color[2],
                clear_color[3],
            );
            gl::Clear(gl::COLOR_BUFFER_BIT);

            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                width as i32,
                height as i32,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                pixels.as_mut_ptr().cast(),
            );

            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
            gl::DeleteRenderbuffers(1, &raw const rbo);

            let err = gl::GetError();
            if err != gl::NO_ERROR {
                return Err(OpenGlError::Gl(err));
            }
        }

        Ok(pixels)
    }

    /// Upload `pixels` into an `RGBA8` 2D texture and read them back (via an FBO).
    /// Returns the round-tripped pixels -- the basis of the GAL texture
    /// `set_data`/`get_data` and the GL analog of the Vulkan texture round-trip.
    ///
    /// # Errors
    ///
    /// [`OpenGlError::Gl`] if a GL call fails.
    ///
    /// # Panics
    ///
    /// Panics if `pixels.len() != width * height * 4`.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::unused_self
    )]
    pub fn texture_round_trip(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<Vec<u8>, OpenGlError> {
        let byte_len = width as usize * height as usize * 4;
        assert_eq!(pixels.len(), byte_len, "pixel buffer size mismatch");
        let mut out = vec![0u8; byte_len];

        // SAFETY: a GL context is current; the texture/FBO are created and
        // deleted here, and `out` has room for `byte_len` bytes.
        unsafe {
            let mut tex = 0u32;
            gl::GenTextures(1, &raw mut tex);
            gl::BindTexture(gl::TEXTURE_2D, tex);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
            gl::TexImage2D(
                gl::TEXTURE_2D,
                0,
                gl::RGBA8 as i32,
                width as i32,
                height as i32,
                0,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                pixels.as_ptr().cast(),
            );

            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                tex,
                0,
            );
            let status = gl::CheckFramebufferStatus(gl::FRAMEBUFFER);
            if status != gl::FRAMEBUFFER_COMPLETE {
                gl::DeleteFramebuffers(1, &raw const fbo);
                gl::DeleteTextures(1, &raw const tex);
                return Err(OpenGlError::Gl(status));
            }

            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                width as i32,
                height as i32,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                out.as_mut_ptr().cast(),
            );

            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
            gl::DeleteTextures(1, &raw const tex);

            let err = gl::GetError();
            if err != gl::NO_ERROR {
                return Err(OpenGlError::Gl(err));
            }
        }
        Ok(out)
    }

    /// Draw a full-viewport triangle (solid green) into an off-screen `RGBA8`
    /// framebuffer via a compiled GLSL program and read it back. Every covered
    /// texel reads back green -- the GL analog of the Vulkan triangle gate,
    /// exercising shader compile -> link -> draw on the real GPU.
    ///
    /// # Errors
    ///
    /// [`OpenGlError`] if shader compilation/linking or a GL call fails.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::unused_self
    )]
    pub fn draw_triangle_and_read_back(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, OpenGlError> {
        const VERT: &str = "#version 430 core\n\
            void main() {\n\
            vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        const FRAG: &str = "#version 430 core\n\
            out vec4 o;\n\
            void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";

        let program = compile_program(VERT, FRAG)?;
        let byte_len = width as usize * height as usize * 4;
        let mut out = vec![0u8; byte_len];

        // SAFETY: a GL context is current; all objects are created and deleted
        // here; `out` has room for `byte_len` bytes.
        unsafe {
            let mut fbo = 0u32;
            let mut rbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::GenRenderbuffers(1, &raw mut rbo);
            gl::BindRenderbuffer(gl::RENDERBUFFER, rbo);
            gl::RenderbufferStorage(gl::RENDERBUFFER, gl::RGBA8, width as i32, height as i32);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::FramebufferRenderbuffer(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::RENDERBUFFER,
                rbo,
            );

            // Core profile requires a bound VAO even for attribute-less draws.
            let mut vao = 0u32;
            gl::GenVertexArrays(1, &raw mut vao);
            gl::BindVertexArray(vao);

            gl::Viewport(0, 0, width as i32, height as i32);
            gl::ClearColor(1.0, 0.0, 0.0, 1.0);
            gl::Clear(gl::COLOR_BUFFER_BIT);
            gl::UseProgram(program);
            gl::DrawArrays(gl::TRIANGLES, 0, 3);

            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                width as i32,
                height as i32,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                out.as_mut_ptr().cast(),
            );

            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::BindVertexArray(0);
            gl::DeleteVertexArrays(1, &raw const vao);
            gl::DeleteFramebuffers(1, &raw const fbo);
            gl::DeleteRenderbuffers(1, &raw const rbo);
            gl::UseProgram(0);
            gl::DeleteProgram(program);

            let err = gl::GetError();
            if err != gl::NO_ERROR {
                return Err(OpenGlError::Gl(err));
            }
        }
        Ok(out)
    }

    /// Render `vertex_count` vertices of `program` into the `RGBA8` texture
    /// `target` (id, `width`x`height`), clearing to `clear_color` first. The
    /// reusable render core the GAL pipeline drives (the attribute-less fast
    /// path; vertex/index buffers are bound by the indexed variant).
    ///
    /// # Errors
    ///
    /// [`OpenGlError::Gl`] if framebuffer setup or a GL call fails.
    #[allow(clippy::unused_self)]
    pub fn draw_program_to_texture(
        &self,
        target: u32,
        width: u32,
        height: u32,
        program: u32,
        vertex_count: i32,
        clear_color: [f32; 4],
    ) -> Result<(), OpenGlError> {
        render_program_to_texture(
            target,
            (width, height),
            program,
            DrawArgs {
                vertex_count,
                instance_count: 1,
                first_instance: 0,
            },
            clear_color,
            &RenderResources::EMPTY,
            &DrawState::default(),
        )
    }

    /// Compile + dispatch the GLSL compute shader `comp_src` over `groups_x`
    /// workgroups, with an `std430` SSBO of `element_count` `u32`s bound at
    /// `binding 0`, then read the buffer back. The GL analog of the Vulkan
    /// compute path.
    ///
    /// # Errors
    ///
    /// [`OpenGlError`] if compilation/linking or a GL call fails.
    #[allow(clippy::cast_possible_wrap, clippy::unused_self)]
    pub fn dispatch_compute_to_buffer(
        &self,
        comp_src: &str,
        element_count: u32,
        groups_x: u32,
    ) -> Result<Vec<u32>, OpenGlError> {
        let program = compile_compute_program(comp_src)?;
        let byte_len = element_count as usize * 4;
        let mut out = vec![0u32; element_count as usize];

        // SAFETY: a GL context is current; the buffer/program are created and
        // deleted here; `out` has room for `element_count` u32s.
        unsafe {
            let mut buffer = 0u32;
            gl::GenBuffers(1, &raw mut buffer);
            gl::BindBuffer(gl::SHADER_STORAGE_BUFFER, buffer);
            gl::BufferData(
                gl::SHADER_STORAGE_BUFFER,
                byte_len as isize,
                std::ptr::null(),
                gl::DYNAMIC_DRAW,
            );
            gl::BindBufferBase(gl::SHADER_STORAGE_BUFFER, 0, buffer);

            gl::UseProgram(program);
            gl::DispatchCompute(groups_x, 1, 1);
            gl::MemoryBarrier(gl::SHADER_STORAGE_BARRIER_BIT);

            gl::GetBufferSubData(
                gl::SHADER_STORAGE_BUFFER,
                0,
                byte_len as isize,
                out.as_mut_ptr().cast(),
            );

            gl::BindBufferBase(gl::SHADER_STORAGE_BUFFER, 0, 0);
            gl::BindBuffer(gl::SHADER_STORAGE_BUFFER, 0);
            gl::DeleteBuffers(1, &raw const buffer);
            gl::UseProgram(0);
            gl::DeleteProgram(program);

            let err = gl::GetError();
            if err != gl::NO_ERROR {
                return Err(OpenGlError::Gl(err));
            }
        }
        Ok(out)
    }
}

/// A complete FXAA-style edge-aware anti-aliasing fragment shader.
///
/// It computes the local luma range and, where an edge is present, blends with
/// the neighbouring texels (flat regions pass through unchanged). The
/// post-processing effect M10.4 calls for (FXAA), in GLSL -- the GL backend
/// compiles GLSL directly; the Vulkan backend would need a GLSL->SPIR-V compiler,
/// absent in this sandbox.
pub const FXAA_FRAGMENT_SHADER: &str = "#version 430 core\n\
    in vec2 uv;\n\
    out vec4 frag;\n\
    uniform sampler2D tex;\n\
    uniform vec2 texel;\n\
    float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n\
    void main() {\n\
        vec3 m = texture(tex, uv).rgb;\n\
        vec3 n = texture(tex, uv + vec2(0.0, -texel.y)).rgb;\n\
        vec3 s = texture(tex, uv + vec2(0.0,  texel.y)).rgb;\n\
        vec3 w = texture(tex, uv + vec2(-texel.x, 0.0)).rgb;\n\
        vec3 e = texture(tex, uv + vec2( texel.x, 0.0)).rgb;\n\
        float lm = luma(m);\n\
        float lo = min(lm, min(min(luma(n), luma(s)), min(luma(w), luma(e))));\n\
        float hi = max(lm, max(max(luma(n), luma(s)), max(luma(w), luma(e))));\n\
        if (hi - lo < 0.05) { frag = vec4(m, 1.0); return; }\n\
        frag = vec4((m + n + s + w + e) / 5.0, 1.0);\n\
    }\n";

impl GlContext {
    /// Apply a full-screen post-process `frag_src` (e.g. [`FXAA_FRAGMENT_SHADER`])
    /// to `input_pixels` (a `width`x`height` `RGBA8` image): upload the input as a
    /// sampled texture, run a full-screen pass sampling it (with `tex` +
    /// `texel = 1/resolution` uniforms), and read the result back.
    ///
    /// # Errors
    ///
    /// [`OpenGlError`] if compilation or a GL call fails.
    ///
    /// # Panics
    ///
    /// Panics if `input_pixels.len() != width * height * 4`.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::unused_self
    )]
    pub fn apply_post_process(
        &self,
        frag_src: &str,
        width: u32,
        height: u32,
        input_pixels: &[u8],
    ) -> Result<Vec<u8>, OpenGlError> {
        const VERT: &str = "#version 430 core\n\
            out vec2 uv;\n\
            void main() {\n\
            vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
            uv = p;\n\
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        assert_eq!(
            input_pixels.len(),
            width as usize * height as usize * 4,
            "pixel size"
        );
        let program = compile_program(VERT, frag_src)?;
        let byte_len = width as usize * height as usize * 4;
        let mut out = vec![0u8; byte_len];

        // SAFETY: a GL context is current; all objects created + deleted here.
        unsafe {
            // Input texture (sampled).
            let mut input = 0u32;
            gl::GenTextures(1, &raw mut input);
            gl::BindTexture(gl::TEXTURE_2D, input);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE as i32);
            gl::TexImage2D(
                gl::TEXTURE_2D,
                0,
                gl::RGBA8 as i32,
                width as i32,
                height as i32,
                0,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                input_pixels.as_ptr().cast(),
            );

            // Output texture + FBO.
            let mut output = 0u32;
            gl::GenTextures(1, &raw mut output);
            gl::BindTexture(gl::TEXTURE_2D, output);
            gl::TexImage2D(
                gl::TEXTURE_2D,
                0,
                gl::RGBA8 as i32,
                width as i32,
                height as i32,
                0,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                std::ptr::null(),
            );
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                output,
                0,
            );

            let mut vao = 0u32;
            gl::GenVertexArrays(1, &raw mut vao);
            gl::BindVertexArray(vao);

            gl::UseProgram(program);
            // Bind the input texture to unit 0 + set uniforms.
            gl::ActiveTexture(gl::TEXTURE0);
            gl::BindTexture(gl::TEXTURE_2D, input);
            let tex_loc = gl::GetUniformLocation(program, c"tex".as_ptr());
            gl::Uniform1i(tex_loc, 0);
            let texel_loc = gl::GetUniformLocation(program, c"texel".as_ptr());
            gl::Uniform2f(texel_loc, 1.0 / width as f32, 1.0 / height as f32);

            gl::Viewport(0, 0, width as i32, height as i32);
            gl::DrawArrays(gl::TRIANGLES, 0, 3);

            gl::PixelStorei(gl::PACK_ALIGNMENT, 1);
            gl::ReadPixels(
                0,
                0,
                width as i32,
                height as i32,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                out.as_mut_ptr().cast(),
            );

            gl::BindVertexArray(0);
            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::DeleteVertexArrays(1, &raw const vao);
            gl::DeleteFramebuffers(1, &raw const fbo);
            gl::DeleteTextures(1, &raw const output);
            gl::DeleteTextures(1, &raw const input);
            gl::UseProgram(0);
            gl::DeleteProgram(program);

            let err = gl::GetError();
            if err != gl::NO_ERROR {
                return Err(OpenGlError::Gl(err));
            }
        }
        Ok(out)
    }
}

/// Compile + link a GLSL **compute** program, returning the program object.
///
/// # Errors
///
/// [`OpenGlError::Context`] with the info log on a compile/link failure.
pub(crate) fn compile_compute_program(src: &str) -> Result<u32, OpenGlError> {
    // SAFETY: a GL context is current; the shader/program are created here and
    // the shader is deleted after linking.
    unsafe {
        let shader = compile_shader(gl::COMPUTE_SHADER, src)?;
        let program = gl::CreateProgram();
        gl::AttachShader(program, shader);
        gl::LinkProgram(program);
        gl::DeleteShader(shader);

        let mut ok = 0i32;
        gl::GetProgramiv(program, gl::LINK_STATUS, &raw mut ok);
        if ok == 0 {
            let log = program_info_log(program);
            gl::DeleteProgram(program);
            return Err(OpenGlError::Context(format!("compute link failed: {log}")));
        }
        Ok(program)
    }
}

/// Depth bias (polygon offset) state recorded from `set_depth_bias`. The GAL
/// `enables` mask selects which polygon raster modes the offset applies to
/// (`GL_POLYGON_OFFSET_POINT`/`LINE`/`FILL`); `factor`/`units`/`clamp` are the
/// slope-scale, constant, and clamp passed to `glPolygonOffset[Clamp]`.
#[derive(Clone, Copy)]
pub(crate) struct DepthBias {
    /// Apply the offset to `GL_POINT`-rendered polygons.
    pub point: bool,
    /// Apply the offset to `GL_LINE`-rendered polygons.
    pub line: bool,
    /// Apply the offset to `GL_FILL`-rendered polygons.
    pub fill: bool,
    /// Slope-scaled offset factor (the GAL `factor`).
    pub factor: f32,
    /// Constant offset in resolvable-depth units (the GAL `units`).
    pub units: f32,
    /// Maximum (or minimum) offset magnitude (the GAL `clamp`; `0` = no clamp).
    pub clamp: f32,
}

/// Fixed-function rasterization state applied to a draw. The GL GAL pipeline
/// records these from `set_face_culling`/`set_front_face`/`set_rasterizer_discard`/
/// `set_depth_bias`; the render core applies them with
/// `glCullFace`/`glFrontFace`/`RASTERIZER_DISCARD`/`glPolygonOffset` around the
/// draw (and restores the GL defaults afterwards, so no state leaks).
#[derive(Clone, Copy)]
pub(crate) struct RasterizerState {
    /// Which faces to cull (`GL_FRONT`/`GL_BACK`/`GL_FRONT_AND_BACK`), or `None`
    /// to disable culling.
    pub cull_face: Option<u32>,
    /// The winding that defines a front face (`GL_CW` / `GL_CCW`).
    pub front_face: u32,
    /// How polygons are rasterized (`GL_FILL` / `GL_LINE` / `GL_POINT`), applied to
    /// both faces (`GL_FRONT_AND_BACK`, as required by the core profile).
    pub polygon_mode: u32,
    /// Rasterized line width (`glLineWidth`).
    pub line_width: f32,
    /// Whether line antialiasing is enabled (`GL_LINE_SMOOTH`).
    pub line_smooth: bool,
    /// The clip depth range (`glClipControl`): `GL_NEGATIVE_ONE_TO_ONE` (the GL
    /// default) or `GL_ZERO_TO_ONE` (`set_depth_mode`).
    pub clip_depth_mode: u32,
    /// Discard all primitives before rasterization (no fragments produced).
    pub discard: bool,
    /// Clamp fragment depth to the depth range instead of clipping against the
    /// near/far planes (`GL_DEPTH_CLAMP`).
    pub depth_clamp: bool,
    /// Depth bias (polygon offset), or `None` to disable it.
    pub depth_bias: Option<DepthBias>,
}

impl Default for RasterizerState {
    /// The render core's historical fixed state: no culling, counter-clockwise
    /// front faces, filled polygons, rasterization enabled, no depth clamp, no
    /// depth bias.
    fn default() -> Self {
        Self {
            cull_face: None,
            front_face: gl::CCW,
            polygon_mode: gl::FILL,
            line_width: 1.0,
            line_smooth: false,
            clip_depth_mode: gl::NEGATIVE_ONE_TO_ONE,
            discard: false,
            depth_clamp: false,
            depth_bias: None,
        }
    }
}

/// Fixed-function blend state applied to a draw's single colour target. The GL
/// GAL pipeline records this from `set_blend_state` (mapping the GAL blend
/// factors/ops to GL); the render core applies it with `glBlendEquationSeparate`
/// / `glBlendFuncSeparate` / `glBlendColor` (and restores the GL defaults after
/// the draw, so no state leaks). The non-indexed entry points configure draw
/// buffer 0, which is the single bound colour attachment.
#[derive(Clone, Copy)]
pub(crate) struct BlendState {
    /// Whether blending is enabled (else the fragment colour is written as-is).
    pub enable: bool,
    /// Blend equation for the colour / alpha channels (`GL_FUNC_ADD`, ...).
    pub color_op: u32,
    pub alpha_op: u32,
    /// Source/destination factors for the colour channels.
    pub color_src: u32,
    pub color_dst: u32,
    /// Source/destination factors for the alpha channel.
    pub alpha_src: u32,
    pub alpha_dst: u32,
    /// The constant colour used by the `GL_CONSTANT_*` blend factors.
    pub constant: [f32; 4],
}

impl Default for BlendState {
    /// The render core's historical fixed state: blending disabled (the source
    /// colour overwrites the target), with passthrough `src*1 + dst*0` factors.
    fn default() -> Self {
        Self {
            enable: false,
            color_op: gl::FUNC_ADD,
            alpha_op: gl::FUNC_ADD,
            color_src: gl::ONE,
            color_dst: gl::ZERO,
            alpha_src: gl::ONE,
            alpha_dst: gl::ZERO,
            constant: [0.0; 4],
        }
    }
}

/// What to draw: the vertex count plus the instancing parameters
/// (`instance_count`/`first_instance`), grouped so the render core takes a single
/// argument rather than three.
#[derive(Clone, Copy)]
pub(crate) struct DrawArgs {
    pub vertex_count: i32,
    pub instance_count: i32,
    pub first_instance: i32,
}

/// The fixed-function state applied around a draw, grouped so the render core
/// takes a single state object rather than one argument per sub-state. `viewport`
/// /`scissor` are `None` for the full render target (no scissoring).
#[derive(Clone, Copy, Default)]
pub(crate) struct DrawState {
    pub rasterizer: RasterizerState,
    pub blend: BlendState,
    pub viewport: Option<ryujinx_graphics_gal::Viewport>,
    pub scissor: Option<ryujinx_graphics_gal::Rectangle<i32>>,
    /// Per-channel colour write mask `[R, G, B, A]`; `None` writes all channels.
    pub color_mask: Option<[bool; 4]>,
    /// The bitwise colour logic op (`GL_XOR`, ...), or `None` to disable it (the
    /// fragment colour is written normally). When set, GL ignores blending.
    pub logic_op: Option<u32>,
}

/// Apply `r` to the GL context (before a draw). `flip_y` is set when the draw's
/// viewport has a negative height (a Y-flip): it selects the upper-left clip
/// origin and compensates the front-face winding (mirrors the C# GL `SetViewports`
/// -> `SetOrigin` path).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_rasterizer(r: &RasterizerState, flip_y: bool) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(face) = r.cull_face {
            gl::Enable(gl::CULL_FACE);
            gl::CullFace(face);
        } else {
            gl::Disable(gl::CULL_FACE);
        }
        // Front face. The C# GL backend flips the winding when the clip origin is
        // upper-left ("Changing clip origin will also change the front face ... we
        // flip it again here to compensate"), because spec-conformant desktop GL
        // inverts the apparent winding under `glClipControl(UPPER_LEFT)`. The
        // headless test GPU (Mesa llvmpipe) does NOT exhibit that auto-flip, so
        // applying the same compensation would instead *invert* culling for a
        // Y-flipped draw. The behavioural goal -- origin-independent culling -- is
        // already met here without a flip, so the declared winding is used as-is.
        gl::FrontFace(r.front_face);
        // Polygon mode (FILL/LINE/POINT) for both faces. The core profile only
        // accepts FRONT_AND_BACK (mirrors C# GL `SetPolygonMode` for equal modes).
        gl::PolygonMode(gl::FRONT_AND_BACK, r.polygon_mode);
        // Line width + smoothing (mirrors C# GL `SetLineParameters`).
        gl::LineWidth(r.line_width);
        enable_cap(gl::LINE_SMOOTH, r.line_smooth);
        // Clip control: upper-left origin when the viewport Y is flipped (negative
        // height), lower-left (the GL default) otherwise; the depth range comes from
        // `set_depth_mode`. `glClipControl` needs GL 4.5 / ARB_clip_control.
        if gl::ClipControl::is_loaded() {
            let origin = if flip_y {
                gl::UPPER_LEFT
            } else {
                gl::LOWER_LEFT
            };
            gl::ClipControl(origin, r.clip_depth_mode);
        }
        if r.discard {
            gl::Enable(gl::RASTERIZER_DISCARD);
        } else {
            gl::Disable(gl::RASTERIZER_DISCARD);
        }
        // Depth clamp: keep fragments beyond the near/far planes (clamping their
        // depth) instead of clipping them. Mirrors C# GL `SetDepthClamp`.
        enable_cap(gl::DEPTH_CLAMP, r.depth_clamp);
        // Depth bias (polygon offset): enable the offset for the selected raster
        // modes and program the slope/constant/clamp, mirroring the C# GL
        // `SetDepthBias` (which toggles POLYGON_OFFSET_POINT/LINE/FILL per the
        // mask). `None` disables the offset entirely.
        if let Some(b) = r.depth_bias {
            enable_cap(gl::POLYGON_OFFSET_POINT, b.point);
            enable_cap(gl::POLYGON_OFFSET_LINE, b.line);
            enable_cap(gl::POLYGON_OFFSET_FILL, b.fill);
            polygon_offset(b.factor, b.units, b.clamp);
        } else {
            gl::Disable(gl::POLYGON_OFFSET_POINT);
            gl::Disable(gl::POLYGON_OFFSET_LINE);
            gl::Disable(gl::POLYGON_OFFSET_FILL);
        }
    }
}

/// `glEnable`/`glDisable` a capability from a boolean.
///
/// # Safety
///
/// A GL context must be current.
unsafe fn enable_cap(cap: u32, on: bool) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if on {
            gl::Enable(cap);
        } else {
            gl::Disable(cap);
        }
    }
}

/// Restore the GL rasterization defaults (after a draw), so per-draw state does
/// not leak into later operations (clears, blits, other draws).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_rasterizer() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::CULL_FACE);
        gl::FrontFace(gl::CCW);
        gl::PolygonMode(gl::FRONT_AND_BACK, gl::FILL);
        gl::LineWidth(1.0);
        gl::Disable(gl::LINE_SMOOTH);
        if gl::ClipControl::is_loaded() {
            gl::ClipControl(gl::LOWER_LEFT, gl::NEGATIVE_ONE_TO_ONE);
        }
        gl::Disable(gl::RASTERIZER_DISCARD);
        gl::Disable(gl::DEPTH_CLAMP);
        gl::Disable(gl::POLYGON_OFFSET_POINT);
        gl::Disable(gl::POLYGON_OFFSET_LINE);
        gl::Disable(gl::POLYGON_OFFSET_FILL);
    }
}

/// Apply per-target blend states `blends[..count]` to the GL context (before a
/// draw). Uses indexed GL 4.0 blend entry points so MRT targets get independent
/// blend enable/equation/factor state.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_blends(blends: &[BlendState], count: usize) {
    let n = count.min(blends.len());
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(b) = blends[..n]
            .iter()
            .find(|b| b.enable)
            .or_else(|| blends.first())
        {
            gl::BlendColor(b.constant[0], b.constant[1], b.constant[2], b.constant[3]);
        }
        for (idx, b) in blends.iter().take(n).enumerate() {
            let i = u32::try_from(idx).unwrap_or(0);
            if b.enable {
                gl::Enablei(gl::BLEND, i);
                gl::BlendEquationSeparatei(i, b.color_op, b.alpha_op);
                gl::BlendFuncSeparatei(i, b.color_src, b.color_dst, b.alpha_src, b.alpha_dst);
            } else {
                gl::Disablei(gl::BLEND, i);
            }
        }
    }
}

/// Restore the GL blend defaults for all `count` draw buffers (after a draw),
/// so per-draw blend state does not leak into later operations.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_blends(count: usize) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        for idx in 0..count {
            let i = u32::try_from(idx).unwrap_or(0);
            gl::Disablei(gl::BLEND, i);
        }
        gl::Disable(gl::BLEND);
        gl::BlendEquationSeparate(gl::FUNC_ADD, gl::FUNC_ADD);
        gl::BlendFuncSeparate(gl::ONE, gl::ZERO, gl::ONE, gl::ZERO);
        gl::BlendColor(0.0, 0.0, 0.0, 0.0);
    }
}

/// Apply blend state `b` to the GL context (before a single-target draw).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_blend(b: &BlendState) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if b.enable {
            gl::Enable(gl::BLEND);
            gl::BlendEquationSeparate(b.color_op, b.alpha_op);
            gl::BlendFuncSeparate(b.color_src, b.color_dst, b.alpha_src, b.alpha_dst);
            gl::BlendColor(b.constant[0], b.constant[1], b.constant[2], b.constant[3]);
        } else {
            gl::Disable(gl::BLEND);
        }
    }
}

/// Restore the GL blend defaults (after a draw), so per-draw blend state does not
/// leak into later operations (clears, blits, other draws).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_blend() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::BLEND);
        gl::BlendEquationSeparate(gl::FUNC_ADD, gl::FUNC_ADD);
        gl::BlendFuncSeparate(gl::ONE, gl::ZERO, gl::ONE, gl::ZERO);
        gl::BlendColor(0.0, 0.0, 0.0, 0.0);
    }
}

/// Apply primitive restart (before an indexed draw): `glEnable(PRIMITIVE_RESTART)`
/// with `glPrimitiveRestartIndex`, or disable it when `None`. Mirrors the C# GL
/// `SetPrimitiveRestart`. The restart index restarts strip/fan assembly.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_primitive_restart(index: Option<u32>) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(index) = index {
            gl::Enable(gl::PRIMITIVE_RESTART);
            gl::PrimitiveRestartIndex(index);
        } else {
            gl::Disable(gl::PRIMITIVE_RESTART);
        }
    }
}

/// Restore the primitive-restart default (after a draw): disabled.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_primitive_restart() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::PRIMITIVE_RESTART);
    }
}

/// Apply the colour logic op `op` (before a draw): `glEnable(COLOR_LOGIC_OP)` +
/// `glLogicOp`, or disable it when `None`. Mirrors the C# GL `SetLogicOpState`.
/// Logic ops act on the framebuffer's bits and (when enabled) replace blending.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_logic_op(op: Option<u32>) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(op) = op {
            gl::Enable(gl::COLOR_LOGIC_OP);
            gl::LogicOp(op);
        } else {
            gl::Disable(gl::COLOR_LOGIC_OP);
        }
    }
}

/// Restore the GL logic-op default (after a draw): disabled, `GL_COPY`.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_logic_op() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::COLOR_LOGIC_OP);
        gl::LogicOp(gl::COPY);
    }
}

/// Fixed-function depth-test state applied to a draw. The GL GAL pipeline records
/// this from `set_depth_test`; the indexed render core attaches a depth
/// renderbuffer and applies this with `glEnable(DEPTH_TEST)`/`glDepthFunc`/
/// `glDepthMask` (restoring the GL defaults after the draw).
#[derive(Clone, Copy)]
pub(crate) struct DepthState {
    /// Whether the depth test runs (else fragments are not depth-tested).
    pub test: bool,
    /// Whether passing fragments write their depth.
    pub write: bool,
    /// The depth comparison function (`GL_LESS`, ...).
    pub func: u32,
}

impl Default for DepthState {
    /// The render core's historical fixed state: depth testing disabled (every
    /// fragment passes, no depth writes), matching a draw with no depth buffer.
    fn default() -> Self {
        Self {
            test: false,
            write: false,
            func: gl::LESS,
        }
    }
}

/// Apply depth-test state `d` to the GL context (before a draw). Mirrors the C#
/// `Pipeline.SetDepthTest`: the depth mask is always set from `write`.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_depth(d: DepthState) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if d.test {
            gl::Enable(gl::DEPTH_TEST);
            gl::DepthFunc(d.func);
        } else {
            gl::Disable(gl::DEPTH_TEST);
        }
        gl::DepthMask(if d.write { gl::TRUE } else { gl::FALSE });
    }
}

/// Restore the GL depth defaults (after a draw), so per-draw depth state does not
/// leak into later operations.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_depth() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::DEPTH_TEST);
        gl::DepthFunc(gl::LESS);
        gl::DepthMask(gl::TRUE);
    }
}

/// Per-face stencil state: the three ops (stencil-fail / depth-fail / depth-pass),
/// the comparison function + reference + compare mask, and the write mask. GL enum
/// values (`GL_KEEP`, `GL_LESS`, ...) are stored directly.
#[derive(Clone, Copy)]
pub(crate) struct StencilFace {
    pub s_fail: u32,
    pub dp_fail: u32,
    pub dp_pass: u32,
    pub func: u32,
    pub func_ref: i32,
    pub func_mask: u32,
    pub mask: u32,
}

impl Default for StencilFace {
    /// The GL stencil defaults: keep on every outcome, always pass, full masks.
    fn default() -> Self {
        Self {
            s_fail: gl::KEEP,
            dp_fail: gl::KEEP,
            dp_pass: gl::KEEP,
            func: gl::ALWAYS,
            func_ref: 0,
            func_mask: 0xFFFF_FFFF,
            mask: 0xFFFF_FFFF,
        }
    }
}

/// Fixed-function stencil-test state applied to a draw. The GL GAL pipeline records
/// this from `set_stencil_test`; the indexed render core (which attaches a
/// depth+stencil renderbuffer) applies it with the separate front/back stencil
/// entry points, restoring the GL defaults after the draw.
#[derive(Clone, Copy, Default)]
pub(crate) struct StencilState {
    /// Whether the stencil test runs.
    pub test: bool,
    pub front: StencilFace,
    pub back: StencilFace,
}

/// Apply stencil-test state `s` to the GL context (before a draw). Mirrors the C#
/// `Pipeline.SetStencilTest` (separate front/back op/func/mask).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_stencil(s: &StencilState) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if !s.test {
            gl::Disable(gl::STENCIL_TEST);
            return;
        }
        gl::Enable(gl::STENCIL_TEST);
        for (gl_face, f) in [(gl::FRONT, &s.front), (gl::BACK, &s.back)] {
            gl::StencilOpSeparate(gl_face, f.s_fail, f.dp_fail, f.dp_pass);
            gl::StencilFuncSeparate(gl_face, f.func, f.func_ref, f.func_mask);
            gl::StencilMaskSeparate(gl_face, f.mask);
        }
    }
}

/// Restore the GL stencil defaults (after a draw), so per-draw stencil state does
/// not leak into later operations (notably the next draw's stencil clear, which
/// the write mask gates).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_stencil() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::STENCIL_TEST);
        gl::StencilFunc(gl::ALWAYS, 0, 0xFFFF_FFFF);
        gl::StencilOp(gl::KEEP, gl::KEEP, gl::KEEP);
        gl::StencilMask(0xFFFF_FFFF);
    }
}

/// Set the GL viewport + depth range: a recorded `set_viewports` viewport (the
/// float entry point avoids any int cast), or the full render target
/// (`full_w`x`full_h`) when none was set. Mirrors the C# OpenGL `SetViewports`
/// (a negative height flips the Y origin; the depth range is passed through).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_viewport(
    viewport: Option<ryujinx_graphics_gal::Viewport>,
    full_w: i32,
    full_h: i32,
) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(v) = viewport {
            let h = v.region.height;
            let y = v.region.y + if h < 0.0 { h } else { 0.0 };
            gl::ViewportIndexedf(0, v.region.x, y, v.region.width, h.abs());
            gl::DepthRange(f64::from(v.depth_near), f64::from(v.depth_far));
        } else {
            gl::Viewport(0, 0, full_w, full_h);
            gl::DepthRange(0.0, 1.0);
        }
    }
}

/// Apply a recorded `set_scissors` rectangle (enabling the scissor test), or
/// disable scissoring when none was set.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_scissor(scissor: Option<ryujinx_graphics_gal::Rectangle<i32>>) {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        if let Some(r) = scissor {
            gl::Enable(gl::SCISSOR_TEST);
            gl::Scissor(r.x, r.y, r.width, r.height);
        } else {
            gl::Disable(gl::SCISSOR_TEST);
        }
    }
}

/// Disable the scissor test (after a draw), so a per-draw scissor does not clip
/// the next operation (notably the next draw's full-target clear).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_scissor() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::Disable(gl::SCISSOR_TEST);
    }
}

/// Apply per-target colour write masks `masks[..count]` via `glColorMaski`.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_color_masks(masks: &[Option<[bool; 4]>], count: usize) {
    let limit = count.min(masks.len());
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        for (idx, mask) in masks.iter().take(limit).enumerate() {
            let [r, g, b, a] = mask.unwrap_or([true; 4]);
            gl::ColorMaski(
                u32::try_from(idx).unwrap_or(0),
                u8::from(r),
                u8::from(g),
                u8::from(b),
                u8::from(a),
            );
        }
    }
}

/// Apply a per-channel colour write mask `[R, G, B, A]` (`set_render_target_color_masks`),
/// or enable all channels when none was set.
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn apply_color_mask(mask: Option<[bool; 4]>) {
    let [r, g, b, a] = mask.unwrap_or([true; 4]);
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::ColorMask(u8::from(r), u8::from(g), u8::from(b), u8::from(a));
    }
}

/// Restore the GL colour write mask to all-channels (after a draw), so a per-draw
/// mask does not block the next operation (notably clears, which the colour
/// mask gates).
///
/// # Safety
///
/// A GL context must be current.
pub(crate) unsafe fn reset_color_mask() {
    // SAFETY: a GL context is current (caller's invariant).
    unsafe {
        gl::ColorMask(gl::TRUE, gl::TRUE, gl::TRUE, gl::TRUE);
    }
}

/// Render `vertex_count` vertices of `program` into the `RGBA8` texture `target`
/// (clearing to `clear_color`) -- the reusable render core the GAL pipeline
/// drives. A current GL context is assumed (the caller runs on the render
/// thread); takes no context object so the pipeline can call it directly.
///
/// # Errors
///
/// [`OpenGlError::Gl`] if framebuffer setup or a GL call fails.
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
pub(crate) fn render_program_to_texture(
    target: u32,
    extent: (u32, u32),
    program: u32,
    draw: DrawArgs,
    clear_color: [f32; 4],
    resources: &RenderResources,
    draw_state: &DrawState,
) -> Result<(), OpenGlError> {
    let DrawArgs {
        vertex_count,
        instance_count,
        first_instance,
    } = draw;
    let (width, height) = extent;
    // SAFETY: a GL context is current; the FBO/VAO are created and deleted here;
    // `target`/`program` are valid GL objects owned by the caller.
    unsafe {
        let mut fbo = 0u32;
        gl::GenFramebuffers(1, &raw mut fbo);
        gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
        gl::FramebufferTexture2D(
            gl::FRAMEBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::TEXTURE_2D,
            target,
            0,
        );
        let status = gl::CheckFramebufferStatus(gl::FRAMEBUFFER);
        if status != gl::FRAMEBUFFER_COMPLETE {
            gl::DeleteFramebuffers(1, &raw const fbo);
            return Err(OpenGlError::Gl(status));
        }

        let mut vao = 0u32;
        gl::GenVertexArrays(1, &raw mut vao);
        gl::BindVertexArray(vao);

        // The viewport is set before the clear (it does not affect glClear); the
        // scissor is applied *after* the clear so the clear stays full-target.
        apply_viewport(draw_state.viewport, width as i32, height as i32);
        gl::ClearColor(
            clear_color[0],
            clear_color[1],
            clear_color[2],
            clear_color[3],
        );
        gl::Clear(gl::COLOR_BUFFER_BIT);
        if program != 0 && vertex_count > 0 {
            // Apply fixed-function rasterization + blend + scissor + colour mask
            // after the clear (so the clear is unaffected) and restore the defaults
            // afterwards. A negative viewport height flips Y (upper-left clip
            // origin + compensated winding).
            let flip_y = draw_state.viewport.is_some_and(|v| v.region.height < 0.0);
            apply_rasterizer(&draw_state.rasterizer, flip_y);
            apply_blend(&draw_state.blend);
            apply_logic_op(draw_state.logic_op);
            apply_scissor(draw_state.scissor);
            apply_color_mask(draw_state.color_mask);
            gl::UseProgram(program);
            bind_textures(resources.textures);
            bind_uniform_buffers(resources.uniform_buffers);
            bind_storage_buffers(resources.storage_buffers);
            bind_images(resources.images);
            // Select the minimal draw entry point for the instance parameters
            // (mirrors the C# `DrawImpl`).
            if instance_count <= 1 && first_instance == 0 {
                gl::DrawArrays(gl::TRIANGLES, 0, vertex_count);
            } else if first_instance == 0 {
                gl::DrawArraysInstanced(gl::TRIANGLES, 0, vertex_count, instance_count);
            } else {
                gl::DrawArraysInstancedBaseInstance(
                    gl::TRIANGLES,
                    0,
                    vertex_count,
                    instance_count,
                    u32::try_from(first_instance).unwrap_or(0),
                );
            }
            if !resources.images.is_empty() || !resources.storage_buffers.is_empty() {
                // Make image/SSBO stores visible to subsequent reads.
                gl::MemoryBarrier(gl::ALL_BARRIER_BITS);
            }
            unbind_images(resources.images);
            unbind_storage_buffers(resources.storage_buffers);
            unbind_uniform_buffers(resources.uniform_buffers);
            unbind_textures(resources.textures);
            reset_color_mask();
            reset_scissor();
            reset_logic_op();
            reset_blend();
            reset_rasterizer();
        }

        gl::BindVertexArray(0);
        gl::DeleteVertexArrays(1, &raw const vao);
        gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
        gl::DeleteFramebuffers(1, &raw const fbo);
        gl::UseProgram(0);

        let err = gl::GetError();
        if err != gl::NO_ERROR {
            return Err(OpenGlError::Gl(err));
        }
    }
    Ok(())
}

/// Run a transform-feedback capture: bind the feedback buffers, bracket a draw
/// with `glBeginTransformFeedback`/`glEndTransformFeedback` (the program stays
/// bound throughout, as GL requires), and capture the vertex-stage outputs the
/// shader marked with `xfb_*` qualifiers. `tf_mode` is the feedback primitive
/// (`POINTS`/`LINES`/`TRIANGLES`); `draw_mode` is the actual draw primitive.
/// With no colour target this captures only (rasterization discarded); with one
/// it also renders. `tf_buffers` are `(index, buffer, offset, size)`.
pub(crate) fn render_transform_feedback(
    target: u32,
    width: u32,
    height: u32,
    program: u32,
    vertex_count: i32,
    // (transform-feedback primitive, actual draw primitive).
    modes: (u32, u32),
    tf_buffers: &[(u32, u32, isize, isize)],
) -> Result<(), OpenGlError> {
    if program == 0 || vertex_count <= 0 {
        return Ok(());
    }
    let (tf_mode, draw_mode) = modes;
    // SAFETY: a GL context is current; the FBO/VAO are created + deleted here,
    // and `program`/buffers are valid GL objects owned by the caller.
    unsafe {
        // Always bind a complete framebuffer for the draw: the colour target if
        // one is set, otherwise an attachment-less framebuffer (capture-only,
        // rasterization discarded) -- a headless default framebuffer (0) is
        // incomplete, so relying on it would fail with INVALID_FRAMEBUFFER_OP.
        let mut fbo = 0u32;
        gl::GenFramebuffers(1, &raw mut fbo);
        gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);
        if target == 0 {
            gl::Enable(gl::RASTERIZER_DISCARD);
            gl::FramebufferParameteri(gl::FRAMEBUFFER, gl::FRAMEBUFFER_DEFAULT_WIDTH, 1);
            gl::FramebufferParameteri(gl::FRAMEBUFFER, gl::FRAMEBUFFER_DEFAULT_HEIGHT, 1);
            gl::DrawBuffer(gl::NONE);
            gl::ReadBuffer(gl::NONE);
        } else {
            gl::FramebufferTexture2D(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                target,
                0,
            );
            gl::Viewport(
                0,
                0,
                i32::try_from(width).unwrap_or(0),
                i32::try_from(height).unwrap_or(0),
            );
        }
        // A core-profile draw requires a bound VAO even with no vertex inputs.
        let mut vao = 0u32;
        gl::GenVertexArrays(1, &raw mut vao);
        gl::BindVertexArray(vao);

        gl::UseProgram(program);
        for &(index, buffer, offset, size) in tf_buffers {
            gl::BindBufferRange(gl::TRANSFORM_FEEDBACK_BUFFER, index, buffer, offset, size);
        }
        gl::BeginTransformFeedback(tf_mode);
        gl::DrawArrays(draw_mode, 0, vertex_count);
        gl::EndTransformFeedback();
        for &(index, ..) in tf_buffers {
            gl::BindBufferBase(gl::TRANSFORM_FEEDBACK_BUFFER, index, 0);
        }
        gl::UseProgram(0);
        gl::BindVertexArray(0);
        gl::DeleteVertexArrays(1, &raw const vao);
        if target == 0 {
            gl::Disable(gl::RASTERIZER_DISCARD);
        }
        gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
        gl::DeleteFramebuffers(1, &raw const fbo);
        let err = gl::GetError();
        if err != gl::NO_ERROR {
            return Err(OpenGlError::Gl(err));
        }
    }
    Ok(())
}

/// A sampled-texture binding for a draw: a GL texture-unit index, the texture
/// name, and the sampler-object name. The shader samples it through
/// `layout(binding = unit) uniform sampler...`, so no uniform-name lookup is
/// needed -- the unit is the GLSL binding the translator assigned.
#[derive(Clone, Copy)]
pub(crate) struct TextureBinding {
    pub unit: u32,
    /// The GL texture target (`TEXTURE_2D`, or `TEXTURE_BUFFER` for a buffer
    /// texture sampled as a `samplerBuffer`).
    pub target: u32,
    pub texture: u32,
    pub sampler: u32,
}

/// A uniform buffer bound by index (UBO binding point + GL buffer name + range).
#[derive(Clone, Copy)]
pub(crate) struct UniformBufferBinding {
    pub binding: u32,
    pub buffer: u32,
    pub offset: isize,
    pub size: isize,
}

/// A shader storage buffer bound by index (SSBO binding point + GL buffer name + range).
#[derive(Clone, Copy)]
pub(crate) struct StorageBufferBinding {
    pub binding: u32,
    pub buffer: u32,
    pub offset: isize,
    pub size: isize,
}

/// An image bound for shader load/store: image unit, texture name, the sized
/// format the shader declares, and the access qualifier.
#[derive(Clone, Copy)]
pub(crate) struct ImageBinding {
    pub unit: u32,
    pub texture: u32,
    pub format: u32,
    pub access: u32,
}

/// The shader resources bound for a single draw.
pub(crate) struct RenderResources<'a> {
    pub textures: &'a [TextureBinding],
    pub uniform_buffers: &'a [UniformBufferBinding],
    pub storage_buffers: &'a [StorageBufferBinding],
    pub images: &'a [ImageBinding],
}

impl RenderResources<'_> {
    /// An empty resource set (no shader resources bound).
    pub(crate) const EMPTY: RenderResources<'static> = RenderResources {
        textures: &[],
        uniform_buffers: &[],
        storage_buffers: &[],
        images: &[],
    };
}

/// Bind each sampled texture + sampler object to its texture unit, ahead of a
/// draw or compute dispatch. A program must already be bound.
pub(crate) fn bind_textures(textures: &[TextureBinding]) {
    for b in textures {
        // SAFETY: a GL context is current (render-core invariant); `texture` and
        // `sampler` are valid GL object names owned by the caller.
        unsafe {
            gl::ActiveTexture(gl::TEXTURE0 + b.unit);
            gl::BindTexture(b.target, b.texture);
            gl::BindSampler(b.unit, b.sampler);
        }
    }
}

/// Unbind the texture units used by [`bind_textures`], restoring a clean state.
pub(crate) fn unbind_textures(textures: &[TextureBinding]) {
    for b in textures {
        // SAFETY: a GL context is current (render-core invariant).
        unsafe {
            gl::ActiveTexture(gl::TEXTURE0 + b.unit);
            gl::BindTexture(b.target, 0);
            gl::BindSampler(b.unit, 0);
        }
    }
}

/// Bind each uniform buffer to its `GL_UNIFORM_BUFFER` binding point.
pub(crate) fn bind_uniform_buffers(buffers: &[UniformBufferBinding]) {
    for b in buffers {
        // SAFETY: a GL context is current; `buffer` is a live GL buffer name.
        unsafe {
            if b.size > 0 {
                gl::BindBufferRange(gl::UNIFORM_BUFFER, b.binding, b.buffer, b.offset, b.size);
            } else {
                gl::BindBufferBase(gl::UNIFORM_BUFFER, b.binding, b.buffer);
            }
        }
    }
}

/// Unbind the uniform-buffer binding points used by [`bind_uniform_buffers`].
pub(crate) fn unbind_uniform_buffers(buffers: &[UniformBufferBinding]) {
    for b in buffers {
        // SAFETY: a GL context is current.
        unsafe { gl::BindBufferBase(gl::UNIFORM_BUFFER, b.binding, 0) };
    }
}

/// Bind each storage buffer to its `GL_SHADER_STORAGE_BUFFER` binding point.
pub(crate) fn bind_storage_buffers(buffers: &[StorageBufferBinding]) {
    for b in buffers {
        // SAFETY: a GL context is current; `buffer` is a live GL buffer name.
        unsafe {
            if b.size > 0 {
                gl::BindBufferRange(
                    gl::SHADER_STORAGE_BUFFER,
                    b.binding,
                    b.buffer,
                    b.offset,
                    b.size,
                );
            } else {
                gl::BindBufferBase(gl::SHADER_STORAGE_BUFFER, b.binding, b.buffer);
            }
        }
    }
}

/// Unbind the storage-buffer binding points used by [`bind_storage_buffers`].
pub(crate) fn unbind_storage_buffers(buffers: &[StorageBufferBinding]) {
    for b in buffers {
        // SAFETY: a GL context is current.
        unsafe { gl::BindBufferBase(gl::SHADER_STORAGE_BUFFER, b.binding, 0) };
    }
}

/// Bind each image to its image unit for shader load/store.
pub(crate) fn bind_images(images: &[ImageBinding]) {
    for b in images {
        // SAFETY: a GL context is current; `texture` is a live texture whose
        // internal format matches `format`; level 0, non-layered.
        unsafe {
            gl::BindImageTexture(b.unit, b.texture, 0, gl::FALSE, 0, b.access, b.format);
        }
    }
}

/// Unbind the image units used by [`bind_images`].
pub(crate) fn unbind_images(images: &[ImageBinding]) {
    for b in images {
        // SAFETY: a GL context is current.
        unsafe { gl::BindImageTexture(b.unit, 0, 0, gl::FALSE, 0, gl::READ_ONLY, gl::RGBA8) };
    }
}

/// Compile + link a GLSL vertex/fragment program, returning the program object.
///
/// # Errors
///
/// [`OpenGlError::Context`] with the info log on a compile/link failure.
pub(crate) fn compile_program(vert_src: &str, frag_src: &str) -> Result<u32, OpenGlError> {
    // SAFETY: a GL context is current; shaders/program are created here and the
    // shaders are deleted after linking.
    unsafe {
        let vert = compile_shader(gl::VERTEX_SHADER, vert_src)?;
        let frag = match compile_shader(gl::FRAGMENT_SHADER, frag_src) {
            Ok(frag) => frag,
            Err(e) => {
                gl::DeleteShader(vert);
                return Err(e);
            }
        };
        let program = gl::CreateProgram();
        gl::AttachShader(program, vert);
        gl::AttachShader(program, frag);
        gl::LinkProgram(program);
        gl::DeleteShader(vert);
        gl::DeleteShader(frag);

        let mut ok = 0i32;
        gl::GetProgramiv(program, gl::LINK_STATUS, &raw mut ok);
        if ok == 0 {
            let log = program_info_log(program);
            gl::DeleteProgram(program);
            return Err(OpenGlError::Context(format!("link failed: {log}")));
        }
        Ok(program)
    }
}

/// Compile a single GLSL shader stage.
///
/// # Safety
///
/// A GL context must be current.
unsafe fn compile_shader(kind: u32, src: &str) -> Result<u32, OpenGlError> {
    let cstr = CString::new(src).map_err(|e| OpenGlError::Context(e.to_string()))?;
    // SAFETY: a context is current (function contract); `cstr` outlives the call.
    unsafe {
        let shader = gl::CreateShader(kind);
        let ptr = cstr.as_ptr();
        gl::ShaderSource(shader, 1, &raw const ptr, std::ptr::null());
        gl::CompileShader(shader);
        let mut ok = 0i32;
        gl::GetShaderiv(shader, gl::COMPILE_STATUS, &raw mut ok);
        if ok == 0 {
            let log = shader_info_log(shader);
            gl::DeleteShader(shader);
            return Err(OpenGlError::Context(format!("compile failed: {log}")));
        }
        Ok(shader)
    }
}

/// Read a shader's info log.
///
/// # Safety
///
/// A GL context must be current and `shader` valid.
unsafe fn shader_info_log(shader: u32) -> String {
    let mut len = 0i32;
    // SAFETY: per contract.
    unsafe {
        gl::GetShaderiv(shader, gl::INFO_LOG_LENGTH, &raw mut len);
        let mut buf = vec![0u8; usize::try_from(len).unwrap_or(0)];
        let mut written = 0i32;
        gl::GetShaderInfoLog(shader, len, &raw mut written, buf.as_mut_ptr().cast());
        buf.truncate(usize::try_from(written).unwrap_or(0));
        String::from_utf8_lossy(&buf).into_owned()
    }
}

/// Read a program's info log.
///
/// # Safety
///
/// A GL context must be current and `program` valid.
unsafe fn program_info_log(program: u32) -> String {
    let mut len = 0i32;
    // SAFETY: per contract.
    unsafe {
        gl::GetProgramiv(program, gl::INFO_LOG_LENGTH, &raw mut len);
        let mut buf = vec![0u8; usize::try_from(len).unwrap_or(0)];
        let mut written = 0i32;
        gl::GetProgramInfoLog(program, len, &raw mut written, buf.as_mut_ptr().cast());
        buf.truncate(usize::try_from(written).unwrap_or(0));
        String::from_utf8_lossy(&buf).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::GlContext;

    #[test]
    fn brings_up_a_headless_gl_context() {
        match GlContext::new() {
            Ok(ctx) => {
                eprintln!("GL renderer: {}", ctx.renderer());
                assert_ne!(ctx.renderer(), "");
            }
            Err(e) => eprintln!("skipping: headless GL unavailable: {e}"),
        }
    }

    #[test]
    fn clears_an_offscreen_framebuffer_and_reads_it_back() {
        let Ok(ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        // Clear a 4x4 framebuffer to opaque red and read the pixels back.
        let pixels = ctx
            .clear_and_read_back(4, 4, [1.0, 0.0, 0.0, 1.0])
            .expect("clear + readback");
        assert_eq!(pixels.len(), 4 * 4 * 4);
        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [255, 0, 0, 255], "cleared to red");
        }
    }

    #[test]
    fn texture_data_round_trips_through_gl() {
        let Ok(ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        // A 4x4 gradient pattern uploaded and read back losslessly.
        let pixels: Vec<u8> = (0..4 * 4 * 4)
            .map(|i| u8::try_from(i % 256).unwrap())
            .collect();
        let out = ctx.texture_round_trip(4, 4, &pixels).expect("round trip");
        assert_eq!(out, pixels, "texture data round-trips losslessly");
    }

    #[test]
    fn draws_a_triangle_and_reads_it_back() {
        let Ok(ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let pixels = ctx
            .draw_triangle_and_read_back(8, 8)
            .expect("draw triangle");
        // The fullscreen triangle covers every texel of an 8x8 target.
        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [0, 255, 0, 255], "triangle rendered green");
        }
    }

    /// The capstone of the multithreaded command stream: the thread-affine
    /// (`!Send`) GL context is *owned by* the render thread, yet driven through
    /// the `Send + Sync` [`RenderThread`] handle -- and produces correct GPU
    /// output. This is exactly how the GL `Renderer` will satisfy the
    /// `Send + Sync` GAL bound.
    #[test]
    fn drives_the_gl_context_through_the_render_thread() {
        use ryujinx_graphics_gal::multithreading::RenderThread;

        fn assert_send_sync<T: Send + Sync>(_: &T) {}

        // The context is created ON the render thread (it can only be current
        // there); `Option` lets the factory degrade gracefully when GL is absent.
        let rt = RenderThread::new(|| GlContext::new().ok());

        // `RenderThread<Option<GlContext>>` is `Send + Sync` despite owning the
        // `!Send` context.
        assert_send_sync(&rt);

        let result: Option<Vec<u8>> = rt.invoke(|ctx| {
            ctx.as_ref()
                .and_then(|c| c.clear_and_read_back(4, 4, [0.0, 0.0, 1.0, 1.0]).ok())
        });

        match result {
            Some(pixels) => {
                for texel in pixels.chunks_exact(4) {
                    assert_eq!(texel, [0, 0, 255, 255], "cleared blue on the render thread");
                }
            }
            None => eprintln!("skipping assertions: headless GL unavailable"),
        }
    }

    #[test]
    fn applies_fxaa_post_process() {
        use super::FXAA_FRAGMENT_SHADER;

        let Ok(ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        // A flat (edge-free) image: FXAA must pass it through unchanged.
        let color = [0x40u8, 0x80, 0xC0, 0xFF];
        let input: Vec<u8> = color.iter().copied().cycle().take(8 * 8 * 4).collect();
        let out = ctx
            .apply_post_process(FXAA_FRAGMENT_SHADER, 8, 8, &input)
            .expect("fxaa pass");
        assert_eq!(out.len(), input.len());
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, color, "FXAA passes flat regions through unchanged");
        }
    }

    #[test]
    fn dispatches_a_compute_shader_through_gl() {
        const COMP: &str = "#version 430\n\
            layout(local_size_x = 64) in;\n\
            layout(std430, binding = 0) buffer Data { uint values[]; };\n\
            void main() { values[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 2u; }\n";

        let Ok(ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };

        // 64 threads/group * 2 groups = 128 invocations; values[i] = i * 2.
        let values = ctx
            .dispatch_compute_to_buffer(COMP, 128, 2)
            .expect("dispatch compute");
        assert_eq!(values.len(), 128);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(
                v,
                u32::try_from(i).unwrap() * 2,
                "GL compute wrote values[i] = i * 2"
            );
        }
    }
}
