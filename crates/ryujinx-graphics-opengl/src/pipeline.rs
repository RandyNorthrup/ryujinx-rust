// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GL GAL `Pipeline`: accumulates render state and executes draws, clears,
//! blits, transform feedback, and compute dispatches against bound GL targets.
//!
//! Clears (`clear_render_target_color`, `clear_render_target_depth_stencil`)
//! execute immediately against the bound target texture(s) rather than wiping
//! targets on every draw, so multi-draw frames accumulate cleanly and depth /
//! stencil contents persist across draws in the guest's bound depth/stencil
//! texture. Both `draw` and `draw_indexed` share a single unified draw path
//! supporting up to 8 MRT colour targets, guest depth/stencil attachments,
//! multi-stream vertex buffers with divisors, UBOs/SSBOs/textures/images, and
//! full fixed-function state.
//!
//! State lives behind a `Mutex` (the GAL `Pipeline` trait is `Send + Sync`); in
//! practice it is only touched on the render thread, so there is no contention.

#![allow(clippy::wildcard_imports)] // The GAL Pipeline trait references many types.

use std::sync::{Arc, Mutex};

use ryujinx_graphics_gal::*;

use crate::buffer::GlBufferRegistry;
use crate::context::{
    BlendState, DepthBias, DepthState, ImageBinding, RasterizerState, StencilFace, StencilState,
    StorageBufferBinding, TextureBinding, UniformBufferBinding, apply_blends, apply_color_mask,
    apply_color_masks, apply_depth, apply_logic_op, apply_primitive_restart, apply_rasterizer,
    apply_scissor, apply_stencil, apply_viewport, bind_images, bind_storage_buffers, bind_textures,
    bind_uniform_buffers, render_transform_feedback, reset_blends, reset_color_mask, reset_depth,
    reset_logic_op, reset_primitive_restart, reset_rasterizer, reset_scissor, reset_stencil,
    unbind_images, unbind_storage_buffers, unbind_textures, unbind_uniform_buffers,
};
use crate::resources::{GlImageArray, GlTextureArray};
use crate::{GlCounterEvent, GlProgram, GlSampler, GlTexture};

/// Maximum simultaneous MRT colour attachments supported by the Switch GPU.
const MAX_RENDER_TARGETS: usize = 8;

/// Snapshot of one bound colour render target.
#[derive(Clone, Copy)]
struct BoundColorTarget {
    id: u32,
    width: u32,
    height: u32,
}

/// Snapshot of the bound depth/stencil target.
#[derive(Clone, Copy, Default)]
struct BoundDepthTarget {
    id: u32,
    width: u32,
    height: u32,
    attachment: u32,
    has_depth: bool,
    has_stencil: bool,
}

/// Draw mode passed to [`GlPipeline::execute_draw`].
#[derive(Clone, Copy)]
enum DrawKind {
    Arrays {
        first_vertex: i32,
        vertex_count: i32,
        instance_count: i32,
        first_instance: i32,
    },
    Indexed {
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    },
}

/// Accumulated draw state.
struct PipelineState {
    /// The bound program's GL name.
    program: u32,
    /// Bound colour render targets (up to `MAX_RENDER_TARGETS`), preserving sparse `None` slots.
    color_targets: Vec<Option<BoundColorTarget>>,
    /// Bound depth/stencil target (if any).
    depth_target: BoundDepthTarget,
    /// Sampled-texture bindings (texture unit + texture + sampler) applied on the
    /// next draw/dispatch. The unit is the GLSL `layout(binding = N)` slot.
    texture_bindings: Vec<TextureBinding>,
    /// Uniform-buffer (UBO) bindings applied on the next draw/dispatch.
    uniform_buffers: Vec<BufferAssignment>,
    /// Image (load/store) bindings applied on the next draw/dispatch.
    image_bindings: Vec<ImageBinding>,
    /// Transform-feedback capture buffers (bound at the next TF draw).
    tf_buffers: Vec<BufferRange>,
    /// Whether transform feedback is active (between begin/end).
    tf_active: bool,
    /// The primitive topology captured while transform feedback is active.
    tf_topology: Option<PrimitiveTopology>,
    /// Storage (SSBO) buffer bindings, applied on the next dispatch/draw.
    storage_buffers: Vec<BufferAssignment>,
    /// Vertex buffer bindings across all streams.
    vertex_buffers: Vec<VertexBufferDescriptor>,
    /// Vertex attribute descriptors.
    vertex_attribs: Vec<VertexAttribDescriptor>,
    /// The bound index buffer range + type, if any.
    index_buffer: Option<(BufferRange, IndexType)>,
    /// Primitive topology for the next draw (`None` = triangles).
    topology: Option<PrimitiveTopology>,
    /// Fixed-function rasterization state.
    rasterizer: RasterizerState,
    /// Per-target fixed-function blend states (0..8).
    blends: [BlendState; MAX_RENDER_TARGETS],
    /// Fixed-function depth-test state.
    depth: DepthState,
    /// Fixed-function stencil-test state.
    stencil: StencilState,
    /// The first viewport (`set_viewports`), applied to the next draw. `None`
    /// defaults to the full render target.
    viewport: Option<Viewport>,
    /// The first scissor rectangle (`set_scissors`), applied to the next draw/clear.
    /// `None` disables scissoring (the full render target).
    scissor: Option<Rectangle<i32>>,
    /// Per-target colour write masks `[R, G, B, A]` (`set_render_target_color_masks`).
    color_masks: [Option<[bool; 4]>; MAX_RENDER_TARGETS],
    /// The colour logic op (`set_logic_op_state`) applied to the next draw, or
    /// `None` to disable it.
    logic_op: Option<u32>,
    /// Primitive restart (`set_primitive_restart`): `Some(index)` enables strip/fan
    /// restart at that index, `None` disables it. Applied to indexed draws.
    primitive_restart: Option<u32>,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            program: 0,
            color_targets: Vec::new(),
            depth_target: BoundDepthTarget::default(),
            texture_bindings: Vec::new(),
            uniform_buffers: Vec::new(),
            image_bindings: Vec::new(),
            tf_buffers: Vec::new(),
            tf_active: false,
            tf_topology: None,
            storage_buffers: Vec::new(),
            vertex_buffers: Vec::new(),
            vertex_attribs: Vec::new(),
            index_buffer: None,
            topology: None,
            rasterizer: RasterizerState::default(),
            blends: [BlendState::default(); MAX_RENDER_TARGETS],
            depth: DepthState::default(),
            stencil: StencilState::default(),
            viewport: None,
            scissor: None,
            color_masks: [None; MAX_RENDER_TARGETS],
            logic_op: None,
            primitive_restart: None,
        }
    }
}

/// The GL command pipeline backed by an FBO render core.
pub struct GlPipeline {
    state: Mutex<PipelineState>,
    /// Shared buffer registry (so buffer ops resolve `BufferHandle`s to live
    /// GL buffers), shared with the owning `GlRenderer`.
    buffers: Arc<GlBufferRegistry>,
}

impl GlPipeline {
    /// Create a pipeline that resolves buffers through the renderer's `buffers`.
    #[must_use]
    pub fn new(buffers: Arc<GlBufferRegistry>) -> Self {
        Self {
            state: Mutex::new(PipelineState::default()),
            buffers,
        }
    }

    /// Resolve UBO assignments into GL buffer bindings with range offsets/sizes.
    fn resolve_ubos(&self, ubos: &[BufferAssignment]) -> Vec<UniformBufferBinding> {
        ubos.iter()
            .filter_map(|a| {
                self.buffers
                    .gl_id(a.range.handle)
                    .map(|buffer| UniformBufferBinding {
                        binding: u32::try_from(a.binding).unwrap_or(0),
                        buffer,
                        offset: isize::try_from(a.range.offset.max(0)).unwrap_or(0),
                        size: isize::try_from(a.range.size.max(0)).unwrap_or(0),
                    })
            })
            .collect()
    }

    /// Resolve SSBO assignments into GL buffer bindings with range offsets/sizes.
    fn resolve_ssbos(&self, ssbos: &[BufferAssignment]) -> Vec<StorageBufferBinding> {
        ssbos
            .iter()
            .filter_map(|a| {
                self.buffers
                    .gl_id(a.range.handle)
                    .map(|buffer| StorageBufferBinding {
                        binding: u32::try_from(a.binding).unwrap_or(0),
                        buffer,
                        offset: isize::try_from(a.range.offset.max(0)).unwrap_or(0),
                        size: isize::try_from(a.range.size.max(0)).unwrap_or(0),
                    })
            })
            .collect()
    }

    /// Execute a graphics draw (either non-indexed arrays or indexed elements)
    /// against all bound MRT colour targets and the guest's bound depth/stencil
    /// texture, preserving previous target contents (no implicit clear).
    #[allow(clippy::too_many_lines)]
    fn execute_draw(&self, kind: DrawKind) {
        let (
            program,
            color_targets,
            depth_target,
            textures,
            ubos,
            ssbos,
            images,
            attribs,
            vbufs,
            index,
            topology,
            rasterizer,
            blends,
            depth,
            stencil,
            viewport,
            scissor,
            color_masks,
            logic_op,
            primitive_restart,
        ) = {
            let s = self.state.lock().expect("pipeline state");
            (
                s.program,
                s.color_targets.clone(),
                s.depth_target,
                s.texture_bindings.clone(),
                s.uniform_buffers.clone(),
                s.storage_buffers.clone(),
                s.image_bindings.clone(),
                s.vertex_attribs.clone(),
                s.vertex_buffers.clone(),
                s.index_buffer,
                s.topology,
                s.rasterizer,
                s.blends,
                s.depth,
                s.stencil,
                s.viewport,
                s.scissor,
                s.color_masks,
                s.logic_op,
                s.primitive_restart,
            )
        };

        if program == 0 || (color_targets.is_empty() && depth_target.id == 0) {
            return;
        }

        let (fb_width, fb_height) = color_targets
            .iter()
            .flatten()
            .next()
            .map_or((depth_target.width, depth_target.height), |c| {
                (c.width, c.height)
            });
        let vp_w = i32::try_from(fb_width).unwrap_or(0);
        let vp_h = i32::try_from(fb_height).unwrap_or(0);

        let indexed_ebo = match kind {
            DrawKind::Arrays { .. } => None,
            DrawKind::Indexed { first_index, .. } => {
                let Some((index_range, index_type)) = index else {
                    return;
                };
                let Some(ebo) = self.buffers.gl_id(index_range.handle) else {
                    return;
                };
                let (index_type_gl, index_size) = match index_type {
                    IndexType::UByte => (gl::UNSIGNED_BYTE, 1i32),
                    IndexType::UShort => (gl::UNSIGNED_SHORT, 2i32),
                    IndexType::UInt => (gl::UNSIGNED_INT, 4i32),
                };
                let index_off = usize::try_from(
                    index_range
                        .offset
                        .saturating_add(first_index.saturating_mul(index_size)),
                )
                .unwrap_or(0);
                Some((ebo, index_type_gl, index_off))
            }
        };

        let mode = topology_to_gl(topology.unwrap_or(PrimitiveTopology::Triangles));
        let uniform_buffers = self.resolve_ubos(&ubos);
        let storage_buffers = self.resolve_ssbos(&ssbos);

        // SAFETY: a GL context is current on the render thread; all FBO/VAO
        // objects created here are deleted before return; all attached textures
        // and buffers are live GL names.
        unsafe {
            gl::Enable(gl::FRAMEBUFFER_SRGB);
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::FRAMEBUFFER, fbo);

            let mut draw_bufs = [gl::NONE; MAX_RENDER_TARGETS];
            for (i, slot) in color_targets.iter().take(MAX_RENDER_TARGETS).enumerate() {
                if let Some(ct) = slot {
                    let attachment = gl::COLOR_ATTACHMENT0 + u32::try_from(i).unwrap_or(0);
                    gl::FramebufferTexture2D(gl::FRAMEBUFFER, attachment, gl::TEXTURE_2D, ct.id, 0);
                    draw_bufs[i] = attachment;
                }
            }
            if color_targets.is_empty() {
                gl::DrawBuffer(gl::NONE);
                gl::ReadBuffer(gl::NONE);
            } else {
                gl::DrawBuffers(
                    i32::try_from(color_targets.len().min(MAX_RENDER_TARGETS)).unwrap_or(1),
                    draw_bufs.as_ptr(),
                );
            }

            if depth_target.id != 0 {
                gl::FramebufferTexture2D(
                    gl::FRAMEBUFFER,
                    depth_target.attachment,
                    gl::TEXTURE_2D,
                    depth_target.id,
                    0,
                );
            }

            if gl::CheckFramebufferStatus(gl::FRAMEBUFFER) != gl::FRAMEBUFFER_COMPLETE {
                gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
                gl::DeleteFramebuffers(1, &raw const fbo);
                return;
            }

            let mut vao = 0u32;
            gl::GenVertexArrays(1, &raw mut vao);
            gl::BindVertexArray(vao);

            bind_vertex_attributes(&attribs, &vbufs, &self.buffers);

            if let Some((ebo, ..)) = indexed_ebo {
                gl::BindBuffer(gl::ELEMENT_ARRAY_BUFFER, ebo);
            }

            apply_viewport(viewport, vp_w, vp_h);
            let flip_y = viewport.is_some_and(|v| v.region.height < 0.0);
            apply_rasterizer(&rasterizer, flip_y);
            let rt_count = color_targets.len().clamp(1, MAX_RENDER_TARGETS);
            apply_blends(&blends, rt_count);
            apply_logic_op(logic_op);
            apply_depth(depth);
            apply_stencil(&stencil);
            apply_scissor(scissor);
            apply_color_masks(&color_masks, rt_count);

            gl::UseProgram(program);
            bind_textures(&textures);
            bind_uniform_buffers(&uniform_buffers);
            bind_storage_buffers(&storage_buffers);
            bind_images(&images);

            match kind {
                DrawKind::Arrays {
                    first_vertex,
                    vertex_count,
                    instance_count,
                    first_instance,
                } => {
                    if vertex_count > 0 {
                        draw_arrays_maybe_instanced(
                            mode,
                            first_vertex,
                            vertex_count,
                            instance_count,
                            u32::try_from(first_instance.max(0)).unwrap_or(0),
                        );
                    }
                }
                DrawKind::Indexed {
                    index_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                    ..
                } => {
                    if let Some((_, index_type_gl, index_off)) = indexed_ebo {
                        if index_count > 0 {
                            apply_primitive_restart(primitive_restart);
                            draw_elements_maybe_instanced(
                                mode,
                                index_count,
                                index_type_gl,
                                offset_ptr(index_off),
                                instance_count,
                                first_vertex,
                                u32::try_from(first_instance.max(0)).unwrap_or(0),
                            );
                            reset_primitive_restart();
                        }
                    }
                }
            }

            if !images.is_empty() || !storage_buffers.is_empty() {
                gl::MemoryBarrier(gl::ALL_BARRIER_BITS);
            }

            unbind_images(&images);
            unbind_storage_buffers(&storage_buffers);
            unbind_uniform_buffers(&uniform_buffers);
            unbind_textures(&textures);
            reset_color_mask();
            reset_scissor();
            reset_stencil();
            reset_depth();
            reset_logic_op();
            reset_blends(rt_count);
            reset_rasterizer();

            gl::BindVertexArray(0);
            gl::DeleteVertexArrays(1, &raw const vao);
            gl::BindBuffer(gl::ARRAY_BUFFER, 0);
            if indexed_ebo.is_some() {
                gl::BindBuffer(gl::ELEMENT_ARRAY_BUFFER, 0);
            }
            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
            gl::UseProgram(0);
        }
    }
}

/// A byte offset into a bound buffer, as the pointer GL expects.
const fn offset_ptr(offset: usize) -> *const std::ffi::c_void {
    offset as *const std::ffi::c_void
}

/// Set up enabled vertex attributes across all bound vertex buffer streams.
///
/// # Safety
///
/// A GL context with the target VAO bound must be current.
unsafe fn bind_vertex_attributes(
    attribs: &[VertexAttribDescriptor],
    vbufs: &[VertexBufferDescriptor],
    buffers: &GlBufferRegistry,
) {
    let mut last_vbo = 0u32;
    for (location, attr) in attribs.iter().enumerate() {
        let loc = u32::try_from(location).unwrap_or(0);
        if attr.is_zero {
            // SAFETY: a GL context with the VAO bound is current.
            unsafe {
                gl::DisableVertexAttribArray(loc);
                gl::VertexAttrib4f(loc, 0.0, 0.0, 0.0, 1.0);
            }
            continue;
        }
        let Ok(buf_idx) = usize::try_from(attr.buffer_index) else {
            continue;
        };
        let Some(vb) = vbufs.get(buf_idx) else {
            continue;
        };
        let Some(vbo) = buffers.gl_id(vb.buffer.handle) else {
            continue;
        };
        let Some((count, ty, normalized)) = vertex_format_to_gl(attr.format) else {
            continue;
        };
        let stride = vb.stride.max(0);
        let total_off = usize::try_from(vb.buffer.offset.max(0))
            .unwrap_or(0)
            .saturating_add(usize::try_from(attr.offset.max(0)).unwrap_or(0));
        let off = offset_ptr(total_off);
        let divisor = u32::try_from(vb.divisor.max(0)).unwrap_or(0);
        // SAFETY: a GL context with the VAO bound is current; `vbo` is a valid
        // buffer object owned by `buffers`.
        unsafe {
            if vbo != last_vbo {
                gl::BindBuffer(gl::ARRAY_BUFFER, vbo);
                last_vbo = vbo;
            }
            gl::EnableVertexAttribArray(loc);
            let is_float = ty == gl::FLOAT || ty == gl::HALF_FLOAT;
            if is_float || normalized == gl::TRUE {
                gl::VertexAttribPointer(loc, count, ty, normalized, stride, off);
            } else {
                gl::VertexAttribIPointer(loc, count, ty, stride, off);
            }
            gl::VertexAttribDivisor(loc, divisor);
        }
    }
}

/// Issue a non-indexed draw, selecting the minimal GL entry point for the
/// instance parameters (mirrors C# `DrawImpl`).
///
/// # Safety
///
/// A GL context with the program and VAO bound must be current.
unsafe fn draw_arrays_maybe_instanced(
    mode: u32,
    first_vertex: i32,
    vertex_count: i32,
    instance_count: i32,
    first_instance: u32,
) {
    // SAFETY: a GL context with the draw state bound is current (caller's invariant).
    unsafe {
        if instance_count <= 1 && first_instance == 0 {
            gl::DrawArrays(mode, first_vertex, vertex_count);
        } else if first_instance == 0 {
            gl::DrawArraysInstanced(mode, first_vertex, vertex_count, instance_count);
        } else {
            gl::DrawArraysInstancedBaseInstance(
                mode,
                first_vertex,
                vertex_count,
                instance_count,
                first_instance,
            );
        }
    }
}

/// Issue an indexed draw, selecting the minimal GL entry point for the
/// `first_vertex` (base vertex) and instance parameters (mirrors C#
/// `DrawIndexedImpl`).
///
/// # Safety
///
/// A GL context with the program, VAO, and index buffer bound must be current.
unsafe fn draw_elements_maybe_instanced(
    mode: u32,
    index_count: i32,
    index_type: u32,
    index_off: *const std::ffi::c_void,
    instance_count: i32,
    first_vertex: i32,
    first_instance: u32,
) {
    // SAFETY: a GL context with the draw state bound is current (caller's invariant).
    unsafe {
        if first_vertex == 0 {
            if instance_count <= 1 && first_instance == 0 {
                gl::DrawElements(mode, index_count, index_type, index_off);
            } else if first_instance == 0 {
                gl::DrawElementsInstanced(mode, index_count, index_type, index_off, instance_count);
            } else {
                gl::DrawElementsInstancedBaseInstance(
                    mode,
                    index_count,
                    index_type,
                    index_off,
                    instance_count,
                    first_instance,
                );
            }
        } else if instance_count <= 1 && first_instance == 0 {
            gl::DrawElementsBaseVertex(mode, index_count, index_type, index_off, first_vertex);
        } else if first_instance == 0 {
            gl::DrawElementsInstancedBaseVertex(
                mode,
                index_count,
                index_type,
                index_off,
                instance_count,
                first_vertex,
            );
        } else {
            gl::DrawElementsInstancedBaseVertexBaseInstance(
                mode,
                index_count,
                index_type,
                index_off,
                instance_count,
                first_vertex,
                first_instance,
            );
        }
    }
}

/// Map a GAL vertex-attribute [`Format`] to `(component count, GL type,
/// normalized)`, or `None` for a format not used as a vertex attribute.
const fn vertex_format_to_gl(format: Format) -> Option<(i32, u32, u8)> {
    let r = match format {
        Format::R8Unorm => (1, gl::UNSIGNED_BYTE, gl::TRUE),
        Format::R8G8Unorm => (2, gl::UNSIGNED_BYTE, gl::TRUE),
        Format::R8G8B8A8Unorm => (4, gl::UNSIGNED_BYTE, gl::TRUE),
        Format::R8Uint => (1, gl::UNSIGNED_BYTE, gl::FALSE),
        Format::R8Sint => (1, gl::BYTE, gl::FALSE),
        Format::R16Float => (1, gl::HALF_FLOAT, gl::FALSE),
        Format::R16G16Float => (2, gl::HALF_FLOAT, gl::FALSE),
        Format::R16G16B16A16Float => (4, gl::HALF_FLOAT, gl::FALSE),
        Format::R32Float => (1, gl::FLOAT, gl::FALSE),
        Format::R32Uint => (1, gl::UNSIGNED_INT, gl::FALSE),
        Format::R32Sint => (1, gl::INT, gl::FALSE),
        Format::R32G32Float => (2, gl::FLOAT, gl::FALSE),
        Format::R32G32B32Float => (3, gl::FLOAT, gl::FALSE),
        Format::R32G32B32A32Float => (4, gl::FLOAT, gl::FALSE),
        _ => return None,
    };
    Some(r)
}

/// Map a GAL [`Face`] (the faces to cull) to its GL cull-face enum.
const fn cull_face_to_gl(face: Face) -> u32 {
    match face {
        Face::Front => gl::FRONT,
        Face::Back => gl::BACK,
        Face::FrontAndBack => gl::FRONT_AND_BACK,
    }
}

/// Map a GAL [`FrontFace`] winding to its GL front-face enum.
const fn front_face_to_gl(front_face: FrontFace) -> u32 {
    match front_face {
        FrontFace::Clockwise => gl::CW,
        FrontFace::CounterClockwise => gl::CCW,
    }
}

/// Map a GAL [`DepthMode`] to its GL clip depth range (mirrors the C# `Convert`).
const fn depth_mode_to_gl(mode: DepthMode) -> u32 {
    match mode {
        DepthMode::MinusOneToOne => gl::NEGATIVE_ONE_TO_ONE,
        DepthMode::ZeroToOne => gl::ZERO_TO_ONE,
    }
}

/// Map a GAL [`PolygonMode`] to its GL polygon mode (mirrors the C# `Convert`).
const fn polygon_mode_to_gl(mode: PolygonMode) -> u32 {
    match mode {
        PolygonMode::Point => gl::POINT,
        PolygonMode::Line => gl::LINE,
        PolygonMode::Fill => gl::FILL,
    }
}

/// Map a GAL [`LogicalOp`] to its GL logic op (mirrors the C# `Convert`). The GAL
/// discriminants are the GL enum values, but the explicit map keeps the contract
/// clear and rejects nothing silently.
const fn logic_op_to_gl(op: LogicalOp) -> u32 {
    match op {
        LogicalOp::Clear => gl::CLEAR,
        LogicalOp::And => gl::AND,
        LogicalOp::AndReverse => gl::AND_REVERSE,
        LogicalOp::Copy => gl::COPY,
        LogicalOp::AndInverted => gl::AND_INVERTED,
        LogicalOp::Noop => gl::NOOP,
        LogicalOp::Xor => gl::XOR,
        LogicalOp::Or => gl::OR,
        LogicalOp::Nor => gl::NOR,
        LogicalOp::Equiv => gl::EQUIV,
        LogicalOp::Invert => gl::INVERT,
        LogicalOp::OrReverse => gl::OR_REVERSE,
        LogicalOp::CopyInverted => gl::COPY_INVERTED,
        LogicalOp::OrInverted => gl::OR_INVERTED,
        LogicalOp::Nand => gl::NAND,
        LogicalOp::Set => gl::SET,
    }
}

/// Map a GAL [`BlendFactor`] to its GL blend factor. Both the Vulkan-style and
/// GL-style discriminants of each factor collapse to the same GL value (mirrors
/// `EnumConversion.Convert(this BlendFactor)` in the C# OpenGL backend).
const fn blend_factor_to_gl(factor: BlendFactor) -> u32 {
    match factor {
        BlendFactor::Zero | BlendFactor::ZeroGl => gl::ZERO,
        BlendFactor::One | BlendFactor::OneGl => gl::ONE,
        BlendFactor::SrcColor | BlendFactor::SrcColorGl => gl::SRC_COLOR,
        BlendFactor::OneMinusSrcColor | BlendFactor::OneMinusSrcColorGl => gl::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha | BlendFactor::SrcAlphaGl => gl::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha | BlendFactor::OneMinusSrcAlphaGl => gl::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha | BlendFactor::DstAlphaGl => gl::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha | BlendFactor::OneMinusDstAlphaGl => gl::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor | BlendFactor::DstColorGl => gl::DST_COLOR,
        BlendFactor::OneMinusDstColor | BlendFactor::OneMinusDstColorGl => gl::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlphaSaturate | BlendFactor::SrcAlphaSaturateGl => gl::SRC_ALPHA_SATURATE,
        BlendFactor::Src1Color | BlendFactor::Src1ColorGl => gl::SRC1_COLOR,
        BlendFactor::OneMinusSrc1Color | BlendFactor::OneMinusSrc1ColorGl => {
            gl::ONE_MINUS_SRC1_COLOR
        }
        BlendFactor::Src1Alpha | BlendFactor::Src1AlphaGl => gl::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha | BlendFactor::OneMinusSrc1AlphaGl => {
            gl::ONE_MINUS_SRC1_ALPHA
        }
        BlendFactor::ConstantColor => gl::CONSTANT_COLOR,
        BlendFactor::OneMinusConstantColor => gl::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::ConstantAlpha => gl::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstantAlpha => gl::ONE_MINUS_CONSTANT_ALPHA,
    }
}

/// Map a GAL [`BlendOp`] to its GL blend equation. Both the Vulkan-style and
/// GL-style discriminants collapse to the same value (mirrors the C# OpenGL
/// `EnumConversion.Convert(this BlendOp)`).
const fn blend_op_to_gl(op: BlendOp) -> u32 {
    match op {
        BlendOp::Add | BlendOp::AddGl => gl::FUNC_ADD,
        BlendOp::Subtract | BlendOp::SubtractGl => gl::FUNC_SUBTRACT,
        BlendOp::ReverseSubtract | BlendOp::ReverseSubtractGl => gl::FUNC_REVERSE_SUBTRACT,
        BlendOp::Minimum | BlendOp::MinimumGl => gl::MIN,
        BlendOp::Maximum | BlendOp::MaximumGl => gl::MAX,
    }
}

/// Map a GAL [`CompareOp`] to its GL comparison function. Both the Vulkan-style
/// and GL-style discriminants collapse to the same value (mirrors the C# OpenGL
/// `EnumConversion.Convert(this CompareOp)`).
pub(crate) const fn compare_op_to_gl(op: CompareOp) -> u32 {
    match op {
        CompareOp::Never | CompareOp::NeverGl => gl::NEVER,
        CompareOp::Less | CompareOp::LessGl => gl::LESS,
        CompareOp::Equal | CompareOp::EqualGl => gl::EQUAL,
        CompareOp::LessOrEqual | CompareOp::LessOrEqualGl => gl::LEQUAL,
        CompareOp::Greater | CompareOp::GreaterGl => gl::GREATER,
        CompareOp::NotEqual | CompareOp::NotEqualGl => gl::NOTEQUAL,
        CompareOp::GreaterOrEqual | CompareOp::GreaterOrEqualGl => gl::GEQUAL,
        CompareOp::Always | CompareOp::AlwaysGl => gl::ALWAYS,
    }
}

/// Map a GAL [`StencilOp`] to its GL stencil op. Both the Vulkan-style and
/// GL-style discriminants collapse to the same value (mirrors the C# OpenGL
/// `EnumConversion.Convert(this GAL.StencilOp)`).
const fn stencil_op_to_gl(op: StencilOp) -> u32 {
    match op {
        StencilOp::Keep | StencilOp::KeepGl => gl::KEEP,
        StencilOp::Zero | StencilOp::ZeroGl => gl::ZERO,
        StencilOp::Replace | StencilOp::ReplaceGl => gl::REPLACE,
        StencilOp::IncrementAndClamp | StencilOp::IncrementAndClampGl => gl::INCR,
        StencilOp::DecrementAndClamp | StencilOp::DecrementAndClampGl => gl::DECR,
        StencilOp::Invert | StencilOp::InvertGl => gl::INVERT,
        StencilOp::IncrementAndWrap | StencilOp::IncrementAndWrapGl => gl::INCR_WRAP,
        StencilOp::DecrementAndWrap | StencilOp::DecrementAndWrapGl => gl::DECR_WRAP,
    }
}

/// Reinterpret an `i32` GAL mask as the `u32` bit pattern GL expects (matching the
/// C# `(uint)` casts; const- and MSRV-safe, unlike `as`).
const fn mask_bits(x: i32) -> u32 {
    u32::from_ne_bytes(x.to_ne_bytes())
}

/// Decode a GAL colour write mask (bits R=1, G=2, B=4, A=8) into the per-channel
/// `[R, G, B, A]` booleans `glColorMask` takes (the non-BGRA channel order the C#
/// `RestoreComponentMask` uses for an `RGBA` target).
const fn color_mask_to_gl(mask: u32) -> [bool; 4] {
    [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0]
}

/// Build a GL per-face [`StencilFace`] from a GAL stencil descriptor's per-face
/// ops, compare/write masks, and reference. The masks are `i32` in the GAL but
/// unsigned bit patterns, so they are reinterpreted (matching the C# `(uint)`).
const fn stencil_face_to_gl(
    fail: StencilOp,
    depth_pass: StencilOp,
    depth_fail: StencilOp,
    func: CompareOp,
    func_ref: i32,
    compare_mask: i32,
    write_mask: i32,
) -> StencilFace {
    StencilFace {
        s_fail: stencil_op_to_gl(fail),
        dp_fail: stencil_op_to_gl(depth_fail),
        dp_pass: stencil_op_to_gl(depth_pass),
        func: compare_op_to_gl(func),
        func_ref,
        func_mask: mask_bits(compare_mask),
        mask: mask_bits(write_mask),
    }
}

/// Map a GAL [`BlendDescriptor`] (the per-target blend state set by the engine)
/// to the render core's [`BlendState`].
const fn blend_descriptor_to_gl(blend: &BlendDescriptor) -> BlendState {
    BlendState {
        enable: blend.enable,
        color_op: blend_op_to_gl(blend.color_op),
        alpha_op: blend_op_to_gl(blend.alpha_op),
        color_src: blend_factor_to_gl(blend.color_src_factor),
        color_dst: blend_factor_to_gl(blend.color_dst_factor),
        alpha_src: blend_factor_to_gl(blend.alpha_src_factor),
        alpha_dst: blend_factor_to_gl(blend.alpha_dst_factor),
        constant: [
            blend.blend_constant.red,
            blend.blend_constant.green,
            blend.blend_constant.blue,
            blend.blend_constant.alpha,
        ],
    }
}

/// Map a GAL [`PrimitiveTopology`] to its GL primitive mode.
const fn topology_to_gl(topology: PrimitiveTopology) -> u32 {
    match topology {
        PrimitiveTopology::Points => gl::POINTS,
        PrimitiveTopology::Lines => gl::LINES,
        PrimitiveTopology::LineLoop => gl::LINE_LOOP,
        PrimitiveTopology::LineStrip => gl::LINE_STRIP,
        PrimitiveTopology::TriangleStrip => gl::TRIANGLE_STRIP,
        PrimitiveTopology::TriangleFan => gl::TRIANGLE_FAN,
        _ => gl::TRIANGLES,
    }
}

/// The transform-feedback primitive type (`POINTS`/`LINES`/`TRIANGLES`) for a
/// draw topology -- `glBeginTransformFeedback` takes the base primitive, not the
/// strip/fan/loop variant.
const fn tf_primitive_mode(topology: PrimitiveTopology) -> u32 {
    match topology {
        PrimitiveTopology::Points => gl::POINTS,
        PrimitiveTopology::Lines | PrimitiveTopology::LineLoop | PrimitiveTopology::LineStrip => {
            gl::LINES
        }
        _ => gl::TRIANGLES,
    }
}

/// Read `N` little-endian `i32` words from `data` (an indirect command buffer
/// readback), or `None` if it is too short.
fn read_words<const N: usize>(data: &[u8]) -> Option<[i32; N]> {
    if data.len() < N * 4 {
        return None;
    }
    let mut out = [0i32; N];
    for (i, word) in out.iter_mut().enumerate() {
        *word = i32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().ok()?);
    }
    Some(out)
}

impl Pipeline for GlPipeline {
    type Texture = GlTexture;
    type Sampler = GlSampler;
    type Program = GlProgram;
    type CounterEvent = GlCounterEvent;
    type ImageArray = GlImageArray;
    type TextureArray = GlTextureArray;

    // -- Functional core --

    fn set_program(&self, program: &Self::Program) {
        self.state.lock().expect("pipeline state").program = program.id();
    }

    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    ) {
        let mut state = self.state.lock().expect("pipeline state");
        state.color_targets.clear();
        for slot in colors.iter().take(MAX_RENDER_TARGETS) {
            state.color_targets.push(slot.map(|rt| BoundColorTarget {
                id: rt.id(),
                width: rt.width_px(),
                height: rt.height_px(),
            }));
        }
        while state.color_targets.last().is_some_and(Option::is_none) {
            state.color_targets.pop();
        }
        if let Some(ds) = depth_stencil {
            state.depth_target = BoundDepthTarget {
                id: ds.id(),
                width: ds.width_px(),
                height: ds.height_px(),
                attachment: ds.attachment(),
                has_depth: ds.has_depth(),
                has_stencil: ds.has_stencil(),
            };
        } else {
            state.depth_target = BoundDepthTarget::default();
        }
    }

    fn clear_render_target_color(
        &self,
        index: i32,
        _layer: i32,
        _layer_count: i32,
        component_mask: u32,
        color: ColorF,
    ) {
        let (target_id, scissor) = {
            let state = self.state.lock().expect("pipeline state");
            let Ok(idx) = usize::try_from(index) else {
                return;
            };
            let Some(ct) = state.color_targets.get(idx).and_then(Option::as_ref) else {
                return;
            };
            (ct.id, state.scissor)
        };
        if target_id == 0 || component_mask == 0 {
            return;
        }
        let rgba = [color.red, color.green, color.blue, color.alpha];
        let mask = color_mask_to_gl(component_mask);
        // SAFETY: a GL context is current; `target_id` is a live 2D colour
        // texture attached to a temporary FBO that is deleted before return.
        unsafe {
            gl::Enable(gl::FRAMEBUFFER_SRGB);
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::DRAW_FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                target_id,
                0,
            );
            apply_scissor(scissor);
            apply_color_mask(Some(mask));
            gl::ClearBufferfv(gl::COLOR, 0, rgba.as_ptr());
            reset_color_mask();
            reset_scissor();
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
        }
    }

    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32) {
        let tf_snapshot = {
            let state = self.state.lock().expect("pipeline state");
            state.tf_active.then(|| {
                let (rt, width, height) = state
                    .color_targets
                    .iter()
                    .flatten()
                    .next()
                    .map_or((0, 0, 0), |c| (c.id, c.width, c.height));
                (
                    state.program,
                    rt,
                    width,
                    height,
                    state.tf_topology,
                    state.tf_buffers.clone(),
                )
            })
        };
        if let Some((program, rt, width, height, tf_topology, tf_bufs)) = tf_snapshot {
            let resolved: Vec<(u32, u32, isize, isize)> = tf_bufs
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    self.buffers.gl_id(b.handle).map(|id| {
                        (
                            u32::try_from(i).unwrap_or(0),
                            id,
                            isize::try_from(b.offset).unwrap_or(0),
                            isize::try_from(b.size).unwrap_or(0),
                        )
                    })
                })
                .collect();
            let topo = tf_topology.unwrap_or(PrimitiveTopology::Points);
            render_transform_feedback(
                rt,
                width,
                height,
                program,
                vertex_count,
                (tf_primitive_mode(topo), topology_to_gl(topo)),
                &resolved,
            )
            .expect("render_transform_feedback");
            return;
        }
        self.execute_draw(DrawKind::Arrays {
            first_vertex,
            vertex_count,
            instance_count,
            first_instance,
        });
    }

    // -- State setters --

    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        self.state.lock().expect("pipeline state").topology = Some(topology);
    }
    fn set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        if let Ok(idx) = usize::try_from(index) {
            if idx < MAX_RENDER_TARGETS {
                self.state.lock().expect("pipeline state").blends[idx] =
                    blend_descriptor_to_gl(&blend);
            }
        }
    }
    fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}
    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32) {
        // Mirrors the C# GL `SetDepthBias`: the polygon-offset enable is per
        // raster mode (point/line/fill), and `enables == 0` disables the offset
        // entirely. The slope/constant/clamp pass straight through to
        // `glPolygonOffset[Clamp]` at draw time.
        let depth_bias = (!enables.is_empty()).then_some(DepthBias {
            point: enables.contains(PolygonModeMask::POINT),
            line: enables.contains(PolygonModeMask::LINE),
            fill: enables.contains(PolygonModeMask::FILL),
            factor,
            units,
            clamp,
        });
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .depth_bias = depth_bias;
    }
    fn set_depth_clamp(&self, clamp: bool) {
        // Mirrors the C# GL `SetDepthClamp`: glEnable/glDisable(GL_DEPTH_CLAMP),
        // applied around the draw by the render core.
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .depth_clamp = clamp;
    }
    fn set_depth_mode(&self, mode: DepthMode) {
        // Mirrors the C# GL `SetDepthMode`: glClipControl selects the clip depth
        // range (the origin stays lower-left). Recorded here, applied at draw time.
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .clip_depth_mode = depth_mode_to_gl(mode);
    }
    fn set_depth_test(&self, depth_test: DepthTestDescriptor) {
        let mut state = self.state.lock().expect("pipeline state");
        state.depth.test = depth_test.test_enable;
        state.depth.write = depth_test.write_enable;
        state.depth.func = compare_op_to_gl(depth_test.func);
    }
    fn set_face_culling(&self, enable: bool, face: Face) {
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .cull_face = enable.then(|| cull_face_to_gl(face));
    }
    fn set_front_face(&self, front_face: FrontFace) {
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .front_face = front_face_to_gl(front_face);
    }
    fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}
    fn set_line_parameters(&self, width: f32, smooth: bool) {
        // Mirrors the C# GL `SetLineParameters`: glLineWidth(width) +
        // glEnable/Disable(LINE_SMOOTH), applied around the draw.
        let mut state = self.state.lock().expect("pipeline state");
        state.rasterizer.line_width = width;
        state.rasterizer.line_smooth = smooth;
    }
    fn set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        // Mirrors the C# GL `SetLogicOpState`: glEnable(COLOR_LOGIC_OP)+glLogicOp
        // when enabled, else disabled. Recorded here, applied around the draw.
        self.state.lock().expect("pipeline state").logic_op = enable.then(|| logic_op_to_gl(op));
    }
    fn set_multisample_state(&self, _multisample: MultisampleDescriptor) {}
    fn set_patch_parameters(&self, _vertices: i32, _outer_level: &[f32], _inner_level: &[f32]) {}
    fn set_point_parameters(
        &self,
        _size: f32,
        _is_program_point_size: bool,
        _enable_point_sprite: bool,
        _origin: Origin,
    ) {
    }
    fn set_polygon_mode(&self, front_mode: PolygonMode, _back_mode: PolygonMode) {
        // The core profile only accepts `glPolygonMode(FRONT_AND_BACK, ..)`, so the
        // front mode is applied to both faces (front/back almost always match),
        // matching the Vulkan backend's single polygon mode.
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .polygon_mode = polygon_mode_to_gl(front_mode);
    }
    fn set_primitive_restart(&self, enable: bool, index: i32) {
        // Mirrors the C# GL `SetPrimitiveRestart`: glEnable(PRIMITIVE_RESTART) +
        // glPrimitiveRestartIndex(index), or disable. The index is the restart
        // sentinel value (reinterpreted as the unsigned index it is compared to).
        self.state.lock().expect("pipeline state").primitive_restart =
            enable.then(|| mask_bits(index));
    }
    fn set_rasterizer_discard(&self, discard: bool) {
        self.state
            .lock()
            .expect("pipeline state")
            .rasterizer
            .discard = discard;
    }
    fn set_render_target_color_masks(&self, component_mask: &[u32]) {
        let mut state = self.state.lock().expect("pipeline state");
        for (i, &mask) in component_mask.iter().take(MAX_RENDER_TARGETS).enumerate() {
            state.color_masks[i] = Some(color_mask_to_gl(mask));
        }
    }
    fn set_scissors(&self, regions: &[Rectangle<i32>]) {
        // The single-target render core applies the first scissor; an empty slice
        // disables scissoring (the full target). The conversion to GL is in
        // `apply_scissor`, so the raw GAL rectangle is recorded here.
        self.state.lock().expect("pipeline state").scissor = regions.first().copied();
    }
    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        let front = stencil_face_to_gl(
            stencil_test.front_s_fail,
            stencil_test.front_dp_pass,
            stencil_test.front_dp_fail,
            stencil_test.front_func,
            stencil_test.front_func_ref,
            stencil_test.front_func_mask,
            stencil_test.front_mask,
        );
        let back = stencil_face_to_gl(
            stencil_test.back_s_fail,
            stencil_test.back_dp_pass,
            stencil_test.back_dp_fail,
            stencil_test.back_func,
            stencil_test.back_func_ref,
            stencil_test.back_func_mask,
            stencil_test.back_mask,
        );
        let mut state = self.state.lock().expect("pipeline state");
        state.stencil = StencilState {
            test: stencil_test.test_enable,
            front,
            back,
        };
    }
    // The shaders write 0.0 to disabled clip distances, see `SupportBuffer`.
    fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        self.state.lock().expect("pipeline state").vertex_attribs = vertex_attribs.to_vec();
    }
    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        self.state.lock().expect("pipeline state").vertex_buffers = vertex_buffers.to_vec();
    }
    fn set_viewports(&self, viewports: &[Viewport]) {
        // The single-target render core applies the first viewport; an empty slice
        // restores the full-target default. The conversion to GL is in
        // `apply_viewport`, so the raw GAL viewport is recorded here.
        self.state.lock().expect("pipeline state").viewport = viewports.first().copied();
    }
    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        self.state.lock().expect("pipeline state").index_buffer = Some((buffer, index_type));
    }

    // -- Resource binding --

    fn set_image(&self, _stage: ShaderStage, binding: i32, texture: &Self::Texture) {
        let Ok(unit) = u32::try_from(binding) else {
            return;
        };
        let entry = ImageBinding {
            unit,
            texture: texture.id(),
            format: texture.internal_format(),
            access: gl::READ_WRITE,
        };
        let mut state = self.state.lock().expect("pipeline state");
        if let Some(slot) = state.image_bindings.iter_mut().find(|b| b.unit == unit) {
            *slot = entry;
        } else {
            state.image_bindings.push(entry);
        }
    }
    fn set_image_array(&self, _stage: ShaderStage, binding: i32, array: &Self::ImageArray) {
        let Ok(base) = u32::try_from(binding) else {
            return;
        };
        let slots = array.snapshot();
        let mut state = self.state.lock().expect("pipeline state");
        for (i, entry) in slots.into_iter().enumerate() {
            let Some(unit) = u32::try_from(i).ok().and_then(|idx| base.checked_add(idx)) else {
                continue;
            };
            let Some((texture, format)) = entry else {
                state.image_bindings.retain(|b| b.unit != unit);
                continue;
            };
            let binding_entry = ImageBinding {
                unit,
                texture,
                format,
                access: gl::READ_WRITE,
            };
            if let Some(slot) = state.image_bindings.iter_mut().find(|b| b.unit == unit) {
                *slot = binding_entry;
            } else {
                state.image_bindings.push(binding_entry);
            }
        }
    }
    fn set_image_array_separate(&self, stage: ShaderStage, set: i32, array: &Self::ImageArray) {
        self.set_image_array(stage, set, array);
    }
    fn set_texture_and_sampler(
        &self,
        _stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    ) {
        // Record a sampled-texture binding for the next draw. `binding` is the
        // GLSL `layout(binding = N)` slot the translator assigned, which we use
        // directly as the GL texture unit.
        let Ok(unit) = u32::try_from(binding) else {
            return;
        };
        let entry = TextureBinding {
            unit,
            target: texture.gl_target(),
            texture: texture.id(),
            sampler: sampler.map_or(0, GlSampler::id),
        };
        let mut state = self.state.lock().expect("pipeline state");
        if let Some(slot) = state.texture_bindings.iter_mut().find(|b| b.unit == unit) {
            *slot = entry;
        } else {
            state.texture_bindings.push(entry);
        }
    }
    fn set_texture_array(&self, _stage: ShaderStage, binding: i32, array: &Self::TextureArray) {
        let Ok(base) = u32::try_from(binding) else {
            return;
        };
        let slots = array.snapshot();
        let mut state = self.state.lock().expect("pipeline state");
        for (i, slot) in slots.into_iter().enumerate() {
            let Some(unit) = u32::try_from(i).ok().and_then(|idx| base.checked_add(idx)) else {
                continue;
            };
            if slot.texture == 0 {
                state.texture_bindings.retain(|b| b.unit != unit);
                continue;
            }
            let entry = TextureBinding {
                unit,
                target: slot.target,
                texture: slot.texture,
                sampler: slot.sampler,
            };
            if let Some(existing) = state.texture_bindings.iter_mut().find(|b| b.unit == unit) {
                *existing = entry;
            } else {
                state.texture_bindings.push(entry);
            }
        }
    }
    fn set_texture_array_separate(&self, stage: ShaderStage, set: i32, array: &Self::TextureArray) {
        self.set_texture_array(stage, set, array);
    }
    fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        self.state.lock().expect("pipeline state").storage_buffers = buffers.to_vec();
    }
    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        self.state.lock().expect("pipeline state").uniform_buffers = buffers.to_vec();
    }
    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]) {
        self.state.lock().expect("pipeline state").tf_buffers = buffers.to_vec();
    }

    // -- Barriers (matching C# Ryujinx.Graphics.OpenGL.Pipeline) --

    fn barrier(&self) {
        // SAFETY: a GL context is current on the render thread.
        unsafe { gl::MemoryBarrier(gl::ALL_BARRIER_BITS) };
    }
    fn command_buffer_barrier(&self) {
        // SAFETY: a GL context is current on the render thread.
        unsafe { gl::MemoryBarrier(gl::COMMAND_BARRIER_BIT) };
    }
    fn texture_barrier(&self) {
        // SAFETY: a GL context is current on the render thread.
        unsafe { gl::MemoryBarrier(gl::TEXTURE_FETCH_BARRIER_BIT) };
    }
    fn texture_barrier_tiled(&self) {
        // SAFETY: a GL context is current on the render thread.
        unsafe { gl::MemoryBarrier(gl::TEXTURE_FETCH_BARRIER_BIT) };
    }

    // -- Buffer & texture operations --

    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32) {
        self.buffers.fill(
            dest,
            usize::try_from(offset).unwrap_or(0),
            usize::try_from(size).unwrap_or(0),
            value,
        );
    }
    fn clear_render_target_depth_stencil(
        &self,
        _layer: i32,
        _layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    ) {
        let (ds, scissor) = {
            let state = self.state.lock().expect("pipeline state");
            (state.depth_target, state.scissor)
        };
        if ds.id == 0 {
            return;
        }
        let clear_depth = depth_mask && ds.has_depth;
        let clear_stencil = stencil_mask != 0 && ds.has_stencil;
        if !clear_depth && !clear_stencil {
            return;
        }
        // SAFETY: a GL context is current; the depth target is a valid 2D texture.
        // A temporary FBO is created and deleted here; draw/read buffers are set
        // to NONE so a colourless depth-only framebuffer is complete.
        unsafe {
            gl::Enable(gl::FRAMEBUFFER_SRGB);
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::DRAW_FRAMEBUFFER,
                ds.attachment,
                gl::TEXTURE_2D,
                ds.id,
                0,
            );
            gl::DrawBuffer(gl::NONE);
            gl::ReadBuffer(gl::NONE);
            apply_scissor(scissor);
            gl::DepthMask(if clear_depth { gl::TRUE } else { gl::FALSE });
            gl::StencilMask(mask_bits(stencil_mask));
            if clear_depth && clear_stencil {
                gl::ClearBufferfi(gl::DEPTH_STENCIL, 0, depth_value, stencil_value);
            } else if clear_depth {
                gl::ClearBufferfv(gl::DEPTH, 0, [depth_value].as_ptr());
            } else {
                gl::ClearBufferiv(gl::STENCIL, 0, [stencil_value].as_ptr());
            }
            gl::DepthMask(gl::TRUE);
            gl::StencilMask(0xFFFF_FFFF);
            reset_scissor();
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
        }
    }
    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    ) {
        self.buffers.copy(
            src,
            dst,
            usize::try_from(src_offset).unwrap_or(0),
            usize::try_from(dst_offset).unwrap_or(0),
            usize::try_from(size).unwrap_or(0),
        );
    }
    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
        let (program, ubos, ssbos, textures, images) = {
            let state = self.state.lock().expect("pipeline state");
            (
                state.program,
                state.uniform_buffers.clone(),
                state.storage_buffers.clone(),
                state.texture_bindings.clone(),
                state.image_bindings.clone(),
            )
        };
        if program == 0 {
            return;
        }
        let uniform_buffers = self.resolve_ubos(&ubos);
        let storage_buffers = self.resolve_ssbos(&ssbos);
        let (gx, gy, gz) = (
            u32::try_from(groups_x).unwrap_or(0),
            u32::try_from(groups_y).unwrap_or(0),
            u32::try_from(groups_z).unwrap_or(0),
        );
        // SAFETY: a GL context is current; `program` is a linked compute program
        // and all bound buffers/textures/images are live GL names.
        unsafe {
            gl::UseProgram(program);
            bind_textures(&textures);
            bind_uniform_buffers(&uniform_buffers);
            bind_storage_buffers(&storage_buffers);
            bind_images(&images);
            gl::DispatchCompute(gx, gy, gz);
            gl::MemoryBarrier(
                gl::SHADER_STORAGE_BARRIER_BIT
                    | gl::SHADER_IMAGE_ACCESS_BARRIER_BIT
                    | gl::TEXTURE_FETCH_BARRIER_BIT
                    | gl::BUFFER_UPDATE_BARRIER_BIT,
            );
            unbind_images(&images);
            unbind_storage_buffers(&storage_buffers);
            unbind_uniform_buffers(&uniform_buffers);
            unbind_textures(&textures);
            gl::UseProgram(0);
        }
    }
    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        self.execute_draw(DrawKind::Indexed {
            index_count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        });
    }
    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
        // `VkDrawIndexedIndirectCommand`: index_count, instance_count,
        // first_index, vertex_offset, first_instance (5 x 4 bytes).
        let data = self.buffers.get_data(
            indirect_buffer.handle,
            usize::try_from(indirect_buffer.offset).unwrap_or(0),
            20,
        );
        let Some(cmd) = read_words::<5>(&data) else {
            return;
        };
        self.draw_indexed(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4]);
    }
    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        let count_data = self.buffers.get_data(
            parameter_buffer.handle,
            usize::try_from(parameter_buffer.offset).unwrap_or(0),
            4,
        );
        let count = read_words::<1>(&count_data).map_or(0, |[c]| c.clamp(0, max_draw_count.max(0)));
        let stride = if stride > 0 { stride } else { 20 };
        for i in 0..count {
            self.draw_indexed_indirect(BufferRange {
                handle: indirect_buffer.handle,
                offset: indirect_buffer
                    .offset
                    .saturating_add(i.saturating_mul(stride)),
                size: 20,
                write: false,
            });
        }
    }
    fn draw_indirect(&self, indirect_buffer: BufferRange) {
        // `VkDrawIndirectCommand`: vertex_count, instance_count, first_vertex,
        // first_instance (4 x 4 bytes), delegated to the functional `draw`.
        let data = self.buffers.get_data(
            indirect_buffer.handle,
            usize::try_from(indirect_buffer.offset).unwrap_or(0),
            16,
        );
        let Some(cmd) = read_words::<4>(&data) else {
            return;
        };
        self.draw(cmd[0], cmd[1], cmd[2], cmd[3]);
    }
    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        // `parameter_buffer` holds the actual draw count (capped at
        // `max_draw_count`); each command is `stride` bytes apart (default 16).
        let count_data = self.buffers.get_data(
            parameter_buffer.handle,
            usize::try_from(parameter_buffer.offset).unwrap_or(0),
            4,
        );
        let count = read_words::<1>(&count_data).map_or(0, |[c]| c.clamp(0, max_draw_count.max(0)));
        let stride = if stride > 0 { stride } else { 16 };
        for i in 0..count {
            self.draw_indirect(BufferRange {
                handle: indirect_buffer.handle,
                offset: indirect_buffer
                    .offset
                    .saturating_add(i.saturating_mul(stride)),
                size: 16,
                write: false,
            });
        }
    }
    fn draw_texture(
        &self,
        texture: &Self::Texture,
        _sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    ) {
        // Blit the source texture into the bound colour target's region: the
        // hardware `DrawTexture` fast path (used for HUD/overlay compositing).
        let rt = self
            .state
            .lock()
            .expect("pipeline state")
            .color_targets
            .first()
            .and_then(Option::as_ref)
            .map_or(0, |c| c.id);
        if rt == 0 {
            return;
        }
        // `Extents2DF` carries sub-pixel coordinates; `glBlitFramebuffer` works
        // in integer pixels, so truncate toward zero (NaN/out-of-range -> 0).
        let to_i = |v: f32| num_traits::ToPrimitive::to_i32(&v).unwrap_or(0);
        // SAFETY: a GL context is current; the source texture and the bound
        // render target are valid 2D colour attachments. FBOs are created and
        // deleted here.
        unsafe {
            let mut fbos = [0u32; 2];
            gl::GenFramebuffers(2, fbos.as_mut_ptr());
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, fbos[0]);
            gl::FramebufferTexture2D(
                gl::READ_FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                texture.id(),
                0,
            );
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, fbos[1]);
            gl::FramebufferTexture2D(
                gl::DRAW_FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D,
                rt,
                0,
            );
            gl::BlitFramebuffer(
                to_i(src_region.x1),
                to_i(src_region.y1),
                to_i(src_region.x2),
                to_i(src_region.y2),
                to_i(dst_region.x1),
                to_i(dst_region.y1),
                to_i(dst_region.x2),
                to_i(dst_region.y2),
                gl::COLOR_BUFFER_BIT,
                gl::LINEAR,
            );
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, 0);
            gl::BindFramebuffer(gl::DRAW_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(2, fbos.as_ptr());
        }
    }
    fn begin_transform_feedback(&self, topology: PrimitiveTopology) {
        // Record the capture state; the next `draw` brackets itself with
        // `glBeginTransformFeedback`/`glEndTransformFeedback` (GL forbids
        // changing the bound program while feedback is active, so the
        // begin/draw/end must stay together).
        let mut state = self.state.lock().expect("pipeline state");
        state.tf_active = true;
        state.tf_topology = Some(topology);
    }
    fn end_transform_feedback(&self) {
        let mut state = self.state.lock().expect("pipeline state");
        state.tf_active = false;
        state.tf_topology = None;
    }
    fn try_host_conditional_rendering_value(
        &self,
        _value: &Self::CounterEvent,
        _compare: u64,
        _is_equal: bool,
    ) -> bool {
        false
    }
    fn try_host_conditional_rendering_event(
        &self,
        _value: &Self::CounterEvent,
        _compare: &Self::CounterEvent,
        _is_equal: bool,
    ) -> bool {
        false
    }
    fn end_host_conditional_rendering(&self) {}
}

#[cfg(test)]
mod tests {
    use super::GlPipeline;
    use crate::buffer::GlBufferRegistry;
    use crate::context::GlContext;
    use crate::program::GlProgram;
    use ryujinx_graphics_gal::{
        BufferAssignment, BufferRange, Pipeline, ShaderSource, ShaderStage, TargetLanguage,
    };
    use std::sync::Arc;

    #[test]
    fn dispatch_compute_writes_an_ssbo() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        let comp = "#version 430\n\
            layout(local_size_x = 64) in;\n\
            layout(std430, binding = 0) buffer B { uint v[]; };\n\
            void main() { v[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 2u; }\n";
        let program = GlProgram::new(&[ShaderSource {
            code: Some(comp.to_owned()),
            binary_code: None,
            stage: ShaderStage::Compute,
            language: TargetLanguage::Glsl,
        }]);
        assert!(program.is_linked(), "compute program links");

        // Drive the GAL pipeline: bind program + SSBO, dispatch one 64-wide group.
        pipeline.set_program(&program);
        let handle = buffers.create(64 * 4);
        pipeline.set_storage_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle,
                offset: 0,
                size: 64 * 4,
                write: true,
            },
        }]);
        pipeline.dispatch_compute(1, 1, 1);

        let data = buffers.get_data(handle, 0, 64 * 4);
        for i in 0..64usize {
            let off = i * 4;
            let val = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            assert_eq!(val, u32::try_from(i).unwrap() * 2, "v[{i}] == i*2");
        }
        buffers.clear();
    }

    #[test]
    fn draw_indexed_renders_a_quad_from_vertex_and_index_buffers() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            ColorF, Format, IndexType, VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A full-viewport quad, interleaved pos(vec2) + colour(vec3), all blue.
        let verts: [[f32; 5]; 4] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0, 1.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec2 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 0.0, 1.0); c = color; }\n";
        let fsrc = "#version 430\n\
            in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 20,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 8,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.clear_render_target_color(
            0,
            0,
            1,
            0xF,
            ColorF {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            },
        );
        pipeline.draw_indexed(6, 1, 0, 0, 0);

        // The quad covers the whole 8x8 target with blue.
        let data = rt.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(texel, [0, 0, 255, 255], "indexed quad rendered blue");
        }
        buffers.clear();
    }

    #[test]
    fn draw_texture_blits_a_source_into_the_render_target() {
        use crate::{GlSampler, GlTexture};
        use ryujinx_graphics_gal::{
            Extents2DF, MagFilter, MinFilter, SamplerCreateInfo, Texture as _,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A 4x4 solid-magenta source texture.
        let src = GlTexture::new(4, 4);
        src.set_data([255u8, 0, 255, 255].repeat(16));
        let rt = GlTexture::new(4, 4);
        let sampler = GlSampler::new(&SamplerCreateInfo::create(
            MinFilter::Linear,
            MagFilter::Linear,
        ));

        pipeline.set_render_targets(&[Some(&rt)], None);
        let full = Extents2DF {
            x1: 0.0,
            y1: 0.0,
            x2: 4.0,
            y2: 4.0,
        };
        pipeline.draw_texture(&src, &sampler, full, full);

        let data = rt.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(
                texel,
                [255, 0, 255, 255],
                "source magenta blitted into the render target"
            );
        }
        buffers.clear();
    }

    #[test]
    fn clear_depth_stencil_clears_the_bound_depth_target() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::Format;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        let depth = GlTexture::new_depth(4, 4, Format::D32Float);
        pipeline.set_render_targets(&[], Some(&depth));
        // depth_mask on, stencil_mask 0 (D32 has no stencil) -> clears depth to 0.5.
        pipeline.clear_render_target_depth_stencil(0, 1, 0.5, true, 0, 0);

        // Read the depth back through a temporary FBO.
        let mut out = [0f32; 16];
        // SAFETY: a GL context is current; the FBO attaches the depth texture and
        // is deleted here; `out` holds 4*4 floats for the read.
        unsafe {
            let mut fbo = 0u32;
            gl::GenFramebuffers(1, &raw mut fbo);
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, fbo);
            gl::FramebufferTexture2D(
                gl::READ_FRAMEBUFFER,
                gl::DEPTH_ATTACHMENT,
                gl::TEXTURE_2D,
                depth.id(),
                0,
            );
            gl::ReadPixels(
                0,
                0,
                4,
                4,
                gl::DEPTH_COMPONENT,
                gl::FLOAT,
                out.as_mut_ptr().cast(),
            );
            gl::BindFramebuffer(gl::READ_FRAMEBUFFER, 0);
            gl::DeleteFramebuffers(1, &raw const fbo);
        }
        for d in out {
            assert!((d - 0.5).abs() < 1e-6, "depth cleared to 0.5, got {d}");
        }
    }

    #[test]
    fn set_texture_and_sampler_binds_a_sampled_texture_for_the_draw() {
        use crate::{GlSampler, GlTexture};
        use ryujinx_graphics_gal::{MagFilter, MinFilter, SamplerCreateInfo, Texture as _};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A solid-green source texture, sampled in the fragment shader.
        let src = GlTexture::new(4, 4);
        src.set_data([0u8, 255, 0, 255].repeat(16));
        let sampler = GlSampler::new(&SamplerCreateInfo::create(
            MinFilter::Nearest,
            MagFilter::Nearest,
        ));

        // Attribute-less fullscreen triangle (from gl_VertexID) + a fragment
        // shader that samples the texture bound at `layout(binding = 0)`.
        let vsrc = "#version 430 core\n\
            out vec2 uv;\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                uv = p;\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(binding = 0) uniform sampler2D tex;\n\
            in vec2 uv;\n out vec4 o;\n\
            void main() { o = texture(tex, uv); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(4, 4);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &src, Some(&sampler));
        pipeline.draw(3, 1, 0, 0);

        let data = rt.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "fragment sampled the bound green texture"
            );
        }
        buffers.clear();
    }

    #[test]
    fn sampler_address_mode_clamps_or_repeats_at_the_edge() {
        use crate::{GlSampler, GlTexture};
        use ryujinx_graphics_gal::{
            AddressMode, MagFilter, MinFilter, SamplerCreateInfo, Texture as _,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A 2x2 source: left column red, right column green (the right edge texel is
        // green). The shader maps the visible screen to uv in [0, 2], so the right
        // part of the target samples uv.x in [1, 2] -- outside the texture, where the
        // address mode decides between clamping to the (green) edge and wrapping
        // back to the (red) left column.
        let src = GlTexture::new(2, 2);
        src.set_data(vec![
            255, 0, 0, 255, 0, 255, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255,
        ]);

        let vsrc = "#version 430 core\n\
            out vec2 uv;\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
                uv = p * 2.0;\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(binding = 0) uniform sampler2D tex;\n\
            in vec2 uv;\n out vec4 o;\n\
            void main() { o = texture(tex, uv); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);

        // Sample the texel just right of centre (pixel x=4 -> uv.x ~= 1.125, outside
        // the texture). Clamp-to-edge gives the green right edge; repeat wraps to the
        // red left column. row-major RGBA, y=4.
        let pixel_4_4 = |t: &GlTexture| {
            let px = t.download();
            let o = (4 * 8 + 4) * 4;
            [px[o], px[o + 1], px[o + 2], px[o + 3]]
        };

        // ClampToEdge (the GAL default): the out-of-range uv clamps to the green edge.
        let clamp = GlSampler::new(&SamplerCreateInfo {
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_p: AddressMode::ClampToEdge,
            ..SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest)
        });
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &src, Some(&clamp));
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(
            pixel_4_4(&rt),
            [0, 255, 0, 255],
            "ClampToEdge samples the green right edge"
        );

        // Repeat: the out-of-range uv wraps back to the red left column.
        let repeat = GlSampler::new(&SamplerCreateInfo {
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
            address_p: AddressMode::Repeat,
            ..SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest)
        });
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &src, Some(&repeat));
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(
            pixel_4_4(&rt),
            [255, 0, 0, 255],
            "Repeat wraps to the red left column"
        );

        buffers.clear();
    }

    #[test]
    fn rasterizer_state_culls_and_discards() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{ColorF, Face, FrontFace};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Attribute-less fullscreen triangle (from gl_VertexID) + a solid-green
        // fragment shader.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: no culling, rasterization on -> the triangle renders green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "control draw renders the green triangle"
        );

        // Cull both faces -> the triangle is culled -> only the black clear remains.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_face_culling(true, Face::FrontAndBack);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "culling both faces discards the triangle"
        );

        // Disable culling but discard before rasterization -> still only the clear.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_face_culling(false, Face::Back);
        pipeline.set_rasterizer_discard(true);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "rasterizer discard produces no fragments"
        );

        // Re-enabling rasterization renders again (state is applied per draw).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_rasterizer_discard(false);
        pipeline.draw(3, 1, 0, 0);
        assert!(all([0, 255, 0, 255]), "clearing discard restores rendering");

        // Front-face winding: the full-screen triangle is wound counter-clockwise
        // in NDC. With back-face culling it survives only when the front face is
        // CounterClockwise (the GL framebuffer keeps the OpenGL bottom-left origin,
        // so `front_face_to_gl` is 1:1 -- no flip, unlike the Vulkan backend).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_face_culling(true, Face::Back);
        pipeline.set_front_face(FrontFace::CounterClockwise);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "CCW front face keeps the CCW triangle under back-face culling"
        );

        // Flipping the declared front face to Clockwise makes the same triangle
        // back-facing -> culled -> black.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_front_face(FrontFace::Clockwise);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "CW front face makes the CCW triangle back-facing"
        );
    }

    #[test]
    fn blend_state_blends_over_the_cleared_background() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{BlendDescriptor, BlendFactor, BlendOp, ColorF};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Attribute-less fullscreen triangle + opaque-green fragment shader.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        let red = ColorF {
            red: 1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        // Half-and-half blend driven entirely by the blend *constant* (so it works
        // with the opaque green fragment): result = src*0.5 + dst*0.5.
        let half_blend = BlendDescriptor {
            enable: true,
            blend_constant: ColorF {
                red: 0.5,
                green: 0.5,
                blue: 0.5,
                alpha: 0.5,
            },
            color_op: BlendOp::Add,
            color_src_factor: BlendFactor::ConstantColor,
            color_dst_factor: BlendFactor::OneMinusConstantColor,
            alpha_op: BlendOp::Add,
            alpha_src_factor: BlendFactor::ConstantAlpha,
            alpha_dst_factor: BlendFactor::OneMinusConstantAlpha,
        };

        // Control: blend disabled -> the green source overwrites the red clear.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.draw(3, 1, 0, 0);
        for texel in rt.download().chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "blend off writes the source colour"
            );
        }

        // Blend on: green over red at the 0.5 constant -> r=g=0.5, b=0, a=1.0.
        // 0.5 in UNORM8 rounds to 127/128, so allow the one-ulp window.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.set_blend_state(0, half_blend);
        pipeline.draw(3, 1, 0, 0);
        for texel in rt.download().chunks_exact(4) {
            assert!(
                (127..=128).contains(&texel[0]),
                "blended red channel ~half: {texel:?}"
            );
            assert!(
                (127..=128).contains(&texel[1]),
                "blended green channel ~half: {texel:?}"
            );
            assert_eq!(texel[2], 0, "blue stays zero: {texel:?}");
            assert_eq!(texel[3], 255, "alpha blends to one: {texel:?}");
        }

        // Disabling blend again restores the overwrite (state is applied per draw).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.set_blend_state(
            0,
            BlendDescriptor {
                enable: false,
                ..half_blend
            },
        );
        pipeline.draw(3, 1, 0, 0);
        for texel in rt.download().chunks_exact(4) {
            assert_eq!(texel, [0, 255, 0, 255], "disabling blend overwrites again");
        }

        // Asymmetric factors catch a source/destination factor swap: src*0 + dst*1
        // keeps the destination (the red clear) and discards the green source. If
        // the src/dst factors were mapped the wrong way round this would render
        // green. (The half-blend above is symmetric and could not catch a swap.)
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.set_blend_state(
            0,
            BlendDescriptor {
                enable: true,
                blend_constant: ColorF {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                },
                color_op: BlendOp::Add,
                color_src_factor: BlendFactor::Zero,
                color_dst_factor: BlendFactor::One,
                alpha_op: BlendOp::Add,
                alpha_src_factor: BlendFactor::Zero,
                alpha_dst_factor: BlendFactor::One,
            },
        );
        pipeline.draw(3, 1, 0, 0);
        for texel in rt.download().chunks_exact(4) {
            assert_eq!(
                texel,
                [255, 0, 0, 255],
                "src*0 + dst*1 keeps the destination (red)"
            );
        }
    }

    #[test]
    fn depth_test_occludes_through_the_gal_pipeline() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, CompareOp, DepthTestDescriptor, Format, IndexType,
            VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Two full-viewport triangles, interleaved pos(vec3)+colour(vec3): a NEAR
        // green one (z=0.25) FIRST, then a FAR red one (z=0.75) LAST.
        let verts: [[f32; 6]; 6] = [
            [-1.0, -1.0, 0.25, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.25, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.25, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.75, 1.0, 0.0, 0.0],
            [3.0, -1.0, 0.75, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 0.75, 1.0, 0.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        let ds = GlTexture::new_depth(8, 8, Format::D24UnormS8Uint);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: depth test OFF -> the far red (drawn last) overwrites the near
        // green, so the result is all red.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([255, 0, 0, 255]),
            "no depth test: last-drawn far red wins"
        );

        // Depth test ON (LESS + write): the far red fails against the near green's
        // written depth, so the near green survives.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "LESS depth test occludes the far red triangle"
        );

        // Disabling the depth test again restores last-drawn-wins (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: false,
            write_enable: false,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([255, 0, 0, 255]),
            "disabling depth test restores last-drawn-wins"
        );

        buffers.clear();
    }

    #[test]
    fn stencil_test_masks_through_the_gal_pipeline() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, CompareOp, Format, IndexType, StencilOp, StencilTestDescriptor,
            VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Two full-viewport triangles at the same depth (z=0.5): green FIRST, red
        // LAST, interleaved pos(vec3)+colour(vec3).
        let verts: [[f32; 6]; 6] = [
            [-1.0, -1.0, 0.5, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.5, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.5, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.5, 1.0, 0.0, 0.0],
            [3.0, -1.0, 0.5, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 0.5, 1.0, 0.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        let ds = GlTexture::new_depth(8, 8, Format::D24UnormS8Uint);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Stencil passes where the buffer is 0 and writes 1 on pass: the first
        // (green) triangle passes everywhere and bumps the stencil to 1; the second
        // (red) triangle then fails `== 0` everywhere and is masked out.
        let stencil = StencilTestDescriptor {
            test_enable: true,
            front_func: CompareOp::Equal,
            front_s_fail: StencilOp::Keep,
            front_dp_pass: StencilOp::IncrementAndClamp,
            front_dp_fail: StencilOp::Keep,
            front_func_ref: 0,
            front_func_mask: 0xFF,
            front_mask: 0xFF,
            back_func: CompareOp::Equal,
            back_s_fail: StencilOp::Keep,
            back_dp_pass: StencilOp::IncrementAndClamp,
            back_dp_fail: StencilOp::Keep,
            back_func_ref: 0,
            back_func_mask: 0xFF,
            back_mask: 0xFF,
        };

        // Control: stencil OFF -> the red triangle (drawn last) overwrites green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([255, 0, 0, 255]),
            "no stencil test: last-drawn red wins"
        );

        // Stencil ON -> green writes stencil=1, red is masked out -> all green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_stencil_test(stencil);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "stencil test masks the second (red) triangle"
        );

        // Disabling the stencil test again restores last-drawn-wins (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_stencil_test(StencilTestDescriptor {
            test_enable: false,
            ..stencil
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all([255, 0, 0, 255]),
            "disabling stencil test restores last-drawn-wins"
        );

        buffers.clear();
    }

    #[test]
    fn depth_bias_pushes_geometry_through_the_gal_pipeline() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, CompareOp, DepthTestDescriptor, Format, IndexType,
            PolygonModeMask, VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A single full-viewport green triangle sitting exactly on the far plane
        // (z = 1.0), which is the value the render core clears the depth buffer to;
        // interleaved pos(vec3)+colour(vec3).
        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 1.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 1.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 1.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        let ds = GlTexture::new_depth(8, 8, Format::D24UnormS8Uint);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: depth test OFF -> the far-plane triangle is rasterized (proving
        // it covers the target and is not clipped away), so the result is green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "no depth test: the far-plane triangle draws"
        );

        // Depth test LESS against the depth cleared to 1.0: the triangle's depth is
        // exactly 1.0, so `1.0 < 1.0` fails and nothing is drawn (stays black).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "without bias the equal-depth triangle fails LESS"
        );

        // A negative constant depth bias pushes the triangle's depth below 1.0, so
        // it now passes the LESS test and the green triangle is drawn.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_bias(PolygonModeMask::FILL, 0.0, -512.0, 0.0);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "negative depth bias makes the triangle pass LESS"
        );

        // Removing the bias (no enables) restores the failing case (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_bias(PolygonModeMask::empty(), 0.0, 0.0, 0.0);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "clearing the bias restores the LESS failure"
        );

        buffers.clear();
    }

    #[test]
    fn depth_clamp_keeps_geometry_beyond_the_far_plane() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A single full-viewport green triangle entirely BEYOND the far plane
        // (clip z = 2.0 > w = 1.0): without depth clamp it is z-clipped away; with
        // GL_DEPTH_CLAMP it survives (its depth clamped to the far plane).
        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 2.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 2.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 2.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: no depth clamp -> the beyond-far triangle is clipped -> black.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "without depth clamp the beyond-far triangle is clipped"
        );

        // Depth clamp ON -> the triangle survives (depth clamped to far) -> green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_depth_clamp(true);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "depth clamp keeps the beyond-far triangle"
        );

        // Disabling depth clamp again restores clipping (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_depth_clamp(false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 0, 0, 255]),
            "clearing depth clamp restores clipping"
        );

        buffers.clear();
    }

    #[test]
    fn logic_op_xors_through_the_gal_pipeline() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, LogicalOp, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A single full-viewport green triangle, interleaved pos(vec3)+colour(vec3).
        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let white = ColorF {
            red: 1.0,
            green: 1.0,
            blue: 1.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: no logic op -> the green source overwrites the white clear.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, white);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(all([0, 255, 0, 255]), "no logic op writes the green source");

        // XOR the green source (0x00,0xFF,0x00,0xFF) with the white destination
        // (0xFF each) -> (0xFF,0x00,0xFF,0x00). The logic op replaces blending.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, white);
        pipeline.set_logic_op_state(true, LogicalOp::Xor);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([255, 0, 255, 0]),
            "XOR logic op combines source and destination bits"
        );

        // Disabling the logic op restores the plain green write (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, white);
        pipeline.set_logic_op_state(false, LogicalOp::Xor);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "disabling the logic op restores the green write"
        );

        buffers.clear();
    }

    #[test]
    fn polygon_mode_line_leaves_the_interior_unfilled() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, PolygonMode, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A full-viewport green triangle whose interior centre is far from every
        // edge, interleaved pos(vec3)+colour(vec3).
        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        // The centre texel (4,4) is firmly inside the triangle, away from every
        // edge, so it is filled only when the polygon mode is FILL.
        let center = || {
            let p = rt.download();
            let o = (4 * 8 + 4) * 4;
            [p[o], p[o + 1], p[o + 2], p[o + 3]]
        };

        // Control: FILL (default) -> the triangle's interior is filled green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(center(), [0, 255, 0, 255], "FILL mode fills the interior");

        // LINE -> only the triangle's edges are drawn, so the interior centre stays
        // the cleared black.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_polygon_mode(PolygonMode::Line, PolygonMode::Line);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            center(),
            [0, 0, 0, 255],
            "LINE mode leaves the interior unfilled"
        );

        // Restoring FILL fills the interior again (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_polygon_mode(PolygonMode::Fill, PolygonMode::Fill);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            center(),
            [0, 255, 0, 255],
            "restoring FILL fills the interior again"
        );

        buffers.clear();
    }

    #[test]
    fn line_width_widens_the_wireframe_edges() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, PolygonMode, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };

        // A width > 1 only widens the wireframe when the implementation supports
        // wide aliased lines; gate the comparison on the reported range.
        let mut range = [0.0f32; 2];
        // SAFETY: a GL context is current (`_ctx`); `range` holds 2 floats.
        unsafe { gl::GetFloatv(gl::ALIASED_LINE_WIDTH_RANGE, range.as_mut_ptr()) };
        if range[1] < 3.0 {
            eprintln!(
                "skipping line-width test: max aliased line width {} < 3",
                range[1]
            );
            return;
        }

        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A green triangle well inside the 16x16 target, so its wireframe edges are
        // interior lines (unambiguous, unlike edges on the viewport boundary).
        let verts: [[f32; 6]; 3] = [
            [-0.6, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.6, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.6, 0.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(16, 16);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        // Wireframe: only the triangle's edges are drawn, so widening the line
        // strictly increases the number of covered (green) texels.
        pipeline.set_polygon_mode(PolygonMode::Line, PolygonMode::Line);

        let count_green = || {
            rt.download()
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        // Width 1: the thin wireframe edges.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_line_parameters(1.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let thin = count_green();
        assert!(thin > 0, "the width-1 wireframe draws some edge texels");

        // Width 3: the same edges, wider -> strictly more covered texels.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_line_parameters(3.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let wide = count_green();
        assert!(
            wide > thin,
            "a wider line covers more edge texels ({wide} > {thin})"
        );

        // Back to width 1 restores the thin count (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_line_parameters(1.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            count_green(),
            thin,
            "restoring width 1 restores the thin wireframe"
        );

        buffers.clear();
    }

    #[test]
    fn depth_mode_selects_the_clip_depth_range() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, DepthMode, Format, IndexType, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };

        // Selecting the clip depth range needs glClipControl (GL 4.5 /
        // ARB_clip_control); skip when the entry point is unavailable.
        if !gl::ClipControl::is_loaded() {
            eprintln!("skipping depth-mode test: glClipControl unavailable");
            return;
        }

        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A full-viewport green triangle at clip z = -0.5: inside the `[-1, 1]`
        // clip range, but in front of the `[0, 1]` near plane (so clipped there).
        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, -0.5, 0.0, 1.0, 0.0],
            [3.0, -1.0, -0.5, 0.0, 1.0, 0.0],
            [-1.0, 3.0, -0.5, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // `[-1, 1]` range: z = -0.5 is inside the clip volume -> the triangle draws.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_depth_mode(DepthMode::MinusOneToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "[-1,1] range keeps the z=-0.5 triangle"
        );

        // `[0, 1]` range: z = -0.5 is in front of the near plane -> clipped away.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_depth_mode(DepthMode::ZeroToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(all([0, 0, 0, 255]), "[0,1] range clips the z=-0.5 triangle");

        // Back to `[-1, 1]` restores the draw (per-draw state).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_depth_mode(DepthMode::MinusOneToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "restoring [-1,1] keeps the triangle again"
        );

        buffers.clear();
    }

    #[test]
    fn primitive_restart_splits_the_triangle_strip() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, PrimitiveTopology, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Six green vertices forming two triangles separated by a central gap. As a
        // continuous triangle strip the two "bridge" triangles fill the gap; a
        // restart between them removes the bridges, covering strictly fewer texels.
        let verts: [[f32; 6]; 6] = [
            [-0.8, -0.6, 0.0, 0.0, 1.0, 0.0],
            [-0.8, 0.6, 0.0, 0.0, 1.0, 0.0],
            [-0.2, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.2, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.8, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let plain: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let restart: [u16; 7] = [0, 1, 2, 0xFFFF, 3, 4, 5];
        let plain_bytes: Vec<u8> = plain.iter().flat_map(|i| i.to_le_bytes()).collect();
        let restart_bytes: Vec<u8> = restart.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo_plain = buffers.create(plain_bytes.len());
        buffers.set_data(ibo_plain, 0, &plain_bytes);
        let ibo_restart = buffers.create(restart_bytes.len());
        buffers.set_data(ibo_restart, 0, &restart_bytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(16, 16);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_primitive_topology(PrimitiveTopology::TriangleStrip);
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let count_green = || {
            rt.download()
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        // Continuous strip (restart off): the two bridge triangles fill the gap.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo_plain,
                offset: 0,
                size: i32::try_from(plain_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        let continuous = count_green();
        assert!(continuous > 0, "the continuous strip covers some texels");

        // Restart strip: the 0xFFFF sentinel breaks the strip into two triangles,
        // so the bridge texels are no longer covered.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_primitive_restart(true, 0xFFFF);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo_restart,
                offset: 0,
                size: i32::try_from(restart_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed(7, 1, 0, 0, 0);
        let split = count_green();
        assert!(split > 0, "the split strip still draws the two triangles");
        assert!(
            continuous > split,
            "restart removes the bridge texels ({continuous} > {split})"
        );

        buffers.clear();
    }

    #[test]
    fn instanced_draw_renders_each_instance() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            BufferRange, ColorF, Format, IndexType, VertexAttribDescriptor, VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A small green triangle near the left. The instanced vertex shader offsets
        // each instance right by `gl_InstanceID * 0.4`, so N instances draw N
        // separated triangles -> the green-texel count grows with the count.
        let verts: [[f32; 6]; 3] = [
            [-0.9, -0.8, 0.0, 0.0, 1.0, 0.0],
            [-0.6, -0.8, 0.0, 0.0, 1.0, 0.0],
            [-0.75, 0.8, 0.0, 0.0, 1.0, 0.0],
        ];
        let vbytes: Vec<u8> = verts
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let indices: [u16; 3] = [0, 1, 2];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        let vbo = buffers.create(vbytes.len());
        buffers.set_data(vbo, 0, &vbytes);
        let ibo = buffers.create(ibytes.len());
        buffers.set_data(ibo, 0, &ibytes);

        let vsrc = "#version 430\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() {\n\
                float offset = float(gl_InstanceID) * 0.4;\n\
                gl_Position = vec4(pos.x + offset, pos.y, pos.z, 1.0);\n\
                c = color;\n\
            }\n";
        let fsrc = "#version 430\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(16, 16);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vbo,
                offset: 0,
                size: i32::try_from(vbytes.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ibo,
                offset: 0,
                size: i32::try_from(ibytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let count_green = || {
            rt.download()
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        // One instance: the single left triangle.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let one = count_green();
        assert!(one > 0, "one instance draws the left triangle");

        // Four instances: four separated triangles -> strictly more green texels.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 4, 0, 0, 0);
        let four = count_green();
        assert!(
            four > one,
            "four instances cover more texels than one ({four} > {one})"
        );

        // Back to one instance restores the single-triangle count (per-draw count).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            count_green(),
            one,
            "one instance again restores the single triangle"
        );

        // first_instance exercises the glDrawElementsInstancedBaseInstance branch.
        // In GL, `gl_InstanceID` is always 0-based (the base instance affects only
        // instanced *attribute* fetching, not gl_InstanceID), so a single instance
        // drawn with first_instance=3 still renders at instance 0's position -- the
        // same single-triangle count as first_instance=0. This is the faithful GL
        // behaviour (and differs from Vulkan's gl_InstanceIndex, which includes it).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw_indexed(3, 1, 0, 0, 3);
        assert_eq!(
            count_green(),
            one,
            "GL base instance does not shift gl_InstanceID-based geometry"
        );

        buffers.clear();
    }

    #[test]
    fn viewport_and_scissor_restrict_the_drawn_region() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{ColorF, Rectangle, Viewport, ViewportSwizzle};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Attribute-less fullscreen triangle + solid-green fragment shader.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let green_at = |px: &[u8], x: usize, y: usize| {
            px[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4] == [0, 255, 0, 255]
        };
        // The 4x4 sub-region [2,6) x [2,6) -- symmetric, so its membership is
        // independent of GL's bottom-left readback origin.
        let only_sub_region = || {
            let px = rt.download();
            (0..8).all(|y| {
                (0..8).all(|x| {
                    let inside = (2..6).contains(&x) && (2..6).contains(&y);
                    green_at(&px, x, y) == inside
                })
            })
        };
        let all_green = || rt.download().chunks_exact(4).all(|t| t == [0, 255, 0, 255]);

        // Control: no viewport/scissor -> the green triangle covers the whole target.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw(3, 1, 0, 0);
        assert!(all_green(), "control draw fills the target");

        // Clear full target, then scissor to [2,6) x [2,6): only that 4x4 sub-region turns green.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_scissors(&[Rectangle::new(2, 2, 4, 4)]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            only_sub_region(),
            "scissor clips the draw to the sub-region"
        );

        // Reset the scissor, clear full target, and instead set the viewport to the same sub-region.
        pipeline.set_scissors(&[]);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_viewports(&[Viewport::new(
            Rectangle::new(2.0, 2.0, 4.0, 4.0),
            ViewportSwizzle::PositiveX,
            ViewportSwizzle::PositiveY,
            ViewportSwizzle::PositiveZ,
            ViewportSwizzle::PositiveW,
            0.0,
            1.0,
        )]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            only_sub_region(),
            "viewport maps the draw into the sub-region"
        );

        // Resetting both restores the full-target draw (per-draw state).
        pipeline.set_viewports(&[]);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all_green(),
            "clearing viewport/scissor restores the full draw"
        );
    }

    #[test]
    fn negative_viewport_height_flips_the_y_axis() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{ColorF, Face, FrontFace, Rectangle, Viewport, ViewportSwizzle};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // An attribute-less triangle (wound CCW in NDC) confined to the UPPER half
        // of NDC (y in
        // [0.2, 0.9]). It therefore lands in one window half; a negative-height
        // viewport (Y-flip) must move it to the other half.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p;\n\
                if (gl_VertexID == 0) p = vec2(-0.9, 0.2);\n\
                else if (gl_VertexID == 1) p = vec2(0.9, 0.2);\n\
                else p = vec2(0.0, 0.9);\n\
                gl_Position = vec4(p, 0.0, 1.0);\n\
            }\n";
        let fsrc =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(16, 16);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        // Green texels in the first 8 rows (one window half) and the total.
        let counts = || {
            let px = rt.download();
            let first_half = px
                .chunks_exact(4)
                .take(8 * 16)
                .filter(|t| *t == [0, 255, 0, 255])
                .count();
            let total = px
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count();
            (first_half, total)
        };
        let full = |y: f32, h: f32| {
            Viewport::new(
                Rectangle::new(0.0, y, 16.0, h),
                ViewportSwizzle::PositiveX,
                ViewportSwizzle::PositiveY,
                ViewportSwizzle::PositiveZ,
                ViewportSwizzle::PositiveW,
                0.0,
                1.0,
            )
        };

        // Positive full-target viewport: the upper-NDC triangle lands in one half.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_viewports(&[full(0.0, 16.0)]);
        pipeline.draw(3, 1, 0, 0);
        let (pos_first, pos_total) = counts();
        assert!(
            pos_total > 0,
            "the triangle renders with a positive viewport"
        );

        // Negative-height viewport (region y=16, height=-16): same target rectangle,
        // but Y-flipped (upper-left clip origin), so the triangle moves to the OTHER
        // window half. The total coverage is unchanged.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_viewports(&[full(16.0, -16.0)]);
        pipeline.draw(3, 1, 0, 0);
        let (neg_first, neg_total) = counts();
        assert!(
            neg_total > 0,
            "the triangle still renders with a flipped viewport"
        );
        assert_eq!(
            neg_total, pos_total,
            "the Y-flip moves the triangle, it does not resize it"
        );
        assert_ne!(
            pos_first > 0,
            neg_first > 0,
            "the negative-height viewport moves the green to the opposite window half ({pos_first} vs {neg_first})"
        );

        // Culling stays consistent across the Y-flip: the triangle is wound CCW, so
        // with back-face culling and a CounterClockwise front face it is
        // front-facing and survives under BOTH viewport orientations. (On the
        // headless test GPU, llvmpipe, the upper-left clip origin does not invert the
        // front-face winding, so origin-independent culling holds without the
        // front-face flip the C# applies for spec-conformant desktop GL -- see
        // `apply_rasterizer`.)
        pipeline.set_face_culling(true, Face::Back);
        pipeline.set_front_face(FrontFace::CounterClockwise);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_viewports(&[full(0.0, 16.0)]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            counts().1 > 0,
            "positive viewport keeps the CCW triangle under back-face culling"
        );
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.set_viewports(&[full(16.0, -16.0)]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            counts().1 > 0,
            "the Y-flipped viewport keeps culling consistent"
        );

        buffers.clear();
    }

    #[test]
    fn color_write_mask_blocks_channels_through_the_gal_pipeline() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::ColorF;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Attribute-less fullscreen triangle + solid-green fragment shader.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        let red = ColorF {
            red: 1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };

        let all = |texel: [u8; 4]| rt.download().chunks_exact(4).all(|t| t == texel);

        // Control: full RGBA mask -> the green triangle overwrites every channel.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.draw(3, 1, 0, 0);
        assert!(all([0, 255, 0, 255]), "full mask writes the green source");

        // Mask out red (G|B|A = 0b1110): red stays from the clear -> red + green = yellow.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.set_render_target_color_masks(&[0b1110]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([255, 255, 0, 255]),
            "masking red keeps the cleared red channel"
        );

        // Restoring the full mask overwrites with green again (state is per-draw).
        pipeline.clear_render_target_color(0, 0, 1, 0xF, red);
        pipeline.set_render_target_color_masks(&[0b1111]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all([0, 255, 0, 255]),
            "restoring the mask writes green again"
        );
    }

    #[test]
    fn set_storage_buffer_texture_is_sampled_via_texel_fetch() {
        use crate::{GlSampler, GlTexture};
        use ryujinx_graphics_gal::{Format, MagFilter, MinFilter, SamplerCreateInfo, Texture as _};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A GL buffer of four R32F texels; texel 0 is exactly 10.0.
        let texels: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        let bytes: Vec<u8> = texels.iter().flat_map(|f| f.to_le_bytes()).collect();
        let buf = buffers.create(bytes.len());
        buffers.set_data(buf, 0, &bytes);

        // A buffer texture pointed at that buffer via `set_storage`.
        let tex =
            GlTexture::new_buffer(Format::R32Float).with_buffer_registry(Arc::clone(&buffers));
        tex.set_storage(BufferRange {
            handle: buf,
            offset: 0,
            size: i32::try_from(bytes.len()).unwrap(),
            write: false,
        });
        let sampler = GlSampler::new(&SamplerCreateInfo::create(
            MinFilter::Nearest,
            MagFilter::Nearest,
        ));

        // Fragment shader fetches texel 0 and emits green iff it equals 10.0.
        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(binding = 0) uniform samplerBuffer tex;\n\
            out vec4 o;\n\
            void main() {\n\
                float v = texelFetch(tex, 0).r;\n\
                o = (v == 10.0) ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);\n\
            }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(4, 4);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &tex, Some(&sampler));
        pipeline.draw(3, 1, 0, 0);

        let data = rt.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "buffer-texture texel 0 read back as 10.0"
            );
        }
        buffers.clear();
    }

    #[test]
    fn set_uniform_buffers_feeds_a_ubo_to_the_shader() {
        use crate::GlTexture;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // A UBO holding a green vec4 (std140 layout).
        let color: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        let bytes: Vec<u8> = color.iter().flat_map(|f| f.to_le_bytes()).collect();
        let ubo = buffers.create(bytes.len());
        buffers.set_data(ubo, 0, &bytes);

        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(binding = 0, std140) uniform Block { vec4 color; };\n\
            out vec4 o;\n\
            void main() { o = color; }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(4, 4);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_uniform_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ubo,
                offset: 0,
                size: i32::try_from(bytes.len()).unwrap(),
                write: false,
            },
        }]);
        pipeline.draw(3, 1, 0, 0);

        let data = rt.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "fragment read the green UBO colour"
            );
        }
        buffers.clear();
    }

    #[test]
    fn set_image_allows_shader_image_store() {
        use crate::GlTexture;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        let img = GlTexture::new(4, 4); // the image the shader writes into
        let rt = GlTexture::new(4, 4); // a dummy colour target for the draw

        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(binding = 0, rgba8) uniform writeonly image2D img;\n\
            out vec4 o;\n\
            void main() {\n\
                imageStore(img, ivec2(gl_FragCoord.xy), vec4(0.0, 0.0, 1.0, 1.0));\n\
                o = vec4(0.0);\n\
            }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_program(&program);
        pipeline.set_image(ShaderStage::Fragment, 0, &img);
        pipeline.draw(3, 1, 0, 0);

        // Read back the image the shader stored into (not the dummy RT).
        let data = img.download();
        for texel in data.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 0, 255, 255],
                "shader image-stored blue into the bound image"
            );
        }
        buffers.clear();
    }

    #[test]
    fn transform_feedback_captures_vertex_outputs() {
        use ryujinx_graphics_gal::PrimitiveTopology;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Transform-feedback target: three f32 slots, zero-initialised.
        let tf = buffers.create(3 * 4);
        buffers.set_data(tf, 0, &[0u8; 12]);

        // A vertex shader that captures `gl_VertexID + 100` via an `xfb_*`
        // qualifier (the form the translator now emits); a trivial fragment
        // shader (rasterization is discarded during capture).
        let vsrc = "#version 440 core\n\
            layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 4) out float captured;\n\
            void main() { captured = float(gl_VertexID) + 100.0; gl_Position = vec4(0.0); }\n";
        let fsrc = "#version 440 core\nout vec4 o;\nvoid main() { o = vec4(0.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        pipeline.set_program(&program);
        pipeline.set_transform_feedback_buffers(&[BufferRange {
            handle: tf,
            offset: 0,
            size: 12,
            write: true,
        }]);
        pipeline.begin_transform_feedback(PrimitiveTopology::Points);
        pipeline.draw(3, 1, 0, 0);
        pipeline.end_transform_feedback();

        let data = buffers.get_data(tf, 0, 12);
        let vals: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            vals,
            vec![100.0, 101.0, 102.0],
            "vertex outputs captured to the TF buffer"
        );
        buffers.clear();
    }

    #[test]
    fn multiple_draws_accumulate_without_implicit_clear() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{ColorF, Rectangle};
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let f_red =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n";
        let f_green =
            "#version 430 core\n out vec4 o;\n void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        let prog_red = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(f_red.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        let prog_green = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(f_green.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(prog_red.is_linked() && prog_green.is_linked());

        let rt = GlTexture::new(8, 8);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(
            0,
            0,
            1,
            0xF,
            ColorF {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            },
        );

        // Draw 1: left half red.
        pipeline.set_program(&prog_red);
        pipeline.set_scissors(&[Rectangle::new(0, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);

        // Draw 2: right half green (must NOT wipe the left half!).
        pipeline.set_program(&prog_green);
        pipeline.set_scissors(&[Rectangle::new(4, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);

        let px = rt.download();
        let at = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * 8 + x) * 4;
            [px[o], px[o + 1], px[o + 2], px[o + 3]]
        };
        assert_eq!(
            at(1, 4),
            [255, 0, 0, 255],
            "first draw survives on left half"
        );
        assert_eq!(
            at(6, 4),
            [0, 255, 0, 255],
            "second draw lands on right half"
        );
        buffers.clear();
    }

    #[test]
    fn mrt_renders_to_two_color_targets_with_independent_masks() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::ColorF;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        let vsrc = "#version 430 core\n\
            void main() {\n\
                vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n\
                gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n";
        let fsrc = "#version 430 core\n\
            layout(location = 0) out vec4 o0;\n\
            layout(location = 1) out vec4 o1;\n\
            void main() {\n\
                o0 = vec4(1.0, 0.0, 0.0, 1.0);\n\
                o1 = vec4(1.0, 1.0, 1.0, 1.0);\n\
            }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt0 = GlTexture::new(4, 4);
        let rt1 = GlTexture::new(4, 4);
        let black = ColorF {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        pipeline.set_render_targets(&[Some(&rt0), Some(&rt1)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, black);
        pipeline.clear_render_target_color(1, 0, 1, 0xF, black);
        pipeline.set_program(&program);
        // RT0 writes all RGBA; RT1 writes only Blue + Alpha (0b1100).
        pipeline.set_render_target_color_masks(&[0b1111, 0b1100]);
        pipeline.draw(3, 1, 0, 0);

        assert!(
            rt0.download()
                .chunks_exact(4)
                .all(|t| t == [255, 0, 0, 255]),
            "RT0 is red"
        );
        assert!(
            rt1.download()
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255]),
            "RT1 honours B+A mask"
        );
        buffers.clear();
    }

    #[test]
    fn guest_depth_texture_persists_across_separate_draws() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::{
            ColorF, CompareOp, DepthTestDescriptor, Format, VertexAttribDescriptor,
            VertexBufferDescriptor,
        };
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // Vertex stream 0: positions; vertex stream 1: colours (tests multi-stream VBOs + non-indexed draw!).
        let pos: [[f32; 3]; 6] = [
            [-1.0, -1.0, 0.25],
            [3.0, -1.0, 0.25],
            [-1.0, 3.0, 0.25], // near
            [-1.0, -1.0, 0.75],
            [3.0, -1.0, 0.75],
            [-1.0, 3.0, 0.75], // far
        ];
        let col: [[f32; 3]; 6] = [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0], // green
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0], // red
        ];
        let pbytes: Vec<u8> = pos.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let cbytes: Vec<u8> = col.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let pbuf = buffers.create(pbytes.len());
        let cbuf = buffers.create(cbytes.len());
        buffers.set_data(pbuf, 0, &pbytes);
        buffers.set_data(cbuf, 0, &cbytes);

        let vsrc = "#version 430 core\n\
            layout(location = 0) in vec3 pos;\n\
            layout(location = 1) in vec3 color;\n\
            out vec3 c;\n\
            void main() { gl_Position = vec4(pos, 1.0); c = color; }\n";
        let fsrc =
            "#version 430 core\n in vec3 c;\n out vec4 o;\n void main() { o = vec4(c, 1.0); }\n";
        let program = GlProgram::new(&[
            ShaderSource {
                code: Some(vsrc.into()),
                binary_code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Glsl,
            },
            ShaderSource {
                code: Some(fsrc.into()),
                binary_code: None,
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Glsl,
            },
        ]);
        assert!(program.is_linked());

        let rt = GlTexture::new(4, 4);
        let ds = GlTexture::new_depth(4, 4, Format::D32Float);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_program(&program);
        pipeline.set_vertex_buffers(&[
            VertexBufferDescriptor {
                buffer: BufferRange {
                    handle: pbuf,
                    offset: 0,
                    size: i32::try_from(pbytes.len()).unwrap(),
                    write: false,
                },
                stride: 12,
                divisor: 0,
            },
            VertexBufferDescriptor {
                buffer: BufferRange {
                    handle: cbuf,
                    offset: 0,
                    size: i32::try_from(cbytes.len()).unwrap(),
                    write: false,
                },
                stride: 12,
                divisor: 0,
            },
        ]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 1,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.clear_render_target_color(
            0,
            0,
            1,
            0xF,
            ColorF {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            },
        );
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });

        // Draw 1: near green (first_vertex = 0) writes depth 0.25 to `ds`.
        pipeline.draw(3, 1, 0, 0);
        // Draw 2: far red (first_vertex = 3) must fail depth test against `ds`!
        pipeline.draw(3, 1, 3, 0);

        assert!(
            rt.download().chunks_exact(4).all(|t| t == [0, 255, 0, 255]),
            "depth written in draw 1 persists into draw 2 and occludes far red",
        );
        buffers.clear();
    }

    #[test]
    fn non_rgba8_color_texture_and_compute_resources_work() {
        use crate::GlTexture;
        use ryujinx_graphics_gal::Format;
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(Arc::clone(&buffers));

        // R32G32B32A32Float image written by a compute shader reading from a UBO + SSBO.
        let img = GlTexture::new_color(2, 2, Format::R32G32B32A32Float);
        let ubo_vals: [f32; 4] = [1.5, 2.5, 3.5, 4.5];
        let ubo_bytes: Vec<u8> = ubo_vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        let ubo = buffers.create(ubo_bytes.len());
        buffers.set_data(ubo, 0, &ubo_bytes);

        let ssbo_vals: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        let ssbo_bytes: Vec<u8> = ssbo_vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        let ssbo = buffers.create(ssbo_bytes.len());
        buffers.set_data(ssbo, 0, &ssbo_bytes);

        let comp = "#version 430 core\n\
            layout(local_size_x = 2, local_size_y = 2) in;\n\
            layout(binding = 0, std140) uniform Params { vec4 bias; };\n\
            layout(binding = 0, std430) readonly buffer Scale { vec4 scale; };\n\
            layout(binding = 0, rgba32f) uniform writeonly image2D out_img;\n\
            void main() {\n\
                imageStore(out_img, ivec2(gl_GlobalInvocationID.xy), bias + scale);\n\
            }\n";
        let program = GlProgram::new(&[ShaderSource {
            code: Some(comp.into()),
            binary_code: None,
            stage: ShaderStage::Compute,
            language: TargetLanguage::Glsl,
        }]);
        assert!(program.is_linked());

        pipeline.set_program(&program);
        pipeline.set_uniform_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ubo,
                offset: 0,
                size: i32::try_from(ubo_bytes.len()).unwrap(),
                write: false,
            },
        }]);
        pipeline.set_storage_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ssbo,
                offset: 0,
                size: i32::try_from(ssbo_bytes.len()).unwrap(),
                write: false,
            },
        }]);
        pipeline.set_image(ShaderStage::Compute, 0, &img);
        pipeline.dispatch_compute(1, 1, 1);
        pipeline.barrier();

        let raw = img.download();
        assert_eq!(raw.len(), 2 * 2 * 16);
        let floats: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for px in floats.chunks_exact(4) {
            assert_eq!(
                px,
                [11.5, 22.5, 33.5, 44.5],
                "compute wrote RGBA32F from UBO+SSBO"
            );
        }
        buffers.clear();
    }

    #[test]
    fn cleared_texture_array_slots_remove_stale_pipeline_bindings() {
        use crate::{GlTexture, GlTextureArray};
        use ryujinx_graphics_gal::TextureArray;

        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(buffers);

        let unrelated = GlTexture::non_owning_for_test(99, gl::TEXTURE_2D, gl::RGBA8);
        let tex0 = GlTexture::non_owning_for_test(11, gl::TEXTURE_2D, gl::RGBA8);
        let tex1 = GlTexture::non_owning_for_test(22, gl::TEXTURE_2D, gl::RGBA8);
        let tex2 = GlTexture::non_owning_for_test(33, gl::TEXTURE_2D, gl::RGBA8);

        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 1, &unrelated, None);

        let array = GlTextureArray::new(3, false);
        array.set_textures(0, &[&tex0, &tex1, &tex2]);
        pipeline.set_texture_array(ShaderStage::Fragment, 4, &array);

        let mut bound: Vec<(u32, u32)> = pipeline
            .state
            .lock()
            .expect("pipeline state")
            .texture_bindings
            .iter()
            .map(|b| (b.unit, b.texture))
            .collect();
        bound.sort_unstable();
        assert_eq!(bound, vec![(1, 99), (4, 11), (5, 22), (6, 33)]);

        array.clear_textures(&[0, 2]);
        pipeline.set_texture_array(ShaderStage::Fragment, 4, &array);

        let mut bound: Vec<(u32, u32)> = pipeline
            .state
            .lock()
            .expect("pipeline state")
            .texture_bindings
            .iter()
            .map(|b| (b.unit, b.texture))
            .collect();
        bound.sort_unstable();
        assert_eq!(bound, vec![(1, 99), (5, 22)]);
    }

    #[test]
    fn cleared_image_array_slots_remove_stale_pipeline_bindings() {
        use crate::{GlImageArray, GlTexture};
        use ryujinx_graphics_gal::ImageArray;

        let buffers = Arc::new(GlBufferRegistry::default());
        let pipeline = GlPipeline::new(buffers);

        let unrelated = GlTexture::non_owning_for_test(88, gl::TEXTURE_2D, gl::RGBA8);
        let img0 = GlTexture::non_owning_for_test(41, gl::TEXTURE_2D, gl::RGBA8);
        let img1 = GlTexture::non_owning_for_test(42, gl::TEXTURE_2D, gl::RGBA32F);
        let img2 = GlTexture::non_owning_for_test(43, gl::TEXTURE_2D, gl::RGBA8);

        pipeline.set_image(ShaderStage::Compute, 0, &unrelated);

        let array = GlImageArray::new(3, false);
        array.set_images(0, &[&img0, &img1, &img2]);
        pipeline.set_image_array(ShaderStage::Compute, 3, &array);

        let mut bound: Vec<(u32, u32)> = pipeline
            .state
            .lock()
            .expect("pipeline state")
            .image_bindings
            .iter()
            .map(|b| (b.unit, b.texture))
            .collect();
        bound.sort_unstable();
        assert_eq!(bound, vec![(0, 88), (3, 41), (4, 42), (5, 43)]);

        array.clear_images(&[1]);
        pipeline.set_image_array(ShaderStage::Compute, 3, &array);

        let mut bound: Vec<(u32, u32)> = pipeline
            .state
            .lock()
            .expect("pipeline state")
            .image_bindings
            .iter()
            .map(|b| (b.unit, b.texture))
            .collect();
        bound.sort_unstable();
        assert_eq!(bound, vec![(0, 88), (3, 41), (5, 43)]);
    }
}
