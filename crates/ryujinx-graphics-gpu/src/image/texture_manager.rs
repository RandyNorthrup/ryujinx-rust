// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The top-level texture manager -- the engine-facing facade over the binding
//! layer plus the channel's render-target state.
//!
//! `TextureManager` owns the graphics and compute `TextureBindingsManager`s
//! and routes the engine's per-draw / per-dispatch binding calls to them, and
//! tracks the bound render-target color / depth-stencil textures, the host
//! framebuffer attachments derived from them, the render-target resolution
//! scale, and the host clip region. Mirrors C#
//! `Ryujinx.Graphics.Gpu.Image.TextureManager`.
//!
//! The C# class also owns the texture/sampler pool caches and reaches the
//! backend through `GpuContext`/`GpuChannel` back-references; this port threads
//! those dependencies as explicit arguments instead (the channel pool caches,
//! texture cache, memory manager, and pipeline are passed into the commit
//! calls), matching the rest of the crate.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ryujinx_graphics_gal::{Pipeline, Renderer};

use super::TextureScaleMode;
use super::sampler::Sampler;
use super::sampler_pool_cache::SamplerPoolCache;
use super::texture::Texture;
use super::texture_binding_info::TextureBindingInfo;
use super::texture_bindings_manager::{BindingsCommit, CbufWordReader, TextureBindingsManager};
use super::texture_cache::TextureCache;
use super::texture_pool_cache::TexturePoolCache;
use crate::constants::TOTAL_RENDER_TARGETS;
use crate::engine::types::SamplerIndex;
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{BufferCache, MemoryManager, PhysicalMemory};
use crate::shader::{CachedShaderBindings, ShaderSpecializationState};

/// Identity of a host texture bound to the host framebuffer: the owning cached
/// texture (by `Arc` pointer) plus its invalidation sequence number, which
/// increments whenever the host texture backing it is swapped. Stands in for
/// the C# `ITexture` reference comparisons on `_rtHostColors` / `_rtHostDs`,
/// since host textures are owned by their cache texture in this port and are
/// not reference-comparable.
type HostTextureId = (usize, i32);

/// Result of [`TextureManager::commit_graphics_bindings`]. Mirrors the C#
/// `CommitGraphicsBindings` return value plus its `out bool scaleMismatch`
/// parameter, with the bound-count diagnostic the Rust binding layer reports.
#[derive(Debug, Clone, Copy)]
pub struct GraphicsBindingsCommit {
    /// `true` if all bound textures match the current shader specialization
    /// state, `false` otherwise (the C# return value).
    pub spec_state_matches: bool,
    /// `true` if there is a scale mismatch in the render targets, indicating
    /// they must be re-evaluated (the C# `out scaleMismatch` parameter).
    pub scale_mismatch: bool,
    /// Number of texture bindings successfully bound.
    pub bound: usize,
}

/// Owns the graphics + compute binding managers, routes binding calls, and
/// tracks the channel's render-target state. Mirrors C# `TextureManager`.
pub struct TextureManager<R: Renderer + 'static> {
    graphics: TextureBindingsManager<R>,
    compute: TextureBindingsManager<R>,

    /// Bound render-target color textures (C# `_rtColors`).
    rt_colors: [Option<Arc<Texture<R>>>; TOTAL_RENDER_TARGETS],
    /// Host texture identities last passed to the backend for each color slot
    /// (C# `_rtHostColors`).
    rt_host_colors: [Option<HostTextureId>; TOTAL_RENDER_TARGETS],
    /// Whether each bound color target has been signalled as a modifying
    /// binding (C# `_rtColorsBound`).
    rt_colors_bound: [bool; TOTAL_RENDER_TARGETS],
    /// Bound render-target depth-stencil texture (C# `_rtDepthStencil`).
    rt_depth_stencil: Option<Arc<Texture<R>>>,
    /// Host texture identity last passed to the backend for the depth-stencil
    /// slot (C# `_rtHostDs`).
    rt_host_ds: Option<HostTextureId>,
    /// Whether the bound depth-stencil target has been signalled as a
    /// modifying binding (C# `_rtDsBound`).
    rt_ds_bound: bool,
    /// Global texture invalidation generation up to which the host attachments
    /// are known to match all of the state above, if they do.
    rt_settled_gen: Option<u64>,

    /// Width of the host clip region (C# `ClipRegionWidth`).
    clip_region_width: i32,
    /// Height of the host clip region (C# `ClipRegionHeight`).
    clip_region_height: i32,
    /// The scaling factor applied to all currently bound render targets (C#
    /// `RenderTargetScale`).
    render_target_scale: f32,
    /// Cross-thread flag set by `MemoryManager` unmap/remap callbacks so
    /// guest-programmed pool addresses are re-translated on the next commit.
    reload_pools_flag: Arc<AtomicBool>,
    /// Temporary `RYUJINX_FRAME_DUMP` tracking for the active graphics pass.
    dump_gfx_draws: u32,
    dump_gfx_mesh_draws: u32,
    dump_gfx_shaders: Vec<(u64, u64, bool)>,
    dump_gfx_state: String,
    /// Most recently bound 2D display/scene color render target (`rt0`, `>= 480x270`),
    /// used to disambiguate live scene color from temporal history in Switch 2
    /// multi-pass `HMMA` DLSS/DLAA pipelines.
    last_gfx_color_rt: Option<Arc<Texture<R>>>,
}

impl<R: Renderer + 'static> Default for TextureManager<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Renderer + 'static> TextureManager<R> {
    /// Create an empty texture manager. Mirrors the C# constructor (minus the
    /// pool caches and bindings-array cache, which are channel-owned and
    /// threaded through the commit calls in this port).
    #[must_use]
    pub fn new() -> Self {
        Self {
            graphics: TextureBindingsManager::new(),
            compute: TextureBindingsManager::new(),
            rt_colors: std::array::from_fn(|_| None),
            rt_host_colors: [None; TOTAL_RENDER_TARGETS],
            rt_colors_bound: [false; TOTAL_RENDER_TARGETS],
            rt_depth_stencil: None,
            rt_host_ds: None,
            rt_ds_bound: false,
            rt_settled_gen: None,
            clip_region_width: 0,
            clip_region_height: 0,
            render_target_scale: 1.0,
            reload_pools_flag: Arc::new(AtomicBool::new(false)),
            dump_gfx_draws: 0,
            dump_gfx_mesh_draws: 0,
            dump_gfx_shaders: Vec::new(),
            dump_gfx_state: String::new(),
            last_gfx_color_rt: None,
        }
    }

    /// Records a draw or clear into the currently bound render targets during `RYUJINX_FRAME_DUMP`.
    pub fn frame_dump_record_draw(&mut self, vs_or_mesh_va: u64, fs_va: u64, is_mesh: bool) {
        if is_mesh {
            crate::frame_dump::notify_mesh_draw();
        }
        if !crate::frame_dump::is_active() {
            return;
        }
        self.dump_gfx_draws = self.dump_gfx_draws.saturating_add(1);
        if is_mesh {
            self.dump_gfx_mesh_draws = self.dump_gfx_mesh_draws.saturating_add(1);
        }
        let key = (vs_or_mesh_va, fs_va, is_mesh);
        if self.dump_gfx_shaders.len() < 16 && !self.dump_gfx_shaders.contains(&key) {
            self.dump_gfx_shaders.push(key);
        }
    }

    /// Probes RT0 during `RYUJINX_FRAME_DUMP` on `960x540 R11G11B10Float` passes
    /// to pinpoint the exact clear/draw that introduces NaNs.
    pub fn frame_dump_probe_rt0(&self, tag: &str) {
        if !crate::frame_dump::is_active() {
            return;
        }
        if tag == "after-draw" && self.dump_gfx_draws > 6 {
            return;
        }
        let Some(rt0) = self.rt_colors[0].as_ref() else {
            return;
        };
        let info = rt0.info();
        if info.width == 960
            && info.height == 540
            && info.format_info.format == ryujinx_graphics_gal::Format::R11G11B10Float
        {
            crate::frame_dump::dump_texture(990 + u64::from(self.dump_gfx_draws), tag, rt0, false);
        }
    }

    /// Dumps per-draw stats for 1920x1080 render targets during `RYUJINX_FRAME_DUMP`.
    #[allow(clippy::too_many_arguments)]
    pub fn frame_dump_1080p_draw(
        &self,
        vs_va: u64,
        fs_va: u64,
        count: i32,
        indexed: bool,
        blend0: &ryujinx_graphics_gal::BlendDescriptor,
        cwm0: u32,
    ) -> bool {
        if !crate::frame_dump::is_active() {
            return false;
        }
        let Some(rt0) = self.rt_colors[0].as_ref() else {
            return false;
        };
        let info = rt0.info();
        if info.width != 1920 || info.height != 1080 {
            return false;
        }
        let draw_n = self.dump_gfx_draws;
        if draw_n > 20 {
            return false;
        }
        eprintln!(
            "[fd-1080p] draw #{draw_n} V:{vs_va:#x} F:{fs_va:#x} idx={indexed} cnt={count} blend0=(en={} cop={:?} csrc={:?} cdst={:?} aop={:?} asrc={:?} adst={:?} const=({:.2},{:.2},{:.2},{:.2})) cwm0={cwm0:#x}",
            blend0.enable,
            blend0.color_op,
            blend0.color_src_factor,
            blend0.color_dst_factor,
            blend0.alpha_op,
            blend0.alpha_src_factor,
            blend0.alpha_dst_factor,
            blend0.blend_constant.red,
            blend0.blend_constant.green,
            blend0.blend_constant.blue,
            blend0.blend_constant.alpha,
        );
        self.graphics.dump_bound_fragment_textures(draw_n);
        crate::frame_dump::dump_texture(900 + u64::from(draw_n), "rt1080", rt0, false);
        true
    }

    /// Records a draw plus pipeline state summary during `RYUJINX_FRAME_DUMP`.
    #[allow(clippy::too_many_arguments)]
    pub fn frame_dump_record_draw_state(
        &mut self,
        vs_or_mesh_va: u64,
        fs_va: u64,
        is_mesh: bool,
        cwm0: u32,
        depth_test: bool,
        depth_write: bool,
        depth_func: ryujinx_graphics_gal::CompareOp,
        blend0: bool,
    ) {
        self.frame_dump_record_draw(vs_or_mesh_va, fs_va, is_mesh);
        if crate::frame_dump::is_active() && self.dump_gfx_state.is_empty() {
            self.dump_gfx_state = format!(
                "cwm0={cwm0:#x} depth=({depth_test},{depth_write},{depth_func:?}) blend0={blend0}"
            );
        }
    }

    /// Flushes and dumps the currently bound graphics render targets during `RYUJINX_FRAME_DUMP`.
    pub fn frame_dump_flush_gfx(&mut self) {
        if self.dump_gfx_draws == 0 {
            return;
        }
        let pass_id = crate::frame_dump::next_pass_id();
        let sh_list: Vec<String> = self
            .dump_gfx_shaders
            .iter()
            .map(|(v, f, m)| {
                if *m {
                    format!("M:{v:#x}/F:{f:#x}")
                } else {
                    format!("V:{v:#x}/F:{f:#x}")
                }
            })
            .collect();
        eprintln!(
            "[frame-dump] PASS #{pass_id} GFX draws={} mesh={} {} shaders=[{}]",
            self.dump_gfx_draws,
            self.dump_gfx_mesh_draws,
            self.dump_gfx_state,
            sh_list.join(", ")
        );
        let save_png = std::env::var_os("RYUJINX_FRAME_DUMP_NOPNG").is_none();
        for (idx, rt) in self.rt_colors.iter().enumerate() {
            if let Some(tex) = rt {
                crate::frame_dump::dump_texture(pass_id, &format!("rt{idx}"), tex, save_png);
            }
        }
        if let Some(ds) = &self.rt_depth_stencil {
            crate::frame_dump::dump_texture(pass_id, "depth", ds, false);
        }
        self.dump_gfx_draws = 0;
        self.dump_gfx_mesh_draws = 0;
        self.dump_gfx_shaders.clear();
        self.dump_gfx_state.clear();
    }

    /// Dumps storage images written by a compute dispatch during `RYUJINX_FRAME_DUMP`.
    pub fn frame_dump_flush_compute(&mut self, shader_va: u64, grid: (i32, i32, i32)) {
        let written = self.compute.take_last_written_images();
        if !crate::frame_dump::is_active() {
            return;
        }
        let pass_id = crate::frame_dump::next_pass_id();
        if written.is_empty() {
            eprintln!(
                "[frame-dump] PASS #{pass_id} CS-NOIMG shader={shader_va:#x} grid=({},{},{})",
                grid.0, grid.1, grid.2
            );
            return;
        }
        eprintln!(
            "[frame-dump] PASS #{pass_id} CS shader={shader_va:#x} grid=({},{},{}) imgs={}",
            grid.0,
            grid.1,
            grid.2,
            written.len()
        );
        let save_png = std::env::var_os("RYUJINX_FRAME_DUMP_NOPNG").is_none();
        for (idx, tex) in written.iter().enumerate() {
            crate::frame_dump::dump_texture(pass_id, &format!("cs_img{idx}"), tex, save_png);
        }
    }

    #[inline]
    fn is_hmma_color_fmt(fmt: ryujinx_graphics_gal::Format) -> bool {
        use ryujinx_graphics_gal::Format;
        matches!(
            fmt,
            Format::R8G8B8A8Unorm
                | Format::R8G8B8A8Srgb
                | Format::B8G8R8A8Unorm
                | Format::B8G8R8A8Srgb
                | Format::R16G16B16A16Float
                | Format::R16G16B16A16Unorm
                | Format::R10G10B10A2Unorm
                | Format::R11G11B10Float
                | Format::R32G32B32A32Float
        )
    }

    /// Returns `true` when two texture handles refer to the same guest 2D
    /// surface (either the exact same `Arc` or a view/alias at the same
    /// non-zero guest GPU virtual address and dimensions).
    #[inline]
    fn same_texture_surface(a: &Arc<Texture<R>>, b: &Arc<Texture<R>>) -> bool {
        if Arc::ptr_eq(a, b) {
            return true;
        }
        let ai = a.info();
        let bi = b.info();
        ai.gpu_address != 0
            && ai.gpu_address == bi.gpu_address
            && ai.width == bi.width
            && ai.height == bi.height
    }

    /// Returns the best 2D display-sized (`>= 480x270`) color texture bound as a
    /// read-only input on the last compute commit (excluding any `IMAGE_STORE`
    /// output images), preferring the most recently drawn 3D color render target.
    #[must_use]
    pub fn best_compute_color_input(&self) -> Option<Arc<Texture<R>>> {
        use ryujinx_graphics_gal::Target;
        let dst_imgs = self.compute.last_written_images();
        let ro_imgs = self.compute.last_read_images();
        let cs_texs = self.compute.bound_single_textures(0);
        let mut best: Option<(bool, i64, &Arc<Texture<R>>)> = None;
        for cand in cs_texs.iter().chain(ro_imgs.iter()) {
            if dst_imgs.iter().any(|d| Self::same_texture_surface(cand, d)) {
                continue;
            }
            let ci = cand.info();
            if ci.target != Target::Texture2D
                || ci.format_info.is_compressed()
                || !Self::is_hmma_color_fmt(ci.format_info.format)
                || ci.width < 480
                || ci.height < 270
            {
                continue;
            }
            let is_last_rt = self
                .last_gfx_color_rt
                .as_ref()
                .is_some_and(|rt| Self::same_texture_surface(cand, rt));
            let area = i64::from(ci.width) * i64::from(ci.height);
            if best.is_none_or(|(b_rt, b_area, _)| (is_last_rt, area) > (b_rt, b_area)) {
                best = Some((is_last_rt, area, cand));
            }
        }
        best.map(|(_, _, t)| Arc::clone(t))
    }

    /// Accelerates single-pass and multi-pass Switch 2 Ampere `HMMA` Tensor-Core
    /// DLSS/DLAA upscaler & reconstruction compute shaders via native host GPU
    /// linear scaling when the host GPU lacks hardware Tensor Cores
    /// (`VK_KHR_cooperative_matrix`).
    ///
    /// Returns `true` if the pass was accelerated on the GPU and the caller
    /// should skip dispatching the software-emulated `HMMA` shader.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn try_accelerate_hmma_upscaler(
        &self,
        shader_va: u64,
        grid: (i32, i32, i32),
        uses_global_bda: bool,
        has_writable_ssbo: bool,
        in_hmma_chain: bool,
        srgb_to_linear: bool,
        chain_src_color: Option<&Arc<Texture<R>>>,
        pre_chain_src_color: Option<&Arc<Texture<R>>>,
        allow_replace: bool,
        trace: bool,
    ) -> bool {
        use ryujinx_graphics_gal::{Format, Target, Texture as GalTexture, types::Extents2D};

        let dst_imgs = self.compute.last_written_images();
        let ro_imgs = self.compute.last_read_images();
        let cs_texs = self.compute.bound_single_textures(0);

        // Collect candidate upscaled color output images:
        // - Single-pass HMMA requires exactly 1 color destination image >= 1280x720.
        // - Multi-pass DLSS UNet chains (`in_hmma_chain`) may additionally write
        //   internal auxiliary history/guide/luma images alongside the primary
        //   upscaled color output (e.g. 4 total RW images where 1 is 1920x1080
        //   R11G11B10Float color and 3 are history/luma/guide); pick the largest
        //   matching >= 1280x720 color output image(s).
        let upscale_dsts: Vec<&Arc<Texture<R>>> = if !uses_global_bda
            && (in_hmma_chain || !has_writable_ssbo)
            && !dst_imgs.is_empty()
            && dst_imgs.len() <= if in_hmma_chain { 8 } else { 1 }
        {
            let mut max_area = 0i64;
            let mut color_cands: Vec<&Arc<Texture<R>>> = Vec::new();
            for d in dst_imgs {
                let di = d.info();
                if di.target == Target::Texture2D
                    && !di.format_info.is_compressed()
                    && Self::is_hmma_color_fmt(di.format_info.format)
                    && di.width >= 1280
                    && di.height >= 720
                {
                    let area = i64::from(di.width) * i64::from(di.height);
                    if area > max_area {
                        max_area = area;
                    }
                    color_cands.push(d);
                }
            }
            let largest: Vec<&Arc<Texture<R>>> = color_cands
                .into_iter()
                .filter(|d| i64::from(d.info().width) * i64::from(d.info().height) == max_area)
                .collect();
            if !largest.is_empty()
                && largest.len() <= if in_hmma_chain { 2 } else { 1 }
                && largest.iter().skip(1).all(|d| {
                    d.info().width == largest[0].info().width
                        && d.info().height == largest[0].info().height
                })
            {
                largest
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let matched_src: Option<Arc<Texture<R>>> = if upscale_dsts.is_empty() {
            None
        } else {
            let di = upscale_dsts[0].info();
            let dst_aspect = f64::from(di.width) / f64::from(di.height.max(1));
            let min_scale = if in_hmma_chain { 1.0 } else { 1.15 };
            let pick_best = |cands: &[&Arc<Texture<R>>]| -> Option<Arc<Texture<R>>> {
                let mut best: Option<(bool, bool, bool, bool, i64, &Arc<Texture<R>>)> = None;
                for &cand in cands {
                    if dst_imgs.iter().any(|d| Self::same_texture_surface(cand, d)) {
                        continue;
                    }
                    let ci = cand.info();
                    if ci.target != Target::Texture2D
                        || ci.format_info.is_compressed()
                        || !Self::is_hmma_color_fmt(ci.format_info.format)
                        || ci.width < 480
                        || ci.height < 270
                        || ci.width > di.width
                        || ci.height > di.height
                    {
                        continue;
                    }
                    let scale_x = f64::from(di.width) / f64::from(ci.width);
                    let scale_y = f64::from(di.height) / f64::from(ci.height);
                    if !(min_scale..=4.0).contains(&scale_x)
                        || !(min_scale..=4.0).contains(&scale_y)
                    {
                        continue;
                    }
                    if !in_hmma_chain && (ci.width == di.width && ci.height == di.height) {
                        continue;
                    }
                    let cand_aspect = f64::from(ci.width) / f64::from(ci.height.max(1));
                    let aspect_err = (cand_aspect - dst_aspect).abs() / dst_aspect;
                    if aspect_err > 0.12 {
                        continue;
                    }
                    let is_last_rt = self
                        .last_gfx_color_rt
                        .as_ref()
                        .is_some_and(|rt| Self::same_texture_surface(cand, rt));
                    // Prefer strictly smaller low-res color render targets over
                    // full-res 1:1 temporal history / pre-exposure buffers
                    // (avoiding infinite exposure-amplification feedback loops
                    // in multi-pass DLSS chains like Fire Emblem: Fortune's
                    // Weave where a 2560x1440 history buffer is bound alongside
                    // the real 1280x720 scene color), while keeping `is_last_rt`
                    // highest priority so 1:1 DLAA still selects its full-res RT.
                    let is_upscale = ci.width < di.width && ci.height < di.height;
                    // Prefer candidates matching the output aspect ratio exactly
                    // (avoiding padded DLSS latent feature textures like 960x544
                    // over the real 960x540 16:9 color render target) and matching
                    // any destination color format.
                    let exact_aspect = aspect_err < 0.005;
                    let same_fmt = upscale_dsts
                        .iter()
                        .any(|d| d.info().format_info.format == ci.format_info.format);
                    let area = i64::from(ci.width) * i64::from(ci.height);
                    let key = (is_last_rt, is_upscale, exact_aspect, same_fmt, area);
                    if best.is_none_or(|(b_rt, b_up, b_asp, b_fmt, b_area, _)| {
                        key > (b_rt, b_up, b_asp, b_fmt, b_area)
                    }) {
                        best = Some((is_last_rt, is_upscale, exact_aspect, same_fmt, area, cand));
                    }
                }
                best.map(|(_, _, _, _, _, t)| Arc::clone(t))
            };

            let direct: Vec<&Arc<Texture<R>>> = cs_texs.iter().chain(ro_imgs.iter()).collect();
            let direct_hit = pick_best(&direct);
            if direct_hit.is_some() {
                direct_hit
            } else if in_hmma_chain {
                let mut fallbacks: Vec<&Arc<Texture<R>>> = Vec::with_capacity(3);
                if let Some(t) = chain_src_color {
                    fallbacks.push(t);
                }
                if let Some(t) = pre_chain_src_color {
                    fallbacks.push(t);
                }
                if let Some(ref t) = self.last_gfx_color_rt {
                    fallbacks.push(t);
                }
                pick_best(&fallbacks)
            } else {
                None
            }
        };

        if trace {
            static SEEN: std::sync::OnceLock<
                parking_lot::Mutex<std::collections::HashSet<(u64, bool, i32, i32)>>,
            > = std::sync::OnceLock::new();
            let (dw, dh) = dst_imgs
                .first()
                .map_or((0, 0), |d| (d.info().width, d.info().height));
            let key = (shader_va, in_hmma_chain, dw, dh);
            let is_new = SEEN
                .get_or_init(|| parking_lot::Mutex::new(std::collections::HashSet::new()))
                .lock()
                .insert(key);
            if is_new {
                let fmt_list = |list: &[Arc<Texture<R>>]| -> String {
                    list.iter()
                        .map(|t| {
                            let i = t.info();
                            format!(
                                "{}x{}({:?},{:?},va={:#x})",
                                i.width, i.height, i.target, i.format_info.format, i.gpu_address
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let src_desc = matched_src.as_ref().map_or_else(
                    || "none".to_string(),
                    |s| {
                        let i = s.info();
                        format!(
                            "{}x{}({:?},va={:#x})",
                            i.width, i.height, i.format_info.format, i.gpu_address
                        )
                    },
                );
                eprintln!(
                    "[hmma-cs] sh={shader_va:#x} grid=({},{},{}) bda={uses_global_bda} w_ssbo={has_writable_ssbo} chain={in_hmma_chain} srgb2lin={srgb_to_linear} matched={} src={src_desc} tex=[{}] ro_img=[{}] rw_img=[{}]",
                    grid.0,
                    grid.1,
                    grid.2,
                    matched_src.is_some(),
                    fmt_list(&cs_texs),
                    fmt_list(ro_imgs),
                    fmt_list(dst_imgs),
                );
            }
        }

        if !allow_replace {
            return false;
        }
        let Some(src) = matched_src else {
            return false;
        };

        let src_fmt = src.info().format_info.format;
        let src_is_srgb = matches!(src_fmt, Format::R8G8B8A8Srgb | Format::B8G8R8A8Srgb);
        let eff_scale = src.context().effective_res_scale();
        let mut any_blitted = false;
        for dst in &upscale_dsts {
            if eff_scale > 1.0
                && matches!(
                    dst.scale_mode(),
                    TextureScaleMode::Eligible | TextureScaleMode::Scaled
                )
                && (dst.scale_factor() - eff_scale).abs() > f32::EPSILON
            {
                dst.set_scale(eff_scale);
            }
            let dst_fmt = dst.info().format_info.format;
            let dst_is_srgb = matches!(dst_fmt, Format::R8G8B8A8Srgb | Format::B8G8R8A8Srgb);
            let apply_srgb_to_linear = srgb_to_linear && !src_is_srgb && !dst_is_srgb;
            // Compute `imageStore` writes raw un-encoded values to the `Unorm`
            // alias of `*Srgb` storage targets. When the source is non-sRGB
            // (e.g. `R16G16B16A16Float` already holding gamma-encoded color),
            // blit through a `Unorm` view on `dst` so Vulkan does not apply a
            // second linear->sRGB gamma curve.
            let dst_fmt_override = if src_is_srgb {
                None
            } else {
                match dst_fmt {
                    Format::R8G8B8A8Srgb => Some(Format::R8G8B8A8Unorm),
                    Format::B8G8R8A8Srgb => Some(Format::B8G8R8A8Unorm),
                    _ => None,
                }
            };
            let blitted = src.with_host_texture(|src_host| {
                let Some(src_host) = src_host else {
                    return false;
                };
                dst.with_target_and_format_host_texture(
                    Target::Texture2D,
                    dst_fmt_override,
                    |dst_host| {
                        let Some(dst_host) = dst_host else {
                            return false;
                        };
                        let src_rect = Extents2D {
                            x1: 0,
                            y1: 0,
                            x2: src_host.width(),
                            y2: src_host.height(),
                        };
                        let dst_rect = Extents2D {
                            x1: 0,
                            y1: 0,
                            x2: dst_host.width(),
                            y2: dst_host.height(),
                        };
                        if apply_srgb_to_linear {
                            src_host
                                .copy_to_region_srgb_to_linear(dst_host, src_rect, dst_rect, true);
                        } else {
                            src_host.copy_to_region(dst_host, src_rect, dst_rect, true);
                        }
                        true
                    },
                )
            });
            if blitted {
                dst.signal_modified();
                any_blitted = true;
            }
        }
        any_blitted
    }

    /// Shared atomic flag that non-GPU threads (e.g. `MemoryManager::unmap`)
    /// can raise to request pool re-resolution on the next GPU commit.
    #[must_use]
    pub fn reload_pools_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.reload_pools_flag)
    }

    #[inline]
    fn check_reload_pools(&mut self) {
        if self.reload_pools_flag.swap(false, Ordering::AcqRel) {
            self.reload_pools();
        }
    }

    // -----------------------------------------------------------------------
    // Shader bindings
    // -----------------------------------------------------------------------

    /// Sets the texture and image bindings for the compute pipeline. Mirrors
    /// C# `TextureManager.SetComputeBindings`.
    pub fn set_compute_bindings(&mut self, bindings: &CachedShaderBindings) {
        // Compute cached bindings hold a single stage, routed to the binding
        // manager's compute slot (stage 0).
        self.compute.set_texture_bindings_slice(
            0,
            bindings.texture_bindings.first().map_or(&[], Vec::as_slice),
        );
        self.compute.set_image_bindings_slice(
            0,
            bindings.image_bindings.first().map_or(&[], Vec::as_slice),
        );
    }

    /// Sets the texture and image bindings for the graphics pipeline. Mirrors
    /// C# `TextureManager.SetGraphicsBindings`.
    pub fn set_graphics_bindings(&mut self, bindings: &CachedShaderBindings) {
        // Graphics cached bindings are indexed 0..4 (vertex..fragment); the
        // binding manager reserves stage 0 for compute, so shift by one.
        for (stage_index, stage_bindings) in bindings.texture_bindings.iter().enumerate() {
            self.graphics
                .set_texture_bindings_slice(stage_index + 1, stage_bindings);
        }
        for (stage_index, stage_bindings) in bindings.image_bindings.iter().enumerate() {
            self.graphics
                .set_image_bindings_slice(stage_index + 1, stage_bindings);
        }
    }

    /// Set the texture bindings for a graphics shader `stage` (1 = vertex ..
    /// 5 = fragment) directly.
    pub fn set_graphics_texture_bindings(
        &mut self,
        stage: usize,
        bindings: Vec<TextureBindingInfo>,
    ) {
        self.graphics.set_texture_bindings(stage, bindings);
    }

    /// Set the texture bindings for the compute shader (stage 0) directly.
    pub fn set_compute_texture_bindings(&mut self, bindings: Vec<TextureBindingInfo>) {
        self.compute.set_texture_bindings(0, bindings);
    }

    // -----------------------------------------------------------------------
    // Pool state
    // -----------------------------------------------------------------------

    /// Sets the texture constant buffer index on the compute pipeline. Mirrors
    /// C# `TextureManager.SetComputeTextureBufferIndex`.
    pub const fn set_compute_texture_buffer_index(&mut self, index: i32) {
        self.compute.set_texture_buffer_index(index);
    }

    /// Sets the texture constant buffer index on the graphics pipeline.
    /// Mirrors C# `TextureManager.SetGraphicsTextureBufferIndex`.
    pub const fn set_graphics_texture_buffer_index(&mut self, index: i32) {
        self.graphics.set_texture_buffer_index(index);
    }

    /// Sets the current sampler pool on the compute pipeline. Mirrors C#
    /// `TextureManager.SetComputeSamplerPool`.
    ///
    /// * `gpu_va` - The start GPU virtual address of the sampler pool.
    /// * `maximum_id` - The maximum ID of the sampler pool.
    /// * `sampler_index` - The indexing type of the sampler pool.
    pub const fn set_compute_sampler_pool(
        &mut self,
        gpu_va: u64,
        maximum_id: i32,
        sampler_index: SamplerIndex,
    ) {
        self.compute
            .set_sampler_pool(gpu_va, maximum_id, sampler_index);
    }

    /// Sets the current sampler pool on the graphics pipeline. Mirrors C#
    /// `TextureManager.SetGraphicsSamplerPool`.
    ///
    /// * `gpu_va` - The start GPU virtual address of the sampler pool.
    /// * `maximum_id` - The maximum ID of the sampler pool.
    /// * `sampler_index` - The indexing type of the sampler pool.
    pub const fn set_graphics_sampler_pool(
        &mut self,
        gpu_va: u64,
        maximum_id: i32,
        sampler_index: SamplerIndex,
    ) {
        self.graphics
            .set_sampler_pool(gpu_va, maximum_id, sampler_index);
    }

    /// Sets the current texture pool on the compute pipeline. Mirrors C#
    /// `TextureManager.SetComputeTexturePool`.
    ///
    /// * `gpu_va` - The start GPU virtual address of the texture pool.
    /// * `maximum_id` - The maximum ID of the texture pool.
    pub const fn set_compute_texture_pool(&mut self, gpu_va: u64, maximum_id: i32) {
        self.compute.set_texture_pool(gpu_va, maximum_id);
    }

    /// Sets the current texture pool on the graphics pipeline. Mirrors C#
    /// `TextureManager.SetGraphicsTexturePool`.
    ///
    /// * `gpu_va` - The start GPU virtual address of the texture pool.
    /// * `maximum_id` - The maximum ID of the texture pool.
    pub const fn set_graphics_texture_pool(&mut self, gpu_va: u64, maximum_id: i32) {
        self.graphics.set_texture_pool(gpu_va, maximum_id);
    }

    // -----------------------------------------------------------------------
    // Render targets
    // -----------------------------------------------------------------------

    /// Check if a texture's scale must be updated to match the configured
    /// resolution scale (`res_scale`, C# `GraphicsConfig.ResScale`). Mirrors
    /// C# `TextureManager.ScaleNeedsUpdated`.
    fn scale_needs_updated(texture: Option<&Arc<Texture<R>>>, res_scale: f32) -> bool {
        texture.is_some_and(|texture| {
            !matches!(
                texture.scale_mode(),
                TextureScaleMode::Blacklisted | TextureScaleMode::Undesired
            ) && texture.scale_factor() != res_scale
        })
    }

    /// Sets the render target color buffer. Mirrors C#
    /// `TextureManager.SetRenderTargetColor`; `res_scale` is the configured
    /// resolution scale (C# reads `GraphicsConfig.ResScale` directly).
    ///
    /// * `index` - The index of the color buffer to set (up to 8).
    /// * `color` - The color buffer texture.
    ///
    /// Returns `true` if render target scale must be updated.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds (matches the C# array access).
    pub fn set_render_target_color(
        &mut self,
        index: usize,
        color: Option<Arc<Texture<R>>>,
        res_scale: f32,
    ) -> bool {
        let has_value = color.is_some();
        let changes_scale = (has_value != self.rt_colors[index].is_some())
            || color
                .as_ref()
                .is_some_and(|color| self.render_target_scale != color.scale_factor());

        let same_texture = match (&self.rt_colors[index], &color) {
            (Some(current), Some(new)) => Arc::ptr_eq(current, new),
            (None, None) => true,
            _ => false,
        };

        if !same_texture {
            self.rt_settled_gen = None;
            if self.dump_gfx_draws > 0 {
                self.frame_dump_flush_gfx();
            }
            if self.rt_colors_bound[index] {
                if let Some(current) = &self.rt_colors[index] {
                    current.signal_modifying(false);
                }
            } else {
                self.rt_colors_bound[index] = true;
            }

            if let Some(color) = &color {
                color.synchronize_memory();
                color.signal_modifying(true);
                if index == 0 {
                    let ci = color.info();
                    if ci.target == ryujinx_graphics_gal::Target::Texture2D
                        && !ci.format_info.is_compressed()
                        && Self::is_hmma_color_fmt(ci.format_info.format)
                        && ci.width >= 480
                        && ci.height >= 270
                    {
                        self.last_gfx_color_rt = Some(Arc::clone(color));
                    }
                }
            }

            self.rt_colors[index] = color.clone();
        }

        changes_scale || Self::scale_needs_updated(color.as_ref(), res_scale)
    }

    /// Sets the render target depth-stencil buffer. Mirrors C#
    /// `TextureManager.SetRenderTargetDepthStencil`; `res_scale` is the
    /// configured resolution scale (C# reads `GraphicsConfig.ResScale`
    /// directly).
    ///
    /// * `depth_stencil` - The depth-stencil buffer texture.
    ///
    /// Returns `true` if render target scale must be updated.
    pub fn set_render_target_depth_stencil(
        &mut self,
        depth_stencil: Option<Arc<Texture<R>>>,
        res_scale: f32,
    ) -> bool {
        let has_value = depth_stencil.is_some();
        let changes_scale = (has_value != self.rt_depth_stencil.is_some())
            || depth_stencil
                .as_ref()
                .is_some_and(|ds| self.render_target_scale != ds.scale_factor());

        let same_texture = match (&self.rt_depth_stencil, &depth_stencil) {
            (Some(current), Some(new)) => Arc::ptr_eq(current, new),
            (None, None) => true,
            _ => false,
        };

        if !same_texture {
            self.rt_settled_gen = None;
            if self.dump_gfx_draws > 0 {
                self.frame_dump_flush_gfx();
            }
            if self.rt_ds_bound {
                if let Some(current) = &self.rt_depth_stencil {
                    current.signal_modifying(false);
                }
            } else {
                self.rt_ds_bound = true;
            }

            if let Some(depth_stencil) = &depth_stencil {
                depth_stencil.synchronize_memory();
                depth_stencil.signal_modifying(true);
            }

            self.rt_depth_stencil = depth_stencil.clone();
        }

        changes_scale || Self::scale_needs_updated(depth_stencil.as_ref(), res_scale)
    }

    /// Sets the host clip region, which should be the intersection of all
    /// render target texture sizes. Mirrors C# `TextureManager.SetClipRegion`.
    ///
    /// * `width` - Width of the clip region, defined as the minimum width
    ///   across all bound textures.
    /// * `height` - Height of the clip region, defined as the minimum height
    ///   across all bound textures.
    pub const fn set_clip_region(&mut self, width: i32, height: i32) {
        self.clip_region_width = width;
        self.clip_region_height = height;
    }

    /// Width of the host clip region. Mirrors C#
    /// `TextureManager.ClipRegionWidth`.
    #[must_use]
    pub const fn clip_region_width(&self) -> i32 {
        self.clip_region_width
    }

    /// Height of the host clip region. Mirrors C#
    /// `TextureManager.ClipRegionHeight`.
    #[must_use]
    pub const fn clip_region_height(&self) -> i32 {
        self.clip_region_height
    }

    /// The scaling factor applied to all currently bound render targets.
    /// Mirrors C# `TextureManager.RenderTargetScale`.
    #[must_use]
    pub const fn render_target_scale(&self) -> f32 {
        self.render_target_scale
    }

    /// Gets the first available bound colour target, or the depth stencil
    /// target if not present. Mirrors C# `TextureManager.GetAnyRenderTarget`.
    #[must_use]
    pub const fn get_any_render_target(&self) -> Option<&Arc<Texture<R>>> {
        match &self.rt_colors[0] {
            Some(color) => Some(color),
            None => self.rt_depth_stencil.as_ref(),
        }
    }

    /// Updates the render target scale, given the currently bound render
    /// targets. This will update scale to match the configured scale
    /// (`res_scale`, C# `GraphicsConfig.ResScale`), scale textures that are
    /// eligible but not scaled, and propagate blacklisted status from one
    /// texture to the ones bound with it. Mirrors C#
    /// `TextureManager.UpdateRenderTargetScale`.
    ///
    /// * `single_use` - If not `None`, it indicates that only the given
    ///   indexed target will be used (C# passes `-1` for "all").
    pub fn update_render_target_scale(&mut self, single_use: Option<usize>, res_scale: f32) {
        // Make sure all scales for render targets are at the highest they
        // should be. Blacklisted targets should propagate their scale to the
        // other targets.
        let mut mismatch = false;
        let mut blacklisted = false;
        let mut has_upscaled = false;
        let mut has_undesired = false;
        let mut target_scale = res_scale;

        {
            let mut consider_target = |target: Option<&Arc<Texture<R>>>| {
                let Some(target) = target else {
                    return;
                };

                let scale = target.scale_factor();

                match target.scale_mode() {
                    TextureScaleMode::Blacklisted => {
                        mismatch |= scale != 1.0;
                        blacklisted = true;
                    }
                    TextureScaleMode::Eligible => {
                        mismatch = true; // We must make a decision.
                    }
                    TextureScaleMode::Undesired => {
                        has_undesired = true;
                        // If another target is upscaled, scale this one up too.
                        mismatch |= scale != 1.0 || has_upscaled;
                    }
                    TextureScaleMode::Scaled => {
                        has_upscaled = true;
                        // If the target scale has changed, reset the scale for
                        // all targets.
                        mismatch |= has_undesired || scale != target_scale;
                    }
                }
            };

            if let Some(index) = single_use {
                // If only one target is in use (by a clear, for example) the
                // others do not need to be checked for mismatching scale.
                consider_target(self.rt_colors[index].as_ref());
            } else {
                for color in &self.rt_colors {
                    consider_target(color.as_ref());
                }
            }

            consider_target(self.rt_depth_stencil.as_ref());
        }

        mismatch |= blacklisted && has_upscaled;

        if blacklisted || (has_undesired && !has_upscaled) {
            target_scale = 1.0;
        }

        if mismatch {
            if blacklisted {
                // Propagate the blacklisted state to the other textures.
                for color in self.rt_colors.iter().flatten() {
                    color.blacklist_scale();
                }

                if let Some(depth_stencil) = &self.rt_depth_stencil {
                    depth_stencil.blacklist_scale();
                }
            } else {
                // Set the scale of the other textures.
                for color in self.rt_colors.iter().flatten() {
                    color.set_scale(target_scale);
                }

                if let Some(depth_stencil) = &self.rt_depth_stencil {
                    depth_stencil.set_scale(target_scale);
                }
            }
        }

        self.render_target_scale = target_scale;
    }

    // -----------------------------------------------------------------------
    // Texture/sampler lookup + commits
    // -----------------------------------------------------------------------

    /// Gets a texture and a sampler from their respective pools from a texture
    /// ID and a sampler ID, resolving the graphics binding manager's
    /// guest-programmed pools through the channel pool caches. Mirrors C#
    /// `TextureManager.GetGraphicsTextureAndSampler` (which delegates to
    /// `TextureBindingsManager.GetTextureAndSampler`).
    pub fn get_graphics_texture_and_sampler<'pool>(
        &mut self,
        texture_id: i32,
        sampler_id: i32,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &mut TexturePoolCache<R>,
        sampler_pool_cache: &'pool mut SamplerPoolCache<R>,
        texture_cache: &mut TextureCache<R>,
    ) -> (Option<Arc<Texture<R>>>, Option<&'pool Sampler<R>>) {
        self.check_reload_pools();
        self.graphics.get_texture_and_sampler(
            texture_id,
            sampler_id,
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
            texture_cache,
        )
    }

    /// Commits bindings on the compute pipeline. Mirrors C#
    /// `TextureManager.CommitComputeBindings(specState)`: ticks both channel
    /// pool caches, then commits the compute binding manager's declared
    /// bindings against the pools resolved from its guest-programmed pool
    /// state.
    ///
    /// The C# method also rebinds both binding managers around the dispatch
    /// (compute and graphics work share host binding state there); the Rust
    /// binding layer keeps no cached binding state and re-resolves every
    /// declared binding on each commit, so those rebinds are implicit.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_compute_bindings(
        &mut self,
        renderer: &R,
        read_cbuf_word: impl CbufWordReader,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &mut TexturePoolCache<R>,
        sampler_pool_cache: &mut SamplerPoolCache<R>,
        texture_cache: &mut TextureCache<R>,
        buffer_cache: Option<&mut BufferCache>,
        spec_state: &ShaderSpecializationState,
        support_buffer_updater: Option<&mut SupportBufferUpdater>,
    ) -> BindingsCommit {
        self.check_reload_pools();
        texture_pool_cache.tick();
        sampler_pool_cache.tick();

        self.compute.commit_bindings(
            renderer,
            read_cbuf_word,
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
            texture_cache,
            buffer_cache,
            spec_state,
            support_buffer_updater,
        )
    }

    /// Commits bindings on the graphics pipeline. Mirrors C#
    /// `TextureManager.CommitGraphicsBindings(specState, out scaleMismatch)`:
    /// ticks both channel pool caches, commits the declared graphics bindings
    /// against the pools resolved from the guest-programmed pool state, then
    /// updates the host framebuffer attachments via
    /// [`update_render_targets`](Self::update_render_targets), reporting both
    /// the specialization-state match and the render-target scale mismatch.
    ///
    /// `read_cbuf_word(stage_index, cbuf_slot, word_offset)` reads a 32-bit
    /// word from the bound constant buffer for `stage_index` (`1..=5`).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_graphics_bindings(
        &mut self,
        renderer: &R,
        read_cbuf_word: impl CbufWordReader,
        memory_manager: &MemoryManager,
        physical_memory: &Arc<PhysicalMemory>,
        texture_pool_cache: &mut TexturePoolCache<R>,
        sampler_pool_cache: &mut SamplerPoolCache<R>,
        texture_cache: &mut TextureCache<R>,
        buffer_cache: Option<&mut BufferCache>,
        spec_state: &ShaderSpecializationState,
        support_buffer_updater: Option<&mut SupportBufferUpdater>,
    ) -> GraphicsBindingsCommit {
        self.check_reload_pools();
        texture_pool_cache.tick();
        sampler_pool_cache.tick();

        let commit = self.graphics.commit_bindings(
            renderer,
            read_cbuf_word,
            memory_manager,
            physical_memory,
            texture_pool_cache,
            sampler_pool_cache,
            texture_cache,
            buffer_cache,
            spec_state,
            support_buffer_updater,
        );

        let scale_mismatch = self.update_render_targets(renderer.pipeline());

        GraphicsBindingsCommit {
            spec_state_matches: commit.spec_state_matches,
            scale_mismatch,
            bound: commit.bound,
        }
    }

    /// Forces the texture and sampler pools of both binding managers to be
    /// re-resolved from the pool caches on next use. Mirrors C#
    /// `TextureManager.ReloadPools`.
    ///
    /// This should be called if the memory mappings change, to ensure the
    /// correct pools are being used.
    pub const fn reload_pools(&mut self) {
        self.compute.reload_pools();
        self.graphics.reload_pools();
    }

    // -----------------------------------------------------------------------
    // Host framebuffer updates
    // -----------------------------------------------------------------------

    /// The host texture identity currently backing `texture`, or `None` if no
    /// host texture is allocated (the equivalent of a null C# `HostTexture`).
    fn host_texture_id(texture: &Arc<Texture<R>>) -> Option<HostTextureId> {
        texture
            .host_texture_sequence()
            .map(|sequence| (Arc::as_ptr(texture) as usize, sequence))
    }

    /// Update host framebuffer attachments based on currently bound render
    /// target buffers. Mirrors C# `TextureManager.UpdateRenderTargets` (which
    /// reaches the pipeline through `_context.Renderer.Pipeline`; the pipeline
    /// is threaded in here).
    ///
    /// Returns `true` if there is a scale mismatch in the render targets, or one of
    /// them was evicted while it was not in use, indicating they must be
    /// re-evaluated.
    pub fn update_render_targets(&mut self, pipeline: &R::Pipeline) -> bool {
        // Sampled first: a texture invalidated from here on is noticed next time.
        let invalidate_gen = super::texture::global_texture_invalidate_gen();
        if self.rt_settled_gen == Some(invalidate_gen) {
            return false;
        }

        let mut any_changed = false;
        let expected_scale = self.render_target_scale;
        let mut scale_mismatch = false;
        // Host textures may still get created for targets that have none yet,
        // which does not count as an invalidation.
        let mut all_present = true;

        let mut host_ds_id = None;
        if let Some(ds_texture) = &self.rt_depth_stencil {
            host_ds_id = Self::host_texture_id(ds_texture);
            all_present &= host_ds_id.is_some();
            scale_mismatch |= ds_texture.is_disposed();

            if !self.rt_ds_bound {
                ds_texture.signal_modifying(true);
                self.rt_ds_bound = true;
            }
        }

        if self.rt_host_ds != host_ds_id {
            self.rt_host_ds = host_ds_id;
            any_changed = true;

            if let Some(ds_texture) = &self.rt_depth_stencil {
                if ds_texture.scale_factor() != expected_scale {
                    scale_mismatch = true;
                }
            }
        }

        for index in 0..TOTAL_RENDER_TARGETS {
            let texture = self.rt_colors[index].as_ref();
            let host_id = texture.and_then(Self::host_texture_id);
            all_present &= texture.is_none() || host_id.is_some();

            if let Some(texture) = texture {
                scale_mismatch |= texture.is_disposed();
                if !self.rt_colors_bound[index] {
                    texture.signal_modifying(true);
                    self.rt_colors_bound[index] = true;
                }
            }

            if self.rt_host_colors[index] != host_id {
                self.rt_host_colors[index] = host_id;
                any_changed = true;

                if let Some(texture) = texture {
                    if texture.scale_factor() != expected_scale {
                        scale_mismatch = true;
                    }
                }
            }
        }

        if any_changed {
            self.bind_host_render_targets(pipeline);
        }
        self.rt_settled_gen = all_present.then_some(invalidate_gen);

        scale_mismatch
    }

    /// Update host framebuffer attachments based on currently bound render
    /// target buffers, binding only the depth-stencil attachment. Mirrors C#
    /// `TextureManager.UpdateRenderTargetDepthStencil`.
    ///
    /// All color attachments will be unbound.
    pub fn update_render_target_depth_stencil(&mut self, pipeline: &R::Pipeline) {
        self.rt_settled_gen = None;
        self.rt_host_colors = [None; TOTAL_RENDER_TARGETS];
        self.rt_host_ds = self
            .rt_depth_stencil
            .as_ref()
            .and_then(Self::host_texture_id);

        self.bind_host_render_targets(pipeline);
    }

    /// Pass the currently tracked host render targets to the backend pipeline
    /// -- the `SetRenderTargets(_rtHostColors, _rtHostDs)` calls in C#. Preserves
    /// sparse `None` slots so MRT attachment indices stay aligned with fragment
    /// shader `layout(location = N)` outputs, blend states, and color masks.
    fn bind_host_render_targets(&self, pipeline: &R::Pipeline) {
        let mut color_guards: Vec<Option<_>> = Vec::with_capacity(TOTAL_RENDER_TARGETS);
        for (index, texture) in self.rt_colors.iter().enumerate() {
            let guard = if self.rt_host_colors[index].is_some() {
                texture.as_ref().and_then(|t| t.host_texture_guard())
            } else {
                None
            };
            color_guards.push(guard);
        }
        while color_guards.last().is_some_and(Option::is_none) {
            color_guards.pop();
        }

        let ds_guard = if self.rt_host_ds.is_some() {
            self.rt_depth_stencil
                .as_ref()
                .and_then(|t| t.host_texture_guard())
        } else {
            None
        };

        let colors: Vec<Option<&R::Texture>> =
            color_guards.iter().map(|guard| guard.as_deref()).collect();
        pipeline.set_render_targets(&colors, ds_guard.as_deref());
    }

    /// Marks all currently bound render target textures as modified, and also
    /// makes them be set as modified again on next use. Mirrors C#
    /// `TextureManager.RefreshModifiedTextures`.
    pub fn refresh_modified_textures(&mut self) {
        self.rt_settled_gen = None;
        if let Some(ds_texture) = &self.rt_depth_stencil {
            if self.rt_ds_bound {
                ds_texture.signal_modifying(false);
                self.rt_ds_bound = false;
            }
        }

        for index in 0..TOTAL_RENDER_TARGETS {
            if let Some(texture) = &self.rt_colors[index] {
                if self.rt_colors_bound[index] {
                    texture.signal_modifying(false);
                    self.rt_colors_bound[index] = false;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Accessors + lifecycle
    // -----------------------------------------------------------------------

    /// Read access to the graphics binding manager.
    #[must_use]
    pub const fn graphics(&self) -> &TextureBindingsManager<R> {
        &self.graphics
    }

    /// Read access to the compute binding manager.
    #[must_use]
    pub const fn compute(&self) -> &TextureBindingsManager<R> {
        &self.compute
    }

    /// Forces all textures, samplers, images and render targets to be rebound
    /// the next time [`commit_graphics_bindings`](Self::commit_graphics_bindings)
    /// is called. Mirrors C# `TextureManager.Rebind`: the tracked host
    /// framebuffer attachments are dropped so the next update re-sends them to
    /// the backend. (The binding managers keep no cached host binding state in
    /// this port, so clearing their declared bindings -- re-declared on the
    /// next shader bind -- is the pre-existing analogue of the C# bindings
    /// rebind.)
    pub fn rebind(&mut self) {
        self.graphics.clear();
        self.compute.clear();

        self.rt_settled_gen = None;
        self.rt_host_colors = [None; TOTAL_RENDER_TARGETS];
        self.rt_host_ds = None;
    }

    /// Disposes the texture manager's render-target references. Mirrors the
    /// render-target half of C# `TextureManager.Dispose`: every bound target's
    /// reference count is decremented and the slots are cleared. (The C#
    /// method also disposes the sampler pool cache, which is channel-owned in
    /// this port; textures are owned by the texture cache, so none are
    /// host-disposed here.)
    pub fn dispose(&mut self) {
        self.rt_settled_gen = None;
        for index in 0..TOTAL_RENDER_TARGETS {
            if self.rt_colors_bound[index] {
                if let Some(texture) = &self.rt_colors[index] {
                    // The cache owns host disposal; the return value (fully
                    // released) is acted upon there.
                    let _ = texture.decrement_reference_count();
                }
            }

            self.rt_colors[index] = None;
        }

        if self.rt_ds_bound {
            if let Some(ds_texture) = &self.rt_depth_stencil {
                let _ = ds_texture.decrement_reference_count();
            }
        }

        self.rt_depth_stencil = None;
        self.last_gfx_color_rt = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::TextureManager;
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::types::SamplerIndex;
    // The binding-table tests use the engine's record-nothing mock renderer;
    // the render-target tests build real `Texture`s, which need the
    // `gpu_context` test renderer (its context can allocate host textures).
    use crate::gpu_context::GpuContext;
    use crate::gpu_context::tests::{
        MockPipeline as GpuMockPipeline, MockRenderer as GpuMockRenderer, make_test_gpu_context,
    };
    use crate::image::texture::Texture;
    use crate::image::texture_binding_info::TextureBindingInfo;
    use crate::image::{FormatInfo, TextureInfo, TextureScaleMode};
    use crate::memory::PhysicalMemory;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};
    use ryujinx_graphics_shader::enums::TextureUsageFlags;
    use ryujinx_graphics_texture::size_info::SizeInfo;
    use ryujinx_memory::range::MultiRange;

    fn binding(handle: i32) -> TextureBindingInfo {
        TextureBindingInfo::new(
            Target::Texture2D,
            FormatInfo::INVALID,
            0,
            1,
            1,
            0,
            handle,
            TextureUsageFlags::empty(),
        )
    }

    fn make_info(width: i32, height: i32) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    /// A cached texture with the given scale mode (no host allocation).
    fn make_texture(
        ctx: &Arc<GpuContext<GpuMockRenderer>>,
        pm: &Arc<PhysicalMemory>,
        scale_mode: TextureScaleMode,
    ) -> Arc<Texture<GpuMockRenderer>> {
        let size = 64 * 64 * 4;
        Texture::new(
            Arc::clone(ctx),
            Arc::clone(pm),
            make_info(64, 64),
            SizeInfo::new_linear(size),
            MultiRange::single(0x1000, size as u64),
            scale_mode,
        )
    }

    fn make_env() -> (Arc<GpuContext<GpuMockRenderer>>, Arc<PhysicalMemory>) {
        let ctx = Arc::new(make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        (ctx, pm)
    }

    #[test]
    fn routes_graphics_and_compute_bindings_independently() {
        let mut mgr = TextureManager::<MockRenderer>::new();
        mgr.set_graphics_texture_bindings(1, vec![binding(0x10), binding(0x20)]);
        mgr.set_compute_texture_bindings(vec![binding(0x30)]);

        assert_eq!(mgr.graphics().binding_count(1), 2);
        assert_eq!(mgr.compute().binding_count(0), 1);
        // Graphics stage 0 (compute slot) is untouched by the graphics setter.
        assert_eq!(mgr.graphics().binding_count(0), 0);

        mgr.rebind();
        assert_eq!(mgr.graphics().binding_count(1), 0);
        assert_eq!(mgr.compute().binding_count(0), 0);
    }

    /// The pool setters store the pool specification on the right binding
    /// manager, like the C# `SetGraphics*`/`SetCompute*` delegation.
    #[test]
    fn pool_setters_store_state_per_binding_manager() {
        let mut mgr = TextureManager::<MockRenderer>::new();

        mgr.set_graphics_texture_pool(0x1_0000, 255);
        mgr.set_graphics_sampler_pool(0x2_0000, 31, SamplerIndex::ViaHeaderIndex);
        mgr.set_graphics_texture_buffer_index(2);

        assert_eq!(mgr.graphics().texture_pool_gpu_va(), 0x1_0000);
        assert_eq!(mgr.graphics().texture_pool_maximum_id(), 255);
        assert_eq!(mgr.graphics().sampler_pool_gpu_va(), 0x2_0000);
        assert_eq!(mgr.graphics().sampler_pool_maximum_id(), 31);
        assert_eq!(mgr.graphics().sampler_index(), SamplerIndex::ViaHeaderIndex);
        assert_eq!(mgr.graphics().texture_buffer_index(), 2);

        // The compute pipeline state is independent.
        assert_eq!(mgr.compute().texture_pool_gpu_va(), 0);
        mgr.set_compute_texture_pool(0x3_0000, 7);
        mgr.set_compute_sampler_pool(0x4_0000, 3, SamplerIndex::Independently);
        mgr.set_compute_texture_buffer_index(5);
        assert_eq!(mgr.compute().texture_pool_gpu_va(), 0x3_0000);
        assert_eq!(mgr.compute().sampler_pool_gpu_va(), 0x4_0000);
        assert_eq!(mgr.compute().texture_buffer_index(), 5);
        assert_eq!(
            mgr.graphics().texture_buffer_index(),
            2,
            "graphics unchanged"
        );
    }

    /// C# `SetRenderTargetColor` returns true when the binding changes the
    /// render-target scale evaluation and false when re-binding the same
    /// texture with a matching scale.
    #[test]
    fn set_render_target_color_detects_changes() {
        let (ctx, pm) = make_env();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();
        let tex = make_texture(&ctx, &pm, TextureScaleMode::Undesired);

        // None -> Some: the has-value flip requires a scale update.
        assert!(mgr.set_render_target_color(0, Some(Arc::clone(&tex)), 1.0));

        // Re-binding the same texture with matching scales: no update needed.
        assert!(!mgr.set_render_target_color(0, Some(Arc::clone(&tex)), 1.0));
        assert!(
            mgr.get_any_render_target()
                .is_some_and(|t| Arc::ptr_eq(t, &tex)),
            "the texture is stored as the bound target"
        );

        // A different texture with the same (1x, Undesired) scale state does
        // not change the scale evaluation, but is stored.
        let other = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        assert!(!mgr.set_render_target_color(0, Some(Arc::clone(&other)), 1.0));
        assert!(
            mgr.get_any_render_target()
                .is_some_and(|t| Arc::ptr_eq(t, &other)),
            "the new texture replaced the old binding"
        );

        // Some -> None: the has-value flip requires a scale update again.
        assert!(mgr.set_render_target_color(0, None, 1.0));
        assert!(mgr.get_any_render_target().is_none());
    }

    /// An `Eligible` texture must trigger a scale update decision (C#
    /// `ScaleNeedsUpdated`), and the depth-stencil setter mirrors the color
    /// setter's change detection.
    #[test]
    fn set_render_target_depth_stencil_detects_changes() {
        let (ctx, pm) = make_env();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();

        let eligible = make_texture(&ctx, &pm, TextureScaleMode::Eligible);
        // First bind flips has-value; also `Eligible` at 1x vs res_scale 2x
        // needs its scale updated.
        assert!(mgr.set_render_target_depth_stencil(Some(Arc::clone(&eligible)), 2.0));
        // Same texture again: no has-value/scale change, but the eligible
        // texture still mismatches the configured 2x scale.
        assert!(mgr.set_render_target_depth_stencil(Some(Arc::clone(&eligible)), 2.0));
        // At 1x configured scale the eligible texture's 1x scale matches.
        assert!(!mgr.set_render_target_depth_stencil(Some(Arc::clone(&eligible)), 1.0));

        assert!(
            mgr.get_any_render_target()
                .is_some_and(|t| Arc::ptr_eq(t, &eligible)),
            "no color bound -> the depth-stencil target is returned"
        );

        assert!(mgr.set_render_target_depth_stencil(None, 1.0));
        assert!(mgr.get_any_render_target().is_none());
    }

    #[test]
    fn set_clip_region_stores_dimensions() {
        let mut mgr = TextureManager::<MockRenderer>::new();
        assert_eq!(mgr.clip_region_width(), 0);
        assert_eq!(mgr.clip_region_height(), 0);

        mgr.set_clip_region(1280, 720);
        assert_eq!(mgr.clip_region_width(), 1280);
        assert_eq!(mgr.clip_region_height(), 720);
    }

    /// An `Eligible` render target forces a scale decision: at a 2x configured
    /// scale it is upscaled (C# `Texture.SetScale`), and the manager adopts
    /// the configured scale.
    #[test]
    fn update_render_target_scale_upscales_eligible_targets() {
        let (ctx, pm) = make_env();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();

        let eligible = make_texture(&ctx, &pm, TextureScaleMode::Eligible);
        mgr.set_render_target_color(0, Some(Arc::clone(&eligible)), 2.0);

        mgr.update_render_target_scale(None, 2.0);

        assert_eq!(mgr.render_target_scale(), 2.0);
        assert_eq!(eligible.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(eligible.scale_factor(), 2.0);
    }

    /// A blacklisted target propagates its blacklist to the other bound
    /// targets and forces the scale back to 1x.
    #[test]
    fn update_render_target_scale_propagates_blacklist() {
        let (ctx, pm) = make_env();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();

        let blacklisted = make_texture(&ctx, &pm, TextureScaleMode::Blacklisted);
        let eligible = make_texture(&ctx, &pm, TextureScaleMode::Eligible);
        mgr.set_render_target_color(0, Some(Arc::clone(&blacklisted)), 2.0);
        mgr.set_render_target_color(1, Some(Arc::clone(&eligible)), 2.0);

        mgr.update_render_target_scale(None, 2.0);

        assert_eq!(mgr.render_target_scale(), 1.0, "blacklist forces 1x");
        assert_eq!(eligible.scale_mode(), TextureScaleMode::Blacklisted);

        // With `single_use` targeting only the eligible slot, the blacklist
        // in slot 0 is not considered... but the (now blacklisted) slot-1
        // target still forces 1x.
        mgr.update_render_target_scale(Some(1), 2.0);
        assert_eq!(mgr.render_target_scale(), 1.0);
    }

    /// `update_render_targets` sends newly available host attachments to the
    /// pipeline and reports a scale mismatch when a bound target's scale
    /// disagrees with the current render-target scale.
    #[test]
    fn update_render_targets_binds_hosts_and_reports_scale_mismatch() {
        let (ctx, pm) = make_env();
        ctx.set_gpu_thread(); // capabilities for host-texture allocation
        let mut mgr = TextureManager::<GpuMockRenderer>::new();
        let pipeline = GpuMockPipeline;

        // Nothing bound: nothing changes, no mismatch.
        assert!(!mgr.update_render_targets(&pipeline));

        // A color target scaled to 2x while the manager is still at 1x.
        let color = make_texture(&ctx, &pm, TextureScaleMode::Eligible);
        color.create_default_host_texture();
        color.set_scale(2.0);
        let ds = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        ds.create_default_host_texture();

        mgr.set_render_target_color(0, Some(Arc::clone(&color)), 1.0);
        mgr.set_render_target_depth_stencil(Some(Arc::clone(&ds)), 1.0);

        // The host attachments change (None -> bound), and the 2x color
        // target mismatches the manager's 1x scale.
        assert!(mgr.update_render_targets(&pipeline));

        // Second call: attachments unchanged -> no mismatch re-reported.
        assert!(!mgr.update_render_targets(&pipeline));

        // After a rebind the tracked host attachments are dropped, so the next
        // update re-sends them (and re-reports the mismatch).
        mgr.rebind();
        assert!(mgr.update_render_targets(&pipeline));

        // Depth-stencil-only rebinding leaves the tracked colors cleared, so
        // the next full update re-binds the color attachment again.
        mgr.update_render_target_depth_stencil(&pipeline);
        assert!(mgr.update_render_targets(&pipeline));
    }

    /// A target that was evicted while unbound has to be looked up again, or draws
    /// would go nowhere.
    #[test]
    fn update_render_targets_reports_evicted_targets() {
        let (ctx, pm) = make_env();
        ctx.set_gpu_thread();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();
        let pipeline = GpuMockPipeline;
        let color = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        color.create_default_host_texture();
        color.increment_reference_count();
        mgr.set_render_target_color(0, Some(Arc::clone(&color)), 1.0);
        assert!(!mgr.update_render_targets(&pipeline));

        mgr.refresh_modified_textures();
        assert!(color.decrement_reference_count(), "evicted");
        assert!(mgr.update_render_targets(&pipeline));
        assert!(mgr.update_render_targets(&pipeline), "until it is replaced");

        mgr.set_render_target_color(0, None, 1.0);
        assert!(!mgr.update_render_targets(&pipeline));
    }

    /// `refresh_modified_textures` clears the bound-state so `dispose` (which
    /// only releases still-bound targets) leaves the reference counts alone.
    #[test]
    fn refresh_and_dispose_release_bound_targets() {
        let (ctx, pm) = make_env();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();

        // Simulate the cache reference the C# FindOrCreateTexture holds.
        let color = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        color.increment_reference_count();
        let ds = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        ds.increment_reference_count();

        mgr.set_render_target_color(0, Some(Arc::clone(&color)), 1.0);
        mgr.set_render_target_depth_stencil(Some(Arc::clone(&ds)), 1.0);

        mgr.dispose();
        assert_eq!(color.reference_count(), 0, "bound color released");
        assert_eq!(ds.reference_count(), 0, "bound depth-stencil released");
        assert!(mgr.get_any_render_target().is_none());

        // Re-bind; refresh marks everything un-bound, so dispose must not
        // decrement again.
        let color2 = make_texture(&ctx, &pm, TextureScaleMode::Undesired);
        color2.increment_reference_count();
        let mut mgr = TextureManager::<GpuMockRenderer>::new();
        mgr.set_render_target_color(0, Some(Arc::clone(&color2)), 1.0);
        mgr.refresh_modified_textures();
        mgr.dispose();
        assert_eq!(color2.reference_count(), 1, "unbound target not released");
    }

    /// `set_graphics_bindings` maps the cached per-stage tables onto the
    /// binding manager's stage slots (shifted past the compute slot), like the
    /// C# `SetGraphicsBindings` -> `SetBindings` delegation.
    #[test]
    fn set_graphics_bindings_installs_cached_tables() {
        use crate::shader::CachedShaderBindings;

        let mut mgr = TextureManager::<MockRenderer>::new();
        let bindings = CachedShaderBindings {
            texture_bindings: vec![
                vec![binding(0x10)], // vertex
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![binding(0x20), binding(0x30)], // fragment
            ],
            image_bindings: vec![
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![binding(0x40)],
            ],
            constant_buffer_bindings: vec![Vec::new(); 5],
            storage_buffer_bindings: vec![Vec::new(); 5],
            texture_counts: vec![0; 5],
            max_texture_binding: 1,
            max_image_binding: 1,
        };

        mgr.set_graphics_bindings(&bindings);
        assert_eq!(mgr.graphics().binding_count(1), 1, "vertex -> stage 1");
        assert_eq!(mgr.graphics().binding_count(5), 2, "fragment -> stage 5");
        assert_eq!(mgr.graphics().image_binding_count(5), 1);
        assert_eq!(mgr.graphics().binding_count(0), 0, "compute slot untouched");

        let compute_bindings = CachedShaderBindings {
            texture_bindings: vec![vec![binding(0x50)]],
            image_bindings: vec![Vec::new()],
            constant_buffer_bindings: vec![Vec::new()],
            storage_buffer_bindings: vec![Vec::new()],
            texture_counts: vec![1],
            max_texture_binding: 1,
            max_image_binding: -1,
        };
        mgr.set_compute_bindings(&compute_bindings);
        assert_eq!(mgr.compute().binding_count(0), 1);
    }

    /// `commit_graphics_bindings` reports the spec-state match, scale
    /// mismatch, and bound count; `get_graphics_texture_and_sampler` resolves
    /// through the channel pool caches from the guest-programmed pool state.
    #[test]
    fn commit_graphics_bindings_reports_composite_result() {
        use crate::graphics_config::GraphicsConfig;
        use crate::image::sampler_pool_cache::SamplerPoolCache;
        use crate::image::texture_cache::TextureCache;
        use crate::image::texture_pool_cache::TexturePoolCache;
        use crate::memory::{MemoryManager, PteKind};
        use crate::shader::{GpuChannelGraphicsState, ShaderSpecializationState};
        use ryujinx_common::configuration::DirtyHacks;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut texture_pool_cache = TexturePoolCache::new(Arc::clone(&ctx));
        let mut sampler_pool_cache = SamplerPoolCache::new(Arc::clone(&ctx));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        // Guest mapping the pool VAs resolve through (VA = PA + 0x10000).
        mm.map(0, 0x10000, 0x10000, PteKind::Pitch);
        let spec_state = ShaderSpecializationState::new_graphics(
            &GpuChannelGraphicsState::default(),
            None,
            None,
        );

        let mut mgr = TextureManager::<MockRenderer>::new();
        mgr.set_graphics_texture_pool(0x11000, 3);
        mgr.set_graphics_sampler_pool(0x12000, 3, SamplerIndex::Independently);

        let commit = mgr.commit_graphics_bindings(
            &MockRenderer,
            |_, _, _| 0,
            &mm,
            &pm,
            &mut texture_pool_cache,
            &mut sampler_pool_cache,
            &mut cache,
            None,
            &spec_state,
            None,
        );

        assert_eq!(commit.bound, 0, "no bindings declared");
        assert!(commit.spec_state_matches);
        assert!(!commit.scale_mismatch, "no render targets bound");
        assert_eq!(
            texture_pool_cache.pool_count(),
            1,
            "the guest-programmed texture pool resolved into the cache",
        );
        assert_eq!(sampler_pool_cache.pool_count(), 1);

        // Out-of-range pool ids resolve to nothing.
        let (texture, sampler) = mgr.get_graphics_texture_and_sampler(
            99,
            99,
            &mm,
            &pm,
            &mut texture_pool_cache,
            &mut sampler_pool_cache,
            &mut cache,
        );
        assert!(texture.is_none());
        assert!(sampler.is_none());
        assert_eq!(texture_pool_cache.pool_count(), 1, "cached pools reused");
    }

    #[test]
    fn same_texture_surface_matches_view_aliases_at_same_va() {
        let ctx = Arc::new(make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut info_a = make_info(1280, 720);
        info_a.gpu_address = 0x81_1b8d_8000;
        let info_b = info_a;
        let mut info_other = make_info(2560, 1440);
        info_other.gpu_address = 0x81_42c2_0000;

        let make = |info: TextureInfo| {
            Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                info,
                SizeInfo::new_linear(4096),
                MultiRange::single(0x1000, 4096),
                TextureScaleMode::Eligible,
            )
        };
        let rt = make(info_a);
        let tic_view = make(info_b);
        let history = make(info_other);

        assert!(TextureManager::<GpuMockRenderer>::same_texture_surface(
            &rt, &rt
        ));
        assert!(
            TextureManager::<GpuMockRenderer>::same_texture_surface(&rt, &tic_view),
            "TIC view alias at identical guest VA and dimensions must match last_gfx_color_rt"
        );
        assert!(
            !TextureManager::<GpuMockRenderer>::same_texture_surface(&rt, &history),
            "distinct full-res history buffer must not match low-res render target"
        );
    }
}
