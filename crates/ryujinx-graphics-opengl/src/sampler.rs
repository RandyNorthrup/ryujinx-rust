// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GL `Sampler`: a GL sampler object mapped from a GAL [`SamplerCreateInfo`],
//! implementing the GAL [`Sampler`] marker trait.
//!
//! Maps the whole GAL [`SamplerCreateInfo`] (min/mag filter, the three wrap modes,
//! compare mode/func, border colour, LOD clamp/bias, anisotropy) onto a GL sampler
//! object, mirroring the C# `Image/Sampler`. The core profile lacks the legacy
//! `GL_CLAMP` and the `EXT_texture_mirror_clamp` wrap modes, so `Clamp`/`MirrorClamp`
//! collapse to `CLAMP_TO_EDGE` and `MirrorClampToBorder` to `CLAMP_TO_BORDER`
//! (matching the Vulkan backend's approximations).

use ryujinx_graphics_gal::{
    AddressMode, CompareMode, MagFilter, MinFilter, Sampler, SamplerCreateInfo,
};

use crate::pipeline::compare_op_to_gl;

/// `GL_TEXTURE_MAX_ANISOTROPY` (`EXT_texture_filter_anisotropic`; core in GL 4.6).
/// Not exposed by the `gl` 4.x bindings, so the value is named here.
const TEXTURE_MAX_ANISOTROPY: u32 = 0x84FE;

/// Map a GAL [`MinFilter`] to its GL minification filter (mirrors the C# `Convert`).
const fn min_filter_to_gl(filter: MinFilter) -> u32 {
    match filter {
        MinFilter::Nearest => gl::NEAREST,
        MinFilter::Linear => gl::LINEAR,
        MinFilter::NearestMipmapNearest => gl::NEAREST_MIPMAP_NEAREST,
        MinFilter::LinearMipmapNearest => gl::LINEAR_MIPMAP_NEAREST,
        MinFilter::NearestMipmapLinear => gl::NEAREST_MIPMAP_LINEAR,
        MinFilter::LinearMipmapLinear => gl::LINEAR_MIPMAP_LINEAR,
    }
}

/// Map a GAL [`MagFilter`] to its GL magnification filter.
const fn mag_filter_to_gl(filter: MagFilter) -> u32 {
    match filter {
        MagFilter::Nearest => gl::NEAREST,
        MagFilter::Linear => gl::LINEAR,
    }
}

/// Map a GAL [`AddressMode`] to its GL wrap mode (mirrors the C# `Convert`, with
/// the core-profile approximations noted in the module docs).
const fn wrap_mode_to_gl(mode: AddressMode) -> u32 {
    match mode {
        AddressMode::Repeat => gl::REPEAT,
        AddressMode::MirroredRepeat => gl::MIRRORED_REPEAT,
        AddressMode::Clamp | AddressMode::MirrorClamp | AddressMode::ClampToEdge => {
            gl::CLAMP_TO_EDGE
        }
        AddressMode::ClampToBorder | AddressMode::MirrorClampToBorder => gl::CLAMP_TO_BORDER,
        AddressMode::MirrorClampToEdge => gl::MIRROR_CLAMP_TO_EDGE,
    }
}

/// Map a GAL [`CompareMode`] to its GL texture compare mode.
const fn compare_mode_to_gl(mode: CompareMode) -> u32 {
    match mode {
        CompareMode::None => gl::NONE,
        CompareMode::CompareRToTexture => gl::COMPARE_REF_TO_TEXTURE,
    }
}

/// A GL sampler object.
pub struct GlSampler {
    id: u32,
}

impl GlSampler {
    /// Create a sampler from a GAL [`SamplerCreateInfo`].
    #[must_use]
    pub fn new(info: &SamplerCreateInfo) -> Self {
        let i = |v: u32| i32::try_from(v).unwrap_or(0);
        let border = [
            info.border_color.red,
            info.border_color.green,
            info.border_color.blue,
            info.border_color.alpha,
        ];
        let mut id = 0u32;
        // SAFETY: a GL context is current; `id` receives one sampler name and every
        // parameter below is a valid sampler parameter for that name.
        unsafe {
            gl::GenSamplers(1, &raw mut id);
            gl::SamplerParameteri(
                id,
                gl::TEXTURE_MIN_FILTER,
                i(min_filter_to_gl(info.min_filter)),
            );
            gl::SamplerParameteri(
                id,
                gl::TEXTURE_MAG_FILTER,
                i(mag_filter_to_gl(info.mag_filter)),
            );
            gl::SamplerParameteri(id, gl::TEXTURE_WRAP_S, i(wrap_mode_to_gl(info.address_u)));
            gl::SamplerParameteri(id, gl::TEXTURE_WRAP_T, i(wrap_mode_to_gl(info.address_v)));
            gl::SamplerParameteri(id, gl::TEXTURE_WRAP_R, i(wrap_mode_to_gl(info.address_p)));
            gl::SamplerParameteri(
                id,
                gl::TEXTURE_COMPARE_MODE,
                i(compare_mode_to_gl(info.compare_mode)),
            );
            gl::SamplerParameteri(
                id,
                gl::TEXTURE_COMPARE_FUNC,
                i(compare_op_to_gl(info.compare_op)),
            );
            gl::SamplerParameterfv(id, gl::TEXTURE_BORDER_COLOR, border.as_ptr());
            gl::SamplerParameterf(id, gl::TEXTURE_MIN_LOD, info.min_lod);
            gl::SamplerParameterf(id, gl::TEXTURE_MAX_LOD, info.max_lod);
            gl::SamplerParameterf(id, gl::TEXTURE_LOD_BIAS, info.mip_lod_bias);
            gl::SamplerParameterf(id, TEXTURE_MAX_ANISOTROPY, info.max_anisotropy);
        }
        Self { id }
    }

    /// The underlying GL sampler name.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }
}

impl Sampler for GlSampler {}

impl Drop for GlSampler {
    fn drop(&mut self) {
        // SAFETY: a GL context is current; deleting 0 is a no-op.
        unsafe { gl::DeleteSamplers(1, &raw const self.id) };
    }
}

#[cfg(test)]
mod tests {
    use super::GlSampler;
    use crate::context::GlContext;
    use ryujinx_graphics_gal::{
        AddressMode, CompareMode, CompareOp, MagFilter, MinFilter, SamplerCreateInfo,
    };

    #[test]
    fn creates_a_gl_sampler() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let sampler = GlSampler::new(&SamplerCreateInfo::create(
            MinFilter::Linear,
            MagFilter::Linear,
        ));
        assert_ne!(sampler.id(), 0, "created a real GL sampler object");
    }

    #[test]
    fn creates_a_gl_sampler_with_full_state() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        // A trilinear, clamp/border/mirror, depth-compare sampler exercises the full
        // parameter set (mipmap min filter, wrap modes, compare mode/func, LOD) -- all
        // are set without a GL error now that they map from the SamplerCreateInfo.
        let info = SamplerCreateInfo {
            min_filter: MinFilter::LinearMipmapLinear,
            mag_filter: MagFilter::Linear,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToBorder,
            address_p: AddressMode::MirroredRepeat,
            compare_mode: CompareMode::CompareRToTexture,
            compare_op: CompareOp::LessOrEqual,
            min_lod: 0.0,
            max_lod: 8.0,
            mip_lod_bias: 0.5,
            ..SamplerCreateInfo::create(MinFilter::LinearMipmapLinear, MagFilter::Linear)
        };
        let sampler = GlSampler::new(&info);
        assert_ne!(sampler.id(), 0, "created a full-state GL sampler object");
        // No GL error from any of the parameter calls.
        // SAFETY: a GL context is current.
        let err = unsafe { gl::GetError() };
        assert_eq!(
            err,
            gl::NO_ERROR,
            "full sampler state set without a GL error (0x{err:04x})"
        );
    }
}
