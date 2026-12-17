// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached sampler entry for sampler pools.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.Sampler`.

use ryujinx_graphics_gal::Renderer;
use ryujinx_graphics_gal::enums::MinFilter;
use ryujinx_graphics_gal::types::{ColorF, SamplerCreateInfo};

use crate::gpu_context::GpuContext;

use super::SamplerDescriptor;

/// Cached sampler entry for sampler pools.
///
/// Wraps a host sampler object created from a Maxwell sampler descriptor.
/// Optionally holds a second sampler with forced anisotropy.
pub struct Sampler<R: Renderer> {
    /// Whether the sampler has been disposed.
    is_disposed: bool,
    /// Whether the sampler has sRGB conversion enabled.
    is_srgb: bool,
    /// Host sampler object (normal).
    host_sampler: R::Sampler,
    /// Host sampler object with forced anisotropy (if applicable).
    aniso_sampler: Option<R::Sampler>,
}

impl<R: Renderer> Sampler<R> {
    /// Creates a new cached sampler from a Maxwell sampler descriptor.
    pub fn new(context: &GpuContext<R>, descriptor: &SamplerDescriptor) -> Self {
        let is_srgb = descriptor.unpack_srgb();

        let min_filter = descriptor.unpack_min_filter();
        let mag_filter = descriptor.unpack_mag_filter();
        let seamless_cubemap = descriptor.unpack_seamless_cubemap();

        let address_u = descriptor.unpack_address_u();
        let address_v = descriptor.unpack_address_v();
        let address_p = descriptor.unpack_address_p();

        let compare_mode = descriptor.unpack_compare_mode();
        let compare_op = descriptor.unpack_compare_op();

        let color = ColorF::new(
            descriptor.border_color_r,
            descriptor.border_color_g,
            descriptor.border_color_b,
            descriptor.border_color_a,
        );

        let min_lod = descriptor.unpack_min_lod();
        let max_lod = descriptor.unpack_max_lod();
        let mip_lod_bias = descriptor.unpack_mip_lod_bias();

        let max_requested_anisotropy = descriptor.unpack_max_anisotropy();
        let max_supported_anisotropy = context.capabilities().maximum_supported_anisotropy;

        let host_sampler = context.renderer().create_sampler(SamplerCreateInfo {
            min_filter,
            mag_filter,
            seamless_cubemap,
            address_u,
            address_v,
            address_p,
            compare_mode,
            compare_op,
            border_color: color,
            min_lod,
            max_lod,
            mip_lod_bias,
            max_anisotropy: f32::min(max_requested_anisotropy, max_supported_anisotropy),
        });

        // Create a second sampler with forced anisotropy if configured.
        let config_max_aniso = context.config().max_anisotropy;
        let aniso_sampler = if (0.0..=16.0).contains(&config_max_aniso)
            && (min_filter == MinFilter::LinearMipmapNearest
                || min_filter == MinFilter::LinearMipmapLinear)
        {
            Some(context.renderer().create_sampler(SamplerCreateInfo {
                min_filter,
                mag_filter,
                seamless_cubemap,
                address_u,
                address_v,
                address_p,
                compare_mode,
                compare_op,
                border_color: color,
                min_lod,
                max_lod,
                mip_lod_bias,
                max_anisotropy: f32::min(config_max_aniso, max_supported_anisotropy),
            }))
        } else {
            None
        };

        Self {
            is_disposed: false,
            is_srgb,
            host_sampler,
            aniso_sampler,
        }
    }

    /// Returns whether this sampler has been disposed.
    pub const fn is_disposed(&self) -> bool {
        self.is_disposed
    }

    /// Returns whether this sampler has sRGB conversion enabled.
    pub const fn is_srgb(&self) -> bool {
        self.is_srgb
    }

    /// Returns a reference to the host sampler.
    ///
    /// If `can_force_anisotropy` is true and a forced-anisotropy sampler
    /// exists, returns that instead.
    pub const fn get_host_sampler(&self, can_force_anisotropy: bool) -> &R::Sampler {
        if can_force_anisotropy {
            if let Some(ref aniso) = self.aniso_sampler {
                return aniso;
            }
        }
        &self.host_sampler
    }

    /// Marks the sampler as disposed.
    pub const fn dispose(&mut self) {
        self.is_disposed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_descriptor_zeroed_has_srgb_false() {
        // SamplerDescriptor is #[repr(C)] with u32+f32 fields -- zeroed is valid.
        let desc: SamplerDescriptor = unsafe { core::mem::zeroed() };
        assert!(!desc.unpack_srgb());
    }
}
