// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A Vulkan sampler resource (the GAL `Sampler`).
//!
//! Maps a GAL [`SamplerCreateInfo`] to a `vk::Sampler`, mirroring the C#
//! `SamplerHolder`: min/mag filter + mipmap mode, the three address modes, the
//! compare op/enable, anisotropy, LOD clamp/bias, and a constrained border colour.
//! (Custom border colours that cannot be constrained to the standard set fall back
//! to opaque black -- matching the C# path when `VK_EXT_custom_border_color` is
//! unavailable; the extension path is a follow-up.)

use std::sync::Arc;

use ash::vk;
use ryujinx_graphics_gal::{
    AddressMode, ColorF, CompareMode, MagFilter, MinFilter, SamplerCreateInfo,
};

use crate::VulkanError;
use crate::device::{SamplerCacheKey, VulkanDevice};
use crate::pipeline::compare_op_to_vk;

/// Map a GAL [`MagFilter`] to its Vulkan filter (mirrors the C# `Convert`).
const fn mag_filter_to_vk(filter: MagFilter) -> vk::Filter {
    match filter {
        MagFilter::Nearest => vk::Filter::NEAREST,
        MagFilter::Linear => vk::Filter::LINEAR,
    }
}

/// Map a GAL [`MinFilter`] to its Vulkan `(filter, mipmap mode)` pair (mirrors the
/// C# `Convert(this MinFilter)`).
const fn min_filter_to_vk(filter: MinFilter) -> (vk::Filter, vk::SamplerMipmapMode) {
    match filter {
        MinFilter::Nearest | MinFilter::NearestMipmapNearest => {
            (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST)
        }
        MinFilter::Linear | MinFilter::LinearMipmapNearest => {
            (vk::Filter::LINEAR, vk::SamplerMipmapMode::NEAREST)
        }
        MinFilter::NearestMipmapLinear => (vk::Filter::NEAREST, vk::SamplerMipmapMode::LINEAR),
        MinFilter::LinearMipmapLinear => (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR),
    }
}

/// Map a GAL [`AddressMode`] to its Vulkan sampler address mode (mirrors the C#
/// `Convert(this AddressMode)`, including its documented approximations: legacy
/// `Clamp` and `MirrorClamp` collapse to `CLAMP_TO_EDGE`, and `MirrorClampToBorder`
/// to `CLAMP_TO_BORDER`).
const fn address_mode_to_vk(
    mode: AddressMode,
    mirror_clamp_to_edge_supported: bool,
) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Clamp | AddressMode::MirrorClamp | AddressMode::ClampToEdge => {
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        }
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirrorClampToEdge => {
            if mirror_clamp_to_edge_supported {
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
            } else {
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            }
        }
        AddressMode::MirrorClampToBorder | AddressMode::ClampToBorder => {
            vk::SamplerAddressMode::CLAMP_TO_BORDER
        }
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
    }
}

/// Constrain an arbitrary border colour to one of Vulkan's standard
/// `vk::BorderColor` values (mirrors C# `SamplerHolder.GetConstrainedBorderColor`).
/// Returns `(fallback_border_color, cant_constrain)` so callers can attach
/// `VK_EXT_custom_border_color` whenever `cant_constrain` is true and supported.
fn constrained_border_color(c: ColorF) -> (vk::BorderColor, bool) {
    // Exact equality matches the C# (`r == 0f` / `== 1f`); `1.0` is compared by bit
    // pattern so the float-equality lint does not require an approximate margin.
    let is_one = |x: f32| x.to_bits() == 1.0f32.to_bits();
    if c.red == 0.0 && c.green == 0.0 && c.blue == 0.0 {
        if is_one(c.alpha) {
            return (vk::BorderColor::FLOAT_OPAQUE_BLACK, false);
        }
        if c.alpha == 0.0 {
            return (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false);
        }
    } else if is_one(c.red) && is_one(c.green) && is_one(c.blue) && is_one(c.alpha) {
        return (vk::BorderColor::FLOAT_OPAQUE_WHITE, false);
    }
    let fallback = if c.alpha == 0.0 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    };
    (fallback, true)
}

/// A GAL sampler backed by a deduplicated `vk::Sampler`.
pub struct VulkanSampler {
    device: Arc<VulkanDevice>,
    sampler: vk::Sampler,
    cache_key: SamplerCacheKey,
}

impl VulkanSampler {
    /// Create a sampler from a GAL [`SamplerCreateInfo`].
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if sampler creation fails.
    pub fn new(device: Arc<VulkanDevice>, info: &SamplerCreateInfo) -> Result<Self, VulkanError> {
        let (min, mipmap) = min_filter_to_vk(info.min_filter);
        // The non-mipmapped Nearest/Linear filters clamp the LOD to [0, 0.25] so a
        // texture with mip levels still samples only the base level (mirrors C#).
        let (min_lod, max_lod) =
            if matches!(info.min_filter, MinFilter::Nearest | MinFilter::Linear) {
                (0.0, 0.25)
            } else {
                let lo = info.min_lod;
                let hi = info.max_lod.max(lo);
                (lo, hi)
            };
        let mirror_clamp = device.sampler_mirror_clamp_to_edge_supported();
        let max_aniso = info
            .max_anisotropy
            .clamp(1.0, device.max_sampler_anisotropy());
        let lod_limit = device.max_sampler_lod_bias();
        let lod_bias = info.mip_lod_bias.clamp(-lod_limit, lod_limit);
        // `anisotropyEnable` is only valid when the device feature is enabled.
        // Exact `!= 1.0` matches the C# (`MaxAnisotropy != 1f`); compared by bits so
        // the float-equality lint does not require an approximate margin.
        let anisotropy =
            max_aniso.to_bits() != 1.0f32.to_bits() && device.sampler_anisotropy_supported();
        let mag_vk = mag_filter_to_vk(info.mag_filter);
        let addr_u = address_mode_to_vk(info.address_u, mirror_clamp);
        let addr_v = address_mode_to_vk(info.address_v, mirror_clamp);
        let addr_w = address_mode_to_vk(info.address_p, mirror_clamp);
        // Vulkan ignores `borderColor` unless at least one address mode is
        // `CLAMP_TO_BORDER`. Canonicalizing unused border colors prevents
        // uninitialized guest TSC border words from blowing up `sampler_cache`
        // with hundreds of thousands of spurious `vkCreateSampler` calls.
        let uses_border = addr_u == vk::SamplerAddressMode::CLAMP_TO_BORDER
            || addr_v == vk::SamplerAddressMode::CLAMP_TO_BORDER
            || addr_w == vk::SamplerAddressMode::CLAMP_TO_BORDER;
        let (constrained_border, cant_constrain) = if uses_border {
            constrained_border_color(info.border_color)
        } else {
            (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false)
        };
        let use_custom_border =
            uses_border && cant_constrain && device.custom_border_color_supported();
        let mut custom_border = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: [
                    info.border_color.red,
                    info.border_color.green,
                    info.border_color.blue,
                    info.border_color.alpha,
                ],
            });
        let compare_enable = matches!(info.compare_mode, CompareMode::CompareRToTexture);
        let compare_op = compare_op_to_vk(info.compare_op);
        let border_color = if use_custom_border {
            vk::BorderColor::FLOAT_CUSTOM_EXT
        } else {
            constrained_border
        };
        let cache_key = SamplerCacheKey {
            mag_filter: mag_vk.as_raw(),
            min_filter: min.as_raw(),
            mipmap_mode: mipmap.as_raw(),
            address_u: addr_u.as_raw(),
            address_v: addr_v.as_raw(),
            address_w: addr_w.as_raw(),
            mip_lod_bias_bits: lod_bias.to_bits(),
            anisotropy_enable: anisotropy,
            max_anisotropy_bits: max_aniso.to_bits(),
            compare_enable,
            compare_op: compare_op.as_raw(),
            min_lod_bits: min_lod.to_bits(),
            max_lod_bits: max_lod.to_bits(),
            border_color: border_color.as_raw(),
            custom_border_bits: use_custom_border.then_some([
                info.border_color.red.to_bits(),
                info.border_color.green.to_bits(),
                info.border_color.blue.to_bits(),
                info.border_color.alpha.to_bits(),
            ]),
        };
        let mut create_info = vk::SamplerCreateInfo::default()
            .mag_filter(mag_vk)
            .min_filter(min)
            .mipmap_mode(mipmap)
            .address_mode_u(addr_u)
            .address_mode_v(addr_v)
            .address_mode_w(addr_w)
            .mip_lod_bias(lod_bias)
            .anisotropy_enable(anisotropy)
            .max_anisotropy(max_aniso)
            .compare_enable(compare_enable)
            .compare_op(compare_op)
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(border_color);
        if use_custom_border {
            create_info = create_info.push_next(&mut custom_border);
        }
        let sampler = device.acquire_cached_sampler(cache_key, &create_info)?;
        Ok(Self {
            device,
            sampler,
            cache_key,
        })
    }

    /// The underlying Vulkan sampler handle.
    #[must_use]
    pub const fn handle(&self) -> vk::Sampler {
        self.sampler
    }
}

impl ryujinx_graphics_gal::Sampler for VulkanSampler {}

impl Drop for VulkanSampler {
    fn drop(&mut self) {
        self.device.release_cached_sampler(self.cache_key);
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanSampler;
    use crate::device::VulkanDevice;
    use ryujinx_graphics_gal::{
        AddressMode, CompareMode, CompareOp, MagFilter, MinFilter, SamplerCreateInfo,
    };
    use std::sync::Arc;

    #[test]
    fn creates_a_sampler() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let info = SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear);
        let sampler = VulkanSampler::new(Arc::new(device), &info).expect("create sampler");
        assert_ne!(sampler.handle(), ash::vk::Sampler::null());
    }

    #[test]
    fn creates_a_sampler_with_full_state() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // A trilinear, clamp-to-edge/border/mirror, depth-compare sampler exercises
        // the mipmap mode, address modes, compare enable/op, and LOD -- all of which
        // must produce a valid `vk::Sampler` (no validation error) now that they are
        // mapped from the `SamplerCreateInfo` rather than ignored.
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
        let sampler = VulkanSampler::new(Arc::new(device), &info).expect("full-state sampler");
        assert_ne!(sampler.handle(), ash::vk::Sampler::null());
    }

    #[test]
    fn creates_sampler_with_custom_border_color() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let info = SamplerCreateInfo {
            address_u: AddressMode::ClampToBorder,
            address_v: AddressMode::ClampToBorder,
            border_color: ryujinx_graphics_gal::ColorF {
                red: 0.25,
                green: 0.5,
                blue: 0.75,
                alpha: 0.0,
            },
            ..SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear)
        };
        let sampler = VulkanSampler::new(Arc::new(device), &info).expect("custom border sampler");
        assert_ne!(sampler.handle(), ash::vk::Sampler::null());
    }

    #[test]
    fn identical_samplers_share_cached_vk_handle() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let info = SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear);
        let s1 = VulkanSampler::new(Arc::clone(&device), &info).expect("s1");
        let s2 = VulkanSampler::new(Arc::clone(&device), &info).expect("s2");
        assert_eq!(
            s1.handle(),
            s2.handle(),
            "identical sampler state must deduplicate onto one VkSampler handle"
        );
    }
}
