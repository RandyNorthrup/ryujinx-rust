// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Unit tests for ryujinx-graphics-gal.

use super::*;

// ===== Format tests =====

mod format_tests {
    use super::*;

    #[test]
    fn scalar_size_1_byte() {
        assert_eq!(Format::R8Unorm.scalar_size(), 1);
        assert_eq!(Format::R8G8B8A8Unorm.scalar_size(), 1);
        assert_eq!(Format::S8Uint.scalar_size(), 1);
        assert_eq!(Format::A8B8G8R8Uint.scalar_size(), 1);
        assert_eq!(Format::B8G8R8A8Srgb.scalar_size(), 1);
    }

    #[test]
    fn scalar_size_2_byte() {
        assert_eq!(Format::R16Float.scalar_size(), 2);
        assert_eq!(Format::R16G16B16A16Float.scalar_size(), 2);
        assert_eq!(Format::R5G5B5A1Unorm.scalar_size(), 2);
        assert_eq!(Format::D16Unorm.scalar_size(), 2);
    }

    #[test]
    fn scalar_size_4_byte() {
        assert_eq!(Format::R32Float.scalar_size(), 4);
        assert_eq!(Format::R32G32B32A32Float.scalar_size(), 4);
        assert_eq!(Format::D32Float.scalar_size(), 4);
        assert_eq!(Format::R11G11B10Float.scalar_size(), 4);
        assert_eq!(Format::R10G10B10A2Unorm.scalar_size(), 4);
    }

    #[test]
    fn scalar_size_8_byte() {
        assert_eq!(Format::D32FloatS8Uint.scalar_size(), 8);
        assert_eq!(Format::Bc1RgbaUnorm.scalar_size(), 8);
    }

    #[test]
    fn scalar_size_16_byte() {
        assert_eq!(Format::Bc3Unorm.scalar_size(), 16);
        assert_eq!(Format::Astc4x4Unorm.scalar_size(), 16);
        assert_eq!(Format::Etc2RgbaUnorm.scalar_size(), 16);
    }

    #[test]
    fn has_depth() {
        assert!(Format::D16Unorm.has_depth());
        assert!(Format::D24UnormS8Uint.has_depth());
        assert!(Format::D32Float.has_depth());
        assert!(Format::D32FloatS8Uint.has_depth());
        assert!(!Format::R8Unorm.has_depth());
        assert!(!Format::R32Float.has_depth());
    }

    #[test]
    fn has_stencil() {
        assert!(Format::S8Uint.has_stencil());
        assert!(Format::D24UnormS8Uint.has_stencil());
        assert!(Format::D32FloatS8Uint.has_stencil());
        assert!(!Format::D16Unorm.has_stencil());
        assert!(!Format::D32Float.has_stencil());
    }

    #[test]
    fn is_depth_or_stencil() {
        assert!(Format::D16Unorm.is_depth_or_stencil());
        assert!(Format::S8Uint.is_depth_or_stencil());
        assert!(Format::D32FloatS8Uint.is_depth_or_stencil());
        assert!(!Format::R8G8B8A8Unorm.is_depth_or_stencil());
    }

    #[test]
    fn is_etc2() {
        assert!(Format::Etc2RgbUnorm.is_etc2());
        assert!(Format::Etc2RgbaSrgb.is_etc2());
        assert!(!Format::Bc1RgbaUnorm.is_etc2());
        assert!(!Format::R8Unorm.is_etc2());
    }

    #[test]
    fn is_bgr() {
        assert!(Format::B5G6R5Unorm.is_bgr());
        assert!(Format::B5G5R5A1Unorm.is_bgr());
        assert!(Format::B8G8R8A8Unorm.is_bgr());
        assert!(Format::B8G8R8A8Srgb.is_bgr());
        assert!(!Format::R8G8B8A8Unorm.is_bgr());
    }

    #[test]
    fn is_astc_classification() {
        assert!(Format::Astc4x4Unorm.is_astc_unorm());
        assert!(Format::Astc12x12Unorm.is_astc_unorm());
        assert!(!Format::Astc4x4Srgb.is_astc_unorm());

        assert!(Format::Astc4x4Srgb.is_astc_srgb());
        assert!(Format::Astc12x12Srgb.is_astc_srgb());
        assert!(!Format::Astc4x4Unorm.is_astc_srgb());

        assert!(Format::Astc4x4Unorm.is_astc());
        assert!(Format::Astc4x4Srgb.is_astc());
        assert!(!Format::R8Unorm.is_astc());
    }

    #[test]
    fn is_int_variants() {
        assert!(Format::R8Uint.is_unsigned_int());
        assert!(Format::R32Uint.is_unsigned_int());
        assert!(!Format::R8Sint.is_unsigned_int());

        assert!(Format::R8Sint.is_signed_int());
        assert!(Format::R32Sint.is_signed_int());
        assert!(!Format::R8Uint.is_signed_int());

        assert!(Format::R8Uint.is_int());
        assert!(Format::R8Sint.is_int());
        assert!(!Format::R8Unorm.is_int());
    }

    #[test]
    fn is_16_bit_packed() {
        assert!(Format::R5G5B5A1Unorm.is_16_bit_packed());
        assert!(Format::R5G6B5Unorm.is_16_bit_packed());
        assert!(Format::R4G4B4A4Unorm.is_16_bit_packed());
        assert!(Format::B5G6R5Unorm.is_16_bit_packed());
        assert!(!Format::R4G4Unorm.is_16_bit_packed());
        assert!(!Format::R8Unorm.is_16_bit_packed());
        assert!(!Format::R16Float.is_16_bit_packed());
    }

    #[test]
    fn discriminant_values() {
        assert_eq!(Format::R8Unorm as u32, 0);
        assert_eq!(Format::A8B8G8R8Uint as u32, 147);
    }
}

// ===== Enum tests =====

mod enum_tests {
    use super::*;

    #[test]
    fn blend_factor_is_dual_source() {
        assert!(BlendFactor::Src1Color.is_dual_source());
        assert!(BlendFactor::Src1ColorGl.is_dual_source());
        assert!(BlendFactor::Src1Alpha.is_dual_source());
        assert!(BlendFactor::Src1AlphaGl.is_dual_source());
        assert!(BlendFactor::OneMinusSrc1Color.is_dual_source());
        assert!(BlendFactor::OneMinusSrc1ColorGl.is_dual_source());
        assert!(BlendFactor::OneMinusSrc1Alpha.is_dual_source());
        assert!(BlendFactor::OneMinusSrc1AlphaGl.is_dual_source());
        assert!(!BlendFactor::Zero.is_dual_source());
        assert!(!BlendFactor::One.is_dual_source());
        assert!(!BlendFactor::SrcColor.is_dual_source());
        assert!(!BlendFactor::SrcAlpha.is_dual_source());
    }

    #[test]
    fn target_is_multisample() {
        assert!(Target::Texture2DMultisample.is_multisample());
        assert!(Target::Texture2DMultisampleArray.is_multisample());
        assert!(!Target::Texture2D.is_multisample());
        assert!(!Target::Texture3D.is_multisample());
        assert!(!Target::Cubemap.is_multisample());
    }

    #[test]
    fn target_has_depth_or_layers() {
        assert!(Target::Texture1DArray.has_depth_or_layers());
        assert!(Target::Texture2DArray.has_depth_or_layers());
        assert!(Target::Texture2DMultisampleArray.has_depth_or_layers());
        assert!(Target::Texture3D.has_depth_or_layers());
        assert!(Target::Cubemap.has_depth_or_layers());
        assert!(Target::CubemapArray.has_depth_or_layers());
        assert!(!Target::TextureBuffer.has_depth_or_layers());
        assert!(!Target::Texture1D.has_depth_or_layers());
        assert!(!Target::Texture2D.has_depth_or_layers());
        assert!(!Target::Texture2DMultisample.has_depth_or_layers());
    }

    #[test]
    fn buffer_access_flags() {
        let rw = BufferAccess::HOST_MEMORY | BufferAccess::STREAM;
        assert!(rw.contains(BufferAccess::HOST_MEMORY));
        assert!(rw.contains(BufferAccess::STREAM));
        assert!(!rw.contains(BufferAccess::SPARSE_COMPATIBLE));
    }

    #[test]
    fn resource_stages_flags() {
        let stages = ResourceStages::VERTEX | ResourceStages::FRAGMENT;
        assert!(stages.contains(ResourceStages::VERTEX));
        assert!(stages.contains(ResourceStages::FRAGMENT));
        assert!(!stages.contains(ResourceStages::COMPUTE));
    }
}

// ===== Types tests =====

mod types_tests {
    use super::*;

    #[test]
    fn extents2d_reduce_level_0() {
        let e = Extents2D::new(0, 0, 256, 256);
        let r = e.reduce(0);
        assert_eq!(r, Extents2D::new(0, 0, 256, 256));
    }

    #[test]
    fn extents2d_reduce_level_1() {
        let e = Extents2D::new(0, 0, 256, 256);
        let r = e.reduce(1);
        assert_eq!(r, Extents2D::new(0, 0, 128, 128));
    }

    #[test]
    fn extents2d_reduce_rounds_up() {
        let e = Extents2D::new(0, 0, 255, 255);
        let r = e.reduce(1);
        // 255 / 2 rounds up to 128
        assert_eq!(r.x2, 128);
        assert_eq!(r.y2, 128);
    }

    #[test]
    fn extents2d_reduce_level_2() {
        let e = Extents2D::new(0, 0, 100, 100);
        let r = e.reduce(2);
        // 100 / 4 = 25
        assert_eq!(r.x2, 25);
        assert_eq!(r.y2, 25);
    }

    #[test]
    fn buffer_handle_null() {
        let h = BufferHandle::NULL;
        assert_eq!(h.as_raw(), 0);
        assert_eq!(h.as_index(), 0);
    }

    #[test]
    fn buffer_handle_from_raw() {
        let h = BufferHandle::from_raw(42);
        assert_eq!(h.as_raw(), 42);
        assert_eq!(h.as_index(), 42);
    }

    #[test]
    fn buffer_range_empty() {
        let r = BufferRange::EMPTY;
        assert_eq!(r.handle, BufferHandle::NULL);
        assert_eq!(r.offset, 0);
        assert_eq!(r.size, 0);
    }

    #[test]
    fn rectangle_new() {
        let r = Rectangle::new(10, 20, 100, 200);
        assert_eq!(r.x, 10);
        assert_eq!(r.y, 20);
        assert_eq!(r.width, 100);
        assert_eq!(r.height, 200);
    }

    #[test]
    fn texture_create_info_mip_helpers() {
        use crate::enums::Target;

        let info = TextureCreateInfo {
            width: 256,
            height: 256,
            depth: 1,
            levels: 9,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: crate::enums::DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: crate::enums::SwizzleComponent::Red,
            swizzle_g: crate::enums::SwizzleComponent::Green,
            swizzle_b: crate::enums::SwizzleComponent::Blue,
            swizzle_a: crate::enums::SwizzleComponent::Alpha,
        };

        // Level 0: 256x256
        assert_eq!(info.mip_stride(0), 256 * 4);
        assert_eq!(info.mip_size_2d(0), 256 * 4 * 256);
        assert_eq!(info.mip_size(0), 256 * 4 * 256);

        // Level 1: 128x128
        assert_eq!(info.mip_stride(1), 128 * 4);
        assert_eq!(info.mip_size_2d(1), 128 * 4 * 128);

        // Level 8: 1x1 (256 >> 8 = 1)
        assert_eq!(info.mip_stride(8), 4);
        assert_eq!(info.mip_size(8), 4);
    }

    #[test]
    fn texture_create_info_depth_or_layers() {
        use crate::enums::Target;

        let base = TextureCreateInfo {
            width: 64,
            height: 64,
            depth: 4,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: crate::enums::DepthStencilMode::Depth,
            target: Target::Texture3D,
            swizzle_r: crate::enums::SwizzleComponent::Red,
            swizzle_g: crate::enums::SwizzleComponent::Green,
            swizzle_b: crate::enums::SwizzleComponent::Blue,
            swizzle_a: crate::enums::SwizzleComponent::Alpha,
        };

        // 3D texture returns depth as-is
        assert_eq!(base.depth_or_layers(), 4);

        // 2D array returns depth
        let array = TextureCreateInfo {
            target: Target::Texture2DArray,
            ..base
        };
        assert_eq!(array.depth_or_layers(), 4);

        // Cubemap returns 6
        let cube = TextureCreateInfo {
            target: Target::Cubemap,
            ..base
        };
        assert_eq!(cube.depth_or_layers(), 6);

        // Plain 2D returns 1
        let flat = TextureCreateInfo {
            target: Target::Texture2D,
            ..base
        };
        assert_eq!(flat.depth_or_layers(), 1);
    }

    #[test]
    fn texture_create_info_block_compressed_mip() {
        use crate::enums::Target;

        // BC1: 4x4 block, 8 bytes per block
        let info = TextureCreateInfo {
            width: 64,
            height: 64,
            depth: 1,
            levels: 7,
            samples: 1,
            block_width: 4,
            block_height: 4,
            bytes_per_pixel: 8,
            format: Format::Bc1RgbaUnorm,
            depth_stencil_mode: crate::enums::DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: crate::enums::SwizzleComponent::Red,
            swizzle_g: crate::enums::SwizzleComponent::Green,
            swizzle_b: crate::enums::SwizzleComponent::Blue,
            swizzle_a: crate::enums::SwizzleComponent::Alpha,
        };

        // Level 0: 64/4=16 blocks wide, stride = 16*8 = 128
        assert_eq!(info.mip_stride(0), 128);
        // Level 0: 16 blocks high, size = 128*16 = 2048
        assert_eq!(info.mip_size(0), 2048);
    }

    #[test]
    fn resource_descriptor_collection_hash() {
        use std::collections::HashSet;

        let a = ResourceDescriptorCollection {
            descriptors: vec![ResourceDescriptor {
                binding: 0,
                count: 1,
                resource_type: crate::enums::ResourceType::UniformBuffer,
                stages: crate::enums::ResourceStages::VERTEX,
            }],
        };
        let b = ResourceDescriptorCollection {
            descriptors: vec![ResourceDescriptor {
                binding: 0,
                count: 1,
                resource_type: crate::enums::ResourceType::UniformBuffer,
                stages: crate::enums::ResourceStages::VERTEX,
            }],
        };

        let mut set = HashSet::new();
        set.insert(a);
        // b is identical so inserting should not increase set size
        set.insert(b);
        assert_eq!(set.len(), 1);
    }

    #[test]
    #[allow(clippy::float_cmp)] // exact default literals (0.0) are exactly representable
    fn color_f_default() {
        let c = ColorF::default();
        assert_eq!(c.red, 0.0);
        assert_eq!(c.green, 0.0);
        assert_eq!(c.blue, 0.0);
        assert_eq!(c.alpha, 0.0);
    }

    #[test]
    #[allow(clippy::float_cmp)] // exact default literal (1.0) is exactly representable
    fn sampler_create_info_create() {
        use crate::enums::*;

        let s = SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest);
        assert_eq!(s.min_filter, MinFilter::Nearest);
        assert_eq!(s.mag_filter, MagFilter::Nearest);
        assert!(!s.seamless_cubemap);
        assert_eq!(s.address_u, AddressMode::ClampToEdge);
        assert_eq!(s.max_anisotropy, 1.0);
    }
}
