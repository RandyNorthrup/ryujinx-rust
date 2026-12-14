//! Texture pool: decodes guest texture descriptors into [`TextureInfo`] and
//! (once wired to the texture cache) maps descriptor IDs to host textures.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TexturePool`. This module
//! currently provides the descriptor-decoding half (`get_info` and friends),
//! which is pure and self-contained. The cache-integrated `Get`/`GetForBinding`
//! path (creating/looking up textures via `TextureCache`, the alias lists, the
//! dereference queue) is layered on once `TextureCache` is ported.

// The pool struct + cache-integrated lookups arrive with TextureCache; until
// then only the decoder below is exercised (by tests).
#![allow(dead_code)]

use std::sync::Arc;

use ryujinx_graphics_gal::{DepthStencilMode, Format, Renderer, SwizzleComponent, Target};
use ryujinx_graphics_texture::size_calculator;

use crate::gpu_context::GpuContext;
use crate::image::format_table;
use crate::image::pool::{DESCRIPTOR_SIZE, Pool};
use crate::image::texture::Texture;
use crate::image::texture_cache::TextureCache;
use crate::image::{
    FormatInfo, ITextureDescriptor, TextureComponentConverter, TextureDescriptor,
    TextureDescriptorType, TextureInfo, TextureMsaaModeConverter, TextureSearchFlags,
    TextureTargetConverter,
};
use crate::memory::{MemoryManager, PhysicalMemory};

/// Decode a guest [`TextureDescriptor`] into a [`TextureInfo`], also returning
/// the layer size in bytes (0 unless a base-level mip offset was applied).
///
/// Faithful port of C# `TexturePool.GetInfo`: resolves target/format/size,
/// folds 1D targets into 2D (for cache-management compatibility), applies the
/// base-level mip offset to the address, clamps mip levels, and derives the
/// depth-stencil mode from the swizzle.
#[must_use]
pub(crate) fn get_info(descriptor: &TextureDescriptor) -> (TextureInfo, i32) {
    let mut depth_or_layers = descriptor.unpack_depth();
    let mut levels = descriptor.unpack_levels();

    let msaa_mode = descriptor.unpack_texture_msaa_mode();
    let samples_in_x = TextureMsaaModeConverter::samples_in_x(msaa_mode) as i32;
    let samples_in_y = TextureMsaaModeConverter::samples_in_y(msaa_mode) as i32;

    let stride = descriptor.unpack_stride();

    let descriptor_type = descriptor.unpack_texture_descriptor_type();
    let is_linear = descriptor_type == TextureDescriptorType::Linear;

    let mut target = TextureTargetConverter::convert(
        descriptor.unpack_texture_target(),
        (samples_in_x | samples_in_y) != 1,
    );

    let mut width = if target == Target::TextureBuffer {
        descriptor.unpack_buffer_texture_width()
    } else {
        descriptor.unpack_width()
    };
    let mut height = descriptor.unpack_height();

    if matches!(
        target,
        Target::Texture2DMultisample | Target::Texture2DMultisampleArray
    ) {
        // Divided back before the backend texture is created.
        width *= samples_in_x;
        height *= samples_in_y;
    }

    // 1D targets are folded into 2D so render-target/copy textures (which use 2D
    // targets) can match them in the cache.
    if target == Target::Texture1D {
        target = Target::Texture2D;
        height = 1;
    } else if target == Target::Texture1DArray {
        target = Target::Texture2DArray;
        height = 1;
    }

    let format = descriptor.unpack_format();
    let srgb = descriptor.unpack_srgb();
    let mut gpu_va = descriptor.unpack_address();

    let format_info = format_table::try_get_texture_format(format, srgb).unwrap_or_else(|| {
        if gpu_va != 0 && format != 0 {
            tracing::error!("Invalid texture format {format:#x} (sRGB: {srgb}).");
        }
        FormatInfo::DEFAULT
    });

    let mut gob_blocks_in_y = descriptor.unpack_gob_blocks_in_y();
    let mut gob_blocks_in_z = descriptor.unpack_gob_blocks_in_z();
    let gob_blocks_in_tile_x = descriptor.unpack_gob_blocks_in_tile_x();

    let mut layer_size = 0;

    let min_lod = descriptor.unpack_base_level();
    let max_lod = descriptor.unpack_max_level_inclusive();

    // Linear textures don't support mipmaps, so that case is not handled here.
    if (min_lod != 0 || max_lod + 1 != levels) && target != Target::TextureBuffer && !is_linear {
        let depth = TextureInfo::get_depth_static(target, depth_or_layers);
        let layers = TextureInfo::get_layers_static(target, depth_or_layers);

        let size_info = size_calculator::get_block_linear_texture_size(
            width,
            height,
            depth,
            levels,
            layers,
            i32::from(format_info.block_width),
            i32::from(format_info.block_height),
            i32::from(format_info.bytes_per_pixel),
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x,
            0,
        );

        layer_size = size_info.layer_size;

        if min_lod != 0 && min_lod < levels {
            // A non-zero base level adds the mip-level offset to the address so
            // the texture manager can locate the base level of an overlapping
            // cached texture that contains this one.
            gpu_va += size_info.get_mip_offset(min_lod) as u64;

            width = 1.max(width >> min_lod);
            height = 1.max(height >> min_lod);

            if target == Target::Texture3D {
                depth_or_layers = 1.max(depth_or_layers >> min_lod);
            }

            (gob_blocks_in_y, gob_blocks_in_z) = size_calculator::get_mip_gob_block_sizes(
                height,
                depth,
                i32::from(format_info.block_height),
                gob_blocks_in_y,
                gob_blocks_in_z,
                min_lod,
            );
        }

        levels = (max_lod - min_lod) + 1;
    }

    levels = clamp_levels(target, width, height, depth_or_layers, levels);

    let mut swizzle_r = TextureComponentConverter::convert(descriptor.unpack_swizzle_r());
    let mut swizzle_g = TextureComponentConverter::convert(descriptor.unpack_swizzle_g());
    let mut swizzle_b = TextureComponentConverter::convert(descriptor.unpack_swizzle_b());
    let mut swizzle_a = TextureComponentConverter::convert(descriptor.unpack_swizzle_a());

    let depth_stencil_mode = get_depth_stencil_mode(
        format_info.format,
        [swizzle_r, swizzle_g, swizzle_b, swizzle_a],
    );

    if format_info.format.is_depth_or_stencil() {
        swizzle_r = SwizzleComponent::Red;
        swizzle_g = SwizzleComponent::Red;
        swizzle_b = SwizzleComponent::Red;
        swizzle_a = if depth_stencil_mode == DepthStencilMode::Depth {
            SwizzleComponent::One
        } else {
            SwizzleComponent::Red
        };
    }

    let info = TextureInfo {
        gpu_address: gpu_va,
        width,
        height,
        depth_or_layers,
        levels,
        samples_in_x,
        samples_in_y,
        stride,
        is_linear,
        gob_blocks_in_y,
        gob_blocks_in_z,
        gob_blocks_in_tile_x,
        target,
        format_info,
        depth_stencil_mode,
        swizzle_r,
        swizzle_g,
        swizzle_b,
        swizzle_a,
    };

    (info, layer_size)
}

/// Clamp the mipmap level count to the maximum supported by the texture's
/// dimensions. Mirrors C# `TexturePool.ClampLevels`.
#[must_use]
pub(crate) fn clamp_levels(
    target: Target,
    width: i32,
    height: i32,
    depth_or_layers: i32,
    levels: i32,
) -> i32 {
    let mut max_size = width;

    if !matches!(target, Target::Texture1D | Target::Texture1DArray) {
        max_size = max_size.max(height);
    }

    if target == Target::Texture3D {
        max_size = max_size.max(depth_or_layers);
    }

    // BitOperations.Log2(maxSize) + 1.
    let max_levels = (32 - (max_size as u32).leading_zeros()) as i32;
    levels.min(max_levels)
}

/// Derive the depth-stencil mode from the swizzle components. Mirrors C#
/// `TexturePool.GetDepthStencilMode`.
#[must_use]
pub(crate) fn get_depth_stencil_mode(
    format: Format,
    components: [SwizzleComponent; 4],
) -> DepthStencilMode {
    // R = Depth, G = Stencil (inverted on 24-bit depth formats). NVN sets all
    // components to Depth (A = 1.0) for depth, or all to Stencil for stencil.
    let mut component = components[0];
    let mut index = 1;
    while index < 4 && !is_rg(component) {
        component = components[index];
        index += 1;
    }

    if !is_rg(component) {
        return DepthStencilMode::Depth;
    }

    if format == Format::D24UnormS8Uint {
        if component == SwizzleComponent::Red {
            DepthStencilMode::Stencil
        } else {
            DepthStencilMode::Depth
        }
    } else if component == SwizzleComponent::Red {
        DepthStencilMode::Depth
    } else {
        DepthStencilMode::Stencil
    }
}

/// Whether a swizzle component is the red or green channel.
const fn is_rg(component: SwizzleComponent) -> bool {
    matches!(component, SwizzleComponent::Red | SwizzleComponent::Green)
}

/// Maps guest texture-descriptor IDs to cached host textures, backed by the
/// generic [`Pool`] (descriptor storage + write tracking). Corresponds to C#
/// `TexturePool` (the cache-integrated half).
pub struct TexturePool<R: Renderer> {
    pool: Pool<R, Arc<Texture<R>>, TextureDescriptor>,
    /// Linked-list timestamp for the pool cache (`IPool` equivalent).
    pub cache_timestamp: u64,
}

impl<R: Renderer + 'static> TexturePool<R> {
    /// Create a texture pool over `[address, address + (maximum_id+1)*0x20)`.
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
    ) -> Self {
        Self {
            pool: Pool::new(context, physical_memory, address, maximum_id),
            cache_timestamp: 0,
        }
    }

    /// Pool base address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.pool.address()
    }

    /// Whether `id` is within the pool's valid descriptor range.
    #[must_use]
    pub const fn is_valid_id(&self, id: i32) -> bool {
        self.pool.is_valid_id(id)
    }

    /// Read the guest texture descriptor for `id` from the pool's memory.
    /// Mirrors C# `Pool.GetDescriptorRef` (via `TexturePool.GetForBinding`).
    /// `id` must be valid (see [`is_valid_id`](Self::is_valid_id)).
    #[must_use]
    pub fn get_descriptor(&self, id: i32) -> TextureDescriptor {
        self.pool.get_descriptor(id)
    }

    /// Synchronize the pool against guest memory and decrement reference
    /// counts on any replaced cached textures, removing disposed entries from
    /// `cache`.
    fn sync_with_cache(&mut self, cache: &mut TextureCache<R>) {
        let removed: std::cell::RefCell<Vec<Arc<Texture<R>>>> = std::cell::RefCell::new(Vec::new());
        self.pool.synchronize_memory(&|pool, addr, size| {
            Self::invalidate_range_impl(pool, addr, size, &mut removed.borrow_mut());
        });
        for old in removed.into_inner() {
            if !old.is_disposed() && old.decrement_reference_count() {
                cache.remove_texture_from_cache(&old);
            }
        }
    }

    /// Resolve descriptor `id` to its cached texture, creating it through
    /// `cache` on a miss (translating the descriptor's GPU address via
    /// `memory_manager`). Synchronizes the pool with guest memory once per
    /// frame. Mirrors C# `TexturePool.Get`.
    pub fn get(
        &mut self,
        id: i32,
        memory_manager: &MemoryManager,
        cache: &mut TextureCache<R>,
    ) -> Option<Arc<Texture<R>>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }

        let ctx_seq = self.pool.context().sequence_number();
        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);
            self.sync_with_cache(cache);
        }

        let idx = id as usize;
        // Never return a previously disposed texture whose host allocation was
        // released (e.g. if evicted outside the pool); clear the slot and
        // re-resolve from the cache.
        if self.pool.items()[idx]
            .as_ref()
            .is_some_and(|t| t.is_disposed())
        {
            self.pool.items_mut()[idx] = None;
        }

        if self.pool.items()[idx].is_none() {
            let descriptor = self.pool.get_descriptor(id);
            // A pool index may point at an uninitialized guest heap slot;
            // validate the descriptor address before decoding format,
            // dimensions, or layout fields (mirrors Ryubing 1.4.8 TexturePool.cs).
            let raw_gpu_va = descriptor.unpack_address();
            if raw_gpu_va == 0 || !memory_manager.is_mapped(raw_gpu_va) {
                return None;
            }
            let (info, layer_size) = get_info(&descriptor);
            let address = memory_manager.translate(info.gpu_address);
            if address == crate::memory::PTE_UNMAPPED {
                return None;
            }
            let size_info = info.calculate_size_info(layer_size);
            let range =
                memory_manager.get_physical_regions(info.gpu_address, size_info.total_size as u64);
            // Pool-owned textures use `ForSampler` so the auto-delete cache does
            // not also take ownership (the pool keeps them alive via its own
            // reference count, mirroring C# `TexturePool.GetInternal`).
            let texture = cache.find_or_create_texture(
                address,
                info,
                TextureSearchFlags::FOR_SAMPLER,
                Some(range),
                layer_size,
            )?;
            texture.increment_reference_count();
            self.pool.items_mut()[idx] = Some(texture);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
        }

        self.pool.items()[idx].clone()
    }

    /// Check if the pool was modified, returning the last sequence number
    /// where a modification was detected (a number that increments each time
    /// a modification is detected). Synchronizes with guest memory on first
    /// access per frame. Mirrors C# `TexturePool.CheckModified`.
    pub fn check_modified(&mut self, cache: &mut TextureCache<R>) -> i32 {
        let ctx_seq = self.pool.context().sequence_number();

        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);
            self.sync_with_cache(cache);
        }

        self.pool.modified_sequence_number()
    }

    /// Invalidate cached textures whose guest descriptor changed (called by
    /// `synchronize_memory` for each dirtied sub-range). Mirrors the texture
    /// pool's `InvalidateRangeImpl`.
    fn invalidate_range_impl(
        pool: &mut Pool<R, Arc<Texture<R>>, TextureDescriptor>,
        address: u64,
        size: u64,
        removed: &mut Vec<Arc<Texture<R>>>,
    ) {
        let pool_address = pool.address();
        let end_address = address + size;
        let mut addr = address;

        while addr < end_address {
            let id = ((addr - pool_address) / DESCRIPTOR_SIZE) as usize;

            if pool.items().get(id).is_some_and(Option::is_some) {
                let descriptor = pool.get_descriptor(id as i32);
                if descriptor != pool.descriptor_cache()[id] {
                    // The descriptor changed: drop the stale texture so the next
                    // `get` recreates it and release the pool's reference.
                    if let Some(old) = pool.items_mut()[id].take() {
                        removed.push(old);
                    }
                }
            }

            addr += DESCRIPTOR_SIZE;
        }
    }

    /// Release all pooled texture references.
    pub fn dispose(&mut self) {
        self.pool.dispose(&|texture: &mut Arc<Texture<R>>| {
            if !texture.is_disposed() {
                let _ = texture.decrement_reference_count();
            }
        });
    }
}

impl<R: Renderer + 'static> crate::image::pool_cache::IPool for TexturePool<R> {
    fn address(&self) -> u64 {
        self.pool.address()
    }

    fn cache_timestamp(&self) -> u64 {
        self.cache_timestamp
    }

    fn set_cache_timestamp(&mut self, ts: u64) {
        self.cache_timestamp = ts;
    }

    fn dispose(&mut self) {
        Self::dispose(self);
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_levels, get_depth_stencil_mode, get_info};
    use crate::image::TextureDescriptor;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};

    /// Descriptor for a 64x32, single-level, non-linear 2D texture. Format word
    /// is 0 (falls back to the default RGBA8 format), MSAA 1x1, no mip offset.
    fn make_descriptor() -> TextureDescriptor {
        TextureDescriptor {
            word0: 0,              // format 0 -> default RGBA8; swizzles = Zero
            word1: 0,              // address low
            word2: 0,              // address high; descriptor type = Buffer (not Linear)
            word3: 0,              // levels = 1, gob blocks = 1, stride 0
            word4: 63 | (1 << 23), // width-1 = 63 (=> 64); target bits = 1 (Texture2D)
            word5: 31,             // height-1 = 31 (=> 32); depth-1 = 0 (=> 1)
            word6: 0,
            word7: 0, // base level 0, max level 0, MSAA 1x1
        }
    }

    #[test]
    fn get_info_decodes_simple_2d_texture() {
        let (info, layer_size) = get_info(&make_descriptor());

        assert_eq!(info.width, 64);
        assert_eq!(info.height, 32);
        assert_eq!(info.depth_or_layers, 1);
        assert_eq!(info.levels, 1);
        assert_eq!(info.target, Target::Texture2D);
        assert_eq!(info.samples_in_x, 1);
        assert_eq!(info.samples_in_y, 1);
        assert!(!info.is_linear);
        assert_eq!(info.format_info.format, Format::R8G8B8A8Unorm);
        assert_eq!(layer_size, 0, "no base-level mip offset");
    }

    #[test]
    fn get_info_folds_1d_into_2d() {
        let mut d = make_descriptor();
        // Target field (word4 bits 23..27) = 0 => Texture1D.
        d.word4 = 63; // width-1 = 63, target = 0 (Texture1D)
        let (info, _) = get_info(&d);
        assert_eq!(info.target, Target::Texture2D, "1D folds into 2D");
        assert_eq!(info.height, 1, "folded 1D has height 1");
    }

    #[test]
    fn clamp_levels_limits_to_dimension_log2() {
        // 64x32 -> max dimension 64 -> log2(64)+1 = 7 levels.
        assert_eq!(clamp_levels(Target::Texture2D, 64, 32, 1, 16), 7);
        // Requesting fewer than the max keeps the request.
        assert_eq!(clamp_levels(Target::Texture2D, 64, 32, 1, 3), 3);
        // 3D also considers depth.
        assert_eq!(clamp_levels(Target::Texture3D, 8, 8, 64, 16), 7);
    }

    #[test]
    fn texture_pool_construction_and_invalid_id() {
        use crate::gpu_context::tests::make_test_gpu_context;
        use crate::image::texture_cache::TextureCache;
        use crate::memory::MemoryManager;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use std::sync::Arc;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut pool = super::TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x1000, 3);
        assert_eq!(pool.address(), 0x1000);

        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));

        // An out-of-range descriptor id resolves to nothing.
        assert!(pool.get(99, &mm, &mut cache).is_none());
    }

    #[test]
    fn depth_stencil_mode_from_swizzle() {
        use SwizzleComponent::{Green, One, Red};
        // All-red on a 24-bit depth format reads the stencil aspect.
        assert_eq!(
            get_depth_stencil_mode(Format::D24UnormS8Uint, [Red, Red, Red, One]),
            DepthStencilMode::Stencil
        );
        // Green selects the opposite aspect on a 24-bit depth format.
        assert_eq!(
            get_depth_stencil_mode(Format::D24UnormS8Uint, [Green, Green, Green, One]),
            DepthStencilMode::Depth
        );
        // No red/green channel at all defaults to depth.
        assert_eq!(
            get_depth_stencil_mode(Format::D32Float, [One, One, One, One]),
            DepthStencilMode::Depth
        );
    }
}
