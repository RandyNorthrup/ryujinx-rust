// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A texture cache that automatically evicts textures that have not been used
//! for some time. Backed by a rotated, fixed-capacity list: when new textures
//! are added, the least-recently-used ones at the front are removed.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.AutoDeleteCache` (the
//! long-duration cache). The short-duration cache (`ShortTextureCacheEntry` and
//! the `AddShortCache`/`ProcessShortCache` machinery) is a separate optimization
//! layered on top and is ported alongside `TextureCache`.

// The cache is consumed by `TextureCache`/`TextureManager`, which arrive later
// in the M10.1 chain; until then its surface is unused outside tests.
#![allow(dead_code)]

use std::sync::Arc;

use ryujinx_graphics_gal::Renderer;

use crate::graphics_config::VramUsageMode;
use crate::image::lru_list::LruList;
use crate::image::texture::Texture;

/// Minimum number of cached textures before memory-pressure eviction kicks in.
const MIN_COUNT_FOR_DELETION: usize = 32;
/// Default hard cap on the number of cached textures.
const MAX_CAPACITY: usize = 2048;

const GIB: u64 = 1024 * 1024 * 1024;
/// Cache size floor.
const MIN_TEXTURE_SIZE_CAPACITY: u64 = 512 * 1024 * 1024;
/// Cache size floor in conservative VRAM mode.
const CONSERVATIVE_MIN_TEXTURE_SIZE_CAPACITY: u64 = 256 * 1024 * 1024;
/// Cache size used when host memory is small / unknown.
const DEFAULT_TEXTURE_SIZE_CAPACITY: u64 = GIB;
/// Cache size ceilings by host memory tier.
const TEXTURE_SIZE_CAPACITY_6GIB: u64 = 4 * GIB;
const TEXTURE_SIZE_CAPACITY_8GIB: u64 = 6 * GIB;
const TEXTURE_SIZE_CAPACITY_12GIB: u64 = 12 * GIB;
/// Fraction of host GPU memory the cache is allowed to use.
const MEMORY_SCALE_FACTOR: f32 = 0.50;

/// The automatic-deletion (long-duration) texture cache.
pub struct AutoDeleteCache<R: Renderer> {
    /// Cached textures, ordered least- to most-recently used (front = oldest).
    textures: LruList<Arc<Texture<R>>>,
    /// Sum of the sizes of all cached textures.
    total_size: u64,
    /// Soft cap on `total_size` above which eviction is triggered.
    max_cache_memory_usage: u64,
    /// Hard cap on the number of cached textures (tuned by [`VramUsageMode`]).
    max_capacity: usize,
}

impl<R: Renderer> Default for AutoDeleteCache<R> {
    fn default() -> Self {
        Self {
            textures: LruList::new(),
            total_size: 0,
            max_cache_memory_usage: DEFAULT_TEXTURE_SIZE_CAPACITY,
            max_capacity: MAX_CAPACITY,
        }
    }
}

impl<R: Renderer> AutoDeleteCache<R> {
    /// Create an empty cache with the default size budget.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the cache's memory budget from the host GPU/CPU memory sizes. With a
    /// small or unknown host, the default budget is kept. Mirrors C#
    /// `AutoDeleteCache.Initialize`.
    pub fn initialize(&mut self, maximum_gpu_memory: u64, cpu_memory_size: u64) {
        let cpu_memory_gib = cpu_memory_size / GIB;

        if cpu_memory_gib < 6 || maximum_gpu_memory == 0 {
            self.max_cache_memory_usage = DEFAULT_TEXTURE_SIZE_CAPACITY;
            return;
        }

        let max_capacity = match cpu_memory_gib {
            6 => TEXTURE_SIZE_CAPACITY_6GIB,
            8 => TEXTURE_SIZE_CAPACITY_8GIB,
            _ => TEXTURE_SIZE_CAPACITY_12GIB,
        };

        let cache_memory = (maximum_gpu_memory as f32 * MEMORY_SCALE_FACTOR) as u64;
        self.max_cache_memory_usage = cache_memory.clamp(MIN_TEXTURE_SIZE_CAPACITY, max_capacity);
        self.max_capacity = MAX_CAPACITY;
    }

    /// Configures the cache's memory and texture-count budgets according to the
    /// user-selected [`VramUsageMode`] (Conservative / Balanced / Aggressive / `HighEnd`).
    pub fn initialize_with_mode(
        &mut self,
        maximum_gpu_memory: u64,
        cpu_memory_size: u64,
        mode: VramUsageMode,
    ) {
        let low_vram = maximum_gpu_memory > 0 && maximum_gpu_memory <= 6 * GIB;
        let (scale_factor, min_cap, max_cap, count_cap) = match mode {
            VramUsageMode::Conservative => (
                if low_vram { 0.20_f32 } else { 0.25_f32 },
                CONSERVATIVE_MIN_TEXTURE_SIZE_CAPACITY,
                if low_vram {
                    1024 * 1024 * 1024
                } else {
                    1536 * 1024 * 1024
                },
                768,
            ),
            VramUsageMode::Balanced => (
                if low_vram { 0.30_f32 } else { 0.40_f32 },
                MIN_TEXTURE_SIZE_CAPACITY,
                if low_vram {
                    1280 * 1024 * 1024
                } else {
                    4 * GIB
                },
                1536,
            ),
            VramUsageMode::Aggressive => (0.60_f32, MIN_TEXTURE_SIZE_CAPACITY, 6 * GIB, 2048),
            VramUsageMode::HighEnd => (0.75_f32, GIB, 12 * GIB, 4096),
        };
        let cpu_cap = if cpu_memory_size > 0 {
            (cpu_memory_size / 3).max(min_cap)
        } else {
            max_cap
        };
        let effective_max = max_cap.min(cpu_cap).max(min_cap);
        let budget = if maximum_gpu_memory == 0 {
            DEFAULT_TEXTURE_SIZE_CAPACITY.min(effective_max)
        } else {
            ((maximum_gpu_memory as f32) * scale_factor) as u64
        };
        self.max_cache_memory_usage = budget.clamp(min_cap, effective_max);
        self.max_capacity = count_cap;
    }

    /// Add `texture` to the cache unconditionally (even if already present --
    /// callers that may re-add should use [`lift`](Self::lift)). Takes a cache
    /// reference and evicts the least-used texture if over capacity, returning
    /// the evicted texture if its reference count reached zero. Mirrors C#
    /// `AutoDeleteCache.Add`.
    pub fn add(&mut self, texture: &Arc<Texture<R>>) -> Option<Arc<Texture<R>>> {
        let accounted = texture.cache_accounting_size();
        texture.set_cached_accounting_size(accounted);
        self.total_size = self.total_size.saturating_add(accounted);

        texture.increment_reference_count();
        let node = self.textures.push_back(Arc::clone(texture));
        texture.set_cache_node(Some(node));

        if self.textures.len() > self.max_capacity
            || (self.total_size > self.max_cache_memory_usage
                && self.textures.len() >= MIN_COUNT_FOR_DELETION)
        {
            self.remove_least_used_texture()
        } else {
            None
        }
    }

    /// Move `texture` to the most-recently-used position, or add it if not yet
    /// cached. Lifting keeps a texture alive against eviction; returns any
    /// evicted texture whose reference count reached zero. Mirrors C#
    /// `AutoDeleteCache.Lift`.
    pub fn lift(&mut self, texture: &Arc<Texture<R>>) -> Option<Arc<Texture<R>>> {
        if let Some(node) = texture.cache_node() {
            self.textures.move_to_back(node);

            if self.total_size > self.max_cache_memory_usage
                && self.textures.len() >= MIN_COUNT_FOR_DELETION
            {
                self.remove_least_used_texture()
            } else {
                None
            }
        } else {
            self.add(texture)
        }
    }

    /// Evict the least-recently-used texture from the cache, flushing GPU
    /// modifications back to guest memory first. Returns `Some(oldest)` if its
    /// reference count dropped to zero (so `TextureCache` can remove it from
    /// the range index).
    fn remove_least_used_texture(&mut self) -> Option<Arc<Texture<R>>> {
        let oldest = self.textures.front().map(Arc::clone)?;

        let accounted = oldest.take_cached_accounting_size();
        self.total_size = self.total_size.saturating_sub(accounted);

        // Execute any deferred GPU-to-GPU copies sourced from this texture and
        // flush GPU-modified data back to guest memory before disposal.
        if !oldest.check_modified(false) {
            oldest.synchronize_dependents();
            oldest.flush_if_modified();
        }

        self.textures.pop_front();
        oldest.set_cache_node(None);

        if oldest.decrement_reference_count() {
            Some(oldest)
        } else {
            None
        }
    }

    /// Add `texture` to the cache and stamp `cur_frame`, protecting recently
    /// used textures (`< min_idle_frames` old) from memory-budget eviction while
    /// still enforcing the hard `max_capacity` count ceiling.
    pub fn add_with_frame(
        &mut self,
        texture: &Arc<Texture<R>>,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        texture.touch_used_frame(cur_frame);
        let accounted = texture.cache_accounting_size();
        texture.set_cached_accounting_size(accounted);
        self.total_size = self.total_size.saturating_add(accounted);

        texture.increment_reference_count();
        let node = self.textures.push_back(Arc::clone(texture));
        texture.set_cache_node(Some(node));

        if self.textures.len() > self.max_capacity {
            return self.evict_one_eligible(cur_frame, 0);
        }
        if self.total_size > self.max_cache_memory_usage
            && self.textures.len() >= MIN_COUNT_FOR_DELETION
        {
            return self.evict_one_eligible(cur_frame, min_idle_frames);
        }
        None
    }

    /// Move `texture` to the most-recently-used position and stamp `cur_frame`
    /// (or add it if not yet cached), protecting active-frame textures from
    /// mid-frame eviction.
    pub fn lift_with_frame(
        &mut self,
        texture: &Arc<Texture<R>>,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        if let Some(node) = texture.cache_node() {
            texture.touch_used_frame(cur_frame);
            self.textures.move_to_back(node);

            if self.total_size > self.max_cache_memory_usage
                && self.textures.len() >= MIN_COUNT_FOR_DELETION
            {
                self.evict_one_eligible(cur_frame, min_idle_frames)
            } else {
                None
            }
        } else {
            self.add_with_frame(texture, cur_frame, min_idle_frames)
        }
    }

    /// Evict at most one non-actively-bound texture that has been idle for at
    /// least `min_idle_frames` frames.
    fn evict_one_eligible(
        &mut self,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        let max_scan = self.textures.len().min(32);
        for _ in 0..max_scan {
            let front = self.textures.front().map(Arc::clone)?;
            let age = cur_frame.saturating_sub(front.last_used_frame());
            let required_idle = if min_idle_frames > 0 && front.is_astc() {
                min_idle_frames.saturating_mul(3)
            } else {
                min_idle_frames
            };
            if front.is_actively_bound() || (required_idle > 0 && age < required_idle) {
                if let Some(node) = front.cache_node() {
                    self.textures.move_to_back(node);
                }
                continue;
            }
            return self.remove_least_used_texture();
        }
        None
    }

    /// Evict oldest non-actively-bound textures until `total_size <= target_bytes`
    /// (or at most `max_evict` textures have been evicted), returning every
    /// evicted texture whose reference count reached zero. Keeps a small floor
    /// of 4 textures so huge 4K / shadow-atlas allocations can still be reclaimed
    /// even when fewer than `MIN_COUNT_FOR_DELETION` textures are cached.
    pub fn evict_to_target(&mut self, target_bytes: u64, max_evict: usize) -> Vec<Arc<Texture<R>>> {
        self.evict_to_target_idle(target_bytes, max_evict, 0, 0)
    }

    /// Evict oldest non-actively-bound textures that have been untouched for at
    /// least `min_idle_frames` presented frames (3x longer for ASTC textures to
    /// avoid costly CPU re-decodes), stopping once `total_size <= target_bytes`
    /// or `max_evict` entries have been evicted.
    pub fn evict_to_target_idle(
        &mut self,
        target_bytes: u64,
        max_evict: usize,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Vec<Arc<Texture<R>>> {
        const MIN_COUNT_FOR_PRESSURE: usize = 4;
        let mut evicted = Vec::new();
        let mut evicted_count = 0usize;
        let max_scan = self.textures.len().min(max_evict.saturating_mul(4).max(32));
        let mut scanned = 0usize;
        while self.total_size > target_bytes
            && self.textures.len() > MIN_COUNT_FOR_PRESSURE
            && evicted_count < max_evict
            && scanned < max_scan
        {
            scanned += 1;
            let Some(front) = self.textures.front().map(Arc::clone) else {
                break;
            };
            let age = cur_frame.saturating_sub(front.last_used_frame());
            let required_idle = if min_idle_frames > 0 && front.is_astc() {
                min_idle_frames.saturating_mul(3)
            } else {
                min_idle_frames
            };
            if front.is_actively_bound() || (required_idle > 0 && age < required_idle) {
                if let Some(node) = front.cache_node() {
                    self.textures.move_to_back(node);
                }
                continue;
            }
            evicted_count += 1;
            if let Some(dead) = self.remove_least_used_texture() {
                evicted.push(dead);
            }
        }
        evicted
    }

    /// Evict oldest non-actively-bound textures while `total_size` exceeds the
    /// configured `max_cache_memory_usage` budget (handles single large 4K /
    /// shadow-atlas allocations that require reclaiming multiple older entries).
    pub fn evict_over_budget(&mut self, max_evict: usize) -> Vec<Arc<Texture<R>>> {
        self.evict_over_budget_idle(max_evict, 0, 0)
    }

    /// Frame-age-aware variant of [`Self::evict_over_budget`] that refuses to
    /// evict textures used within the last `min_idle_frames` presented frames,
    /// preventing active 4K render targets and swapchain backbuffers from
    /// thrashing with synchronous GPU-to-CPU flushes.
    pub fn evict_over_budget_idle(
        &mut self,
        max_evict: usize,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Vec<Arc<Texture<R>>> {
        if self.total_size <= self.max_cache_memory_usage
            || self.textures.len() < MIN_COUNT_FOR_DELETION
        {
            return Vec::new();
        }
        self.evict_to_target_idle(
            self.max_cache_memory_usage,
            max_evict,
            cur_frame,
            min_idle_frames,
        )
    }

    /// Remove a specific `texture` from the cache, returning `true` if it was
    /// present and removed. When `flush` is set, modified data is flushed back
    /// first. Mirrors C# `AutoDeleteCache.Remove`.
    pub fn remove(&mut self, texture: &Arc<Texture<R>>, flush: bool) -> bool {
        let Some(node) = texture.cache_node() else {
            return false;
        };

        if !texture.check_modified(false) {
            texture.synchronize_dependents();
            if flush {
                texture.flush_if_modified();
            }
        }

        self.textures.unlink(node);
        let accounted = texture.take_cached_accounting_size();
        self.total_size = self.total_size.saturating_sub(accounted);
        texture.set_cache_node(None);

        texture.decrement_reference_count()
    }

    /// Number of textures currently cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.textures.len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Total size in bytes of all cached textures.
    #[must_use]
    pub const fn total_size(&self) -> u64 {
        self.total_size
    }

    /// The cache's current memory budget.
    #[must_use]
    pub const fn max_cache_memory_usage(&self) -> u64 {
        self.max_cache_memory_usage
    }

    /// Iterate the cached textures, least- to most-recently used.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<Texture<R>>> {
        self.textures.iter()
    }

    /// Drain all cached texture entries without flushing back to guest memory,
    /// clearing LRU nodes and accounting totals for session teardown.
    pub fn drain_all(&mut self) -> Vec<Arc<Texture<R>>> {
        let mut drained = Vec::with_capacity(self.textures.len());
        while let Some(tex) = self.textures.pop_front() {
            let _ = tex.take_cached_accounting_size();
            tex.set_cache_node(None);
            drained.push(tex);
        }
        self.total_size = 0;
        drained
    }
}

#[cfg(test)]
mod tests {
    use super::{AutoDeleteCache, DEFAULT_TEXTURE_SIZE_CAPACITY, MIN_TEXTURE_SIZE_CAPACITY};
    use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
    use crate::image::texture::Texture;
    use crate::image::texture_scale_mode::TextureScaleMode;
    use crate::image::{FormatInfo, TextureInfo};
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};
    use ryujinx_graphics_texture::size_info::SizeInfo;
    use ryujinx_memory::range::MultiRange;
    use std::sync::Arc;

    fn make_info() -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width: 64,
            height: 64,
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

    fn make_texture(size_bytes: i32) -> Arc<Texture<MockRenderer>> {
        let ctx = Arc::new(make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        Texture::new(
            ctx,
            pm,
            make_info(),
            SizeInfo::new_linear(size_bytes),
            MultiRange::single(0x1000, size_bytes as u64),
            TextureScaleMode::Undesired,
        )
    }

    #[test]
    fn initialize_picks_budget_from_host_memory() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        assert_eq!(
            cache.max_cache_memory_usage(),
            DEFAULT_TEXTURE_SIZE_CAPACITY
        );

        // Small host memory keeps the default budget.
        cache.initialize(8 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        assert_eq!(
            cache.max_cache_memory_usage(),
            DEFAULT_TEXTURE_SIZE_CAPACITY
        );

        // Larger host memory scales the budget (clamped to the floor here, since
        // 50% of a small GPU-memory figure is below the minimum).
        cache.initialize(64 * 1024 * 1024, 8 * 1024 * 1024 * 1024);
        assert_eq!(cache.max_cache_memory_usage(), MIN_TEXTURE_SIZE_CAPACITY);
    }

    #[test]
    fn add_tracks_size_refcount_and_cache_node() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let tex = make_texture(0x1000);

        cache.add(&tex);

        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_size(), 0x1000);
        assert_eq!(tex.reference_count(), 1, "cache holds a reference");
        assert!(tex.cache_node().is_some(), "cache node assigned");
    }

    #[test]
    fn remove_releases_reference_and_clears_node() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let tex = make_texture(0x2000);
        cache.add(&tex);

        // The texture itself plus the cache hold references.
        tex.increment_reference_count();
        assert_eq!(tex.reference_count(), 2);

        let still_referenced = !cache.remove(&tex, false);
        assert!(still_referenced, "our extra reference remains");
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_size(), 0);
        assert!(tex.cache_node().is_none());
        assert_eq!(tex.reference_count(), 1);

        // Removing again is a no-op (not cached).
        assert!(!cache.remove(&tex, false));
    }

    #[test]
    fn lift_adds_when_absent_and_reorders_when_present() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let a = make_texture(0x1000);
        let b = make_texture(0x1000);

        // Lifting an uncached texture adds it.
        cache.lift(&a);
        cache.add(&b);
        assert_eq!(cache.len(), 2);

        // `a` is the oldest; lifting it makes `b` the oldest instead.
        cache.lift(&a);
        let oldest = cache.iter().next().expect("non-empty");
        assert!(Arc::ptr_eq(oldest, &b), "b is now least-recently-used");
    }

    #[test]
    fn evicts_least_used_under_memory_pressure() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        // 64 MiB textures; the default budget is 1 GiB (16 of them), and
        // memory eviction only triggers past MIN_COUNT_FOR_DELETION (32).
        let textures: Vec<_> = (0..40).map(|_| make_texture(64 * 1024 * 1024)).collect();
        let first = Arc::clone(&textures[0]);

        for tex in &textures {
            cache.add(tex);
        }

        assert!(cache.len() < 40, "eviction occurred under memory pressure");
        assert!(cache.len() >= 31, "eviction only past the minimum count");
        assert!(
            first.cache_node().is_none(),
            "the oldest texture was evicted"
        );
    }

    #[test]
    fn vram_usage_modes_scale_budgets_monotonically() {
        use crate::graphics_config::VramUsageMode;
        let gpu = 8 * 1024 * 1024 * 1024u64;
        let cpu = 32 * 1024 * 1024 * 1024u64;

        let mut c = AutoDeleteCache::<MockRenderer>::new();
        c.initialize_with_mode(gpu, cpu, VramUsageMode::Conservative);
        let mut b = AutoDeleteCache::<MockRenderer>::new();
        b.initialize_with_mode(gpu, cpu, VramUsageMode::Balanced);
        let mut a = AutoDeleteCache::<MockRenderer>::new();
        a.initialize_with_mode(gpu, cpu, VramUsageMode::Aggressive);
        let mut h = AutoDeleteCache::<MockRenderer>::new();
        h.initialize_with_mode(gpu, cpu, VramUsageMode::HighEnd);

        assert!(c.max_cache_memory_usage < b.max_cache_memory_usage);
        assert!(b.max_cache_memory_usage < a.max_cache_memory_usage);
        assert!(a.max_cache_memory_usage <= h.max_cache_memory_usage);
        assert!(c.max_capacity < b.max_capacity);
        assert!(b.max_capacity < a.max_capacity);
        assert!(a.max_capacity < h.max_capacity);
    }

    #[test]
    fn evict_to_target_drains_multiple_entries_for_large_textures() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        // 30 textures of 64 MiB each -> 1920 MiB (< MIN_COUNT_FOR_DELETION=32).
        for _ in 0..30 {
            let tex = make_texture(64 * 1024 * 1024);
            cache.add(&tex);
        }
        assert_eq!(cache.len(), 30);
        let target = 1024 * 1024 * 1024u64;
        let evicted = cache.evict_to_target(target, 20);
        assert!(
            evicted.len() >= 14,
            "evict_to_target must reclaim multiple large entries"
        );
        assert!(
            cache.total_size() <= target,
            "cache drained down to target (got {} MiB)",
            cache.total_size() / (1024 * 1024)
        );
    }

    #[test]
    fn evict_to_target_idle_protects_recent_frames_and_evicts_stale() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        // 10 stale textures from frame 1 (64 MiB each) + 10 hot textures from frame 100.
        let mut stale = Vec::new();
        for _ in 0..10 {
            let tex = make_texture(64 * 1024 * 1024);
            tex.touch_used_frame(1);
            cache.add(&tex);
            stale.push(tex);
        }
        let mut hot = Vec::new();
        for _ in 0..10 {
            let tex = make_texture(64 * 1024 * 1024);
            tex.touch_used_frame(100);
            cache.add(&tex);
            hot.push(tex);
        }

        // At frame 102 with min_idle_frames = 60, only the 10 stale textures may
        // be evicted; all 10 hot textures must survive untouched.
        let evicted = cache.evict_to_target_idle(256 * 1024 * 1024, 32, 102, 60);
        assert_eq!(evicted.len(), 10, "expected all 10 stale textures evicted");
        assert!(
            stale.iter().all(|t| t.cache_node().is_none()),
            "every stale texture must be evicted"
        );
        assert!(
            hot.iter().all(|t| t.cache_node().is_some()),
            "recently used active-frame textures must never be evicted"
        );
    }
}
