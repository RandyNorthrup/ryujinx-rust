// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture pool cache -- manages multiple texture pools per channel.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TexturePoolCache`.

use std::sync::Arc;

use ryujinx_graphics_gal::Renderer;

use super::pool_cache::PoolCache;
use super::texture_pool::TexturePool;
use crate::gpu_context::GpuContext;
use crate::memory::physical_memory::PhysicalMemory;

/// Thin wrapper around [`PoolCache`] specialized for [`TexturePool`].
pub struct TexturePoolCache<R: Renderer + 'static> {
    inner: PoolCache<R, TexturePool<R>>,
}

impl<R: Renderer + 'static> TexturePoolCache<R> {
    /// Create a new texture pool cache.
    pub const fn new(context: Arc<GpuContext<R>>) -> Self {
        Self {
            inner: PoolCache::new(context),
        }
    }

    /// Advance the internal timestamp (called once per use cycle).
    pub const fn tick(&mut self) {
        self.inner.tick();
    }

    /// Number of pools currently kept alive by the cache (see
    /// [`PoolCache::pool_count`]).
    #[must_use]
    pub fn pool_count(&self) -> usize {
        self.inner.pool_count()
    }

    /// Find or create the texture pool based at `address`. `physical_memory` is
    /// used when a new pool is created; `on_evict` is called for any pool the
    /// cache evicts to make room.
    pub fn find_or_create(
        &mut self,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
        on_evict: &mut dyn FnMut(&TexturePool<R>),
    ) -> &mut TexturePool<R> {
        self.inner.find_or_create(
            address,
            |ctx| TexturePool::new(Arc::clone(ctx), physical_memory, address, maximum_id),
            on_evict,
        )
    }

    /// Returns `true` when the MRU texture pool already matches `address` and
    /// requires no eviction.
    #[inline]
    #[must_use]
    pub fn is_mru_fast(&self, address: u64) -> bool {
        self.inner.is_mru_fast(address)
    }

    /// O(1) MRU-only borrow of the texture pool at `address` when already MRU.
    #[inline]
    pub fn get_mru_if_address(&mut self, address: u64) -> Option<&mut TexturePool<R>> {
        self.inner.get_mru_if_address(address)
    }

    /// Find or create the texture pool based at `address`, cloning
    /// `physical_memory` only on cache miss (zero atomic refcount traffic on hits).
    #[inline]
    pub fn find_or_create_ref(
        &mut self,
        physical_memory: &Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
        on_evict: &mut dyn FnMut(&TexturePool<R>),
    ) -> &mut TexturePool<R> {
        self.inner.find_or_create(
            address,
            |ctx| {
                TexturePool::new(
                    Arc::clone(ctx),
                    Arc::clone(physical_memory),
                    address,
                    maximum_id,
                )
            },
            on_evict,
        )
    }

    /// Dispose all pools.
    pub fn dispose(&mut self) {
        self.inner.dispose();
    }
}

#[cfg(test)]
mod tests {
    use super::TexturePoolCache;
    use crate::gpu_context::tests::make_test_gpu_context;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use std::sync::Arc;

    #[test]
    fn texture_pool_cache_creates_and_reuses_pool() {
        let ctx = Arc::new(make_test_gpu_context());
        let phys = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TexturePoolCache::new(ctx);

        let addr = cache
            .find_or_create(Arc::clone(&phys), 0x1000, 7, &mut |_| {})
            .address();
        assert_eq!(addr, 0x1000);

        // The same address reuses the existing pool.
        let addr = cache.find_or_create(phys, 0x1000, 7, &mut |_| {}).address();
        assert_eq!(addr, 0x1000);
    }
}
