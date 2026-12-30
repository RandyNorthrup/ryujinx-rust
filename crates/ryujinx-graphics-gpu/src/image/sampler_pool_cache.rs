// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sampler pool cache -- manages multiple sampler pools per channel.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.SamplerPoolCache`.

use std::sync::Arc;

use ryujinx_graphics_gal::Renderer;

use super::pool_cache::PoolCache;
use super::sampler_pool::SamplerPool;
use crate::gpu_context::GpuContext;
use crate::memory::physical_memory::PhysicalMemory;

/// Thin wrapper around [`PoolCache`] specialized for [`SamplerPool`].
pub struct SamplerPoolCache<R: Renderer + 'static> {
    inner: PoolCache<R, SamplerPool<R>>,
}

impl<R: Renderer + 'static> SamplerPoolCache<R> {
    /// Create a new sampler pool cache.
    pub const fn new(context: Arc<GpuContext<R>>) -> Self {
        Self {
            inner: PoolCache::new(context),
        }
    }

    /// Advance the internal timestamp.
    pub const fn tick(&mut self) {
        self.inner.tick();
    }

    /// Number of pools currently kept alive by the cache (see
    /// [`PoolCache::pool_count`]).
    #[must_use]
    pub fn pool_count(&self) -> usize {
        self.inner.pool_count()
    }

    /// Find or create a sampler pool for the given address.
    ///
    /// `physical_memory` is used when creating a new pool.
    /// `on_evict` is called when an old pool is evicted.
    pub fn find_or_create(
        &mut self,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
        on_evict: &mut dyn FnMut(&SamplerPool<R>),
    ) -> &mut SamplerPool<R> {
        self.inner.find_or_create(
            address,
            |ctx| SamplerPool::new(Arc::clone(ctx), physical_memory, address, maximum_id),
            on_evict,
        )
    }

    /// Returns `true` when the MRU sampler pool already matches `address` and
    /// requires no eviction.
    #[inline]
    #[must_use]
    pub fn is_mru_fast(&self, address: u64) -> bool {
        self.inner.is_mru_fast(address)
    }

    /// O(1) MRU-only borrow of the sampler pool at `address` when already MRU.
    #[inline]
    pub fn get_mru_if_address(&mut self, address: u64) -> Option<&mut SamplerPool<R>> {
        self.inner.get_mru_if_address(address)
    }

    /// Find or create a sampler pool for `address`, cloning `physical_memory`
    /// only on cache miss (zero atomic refcount traffic on hits).
    #[inline]
    pub fn find_or_create_ref(
        &mut self,
        physical_memory: &Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
        on_evict: &mut dyn FnMut(&SamplerPool<R>),
    ) -> &mut SamplerPool<R> {
        self.inner.find_or_create(
            address,
            |ctx| {
                SamplerPool::new(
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
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    fn make_ctx() -> Arc<GpuContext<MockRenderer>> {
        Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ))
    }

    #[test]
    fn sampler_pool_cache_creates_pool() {
        let ctx = make_ctx();
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x10000));
        let mut cache = SamplerPoolCache::new(ctx);
        let pool = cache.find_or_create(phys, 0x1000, 7, &mut |_| {});
        assert_eq!(pool.address(), 0x1000);
    }

    #[test]
    fn sampler_pool_cache_reuses_pool() {
        let ctx = make_ctx();
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x10000));
        let mut cache = SamplerPoolCache::new(ctx);
        cache.find_or_create(Arc::clone(&phys), 0x1000, 7, &mut |_| {});
        let pool = cache.find_or_create(phys, 0x1000, 7, &mut |_| {});
        assert_eq!(pool.address(), 0x1000);
    }
}
