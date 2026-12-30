// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pool cache -- keeps multiple resource pools, returns the current one by address.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.PoolCache<T>`.

use std::sync::Arc;

use ryujinx_graphics_gal::Renderer;

use crate::gpu_context::GpuContext;

/// Maximum number of pools kept alive in the cache.
const MAX_CAPACITY: usize = 2;
/// Minimum age (in ticks) before a pool can be evicted.
const MIN_DELTA_FOR_REMOVAL: u64 = 20000;

/// Trait for pool types managed by [`PoolCache`].
///
/// Corresponds to C# `IPool<T>`.
pub trait IPool {
    /// Start address in guest memory.
    fn address(&self) -> u64;
    /// Cache timestamp (last use tick).
    fn cache_timestamp(&self) -> u64;
    /// Set cache timestamp.
    fn set_cache_timestamp(&mut self, ts: u64);
    /// Dispose the pool and its resources.
    fn dispose(&mut self);
    /// Release entries that were invalidated from outside the pool.
    fn release_invalidated(&mut self) {}
}

/// Pool cache. Keeps up to `MAX_CAPACITY` pools keyed by guest address.
/// Older entries are evicted when the cache is full.
pub struct PoolCache<R: Renderer, T: IPool> {
    context: Arc<GpuContext<R>>,
    pools: Vec<T>,
    current_timestamp: u64,
    /// Last `global_texture_invalidate_gen()` at which inactive cached pools
    /// drained invalidated entries, so steady-state MRU hits skip scanning
    /// inactive pools when no texture has been invalidated.
    last_release_inv_gen: u64,
}

impl<R: Renderer + 'static, T: IPool> PoolCache<R, T> {
    /// Create a new pool cache.
    pub const fn new(context: Arc<GpuContext<R>>) -> Self {
        Self {
            context,
            pools: Vec::new(),
            current_timestamp: 0,
            last_release_inv_gen: u64::MAX,
        }
    }

    /// Advance the internal timestamp.
    pub const fn tick(&mut self) {
        self.current_timestamp += 1;
    }

    /// GPU context.
    #[must_use]
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Number of pools currently kept alive by the cache. Rust-side
    /// diagnostic/test accessor (the C# `LinkedList` count is internal).
    #[must_use]
    pub fn pool_count(&self) -> usize {
        self.pools.len()
    }

    /// Returns `true` when the most-recently-used pool already matches
    /// `address` and no aged pool requires eviction.
    #[inline]
    #[must_use]
    pub fn is_mru_fast(&self, address: u64) -> bool {
        let len = self.pools.len();
        len > 0
            && self.pools[len - 1].address() == address
            && (len <= MAX_CAPACITY
                || self.current_timestamp - self.pools[0].cache_timestamp() < MIN_DELTA_FOR_REMOVAL)
    }

    /// O(1) MRU-only lookup returning `Some(&mut T)` when the most-recently-used
    /// pool already matches `address` and no eviction is pending (zero closures,
    /// zero `dyn FnMut` dispatch).
    #[inline]
    pub fn get_mru_if_address(&mut self, address: u64) -> Option<&mut T> {
        if self.is_mru_fast(address) {
            let len = self.pools.len();
            let last = len - 1;
            if self.pools[last].cache_timestamp() != self.current_timestamp {
                self.pools[last].set_cache_timestamp(self.current_timestamp);
                if len > 1 {
                    let inv_gen = super::texture::global_texture_invalidate_gen();
                    if self.last_release_inv_gen != inv_gen {
                        self.last_release_inv_gen = inv_gen;
                        for pool in &mut self.pools[..last] {
                            pool.release_invalidated();
                        }
                    }
                }
            }
            return Some(&mut self.pools[last]);
        }
        None
    }

    /// Find a pool by address, or create one via `create_pool`.
    ///
    /// `on_evict` is called when an old pool is evicted from the cache
    /// (corresponds to `bindingsArrayCache.RemoveAllWithPool`).
    #[inline]
    pub fn find_or_create(
        &mut self,
        address: u64,
        create_pool: impl FnOnce(&Arc<GpuContext<R>>) -> T,
        on_evict: &mut dyn FnMut(&T),
    ) -> &mut T {
        // O(1) MRU fast path: skip scanning, timestamp writes, and inactive
        // pool invalidation sweeps when the active pool is already MRU and no
        // aged pool needs eviction.
        if self.is_mru_fast(address) {
            return self
                .get_mru_if_address(address)
                .expect("is_mru_fast guarantees MRU entry");
        }

        self.find_or_create_cold(address, create_pool, on_evict)
    }

    #[cold]
    #[inline(never)]
    fn find_or_create_cold(
        &mut self,
        address: u64,
        create_pool: impl FnOnce(&Arc<GpuContext<R>>) -> T,
        on_evict: &mut dyn FnMut(&T),
    ) -> &mut T {
        // Evict oldest entries if over capacity.
        // Oldest = index 0 (front of Vec acts like front of LinkedList).
        while self.pools.len() > MAX_CAPACITY {
            if self.current_timestamp - self.pools[0].cache_timestamp() < MIN_DELTA_FOR_REMOVAL {
                break;
            }
            let mut oldest = self.pools.remove(0);
            on_evict(&oldest);
            oldest.dispose();
        }

        // A pool drops invalidated entries when it is used, which may never happen
        // again for the ones that are only cached.
        self.last_release_inv_gen = super::texture::global_texture_invalidate_gen();
        for pool in &mut self.pools {
            if pool.address() != address {
                pool.release_invalidated();
            }
        }

        // Search existing pools for matching address.
        if let Some(idx) = self.pools.iter().position(|p| p.address() == address) {
            self.pools[idx].set_cache_timestamp(self.current_timestamp);
            // Move to back (most-recently-used).
            let last = self.pools.len() - 1;
            if idx != last {
                if idx + 1 == last {
                    self.pools.swap(idx, last);
                } else {
                    let pool = self.pools.remove(idx);
                    self.pools.push(pool);
                }
            }
            return self.pools.last_mut().unwrap();
        }

        // Not found -- create new pool.
        let mut pool = create_pool(&self.context);
        pool.set_cache_timestamp(self.current_timestamp);
        self.pools.push(pool);
        self.pools.last_mut().unwrap()
    }

    /// Dispose all pools.
    pub fn dispose(&mut self) {
        for pool in &mut self.pools {
            pool.dispose();
        }
        self.pools.clear();
        self.last_release_inv_gen = u64::MAX;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    struct FakePool {
        addr: u64,
        ts: u64,
        disposed: bool,
    }

    /// Counts how often it was asked to release invalidated entries.
    struct CountingPool(u64, usize);

    impl IPool for CountingPool {
        fn address(&self) -> u64 {
            self.0
        }
        fn cache_timestamp(&self) -> u64 {
            0
        }
        fn set_cache_timestamp(&mut self, _ts: u64) {}
        fn dispose(&mut self) {}
        fn release_invalidated(&mut self) {
            self.1 += 1;
        }
    }

    impl IPool for FakePool {
        fn address(&self) -> u64 {
            self.addr
        }
        fn cache_timestamp(&self) -> u64 {
            self.ts
        }
        fn set_cache_timestamp(&mut self, ts: u64) {
            self.ts = ts;
        }
        fn dispose(&mut self) {
            self.disposed = true;
        }
    }

    fn make_ctx() -> Arc<GpuContext<MockRenderer>> {
        Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ))
    }

    #[test]
    fn find_or_create_creates_pool() {
        let ctx = make_ctx();
        let mut cache: PoolCache<MockRenderer, FakePool> = PoolCache::new(ctx);
        let pool = cache.find_or_create(
            0x1000,
            |_ctx| FakePool {
                addr: 0x1000,
                ts: 0,
                disposed: false,
            },
            &mut |_| {},
        );
        assert_eq!(pool.address(), 0x1000);
    }

    #[test]
    fn find_or_create_returns_existing() {
        let ctx = make_ctx();
        let mut cache: PoolCache<MockRenderer, FakePool> = PoolCache::new(ctx);
        cache.find_or_create(
            0x1000,
            |_ctx| FakePool {
                addr: 0x1000,
                ts: 0,
                disposed: false,
            },
            &mut |_| {},
        );
        // Second call should find existing, not create.
        let pool = cache.find_or_create(0x1000, |_ctx| panic!("should not create"), &mut |_| {});
        assert_eq!(pool.address(), 0x1000);
    }

    #[test]
    fn tick_advances_timestamp() {
        let ctx = make_ctx();
        let mut cache: PoolCache<MockRenderer, FakePool> = PoolCache::new(ctx);
        cache.tick();
        cache.tick();
        // Timestamp is internal; verify by creating a pool and checking it gets the current ts.
        let pool = cache.find_or_create(
            0x2000,
            |_ctx| FakePool {
                addr: 0x2000,
                ts: 0,
                disposed: false,
            },
            &mut |_| {},
        );
        assert_eq!(pool.cache_timestamp(), 2);
    }

    /// The C# eviction rule: pools are only removed while the cache holds
    /// more than `MAX_CAPACITY` entries *and* the least-recently-used entry
    /// is at least `MIN_DELTA_FOR_REMOVAL` ticks old; a `FindOrCreate` hit
    /// moves the pool to the most-recently-used position first.
    #[test]
    fn eviction_removes_the_least_recently_used_pool_once_aged() {
        let ctx = make_ctx();
        let mut cache: PoolCache<MockRenderer, FakePool> = PoolCache::new(ctx);
        let make = |addr: u64| {
            move |_ctx: &Arc<GpuContext<MockRenderer>>| FakePool {
                addr,
                ts: 0,
                disposed: false,
            }
        };

        // Three distinct addresses: over capacity (2), but too young to evict.
        cache.find_or_create(0x1000, make(0x1000), &mut |_| {});
        cache.find_or_create(0x2000, make(0x2000), &mut |_| {});
        cache.find_or_create(0x3000, make(0x3000), &mut |_| {});
        assert_eq!(
            cache.pool_count(),
            3,
            "no eviction before MIN_DELTA_FOR_REMOVAL"
        );

        // Touch 0x1000: it becomes most-recently-used, leaving 0x2000 oldest.
        cache.find_or_create(0x1000, |_| panic!("0x1000 is cached"), &mut |_| {});

        for _ in 0..MIN_DELTA_FOR_REMOVAL {
            cache.tick();
        }

        // The next lookup evicts the aged LRU entry (0x2000) before resolving.
        let mut evicted = Vec::new();
        cache.find_or_create(0x4000, make(0x4000), &mut |pool| {
            evicted.push(pool.address());
        });
        assert_eq!(
            evicted,
            vec![0x2000],
            "the least-recently-used pool is evicted"
        );
        assert_eq!(
            cache.pool_count(),
            3,
            "back at capacity + 1 after the insert"
        );

        // The touched pool survived.
        cache.find_or_create(
            0x1000,
            |_| panic!("0x1000 must survive eviction"),
            &mut |_| {},
        );
    }

    #[test]
    fn unused_pools_release_invalidated_entries() {
        let mut cache: PoolCache<MockRenderer, CountingPool> = PoolCache::new(make_ctx());
        cache.find_or_create(0x1000, |_| CountingPool(0x1000, 0), &mut |_| {});
        let current = cache.find_or_create(0x2000, |_| CountingPool(0x2000, 0), &mut |_| {});
        assert_eq!(current.1, 0, "the pool in use does so by itself");
        let old = cache.find_or_create(0x1000, |_| panic!("0x1000 is cached"), &mut |_| {});
        assert_eq!(old.1, 1);
    }

    #[test]
    fn dispose_clears_all() {
        let ctx = make_ctx();
        let mut cache: PoolCache<MockRenderer, FakePool> = PoolCache::new(ctx);
        cache.find_or_create(
            0x1000,
            |_ctx| FakePool {
                addr: 0x1000,
                ts: 0,
                disposed: false,
            },
            &mut |_| {},
        );
        cache.dispose();
        // After dispose, creating same address makes new pool.
        let created = std::cell::Cell::new(false);
        cache.find_or_create(
            0x1000,
            |_ctx| {
                created.set(true);
                FakePool {
                    addr: 0x1000,
                    ts: 0,
                    disposed: false,
                }
            },
            &mut |_| {},
        );
        assert!(created.get());
    }

    #[test]
    fn mru_fast_path_skips_redundant_timestamp_writes_and_invalidated_sweeps() {
        struct TrackingPool {
            addr: u64,
            ts: u64,
            ts_writes: usize,
            release_calls: usize,
        }

        impl IPool for TrackingPool {
            fn address(&self) -> u64 {
                self.addr
            }
            fn cache_timestamp(&self) -> u64 {
                self.ts
            }
            fn set_cache_timestamp(&mut self, ts: u64) {
                self.ts = ts;
                self.ts_writes += 1;
            }
            fn dispose(&mut self) {}
            fn release_invalidated(&mut self) {
                self.release_calls += 1;
            }
        }

        let mut cache: PoolCache<MockRenderer, TrackingPool> = PoolCache::new(make_ctx());
        cache.tick();
        let make = |addr: u64| {
            move |_ctx: &Arc<GpuContext<MockRenderer>>| TrackingPool {
                addr,
                ts: 0,
                ts_writes: 0,
                release_calls: 0,
            }
        };

        // Create pool A at tick 1 -> 1 timestamp write.
        let a = cache.find_or_create(0x1000, make(0x1000), &mut |_| {});
        assert_eq!(a.ts, 1);
        assert_eq!(a.ts_writes, 1);

        // Repeat lookup on the SAME tick -> MRU fast path skips timestamp write.
        let a = cache.find_or_create(0x1000, |_| panic!("must hit MRU"), &mut |_| {});
        assert_eq!(a.ts_writes, 1, "unchanged tick must not rewrite timestamp");

        // Advance tick -> MRU fast path updates timestamp once without scanning.
        cache.tick();
        let a = cache.find_or_create(0x1000, |_| panic!("must hit MRU"), &mut |_| {});
        assert_eq!(a.ts, 2);
        assert_eq!(a.ts_writes, 2);

        // Add pool B at tick 2 -> pool A releases invalidated once during B's insert.
        let b = cache.find_or_create(0x2000, make(0x2000), &mut |_| {});
        assert_eq!(b.ts, 2);
        assert_eq!(b.ts_writes, 1);

        // Repeated MRU hits on B across ticks without global invalidation skip
        // sweeping inactive pool A.
        cache.tick();
        let b = cache.find_or_create(0x2000, |_| panic!("must hit MRU B"), &mut |_| {});
        assert_eq!(b.ts, 3);
        assert_eq!(b.ts_writes, 2);
        let b = cache.find_or_create(0x2000, |_| panic!("must hit MRU B"), &mut |_| {});
        assert_eq!(b.ts_writes, 2);

        // Switching back to A verifies A was NOT redundantly swept on B's MRU hits.
        let a = cache.find_or_create(0x1000, |_| panic!("A is cached"), &mut |_| {});
        assert_eq!(
            a.release_calls, 1,
            "only the initial non-MRU switch swept A"
        );

        // When global_texture_invalidate_gen bumps, the next ticked MRU hit on A
        // DOES sweep inactive pool B so stale VRAM references are still released.
        super::super::texture::bump_global_texture_invalidate_gen();
        cache.tick();
        let _ = cache.find_or_create(0x1000, |_| panic!("must hit MRU A"), &mut |_| {});
        let b = cache.find_or_create(0x2000, |_| panic!("B is cached"), &mut |_| {});
        assert_eq!(
            b.release_calls, 2,
            "B swept once on switch to A and once after invalidate_gen bump"
        );
    }
}
