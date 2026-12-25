// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sampler pool -- caches host samplers keyed by guest descriptor ID.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.SamplerPool`.

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use ryujinx_graphics_gal::Renderer;

use super::SamplerDescriptor;
use super::pool::{DESCRIPTOR_SIZE, Pool};
use super::pool_cache::IPool;
use super::sampler::Sampler;
use crate::gpu_context::GpuContext;
use crate::memory::physical_memory::PhysicalMemory;

fn sp_diag_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static SP_GET_SYNC_CNT: AtomicU64 = AtomicU64::new(0);
static SP_GET_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static SP_GET_CREATE_CNT: AtomicU64 = AtomicU64::new(0);
static SP_GET_CREATE_NS: AtomicU64 = AtomicU64::new(0);
static SP_GET_HIT_CNT: AtomicU64 = AtomicU64::new(0);

/// Emit `SamplerPool::get` diagnostic breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_sp_diag() {
    if !sp_diag_enabled() {
        return;
    }
    let sc = SP_GET_SYNC_CNT.swap(0, AtomicOrdering::Relaxed);
    let sn = SP_GET_SYNC_NS.swap(0, AtomicOrdering::Relaxed);
    let cc = SP_GET_CREATE_CNT.swap(0, AtomicOrdering::Relaxed);
    let cn = SP_GET_CREATE_NS.swap(0, AtomicOrdering::Relaxed);
    let hc = SP_GET_HIT_CNT.swap(0, AtomicOrdering::Relaxed);
    if sc + cc + hc > 0 {
        eprintln!(
            "[diag-sp] hit={hc} sync={sc}({:.1}ms) create={cc}({:.1}ms)",
            sn as f64 / 1e6,
            cn as f64 / 1e6,
        );
    }
}

/// Sampler pool -- maps descriptor IDs to host sampler objects.
pub struct SamplerPool<R: Renderer> {
    /// Underlying generic pool storage.
    pool: Pool<R, Sampler<R>, SamplerDescriptor>,
    /// Cached forced-anisotropy value for invalidation detection.
    forced_anisotropy: f32,
    /// Linked-list timestamp for the pool cache (`IPool` equivalent).
    pub cache_timestamp: u64,
}

impl<R: Renderer + 'static> SamplerPool<R> {
    /// Create a new sampler pool.
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
    ) -> Self {
        let forced_anisotropy = context.config().max_anisotropy;
        Self {
            pool: Pool::new(context, physical_memory, address, maximum_id),
            forced_anisotropy,
            cache_timestamp: 0,
        }
    }

    /// Underlying pool (for address/size queries).
    pub const fn pool(&self) -> &Pool<R, Sampler<R>, SamplerDescriptor> {
        &self.pool
    }

    /// Pool base address.
    pub const fn address(&self) -> u64 {
        self.pool.address()
    }

    /// Get the sampler for `id`, creating it if needed.
    ///
    /// Synchronizes with guest memory on first access per frame.
    pub fn get(&mut self, id: i32) -> Option<&Sampler<R>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }

        let diag = sp_diag_enabled();
        let ctx_seq = self.pool.context().sequence_number();

        if self.pool.sequence_number() != ctx_seq {
            let t0 = diag.then(std::time::Instant::now);
            let current_aniso = self.pool.context().config().max_anisotropy;
            if (self.forced_anisotropy - current_aniso).abs() > f32::EPSILON {
                self.forced_anisotropy = current_aniso;

                // Anisotropy changed -- invalidate all cached samplers.
                for item in self.pool.items_mut().iter_mut() {
                    if let Some(s) = item {
                        s.dispose();
                    }
                    *item = None;
                }

                self.pool.update_modified_sequence();
            }

            self.pool.set_sequence_number(ctx_seq);

            self.pool
                .synchronize_memory_checked(&Self::invalidate_range_impl);
            if let Some(t0) = t0 {
                SP_GET_SYNC_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                SP_GET_SYNC_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
            }
        }

        self.get_synced_inner(id, diag)
    }

    /// Pre-synced variant of [`Self::get`] for callers that already called
    /// [`Self::check_modified`] during the current draw/dispatch commit.
    #[inline]
    pub fn get_synced(&mut self, id: i32) -> Option<&Sampler<R>> {
        if !self.pool.is_valid_id(id) {
            return None;
        }
        self.get_synced_inner(id, sp_diag_enabled())
    }

    #[inline]
    fn get_synced_inner(&mut self, id: i32, diag: bool) -> Option<&Sampler<R>> {
        let idx = id as usize;

        if self.pool.items()[idx].is_none() {
            let t0 = diag.then(std::time::Instant::now);
            let descriptor = self.pool.get_descriptor(id);
            let sampler = Sampler::new(self.pool.context(), &descriptor);
            self.pool.items_mut()[idx] = Some(sampler);
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            if let Some(t0) = t0 {
                let n = SP_GET_CREATE_CNT.fetch_add(1, AtomicOrdering::Relaxed);
                SP_GET_CREATE_NS.fetch_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    AtomicOrdering::Relaxed,
                );
                if n < 8 {
                    eprintln!(
                        "[diag-sp-new] #{n} id={id} w=[{:#x},{:#x},{:#x},{:#x}] border=({:x},{:x},{:x},{:x}) u={:?} v={:?} p={:?}",
                        descriptor.word0,
                        descriptor.word1,
                        descriptor.word2,
                        descriptor.word3,
                        descriptor.border_color_r.to_bits(),
                        descriptor.border_color_g.to_bits(),
                        descriptor.border_color_b.to_bits(),
                        descriptor.border_color_a.to_bits(),
                        descriptor.unpack_address_u(),
                        descriptor.unpack_address_v(),
                        descriptor.unpack_address_p(),
                    );
                }
            }
        } else if diag {
            SP_GET_HIT_CNT.fetch_add(1, AtomicOrdering::Relaxed);
        }

        self.pool.items()[idx].as_ref()
    }

    /// Check if the pool was modified, returning the modified sequence number.
    ///
    /// Synchronizes with guest memory on first access per frame.
    pub fn check_modified(&mut self) -> i32 {
        let ctx_seq = self.pool.context().sequence_number();

        if self.pool.sequence_number() != ctx_seq {
            self.pool.set_sequence_number(ctx_seq);

            let current_aniso = self.pool.context().config().max_anisotropy;
            if (self.forced_anisotropy - current_aniso).abs() > f32::EPSILON {
                self.forced_anisotropy = current_aniso;

                for item in self.pool.items_mut().iter_mut() {
                    if let Some(s) = item {
                        s.dispose();
                    }
                    *item = None;
                }

                self.pool.update_modified_sequence();
            }

            self.pool
                .synchronize_memory_checked(&Self::invalidate_range_impl);
        }

        self.pool.modified_sequence_number()
    }

    /// Whether `seq_number` is stale (pool was modified since last check).
    pub fn was_modified(&self, seq_number: &mut i32) -> bool {
        self.pool.was_modified(seq_number)
    }

    /// Invalidation callback for `synchronize_memory_checked`. Returns `true`
    /// only when at least one cached sampler descriptor actually changed.
    fn invalidate_range_impl(
        pool: &mut Pool<R, Sampler<R>, SamplerDescriptor>,
        address: u64,
        size: u64,
    ) -> bool {
        let pool_address = pool.address();
        let end_address = address + size;
        let mut addr = address;
        let mut any_changed = false;

        while addr < end_address {
            let id = ((addr - pool_address) / DESCRIPTOR_SIZE) as usize;

            if pool.items().get(id).is_some_and(Option::is_some) {
                let descriptor = pool.get_descriptor(id as i32);

                if descriptor == pool.descriptor_cache()[id] {
                    addr += DESCRIPTOR_SIZE;
                    continue;
                }

                if let Some(s) = pool.items_mut()[id].as_mut() {
                    s.dispose();
                }
                pool.items_mut()[id] = None;
                any_changed = true;
            }

            addr += DESCRIPTOR_SIZE;
        }
        any_changed
    }

    /// Dispose all samplers.
    pub fn dispose(&mut self) {
        self.pool.dispose(&|s: &mut Sampler<R>| {
            s.dispose();
        });
    }
}

impl<R: Renderer + 'static> IPool for SamplerPool<R> {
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
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    fn make_sampler_pool(count: i32) -> SamplerPool<MockRenderer> {
        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x10000));
        SamplerPool::new(ctx, phys, 0x1000, count - 1)
    }

    #[test]
    fn sampler_pool_address() {
        let pool = make_sampler_pool(8);
        assert_eq!(pool.address(), 0x1000);
    }

    #[test]
    fn sampler_pool_check_modified_returns_zero_initially() {
        let mut pool = make_sampler_pool(4);
        let msn = pool.check_modified();
        assert_eq!(msn, 0);
    }

    #[test]
    fn sampler_pool_was_modified_no_change() {
        let pool = make_sampler_pool(4);
        let mut cached = 0;
        assert!(!pool.was_modified(&mut cached));
    }

    #[test]
    fn sampler_pool_dispose() {
        let mut pool = make_sampler_pool(4);
        pool.dispose();
        // After dispose, all items should be None.
        assert!(pool.pool.items().iter().all(std::option::Option::is_none));
    }
}
