// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sampler pool -- caches host samplers keyed by guest descriptor ID.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.SamplerPool`.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use ryujinx_graphics_gal::Renderer;

use super::SamplerDescriptor;
use super::pool::{DESCRIPTOR_SIZE, Pool, SlotDeltas};
use super::pool_cache::IPool;
use super::sampler::Sampler;
use super::texture_pool::BackingPageCache;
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

/// Identity of one sampler created by a [`SamplerPool`].
///
/// Never reused within the process, so that it also tells apart samplers of
/// different pools and those that replaced each other in the same slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerStamp(NonZeroU64);

impl SamplerStamp {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        // Wrapping around would take centuries.
        Self(NonZeroU64::new(NEXT.fetch_add(1, AtomicOrdering::Relaxed)).unwrap_or(NonZeroU64::MIN))
    }
}

/// Number of 32-byte sampler descriptors in one 4 KiB pool page.
const SAMPLER_PAGE_SLOTS: usize = 4096 / DESCRIPTOR_SIZE as usize;
/// Number of 64-bit words in one 4 KiB pool page.
const SAMPLER_PAGE_WORDS: usize = 4096 / 8;

#[inline]
fn sampler_descriptor_words(desc: &SamplerDescriptor) -> [u64; 4] {
    [
        u64::from(desc.word0) | (u64::from(desc.word1) << 32),
        u64::from(desc.word2) | (u64::from(desc.word3) << 32),
        u64::from(desc.border_color_r.to_bits()) | (u64::from(desc.border_color_g.to_bits()) << 32),
        u64::from(desc.border_color_b.to_bits()) | (u64::from(desc.border_color_a.to_bits()) << 32),
    ]
}

#[inline]
fn sampler_descriptor_from_words(words: &[u64; 4]) -> SamplerDescriptor {
    SamplerDescriptor {
        word0: words[0] as u32,
        word1: (words[0] >> 32) as u32,
        word2: words[1] as u32,
        word3: (words[1] >> 32) as u32,
        border_color_r: f32::from_bits(words[2] as u32),
        border_color_g: f32::from_bits((words[2] >> 32) as u32),
        border_color_b: f32::from_bits(words[3] as u32),
        border_color_a: f32::from_bits((words[3] >> 32) as u32),
    }
}

#[inline]
fn sampler_words_from_bytes(bytes: &[u8]) -> [u64; 4] {
    [
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]),
    ]
}

fn alloc_sampler_shadow_page() -> Box<[u64; SAMPLER_PAGE_WORDS]> {
    let vec = vec![0u64; SAMPLER_PAGE_WORDS];
    match vec.into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("shadow page length matches SAMPLER_PAGE_WORDS"),
    }
}

/// 4-way unrolled whole-page comparison of a 4 KiB volatile sampler page in
/// linear backing memory against `shadow`, updating only changed 32-byte slots
/// in `shadow` and recording their within-page slot indices in `changed_slots`.
fn diff_volatile_sampler_page_backing(
    guest: &[AtomicU64; SAMPLER_PAGE_WORDS],
    shadow: &mut [u64; SAMPLER_PAGE_WORDS],
    changed_slots: &mut [u8; SAMPLER_PAGE_SLOTS],
) -> usize {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (g, s) in guest.chunks_exact(4).zip(shadow.chunks_exact(4)) {
        d0 |= u64::from_le(g[0].load(AtomicOrdering::Relaxed)) ^ s[0];
        d1 |= u64::from_le(g[1].load(AtomicOrdering::Relaxed)) ^ s[1];
        d2 |= u64::from_le(g[2].load(AtomicOrdering::Relaxed)) ^ s[2];
        d3 |= u64::from_le(g[3].load(AtomicOrdering::Relaxed)) ^ s[3];
    }
    if (d0 | d1 | d2 | d3) == 0 {
        return 0;
    }

    let mut changed_count = 0usize;
    for (slot, (dst, src)) in shadow
        .chunks_exact_mut(4)
        .zip(guest.chunks_exact(4))
        .enumerate()
    {
        let w0 = u64::from_le(src[0].load(AtomicOrdering::Relaxed));
        let w1 = u64::from_le(src[1].load(AtomicOrdering::Relaxed));
        let w2 = u64::from_le(src[2].load(AtomicOrdering::Relaxed));
        let w3 = u64::from_le(src[3].load(AtomicOrdering::Relaxed));
        if ((dst[0] ^ w0) | (dst[1] ^ w1) | (dst[2] ^ w2) | (dst[3] ^ w3)) != 0 {
            dst[0] = w0;
            dst[1] = w1;
            dst[2] = w2;
            dst[3] = w3;
            changed_slots[changed_count] = slot as u8;
            changed_count += 1;
        }
    }
    changed_count
}

/// Non-backing fallback comparison of a 4 KiB volatile sampler page byte copy
/// against `shadow`, updating only changed 32-byte slots in `shadow`.
fn diff_volatile_sampler_page_bytes(
    bytes: &[u8; 4096],
    shadow: &mut [u64; SAMPLER_PAGE_WORDS],
    changed_slots: &mut [u8; SAMPLER_PAGE_SLOTS],
) -> usize {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (src, s) in bytes
        .chunks_exact(DESCRIPTOR_SIZE as usize)
        .zip(shadow.chunks_exact(4))
    {
        let w = sampler_words_from_bytes(src);
        d0 |= w[0] ^ s[0];
        d1 |= w[1] ^ s[1];
        d2 |= w[2] ^ s[2];
        d3 |= w[3] ^ s[3];
    }
    if (d0 | d1 | d2 | d3) == 0 {
        return 0;
    }

    let mut changed_count = 0usize;
    for (slot, (dst, src)) in shadow
        .chunks_exact_mut(4)
        .zip(bytes.chunks_exact(DESCRIPTOR_SIZE as usize))
        .enumerate()
    {
        let w = sampler_words_from_bytes(src);
        if ((dst[0] ^ w[0]) | (dst[1] ^ w[1]) | (dst[2] ^ w[2]) | (dst[3] ^ w[3])) != 0 {
            dst.copy_from_slice(&w);
            changed_slots[changed_count] = slot as u8;
            changed_count += 1;
        }
    }
    changed_count
}

/// Sampler pool -- maps descriptor IDs to host sampler objects.
pub struct SamplerPool<R: Renderer> {
    /// Underlying generic pool storage.
    pool: Pool<R, Sampler<R>, SamplerDescriptor>,
    /// Identity of the sampler in each slot. Outdated for empty slots.
    stamps: Vec<Option<SamplerStamp>>,
    /// Cached forced-anisotropy value for invalidation detection.
    forced_anisotropy: f32,
    /// Slots whose sampler was replaced, for sampler arrays that are bound
    /// directly from the pool.
    direct_deltas: SlotDeltas,
    /// Reused by [`Self::synchronize`] for the slots that changed.
    sync_changed: Vec<i32>,
    /// Lazily allocated 4 KiB shadow pages for volatile sampler pool pages,
    /// enabling single-pass bulk whole-page comparison instead of up to 128
    /// per-slot `get_descriptor` virtual calls per submission.
    volatile_shadows: Vec<Option<Box<[u64; SAMPLER_PAGE_WORDS]>>>,
    /// `cpu_remap_generation()`-stamped per-4 KiB-page host backing pointer
    /// cache avoiding repeated `with_backing_slice` page-table translations on
    /// volatile sampler sweeps.
    backing_pages: BackingPageCache,
    /// Reusable 4 KiB scratch buffer for non-backing `read_bytes` shadow diffs.
    sync_page_buf: Vec<u8>,
    /// Test-only counter of unchanged volatile sweeps handled in-place by
    /// [`Self::try_fast_sync_volatile_in_place`].
    #[cfg(test)]
    fast_vol_unchanged_hits: u64,
    /// Test-only counter of changed volatile sweeps handled in-place by
    /// [`Self::try_fast_sync_volatile_in_place`] without `synchronize_slow`.
    #[cfg(test)]
    fast_vol_changed_hits: u64,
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
        let pool = Pool::new(context, physical_memory, address, maximum_id);
        let stamps = vec![None; pool.items().len()];
        let full_pages = pool.items().len() / SAMPLER_PAGE_SLOTS;
        let direct_deltas = SlotDeltas::new(pool.modified_sequence_number());
        Self {
            pool,
            stamps,
            forced_anisotropy,
            direct_deltas,
            sync_changed: Vec::new(),
            volatile_shadows: (0..full_pages).map(|_| None).collect(),
            backing_pages: BackingPageCache::new(full_pages, address),
            sync_page_buf: Vec::new(),
            #[cfg(test)]
            fast_vol_unchanged_hits: 0,
            #[cfg(test)]
            fast_vol_changed_hits: 0,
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

    /// Unique monotonic generation for this sampler pool instance.
    #[inline]
    #[must_use]
    pub const fn pool_gen(&self) -> u64 {
        self.pool.pool_gen()
    }

    /// Relaxed dirty check on the underlying tracking handle.
    #[inline]
    #[must_use]
    pub fn is_dirty_relaxed(&self) -> bool {
        self.pool.is_dirty_relaxed()
    }

    /// Whether volatile pages in this sampler pool need re-checking for
    /// `volatile_gen`.
    #[inline]
    #[must_use]
    pub fn needs_volatile_sync(&self, volatile_gen: u64) -> bool {
        self.pool.needs_volatile_sync(volatile_gen)
    }

    /// Current sequence number synchronized by this pool.
    #[inline]
    #[must_use]
    pub fn sequence_number(&self) -> i32 {
        self.pool.sequence_number()
    }

    /// Current modified sequence number of this pool.
    #[inline]
    #[must_use]
    pub fn modified_sequence_number(&self) -> i32 {
        self.pool.modified_sequence_number()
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
        let volatile_gen = self.pool.context().guest_pool_barrier_gen();

        if self.pool.sequence_number() != ctx_seq || self.pool.needs_volatile_sync(volatile_gen) {
            let t0 = diag.then(std::time::Instant::now);
            self.synchronize(ctx_seq, volatile_gen);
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

    /// Like [`Self::get_synced`], together with the identity of the sampler to
    /// pass to [`Self::is_slot_unchanged_synced`] later on.
    #[inline]
    pub fn get_synced_with_stamp(&mut self, id: i32) -> Option<(&Sampler<R>, SamplerStamp)> {
        self.get_synced(id)?;
        let stamp = self.stamps[id as usize]?;
        self.get_cached(id).map(|sampler| (sampler, stamp))
    }

    /// The sampler in slot `id` if there is one, without creating it.
    #[inline]
    #[must_use]
    pub fn get_cached(&self, id: i32) -> Option<&Sampler<R>> {
        self.pool.get_cached_item(id)
    }

    /// Whether slot `id` still holds the sampler that `expected` was returned
    /// for, or still has none for `None`. Lets single texture bindings survive
    /// writes to unrelated samplers of the pool.
    ///
    /// For callers that already called [`Self::check_modified`] during the
    /// current draw/dispatch commit. That removes samplers whose descriptor
    /// changed, while a descriptor that was rewritten as it was keeps its own.
    #[inline]
    #[must_use]
    pub fn is_slot_unchanged_synced(&self, id: i32, expected: Option<SamplerStamp>) -> bool {
        if !self.pool.is_valid_id(id) {
            return expected.is_none();
        }
        let idx = id as usize;
        expected.is_some() && self.stamps[idx] == expected && self.pool.items()[idx].is_some()
    }

    #[inline]
    fn get_synced_inner(&mut self, id: i32, diag: bool) -> Option<&Sampler<R>> {
        let idx = id as usize;

        if self.pool.items()[idx].is_none() {
            let t0 = diag.then(std::time::Instant::now);
            let descriptor = self.pool.get_descriptor(id);
            let sampler = Sampler::new(self.pool.context(), &descriptor);
            self.pool.items_mut()[idx] = Some(sampler);
            self.stamps[idx] = Some(SamplerStamp::next());
            self.pool.descriptor_cache_mut()[idx] = descriptor;
            if let Some(shadow) = self
                .volatile_shadows
                .get_mut(idx >> 7)
                .and_then(Option::as_deref_mut)
            {
                let base = (idx & (SAMPLER_PAGE_SLOTS - 1)) * 4;
                shadow[base..base + 4].copy_from_slice(&sampler_descriptor_words(&descriptor));
            }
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
    #[inline]
    pub fn check_modified(&mut self) -> i32 {
        let ctx_seq = self.pool.context().sequence_number();
        let volatile_gen = self.pool.context().guest_pool_barrier_gen();

        if self.pool.sequence_number() != ctx_seq || self.pool.needs_volatile_sync(volatile_gen) {
            self.synchronize(ctx_seq, volatile_gen);
        }

        self.pool.modified_sequence_number()
    }

    /// Fast in-place shadow-vs-backing sweep across all volatile pages in this
    /// sampler pool using [`BackingPageCache`].
    ///
    /// Handles BOTH unchanged AND changed volatile sampler pages in place
    /// (diffing changed 32B slots, disposing/removing invalidated cached
    /// samplers, updating `modified_sequence_number` + `direct_deltas`, and
    /// marking `volatile_gen` synced) without the `RefCell` + `std::mem::take`
    /// + `MultiRegionHandle` overhead of [`Self::synchronize_slow`].
    fn try_fast_sync_volatile_in_place(&mut self, volatile_gen: u64) -> bool {
        if !self.pool.has_volatile_pages() || self.pool.needs_non_volatile_sync() {
            return false;
        }
        let full_pages = self.volatile_shadows.len();
        let total_pages = (self.pool.size() as usize).div_ceil(4096);
        if full_pages < total_pages && self.pool.is_page_volatile(full_pages) {
            return false;
        }

        let word_count = self.pool.volatile_bitmap_word_count();
        let mut seen_any = false;
        // Pre-verify every volatile page already has an initialized shadow so we
        // never partially mutate shadows before falling back to `synchronize_slow`.
        for w in 0..word_count {
            let mut bits = self.pool.volatile_bitmap_word(w);
            let base = w << 6;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = base | bit;
                seen_any = true;
                if self
                    .volatile_shadows
                    .get(p)
                    .and_then(Option::as_deref)
                    .is_none()
                {
                    return false;
                }
            }
        }
        if !seen_any {
            return false;
        }

        let pool_addr = self.pool.address();
        let backing_cache_enabled = self
            .backing_pages
            .sync_generation(self.pool.physical_memory());
        let mut changed_slots = [0u8; SAMPLER_PAGE_SLOTS];
        let mut any_changed = false;
        self.sync_changed.clear();

        for w in 0..word_count {
            let mut bits = self.pool.volatile_bitmap_word(w);
            let base = w << 6;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = base | bit;
                let Some(shadow) = self.volatile_shadows[p].as_deref_mut() else {
                    continue;
                };
                let page_addr = pool_addr + (p as u64) * 4096;
                // SAFETY: `self.pool.physical_memory()` owns the linear DRAM
                // backing view cached in `self.backing_pages`, which was just
                // synchronized via `sync_generation` above.
                let changed_count = unsafe {
                    self.backing_pages.with_page_synced(
                        self.pool.physical_memory(),
                        p,
                        page_addr,
                        backing_cache_enabled,
                        |arr| diff_volatile_sampler_page_backing(arr, shadow, &mut changed_slots),
                    )
                }
                .unwrap_or_else(|| {
                    if self.sync_page_buf.len() < 4096 {
                        self.sync_page_buf.resize(4096, 0);
                    }
                    self.pool
                        .physical_memory()
                        .read_bytes(page_addr, &mut self.sync_page_buf[..4096]);
                    <&[u8; 4096]>::try_from(&self.sync_page_buf[..4096]).map_or(0, |bytes| {
                        diff_volatile_sampler_page_bytes(bytes, shadow, &mut changed_slots)
                    })
                });

                if changed_count != 0 {
                    let base_id = p * SAMPLER_PAGE_SLOTS;
                    for &slot_u8 in &changed_slots[..changed_count] {
                        let slot = usize::from(slot_u8);
                        let id = base_id + slot;
                        if self.pool.items().get(id).is_some_and(Option::is_some) {
                            let w_base = slot * 4;
                            let descriptor = sampler_descriptor_from_words(&[
                                shadow[w_base],
                                shadow[w_base + 1],
                                shadow[w_base + 2],
                                shadow[w_base + 3],
                            ]);
                            if descriptor != self.pool.descriptor_cache()[id] {
                                if let Some(s) = self.pool.items_mut()[id].as_mut() {
                                    s.dispose();
                                }
                                self.pool.items_mut()[id] = None;
                                self.sync_changed.push(id as i32);
                                any_changed = true;
                            }
                        }
                    }
                }
            }
        }

        self.pool.mark_volatile_synced(volatile_gen);
        if any_changed {
            let prev = self.pool.modified_sequence_number();
            self.pool.update_modified_sequence();
            if self.pool.modified_sequence_number() == prev {
                self.pool.bump_modified_sequence();
            }
            let modified_seq = self.pool.modified_sequence_number();
            for &id in &self.sync_changed {
                self.direct_deltas.push(modified_seq, id);
            }
            self.sync_changed.clear();
            #[cfg(test)]
            {
                self.fast_vol_changed_hits += 1;
            }
        } else {
            #[cfg(test)]
            {
                self.fast_vol_unchanged_hits += 1;
            }
        }
        true
    }

    /// Synchronize with guest memory for sequence number `ctx_seq`, removing
    /// the samplers whose descriptor changed.
    #[inline]
    fn synchronize(&mut self, ctx_seq: i32, volatile_gen: u64) {
        self.pool.set_sequence_number(ctx_seq);

        let current_aniso = self.pool.context().config().max_anisotropy;
        let aniso_changed = (self.forced_anisotropy - current_aniso).abs() > f32::EPSILON;
        let needs_non_vol = self.pool.needs_non_volatile_sync();
        let needs_vol = self.pool.needs_volatile_sync(volatile_gen);
        if !aniso_changed
            && !needs_non_vol
            && (!needs_vol || self.try_fast_sync_volatile_in_place(volatile_gen))
        {
            return;
        }
        self.synchronize_slow(current_aniso, volatile_gen);
    }

    #[cold]
    fn synchronize_slow(&mut self, current_aniso: f32, volatile_gen: u64) {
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
            self.direct_deltas
                .reset(self.pool.modified_sequence_number());
        }

        if self.pool.needs_non_volatile_sync() || self.pool.needs_volatile_sync(volatile_gen) {
            let changed = std::cell::RefCell::new(std::mem::take(&mut self.sync_changed));
            let volatile_shadows =
                std::cell::RefCell::new(std::mem::take(&mut self.volatile_shadows));
            let backing_pages = std::cell::RefCell::new(std::mem::take(&mut self.backing_pages));
            let sync_page_buf = std::cell::RefCell::new(std::mem::take(&mut self.sync_page_buf));
            self.pool.synchronize_memory_checked_with_volatile_mode(
                volatile_gen,
                true,
                &|_| {},
                &|pool, address, size| {
                    Self::invalidate_range_impl(
                        pool,
                        address,
                        size,
                        &mut volatile_shadows.borrow_mut(),
                        &mut backing_pages.borrow_mut(),
                        &mut sync_page_buf.borrow_mut(),
                        &mut changed.borrow_mut(),
                    )
                },
            );
            self.volatile_shadows = volatile_shadows.into_inner();
            self.backing_pages = backing_pages.into_inner();
            self.sync_page_buf = sync_page_buf.into_inner();
            let mut changed = changed.into_inner();
            let modified_seq = self.pool.modified_sequence_number();
            for &id in &changed {
                self.direct_deltas.push(modified_seq, id);
            }
            changed.clear();
            self.sync_changed = changed;
        }
    }

    /// Collect the slots whose sampler was replaced after `since_seq` into
    /// `slots`. Returns `false` if that is not known, in which case all of them
    /// have to be considered.
    ///
    /// A slot whose sampler was not created yet is not reported, so this is only
    /// for callers that got every sampler they use at `since_seq`.
    #[must_use]
    pub fn direct_delta_since(&self, since_seq: i32, slots: &mut Vec<i32>) -> bool {
        self.direct_deltas.collect_since(since_seq, slots)
    }

    /// Whether `seq_number` is stale (pool was modified since last check).
    pub fn was_modified(&self, seq_number: &mut i32) -> bool {
        self.pool.was_modified(seq_number)
    }

    /// Invalidation callback for `synchronize_memory_checked`. Returns `true`
    /// only when at least one cached sampler descriptor actually changed, adding
    /// the slots of those to `changed`.
    fn invalidate_range_impl(
        pool: &mut Pool<R, Sampler<R>, SamplerDescriptor>,
        address: u64,
        size: u64,
        volatile_shadows: &mut [Option<Box<[u64; SAMPLER_PAGE_WORDS]>>],
        backing_pages: &mut BackingPageCache,
        sync_page_buf: &mut Vec<u8>,
        changed: &mut Vec<i32>,
    ) -> bool {
        let pool_address = pool.address();
        let end_address = address + size;
        let mut addr = address;
        let mut any_changed = false;
        let mut changed_slots = [0u8; SAMPLER_PAGE_SLOTS];
        let backing_cache_enabled = backing_pages.sync_generation(pool.physical_memory());

        while addr < end_address {
            let offset_from_pool = addr - pool_address;
            let full_page_idx = (offset_from_pool >> 12) as usize;
            let is_full_aligned_page = (offset_from_pool & 0xFFF) == 0
                && (end_address - addr) >= 4096
                && full_page_idx < volatile_shadows.len();

            if is_full_aligned_page
                && (volatile_shadows[full_page_idx].is_some()
                    || pool.is_page_volatile(full_page_idx))
            {
                let base_id = full_page_idx * SAMPLER_PAGE_SLOTS;
                if let Some(shadow) = volatile_shadows[full_page_idx].as_deref_mut() {
                    // SAFETY: `pool.physical_memory()` owns the linear DRAM
                    // backing view cached in `backing_pages`, which was just
                    // synchronized via `sync_generation` above.
                    let changed_count = unsafe {
                        backing_pages.with_page_synced(
                            pool.physical_memory(),
                            full_page_idx,
                            addr,
                            backing_cache_enabled,
                            |arr| {
                                diff_volatile_sampler_page_backing(arr, shadow, &mut changed_slots)
                            },
                        )
                    }
                    .unwrap_or_else(|| {
                        if sync_page_buf.len() < 4096 {
                            sync_page_buf.resize(4096, 0);
                        }
                        pool.physical_memory()
                            .read_bytes(addr, &mut sync_page_buf[..4096]);
                        <&[u8; 4096]>::try_from(&sync_page_buf[..4096]).map_or(0, |bytes| {
                            diff_volatile_sampler_page_bytes(bytes, shadow, &mut changed_slots)
                        })
                    });

                    for &slot_u8 in &changed_slots[..changed_count] {
                        let slot = usize::from(slot_u8);
                        let id = base_id + slot;
                        if pool.items().get(id).is_some_and(Option::is_some) {
                            let w_base = slot * 4;
                            let descriptor = sampler_descriptor_from_words(&[
                                shadow[w_base],
                                shadow[w_base + 1],
                                shadow[w_base + 2],
                                shadow[w_base + 3],
                            ]);
                            if descriptor != pool.descriptor_cache()[id] {
                                if let Some(s) = pool.items_mut()[id].as_mut() {
                                    s.dispose();
                                }
                                pool.items_mut()[id] = None;
                                changed.push(id as i32);
                                any_changed = true;
                            }
                        }
                    }
                    addr += 4096;
                    continue;
                }

                // First volatile sweep for this 4 KiB page: seed its shadow page
                // with a single bulk read and check all currently cached slots.
                let mut shadow = alloc_sampler_shadow_page();
                let copied_from_backing = pool
                    .physical_memory()
                    .with_backing_slice(addr, 4096, |words| {
                        <&[AtomicU64; SAMPLER_PAGE_WORDS]>::try_from(words)
                            .ok()
                            .map(|arr| {
                                for (dst, src) in shadow.iter_mut().zip(arr.iter()) {
                                    *dst = u64::from_le(src.load(AtomicOrdering::Relaxed));
                                }
                                true
                            })
                    })
                    .flatten()
                    .unwrap_or(false);
                if !copied_from_backing {
                    if sync_page_buf.len() < 4096 {
                        sync_page_buf.resize(4096, 0);
                    }
                    pool.physical_memory()
                        .read_bytes(addr, &mut sync_page_buf[..4096]);
                    for (dst, src) in shadow
                        .chunks_exact_mut(4)
                        .zip(sync_page_buf[..4096].chunks_exact(DESCRIPTOR_SIZE as usize))
                    {
                        dst.copy_from_slice(&sampler_words_from_bytes(src));
                    }
                }
                for slot in 0..SAMPLER_PAGE_SLOTS {
                    let id = base_id + slot;
                    if pool.items().get(id).is_some_and(Option::is_some) {
                        let w_base = slot * 4;
                        let descriptor = sampler_descriptor_from_words(&[
                            shadow[w_base],
                            shadow[w_base + 1],
                            shadow[w_base + 2],
                            shadow[w_base + 3],
                        ]);
                        if descriptor != pool.descriptor_cache()[id] {
                            if let Some(s) = pool.items_mut()[id].as_mut() {
                                s.dispose();
                            }
                            pool.items_mut()[id] = None;
                            changed.push(id as i32);
                            any_changed = true;
                        }
                    }
                }
                volatile_shadows[full_page_idx] = Some(shadow);
                addr += 4096;
                continue;
            }

            let id = (offset_from_pool / DESCRIPTOR_SIZE) as usize;
            if let Some(shadow_slot) = volatile_shadows.get_mut(id >> 7) {
                *shadow_slot = None;
            }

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
                changed.push(id as i32);
                any_changed = true;
            }

            addr += DESCRIPTOR_SIZE;
        }
        any_changed
    }

    /// Dispose all samplers.
    pub fn dispose(&mut self) {
        self.direct_deltas.reset(i32::MAX);
        self.volatile_shadows.fill_with(|| None);
        self.backing_pages.clear();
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

    /// Writes a descriptor with nearest filtering and the given LOD bias bits.
    fn write_sampler(pool: &SamplerPool<MockRenderer>, id: u64, lod_bias: u32) {
        let word1: u32 = 1 | (1 << 4) | (1 << 6) | (lod_bias << 12);
        pool.pool.physical_memory().write(
            pool.address() + id * DESCRIPTOR_SIZE + 4,
            &word1.to_le_bytes(),
        );
    }

    #[test]
    fn slot_is_unchanged_until_its_own_descriptor_changes() {
        let mut pool = make_sampler_pool(8);
        let ctx = Arc::clone(pool.pool.context());
        ctx.set_gpu_thread();
        for id in 0..3 {
            write_sampler(&pool, id, 0);
        }
        ctx.advance_sequence();
        pool.check_modified();
        let stamp = pool.get_synced_with_stamp(1).map(|(_, stamp)| stamp);
        assert!(stamp.is_some());
        assert_eq!(
            pool.get_synced_with_stamp(1).map(|(_, stamp)| stamp),
            stamp,
            "the same sampler keeps its identity"
        );
        assert!(pool.is_slot_unchanged_synced(1, stamp));
        assert!(!pool.is_slot_unchanged_synced(1, None));
        pool.get_synced(2);
        assert!(!pool.is_slot_unchanged_synced(2, stamp), "other sampler");

        // Another sampler of the pool changes, which advances the sequence.
        let sequence = pool.check_modified();
        write_sampler(&pool, 2, 5);
        ctx.advance_sequence();
        assert_ne!(pool.check_modified(), sequence);
        assert!(pool.is_slot_unchanged_synced(1, stamp));

        // Rewriting the same descriptor keeps the sampler as well.
        write_sampler(&pool, 1, 0);
        ctx.advance_sequence();
        pool.check_modified();
        assert!(pool.is_slot_unchanged_synced(1, stamp));

        // A different one replaces it, before and after it is created again.
        write_sampler(&pool, 1, 7);
        ctx.advance_sequence();
        pool.check_modified();
        assert!(!pool.is_slot_unchanged_synced(1, stamp));
        let replaced = pool.get_synced_with_stamp(1).map(|(_, stamp)| stamp);
        assert!(!pool.is_slot_unchanged_synced(1, stamp));
        assert!(pool.is_slot_unchanged_synced(1, replaced));
    }

    #[test]
    fn replaced_samplers_are_logged() {
        let mut pool = make_sampler_pool(8);
        let ctx = Arc::clone(pool.pool.context());
        ctx.set_gpu_thread();
        ctx.advance_sequence();
        let start = pool.check_modified();
        for id in 0..8 {
            pool.get_synced(id);
        }
        let mut slots = vec![-1];
        assert!(pool.direct_delta_since(start, &mut slots));
        assert_eq!(slots, []);

        write_sampler(&pool, 5, 3);
        write_sampler(&pool, 2, 3);
        ctx.advance_sequence();
        let first = pool.check_modified();
        assert!(pool.direct_delta_since(start, &mut slots));
        assert_eq!(slots, [2, 5]);
        for id in 0..8 {
            pool.get_synced(id);
        }

        // `get` synchronizes as well.
        write_sampler(&pool, 7, 3);
        ctx.advance_sequence();
        pool.get(0);
        assert!(pool.direct_delta_since(first, &mut slots));
        assert_eq!(slots, [7]);
        assert!(pool.direct_delta_since(start, &mut slots));
        assert_eq!(slots, [2, 5, 7]);

        pool.dispose();
        assert!(!pool.direct_delta_since(start, &mut slots));
    }

    #[test]
    fn out_of_range_and_recreated_pool_slots_are_told_apart() {
        let mut pool = make_sampler_pool(4);
        pool.pool.context().set_gpu_thread();
        // There never is a sampler outside of the pool.
        assert!(pool.get_synced_with_stamp(4).is_none());
        assert!(pool.is_slot_unchanged_synced(4, None));

        write_sampler(&pool, 0, 0);
        let stamp = pool.get_synced_with_stamp(0).map(|(_, stamp)| stamp);
        assert!(!pool.is_slot_unchanged_synced(4, stamp));

        // A pool created again at the same address has other samplers.
        let mut recreated = make_sampler_pool(4);
        recreated.pool.context().set_gpu_thread();
        write_sampler(&recreated, 0, 0);
        recreated.get_synced(0);
        assert_eq!(recreated.address(), pool.address());
        assert!(!recreated.is_slot_unchanged_synced(0, stamp));

        pool.dispose();
        assert!(!pool.is_slot_unchanged_synced(0, stamp));
    }

    #[test]
    fn sampler_pool_dispose() {
        let mut pool = make_sampler_pool(4);
        pool.dispose();
        // After dispose, all items should be None.
        assert!(pool.pool.items().iter().all(std::option::Option::is_none));
    }

    #[test]
    fn volatile_sampler_page_shadow_diffs_only_changed_slots() {
        let mut pool = make_sampler_pool(256);
        let ctx = Arc::clone(pool.pool.context());
        ctx.set_gpu_thread();

        // Populate slots 1 and 2 on page 0.
        write_sampler(&pool, 1, 1);
        write_sampler(&pool, 2, 2);
        ctx.advance_sequence();
        pool.check_modified();
        let stamp1 = pool.get_synced_with_stamp(1).map(|(_, s)| s);
        let stamp2 = pool.get_synced_with_stamp(2).map(|(_, s)| s);
        assert!(stamp1.is_some() && stamp2.is_some());

        // Repeatedly write slot 9 on page 0 until page 0 promotes to volatile.
        for step in 0..32u32 {
            write_sampler(&pool, 9, step + 10);
            ctx.advance_sequence();
            let _ = pool.check_modified();
            if pool.pool.is_page_volatile(0) {
                break;
            }
        }
        assert!(pool.pool.is_page_volatile(0));
        assert!(pool.volatile_shadows[0].is_some());
        assert!(pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));

        // Unchanged volatile sweep keeps modified sequence number and stamps intact.
        let msn_before = pool.modified_sequence_number();
        ctx.bump_guest_pool_barrier_gen();
        assert_eq!(pool.check_modified(), msn_before);
        assert!(pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));

        // Mutating ONLY slot 1 on the volatile page invalidates slot 1 while keeping slot 2.
        write_sampler(&pool, 1, 77);
        ctx.bump_guest_pool_barrier_gen();
        let msn_after = pool.check_modified();
        assert_ne!(msn_after, msn_before);
        assert!(!pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));

        // Recreating slot 1 syncs its shadow entry; reverting slot 1 back to its
        // previous descriptor bits must still be detected on the next volatile sweep.
        let stamp1_new = pool.get_synced_with_stamp(1).map(|(_, s)| s);
        assert!(pool.is_slot_unchanged_synced(1, stamp1_new));
        write_sampler(&pool, 1, 1);
        ctx.bump_guest_pool_barrier_gen();
        let msn_reverted = pool.check_modified();
        assert_ne!(msn_reverted, msn_after);
        assert!(!pool.is_slot_unchanged_synced(1, stamp1_new));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));
    }

    #[test]
    fn volatile_sampler_pool_unchanged_fast_sync_skips_slow_path_and_detects_edits() {
        let mut pool = make_sampler_pool(256);
        let ctx = Arc::clone(pool.pool.context());
        ctx.set_gpu_thread();

        write_sampler(&pool, 1, 3);
        write_sampler(&pool, 2, 4);
        ctx.advance_sequence();
        let msn_init = pool.check_modified();
        let stamp1 = pool.get_synced_with_stamp(1).map(|(_, s)| s);
        let stamp2 = pool.get_synced_with_stamp(2).map(|(_, s)| s);
        assert!(stamp1.is_some() && stamp2.is_some());

        // Non-volatile pool: advancing `ctx_seq` and `guest_pool_barrier_gen`
        // skips `synchronize_slow` completely without touching fast volatile path.
        assert!(!pool.pool.has_volatile_pages());
        ctx.advance_sequence();
        ctx.bump_guest_pool_barrier_gen();
        let msn_nonvol = pool.check_modified();
        assert_eq!(msn_nonvol, msn_init);
        assert_eq!(pool.fast_vol_unchanged_hits, 0);
        assert!(pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));

        // Promote page 0 to volatile.
        for step in 0..32u32 {
            write_sampler(&pool, 12, step + 10);
            ctx.advance_sequence();
            let _ = pool.check_modified();
            if pool.pool.is_page_volatile(0) {
                break;
            }
        }
        assert!(pool.pool.is_page_volatile(0));
        assert!(pool.volatile_shadows[0].is_some());

        // Unchanged volatile sweeps via both `check_modified` and `get` must hit
        // `try_fast_sync_volatile_in_place`, keep `modified_sequence_number`
        // steady, and mark `needs_volatile_sync == false`.
        let msn_before = pool.modified_sequence_number();
        let hits_before = pool.fast_vol_unchanged_hits;
        ctx.bump_guest_pool_barrier_gen();
        assert!(pool.needs_volatile_sync(ctx.guest_pool_barrier_gen()));
        assert_eq!(pool.check_modified(), msn_before);
        assert!(!pool.needs_volatile_sync(ctx.guest_pool_barrier_gen()));
        assert_eq!(pool.fast_vol_unchanged_hits, hits_before + 1);

        ctx.bump_guest_pool_barrier_gen();
        assert!(pool.get(1).is_some());
        assert!(!pool.needs_volatile_sync(ctx.guest_pool_barrier_gen()));
        assert_eq!(pool.fast_vol_unchanged_hits, hits_before + 2);
        assert_eq!(pool.modified_sequence_number(), msn_before);
        assert!(pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));

        // Mutating slot 1 untracked on the volatile page must bail out of the
        // fast read-only check into `synchronize_slow` and invalidate ONLY slot 1.
        let word1: u32 = 1 | (1 << 4) | (1 << 6) | (99 << 12);
        pool.pool
            .physical_memory()
            .write_untracked(pool.address() + DESCRIPTOR_SIZE + 4, &word1.to_le_bytes());
        ctx.bump_guest_pool_barrier_gen();
        let msn_changed = pool.check_modified();
        assert_eq!(pool.fast_vol_unchanged_hits, hits_before + 2);
        assert_eq!(
            pool.fast_vol_changed_hits, 1,
            "changed volatile sampler slot must be diffed & invalidated in-place without synchronize_slow"
        );
        assert_ne!(msn_changed, msn_before);
        assert!(!pool.is_slot_unchanged_synced(1, stamp1));
        assert!(pool.is_slot_unchanged_synced(2, stamp2));
        let mut delta_slots = Vec::new();
        assert!(pool.direct_delta_since(msn_before, &mut delta_slots));
        assert_eq!(delta_slots, vec![1]);
    }
}
