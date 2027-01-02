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
/// Largest GPU memory (4.5 GiB) of the cards with the tightest budgets, such as a 4 GiB
/// GTX 1650.
pub(crate) const VERY_LOW_VRAM_BYTES: u64 = 4 * GIB + GIB / 2;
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
/// Frames a texture must sit unused before the texture-count limit alone (with
/// the memory budget still unspent) may evict it.
const COUNT_PRESSURE_IDLE_FRAMES: u64 = 60;
/// Multiple of `max_capacity` at which the count limit ignores idle time.
const HARD_CAPACITY_MULTIPLIER: usize = 4;
/// Idle frames below which VRAM pressure never evicts: whatever was used in this
/// frame or the three before it is part of the live working set, and would only
/// have to be loaded again right away.
pub(crate) const MIN_PRESSURE_IDLE_FRAMES: u64 = 4;
/// Idle frames after which VRAM pressure evicts a texture whose content cannot be
/// written back to guest memory (e.g. multisampled render targets).
const UNRESTORABLE_IDLE_FRAMES: u64 = 60;
/// Textures smaller than this are not worth reloading for the VRAM they free.
const MIN_PRESSURE_BYTES: u64 = 64 * 1024;
/// GPU-modified textures smaller than this stay as well. Reading back even a tiny one
/// waits for the GPU, which takes about 9 ms, and games have hundreds of them that are
/// drawn again soon. The size limit of [`AutoDeleteCache`] still applies to them.
const MIN_READ_BACK_BYTES: u64 = 1024 * 1024;
/// Idle frames after which normal VRAM headroom pressure evicts larger GPU-modified
/// textures. Shadow maps that are not drawn in a menu, for example, would only be
/// written back and loaded again.
pub(crate) const READ_BACK_IDLE_FRAMES: u64 = 120;
/// Idle frames after which severe VRAM pressure evicts larger GPU-modified textures.
pub(crate) const SEVERE_READ_BACK_IDLE_FRAMES: u64 = 60;
/// Idle frames after which live VRAM spill evicts larger GPU-modified textures.
pub(crate) const SPILL_READ_BACK_IDLE_FRAMES: u64 = 45;
/// Idle frames after which an explicit caller policy may evict cold direct-bindless
/// textures (`EvictionPolicy::SPILL` keeps `direct_bindless_min_idle: None` to avoid
/// the `remove_from_pools()` -> immediate `scan_populated_direct_ref_presynced`
/// reload death spiral).
pub(crate) const SPILL_DIRECT_BINDLESS_IDLE_FRAMES: u64 = 180;
/// GPU-modified bytes that one `STANDARD` trim reads back.
const MAX_FLUSH_BYTES_PER_TRIM: u64 = 32 * 1024 * 1024;
/// GPU-modified textures that one `STANDARD` trim reads back.
const MAX_FLUSH_COUNT_PER_TRIM: usize = 2;
/// GPU-modified bytes that one `Headroom` trim may queue for async readback eviction.
pub(crate) const HEADROOM_MAX_FLUSH_BYTES_PER_TRIM: u64 = 64 * 1024 * 1024;
/// GPU-modified textures that one `Headroom` trim may queue for async readback eviction.
pub(crate) const HEADROOM_MAX_FLUSH_COUNT_PER_TRIM: usize = 8;
/// GPU-modified bytes that one `Severe` / `Spill` trim may queue for async readback eviction.
pub(crate) const SEVERE_MAX_FLUSH_BYTES_PER_TRIM: u64 = 128 * 1024 * 1024;
/// GPU-modified textures that one `Severe` / `Spill` trim may queue for async readback eviction.
pub(crate) const SEVERE_MAX_FLUSH_COUNT_PER_TRIM: usize = 16;
/// Default eviction score divisor for GPU-modified textures that require readback.
const STANDARD_READBACK_SCORE_DIVISOR: u64 = 8;
/// Reduced eviction score divisor for cold non-sampler render targets under
/// `Severe` / `Spill` so stale unreferenced RTs drain before live sampled / ASTC
/// world textures.
pub(crate) const SEVERE_RT_READBACK_SCORE_DIVISOR: u64 = 2;

/// Policy overrides controlling how aggressively [`select_coldest_with_policy`]
/// evicts pooled GPU-modified render targets, per-trim readback budgets, and
/// cold direct-bindless textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EvictionPolicy {
    /// Minimum idle age before reading back a non-superseded GPU-modified texture.
    pub(crate) read_back_idle_frames: u64,
    /// Whether non-superseded pooled (`cache_node().is_none()`) GPU-modified
    /// textures may be considered by policy (superseded RTs drop with zero
    /// readback under [`Self::STANDARD`] as well).
    pub(crate) allow_pooled_modified: bool,
    /// Base idle age for evicting cold `direct_bindless` textures (`None` keeps
    /// them pinned).
    pub(crate) direct_bindless_min_idle: Option<u64>,
    /// Maximum number of non-superseded GPU-modified textures read back in one trim.
    pub(crate) max_flush_count: usize,
    /// Maximum total bytes of non-superseded GPU-modified textures read back in one
    /// trim (a single larger texture is still allowed when `flush_count == 0`).
    pub(crate) max_flush_bytes: u64,
    /// Eviction score divisor applied to non-sampler GPU-modified render targets
    /// requiring readback (`8` under `STANDARD` / `HEADROOM`, `2` under `SEVERE` / `SPILL`).
    pub(crate) rt_readback_score_divisor: u64,
}

impl EvictionPolicy {
    /// Default policy for normal non-pressure / sampler-budget / reclaim trims.
    pub(crate) const STANDARD: Self = Self {
        read_back_idle_frames: READ_BACK_IDLE_FRAMES,
        allow_pooled_modified: false,
        direct_bindless_min_idle: None,
        max_flush_count: MAX_FLUSH_COUNT_PER_TRIM,
        max_flush_bytes: MAX_FLUSH_BYTES_PER_TRIM,
        rt_readback_score_divisor: STANDARD_READBACK_SCORE_DIVISOR,
    };

    /// Policy for `Headroom` trims: clean and superseded drops still run first
    /// (`clean_first = true`), while cold (`>= 120` frames) cached and pooled RTs
    /// may drain asynchronously via `try_async_eviction_flush` up to `8` RTs / `64 MiB`.
    pub(crate) const HEADROOM: Self = Self {
        read_back_idle_frames: READ_BACK_IDLE_FRAMES,
        allow_pooled_modified: true,
        direct_bindless_min_idle: None,
        max_flush_count: HEADROOM_MAX_FLUSH_COUNT_PER_TRIM,
        max_flush_bytes: HEADROOM_MAX_FLUSH_BYTES_PER_TRIM,
        rt_readback_score_divisor: STANDARD_READBACK_SCORE_DIVISOR,
    };

    /// Policy for `Severe` trims: drains cold (`>= 60` frames) cached and pooled
    /// RTs up to `16` RTs / `128 MiB` per trim with a lighter (`/ 2`) non-sampler
    /// RT readback penalty so stale RTs evict before live sampled / ASTC textures.
    pub(crate) const SEVERE: Self = Self {
        read_back_idle_frames: SEVERE_READ_BACK_IDLE_FRAMES,
        allow_pooled_modified: true,
        direct_bindless_min_idle: None,
        max_flush_count: SEVERE_MAX_FLUSH_COUNT_PER_TRIM,
        max_flush_bytes: SEVERE_MAX_FLUSH_BYTES_PER_TRIM,
        rt_readback_score_divisor: SEVERE_RT_READBACK_SCORE_DIVISOR,
    };

    /// Policy for `Spill` trims: drains cold (`>= 45` frames) cached and pooled
    /// RTs up to `16` RTs / `128 MiB` per trim with a `/ 2` non-sampler RT penalty,
    /// while keeping `direct_bindless_min_idle: None` so live `direct_bindless_pinned`
    /// slots are never force-evicted via `remove_from_pools()` into an immediate
    /// `scan_populated_direct_ref_presynced` reload storm.
    pub(crate) const SPILL: Self = Self {
        read_back_idle_frames: SPILL_READ_BACK_IDLE_FRAMES,
        allow_pooled_modified: true,
        direct_bindless_min_idle: None,
        max_flush_count: SEVERE_MAX_FLUSH_COUNT_PER_TRIM,
        max_flush_bytes: SEVERE_MAX_FLUSH_BYTES_PER_TRIM,
        rt_readback_score_divisor: SEVERE_RT_READBACK_SCORE_DIVISOR,
    };
}

/// Presented frames a texture has to be unused before VRAM pressure evicts it.
/// Reloading gets more expensive from top to bottom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdleLimits {
    /// Render targets and copy destinations, which are usually redrawn anyway.
    pub(crate) render_target: u64,
    /// Textures loaded from guest memory for sampling.
    pub(crate) sampled: u64,
    /// Sampled ASTC textures, which are decoded on the CPU.
    pub(crate) astc: u64,
    /// How many times these are doubled at most for textures that were loaded again soon
    /// after being evicted, once for each time that happened.
    pub(crate) max_reload_doublings: u8,
}

impl IdleLimits {
    fn for_texture<R: Renderer>(&self, texture: &Texture<R>) -> u64 {
        let limit = if texture.is_astc() {
            self.astc
        } else if texture.is_sampler_owned() {
            self.sampled
        } else {
            self.render_target
        };
        let doublings = texture.eviction_reloads().min(self.max_reload_doublings);
        limit.max(MIN_PRESSURE_IDLE_FRAMES) << doublings
    }
}

/// For how many frames `texture` was unused.
///
/// Bound direct bindless arrays count as a use of all their textures, except for those whose
/// memory belongs to newer ones.
fn idle_frames<R: Renderer>(texture: &Texture<R>, cur_frame: u64) -> u64 {
    cur_frame.saturating_sub(if texture.is_marked_superseded() {
        texture.last_used_frame()
    } else {
        texture.last_reachable_frame()
    })
}

/// How much evicting `texture` helps against VRAM pressure, or `None` if it has to
/// stay. Large textures that have been unused for long score highest, and ASTC textures
/// lower than others because decoding them again takes the CPU milliseconds.
fn eviction_score<R: Renderer>(
    texture: &Texture<R>,
    cur_frame: u64,
    limits: &IdleLimits,
    policy: EvictionPolicy,
    is_superseded: bool,
) -> Option<u64> {
    let bytes = texture.vram_accounting_size();
    // Being in a bound direct bindless array does not keep a texture if the policy has limits
    // of its own for those, or if there is nothing left that shaders could want from it.
    let age = if policy.direct_bindless_min_idle.is_some() || is_superseded {
        cur_frame.saturating_sub(texture.last_used_frame())
    } else {
        idle_frames(texture, cur_frame)
    };
    let modified = texture.is_gpu_modified();
    let min_age = if modified && is_superseded {
        MIN_PRESSURE_IDLE_FRAMES
    } else {
        limits.for_texture(texture)
    };
    if bytes < MIN_PRESSURE_BYTES
        || age < min_age
        || texture.is_disposed()
        || texture.is_actively_bound()
    {
        return None;
    }
    let direct_pinned =
        texture.is_direct_bindless_pinned() && texture.has_live_pool_owner_in_family();
    if direct_pinned {
        let min_idle = policy.direct_bindless_min_idle?;
        let required = min_idle << texture.eviction_reloads().min(2);
        if age < required {
            return None;
        }
    }
    let needs_readback = modified && !is_superseded;
    if needs_readback && !policy.allow_pooled_modified && texture.cache_node().is_none() {
        return None;
    }
    if needs_readback && (bytes < MIN_READ_BACK_BYTES || age < policy.read_back_idle_frames) {
        return None;
    }
    let reloadable = is_superseded
        || (!needs_readback
            && texture.is_sampler_owned()
            && !texture.info().target.is_multisample());
    if !reloadable
        && !texture.is_restorable()
        && (age < UNRESTORABLE_IDLE_FRAMES || !texture.has_one_reference())
    {
        return None;
    }
    let mut score = bytes.saturating_mul(age);
    if texture.is_astc() {
        score = (score / 24).max(1);
    }
    if direct_pinned {
        score = (score / 4).max(1);
    }
    // Reading back GPU data is costlier than a clean drop; non-sampler cold RTs
    // use async eviction flushes and carry a reduced divisor under Severe/Spill
    // so stale RTs drain ahead of live sampled/ASTC world textures.
    Some(if needs_readback {
        let divisor = if texture.is_sampler_owned() {
            STANDARD_READBACK_SCORE_DIVISOR
        } else {
            policy.rt_readback_score_divisor.max(1)
        };
        (score / divisor).max(1)
    } else {
        score
    })
}

/// Pick textures to evict until `wanted_bytes` are covered, in the order of their
/// `eviction_score`. Returns them with the number of bytes they occupy.
pub(crate) fn select_coldest<'a, R: Renderer + 'a>(
    candidates: impl Iterator<Item = &'a Arc<Texture<R>>>,
    wanted_bytes: u64,
    cur_frame: u64,
    limits: &IdleLimits,
) -> (Vec<Arc<Texture<R>>>, u64) {
    select_coldest_by_tier(
        candidates,
        wanted_bytes,
        cur_frame,
        std::slice::from_ref(limits),
        false,
    )
}

/// Like [`select_coldest`], but textures that meet the first of the `tiers` go ahead of
/// those that only meet the second one, and so on. Within a tier, the order is that of
/// their `eviction_score`, so textures that have to be read back come after those that
/// can just be dropped unless they are much larger or colder. With `clean_first`, they
/// always do.
///
/// What may be read back is limited for all tiers together. Selecting from one tier
/// after the other would grant each of them [`MAX_FLUSH_COUNT_PER_TRIM`] stalls, even
/// though all of those textures are evicted in one go.
pub(crate) fn select_coldest_by_tier<'a, R: Renderer + 'a>(
    candidates: impl Iterator<Item = &'a Arc<Texture<R>>>,
    wanted_bytes: u64,
    cur_frame: u64,
    tiers: &[IdleLimits],
    clean_first: bool,
) -> (Vec<Arc<Texture<R>>>, u64) {
    select_coldest_with_policy(
        candidates,
        wanted_bytes,
        cur_frame,
        tiers,
        clean_first,
        EvictionPolicy::STANDARD,
        |_| false,
    )
}

/// Like [`select_coldest_by_tier`], applying `policy` and `is_superseded` so
/// superseded pooled GPU-modified render targets can be dropped with zero
/// readback stalls while non-superseded ones remain subject to readback caps.
pub(crate) fn select_coldest_with_policy<'a, R: Renderer + 'a>(
    candidates: impl Iterator<Item = &'a Arc<Texture<R>>>,
    wanted_bytes: u64,
    cur_frame: u64,
    tiers: &[IdleLimits],
    clean_first: bool,
    policy: EvictionPolicy,
    is_superseded: impl Fn(&Texture<R>) -> bool,
) -> (Vec<Arc<Texture<R>>>, u64) {
    let mut scored: Vec<_> = candidates
        .filter_map(|texture| {
            let modified = texture.is_gpu_modified();
            let superseded = modified && is_superseded(texture);
            let needs_readback = modified && !superseded;
            tiers.iter().enumerate().find_map(|(tier, limits)| {
                let score = eviction_score(texture, cur_frame, limits, policy, superseded)?;
                let goes_last = clean_first && needs_readback;
                Some((
                    (tier, goes_last, std::cmp::Reverse(score)),
                    needs_readback,
                    texture,
                ))
            })
        })
        .collect();
    scored.sort_unstable_by_key(|&(order, _, _)| order);

    let mut selected = Vec::new();
    let mut selected_bytes = 0u64;
    let mut flush_bytes = 0u64;
    let mut flush_count = 0usize;
    for (_, needs_readback, texture) in scored {
        if selected_bytes >= wanted_bytes {
            break;
        }
        let bytes = texture.vram_accounting_size();
        if needs_readback {
            // A single larger texture still has to be evictable.
            if flush_count >= policy.max_flush_count
                || (flush_count > 0 && flush_bytes + bytes > policy.max_flush_bytes)
            {
                continue;
            }
            flush_bytes += bytes;
            flush_count += 1;
        }
        selected_bytes = selected_bytes.saturating_add(bytes);
        selected.push(Arc::clone(texture));
    }
    (selected, selected_bytes)
}

/// Progress of looking for idle textures within one frame.
///
/// Whatever was used too recently stays so until the next frame. Once every
/// cached texture was looked at in vain, doing it again for each lifted texture
/// would only shuffle the list.
#[derive(Clone, Copy, Default)]
struct IdleScan {
    /// Presented frame that the scan belongs to.
    frame: u64,
    /// Idle frames that were asked for.
    min_idle_frames: u64,
    /// Textures that turned out not to be eligible, and were moved to the back.
    ineligible: usize,
}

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
    /// Progress of looking for idle textures to evict.
    idle_scan: IdleScan,
    /// Textures that left the cache while a pool or view still kept them alive.
    orphans: Vec<Arc<Texture<R>>>,
}

impl<R: Renderer> Default for AutoDeleteCache<R> {
    fn default() -> Self {
        Self {
            textures: LruList::new(),
            total_size: 0,
            max_cache_memory_usage: DEFAULT_TEXTURE_SIZE_CAPACITY,
            max_capacity: MAX_CAPACITY,
            idle_scan: IdleScan::default(),
            orphans: Vec::new(),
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
        let very_low_vram = maximum_gpu_memory > 0 && maximum_gpu_memory <= VERY_LOW_VRAM_BYTES;
        let low_vram = maximum_gpu_memory > 0 && maximum_gpu_memory <= 6 * GIB;
        let mid_vram = maximum_gpu_memory > 6 * GIB && maximum_gpu_memory <= 8 * GIB;
        let upper_mid_vram = maximum_gpu_memory > 8 * GIB && maximum_gpu_memory <= 12 * GIB;
        let (scale_factor, min_cap, max_cap, count_cap) = match mode {
            VramUsageMode::Conservative => (
                if very_low_vram {
                    0.18_f32
                } else if low_vram {
                    0.20_f32
                } else {
                    0.25_f32
                },
                CONSERVATIVE_MIN_TEXTURE_SIZE_CAPACITY,
                if very_low_vram {
                    512 * 1024 * 1024
                } else if low_vram {
                    1024 * 1024 * 1024
                } else {
                    1536 * 1024 * 1024
                },
                if very_low_vram { 512 } else { 768 },
            ),
            // Up to 4.5 GiB, more than what `Conservative` gets makes render targets spill
            // into system memory. On 6–8 GiB cards, cap to `min(25% VRAM, 2560 MiB)` with a
            // `2048` count cap; on 9–12 GiB cards (e.g. 11 GiB GTX 1080 Ti / 12 GiB), allow
            // `min(35% VRAM, 3840 MiB)` / `2560` count so active 4K RTs are not evicted
            // prematurely while gigabytes of VRAM remain free. `<= 6 GiB` stays unchanged.
            VramUsageMode::Balanced => (
                if very_low_vram {
                    1.0_f32 / 6.0_f32
                } else if low_vram {
                    0.30_f32
                } else if mid_vram {
                    0.25_f32
                } else if upper_mid_vram {
                    0.35_f32
                } else {
                    0.40_f32
                },
                if very_low_vram {
                    384 * 1024 * 1024
                } else {
                    MIN_TEXTURE_SIZE_CAPACITY
                },
                if very_low_vram {
                    512 * 1024 * 1024
                } else if low_vram {
                    1280 * 1024 * 1024
                } else if mid_vram {
                    2_560 * 1024 * 1024
                } else if upper_mid_vram {
                    3_840 * 1024 * 1024
                } else {
                    4 * GIB
                },
                if very_low_vram {
                    512
                } else if low_vram {
                    1536
                } else if mid_vram {
                    2048
                } else if upper_mid_vram {
                    2560
                } else {
                    3072
                },
            ),
            VramUsageMode::Aggressive => (
                0.60_f32,
                MIN_TEXTURE_SIZE_CAPACITY,
                6 * GIB,
                if low_vram { 2048 } else { 3584 },
            ),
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
    pub(super) fn remove_least_used_texture(&mut self) -> Option<Arc<Texture<R>>> {
        let oldest = self.textures.front().map(Arc::clone)?;

        let accounted = oldest.take_cached_accounting_size();
        self.total_size = self.total_size.saturating_sub(accounted);

        // Execute any deferred GPU-to-GPU copies sourced from this texture and
        // flush GPU-modified data back to guest memory before disposal.
        oldest.synchronize_dependents();
        Self::flush_before_removal(&oldest);

        self.textures.pop_front();
        oldest.set_cache_node(None);

        if oldest.decrement_reference_count() {
            Some(oldest)
        } else {
            self.note_orphan(&oldest);
            None
        }
    }

    /// Flush what the GPU modified and the CPU did not overwrite since then.
    ///
    /// Flushing a view also forgets the modifications of the rest of its storage. With
    /// CPU writes to some of it, that is left to the storage, which lives on for now.
    fn flush_before_removal(texture: &Texture<R>) {
        if !texture.is_view() || !texture.check_modified(false) {
            texture.flush_if_modified();
        }
    }

    /// Remember a texture that keeps its VRAM although it left the cache.
    fn note_orphan(&mut self, texture: &Arc<Texture<R>>) {
        if texture.cache_accounting_size() > 0 {
            self.orphans.push(Arc::clone(texture));
        }
    }

    /// Textures that left the cache since the last call but are still referenced by
    /// a texture pool or a view. The cache no longer accounts for their VRAM, so the
    /// caller has to.
    pub(crate) fn take_orphans(&mut self) -> Vec<Arc<Texture<R>>> {
        std::mem::take(&mut self.orphans)
    }

    /// Evict a storage texture together with its views, whether or not it is in the
    /// cache itself. Texture pools drop their references the next time they are
    /// used, and load the content from guest memory again if they still need it.
    ///
    /// Returns the textures that were disposed right away.
    pub(crate) fn evict_family(&mut self, storage: &Arc<Texture<R>>) -> Vec<Arc<Texture<R>>> {
        self.evict_family_inner(storage, true)
    }

    /// Like [`Self::evict_family`], but discards GPU-modified state instead of
    /// reading back to guest RAM when the caller has already verified a newer
    /// live texture superseded `storage`'s physical memory range.
    pub(crate) fn evict_family_superseded(
        &mut self,
        storage: &Arc<Texture<R>>,
    ) -> Vec<Arc<Texture<R>>> {
        self.evict_family_inner(storage, false)
    }

    fn evict_family_inner(
        &mut self,
        storage: &Arc<Texture<R>>,
        flush_modified: bool,
    ) -> Vec<Arc<Texture<R>>> {
        if flush_modified {
            storage.synchronize_dependents();
            storage.flush_if_modified();
        } else {
            storage.discard_superseded_gpu_modified();
        }
        let mut family = storage.child_views();
        family.push(Arc::clone(storage));
        let mut disposed = Vec::new();
        for texture in family {
            if let Some(node) = texture.cache_node() {
                self.textures.unlink(node);
                self.total_size = self
                    .total_size
                    .saturating_sub(texture.take_cached_accounting_size());
                texture.set_cache_node(None);
                if texture.decrement_reference_count() {
                    disposed.push(texture);
                }
            }
        }
        if !storage.is_disposed() {
            storage.remove_family_from_pools();
        }
        disposed
    }

    /// Add `texture` to the cache and stamp `cur_frame`, protecting recently
    /// used textures (`< min_idle_frames` old) from memory-budget eviction.
    ///
    /// Past `max_capacity` entries, textures idle for
    /// `COUNT_PRESSURE_IDLE_FRAMES` are evicted even if the memory budget has
    /// room. Entries still in use are spared until `HARD_CAPACITY_MULTIPLIER`
    /// times that count: scenes with thousands of small textures would otherwise
    /// destroy and re-upload their working set every frame while most of the
    /// VRAM is free.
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
            let hard_capacity = self.max_capacity.saturating_mul(HARD_CAPACITY_MULTIPLIER);
            let required_idle = if self.textures.len() > hard_capacity {
                0
            } else {
                min_idle_frames.max(COUNT_PRESSURE_IDLE_FRAMES)
            };
            let evicted = self.evict_one_eligible(cur_frame, required_idle);
            if evicted.is_some() {
                return evicted;
            }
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

    /// Add `texture` to the cache WITHOUT overwriting its `last_used_frame`,
    /// preserving its true idle age for TIC-slot overwrites.
    pub fn add_with_frame_preserving_age(
        &mut self,
        texture: &Arc<Texture<R>>,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        let accounted = texture.cache_accounting_size();
        texture.set_cached_accounting_size(accounted);
        self.total_size = self.total_size.saturating_add(accounted);

        texture.increment_reference_count();
        let node = self.textures.push_back(Arc::clone(texture));
        texture.set_cache_node(Some(node));

        if self.textures.len() > self.max_capacity {
            let hard_capacity = self.max_capacity.saturating_mul(HARD_CAPACITY_MULTIPLIER);
            let required_idle = if self.textures.len() > hard_capacity {
                0
            } else {
                min_idle_frames.max(COUNT_PRESSURE_IDLE_FRAMES)
            };
            let evicted = self.evict_one_eligible(cur_frame, required_idle);
            if evicted.is_some() {
                return evicted;
            }
        }
        if self.total_size > self.max_cache_memory_usage
            && self.textures.len() >= MIN_COUNT_FOR_DELETION
        {
            return self.evict_one_eligible(cur_frame, min_idle_frames);
        }
        None
    }

    /// Like [`Self::lift_with_frame`], but preserves `texture.last_used_frame()`
    /// instead of stamping `cur_frame` and leaves cold already-cached entries in
    /// their existing LRU position so overwritten TIC textures stay cold and
    /// evict immediately.
    pub fn lift_with_frame_preserving_age(
        &mut self,
        texture: &Arc<Texture<R>>,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        if let Some(node) = texture.cache_node() {
            if idle_frames(texture, cur_frame) < min_idle_frames {
                self.textures.move_to_back(node);
            }
            if self.total_size > self.max_cache_memory_usage
                && self.textures.len() >= MIN_COUNT_FOR_DELETION
            {
                self.evict_one_eligible(cur_frame, min_idle_frames)
            } else {
                None
            }
        } else {
            self.add_with_frame_preserving_age(texture, cur_frame, min_idle_frames)
        }
    }

    /// Move `texture` to the most-recently-used position and stamp `cur_frame` if it is
    /// cached, which has no other one evicted.
    pub(crate) fn touch(&mut self, texture: &Texture<R>, cur_frame: u64) {
        texture.touch_used_frame(cur_frame);
        if let Some(node) = texture.cache_node() {
            self.textures.move_to_back(node);
        }
    }

    /// The texture that would be evicted next if none of them was in use.
    #[cfg(test)]
    pub(crate) fn least_recently_used(&self) -> Option<&Arc<Texture<R>>> {
        self.textures.front()
    }

    /// How many of `wanted` textures are still worth looking at in search of one
    /// that has been idle for `min_idle_frames` frames.
    fn begin_idle_scan(&mut self, wanted: usize, cur_frame: u64, min_idle_frames: u64) -> usize {
        if min_idle_frames == 0 {
            // Any texture may become eligible at any time.
            return wanted.min(self.textures.len());
        }
        if self.idle_scan.frame != cur_frame || self.idle_scan.min_idle_frames != min_idle_frames {
            self.idle_scan = IdleScan {
                frame: cur_frame,
                min_idle_frames,
                ineligible: 0,
            };
        }
        let unseen = self
            .textures
            .len()
            .saturating_sub(self.idle_scan.ineligible);
        wanted.min(unseen)
    }

    /// Evict at most one non-actively-bound texture that has been idle for at
    /// least `min_idle_frames` frames.
    fn evict_one_eligible(
        &mut self,
        cur_frame: u64,
        min_idle_frames: u64,
    ) -> Option<Arc<Texture<R>>> {
        let max_scan = self.begin_idle_scan(32, cur_frame, min_idle_frames);
        for _ in 0..max_scan {
            let front = self.textures.front().map(Arc::clone)?;
            let age = idle_frames(&front, cur_frame);
            let required_idle = if min_idle_frames > 0 && front.is_astc() {
                min_idle_frames.saturating_mul(3)
            } else {
                min_idle_frames
            };
            if front.is_actively_bound() || (required_idle > 0 && age < required_idle) {
                if let Some(node) = front.cache_node() {
                    self.textures.move_to_back(node);
                }
                self.idle_scan.ineligible += 1;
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
        let max_scan = self.begin_idle_scan(
            max_evict.saturating_mul(4).max(32),
            cur_frame,
            min_idle_frames,
        );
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
            let age = idle_frames(&front, cur_frame);
            let required_idle = if min_idle_frames > 0 && front.is_astc() {
                min_idle_frames.saturating_mul(3)
            } else {
                min_idle_frames
            };
            if front.is_actively_bound() || (required_idle > 0 && age < required_idle) {
                if let Some(node) = front.cache_node() {
                    self.textures.move_to_back(node);
                }
                self.idle_scan.ineligible += 1;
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

        texture.synchronize_dependents();
        if flush {
            Self::flush_before_removal(texture);
        }

        self.textures.unlink(node);
        let accounted = texture.take_cached_accounting_size();
        self.total_size = self.total_size.saturating_sub(accounted);
        texture.set_cache_node(None);

        let disposed = texture.decrement_reference_count();
        if !disposed {
            self.note_orphan(texture);
        }
        disposed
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
        self.orphans.clear();
        drained
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AutoDeleteCache, DEFAULT_TEXTURE_SIZE_CAPACITY, IdleLimits, MAX_FLUSH_BYTES_PER_TRIM,
        MAX_FLUSH_COUNT_PER_TRIM, MIN_PRESSURE_IDLE_FRAMES, MIN_READ_BACK_BYTES,
        MIN_TEXTURE_SIZE_CAPACITY, READ_BACK_IDLE_FRAMES, select_coldest, select_coldest_by_tier,
    };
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
    fn touch_only_reorders_cached_textures() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let [a, b, other] = [0; 3].map(|_| make_texture(0x1000));
        cache.add(&a);
        cache.add(&b);
        for texture in [&a, &other] {
            cache.touch(texture, 7);
            assert_eq!(texture.last_used_frame(), 7);
        }
        assert!(other.cache_node().is_none());
        assert_eq!(a.reference_count(), 1);
        assert_eq!(cache.len(), 2);
        assert!(Arc::ptr_eq(cache.least_recently_used().unwrap(), &b));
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
    fn count_limit_spares_textures_in_use_until_hard_capacity() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        cache.max_capacity = 8;

        // A working set larger than the soft limit, all used this frame.
        let working_set: Vec<_> = (0..16).map(|_| make_texture(0x1000)).collect();
        for tex in &working_set {
            cache.add_with_frame(tex, 100, 8);
        }
        assert!(
            working_set.iter().all(|t| t.cache_node().is_some()),
            "count pressure must not evict textures in use while VRAM is free"
        );

        // Once they have been idle long enough the soft limit applies again.
        let later = make_texture(0x1000);
        cache.add_with_frame(&later, 100 + super::COUNT_PRESSURE_IDLE_FRAMES, 8);
        assert_eq!(cache.len(), 16);
        assert!(later.cache_node().is_some());

        // The hard limit holds even when nothing is idle.
        for _ in 0..64 {
            cache.add_with_frame(&make_texture(0x1000), 1_000, 8);
        }
        assert!(cache.len() <= 8 * super::HARD_CAPACITY_MULTIPLIER);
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

        // 4 GiB discrete GPUs keep both Balanced and Conservative <= 512 MiB so
        // `auto_del + samp_lru` leaves ample headroom inside ~3.4 GiB usable VRAM.
        let gpu_4g = 4 * 1024 * 1024 * 1024u64;
        let cpu_16g = 16 * 1024 * 1024 * 1024u64;
        c.initialize_with_mode(gpu_4g, cpu_16g, VramUsageMode::Conservative);
        b.initialize_with_mode(gpu_4g, cpu_16g, VramUsageMode::Balanced);
        assert!(c.max_cache_memory_usage <= 512 * 1024 * 1024);
        assert_eq!(b.max_cache_memory_usage, c.max_cache_memory_usage);
        assert_eq!(b.max_capacity, c.max_capacity);
    }

    #[test]
    fn balanced_budget_only_shrinks_on_very_low_vram() {
        use crate::graphics_config::VramUsageMode::{Aggressive, Balanced, HighEnd};
        let budget = |gpu_mib: u64, mode| {
            let mut cache = AutoDeleteCache::<MockRenderer>::new();
            cache.initialize_with_mode(gpu_mib * MIB, 16 * 1024 * MIB, mode);
            (cache.max_cache_memory_usage() / MIB, cache.max_capacity)
        };
        // What the driver leaves of a GTX 1650, and all of it.
        assert_eq!(budget(3300, Balanced), (512, 512));
        assert_eq!(budget(4096, Balanced), (512, 512));
        // A sixth in between the limits.
        assert_eq!(budget(2700, Balanced), (450, 512));
        assert_eq!(budget(2048, Balanced), (384, 512));

        // 4.5 GiB is the last size that this applies to; <= 6 GiB stays unchanged.
        assert_eq!(budget(4608, Balanced), (512, 512));
        assert_eq!(budget(4609, Balanced), (1280, 1536));
        assert_eq!(budget(6144, Balanced), (1280, 1536));
        // 6-8 GiB cards cap Balanced AutoDeleteCache to `min(25% VRAM, 2560 MiB)` / `2048` count;
        // 9-12 GiB cards (e.g. 11 GiB GTX 1080 Ti / 12 GiB) allow `min(35% VRAM, 3840 MiB)` / `2560`.
        assert_eq!(budget(8192, Balanced), (2048, 2048));
        assert_eq!(budget(11264, Balanced), (3840, 2560));
        assert_eq!(budget(12288, Balanced), (3840, 2560));
        assert_eq!(budget(16384, Balanced), (4096, 3072));

        // The modes that are meant to use more VRAM still do.
        assert_eq!(budget(4096, Aggressive), (2457, 2048));
        assert_eq!(budget(4096, HighEnd), (3072, 4096));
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
    fn fruitless_idle_scan_is_not_repeated_within_a_frame() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let textures: Vec<_> = (0..40).map(|_| make_texture(64 * 1024 * 1024)).collect();
        for tex in &textures {
            cache.add_with_frame(tex, 100, 8);
        }
        assert_eq!(cache.len(), 40, "everything was used this frame");
        assert!(cache.total_size() > cache.max_cache_memory_usage());

        // One call looks at all of them, after which the order stays as it is.
        assert!(cache.evict_over_budget_idle(16, 101, 8).is_empty());
        cache.lift_with_frame(&textures[0], 101, 8);
        let oldest = Arc::clone(cache.iter().next().unwrap());
        for _ in 0..4 {
            assert!(cache.evict_over_budget_idle(16, 101, 8).is_empty());
            assert!(Arc::ptr_eq(cache.iter().next().unwrap(), &oldest));
        }

        // Later frames look again, and evict what became idle.
        assert!(!cache.evict_over_budget_idle(16, 108, 8).is_empty());
        assert!(textures[0].cache_node().is_some(), "used in frame 101");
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

    #[test]
    fn textures_of_bound_direct_arrays_are_not_idle() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let textures: Vec<_> = (0..20)
            .map(|_| make_used_texture(make_info(), 64 * MIB, 1))
            .collect();
        for tex in &textures {
            cache.add(tex);
        }
        let (bound, others) = textures.split_at(10);
        for tex in bound {
            tex.touch_direct_bind_frame(100);
        }
        let (selected, _) = select_coldest(textures.iter(), u64::MAX, 101, &SPILLING);
        assert_eq!(selected.len(), others.len());

        assert_eq!(cache.evict_to_target_idle(0, 64, 102, 60).len(), 10);
        assert!(bound.iter().all(|tex| tex.cache_node().is_some()));
        assert!(others.iter().all(|tex| tex.cache_node().is_none()));
        // They are once it is no longer bound.
        assert!(!cache.evict_to_target_idle(0, 64, 160, 60).is_empty());
    }

    #[test]
    fn bound_direct_arrays_keep_no_superseded_textures() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let textures: Vec<_> = (0..20)
            .map(|_| make_used_texture(make_info(), 64 * MIB, 1))
            .collect();
        for tex in &textures {
            cache.add(tex);
            tex.touch_direct_bind_frame(100);
        }
        let (superseded, others) = textures.split_at(5);
        for tex in superseded {
            tex.mark_superseded();
        }
        let (selected, _) = select_coldest(textures.iter(), u64::MAX, 101, &SPILLING);
        assert_eq!(selected.len(), superseded.len());

        assert_eq!(cache.evict_to_target_idle(0, 64, 101, 60).len(), 5);
        assert!(superseded.iter().all(|tex| tex.cache_node().is_none()));
        assert!(others.iter().all(|tex| tex.cache_node().is_some()));

        // Callers may find out that newer textures replaced one that is not marked.
        let ctx = make_test_gpu_context();
        ctx.set_gpu_thread();
        let rendered = Texture::new(
            Arc::new(ctx),
            Arc::new(make_test_physical_memory(0x10000)),
            make_info(),
            SizeInfo::new_linear((64 * MIB) as i32),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Undesired,
        );
        rendered.initialize_group(false, false);
        rendered.signal_modified();
        rendered.touch_used_frame(1);
        rendered.touch_direct_bind_frame(100);
        for is_superseded in [false, true] {
            let (selected, _) = super::select_coldest_with_policy(
                [&rendered].into_iter(),
                u64::MAX,
                101,
                std::slice::from_ref(&SPILLING),
                false,
                super::EvictionPolicy::STANDARD,
                |_| is_superseded,
            );
            assert_eq!(selected.len(), usize::from(is_superseded));
        }
    }

    #[test]
    fn policies_for_direct_bindless_textures_go_by_their_last_use() {
        const FRAME: u64 = super::SPILL_DIRECT_BINDLESS_IDLE_FRAMES;
        let bindless = make_used_texture(make_info(), 64 * MIB, 0);
        bindless.increment_pool_reference(0x1000, 0, 0x1000, std::sync::Weak::new());
        bindless.inc_direct_bindless_ref();

        let policy = super::EvictionPolicy {
            direct_bindless_min_idle: Some(FRAME),
            ..super::EvictionPolicy::SPILL
        };
        for (policy, frame, expected) in [
            (policy, FRAME - 1, 0),
            (policy, FRAME, 1),
            (super::EvictionPolicy::SPILL, FRAME, 0),
        ] {
            // The array is bound in each frame.
            bindless.touch_direct_bind_frame(frame);
            let (selected, _) = super::select_coldest_with_policy(
                [&bindless].into_iter(),
                u64::MAX,
                frame,
                std::slice::from_ref(&SPILLING),
                false,
                policy,
                |_| false,
            );
            assert_eq!(selected.len(), expected, "frame {frame}");
        }
    }

    const MIB: u64 = 1024 * 1024;
    /// Limits used while VRAM spills into system memory.
    const SPILLING: IdleLimits = IdleLimits {
        render_target: 4,
        sampled: 20,
        astc: 120,
        max_reload_doublings: 1,
    };

    /// A texture that was last used in `frame`, on a context with host capabilities.
    fn make_used_texture(info: TextureInfo, bytes: u64, frame: u64) -> Arc<Texture<MockRenderer>> {
        let ctx = make_test_gpu_context();
        ctx.set_gpu_thread();
        let tex = Texture::new(
            Arc::new(ctx),
            Arc::new(make_test_physical_memory(0x10000)),
            info,
            SizeInfo::new_linear(bytes as i32),
            MultiRange::single(0x1000, bytes),
            TextureScaleMode::Undesired,
        );
        tex.touch_used_frame(frame);
        tex
    }

    #[test]
    fn select_coldest_keeps_textures_longer_that_were_loaded_again() {
        // All of them went unused for 10 frames.
        let textures: Vec<_> = [0, 1, 2, u8::MAX]
            .into_iter()
            .map(|reloads| {
                let tex = make_used_texture(make_info(), 32 * MIB, 90);
                tex.set_eviction_reloads(reloads);
                tex
            })
            .collect();
        let selected = |frame: u64, max_reload_doublings: u8| {
            let limits = IdleLimits {
                max_reload_doublings,
                ..SPILLING
            };
            let (selected, _) = select_coldest(textures.iter(), u64::MAX, frame, &limits);
            textures
                .iter()
                .map(|tex| selected.iter().any(|other| Arc::ptr_eq(tex, other)))
                .collect::<Vec<_>>()
        };
        // The limit is 4 frames, then 8, 16 and 32.
        assert_eq!(selected(100, 3), [true, true, false, false]);
        assert_eq!(selected(106, 3), [true, true, true, false]);
        assert_eq!(selected(121, 3), [true, true, true, false]);
        assert_eq!(selected(122, 3), [true; 4]);
        assert_eq!(selected(100, 1), [true; 4]);
        assert_eq!(selected(97, 0), [true; 4]);
    }

    #[test]
    fn select_coldest_never_picks_the_live_working_set() {
        let textures: Vec<_> = (0..8)
            .map(|age| make_used_texture(make_info(), 32 * MIB, 100 - age))
            .collect();
        // Even limits of zero protect the current frame and the three before it.
        let limits = IdleLimits {
            render_target: 0,
            sampled: 0,
            astc: 0,
            max_reload_doublings: 0,
        };
        let (selected, bytes) = select_coldest(textures.iter(), u64::MAX, 100, &limits);
        assert_eq!(selected.len(), 4);
        assert_eq!(bytes, 4 * 32 * MIB);
        assert!(
            selected
                .iter()
                .all(|t| 100 - t.last_used_frame() >= MIN_PRESSURE_IDLE_FRAMES)
        );
    }

    #[test]
    fn select_coldest_prefers_large_textures_and_stops_at_the_goal() {
        let small: Vec<_> = (0..64)
            .map(|_| make_used_texture(make_info(), 256 * 1024, 50))
            .collect();
        let tiny = make_used_texture(make_info(), 4096, 0);
        let large = make_used_texture(make_info(), 144 * MIB, 80);
        let all = || small.iter().chain([&tiny, &large]);

        let (selected, bytes) = select_coldest(all(), 100 * MIB, 100, &SPILLING);
        assert_eq!(selected.len(), 1, "one large texture covers the goal");
        assert!(Arc::ptr_eq(&selected[0], &large));
        assert_eq!(bytes, 144 * MIB);

        let (selected, _) = select_coldest(all(), u64::MAX, 100, &SPILLING);
        assert!(
            !selected.iter().any(|t| Arc::ptr_eq(t, &tiny)),
            "reloading a tiny texture is not worth it"
        );
    }

    #[test]
    fn select_coldest_keeps_expensive_reloads_longer() {
        let mut astc_info = make_info();
        astc_info.format_info = FormatInfo::new(Format::Astc8x8Unorm, 8, 8, 16, 4);
        let render_target = make_used_texture(make_info(), 8 * MIB, 90);
        let sampled = make_used_texture(make_info(), 8 * MIB, 90);
        sampled.mark_sampler_owned();
        let astc = make_used_texture(astc_info, 8 * MIB, 10);
        astc.mark_sampler_owned();
        let all = [&render_target, &sampled, &astc];

        // Idle for 10, 10 and 90 frames.
        let (selected, _) = select_coldest(all.into_iter(), u64::MAX, 100, &SPILLING);
        assert_eq!(selected.len(), 1);
        assert!(Arc::ptr_eq(&selected[0], &render_target));

        // Idle for 40, 40 and 120 frames.
        let (selected, _) = select_coldest(all.into_iter(), u64::MAX, 130, &SPILLING);
        assert_eq!(selected.len(), 3);
    }

    /// A render target in `cache` that the GPU drew to, last used in `frame`.
    fn add_drawn_texture(
        cache: &mut AutoDeleteCache<MockRenderer>,
        bytes: u64,
        frame: u64,
    ) -> Arc<Texture<MockRenderer>> {
        let ctx = make_test_gpu_context();
        ctx.set_gpu_thread();
        let tex = Texture::new(
            Arc::new(ctx),
            Arc::new(make_test_physical_memory(0x10000)),
            make_info(),
            SizeInfo::new_linear(bytes as i32),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Undesired,
        );
        tex.initialize_group(false, false);
        cache.add(&tex);
        tex.signal_modified();
        assert!(tex.is_gpu_modified());
        tex.touch_used_frame(frame);
        tex
    }

    /// Each texture that has to be read back stalls on the GPU, so one trim must not do
    /// that to many of them, no matter how much VRAM is missing.
    #[test]
    fn one_trim_reads_back_few_textures() {
        let select = |sizes: &[u64]| {
            let mut cache = AutoDeleteCache::<MockRenderer>::new();
            for &bytes in sizes {
                add_drawn_texture(&mut cache, bytes, 0);
            }
            // Those that only have to be dropped are not limited.
            let clean: Vec<_> = (0..4)
                .map(|_| make_used_texture(make_info(), MIB, 0))
                .collect();
            let all = cache.iter().chain(&clean);
            let (selected, _) = select_coldest(all, u64::MAX, 1_000, &SPILLING);
            let mut read_back: Vec<_> = selected
                .iter()
                .filter(|t| t.is_gpu_modified())
                .map(|t| t.cache_accounting_size() / MIB)
                .collect();
            assert_eq!(selected.len() - read_back.len(), clean.len());
            read_back.sort_unstable();
            read_back
        };

        assert_eq!(MAX_FLUSH_COUNT_PER_TRIM, 2);
        assert_eq!(MAX_FLUSH_BYTES_PER_TRIM, 32 * MIB);
        assert_eq!(select(&[2 * MIB; 5]), [2, 2]);
        assert_eq!(select(&[16 * MIB; 3]), [16, 16], "32 MiB");
        // The largest one comes first, and smaller ones only join it below 32 MiB.
        assert_eq!(select(&[24 * MIB, 16 * MIB, 8 * MIB]), [8, 24]);
        assert_eq!(select(&[64 * MIB, 48 * MIB, MIB]), [64], "a single one");
    }

    /// Limits that are tried ahead of `SPILLING`.
    const PATIENT: IdleLimits = IdleLimits {
        render_target: 200,
        sampled: 200,
        astc: 1800,
        max_reload_doublings: 1,
    };

    /// One trim evicts from several tiers in one go, so what it reads back has to be
    /// limited across all of them: two per tier would be four stalls in a row.
    #[test]
    fn a_trim_with_two_tiers_reads_back_as_few_textures_as_one() {
        // Idle for 1000 frames, and for 150, which only the second tier accepts.
        let select = |old: &[u64], recent: &[u64]| {
            let mut cache = AutoDeleteCache::<MockRenderer>::new();
            for &bytes in old {
                add_drawn_texture(&mut cache, bytes, 0);
            }
            for &bytes in recent {
                add_drawn_texture(&mut cache, bytes, 850);
            }
            let clean = make_used_texture(make_info(), MIB, 850);
            let all = || cache.iter().chain([&clean]);
            let tiers = [PATIENT, SPILLING];
            let (selected, bytes) = select_coldest_by_tier(all(), u64::MAX, 1_000, &tiers, false);

            let read_back: Vec<_> = selected
                .iter()
                .filter(|t| t.is_gpu_modified())
                .map(|t| (t.last_used_frame(), t.cache_accounting_size() / MIB))
                .collect();
            assert!(read_back.len() <= MAX_FLUSH_COUNT_PER_TRIM);
            let read_back_bytes: u64 = read_back.iter().map(|&(_, mib)| mib * MIB).sum();
            assert!(read_back.len() == 1 || read_back_bytes <= MAX_FLUSH_BYTES_PER_TRIM);
            assert!(
                selected.iter().any(|t| Arc::ptr_eq(t, &clean)),
                "not limited"
            );
            assert_eq!(bytes, read_back_bytes + MIB);

            // Each tier by itself would have read back as many again.
            let one_by_one: usize = tiers
                .iter()
                .map(|limits| {
                    let (selected, _) = select_coldest(all(), u64::MAX, 1_000, limits);
                    selected.iter().filter(|t| t.is_gpu_modified()).count()
                })
                .sum();
            (read_back, one_by_one)
        };

        let two = 2 * MIB;
        assert_eq!(select(&[two; 3], &[two; 3]), (vec![(0, 2), (0, 2)], 4));
        // What the first tier leaves of the count and of the bytes is for the second.
        assert_eq!(select(&[two], &[two; 3]), (vec![(0, 2), (850, 2)], 3));
        assert_eq!(select(&[], &[two; 3]).0, [(850, 2), (850, 2)]);
        assert_eq!(
            select(&[24 * MIB], &[16 * MIB, 8 * MIB]).0,
            [(0, 24), (850, 8)]
        );
        assert_eq!(select(&[64 * MIB], &[two; 2]).0, [(0, 64)]);
    }

    /// The order of tiers comes first, and that of the scores applies within each.
    #[test]
    fn tiers_are_evicted_one_after_the_other() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let drawn = add_drawn_texture(&mut cache, 8 * MIB, 700);
        let dropped = make_used_texture(make_info(), 8 * MIB, 700);
        let warm_drawn = add_drawn_texture(&mut cache, 144 * MIB, 860);
        let warm = make_used_texture(make_info(), 144 * MIB, 900);
        let all = [&warm_drawn, &warm, &drawn, &dropped];
        let select = |wanted: u64| {
            let tiers = [PATIENT, SPILLING];
            let (selected, _) =
                select_coldest_by_tier(all.into_iter(), wanted, 1_000, &tiers, false);
            selected
                .iter()
                .map(|t| all.iter().position(|other| Arc::ptr_eq(t, other)).unwrap())
                .collect::<Vec<_>>()
        };
        // Those in use a moment ago are much larger, but only go once they have to.
        assert_eq!(select(1), [3]);
        assert_eq!(select(16 * MIB), [3, 2]);
        assert_eq!(select(17 * MIB), [3, 2, 1]);
        // 144 MiB on top of 8 MiB are more than one trim may read back.
        assert_eq!(select(u64::MAX), [3, 2, 1]);
        drop(cache.evict_family(&drawn));
        drawn.touch_used_frame(1_000);
        assert_eq!(select(u64::MAX), [3, 1, 0]);

        let none = select_coldest_by_tier(all.into_iter(), u64::MAX, 1_000, &[], false);
        assert!(none.0.is_empty());
    }

    /// However much larger and colder they are, but only within the same tier.
    #[test]
    fn clean_first_reads_back_only_what_dropping_does_not_cover() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let drawn = add_drawn_texture(&mut cache, 24 * MIB, 0);
        let clean = make_used_texture(make_info(), 2 * MIB, 790);
        let cooler = make_used_texture(make_info(), 2 * MIB, 780);
        let warm = make_used_texture(make_info(), 2 * MIB, 900);
        let all = [&drawn, &clean, &cooler, &warm];
        let select = |wanted: u64, clean_first| {
            let tiers = [PATIENT, SPILLING];
            let (selected, _) =
                select_coldest_by_tier(all.into_iter(), wanted, 1_000, &tiers, clean_first);
            selected
                .iter()
                .map(|t| all.iter().position(|other| Arc::ptr_eq(t, other)).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(select(4 * MIB, false), [0]);
        assert_eq!(select(4 * MIB, true), [2, 1]);
        assert_eq!(select(5 * MIB, true), [2, 1, 0]);
        assert_eq!(select(u64::MAX, true), [2, 1, 0, 3]);
    }

    #[test]
    fn drawn_textures_are_evicted_after_those_that_can_just_be_dropped() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let drawn = add_drawn_texture(&mut cache, 8 * MIB, 0);
        let clean = make_used_texture(make_info(), 8 * MIB, 0);
        let all = [&drawn, &clean];

        // Idle for 1000 frames against 126 and 124, which is a little less and a little
        // more than 8 times as long.
        for (last_used, coldest) in [(874, &clean), (876, &drawn)] {
            clean.touch_used_frame(last_used);
            let (selected, _) = select_coldest(all.into_iter(), 8 * MIB, 1_000, &SPILLING);
            assert_eq!(selected.len(), 1);
            assert!(Arc::ptr_eq(&selected[0], coldest), "{last_used}");
        }
        let (selected, _) = select_coldest(all.into_iter(), 16 * MIB, 1_000, &SPILLING);
        assert_eq!(selected.len(), 2, "both once that is not enough");
    }

    /// Waiting for the GPU costs far more than what a small texture frees.
    #[test]
    fn small_textures_are_not_read_back_to_free_vram() {
        for (bytes, is_evictable) in [
            (MIN_READ_BACK_BYTES - 4096, false),
            (MIN_READ_BACK_BYTES, true),
        ] {
            let ctx = make_test_gpu_context();
            ctx.set_gpu_thread();
            let tex = Texture::new(
                Arc::new(ctx),
                Arc::new(make_test_physical_memory(0x10000)),
                make_info(),
                SizeInfo::new_linear(bytes as i32),
                MultiRange::single(0x1000, 0x1000),
                TextureScaleMode::Undesired,
            );
            tex.initialize_group(false, false);
            let mut cache = AutoDeleteCache::<MockRenderer>::new();
            cache.add(&tex);
            let count = || {
                select_coldest([&tex].into_iter(), u64::MAX, 1_000, &SPILLING)
                    .0
                    .len()
            };
            assert_eq!(count(), 1, "guest memory has the same content");
            tex.signal_modified();
            assert!(tex.is_gpu_modified());
            assert_eq!(count(), usize::from(is_evictable), "{bytes} bytes");
            tex.touch_used_frame(1_000 - READ_BACK_IDLE_FRAMES + 1);
            assert_eq!(count(), 0, "it is likely to be used again");
        }
    }

    #[test]
    fn astc_textures_are_evicted_after_others_of_the_same_size() {
        let mut astc_info = make_info();
        astc_info.format_info = FormatInfo::new(Format::Astc8x8Unorm, 8, 8, 16, 4);
        let astc = make_used_texture(astc_info, 8 * MIB, 0);
        astc.mark_sampler_owned();
        let sampled = make_used_texture(make_info(), 8 * MIB, 850);
        sampled.mark_sampler_owned();
        let all = [&astc, &sampled];

        // Idle for 1000 and 150 frames, both beyond their limit.
        let (selected, _) = select_coldest(all.into_iter(), u64::MAX, 1000, &SPILLING);
        assert_eq!(selected.len(), 2);
        assert!(Arc::ptr_eq(&selected[0], &sampled));
        assert!(Arc::ptr_eq(&selected[1], &astc));
        let (selected, bytes) = select_coldest(all.into_iter(), 8 * MIB, 1000, &SPILLING);
        assert_eq!(selected.len(), 1, "the other one covers the goal");
        assert!(Arc::ptr_eq(&selected[0], &sampled));
        assert_eq!(bytes, 8 * MIB);

        // An ASTC texture that has been idle for more than 24 times as long still goes
        // first, so that none of them stays forever: here 1000 frames against 42 and 41.
        for (last_used, coldest) in [(958, &sampled), (959, &astc)] {
            sampled.touch_used_frame(last_used);
            let (selected, _) = select_coldest(all.into_iter(), 8 * MIB, 1000, &SPILLING);
            assert_eq!(selected.len(), 1);
            assert!(Arc::ptr_eq(&selected[0], coldest));
        }
    }

    #[test]
    fn bound_and_direct_bindless_textures_are_never_cold() {
        let bound = make_used_texture(make_info(), 64 * MIB, 0);
        bound.signal_modifying(true);
        let bindless = make_used_texture(make_info(), 64 * MIB, 0);
        bindless.increment_pool_reference(0x1000, 0, 0x1000, std::sync::Weak::new());
        bindless.inc_direct_bindless_ref();
        let all = [&bound, &bindless];
        let (selected, _) = select_coldest(all.into_iter(), u64::MAX, 1_000, &SPILLING);
        assert!(selected.is_empty());

        bound.signal_modifying(false);
        let (selected, _) = select_coldest(all.into_iter(), u64::MAX, 1_000, &SPILLING);
        assert_eq!(selected.len(), 1, "no longer bound");

        // `EvictionPolicy::SPILL` keeps `direct_bindless_min_idle: None` so live
        // direct-bindless slots are never destructively evicted via `remove_from_pools()`
        // into a 92.5% immediate reload death spiral in `scan_populated_direct_ref_presynced`.
        assert_eq!(super::EvictionPolicy::SPILL.direct_bindless_min_idle, None);
        let (spill_sel, _) = super::select_coldest_with_policy(
            [&bindless].into_iter(),
            u64::MAX,
            10_000,
            std::slice::from_ref(&SPILLING),
            false,
            super::EvictionPolicy::SPILL,
            |_| false,
        );
        assert!(
            spill_sel.is_empty(),
            "EvictionPolicy::SPILL must never evict direct_bindless_pinned textures"
        );

        // An explicit caller policy opting into `direct_bindless_min_idle` still
        // respects the idle threshold.
        let explicit_direct_policy = super::EvictionPolicy {
            direct_bindless_min_idle: Some(super::SPILL_DIRECT_BINDLESS_IDLE_FRAMES),
            ..super::EvictionPolicy::SPILL
        };
        let (direct_sel, _) = super::select_coldest_with_policy(
            [&bindless].into_iter(),
            u64::MAX,
            super::SPILL_DIRECT_BINDLESS_IDLE_FRAMES - 1,
            std::slice::from_ref(&SPILLING),
            false,
            explicit_direct_policy,
            |_| false,
        );
        assert!(direct_sel.is_empty());
        let (direct_sel, _) = super::select_coldest_with_policy(
            [&bindless].into_iter(),
            u64::MAX,
            super::SPILL_DIRECT_BINDLESS_IDLE_FRAMES,
            std::slice::from_ref(&SPILLING),
            false,
            explicit_direct_policy,
            |_| false,
        );
        assert_eq!(direct_sel.len(), 1);

        // Dropping the direct-bindless ref unpins it under standard policy too.
        bindless.dec_direct_bindless_ref();
        let (selected, _) = select_coldest([&bindless].into_iter(), u64::MAX, 1_000, &SPILLING);
        assert_eq!(selected.len(), 1, "no longer pinned in any bindless array");
    }

    #[test]
    fn multisampled_content_is_only_dropped_when_nothing_refers_to_it() {
        let mut info = make_info();
        info.target = Target::Texture2DMultisample;
        info.samples_in_x = 2;
        info.samples_in_y = 2;
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let tex = make_used_texture(info, 64 * MIB, 0);
        cache.add(&tex);

        let count = |cache: &AutoDeleteCache<MockRenderer>, frame| {
            select_coldest(cache.iter(), u64::MAX, frame, &SPILLING)
                .0
                .len()
        };
        assert_eq!(count(&cache, 59), 0, "it cannot be restored");
        assert_eq!(count(&cache, 60), 1);
        // A texture pool may still sample it.
        tex.increment_reference_count();
        assert_eq!(count(&cache, 1_000), 0);
    }

    #[test]
    fn evict_family_releases_cold_render_targets() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let cold = make_used_texture(make_info(), 64 * MIB, 10);
        let hot = make_used_texture(make_info(), 64 * MIB, 99);
        cache.add(&cold);
        cache.add(&hot);

        let (selected, _) = select_coldest(cache.iter(), u64::MAX, 100, &SPILLING);
        assert_eq!(selected.len(), 1);
        let disposed = cache.evict_family(&selected[0]);
        assert_eq!(disposed.len(), 1);
        assert!(cold.is_disposed());
        assert!(!hot.is_disposed());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_size(), 64 * MIB);
    }

    #[test]
    fn evicted_textures_that_stay_alive_are_reported() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        let tex = make_texture(0x1000);
        cache.add(&tex);
        tex.increment_reference_count(); // e.g. a texture pool slot
        assert!(cache.evict_to_target(0, 1).is_empty());
        assert!(
            cache.take_orphans().is_empty(),
            "a handful of textures is always kept"
        );

        assert!(!cache.remove(&tex, false), "still referenced");
        let orphans = cache.take_orphans();
        assert_eq!(orphans.len(), 1);
        assert!(Arc::ptr_eq(&orphans[0], &tex));
        assert!(cache.take_orphans().is_empty(), "reported once");
    }

    #[test]
    fn superseded_pooled_rt_evicts_fast_while_live_pooled_rt_skips_readback() {
        let ctx = make_test_gpu_context();
        ctx.set_gpu_thread();
        let pooled_rt = Texture::new(
            Arc::new(ctx),
            Arc::new(make_test_physical_memory(0x10000)),
            make_info(),
            SizeInfo::new_linear((8 * MIB) as i32),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Undesired,
        );
        pooled_rt.initialize_group(false, false);
        pooled_rt.signal_modified();
        pooled_rt.touch_used_frame(100);
        assert!(pooled_rt.cache_node().is_none());
        assert!(pooled_rt.is_gpu_modified());

        let limits = IdleLimits {
            render_target: 12,
            sampled: 90,
            astc: 600,
            max_reload_doublings: 3,
        };

        // Superseded pooled GPU-modified RT waits MIN_PRESSURE_IDLE_FRAMES (4), then drops
        // with zero readback without waiting for `limits.render_target` (12), under both
        // `STANDARD` and `SEVERE`.
        for policy in [
            super::EvictionPolicy::STANDARD,
            super::EvictionPolicy::SEVERE,
        ] {
            let (early, _) = super::select_coldest_with_policy(
                [&pooled_rt].into_iter(),
                u64::MAX,
                100 + super::MIN_PRESSURE_IDLE_FRAMES - 1,
                std::slice::from_ref(&limits),
                false,
                policy,
                |_| true,
            );
            assert!(early.is_empty());

            let (superseded_sel, bytes) = super::select_coldest_with_policy(
                [&pooled_rt].into_iter(),
                u64::MAX,
                100 + super::MIN_PRESSURE_IDLE_FRAMES,
                std::slice::from_ref(&limits),
                false,
                policy,
                |_| true,
            );
            assert_eq!(superseded_sel.len(), 1);
            assert_eq!(bytes, 8 * MIB);
        }

        // Under `STANDARD` (`allow_pooled_modified: false`), a live (non-superseded)
        // pooled GPU-modified RT skips readback even after long idle.
        let (standard_live, _) = super::select_coldest_with_policy(
            [&pooled_rt].into_iter(),
            u64::MAX,
            10_000,
            std::slice::from_ref(&limits),
            false,
            super::EvictionPolicy::STANDARD,
            |_| false,
        );
        assert!(
            standard_live.is_empty(),
            "STANDARD policy (`allow_pooled_modified: false`) must protect live pooled GPU-modified RT"
        );

        // Under `HEADROOM`, `SEVERE`, and `SPILL` (`allow_pooled_modified: true`), a cold
        // live pooled GPU-modified RT stays protected until its policy's `read_back_idle_frames`
        // threshold and then becomes evictable for async readback (`FlushSource::VramEvict`).
        for (policy, expected_idle) in [
            (
                super::EvictionPolicy::HEADROOM,
                super::READ_BACK_IDLE_FRAMES,
            ),
            (
                super::EvictionPolicy::SEVERE,
                super::SEVERE_READ_BACK_IDLE_FRAMES,
            ),
            (
                super::EvictionPolicy::SPILL,
                super::SPILL_READ_BACK_IDLE_FRAMES,
            ),
        ] {
            assert!(policy.allow_pooled_modified);
            assert_eq!(policy.read_back_idle_frames, expected_idle);
            let (before, _) = super::select_coldest_with_policy(
                [&pooled_rt].into_iter(),
                u64::MAX,
                100 + expected_idle - 1,
                std::slice::from_ref(&limits),
                false,
                policy,
                |_| false,
            );
            assert!(
                before.is_empty(),
                "live pooled RT must wait {expected_idle} idle frames before readback"
            );
            let (ready, bytes) = super::select_coldest_with_policy(
                [&pooled_rt].into_iter(),
                u64::MAX,
                100 + expected_idle,
                std::slice::from_ref(&limits),
                false,
                policy,
                |_| false,
            );
            assert_eq!(
                ready.len(),
                1,
                "live pooled RT must become evictable at {expected_idle} idle frames"
            );
            assert_eq!(bytes, 8 * MIB);
        }
    }

    #[test]
    fn headroom_and_severe_policies_enforce_raised_async_flush_caps() {
        let select_for = |policy: super::EvictionPolicy, sizes: &[u64], superseded: bool| {
            let mut cache = AutoDeleteCache::<MockRenderer>::new();
            for &bytes in sizes {
                add_drawn_texture(&mut cache, bytes, 0);
            }
            let (selected, bytes) = super::select_coldest_with_policy(
                cache.iter(),
                u64::MAX,
                1_000,
                std::slice::from_ref(&SPILLING),
                false,
                policy,
                |_| superseded,
            );
            (selected.len(), bytes)
        };

        // Headroom: up to 8 RTs / 64 MiB per trim.
        assert_eq!(
            select_for(super::EvictionPolicy::HEADROOM, &[4 * MIB; 12], false),
            (super::HEADROOM_MAX_FLUSH_COUNT_PER_TRIM, 8 * 4 * MIB)
        );
        assert_eq!(
            select_for(super::EvictionPolicy::HEADROOM, &[16 * MIB; 8], false),
            (4, super::HEADROOM_MAX_FLUSH_BYTES_PER_TRIM)
        );

        // Severe & Spill: up to 16 RTs / 128 MiB per trim.
        for policy in [super::EvictionPolicy::SEVERE, super::EvictionPolicy::SPILL] {
            assert_eq!(
                select_for(policy, &[4 * MIB; 24], false),
                (super::SEVERE_MAX_FLUSH_COUNT_PER_TRIM, 16 * 4 * MIB)
            );
            assert_eq!(
                select_for(policy, &[16 * MIB; 12], false),
                (8, super::SEVERE_MAX_FLUSH_BYTES_PER_TRIM)
            );
            // Superseded RTs bypass the readback trim cap completely.
            assert_eq!(select_for(policy, &[16 * MIB; 20], true), (20, 320 * MIB));
        }
    }

    #[test]
    fn severe_policy_reduces_readback_penalty_for_non_sampler_cold_rts() {
        let mut cache = AutoDeleteCache::<MockRenderer>::new();
        // Cold non-sampler RT (8 MiB, idle 200 frames).
        let cold_rt = add_drawn_texture(&mut cache, 8 * MIB, 800);
        assert!(!cold_rt.is_sampler_owned());

        // Live sampled texture (8 MiB, idle 90 frames) -> score = 8 MiB * 90.
        let sampled = make_used_texture(make_info(), 8 * MIB, 910);
        sampled.mark_sampler_owned();

        // ASTC texture (8 MiB, idle 600 frames) -> score = 8 MiB * 600 / 24 = 8 MiB * 25.
        let mut astc_info = make_info();
        astc_info.format_info = FormatInfo::new(Format::Astc8x8Unorm, 8, 8, 16, 4);
        let astc = make_used_texture(astc_info, 8 * MIB, 400);
        astc.mark_sampler_owned();

        let limits = IdleLimits {
            render_target: 12,
            sampled: 90,
            astc: 600,
            max_reload_doublings: 3,
        };

        // Under STANDARD (`/ 8`), `cold_rt` scores `200 / 8 = 25` vs `sampled = 90`,
        // so `sampled` evicts ahead of `cold_rt`.
        let (std_sel, _) = super::select_coldest_with_policy(
            [&cold_rt, &sampled].into_iter(),
            8 * MIB,
            1_000,
            std::slice::from_ref(&limits),
            false,
            super::EvictionPolicy::STANDARD,
            |_| false,
        );
        assert_eq!(std_sel.len(), 1);
        assert!(Arc::ptr_eq(&std_sel[0], &sampled));

        // Under SEVERE / SPILL (`/ 2`), `cold_rt` scores `200 / 2 = 100` > `sampled = 90`
        // and `astc = 25`, so stale non-sampler RTs evict BEFORE live sampled & ASTC textures.
        for policy in [super::EvictionPolicy::SEVERE, super::EvictionPolicy::SPILL] {
            let (sel, _) = super::select_coldest_with_policy(
                [&cold_rt, &sampled, &astc].into_iter(),
                8 * MIB,
                1_000,
                std::slice::from_ref(&limits),
                false,
                policy,
                |_| false,
            );
            assert_eq!(sel.len(), 1);
            assert!(
                Arc::ptr_eq(&sel[0], &cold_rt),
                "stale non-sampler RT must evict ahead of live sampled/ASTC textures"
            );
        }

        // A sampler-owned GPU-modified texture keeps the `/ 8` divisor under SEVERE.
        let modified_sampled = add_drawn_texture(&mut cache, 8 * MIB, 800);
        modified_sampled.mark_sampler_owned();
        let (sel, _) = super::select_coldest_with_policy(
            [&modified_sampled, &sampled].into_iter(),
            8 * MIB,
            1_000,
            std::slice::from_ref(&limits),
            false,
            super::EvictionPolicy::SEVERE,
            |_| false,
        );
        assert_eq!(sel.len(), 1);
        assert!(Arc::ptr_eq(&sel[0], &sampled));
    }

    #[test]
    fn standard_policy_drops_superseded_pooled_rt_while_protecting_live_pooled_rt() {
        let ctx = make_test_gpu_context();
        ctx.set_gpu_thread();
        let pooled_rt = Texture::new(
            Arc::new(ctx),
            Arc::new(make_test_physical_memory(0x10000)),
            make_info(),
            SizeInfo::new_linear((8 * MIB) as i32),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Undesired,
        );
        pooled_rt.initialize_group(false, false);
        pooled_rt.signal_modified();
        pooled_rt.touch_used_frame(100);
        assert!(pooled_rt.cache_node().is_none());
        assert!(pooled_rt.is_gpu_modified());

        let limits = IdleLimits {
            render_target: 12,
            sampled: 90,
            astc: 600,
            max_reload_doublings: 3,
        };

        // Under `EvictionPolicy::STANDARD` (`SamplerBudget` / `Reclaim`), a live
        // (non-superseded) modified pooled RT stays protected even after long idle.
        assert_eq!(
            super::eviction_score(
                &pooled_rt,
                10_000,
                &limits,
                super::EvictionPolicy::STANDARD,
                false,
            ),
            None,
            "live modified pooled RT must remain protected under STANDARD policy"
        );

        // A superseded modified pooled RT still respects `MIN_PRESSURE_IDLE_FRAMES`.
        assert_eq!(
            super::eviction_score(
                &pooled_rt,
                100 + MIN_PRESSURE_IDLE_FRAMES - 1,
                &limits,
                super::EvictionPolicy::STANDARD,
                true,
            ),
            None
        );

        // Once idle >= `MIN_PRESSURE_IDLE_FRAMES`, a superseded modified pooled RT
        // becomes eligible for zero-readback eviction under `EvictionPolicy::STANDARD`.
        assert!(
            super::eviction_score(
                &pooled_rt,
                100 + MIN_PRESSURE_IDLE_FRAMES,
                &limits,
                super::EvictionPolicy::STANDARD,
                true,
            )
            .is_some(),
            "superseded modified pooled RT must be evictable under STANDARD policy"
        );

        // Direct-bindless pinning with a live pool owner still protects even a
        // superseded pooled RT under STANDARD.
        pooled_rt.increment_pool_reference(0x1000, 0, 0x1000, std::sync::Weak::new());
        pooled_rt.inc_direct_bindless_ref();
        assert_eq!(
            super::eviction_score(
                &pooled_rt,
                10_000,
                &limits,
                super::EvictionPolicy::STANDARD,
                true,
            ),
            None,
            "direct-bindless pin must still block eviction under STANDARD policy"
        );
        pooled_rt.dec_direct_bindless_ref();
        pooled_rt.clear_pool_owners_for(0x1000);

        // Actively bound guard still protects a superseded pooled RT under STANDARD.
        pooled_rt.signal_modifying(true);
        assert_eq!(
            super::eviction_score(
                &pooled_rt,
                10_000,
                &limits,
                super::EvictionPolicy::STANDARD,
                true,
            ),
            None,
            "actively bound RT must stay protected under STANDARD policy"
        );
        pooled_rt.signal_modifying(false);

        // End-to-end via `select_coldest_with_policy` with `EvictionPolicy::STANDARD`.
        let (selected, bytes) = super::select_coldest_with_policy(
            [&pooled_rt].into_iter(),
            u64::MAX,
            100 + MIN_PRESSURE_IDLE_FRAMES,
            std::slice::from_ref(&limits),
            false,
            super::EvictionPolicy::STANDARD,
            |_| true,
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(bytes, 8 * MIB);
    }

    #[test]
    fn orphaned_direct_bindless_ref_without_live_pool_owner_unpins_for_eviction() {
        let mut big_info = make_info();
        big_info.width = 2048;
        big_info.height = 2048;
        let tex = make_used_texture(big_info, 16 * MIB, 0);
        tex.create_default_host_texture();
        tex.inc_direct_bindless_ref();
        assert!(tex.is_direct_bindless_pinned());
        assert!(!tex.has_live_pool_owner_in_family());

        // Without any live pool owner in the family, a stale `direct_bindless_refs > 0`
        // must NOT pin the texture against eviction under `SPILL` or `STANDARD`.
        for policy in [
            super::EvictionPolicy::STANDARD,
            super::EvictionPolicy::SPILL,
        ] {
            let (selected, bytes) = super::select_coldest_with_policy(
                [&tex].into_iter(),
                u64::MAX,
                1_000,
                std::slice::from_ref(&SPILLING),
                false,
                policy,
                |_| false,
            );
            assert_eq!(
                selected.len(),
                1,
                "stale direct_bindless_refs without a live pool owner must allow eviction"
            );
            assert_eq!(bytes, 16 * MIB);
        }

        // Adding a live pool owner on a child view restores `has_live_pool_owner_in_family()`
        // and re-pins the storage texture under `SPILL`.
        let view = tex
            .create_view(
                big_info,
                SizeInfo::new_linear((16 * MIB) as i32),
                MultiRange::single(0x1000, 0x1000),
                0,
                0,
            )
            .expect("create view");
        view.increment_pool_reference(0x2000, 3, 0x1000, std::sync::Weak::new());
        assert!(tex.has_live_pool_owner_in_family());
        let (pinned, _) = super::select_coldest_with_policy(
            [&tex].into_iter(),
            u64::MAX,
            1_000,
            std::slice::from_ref(&SPILLING),
            false,
            super::EvictionPolicy::SPILL,
            |_| false,
        );
        assert!(
            pinned.is_empty(),
            "live child-view pool owner must keep storage texture direct-bindless pinned"
        );

        // Clearing the pool owner unpins it again; demoting to system memory drops
        // `vram_accounting_size()` to 0 so VRAM eviction skips it.
        view.clear_pool_owners_for(0x2000);
        assert!(!tex.has_live_pool_owner_in_family());
        let freed = tex.demote_to_system_memory(true, false);
        assert_eq!(freed, 16 * MIB);
        assert!(tex.is_in_system_memory());
        assert_eq!(tex.vram_accounting_size(), 0);
        let (demoted_sel, _) = super::select_coldest_with_policy(
            [&tex].into_iter(),
            u64::MAX,
            1_000,
            std::slice::from_ref(&SPILLING),
            false,
            super::EvictionPolicy::SPILL,
            |_| false,
        );
        assert!(
            demoted_sel.is_empty(),
            "already-demoted system-RAM textures have 0 VRAM size and must not be evicted for VRAM"
        );
    }
}
