// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bounded cache of CPU-decoded ASTC texture payloads.
//!
//! Desktop GPUs cannot sample ASTC, so every upload decodes the guest blocks on
//! the CPU and re-encodes them as BC7 (or expands them to RGBA8), which costs
//! milliseconds per texture. When a texture is evicted under VRAM pressure and
//! sampled again later, or a sparse tile is streamed back in, the guest bytes
//! are normally unchanged and the result would be identical. This cache keeps
//! recent results in host RAM, keyed by a 128-bit hash of the guest bytes plus
//! every parameter that affects the conversion, so those reloads only pay for a
//! hash. Entries can never go stale: different guest bytes produce a different
//! key.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use ryujinx_common::hash::Hash128;
use ryujinx_graphics_gal::{Format, Target};
use ryujinx_graphics_texture::size_info::SizeInfo;

use crate::image::TextureInfo;

/// Guest payloads smaller than this decode faster than the bookkeeping is worth.
pub const MIN_GUEST_BYTES: usize = 4096;

/// A single entry may use at most `1 / MAX_ENTRY_FRACTION` of the budget, so one
/// huge texture array cannot flush everything else.
const MAX_ENTRY_FRACTION: usize = 8;

/// Sparse virtual texture tiles may together use at most `MAX_TILE_PCT`% of
/// the budget, so streaming a megatexture gets most of the decode cache while
/// still leaving headroom for complete ASTC textures.
const MAX_TILE_PCT: usize = 85;

/// Byte ceiling for sparse virtual texture tiles under `max_bytes`.
#[inline]
const fn max_tile_bytes(max_bytes: usize) -> usize {
    (max_bytes / 100)
        .saturating_mul(MAX_TILE_PCT)
        .saturating_add(((max_bytes % 100) * MAX_TILE_PCT) / 100)
}

const MIB: usize = 1024 * 1024;
const GIB_U64: u64 = 1024 * 1024 * 1024;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static HIT_NS: AtomicU64 = AtomicU64::new(0);
static MISS_NS: AtomicU64 = AtomicU64::new(0);

/// Identifies one conversion result: the guest bytes and all inputs that
/// influence how they are deswizzled and decoded. The guest address is
/// deliberately absent so relocated textures still hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostDataKey {
    content: Hash128,
    guest_len: usize,
    format: Format,
    target: Target,
    layout: [i32; 11],
    is_tile: bool,
    is_linear: bool,
    ampere_gob: bool,
    recompress: bool,
    /// Levels at the start of the guest texture that the result does not have.
    dropped_mips: u8,
}

impl HostDataKey {
    /// Key for a complete texture (all layers, and all mip levels after the first
    /// `dropped_mips`).
    pub fn for_texture(
        info: &TextureInfo,
        size_info: &SizeInfo,
        guest_data: &[u8],
        recompress: bool,
        dropped_mips: u8,
    ) -> Self {
        Self {
            content: Hash128::compute(guest_data),
            guest_len: guest_data.len(),
            format: info.format_info.format,
            target: info.target,
            layout: [
                info.width,
                info.height,
                info.get_depth(),
                info.get_layers(),
                info.levels,
                info.stride,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                size_info.layer_size,
                size_info.total_size,
            ],
            is_tile: false,
            is_linear: info.is_linear,
            ampere_gob: info.ampere_gob,
            recompress,
            dropped_mips,
        }
    }

    /// Key for one block-linear tile of a sparse virtual texture. `tile` holds
    /// the pixel size, visible size in blocks, aligned width in blocks and GOB
    /// height the tile is deswizzled with.
    pub fn for_tile(
        info: &TextureInfo,
        tile: [i32; 6],
        guest_data: &[u8],
        recompress: bool,
    ) -> Self {
        let mut layout = [0i32; 11];
        layout[..tile.len()].copy_from_slice(&tile);
        Self {
            content: Hash128::compute(guest_data),
            guest_len: guest_data.len(),
            format: info.format_info.format,
            target: info.target,
            layout,
            is_tile: true,
            is_linear: false,
            ampere_gob: info.ampere_gob,
            recompress,
            dropped_mips: 0,
        }
    }
}

struct Entry {
    data: Arc<Vec<u8>>,
    /// Stamp of the most recent usage record for this entry.
    stamp: u64,
}

/// Byte-bounded least-recently-used map with a separate limit for sparse tiles.
struct HostDataCache {
    entries: HashMap<HostDataKey, Entry>,
    /// Usage records of complete textures, oldest first. A record whose stamp no
    /// longer matches its entry was superseded by a later use and is skipped.
    texture_order: VecDeque<(u64, HostDataKey)>,
    /// Usage records of sparse tiles, stamped from the same counter.
    tile_order: VecDeque<(u64, HostDataKey)>,
    next_stamp: u64,
    /// Bytes held by all entries, tiles included.
    total_bytes: usize,
    tile_bytes: usize,
    max_bytes: usize,
}

impl HostDataCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            texture_order: VecDeque::new(),
            tile_order: VecDeque::new(),
            next_stamp: 0,
            total_bytes: 0,
            tile_bytes: 0,
            max_bytes,
        }
    }

    const fn order_mut(&mut self, is_tile: bool) -> &mut VecDeque<(u64, HostDataKey)> {
        if is_tile {
            &mut self.tile_order
        } else {
            &mut self.texture_order
        }
    }

    fn record_use(&mut self, key: HostDataKey) -> u64 {
        let stamp = self.next_stamp;
        self.next_stamp += 1;
        self.order_mut(key.is_tile).push_back((stamp, key));
        stamp
    }

    fn get(&mut self, key: &HostDataKey) -> Option<Arc<Vec<u8>>> {
        let data = Arc::clone(&self.entries.get(key)?.data);
        let stamp = self.record_use(*key);
        if let Some(entry) = self.entries.get_mut(key) {
            entry.stamp = stamp;
        }
        self.drop_superseded_records();
        Some(data)
    }

    fn insert(&mut self, key: HostDataKey, data: Arc<Vec<u8>>) {
        if data.len() > self.max_bytes / MAX_ENTRY_FRACTION {
            return;
        }
        let stamp = self.record_use(key);
        self.total_bytes += data.len();
        if key.is_tile {
            self.tile_bytes += data.len();
        }
        if let Some(old) = self.entries.insert(key, Entry { data, stamp }) {
            self.forget_bytes(&key, old.data.len());
        }
        while self.tile_bytes > max_tile_bytes(self.max_bytes) {
            if !self.evict_oldest_record(true) {
                break;
            }
        }
        while self.total_bytes > self.max_bytes {
            let tile_is_oldest = match (self.texture_order.front(), self.tile_order.front()) {
                (Some((texture, _)), Some((tile, _))) => tile < texture,
                (None, Some(_)) => true,
                (_, None) => false,
            };
            if !self.evict_oldest_record(tile_is_oldest) {
                break;
            }
        }
        self.drop_superseded_records();
    }

    /// Removes the oldest usage record of the given kind, along with its entry
    /// unless that was used again later. Returns `false` when no record is left.
    fn evict_oldest_record(&mut self, is_tile: bool) -> bool {
        let Some((stamp, oldest)) = self.order_mut(is_tile).pop_front() else {
            return false;
        };
        if self.entries.get(&oldest).is_some_and(|e| e.stamp == stamp) {
            if let Some(dead) = self.entries.remove(&oldest) {
                self.forget_bytes(&oldest, dead.data.len());
            }
        }
        true
    }

    /// Subtracts the size of an entry that was removed or replaced.
    const fn forget_bytes(&mut self, key: &HostDataKey, len: usize) {
        self.total_bytes -= len;
        if key.is_tile {
            self.tile_bytes -= len;
        }
    }

    /// Keeps the usage records proportional to `entries` when hits dominate.
    fn drop_superseded_records(&mut self) {
        if self.texture_order.len() + self.tile_order.len() > self.entries.len() * 4 + 64 {
            let entries = &self.entries;
            for order in [&mut self.texture_order, &mut self.tile_order] {
                order.retain(|(stamp, key)| entries.get(key).is_some_and(|e| e.stamp == *stamp));
            }
        }
    }
}

/// Host RAM budget: `RYUJINX_ASTC_CACHE_MIB` if set (`0` turns the cache off), or else
/// chosen by the amount of memory.
fn budget_bytes() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        budget_for(
            std::env::var("RYUJINX_ASTC_CACHE_MIB").ok().as_deref(),
            ryujinx_common::system_interop::total_physical_memory_bytes() / GIB_U64,
        )
    })
}

/// Budget for a host with `memory_gib` of RAM. Hosts tight on memory (Switch 2 titles
/// map up to 12 GiB of guest RAM alongside GPU driver staging/backing allocations) keep
/// the decode cache compact so guest DRAM is never pushed into swap/zram: `192 MiB` on
/// 8–13 GiB hosts (e.g. 12 GiB machines), `1152 MiB` on 16 GiB nominal hosts
/// (`14–17 GiB` usable), `1280 MiB` on 18–23 GiB hosts, and `2048 MiB` from 24 GiB
/// upward. A valid `override_mib` takes precedence.
fn budget_for(override_mib: Option<&str>, memory_gib: u64) -> usize {
    if let Some(mib) = override_mib.and_then(|v| v.trim().parse::<usize>().ok()) {
        return mib.saturating_mul(MIB);
    }
    // Thresholds sit below the nominal size because firmware reserves some.
    match memory_gib {
        24.. => 2048 * MIB,
        18..=23 => 1280 * MIB,
        14..=17 => 1152 * MIB,
        8..=13 => 192 * MIB,
        _ => 128 * MIB,
    }
}

fn cache() -> &'static Mutex<HostDataCache> {
    static CACHE: OnceLock<Mutex<HostDataCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HostDataCache::new(budget_bytes())))
}

/// Returns the cached result for `key`, or runs `convert` and remembers what it
/// produced. The result is shared with the cache instead of copied, and the lock
/// is not held while converting.
pub fn get_or_convert(key: HostDataKey, convert: impl FnOnce() -> Vec<u8>) -> Arc<Vec<u8>> {
    get_or_convert_in(cache(), key, convert)
}

/// Looks up `key` in the cache without running a conversion on miss, recording
/// hit statistics when present.
#[must_use]
pub fn try_get_cached(key: &HostDataKey) -> Option<Arc<Vec<u8>>> {
    let start = std::time::Instant::now();
    let hit = cache().lock().get(key);
    if let Some(data) = hit {
        HITS.fetch_add(1, Ordering::Relaxed);
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(0);
        HIT_NS.fetch_add(ns, Ordering::Relaxed);
        Some(data)
    } else {
        None
    }
}

/// Stores a newly converted payload for a prior [`try_get_cached`] miss,
/// recording miss statistics and elapsed conversion time `elapsed_ns`.
pub fn insert_miss(key: HostDataKey, data: Arc<Vec<u8>>, elapsed_ns: u64) {
    MISSES.fetch_add(1, Ordering::Relaxed);
    let start = std::time::Instant::now();
    cache().lock().insert(key, data);
    let insert_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(0);
    MISS_NS.fetch_add(elapsed_ns.saturating_add(insert_ns), Ordering::Relaxed);
}

fn get_or_convert_in(
    cache: &Mutex<HostDataCache>,
    key: HostDataKey,
    convert: impl FnOnce() -> Vec<u8>,
) -> Arc<Vec<u8>> {
    let start = std::time::Instant::now();
    let add_time = |total: &AtomicU64| {
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(0);
        total.fetch_add(ns, Ordering::Relaxed);
    };
    let hit = cache.lock().get(&key);
    if let Some(data) = hit {
        HITS.fetch_add(1, Ordering::Relaxed);
        add_time(&HIT_NS);
        return data;
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let data = Arc::new(convert());
    cache.lock().insert(key, Arc::clone(&data));
    add_time(&MISS_NS);
    data
}

/// Returns the nanoseconds spent on `[hits, misses]`, and resets them.
pub fn take_times() -> [u64; 2] {
    [&HIT_NS, &MISS_NS].map(|total| total.swap(0, Ordering::Relaxed))
}

/// Releases all cached payloads (session teardown).
pub fn clear() {
    let old = std::mem::replace(&mut *cache().lock(), HostDataCache::new(budget_bytes()));
    drop(old);
}

/// Returns `(hits, misses, resident_bytes, budget_bytes)`, resetting the two
/// counters.
pub fn take_stats() -> (u64, u64, usize, usize) {
    let resident = cache().lock().total_bytes;
    (
        HITS.swap(0, Ordering::Relaxed),
        MISSES.swap(0, Ordering::Relaxed),
        resident,
        budget_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        HostDataCache, HostDataKey, MAX_ENTRY_FRACTION, MAX_TILE_PCT, MIB, budget_for,
        get_or_convert_in, max_tile_bytes,
    };
    use crate::image::{FormatInfo, TextureInfo};
    use parking_lot::Mutex;
    use ryujinx_graphics_gal::Format;
    use std::sync::Arc;

    fn astc_info() -> TextureInfo {
        TextureInfo {
            width: 64,
            height: 64,
            depth_or_layers: 1,
            levels: 1,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            format_info: FormatInfo::new(Format::Astc8x8Unorm, 8, 8, 16, 4),
            ..TextureInfo::default()
        }
    }

    fn key(seed: u8) -> HostDataKey {
        let info = astc_info();
        HostDataKey::for_texture(&info, &info.calculate_size_info(0), &[seed; 64], true, 0)
    }

    fn tile_key(seed: u8) -> HostDataKey {
        HostDataKey::for_tile(&astc_info(), [64, 64, 8, 8, 8, 1], &[seed; 64], true)
    }

    #[test]
    fn key_depends_on_content_and_layout_but_not_address() {
        let info = astc_info();
        let size_info = info.calculate_size_info(0);
        let base = HostDataKey::for_texture(&info, &size_info, &[1; 64], true, 0);

        let mut moved = info;
        moved.gpu_address = 0x1234_0000;
        assert_eq!(
            base,
            HostDataKey::for_texture(&moved, &size_info, &[1; 64], true, 0)
        );

        assert_ne!(
            base,
            HostDataKey::for_texture(&info, &size_info, &[2; 64], true, 0)
        );
        assert_ne!(
            base,
            HostDataKey::for_texture(&info, &size_info, &[1; 64], false, 0)
        );
        assert_ne!(
            base,
            HostDataKey::for_texture(&info, &size_info, &[1; 64], true, 1)
        );
        let mut tiled = info;
        tiled.gob_blocks_in_y = 2;
        assert_ne!(
            base,
            HostDataKey::for_texture(&tiled, &size_info, &[1; 64], true, 0)
        );
    }

    #[test]
    fn budget_follows_host_memory_unless_overridden() {
        assert_eq!(budget_for(None, 7), 128 * MIB);
        assert_eq!(budget_for(None, 8), 192 * MIB);
        assert_eq!(budget_for(None, 11), 192 * MIB, "12 GiB nominal");
        assert_eq!(budget_for(None, 12), 192 * MIB);
        assert_eq!(budget_for(None, 13), 192 * MIB);
        assert_eq!(
            budget_for(None, 14),
            1152 * MIB,
            "16 GiB nominal (high reserve)"
        );
        assert_eq!(budget_for(None, 15), 1152 * MIB, "16 GiB nominal");
        assert_eq!(budget_for(None, 17), 1152 * MIB);
        assert_eq!(budget_for(None, 18), 1280 * MIB);
        assert_eq!(budget_for(None, 23), 1280 * MIB);
        assert_eq!(budget_for(None, 24), 2048 * MIB);
        assert_eq!(budget_for(None, 31), 2048 * MIB, "32 GiB nominal");
        assert_eq!(budget_for(None, 128), 2048 * MIB);

        assert_eq!(budget_for(Some("768"), 7), 768 * MIB);
        assert_eq!(budget_for(Some(" 64 "), 128), 64 * MIB);
        assert_eq!(budget_for(Some("0"), 128), 0, "turned off");
        for invalid in ["", "-1", "1G"] {
            assert_eq!(budget_for(Some(invalid), 16), 1152 * MIB);
        }
    }

    #[test]
    fn evicts_least_recently_used_entry_within_budget() {
        let entry_len = 100;
        let mut cache = HostDataCache::new(entry_len * MAX_ENTRY_FRACTION);
        for seed in 0..MAX_ENTRY_FRACTION as u8 {
            cache.insert(key(seed), Arc::new(vec![seed; entry_len]));
        }
        assert_eq!(cache.total_bytes, cache.max_bytes);

        // Using entry 0 makes entry 1 the oldest.
        assert!(cache.get(&key(0)).is_some());
        cache.insert(key(200), Arc::new(vec![200; entry_len]));

        assert!(cache.get(&key(1)).is_none(), "oldest entry evicted");
        assert_eq!(
            cache.get(&key(0)).map(|d| d[0]),
            Some(0),
            "recently used entry survives"
        );
        assert!(cache.get(&key(200)).is_some());
        assert!(cache.total_bytes <= cache.max_bytes);
    }

    #[test]
    fn tiles_are_capped_without_evicting_textures() {
        assert_eq!(MAX_TILE_PCT, 85);
        let entry_len = 100;
        // 20 entries total (2,000 bytes; max single entry = 250 >= 100):
        // 85% tile cap = 1,700 bytes (17 tiles), leaving 300 bytes (3 textures).
        let total_entries = 20u8;
        let mut cache = HostDataCache::new(entry_len * usize::from(total_entries));
        let tile_limit = max_tile_bytes(cache.max_bytes);
        let tiles_that_fit = (tile_limit / entry_len) as u8;
        assert_eq!(tiles_that_fit, 17);

        // The textures are older than every tile and fill the rest of the budget.
        let textures = total_entries - tiles_that_fit;
        for seed in 0..textures {
            cache.insert(key(seed), Arc::new(vec![seed; entry_len]));
        }
        for seed in 0..50 {
            cache.insert(tile_key(seed), Arc::new(vec![seed; entry_len]));
            assert!(cache.tile_bytes <= tile_limit, "after tile {seed}");
        }

        assert_eq!(cache.tile_bytes, tile_limit);
        assert_eq!(cache.total_bytes, cache.max_bytes);
        for seed in 0..textures {
            assert!(cache.get(&key(seed)).is_some(), "texture {seed} survives");
        }
        for seed in 0..50 {
            assert_eq!(
                cache.get(&tile_key(seed)).is_some(),
                seed >= 50 - tiles_that_fit,
                "only the newest tiles remain, tile {seed}"
            );
        }
    }

    #[test]
    fn full_cache_evicts_the_oldest_entry_of_either_kind() {
        let entry_len = 100;
        let mut cache = HostDataCache::new(entry_len * MAX_ENTRY_FRACTION);
        cache.insert(key(0), Arc::new(vec![0; entry_len]));
        cache.insert(tile_key(0), Arc::new(vec![0; entry_len]));
        for seed in 1..MAX_ENTRY_FRACTION as u8 {
            cache.insert(key(seed), Arc::new(vec![seed; entry_len]));
        }
        assert!(!cache.entries.contains_key(&key(0)), "oldest is a texture");
        assert!(cache.entries.contains_key(&tile_key(0)));

        cache.insert(key(100), Arc::new(vec![100; entry_len]));
        assert!(
            !cache.entries.contains_key(&tile_key(0)),
            "oldest is a tile"
        );
        assert!(cache.entries.contains_key(&key(1)));
        assert_eq!(cache.tile_bytes, 0);
        assert_eq!(cache.total_bytes, cache.max_bytes);
    }

    #[test]
    fn replacing_a_tile_keeps_the_byte_counts_exact() {
        let mut cache = HostDataCache::new(800);
        cache.insert(tile_key(1), Arc::new(vec![0; 60]));
        cache.insert(tile_key(1), Arc::new(vec![0; 40]));
        assert_eq!((cache.tile_bytes, cache.total_bytes), (40, 40));
    }

    #[test]
    fn hits_and_misses_share_the_cached_payload() {
        let cache = Mutex::new(HostDataCache::new(800));
        let missed = get_or_convert_in(&cache, key(1), || vec![7; 64]);
        assert_eq!(*missed, vec![7; 64]);
        assert_eq!(Arc::strong_count(&missed), 2, "held by the cache as well");

        let hit = get_or_convert_in(&cache, key(1), || unreachable!("already converted"));
        assert!(Arc::ptr_eq(&missed, &hit), "a hit copies nothing");

        // Not retained, so its only owner can take the bytes without a copy.
        let oversized = get_or_convert_in(&cache, key(2), || vec![0; 101]);
        assert!(Arc::try_unwrap(oversized).is_ok());
    }

    #[test]
    fn oversized_entries_are_not_retained() {
        let mut cache = HostDataCache::new(800);
        cache.insert(key(1), Arc::new(vec![0; 101]));
        assert!(cache.get(&key(1)).is_none());
        assert_eq!(cache.total_bytes, 0);
    }

    #[test]
    fn repeated_hits_do_not_grow_the_usage_log() {
        let mut cache = HostDataCache::new(800);
        cache.insert(key(1), Arc::new(vec![0; 10]));
        cache.insert(tile_key(1), Arc::new(vec![0; 10]));
        for _ in 0..10_000 {
            assert!(cache.get(&key(1)).is_some());
            assert!(cache.get(&tile_key(1)).is_some());
        }
        let records = cache.texture_order.len() + cache.tile_order.len();
        assert!(records <= cache.entries.len() * 4 + 64);
    }
}
