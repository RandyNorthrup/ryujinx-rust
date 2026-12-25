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
//! hash and a copy. Entries can never go stale: different guest bytes produce a
//! different key.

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

const MIB: usize = 1024 * 1024;
const GIB_U64: u64 = 1024 * 1024 * 1024;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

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
}

impl HostDataKey {
    /// Key for a complete texture (all layers and mip levels).
    pub fn for_texture(
        info: &TextureInfo,
        size_info: &SizeInfo,
        guest_data: &[u8],
        recompress: bool,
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
        }
    }
}

struct Entry {
    data: Arc<Vec<u8>>,
    /// Stamp of the most recent `order` record for this entry.
    stamp: u64,
}

/// Byte-bounded least-recently-used map.
struct HostDataCache {
    entries: HashMap<HostDataKey, Entry>,
    /// Usage records, oldest first. A record whose stamp no longer matches its
    /// entry was superseded by a later use and is skipped.
    order: VecDeque<(u64, HostDataKey)>,
    next_stamp: u64,
    total_bytes: usize,
    max_bytes: usize,
}

impl HostDataCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            next_stamp: 0,
            total_bytes: 0,
            max_bytes,
        }
    }

    fn record_use(&mut self, key: HostDataKey) -> u64 {
        let stamp = self.next_stamp;
        self.next_stamp += 1;
        self.order.push_back((stamp, key));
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
        if let Some(old) = self.entries.insert(key, Entry { data, stamp }) {
            self.total_bytes -= old.data.len();
        }
        while self.total_bytes > self.max_bytes {
            let Some((stamp, oldest)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&oldest).is_some_and(|e| e.stamp == stamp) {
                if let Some(dead) = self.entries.remove(&oldest) {
                    self.total_bytes -= dead.data.len();
                }
            }
        }
        self.drop_superseded_records();
    }

    /// Keeps `order` proportional to `entries` when hits dominate.
    fn drop_superseded_records(&mut self) {
        if self.order.len() > self.entries.len() * 4 + 64 {
            let entries = &self.entries;
            self.order
                .retain(|(stamp, key)| entries.get(key).is_some_and(|e| e.stamp == *stamp));
        }
    }
}

/// Host RAM budget, scaled so hosts already tight on memory (Switch 2 titles map
/// up to 12 GiB of guest RAM) give up little for the cache.
fn budget_bytes() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        // Thresholds sit below the nominal size because firmware reserves some.
        match ryujinx_common::system_interop::total_physical_memory_bytes() / GIB_U64 {
            30.. => 1536 * MIB,
            15..=29 => 512 * MIB,
            _ => 128 * MIB,
        }
    })
}

fn cache() -> &'static Mutex<HostDataCache> {
    static CACHE: OnceLock<Mutex<HostDataCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HostDataCache::new(budget_bytes())))
}

/// Returns the cached result for `key`, or runs `convert` and remembers what it
/// produced. The lock is not held while converting or copying.
pub fn get_or_convert(key: HostDataKey, convert: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
    let hit = cache().lock().get(&key);
    if let Some(data) = hit {
        HITS.fetch_add(1, Ordering::Relaxed);
        return (*data).clone();
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let data = convert();
    if data.len() <= budget_bytes() / MAX_ENTRY_FRACTION {
        let stored = Arc::new(data.clone());
        cache().lock().insert(key, stored);
    }
    data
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
    use super::{HostDataCache, HostDataKey, MAX_ENTRY_FRACTION};
    use crate::image::{FormatInfo, TextureInfo};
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
        HostDataKey::for_tile(&astc_info(), [64, 64, 8, 8, 8, 1], &[seed; 64], true)
    }

    #[test]
    fn key_depends_on_content_and_layout_but_not_address() {
        let info = astc_info();
        let size_info = info.calculate_size_info(0);
        let base = HostDataKey::for_texture(&info, &size_info, &[1; 64], true);

        let mut moved = info;
        moved.gpu_address = 0x1234_0000;
        assert_eq!(
            base,
            HostDataKey::for_texture(&moved, &size_info, &[1; 64], true)
        );

        assert_ne!(
            base,
            HostDataKey::for_texture(&info, &size_info, &[2; 64], true)
        );
        assert_ne!(
            base,
            HostDataKey::for_texture(&info, &size_info, &[1; 64], false)
        );
        let mut tiled = info;
        tiled.gob_blocks_in_y = 2;
        assert_ne!(
            base,
            HostDataKey::for_texture(&tiled, &size_info, &[1; 64], true)
        );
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
        for _ in 0..10_000 {
            assert!(cache.get(&key(1)).is_some());
        }
        assert!(cache.order.len() <= cache.entries.len() * 4 + 64);
    }
}
