// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Persistence of the driver's `VkPipelineCache` objects.
//!
//! What the driver compiles is spread over [`SHARDS`] caches with a file each
//! (`vulkan_pso.00.bin` and so on), because a `VkPipelineCache` cannot hold any number of
//! pipelines. NVIDIA's (driver 620.85.02) silently drops some of what is added to a large
//! one, be it by a compile or by a merge, and the more it has, the more it drops:
//!
//! | pipelines in the cache | of 30 new ones, kept |
//! |-----------------------:|---------------------:|
//! |                  1,000 |                   30 |
//! |                  2,000 |                   29 |
//! |                  5,000 |                   25 |
//! |                 13,500 |                   15 |
//! |                 23,600 |                    0 |
//!
//! That depends on the number of pipelines much more than on their size. Up to Wave 14, a
//! game had a single file, which kept everything that earlier shader translators had led
//! to. For Kirby Air Riders it had reached 23,598 pipelines (1.3 GiB), none of which the
//! game still used, and nearly every pipeline compiled since then was gone in the next
//! session, unless the driver's own shader cache still had it.
//!
//! The shards also let one thread save while others compile, and rewrite only what changed.
//!
//! Drivers never evict anything from a cache, so [`prune_stale_pipeline_caches`] drops the
//! shards that have grown large whenever the shader translator changes.
//!
//! # Threads
//!
//! NVIDIA's driver (620.85.02, GTX 1650) was seen to crash in threads that create graphics
//! pipeline libraries, so [`DriverPipelineCache`] also has the locks that everyone who creates
//! or destroys pipelines needs. They have to be taken in this order:
//!
//! 1. `gpl_compile_lock`, only for libraries and what is linked from them,
//! 2. `pipeline_lifecycle`,
//! 3. `Shard::in_use`,
//! 4. `Shard::compile_lock`,
//! 5. `Shard::cache`,
//! 6. `pending_pipeline_destroys`, which is never held while anything else is waited for.
//!
//! The first two must not be waited for with the state of a prewarmer or the command recorder
//! locked. The render thread does wait for them with its `PipelineCacheStore` locked, which is
//! why nobody who holds any of them may wait for that one.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard};
use ryujinx_graphics_gal::ShaderStage;

use crate::compile_gate::{
    SMALL_CPU_THREADS, available_memory_kib, is_small_host_ram, total_host_ram_kib,
    trim_process_heap,
};

/// How often a prewarmer with a long queue saves what has been compiled so far, unless a
/// save takes so long that [`save_interval`] stretches this.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(30);

/// Longest time between two checkpoints, no matter how long a save takes.
const MAX_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(60);

/// Saves may take up to one part in this many of a session, unless that would take longer
/// than [`MAX_CHECKPOINT_INTERVAL`]. When all pipelines of Kirby Air Riders were in one file
/// of 1 GiB that was saved once a minute, the disk and a CPU core were rarely left alone, but
/// a checkpoint only writes the shards that have changed enough.
const SAVE_TIME_SHARE: u32 = 10;

/// RAM that a checkpoint leaves available. Only one serialized shard buffer is allocated per
/// save worker thread at a time.
const CHECKPOINT_SPARE_KIB: u64 = 128 * 1024;

/// Time until a checkpoint that had to be put off is tried again.
const CHECKPOINT_RETRY: Duration = Duration::from_secs(5);

/// Decides when a prewarmer calls [`DriverPipelineCache::checkpoint`].
pub struct CheckpointTimer {
    due: Instant,
}

impl CheckpointTimer {
    /// Start a full interval at `now`.
    pub fn new(now: Instant) -> Self {
        Self {
            due: now + CHECKPOINT_INTERVAL,
        }
    }

    /// Whether it is time for a checkpoint.
    pub fn is_due(&self, now: Instant) -> bool {
        now >= self.due
    }

    /// Schedule the next checkpoint `interval` after one that ended at `now`. If it was
    /// not `done`, the work is still unsaved, so do not wait for that long.
    pub fn restart(&mut self, now: Instant, done: bool, interval: Duration) {
        self.due = now + if done { interval } else { CHECKPOINT_RETRY };
    }
}

impl Default for CheckpointTimer {
    fn default() -> Self {
        Self::new(Instant::now())
    }
}

/// How long to wait after a save that took `cost` until the next one.
fn save_interval(cost: Duration) -> Duration {
    cost.saturating_mul(SAVE_TIME_SHARE)
        .clamp(CHECKPOINT_INTERVAL, MAX_CHECKPOINT_INTERVAL)
}

/// Whether a checkpoint of files with up to `file_bytes` fits into the available RAM. It
/// takes a copy of one of them at a time. Unknown RAM counts as enough.
fn has_memory_for_checkpoint(file_bytes: u64, available_kib: Option<u64>) -> bool {
    let needed_kib = (file_bytes / 1024).saturating_add(CHECKPOINT_SPARE_KIB);
    available_kib.is_none_or(|available| available >= needed_kib)
}

/// Free VRAM below which it counts as tight.
const MIN_FREE_VRAM_MIB: u64 = 384;

/// Like [`MIN_FREE_VRAM_MIB`], for pipelines that are thrown away once they are in the
/// driver's cache. Compiling one takes about 4 MiB for a moment.
const MIN_FREE_VRAM_TRANSIENT_MIB: u64 = 192;

/// Like [`MIN_FREE_VRAM_TRANSIENT_MIB`], while the render thread runs into one pipeline after
/// the other that is not compiled yet.
const MIN_FREE_VRAM_STORM_MIB: u64 = 128;

/// How long VRAM counts as tight after an allocation did not fit.
const VRAM_EXHAUSTED_COOLDOWN: Duration = Duration::from_secs(5);

/// Longest that VRAM counts as tight after the last allocation that did not fit.
const MAX_VRAM_EXHAUSTED_COOLDOWN: Duration = Duration::from_secs(15);

/// Whether so little VRAM is free that background work has to go easy on it, or some of
/// it has spilled into system memory. A budget of 0 stands for unknown.
const fn is_vram_tight(used_mib: u64, budget_mib: u64, spilled_bytes: u64) -> bool {
    spilled_bytes > 0 || (budget_mib > 0 && budget_mib.saturating_sub(used_mib) < MIN_FREE_VRAM_MIB)
}

/// An allocation that did not fit into VRAM.
#[derive(Clone, Copy)]
struct Exhaustion {
    at: Instant,
    /// How long VRAM counts as tight from then on.
    cooldown: Duration,
}

impl Exhaustion {
    /// The cooldown after another allocation that did not fit at `now`. It gets longer each
    /// time that background work has hardly started again, but not for what several threads
    /// run into at once.
    fn next_cooldown(self, now: Instant) -> Duration {
        let passed = now.saturating_duration_since(self.at);
        if passed < self.cooldown {
            self.cooldown
        } else if passed < self.cooldown + MAX_VRAM_EXHAUSTED_COOLDOWN {
            (self.cooldown * 2).min(MAX_VRAM_EXHAUSTED_COOLDOWN)
        } else {
            VRAM_EXHAUSTED_COOLDOWN
        }
    }
}

/// What the prewarmers know about free VRAM. They cannot ask the `VulkanDevice`, because
/// they must not hold on to it.
pub struct VramPressure {
    /// Whether VRAM was tight according to the last [`Self::report_usage`].
    tight: AtomicBool,
    /// Free VRAM according to the last [`Self::report_usage`], or `u64::MAX` if unknown.
    free_mib: AtomicU64,
    /// The last allocation that did not fit.
    exhausted: Mutex<Option<Exhaustion>>,
}

impl VramPressure {
    /// VRAM that is neither tight nor exhausted.
    pub const fn new() -> Self {
        Self {
            tight: AtomicBool::new(false),
            free_mib: AtomicU64::new(u64::MAX),
            exhausted: Mutex::new(None),
        }
    }

    /// Note the current VRAM usage. `budget_mib` is 0 if it is unknown. If the GPU has no
    /// memory of its own, it has to take the available RAM into account.
    pub fn report_usage(&self, used_mib: u64, budget_mib: u64, spilled_bytes: u64) {
        let tight = is_vram_tight(used_mib, budget_mib, spilled_bytes);
        self.tight.store(tight, Ordering::Relaxed);
        let free_mib = if budget_mib == 0 {
            u64::MAX
        } else {
            budget_mib.saturating_sub(used_mib)
        };
        self.free_mib.store(free_mib, Ordering::Relaxed);
    }

    /// Note that an allocation did not fit into VRAM at `now`.
    pub fn report_exhausted(&self, now: Instant) {
        let mut exhausted = self.exhausted.lock();
        let cooldown = exhausted.map_or(VRAM_EXHAUSTED_COOLDOWN, |last| last.next_cooldown(now));
        *exhausted = Some(Exhaustion { at: now, cooldown });
    }

    /// Whether to go easy on VRAM at `now`.
    pub fn is_tight(&self, now: Instant) -> bool {
        self.tight.load(Ordering::Relaxed) || self.is_exhausted(now)
    }

    /// Like [`Self::is_tight`], for pipelines that are not kept. What has spilled does not
    /// matter to them: it may stay in system memory for the rest of the session, no matter
    /// how much VRAM is free by then. During a `storm`, the render thread needs them.
    pub fn is_tight_for_transient(&self, now: Instant, storm: bool) -> bool {
        let min_free_mib = if storm {
            MIN_FREE_VRAM_STORM_MIB
        } else {
            MIN_FREE_VRAM_TRANSIENT_MIB
        };
        self.free_mib.load(Ordering::Relaxed) < min_free_mib || self.is_exhausted(now)
    }

    /// Whether an allocation did not fit into VRAM shortly before `now`.
    pub fn is_exhausted(&self, now: Instant) -> bool {
        self.exhausted
            .lock()
            .is_some_and(|last| now.saturating_duration_since(last.at) < last.cooldown)
    }
}

/// Parsed Vulkan 1.0 `VkPipelineCacheHeaderVersionOne` header (§10.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkPipelineCacheHeader {
    /// Byte length of the header reported by the driver (at least 32).
    pub header_size: u32,
    /// PCI vendor ID of the GPU that serialized this cache.
    pub vendor_id: u32,
    /// PCI device ID of the GPU that serialized this cache.
    pub device_id: u32,
    /// Driver-defined pipeline cache UUID (changes across GPU or driver updates).
    pub pipeline_cache_uuid: [u8; 16],
}

/// Parses a Vulkan 1.0 `VkPipelineCacheHeaderVersionOne` header from raw file bytes.
///
/// Returns `None` if `bytes` is shorter than 32 bytes, reports a `header_size < 32`,
/// or does not use `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` (`1`).
#[must_use]
pub fn parse_vk_pipeline_cache_header(bytes: &[u8]) -> Option<VkPipelineCacheHeader> {
    if bytes.len() < 32 {
        return None;
    }
    let header_size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let header_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if header_size < 32 || header_version != 1 {
        return None;
    }
    let vendor_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let device_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let mut pipeline_cache_uuid = [0u8; 16];
    pipeline_cache_uuid.copy_from_slice(&bytes[16..32]);
    Some(VkPipelineCacheHeader {
        header_size,
        vendor_id,
        device_id,
        pipeline_cache_uuid,
    })
}

/// Number of caches that the pipelines of programs are spread over. Kirby Air Riders has
/// about 7,000 pipelines, so 220 in each.
pub const SHARDS: usize = 32;

/// Size from which the file of a shard is not loaded anymore but started over. Drivers never
/// evict what an earlier shader translator led to, and this is about 1,000 pipelines, the
/// most that NVIDIA was seen to hold without dropping any.
const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024;

/// Like [`MAX_SHARD_BYTES`], for hosts that are short of RAM, which the caches stay in for
/// the whole session. More than a shard of Kirby Air Riders takes with everything compiled,
/// which is 15 to 22 MiB, and 1 GiB in total.
const SMALL_HOST_MAX_SHARD_BYTES: u64 = 32 * 1024 * 1024;

/// Size from which a shard is started over on a host with `total_ram_kib` of RAM.
const fn max_shard_bytes(total_ram_kib: Option<u64>) -> u64 {
    if is_small_host_ram(total_ram_kib) {
        SMALL_HOST_MAX_SHARD_BYTES
    } else {
        MAX_SHARD_BYTES
    }
}

/// Version of the rules that [`prune_stale_pipeline_caches`] goes by. A change has every host
/// go through its files once more, even if the shader translator stays the same.
const PRUNE_POLICY_VERSION: u32 = 2;

/// Size from which the single file of earlier versions is not carried over to another shader
/// translator.
const MAX_CARRIED_LEGACY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Like [`MAX_CARRIED_LEGACY_BYTES`], for hosts that are short of RAM.
const SMALL_HOST_MAX_CARRIED_LEGACY_BYTES: u64 = 512 * 1024 * 1024;

/// Size from which a shard is not carried over to another shader translator on a host with
/// `total_ram_kib` of RAM. What the new one leads to needs room below [`max_shard_bytes`],
/// or the shard would soon be started over along with it.
const fn max_carried_shard_bytes(total_ram_kib: Option<u64>) -> u64 {
    max_shard_bytes(total_ram_kib) / 2
}

/// Like [`max_carried_shard_bytes`], for the single file of earlier versions.
const fn max_carried_legacy_bytes(total_ram_kib: Option<u64>) -> u64 {
    if is_small_host_ram(total_ram_kib) {
        SMALL_HOST_MAX_CARRIED_LEGACY_BYTES
    } else {
        MAX_CARRIED_LEGACY_BYTES
    }
}

/// The file of the shard with this `index`, or without one, of the shard for what does not
/// belong to a program. It is next to `path`, where earlier versions kept a single file.
fn shard_file(path: &Path, index: Option<usize>) -> PathBuf {
    path.with_extension(
        index.map_or_else(|| "base.bin".to_owned(), |index| format!("{index:02}.bin")),
    )
}

/// Drop the pipeline cache files of a title that have grown too large to be carried over to
/// another version of the shader translator.
///
/// Does nothing if neither `codegen_version` nor the rules for this have changed since the
/// last call. `pso_path` is the file that earlier versions kept, next to which the shards
/// are. Call this before the files are loaded.
///
/// Nothing ever has to be dropped for correctness: a `VkPipelineCache` only returns
/// pipelines created from the same SPIR-V and state, so all shaders that the new translator
/// turns into the same SPIR-V still hit. Drivers never evict the others, though.
pub fn prune_stale_pipeline_caches(pso_path: &Path, codegen_version: u32) {
    prune_stale_pipeline_caches_for_ram(pso_path, codegen_version, total_host_ram_kib());
}

/// [`prune_stale_pipeline_caches`] on a host with `total_ram_kib` of RAM.
fn prune_stale_pipeline_caches_for_ram(
    pso_path: &Path,
    codegen_version: u32,
    total_ram_kib: Option<u64>,
) {
    let ver_path = pso_path.with_extension("ver");
    // Before there was a policy version, the file only had the first four bytes.
    let version = [
        codegen_version.to_le_bytes(),
        PRUNE_POLICY_VERSION.to_le_bytes(),
    ]
    .concat();
    if std::fs::read(&ver_path).is_ok_and(|known| known == version) {
        return;
    }

    let max_shard_bytes = max_carried_shard_bytes(total_ram_kib);
    let mut any_shard_present = false;
    let mut kept_shards = 0_usize;
    let mut pruned_shards = 0_usize;
    let mut reclaimed_bytes = 0_u64;
    for index in (0..SHARDS).map(Some).chain([None]) {
        let path = shard_file(pso_path, index);
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        any_shard_present = true;
        if metadata.len() > max_shard_bytes && std::fs::remove_file(&path).is_ok() {
            pruned_shards += 1;
            reclaimed_bytes += metadata.len();
        } else {
            kept_shards += 1;
        }
    }

    // Once there are shards, nothing new ends up in the single file.
    let mut pruned_legacy = false;
    if let Ok(metadata) = std::fs::metadata(pso_path) {
        let is_stale =
            any_shard_present || metadata.len() > max_carried_legacy_bytes(total_ram_kib);
        if is_stale && std::fs::remove_file(pso_path).is_ok() {
            pruned_legacy = true;
            reclaimed_bytes += metadata.len();
        }
    }

    tracing::info!(
        codegen_version,
        policy_version = PRUNE_POLICY_VERSION,
        pruned_shards,
        kept_shards,
        pruned_legacy,
        reclaimed_bytes,
        max_shard_bytes,
        "pruned the pipeline cache files of a title for a new version"
    );
    if let Some(parent) = pso_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&ver_path, version);
}

/// Number of threads that load the shards of a CPU with `threads` hardware threads. Each
/// has a file in RAM next to the driver's copy of it.
const fn load_threads(threads: usize) -> usize {
    if threads <= SMALL_CPU_THREADS { 2 } else { 4 }
}

/// Number of threads that write dirty shards in parallel during a checkpoint or exit save.
/// Bounded to `2..=4` so each worker holds at most one serialized shard buffer at a time.
const fn save_threads(threads: usize, total_ram_kib: Option<u64>) -> usize {
    if threads <= SMALL_CPU_THREADS || is_small_host_ram(total_ram_kib) {
        2
    } else {
        4
    }
}

/// Confirmed newly compiled pipelines without cache byte growth before a shard is treated
/// as saturated (e.g. NVIDIA silently dropping entries from a dense cache) and rotated.
const SATURATED_SHARD_PIPELINES: u32 = 16;

/// Lower saturation threshold for dense shards already above [`max_carried_shard_bytes`],
/// so a shard sitting in the dead zone between carried and hard max size recovers once new
/// compiles stop growing it without wiping healthy warm shards.
const DENSE_SHARD_SATURATED_PIPELINES: u32 = 6;

/// Minimum serialized shard size before non-growth after compiles or merges is treated
/// as driver-cache saturation. Small warm shards (e.g. 2-3 MiB) routinely absorb
/// already-cached or deduplicated pipeline variants without growing in size and must
/// never be rotated/wiped for non-growth.
const fn min_saturated_shard_bytes(carried_limit: u64) -> u64 {
    carried_limit / 2
}

/// Unabsorbed compile threshold for a shard currently serializing to `cache_bytes` on a
/// host with `carried_limit` from [`max_carried_shard_bytes`]. Returns `None` when the
/// shard is below [`min_saturated_shard_bytes`] so healthy small shards never rotate.
const fn saturation_threshold_for(cache_bytes: usize, carried_limit: u64) -> Option<u32> {
    let bytes = cache_bytes as u64;
    if bytes < min_saturated_shard_bytes(carried_limit) {
        None
    } else if bytes > carried_limit {
        Some(DENSE_SHARD_SATURATED_PIPELINES)
    } else {
        Some(SATURATED_SHARD_PIPELINES)
    }
}

/// A checkpoint rewrites a shard that has grown by one part in this many.
const CHECKPOINT_GROWTH: usize = 8;

/// A checkpoint rewrites a shard that got this many new pipelines, even if that is little
/// next to what it had.
const CHECKPOINT_PIPELINES: u32 = 48;

/// A checkpoint rewrites a shard with anything new once its file is this old. Until then, the
/// disk is not kept busy with files that hardly changed.
const CHECKPOINT_AGE: Duration = Duration::from_secs(30);

/// Whether a checkpoint rewrites a shard, given how much it has `grown` since it had
/// `saved_bytes`, the `new_pipelines` since then, and the `age` of its file.
fn is_ripe(grown: usize, saved_bytes: usize, new_pipelines: u32, age: Duration) -> bool {
    // Not everyone who compiles notes the pipelines, but then the shard grows.
    let has_new = new_pipelines > 0 || grown > 0;
    grown >= saved_bytes / CHECKPOINT_GROWTH
        || new_pipelines >= CHECKPOINT_PIPELINES
        || (has_new && age >= CHECKPOINT_AGE)
}

/// How long the last save waits for one that is running on another thread, and for the
/// compiles that keep it from writing a shard. Large compute shaders take 3 to 5 seconds.
const LAST_SAVE_TIMEOUT: Duration = Duration::from_secs(6);

/// Programs that must have been looked up in the single file of earlier versions before it
/// may be judged by what was found.
const LEGACY_MIN_LOOKUPS: usize = 64;

/// The single file of earlier versions is given up if fewer than one in this many programs
/// are found in it. It can take over 1 GiB of RAM and disk space.
const LEGACY_MIN_SHARE: usize = 8;

/// Atomically subtract `amount` from `counter`, saturating at `0`.
fn atomic_saturating_sub(counter: &AtomicU32, amount: u32) {
    if amount == 0 {
        return;
    }
    let mut current = counter.load(Ordering::Acquire);
    while current > 0 {
        let next = current.saturating_sub(amount);
        match counter.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

/// What a file contains, to tell whether a save would change it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileState {
    /// Size of the file, or 0 if there is none.
    file_bytes: u64,
    /// Serialized size of the cache just before it was saved, or after it was loaded. It
    /// grows with each pipeline that was not cached yet.
    cache_bytes: usize,
    /// When it was loaded or written.
    since: Instant,
}

/// When the last save ended and how long it took.
#[derive(Clone, Copy)]
struct LastSave {
    ended: Instant,
    cost: Duration,
}

/// One `VkPipelineCache` and what its file is known to contain.
struct Shard {
    /// Held shared by everyone who uses the handle, even during a save, so that
    /// [`DriverPipelineCache::open`] cannot replace it meanwhile.
    cache: RwLock<vk::PipelineCache>,
    /// Held shared while something is compiled against `cache`, and exclusively while it is
    /// serialized. Some drivers (NVIDIA) block that until the compiles are done, which can
    /// take half a minute.
    in_use: RwLock<()>,
    /// Held while something is compiled against `cache` if the driver cannot be trusted with
    /// several threads that do so, see [`DriverPipelineCache::serializes_gpl`].
    compile_lock: Mutex<()>,
    file: Mutex<Option<FileState>>,
    /// Pipelines compiled against `cache` that a checkpoint has not seen in the file yet. Those
    /// that the driver found in `cache` count too, see [`DriverPipelineCache::write_shard`].
    new_pipelines_since_save: AtomicU32,
    /// Non-empty temporary caches merged into `cache` whose `vkMergePipelineCaches` returned
    /// `VK_SUCCESS` without increasing `cache_bytes`. Stepped down by 1 on a growing merge and
    /// reset only when the shard is loaded or rotated.
    stalled_merges: AtomicU32,
    /// Pipelines confirmed to have compiled against `cache` (slow direct compiles or
    /// post-lookup background compiles) since the last observed growth or rotation.
    confirmed_compiles: AtomicU32,
    /// True while this program shard's in-memory `VkPipelineCache` has been evicted to
    /// reclaim host RAM (`cache` is `VK_NULL_HANDLE`, backed by `disk_path`).
    evicted: AtomicBool,
    /// Monotonic milliseconds since `DriverPipelineCache::created_at` when this shard was
    /// last leased, loaded, or updated.
    last_used_ms: AtomicU64,
    /// Best-known resident serialized size of this shard's in-memory `VkPipelineCache`
    /// (`0` while evicted or empty).
    resident_bytes: AtomicUsize,
    /// Leaf copy of this shard's on-disk path populated by `open()`, allowing
    /// `ensure_shard_loaded` to reload without acquiring `DriverPipelineCache::path`
    /// (preserving the `path (0) -> gpl_compile_lock (1) -> pipeline_lifecycle (2) ->
    /// Shard::in_use (3) -> Shard::compile_lock (4) -> Shard::cache (5)` lock order).
    disk_path: RwLock<Option<PathBuf>>,
}

impl Shard {
    const fn new(cache: vk::PipelineCache) -> Self {
        Self {
            cache: RwLock::new(cache),
            in_use: RwLock::new(()),
            compile_lock: Mutex::new(()),
            file: Mutex::new(None),
            new_pipelines_since_save: AtomicU32::new(0),
            stalled_merges: AtomicU32::new(0),
            confirmed_compiles: AtomicU32::new(0),
            evicted: AtomicBool::new(false),
            last_used_ms: AtomicU64::new(0),
            resident_bytes: AtomicUsize::new(0),
            disk_path: RwLock::new(None),
        }
    }

    fn handle(&self) -> vk::PipelineCache {
        *self.cache.read()
    }

    /// Lease the cache with the guards of `in_use` and, if necessary, `compile_lock`.
    fn lease<'a>(
        &'a self,
        in_use: RwLockReadGuard<'a, ()>,
        compile: Option<MutexGuard<'a, ()>>,
    ) -> CacheLease<'a> {
        let handle = self.cache.read();
        CacheLease {
            cache: *handle,
            _handle: Some(handle),
            _compile: compile,
            _in_use: Some(in_use),
            _legacy: None,
        }
    }
}

/// Which shards a save writes.
#[derive(Clone, Copy)]
enum SaveScope {
    /// Those with anything new, unless something is being compiled against them.
    Idle,
    /// Like `Idle`, but only those that are worth it, see [`is_ripe`].
    Ripe,
    /// Like `Idle`, but compiles get until then to end.
    All(Instant),
}

/// What became of a shard during a save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// The file already had everything.
    Current,
    Written,
    /// Something is being compiled against it.
    Busy,
    /// It has not grown enough for a checkpoint.
    Unripe,
    /// The driver or the disk failed.
    Failed,
}

/// The single file that earlier versions kept, which is only read.
struct LegacyCache {
    cache: vk::PipelineCache,
    path: PathBuf,
    /// Programs that were looked up in it, and those of them that it had.
    looked_up: AtomicUsize,
    found: AtomicUsize,
}

/// Where the pipelines of a program are cached.
#[derive(Clone, Copy, Default)]
struct Home {
    shard: usize,
    /// Whether they were found in the [`LegacyCache`].
    legacy: bool,
}

/// The cache to compile the pipelines of a program against, for as long as this lives.
pub struct CacheLease<'a> {
    cache: vk::PipelineCache,
    /// Keeps the cache of a [`Shard`] alive.
    _handle: Option<RwLockReadGuard<'a, vk::PipelineCache>>,
    /// Keeps others from compiling against the cache, where that is necessary.
    _compile: Option<MutexGuard<'a, ()>>,
    /// Keeps saves away.
    _in_use: Option<RwLockReadGuard<'a, ()>>,
    /// Keeps the [`LegacyCache`] alive.
    _legacy: Option<RwLockReadGuard<'a, Option<LegacyCache>>>,
}

impl CacheLease<'_> {
    /// A lease of no cache at all, which has a null handle.
    const fn none() -> Self {
        Self {
            cache: vk::PipelineCache::null(),
            _handle: None,
            _compile: None,
            _in_use: None,
            _legacy: None,
        }
    }

    /// The handle, which is null if the driver could not create the cache.
    pub const fn cache(&self) -> vk::PipelineCache {
        self.cache
    }
}

/// Kinds of work that [`PsoStats`] tells apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoWork {
    /// Graphics pipelines linked from libraries on the render thread.
    GfxFastLink,
    /// Graphics pipelines compiled as a whole on the render thread.
    GfxMono,
    /// Shader libraries the render thread compiled or waited for.
    GfxLib,
    /// Compute pipelines compiled on the render thread.
    Compute,
    /// Compute pipelines the render thread waited for while a worker compiled them.
    ComputeWait,
    /// Graphics programs compiled by background workers.
    GfxBackground,
    /// Compute pipelines compiled by background workers.
    ComputeBackground,
}

impl PsoWork {
    const ALL: [(Self, &'static str); 7] = [
        (Self::GfxFastLink, "gfx_fast_link"),
        (Self::GfxMono, "gfx_mono"),
        (Self::GfxLib, "gfx_lib"),
        (Self::Compute, "compute"),
        (Self::ComputeWait, "compute_wait"),
        (Self::GfxBackground, "bg_gfx"),
        (Self::ComputeBackground, "bg_compute"),
    ];
}

/// From how long on a pipeline was compiled for sure, instead of found in a cache.
const SLOW_PSO: Duration = Duration::from_millis(20);

#[derive(Default)]
struct PsoCounter {
    count: AtomicU64,
    /// How many of them took at least [`SLOW_PSO`].
    slow: AtomicU64,
    nanos: AtomicU64,
}

/// Number and duration of pipeline compiles by [`PsoWork`] since the last report.
#[derive(Default)]
pub struct PsoStats([PsoCounter; PsoWork::ALL.len()]);

impl PsoStats {
    /// Note that `work` took `elapsed`.
    pub fn record(&self, work: PsoWork, elapsed: Duration) {
        let counter = &self.0[work as usize];
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        counter.count.fetch_add(1, Ordering::Relaxed);
        counter.nanos.fetch_add(nanos, Ordering::Relaxed);
        if elapsed >= SLOW_PSO {
            counter.slow.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Describe what was recorded since the last call as `kind=count/slow/ms`, or return
    /// `None` if that is nothing.
    pub fn take_report(&self) -> Option<String> {
        let mut report = Vec::new();
        for (work, name) in PsoWork::ALL {
            let counter = &self.0[work as usize];
            let count = counter.count.swap(0, Ordering::Relaxed);
            let slow = counter.slow.swap(0, Ordering::Relaxed);
            let millis = counter.nanos.swap(0, Ordering::Relaxed) / 1_000_000;
            if count > 0 {
                report.push(format!("{name}={count}/{slow}/{millis}ms"));
            }
        }
        (!report.is_empty()).then(|| report.join(" "))
    }
}

/// A number that only depends on the SPIR-V of a program, on any host and in any session
/// (FNV-1a, but 8 bytes at a time).
fn spirv_hash(stages: &[(ShaderStage, Vec<u8>)]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (_, code) in stages {
        for chunk in code.chunks(8) {
            let mut bytes = [0; 8];
            bytes[..chunk.len()].copy_from_slice(chunk);
            hash = (hash ^ u64::from_le_bytes(bytes)).wrapping_mul(PRIME);
            // The product only carries upwards, and the shard is taken from the low bits.
            hash ^= hash >> 32;
        }
    }
    hash
}

/// The device's `VkPipelineCache` objects and the files they are saved to.
///
/// [`Self::destroy`] has to be called once nothing uses the caches anymore. Any of them may
/// be null, and is ignored then.
pub struct DriverPipelineCache {
    device: ash::Device,
    /// The caches for everything that belongs to a program, by [`Home::shard`], and last the
    /// one for what only the render thread compiles: small helpers and linked pipelines.
    shards: Box<[Shard]>,
    /// The file of earlier versions, if there still is one that is of use.
    legacy: RwLock<Option<LegacyCache>>,
    /// Where the pipelines of each live program are cached.
    homes: RwLock<HashMap<u64, Home>>,
    /// Where to save, once known: the file of earlier versions, next to which the shards
    /// are. Locked for the whole of a load or save, so two threads never write a file at
    /// once.
    path: Mutex<Option<PathBuf>>,
    /// Pipelines compiled this session.
    compiled: AtomicU64,
    /// Value of `compiled` covered by the last save that left nothing out.
    saved: AtomicU64,
    /// Set while the game loads: prewarming only looks for what the files already had.
    startup_lookup: AtomicBool,
    /// Whether the device can look a pipeline up without compiling it. Set by
    /// [`Self::begin_startup_lookup`].
    can_look_up: AtomicBool,
    /// Decides whether there is room for more prewarm workers.
    vram: VramPressure,
    last_save: Mutex<Option<LastSave>>,
    stats: PsoStats,
    /// Whether graphics pipeline libraries have to be created one at a time, and pipelines of
    /// any kind one at a time per cache.
    serialize_gpl: bool,
    /// Whether `self.device` supports creating temporary `VkPipelineCache` handles for
    /// lock-free background compute compiles and busy-shard spill-and-merge.
    ///
    /// Always `true` on real Vulkan devices (`new_with_options`) and `false` for mock test
    /// devices (`with_caches` / `serialized`) that do not stub `vkCreatePipelineCache`.
    can_create_temp_cache: bool,
    /// Serialized byte length of a freshly created empty `VkPipelineCache` on this device
    /// (the driver's cache header size, or `0` for mock devices).
    empty_cache_bytes: usize,
    /// Carried shard size target for this host's RAM (see [`max_carried_shard_bytes`]).
    carried_shard_bytes: u64,
    /// Lock-free hint that [`Self::pending_merges`] has at least one temporary cache waiting
    /// to be merged into its home shard.
    has_pending_merges: AtomicBool,
    /// Temporary `VkPipelineCache` handles produced while a home shard was busy (or by
    /// background compute compiles under `serialize_gpl`), paired with their target shard
    /// index. Leaf lock: never acquire another lock while holding this mutex.
    pending_merges: Mutex<Vec<(usize, vk::PipelineCache)>>,
    /// Held while a graphics pipeline library is created or linked, if `serialize_gpl` is set.
    gpl_compile_lock: Mutex<()>,
    /// Held shared while pipelines are created, and exclusively while any are destroyed.
    /// Vulkan allows both at once, but NVIDIA's driver was seen to crash.
    pipeline_lifecycle: RwLock<()>,
    /// Pipelines that nobody uses anymore, until [`Self::drain_pending_pipeline_destroys`]
    /// gets to them.
    pending_pipeline_destroys: Mutex<Vec<vk::Pipeline>>,
    /// Epoch anchor for monotonic per-shard `last_used_ms` timestamps.
    created_at: Instant,
}

impl DriverPipelineCache {
    /// [`Self::new_with_options`] for a driver that can be trusted with several threads.
    #[cfg(test)]
    pub fn new(device: ash::Device, shards: usize) -> Self {
        Self::new_with_options(device, shards, false)
    }

    /// Create `shards` caches for programs and one for everything else, without files yet.
    /// `serialize_gpl` is what [`Self::serializes_gpl`] returns from then on.
    pub fn new_with_options(device: ash::Device, shards: usize, serialize_gpl: bool) -> Self {
        let info = vk::PipelineCacheCreateInfo::default();
        let caches: Vec<vk::PipelineCache> = (0..=shards.max(1))
            // SAFETY: valid create info; destroyed by `destroy`.
            .map(|_| unsafe { device.create_pipeline_cache(&info, None) }.unwrap_or_default())
            .collect();
        let empty_cache_bytes = caches
            .first()
            .copied()
            .filter(|&cache| cache != vk::PipelineCache::null())
            .and_then(|cache| query_cache_bytes(&device, cache))
            .unwrap_or(0);
        Self {
            serialize_gpl,
            can_create_temp_cache: true,
            empty_cache_bytes,
            ..Self::with_caches(device, caches)
        }
    }

    /// Use existing caches: those for programs, and last the one for everything else.
    fn with_caches(device: ash::Device, caches: Vec<vk::PipelineCache>) -> Self {
        assert!(caches.len() > 1, "programs need a cache too");
        Self {
            device,
            shards: caches.into_iter().map(Shard::new).collect(),
            legacy: RwLock::new(None),
            homes: RwLock::default(),
            path: Mutex::new(None),
            compiled: AtomicU64::new(0),
            saved: AtomicU64::new(0),
            startup_lookup: AtomicBool::new(false),
            can_look_up: AtomicBool::new(false),
            vram: VramPressure::new(),
            last_save: Mutex::new(None),
            stats: PsoStats::default(),
            serialize_gpl: false,
            can_create_temp_cache: false,
            empty_cache_bytes: 0,
            carried_shard_bytes: max_carried_shard_bytes(total_host_ram_kib()),
            has_pending_merges: AtomicBool::new(false),
            pending_merges: Mutex::new(Vec::new()),
            gpl_compile_lock: Mutex::new(()),
            pipeline_lifecycle: RwLock::new(()),
            pending_pipeline_destroys: Mutex::new(Vec::new()),
            created_at: Instant::now(),
        }
    }

    /// For tests without a driver, or that compile everything against `cache`.
    #[cfg(test)]
    pub fn with_single(device: ash::Device, cache: vk::PipelineCache) -> Self {
        Self::with_caches(device, vec![cache, vk::PipelineCache::null()])
    }

    /// For tests of a driver that [`Self::serializes_gpl`], with the caches for programs, and
    /// last the one for everything else.
    #[cfg(test)]
    pub fn serialized(device: ash::Device, caches: Vec<vk::PipelineCache>) -> Self {
        Self {
            serialize_gpl: true,
            ..Self::with_caches(device, caches)
        }
    }

    /// The file that the pipelines of a program are saved to.
    #[cfg(test)]
    pub fn program_file(&self, program_id: u64) -> Option<PathBuf> {
        let path = self.path.lock().clone()?;
        Some(self.shard_path(&path, &self.shards[self.home(program_id).shard]))
    }

    /// Resets per-title state and replaces every program shard with a fresh empty
    /// `VkPipelineCache` so this cache can be reused for another title in an offline
    /// pre-compile batch without cross-title PSO bleed.
    ///
    /// Preserves the primary shard's `VkPipelineCache` handle because
    /// `VulkanDevice::pipeline_cache` retains a copy of [`Self::primary`].
    /// Callers must stop prewarmers before calling this method.
    #[allow(clippy::significant_drop_tightening)] // Holds `path` to prevent concurrent open/save.
    pub fn reset_for_next_title(&self) {
        let mut path_guard = self.path.lock();
        self.drain_pending_pipeline_destroys(true);
        let pending = {
            let mut guard = self.pending_merges.lock();
            self.has_pending_merges.store(false, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        for (_, temp) in pending {
            if temp != vk::PipelineCache::null() {
                // SAFETY: prewarmers are stopped and `temp` is owned exclusively here.
                unsafe { self.device.destroy_pipeline_cache(temp, None) };
            }
        }
        let legacy = self.legacy.write().take();
        if let Some(legacy) = legacy {
            if legacy.cache != vk::PipelineCache::null() {
                // SAFETY: prewarmers are stopped and no `CacheLease` holds `legacy`.
                unsafe { self.device.destroy_pipeline_cache(legacy.cache, None) };
            }
        }
        self.homes.write().clear();
        self.startup_lookup.store(false, Ordering::Release);
        self.can_look_up.store(false, Ordering::Release);
        self.compiled.store(0, Ordering::Release);
        self.saved.store(0, Ordering::Release);
        *self.last_save.lock() = None;

        let create_info = vk::PipelineCacheCreateInfo::default();
        for shard in &self.shards[..self.program_shards()] {
            let _idle = shard.in_use.write();
            if self.can_create_temp_cache {
                // SAFETY: valid default create info; swapped into `shard.cache` below.
                if let Ok(fresh) = unsafe { self.device.create_pipeline_cache(&create_info, None) }
                {
                    if fresh != vk::PipelineCache::null() {
                        let old = {
                            let mut handle = shard.cache.write();
                            std::mem::replace(&mut *handle, fresh)
                        };
                        if old != vk::PipelineCache::null() {
                            // SAFETY: `_idle` guarantees no active `CacheLease` references `old`.
                            unsafe { self.device.destroy_pipeline_cache(old, None) };
                        }
                    }
                }
            }
            *shard.file.lock() = None;
            shard.new_pipelines_since_save.store(0, Ordering::Release);
            shard.stalled_merges.store(0, Ordering::Release);
            shard.confirmed_compiles.store(0, Ordering::Release);
        }

        // Preserve the primary shard handle (`VulkanDevice::pipeline_cache` holds a copy).
        let primary = &self.shards[self.program_shards()];
        {
            let _idle = primary.in_use.write();
            *primary.file.lock() = None;
            primary.new_pipelines_since_save.store(0, Ordering::Release);
            primary.stalled_merges.store(0, Ordering::Release);
            primary.confirmed_compiles.store(0, Ordering::Release);
        }

        *path_guard = None;
        drop(path_guard);
        trim_process_heap();
    }

    /// Destroy all caches, and the pipelines that are still to be destroyed.
    ///
    /// # Safety
    ///
    /// Nothing may use the caches anymore, and this must not be called twice.
    pub unsafe fn destroy(&self) {
        self.drain_pending_pipeline_destroys(true);
        let pending = {
            let mut guard = self.pending_merges.lock();
            self.has_pending_merges.store(false, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        for (_, temp) in pending {
            // SAFETY: see above. Null handles are ignored.
            unsafe { self.device.destroy_pipeline_cache(temp, None) };
        }
        let legacy = self.legacy.write().take().map(|legacy| legacy.cache);
        for cache in self.shards.iter().map(Shard::handle).chain(legacy) {
            // SAFETY: see above. Null handles are ignored.
            unsafe { self.device.destroy_pipeline_cache(cache, None) };
        }
    }

    /// The cache for what does not belong to a program. It stays the same until
    /// [`Self::destroy`].
    pub fn primary(&self) -> vk::PipelineCache {
        self.shards[self.program_shards()].handle()
    }

    /// Whether graphics pipeline libraries are created one at a time, by whoever has
    /// [`Self::lock_gpl_compile`].
    pub const fn serializes_gpl(&self) -> bool {
        self.serialize_gpl
    }

    /// Wait until it is the turn of this thread to create a graphics pipeline library, or to
    /// link some. `None` if there is no need to take turns.
    ///
    /// This comes before [`Self::pipeline_create_guard`] and every lease.
    pub fn lock_gpl_compile(&self) -> Option<MutexGuard<'_, ()>> {
        self.serialize_gpl.then(|| self.gpl_compile_lock.lock())
    }

    /// [`Self::lock_gpl_compile`] for a prewarmer that needs [`Self::lease_shard`] next. It
    /// first waits until nobody else has the cache of the program: a compute shader can take
    /// seconds, and the render thread may need its turn meanwhile.
    pub fn lock_gpl_compile_for(&self, program_id: u64) -> Option<MutexGuard<'_, ()>> {
        if !self.serialize_gpl {
            return None;
        }
        loop {
            drop(self.lease_shard(program_id));
            let turn = self.gpl_compile_lock.lock();
            if self.try_lease_shard(program_id).is_some() {
                return Some(turn);
            }
        }
    }

    /// Keep pipelines from being destroyed anywhere on the device while one is created.
    ///
    /// This does not queue up behind a thread that waits to destroy some. Otherwise, the
    /// render thread and all workers would have to wait along with it for the longest compile
    /// that is running.
    pub fn pipeline_create_guard(&self) -> RwLockReadGuard<'_, ()> {
        self.pipeline_lifecycle.read_recursive()
    }

    /// Leave pipelines that nobody uses anymore to
    /// [`Self::drain_pending_pipeline_destroys`]. Never waits.
    pub fn queue_pipeline_destroy(&self, pipelines: impl IntoIterator<Item = vk::Pipeline>) {
        let live = pipelines
            .into_iter()
            .filter(|&pipeline| pipeline != vk::Pipeline::null());
        self.pending_pipeline_destroys.lock().extend(live);
    }

    /// Number of pipelines that are still to be destroyed.
    pub fn pending_pipeline_destroys(&self) -> usize {
        self.pending_pipeline_destroys.lock().len()
    }

    /// Destroy what [`Self::queue_pipeline_destroy`] got. While another thread creates or
    /// destroys pipelines, this waits for it if `blocking` is set, and does nothing otherwise.
    ///
    /// The caller must not hold a [`Self::pipeline_create_guard`] or a lease if it is
    /// `blocking`, nor anything that the render thread may need.
    #[allow(clippy::significant_drop_tightening)] // Keeps others from creating any meanwhile.
    pub fn drain_pending_pipeline_destroys(&self, blocking: bool) {
        if self.pending_pipeline_destroys() == 0 {
            return;
        }
        let guard = if blocking {
            Some(self.pipeline_lifecycle.write())
        } else {
            self.pipeline_lifecycle.try_write()
        };
        let Some(_guard) = guard else {
            return;
        };
        loop {
            // Others may add more meanwhile, and give up because `_guard` is taken.
            let batch = std::mem::take(&mut *self.pending_pipeline_destroys.lock());
            if batch.is_empty() {
                return;
            }
            for pipeline in batch {
                // SAFETY: whoever queued it was the last one to use it, and nobody else knows
                // it anymore. `_guard` keeps others from creating or destroying any meanwhile.
                unsafe { self.device.destroy_pipeline(pipeline, None) };
            }
        }
    }

    /// Number of caches for programs.
    fn program_shards(&self) -> usize {
        self.shards.len() - 1
    }

    /// How tight VRAM is for everyone who compiles against the caches.
    pub const fn vram(&self) -> &VramPressure {
        &self.vram
    }

    /// What compiling cost so far.
    pub const fn stats(&self) -> &PsoStats {
        &self.stats
    }

    /// Choose the cache for a new program from its SPIR-V, so that the same shaders end up
    /// in the same one in every session.
    pub fn add_program(&self, program_id: u64, stages: &[(ShaderStage, Vec<u8>)]) {
        let shards = self.program_shards() as u64;
        let shard = usize::try_from(spirv_hash(stages) % shards).unwrap_or(0);
        let home = Home {
            shard,
            legacy: false,
        };
        self.homes.write().insert(program_id, home);
    }

    /// Forget a deleted program.
    pub fn remove_program(&self, program_id: u64) {
        self.homes.write().remove(&program_id);
    }

    fn home(&self, program_id: u64) -> Home {
        self.homes
            .read()
            .get(&program_id)
            .copied()
            .unwrap_or_default()
    }

    /// The cache that has the pipelines of a program, which may be the file of an earlier
    /// version. Waits if it is being saved right now, and keeps saves away from it until the
    /// lease is dropped.
    pub fn lease(&self, program_id: u64) -> CacheLease<'_> {
        let home = self.home(program_id);
        self.lease_legacy(home)
            .unwrap_or_else(|| self.lease_shard(program_id))
    }

    /// Monotonic milliseconds elapsed since this cache was constructed.
    fn now_ms(&self) -> u64 {
        u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Record recent activity on `shard_idx` for LRU idle-shard eviction.
    fn touch_shard(&self, shard_idx: usize) {
        self.shards[shard_idx]
            .last_used_ms
            .store(self.now_ms(), Ordering::Relaxed);
    }

    /// Total estimated resident bytes across all program shards (`0..program_shards()`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.shards[..self.program_shards()]
            .iter()
            .map(|shard| shard.resident_bytes.load(Ordering::Relaxed))
            .sum()
    }

    /// Whether `shard_idx` has any queued temporary caches awaiting merge.
    fn has_pending_merges_for(&self, shard_idx: usize) -> bool {
        self.has_pending_merges.load(Ordering::Acquire)
            && self
                .pending_merges
                .lock()
                .iter()
                .any(|&(idx, _)| idx == shard_idx)
    }

    /// Reload an evicted program shard while holding `self.shards[shard_idx].in_use.write()`.
    ///
    /// Never locks `self.path`; reads the leaf `shard.disk_path` (or `path_override`)
    /// so calling from `lease_shard` / `try_lease_index` preserves the lock hierarchy.
    fn reload_shard_locked(&self, shard_idx: usize, path_override: Option<&Path>) -> bool {
        if shard_idx >= self.program_shards() {
            return true;
        }
        let shard = &self.shards[shard_idx];
        if !shard.evicted.load(Ordering::Acquire) {
            return true;
        }
        let owned_path = if path_override.is_some() {
            None
        } else {
            shard.disk_path.read().clone()
        };
        let disk_path = path_override.or(owned_path.as_deref());
        let max_bytes = max_shard_bytes(total_host_ram_kib());
        let (loaded, file_bytes) = disk_path.map_or((None, 0u64), |path| {
            let len = std::fs::metadata(path).map_or(0, |m| m.len());
            if len > 0 && len <= max_bytes {
                (self.read_cache(path), len)
            } else {
                (None, 0)
            }
        });
        let new_cache = loaded.or_else(|| {
            let info = vk::PipelineCacheCreateInfo::default();
            // SAFETY: valid default create info; installed into `shard.cache` below.
            unsafe { self.device.create_pipeline_cache(&info, None) }
                .ok()
                .filter(|&cache| cache != vk::PipelineCache::null())
        });
        let Some(new_cache) = new_cache else {
            return false;
        };
        *shard.cache.write() = new_cache;
        shard.evicted.store(false, Ordering::Release);
        let bytes = self.cache_bytes(new_cache);
        shard
            .resident_bytes
            .store(bytes.unwrap_or(0), Ordering::Release);
        *shard.file.lock() = bytes.map(|cache_bytes| FileState {
            file_bytes,
            cache_bytes,
            since: Instant::now(),
        });
        self.touch_shard(shard_idx);
        true
    }

    /// Ensure program shard `shard_idx` has a resident `VkPipelineCache`, reloading it
    /// from its leaf `disk_path` if previously evicted.
    ///
    /// Never locks `self.path` so callers holding `gpl_compile_lock` / `pipeline_lifecycle`
    /// respect the strict lock hierarchy.
    #[allow(clippy::significant_drop_tightening)] // Hold `in_use.write()` across reload + merge.
    fn ensure_shard_loaded(&self, shard_idx: usize, blocking: bool) -> bool {
        if shard_idx >= self.program_shards() {
            return true;
        }
        let shard = &self.shards[shard_idx];
        if !shard.evicted.load(Ordering::Acquire) {
            return true;
        }
        let idle = if blocking {
            Some(shard.in_use.write())
        } else {
            shard.in_use.try_write()
        };
        let Some(_idle) = idle else {
            return false;
        };
        if !self.reload_shard_locked(shard_idx, None) {
            return false;
        }
        self.merge_pending_for(shard_idx);
        true
    }

    /// Like [`Self::lease`], but never the file of an earlier version, which only has the
    /// pipelines that were looked up at startup: new ones would be gone after this session.
    ///
    /// Also waits for others that compile against the cache if the driver
    /// [`Self::serializes_gpl`]. No thread may have two leases of a cache then.
    pub fn lease_shard(&self, program_id: u64) -> CacheLease<'_> {
        let shard_idx = self.home(program_id).shard;
        let shard = &self.shards[shard_idx];
        for _ in 0..2 {
            let loaded = self.ensure_shard_loaded(shard_idx, true);
            let in_use = shard.in_use.read();
            if !shard.evicted.load(Ordering::Acquire) || !loaded {
                let compile = self.serialize_gpl.then(|| shard.compile_lock.lock());
                self.touch_shard(shard_idx);
                return shard.lease(in_use, compile);
            }
        }
        let in_use = shard.in_use.read();
        let compile = self.serialize_gpl.then(|| shard.compile_lock.lock());
        self.touch_shard(shard_idx);
        shard.lease(in_use, compile)
    }

    /// Like [`Self::lease_shard`], but `None` instead of waiting for anyone.
    pub fn try_lease_shard(&self, program_id: u64) -> Option<CacheLease<'_>> {
        self.try_lease_index(self.home(program_id).shard)
    }

    /// [`Self::try_lease_shard`] by the index of the shard.
    fn try_lease_index(&self, index: usize) -> Option<CacheLease<'_>> {
        let shard = &self.shards[index];
        if shard.evicted.load(Ordering::Acquire) && !self.ensure_shard_loaded(index, false) {
            return None;
        }
        let in_use = shard.in_use.try_read()?;
        if shard.evicted.load(Ordering::Acquire) {
            return None;
        }
        let compile = if self.serialize_gpl {
            Some(shard.compile_lock.try_lock()?)
        } else {
            None
        };
        self.touch_shard(index);
        Some(shard.lease(in_use, compile))
    }

    /// Like [`Self::try_lease_index`], waiting up to `timeout` so a brief checkpoint or
    /// sibling compile does not force a ~190ms cold recompile against a null cache.
    fn try_lease_index_for(&self, index: usize, timeout: Duration) -> Option<CacheLease<'_>> {
        let shard = &self.shards[index];
        if shard.evicted.load(Ordering::Acquire) {
            let _idle = shard.in_use.try_write_for(timeout)?;
            if !self.reload_shard_locked(index, None) {
                return None;
            }
            self.merge_pending_for(index);
        }
        let in_use = shard.in_use.try_read_for(timeout)?;
        if shard.evicted.load(Ordering::Acquire) {
            return None;
        }
        let compile = if self.serialize_gpl {
            Some(shard.compile_lock.try_lock_for(timeout)?)
        } else {
            None
        };
        self.touch_shard(index);
        Some(shard.lease(in_use, compile))
    }

    /// Whether any temporary pipeline caches are queued waiting to merge into their home shard.
    #[must_use]
    pub fn has_pending_merges(&self) -> bool {
        self.has_pending_merges.load(Ordering::Acquire)
    }

    /// Extract all pending temporary caches queued for `shard_idx`.
    #[allow(clippy::significant_drop_tightening)] // Keep `pending_merges` locked across flag clear.
    fn take_pending_merges_for(&self, shard_idx: usize) -> Vec<vk::PipelineCache> {
        if !self.has_pending_merges.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut to_merge = Vec::new();
        let mut pending = self.pending_merges.lock();
        let mut idx = 0;
        while idx < pending.len() {
            if pending[idx].0 == shard_idx {
                to_merge.push(pending.swap_remove(idx).1);
            } else {
                idx += 1;
            }
        }
        if pending.is_empty() {
            self.has_pending_merges.store(false, Ordering::Release);
        }
        drop(pending);
        to_merge
    }

    /// Replace a program shard's `VkPipelineCache` with a fresh empty cache, optionally
    /// seeding it by merging `seed_caches` before publishing the new handle.
    ///
    /// Caller MUST hold `self.shards[shard_idx].in_use.write()`. The primary shard
    /// (`shard_idx == self.program_shards()`) is never rotated because [`Self::primary`]
    /// hands out a copy of its handle to `VulkanDevice`.
    fn rotate_shard_locked(
        &self,
        shard_idx: usize,
        seed_caches: &[vk::PipelineCache],
    ) -> Option<vk::PipelineCache> {
        if shard_idx >= self.program_shards() || !self.can_create_temp_cache {
            return None;
        }
        let info = vk::PipelineCacheCreateInfo::default();
        // SAFETY: valid default create info; installed into `shard.cache` below.
        let fresh = unsafe { self.device.create_pipeline_cache(&info, None) }
            .ok()
            .filter(|&cache| cache != vk::PipelineCache::null())?;
        if !seed_caches.is_empty() {
            // SAFETY: `fresh` is newly created and exclusively owned here; `seed_caches` are live.
            if let Err(err) = unsafe { self.device.merge_pipeline_caches(fresh, seed_caches) } {
                tracing::warn!(
                    shard = shard_idx,
                    sources = seed_caches.len(),
                    ?err,
                    "vkMergePipelineCaches failed when seeding rotated pipeline cache shard"
                );
            }
        }
        let shard = &self.shards[shard_idx];
        let old = {
            let mut handle = shard.cache.write();
            std::mem::replace(&mut *handle, fresh)
        };
        if old != vk::PipelineCache::null() {
            // SAFETY: caller holds `shard.in_use.write()` and `shard.cache` now holds `fresh`,
            // so no `CacheLease` can still reference `old` (`primary` is excluded above).
            unsafe { self.device.destroy_pipeline_cache(old, None) };
        }
        *shard.file.lock() = None;
        shard.stalled_merges.store(0, Ordering::Release);
        shard.confirmed_compiles.store(0, Ordering::Release);
        shard.evicted.store(false, Ordering::Release);
        shard
            .resident_bytes
            .store(self.cache_bytes(fresh).unwrap_or(0), Ordering::Release);
        self.touch_shard(shard_idx);
        Some(fresh)
    }

    /// Merge and destroy `to_merge` into `self.shards[shard_idx]`, checking the `VkResult`
    /// and tracking whether non-empty temporary caches actually grew the destination shard.
    ///
    /// Caller MUST hold `self.shards[shard_idx].in_use.write()`, guaranteeing exclusive host
    /// access to the destination `VkPipelineCache` as required by `vkMergePipelineCaches`.
    fn merge_temps_into_shard(&self, shard_idx: usize, to_merge: Vec<vk::PipelineCache>) {
        if to_merge.is_empty() {
            return;
        }
        let mut non_empty_sources = 0_usize;
        let mut source_payload_bytes = 0_usize;
        for &temp in &to_merge {
            if temp != vk::PipelineCache::null() {
                if let Some(bytes) = self.cache_bytes(temp) {
                    if bytes > self.empty_cache_bytes {
                        non_empty_sources += 1;
                        source_payload_bytes =
                            source_payload_bytes.saturating_add(bytes - self.empty_cache_bytes);
                    }
                }
            }
        }
        let dst_cache = self.shards[shard_idx].handle();
        if dst_cache != vk::PipelineCache::null() {
            let before_bytes = self.cache_bytes(dst_cache);
            // SAFETY: `dst_cache` and every handle in `to_merge` are live on `self.device`;
            // caller holds `in_use.write()`, guaranteeing external synchronization on `dst_cache`.
            let merge_result = unsafe { self.device.merge_pipeline_caches(dst_cache, &to_merge) };
            if let Err(err) = merge_result {
                tracing::warn!(
                    shard = shard_idx,
                    sources = to_merge.len(),
                    non_empty_sources,
                    ?err,
                    "vkMergePipelineCaches failed for pipeline cache shard"
                );
                if non_empty_sources > 0 {
                    let _ = self.rotate_shard_locked(shard_idx, &to_merge);
                }
            } else {
                let after_bytes = self.cache_bytes(dst_cache);
                if let Some(after) = after_bytes {
                    self.shards[shard_idx]
                        .resident_bytes
                        .store(after, Ordering::Release);
                    self.touch_shard(shard_idx);
                }
                if let (Some(before), Some(after)) = (before_bytes, after_bytes) {
                    let shard = &self.shards[shard_idx];
                    if after > before {
                        let grown = after - before;
                        // Partial saturation can accept 1 pipeline out of several while silently
                        // dropping the rest; step down by 1 instead of wiping `stalled_merges`
                        // back to 0 so saturated dense shards still rotate.
                        atomic_saturating_sub(&shard.stalled_merges, 1);
                        if source_payload_bytes > 0 && grown >= source_payload_bytes / 2 {
                            let absorbed = u32::try_from(non_empty_sources).unwrap_or(u32::MAX);
                            atomic_saturating_sub(&shard.confirmed_compiles, absorbed);
                        }
                    } else if non_empty_sources > 0 {
                        if let Some(threshold) =
                            saturation_threshold_for(before, self.carried_shard_bytes)
                        {
                            let added = u32::try_from(non_empty_sources).unwrap_or(u32::MAX);
                            let stalled = shard
                                .stalled_merges
                                .fetch_add(added, Ordering::AcqRel)
                                .saturating_add(added);
                            if stalled >= threshold {
                                tracing::warn!(
                                    shard = shard_idx,
                                    cache_bytes = before,
                                    stalled_merges = stalled,
                                    threshold,
                                    "pipeline cache shard stopped growing after merges; rotating saturated shard"
                                );
                                let _ = self.rotate_shard_locked(shard_idx, &to_merge);
                            }
                        }
                    }
                }
            }
        }
        for temp in to_merge {
            // SAFETY: temporary caches are owned exclusively here and are no longer used.
            unsafe { self.device.destroy_pipeline_cache(temp, None) };
        }
    }

    /// Merge and destroy all pending temporary caches targeting `shard_idx`.
    ///
    /// Caller MUST hold `self.shards[shard_idx].in_use.write()`, guaranteeing exclusive host
    /// access to the destination `VkPipelineCache` as required by `vkMergePipelineCaches`.
    fn merge_pending_for(&self, shard_idx: usize) {
        let to_merge = self.take_pending_merges_for(shard_idx);
        self.merge_temps_into_shard(shard_idx, to_merge);
    }

    /// Best-effort non-blocking merge of any pending temporary caches for `shard_idx`.
    #[allow(clippy::significant_drop_tightening)] // Keep `in_use.write()` across merge.
    fn try_merge_pending_for(&self, shard_idx: usize) {
        if !self.has_pending_merges.load(Ordering::Acquire)
            || self.shards[shard_idx].evicted.load(Ordering::Acquire)
        {
            return;
        }
        if let Some(_idle) = self.shards[shard_idx].in_use.try_write() {
            if !self.shards[shard_idx].evicted.load(Ordering::Acquire) {
                self.merge_pending_for(shard_idx);
            }
        }
    }

    /// Merge `temp` into `shards[shard_idx]` immediately if the shard is idle and resident,
    /// otherwise enqueue it for the next reload, idle lookup, compile, or shard save.
    #[allow(clippy::significant_drop_tightening)] // Keep locks across merge / flag update.
    fn merge_or_enqueue_temp_cache(&self, shard_idx: usize, temp: vk::PipelineCache) {
        let shard = &self.shards[shard_idx];
        if !shard.evicted.load(Ordering::Acquire) {
            if let Some(idle) = shard.in_use.try_write() {
                if !shard.evicted.load(Ordering::Acquire) {
                    let mut to_merge = self.take_pending_merges_for(shard_idx);
                    to_merge.push(temp);
                    self.merge_temps_into_shard(shard_idx, to_merge);
                    drop(idle);
                    return;
                }
            }
        }
        let mut pending = self.pending_merges.lock();
        pending.push((shard_idx, temp));
        self.has_pending_merges.store(true, Ordering::Release);
    }

    /// Compile a background compute pipeline for `program_id`.
    ///
    /// When the driver serializes compiles per cache (`serialize_gpl`), compiles into an
    /// isolated temporary `VkPipelineCache` so slow background compute builds never hold a
    /// shard's `compile_lock` or `in_use` lock and stall foreground graphics library creation
    /// or cache checkpointing. Once compiled, the temporary cache is merged back into the
    /// program's home shard immediately if idle or queued for the next idle access/save.
    pub fn create_compute_background<T>(
        &self,
        program_id: u64,
        create: impl FnOnce(vk::PipelineCache) -> Option<T>,
    ) -> Option<T> {
        let home = self.home(program_id);
        if self.serialize_gpl
            && self.can_create_temp_cache
            && (self.shards[home.shard].handle() != vk::PipelineCache::null()
                || self.shards[home.shard].evicted.load(Ordering::Acquire))
        {
            let info = vk::PipelineCacheCreateInfo::default();
            // SAFETY: valid default create info; merged or destroyed below.
            let temp = unsafe { self.device.create_pipeline_cache(&info, None) }
                .ok()
                .filter(|&cache| cache != vk::PipelineCache::null());
            if let Some(temp) = temp {
                let out = create(temp);
                if out.is_some() {
                    self.merge_or_enqueue_temp_cache(home.shard, temp);
                } else {
                    // SAFETY: `temp` was never shared and produced no pipeline.
                    unsafe { self.device.destroy_pipeline_cache(temp, None) };
                }
                return out;
            }
        }
        let lease = self.lease_shard(program_id);
        create(lease.cache())
    }

    /// Have `create` make a pipeline of a program without ever waiting for its cache, as the
    /// render thread needs it. `create` has to add the flags it gets to those of the
    /// pipeline, and is called once more if the first call was only a lookup that failed.
    ///
    /// What has to be compiled ends up in a cache that is saved, unless that is being saved
    /// right now or cannot be shared with whoever compiles against it. When the home shard
    /// stays busy beyond the brief wait window on a real Vulkan device, compiles into a
    /// temporary cache and merges it back into the home shard so the pipeline is still
    /// persisted on disk instead of falling back to `VK_NULL_HANDLE`. The file of an earlier
    /// version is only looked through, for programs that it had at startup.
    ///
    /// Nothing is destroyed meanwhile. Libraries need [`Self::create_library`].
    #[allow(clippy::significant_drop_tightening)] // Keeps new saves away meanwhile.
    pub fn create_pipeline<T, E>(
        &self,
        program_id: u64,
        create: impl Fn(vk::PipelineCache, vk::PipelineCreateFlags) -> Result<T, E>,
    ) -> Result<T, E> {
        let _lifecycle = self.pipeline_create_guard();
        let home = self.home(program_id);
        self.try_merge_pending_for(home.shard);
        if home.legacy {
            // That file is only loaded on devices that support this flag.
            let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            let found = create(self.try_lease(program_id).cache(), flags);
            if found.is_ok() {
                return found;
            }
        }
        let lease = self
            .try_lease_index(home.shard)
            .or_else(|| self.try_lease_index_for(home.shard, Duration::from_millis(25)));
        if let Some(lease) = lease {
            let started = Instant::now();
            let created = create(lease.cache(), vk::PipelineCreateFlags::empty());
            if created.is_ok() {
                let shard = &self.shards[home.shard];
                shard
                    .new_pipelines_since_save
                    .fetch_add(1, Ordering::AcqRel);
                if started.elapsed() >= SLOW_PSO {
                    shard.confirmed_compiles.fetch_add(1, Ordering::AcqRel);
                }
            }
            return created;
        }
        if self.can_create_temp_cache
            && (self.shards[home.shard].handle() != vk::PipelineCache::null()
                || self.shards[home.shard].evicted.load(Ordering::Acquire))
        {
            let info = vk::PipelineCacheCreateInfo::default();
            // SAFETY: valid default create info; merged or destroyed below.
            let temp = unsafe { self.device.create_pipeline_cache(&info, None) }
                .ok()
                .filter(|&cache| cache != vk::PipelineCache::null());
            if let Some(temp) = temp {
                let started = Instant::now();
                let created = create(temp, vk::PipelineCreateFlags::empty());
                if created.is_ok() {
                    let shard = &self.shards[home.shard];
                    shard
                        .new_pipelines_since_save
                        .fetch_add(1, Ordering::AcqRel);
                    if started.elapsed() >= SLOW_PSO {
                        shard.confirmed_compiles.fetch_add(1, Ordering::AcqRel);
                    }
                    self.merge_or_enqueue_temp_cache(home.shard, temp);
                } else {
                    // SAFETY: `temp` was never shared and produced no pipeline.
                    unsafe { self.device.destroy_pipeline_cache(temp, None) };
                }
                return created;
            }
        }
        // Without a lease or temporary cache, there is nothing new to save.
        create(vk::PipelineCache::null(), vk::PipelineCreateFlags::empty())
    }

    /// [`Self::create_pipeline`] for a graphics pipeline library, once it is the turn of this
    /// thread, see [`Self::lock_gpl_compile`].
    pub fn create_library<T, E>(
        &self,
        program_id: u64,
        create: impl Fn(vk::PipelineCache, vk::PipelineCreateFlags) -> Result<T, E>,
    ) -> Result<T, E> {
        let _turn = self.lock_gpl_compile();
        self.create_pipeline(program_id, create)
    }

    /// Like [`Self::create_library`], for libraries that do not belong to a program, and for
    /// linking some. `create` gets [`Self::primary`], or a null handle while that is being
    /// saved.
    pub fn create_shared_library<T>(&self, create: impl FnOnce(vk::PipelineCache) -> T) -> T {
        let _turn = self.lock_gpl_compile();
        let _lifecycle = self.pipeline_create_guard();
        let shared_idx = self.program_shards();
        let lease = self
            .try_lease_index(shared_idx)
            .or_else(|| self.try_lease_index_for(shared_idx, Duration::from_millis(25)))
            .unwrap_or_else(CacheLease::none);
        let out = create(lease.cache());
        let has_cache = lease.cache() != vk::PipelineCache::null();
        drop(lease);
        if has_cache {
            self.shards[shared_idx]
                .new_pipelines_since_save
                .fetch_add(1, Ordering::AcqRel);
        }
        out
    }

    /// Like [`Self::lease`], but with a null handle instead of waiting for anyone. Only good
    /// for lookups, because the file of an earlier version does not keep what is compiled
    /// against it.
    pub fn try_lease(&self, program_id: u64) -> CacheLease<'_> {
        self.lease_legacy(self.home(program_id))
            .or_else(|| self.try_lease_shard(program_id))
            .unwrap_or_else(CacheLease::none)
    }

    fn lease_legacy(&self, home: Home) -> Option<CacheLease<'_>> {
        if !home.legacy {
            return None;
        }
        let legacy = self.legacy.read();
        let cache = legacy.as_ref()?.cache;
        Some(CacheLease {
            cache,
            _handle: None,
            _compile: None,
            _in_use: None,
            _legacy: Some(legacy),
        })
    }

    /// Have the prewarmers only look pipelines up in the caches and queue the missing
    /// ones, instead of compiling them on the threads that load the game. The file of an
    /// earlier version is looked through too, if there is one.
    ///
    /// Requires the `pipelineCreationCacheControl` device feature.
    pub fn begin_startup_lookup(&self) {
        let path = self.path.lock().clone();
        if let Some(path) = path {
            *self.legacy.write() = self.load_legacy(path);
        }
        self.can_look_up.store(true, Ordering::Release);
        self.startup_lookup.store(true, Ordering::Release);
    }

    /// Whether [`Self::look_up`] works on this device, which is known once
    /// [`Self::begin_startup_lookup`] was called.
    pub fn can_look_up(&self) -> bool {
        self.can_look_up.load(Ordering::Acquire)
    }

    fn load_legacy(&self, path: PathBuf) -> Option<LegacyCache> {
        Some(LegacyCache {
            cache: self.read_cache(&path)?,
            path,
            looked_up: AtomicUsize::new(0),
            found: AtomicUsize::new(0),
        })
    }

    /// Create a cache with what the file at `path` has, which is not kept in RAM.
    fn read_cache(&self, path: &Path) -> Option<vk::PipelineCache> {
        let data = std::fs::read(path).ok().filter(|data| !data.is_empty())?;
        let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
        // SAFETY: `data` outlives the call.
        unsafe { self.device.create_pipeline_cache(&info, None) }.ok()
    }

    /// Whether prewarming has to leave alone what is not in the caches.
    pub fn is_startup_lookup(&self) -> bool {
        self.startup_lookup.load(Ordering::Acquire)
    }

    /// Look the pipelines of a program up: `find` gets each cache that may have them, and
    /// must not compile anything. Whichever has them is used for the program from then on.
    pub fn look_up<T>(
        &self,
        program_id: u64,
        find: impl Fn(vk::PipelineCache) -> Option<T>,
    ) -> Option<T> {
        self.try_merge_pending_for(self.home(program_id).shard);
        let found = find(self.lease(program_id).cache());
        if found.is_some() {
            return found;
        }
        let guard = self.legacy.read();
        let legacy = guard.as_ref()?;
        legacy.looked_up.fetch_add(1, Ordering::Relaxed);
        let found = find(legacy.cache)?;
        legacy.found.fetch_add(1, Ordering::Relaxed);
        if let Some(home) = self.homes.write().get_mut(&program_id) {
            home.legacy = true;
        }
        drop(guard);
        Some(found)
    }

    /// End what [`Self::begin_startup_lookup`] started. Returns `false` if there was
    /// nothing to end.
    pub fn finish_startup_lookup(&self) -> bool {
        let ended = self.is_startup_lookup() && self.startup_lookup.swap(false, Ordering::AcqRel);
        if ended {
            self.drop_useless_legacy();
        }
        ended
    }

    /// Delete the file of an earlier version if hardly any program was found in it. It would
    /// be loaded in each session for nothing otherwise.
    fn drop_useless_legacy(&self) {
        let is_useless = |legacy: &mut LegacyCache| {
            let looked_up = legacy.looked_up.load(Ordering::Relaxed);
            is_legacy_useless(looked_up, legacy.found.load(Ordering::Relaxed))
        };
        let Some(legacy) = self.legacy.write().take_if(is_useless) else {
            return;
        };
        for home in self.homes.write().values_mut() {
            home.legacy = false;
        }
        // SAFETY: every lease of the cache holds the lock that it was just taken out of, and
        // new ones no longer get it.
        unsafe { self.device.destroy_pipeline_cache(legacy.cache, None) };
        let removed = std::fs::remove_file(&legacy.path).is_ok();
        tracing::info!(
            "Dropped the pipeline cache of an earlier version, which had {} of {} programs (file removed: {removed}).",
            legacy.found.into_inner(),
            legacy.looked_up.into_inner(),
        );
    }

    /// Note a newly compiled pipeline.
    pub fn record_compiled(&self) {
        self.compiled.fetch_add(1, Ordering::AcqRel);
    }

    /// Like [`Self::record_compiled`], for one that was compiled against what
    /// [`Self::lease_shard`] returned for its program.
    pub fn record_program_compiled(&self, program_id: u64) {
        let shard = &self.shards[self.home(program_id).shard];
        shard
            .new_pipelines_since_save
            .fetch_add(1, Ordering::AcqRel);
        if self.can_look_up() {
            shard.confirmed_compiles.fetch_add(1, Ordering::AcqRel);
        }
        self.record_compiled();
    }

    /// Pipelines compiled this session.
    pub fn compiled(&self) -> u64 {
        self.compiled.load(Ordering::Acquire)
    }

    /// Whether pipelines were compiled (or temporary caches are pending merge) since the
    /// last save that left nothing out.
    pub fn has_unsaved(&self) -> bool {
        self.compiled() != self.saved.load(Ordering::Acquire) || self.has_pending_merges()
    }

    /// Load the files that belong to `path` into the caches and save there from now on.
    /// Drivers ignore data written by another driver or GPU.
    ///
    /// Merging needs exclusive access to the caches, so this has to run before
    /// pipelines are compiled.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn open(&self, path: PathBuf) {
        let mut current = self.path.lock();
        let max_bytes = max_shard_bytes(total_host_ram_kib());
        let threads = load_threads(std::thread::available_parallelism().map_or(1, usize::from));
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.min(self.shards.len()) {
                scope.spawn(|| {
                    while let Some(shard) = self.shards.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let sp = self.shard_path(&path, shard);
                        *shard.disk_path.write() = Some(sp.clone());
                        self.load(shard, &sp, max_bytes);
                    }
                });
            }
        });
        // The files were in RAM, and the threads that read them are gone.
        trim_process_heap();
        *current = Some(path);
    }

    /// The file of a shard, next to the one that earlier versions kept at `path`.
    fn shard_path(&self, path: &Path, shard: &Shard) -> PathBuf {
        let programs = &self.shards[..self.program_shards()];
        let index = programs.iter().position(|other| std::ptr::eq(other, shard));
        shard_file(path, index)
    }

    /// Load the file at `path` into a shard, unless it has more than `max_bytes`.
    fn load(&self, shard: &Shard, path: &Path, max_bytes: u64) {
        let mut cache = shard.handle();
        if cache == vk::PipelineCache::null() {
            return;
        }
        let file_bytes = std::fs::metadata(path).map_or(0, |metadata| metadata.len());
        if file_bytes > max_bytes {
            tracing::info!(
                ?path,
                file_bytes,
                max_bytes,
                "resetting oversized pipeline cache shard"
            );
            // Replaced by the next save.
            return;
        }
        if file_bytes > 0 {
            let loaded = self.read_cache(path);
            let Some(filled) = loaded.and_then(|loaded| self.fill(shard, loaded)) else {
                return;
            };
            cache = filled;
            if file_bytes > self.carried_shard_bytes {
                tracing::debug!(
                    ?path,
                    file_bytes,
                    carried_limit = self.carried_shard_bytes,
                    max_bytes,
                    "loaded dense pipeline cache shard above carried-size target; monitoring for saturation"
                );
            }
        }
        shard.stalled_merges.store(0, Ordering::Release);
        shard.confirmed_compiles.store(0, Ordering::Release);
        let bytes = self.cache_bytes(cache);
        shard
            .resident_bytes
            .store(bytes.unwrap_or(0), Ordering::Release);
        shard.last_used_ms.store(self.now_ms(), Ordering::Relaxed);
        *shard.file.lock() = bytes.map(|cache_bytes| FileState {
            file_bytes,
            cache_bytes,
            since: Instant::now(),
        });
    }

    /// Give a shard everything that `loaded` has, which must not be used afterwards. Returns
    /// the cache of the shard from then on, or `None` if the driver failed.
    ///
    /// `loaded` simply takes the place of an empty cache. Merging the two would have the
    /// driver keep both in RAM for a while, for each thread that loads.
    fn fill(&self, shard: &Shard, loaded: vk::PipelineCache) -> Option<vk::PipelineCache> {
        // The device has a copy of the handle that `primary` returned, and what was compiled
        // or is being compiled must not get lost.
        let is_primary = std::ptr::eq(shard, &raw const self.shards[self.program_shards()]);
        let is_empty = !is_primary && self.compiled() == 0;
        if is_empty {
            if let Some(mut handle) = shard.cache.try_write() {
                let empty = std::mem::replace(&mut *handle, loaded);
                drop(handle);
                // SAFETY: every lease of the cache holds the lock that it was just taken out of,
                // and new ones no longer get it.
                unsafe { self.device.destroy_pipeline_cache(empty, None) };
                return Some(loaded);
            }
        }
        let cache = shard.handle();
        // SAFETY: both caches are live and belong to this device, and `loaded` is not used
        // after the merge. See `open` for the access to `cache`.
        let merged = unsafe {
            let merged = self.device.merge_pipeline_caches(cache, &[loaded]);
            self.device.destroy_pipeline_cache(loaded, None);
            merged
        };
        merged.is_ok().then_some(cache)
    }

    /// Serialized size of a cache, or `None` if the driver fails to tell. Asking for it
    /// takes NVIDIA 4 ms at most, even with 1 GiB in the cache.
    fn cache_bytes(&self, cache: vk::PipelineCache) -> Option<usize> {
        query_cache_bytes(&self.device, cache)
    }

    /// How long to wait after a save until the next one, based on how long it took.
    pub fn save_interval(&self) -> Duration {
        save_interval(
            self.last_save
                .lock()
                .map_or(Duration::ZERO, |last| last.cost),
        )
    }

    /// Like [`Self::save`], but leaves it to the device to save once compiles have settled,
    /// or at exit, if the last save was less than [`Self::save_interval`] ago.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save_if_due(&self) {
        let last = *self.last_save.lock();
        if last.is_some_and(|last| last.ended.elapsed() < save_interval(last.cost)) {
            return;
        }
        let guard = self.path.lock();
        if let Some(path) = guard.as_deref() {
            self.write_shards(path, SaveScope::Idle);
        }
    }

    /// Write everything compiled so far to the files. May be called from any thread,
    /// including while other threads compile.
    ///
    /// Never waits for a compile: a shard that one is running against is left for the next
    /// save, and [`Self::has_unsaved`] stays set.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save(&self) {
        let guard = self.path.lock();
        if let Some(path) = guard.as_deref() {
            self.write_shards(path, SaveScope::Idle);
        }
    }

    /// [`Self::save`] for the end of a session: compiles get [`LAST_SAVE_TIMEOUT`] to end,
    /// because what is left out now is gone.
    pub fn save_all(&self) {
        self.save_with_timeout(LAST_SAVE_TIMEOUT);
    }

    /// Like [`Self::save_all`], writing all idle shards immediately and giving any still-busy
    /// shards up to `timeout` to finish compiling before serializing them.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save_with_timeout(&self, timeout: Duration) {
        let guard = self.path.lock();
        if let Some(path) = guard.as_deref() {
            self.write_shards(path, SaveScope::All(Instant::now() + timeout));
        }
    }

    /// [`Self::save_all`] for teardown, which gives up if another thread does not finish its
    /// own save within [`LAST_SAVE_TIMEOUT`] either.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save_at_exit(&self) {
        let deadline = Instant::now() + LAST_SAVE_TIMEOUT;
        let Some(guard) = self.path.try_lock_until(deadline) else {
            return;
        };
        if let Some(path) = guard.as_deref() {
            self.write_shards(path, SaveScope::All(deadline));
        }
    }

    /// Like [`Self::save`], but only writes the shards that are worth it (see [`is_ripe`]),
    /// and does nothing at all if RAM is tight or another thread is saving.
    ///
    /// Returns `false` if it was put off and should be tried again soon. Failing to
    /// write a file does not count, since that is unlikely to change within seconds.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn checkpoint(&self) -> bool {
        if !self.has_unsaved() {
            return true;
        }
        let largest = self
            .shards
            .iter()
            .filter_map(|shard| shard.file.lock().map(|file| file.file_bytes))
            .max()
            .unwrap_or(0);
        let available_kib = available_memory_kib();
        if !has_memory_for_checkpoint(largest, available_kib) {
            tracing::debug!(
                largest_shard_bytes = largest,
                ?available_kib,
                spare_kib = CHECKPOINT_SPARE_KIB,
                "skipping pipeline cache checkpoint due to low available RAM"
            );
            return false;
        }
        let Some(guard) = self.path.try_lock() else {
            return false;
        };
        guard
            .as_deref()
            .is_none_or(|path| self.write_shards(path, SaveScope::Ripe))
    }

    /// Worker loop for [`Self::run_shard_pass`], claiming shards via `next`.
    fn run_shard_worker(
        &self,
        path: &Path,
        scope: SaveScope,
        entries: &[(usize, &Shard)],
        deadline: Option<Instant>,
        next: &AtomicUsize,
    ) -> Vec<(usize, Outcome)> {
        let mut local = Vec::new();
        while let Some(&(shard_idx, shard)) = entries.get(next.fetch_add(1, Ordering::Relaxed)) {
            let outcome = self.write_shard(
                shard_idx,
                shard,
                &self.shard_path(path, shard),
                scope,
                deadline,
            );
            local.push((shard_idx, outcome));
        }
        local
    }

    /// Run a pass of [`Self::write_shard`] over `entries`, parallelized across up to
    /// `workers` threads when more than one shard is present.
    fn run_shard_pass(
        &self,
        path: &Path,
        scope: SaveScope,
        entries: &[(usize, &Shard)],
        deadline: Option<Instant>,
        workers: usize,
    ) -> Vec<Outcome> {
        let workers = workers.min(entries.len());
        if workers <= 1 {
            return entries
                .iter()
                .map(|&(shard_idx, shard)| {
                    self.write_shard(
                        shard_idx,
                        shard,
                        &self.shard_path(path, shard),
                        scope,
                        deadline,
                    )
                })
                .collect();
        }
        let next = AtomicUsize::new(0);
        let mut by_shard: HashMap<usize, Outcome> = HashMap::with_capacity(entries.len());
        std::thread::scope(|thread_scope| {
            let handles: Vec<_> = (1..workers)
                .map(|_| {
                    thread_scope
                        .spawn(|| self.run_shard_worker(path, scope, entries, deadline, &next))
                })
                .collect();
            for (shard_idx, outcome) in self.run_shard_worker(path, scope, entries, deadline, &next)
            {
                by_shard.insert(shard_idx, outcome);
            }
            for handle in handles {
                if let Ok(local) = handle.join() {
                    for (shard_idx, outcome) in local {
                        by_shard.insert(shard_idx, outcome);
                    }
                }
            }
        });
        entries
            .iter()
            .map(|&(shard_idx, _)| by_shard.get(&shard_idx).copied().unwrap_or(Outcome::Failed))
            .collect()
    }

    /// Write each shard whose file at `path` does not have everything yet, as far as `scope`
    /// includes it.
    ///
    /// Returns `false` if there would have been something to write, but not a single shard
    /// was free for it.
    fn write_shards(&self, path: &Path, scope: SaveScope) -> bool {
        // Taken before the first shard, so whatever is added meanwhile gets saved next time.
        let compiled = self.compiled();
        let started = Instant::now();
        let shards: Vec<(usize, &Shard)> = self
            .shards
            .iter()
            .enumerate()
            .filter(|&(idx, shard)| {
                shard.handle() != vk::PipelineCache::null()
                    || (shard.evicted.load(Ordering::Acquire) && self.has_pending_merges_for(idx))
            })
            .collect();
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let workers = save_threads(threads, total_host_ram_kib());
        let mut outcomes = self.run_shard_pass(path, scope, &shards, None, workers);
        if let SaveScope::All(deadline) = scope {
            // Those that did not have to wait are safe by now; retry any still-busy shards
            // concurrently so multiple finishing compiles share the exit timeout.
            let busy_positions: Vec<usize> = outcomes
                .iter()
                .enumerate()
                .filter_map(|(pos, &outcome)| (outcome == Outcome::Busy).then_some(pos))
                .collect();
            if !busy_positions.is_empty() {
                let busy_shards: Vec<(usize, &Shard)> =
                    busy_positions.iter().map(|&pos| shards[pos]).collect();
                let retry_outcomes =
                    self.run_shard_pass(path, scope, &busy_shards, Some(deadline), workers);
                for (pos, outcome) in busy_positions.into_iter().zip(retry_outcomes) {
                    outcomes[pos] = outcome;
                }
            }
        }
        if outcomes
            .iter()
            .all(|outcome| matches!(outcome, Outcome::Current | Outcome::Written))
        {
            self.saved.store(compiled, Ordering::Release);
        }
        let tried = outcomes.contains(&Outcome::Written) || outcomes.contains(&Outcome::Failed);
        if tried {
            *self.last_save.lock() = Some(LastSave {
                ended: Instant::now(),
                cost: started.elapsed(),
            });
            // Each file was in RAM.
            trim_process_heap();
        }
        tried || !outcomes.contains(&Outcome::Busy)
    }

    /// Rotate `shard_idx` if unabsorbed compiles reached its saturation threshold while
    /// `cache_bytes` stayed unchanged. Returns `(rotated_cache, unabsorbed)`.
    ///
    /// Caller MUST hold `self.shards[shard_idx].in_use.write()`.
    fn maybe_rotate_saturated_locked(
        &self,
        shard_idx: usize,
        path: &Path,
        cache_bytes: usize,
        new_pipelines: u32,
    ) -> (Option<vk::PipelineCache>, u32) {
        let shard = &self.shards[shard_idx];
        let stalled = shard.stalled_merges.load(Ordering::Acquire);
        let confirmed = shard.confirmed_compiles.load(Ordering::Acquire);
        let unabsorbed = stalled.max(confirmed);
        if shard_idx < self.program_shards() && self.can_create_temp_cache {
            if let Some(threshold) = saturation_threshold_for(cache_bytes, self.carried_shard_bytes)
            {
                if unabsorbed >= threshold {
                    tracing::warn!(
                        shard = shard_idx,
                        ?path,
                        cache_bytes,
                        new_pipelines,
                        stalled_merges = stalled,
                        confirmed_compiles = confirmed,
                        threshold,
                        "pipeline cache shard failed to grow after new compiles; rotating saturated shard"
                    );
                    return (self.rotate_shard_locked(shard_idx, &[]), unabsorbed);
                }
            }
        }
        (None, unabsorbed)
    }

    /// Pipelines count as compiled even if the driver found them in a cache, which is all
    /// that happens in a session without anything new. Writing them out again would only
    /// wear out the disk.
    ///
    /// Compiles against the shard get until `deadline` to end, if there is one. The
    /// `shard.in_use` write guard is dropped immediately after serializing
    /// `vkGetPipelineCacheData` so disk I/O never stalls foreground pipeline creation.
    #[allow(clippy::significant_drop_tightening)] // `idle` held across serialization, dropped before disk I/O.
    fn write_shard(
        &self,
        shard_idx: usize,
        shard: &Shard,
        path: &Path,
        scope: SaveScope,
        deadline: Option<Instant>,
    ) -> Outcome {
        let on_disk = std::fs::metadata(path).map_or(0, |metadata| metadata.len());
        let idle = deadline.map_or_else(
            || shard.in_use.try_write(),
            |deadline| shard.in_use.try_write_until(deadline),
        );
        let Some(idle) = idle else {
            return Outcome::Busy;
        };
        if shard.evicted.load(Ordering::Acquire) {
            let pending = self.take_pending_merges_for(shard_idx);
            if pending.is_empty() {
                return Outcome::Current;
            }
            if !self.reload_shard_locked(shard_idx, Some(path)) {
                // Restore pending temp caches so a later retry or teardown can still save them.
                let mut guard = self.pending_merges.lock();
                for temp in pending {
                    guard.push((shard_idx, temp));
                }
                self.has_pending_merges.store(true, Ordering::Release);
                return Outcome::Failed;
            }
            self.merge_temps_into_shard(shard_idx, pending);
        } else {
            // Merge any temporary caches targeting this shard while `idle` holds exclusive access.
            self.merge_pending_for(shard_idx);
        }
        // The render thread may go on compiling, and that may miss this save.
        let new_pipelines = shard.new_pipelines_since_save.load(Ordering::Acquire);
        let count_as_saved = || {
            shard
                .new_pipelines_since_save
                .fetch_sub(new_pipelines, Ordering::AcqRel)
        };
        // Only `open` or saturation rotation replaces it while `idle` is held.
        let mut cache = shard.handle();
        let mut cache_bytes = self.cache_bytes(cache);
        let mut rotated = false;
        let mut clear_confirmed = 0_u32;
        let file = *shard.file.lock();
        if let (Some(file), Some(bytes)) = (file, cache_bytes) {
            if bytes == file.cache_bytes && on_disk == file.file_bytes {
                let (fresh, unabsorbed) =
                    self.maybe_rotate_saturated_locked(shard_idx, path, bytes, new_pipelines);
                if let Some(fresh) = fresh {
                    cache = fresh;
                    cache_bytes = self.cache_bytes(cache);
                    rotated = true;
                } else {
                    if unabsorbed == 0 {
                        count_as_saved();
                    }
                    return Outcome::Current;
                }
            }
            if !rotated {
                let grown = bytes.saturating_sub(file.cache_bytes);
                let ripe = is_ripe(grown, file.cache_bytes, new_pipelines, file.since.elapsed());
                if matches!(scope, SaveScope::Ripe) && !ripe {
                    return Outcome::Unripe;
                }
                // `stalled_merges` tracks per-merge health and must never be wiped by
                // cumulative file growth since the last save. Only clear `confirmed_compiles`
                // once a grown shard saves cleanly with no stalled merges.
                if bytes > file.cache_bytes && shard.stalled_merges.load(Ordering::Acquire) == 0 {
                    clear_confirmed = shard.confirmed_compiles.load(Ordering::Acquire);
                }
            }
        }
        // SAFETY: `cache` is live and `idle` prevents concurrent modification or rotation.
        let data = unsafe { self.device.get_pipeline_cache_data(cache) };
        drop(idle);
        let data = match data {
            Ok(data) if !data.is_empty() => data,
            Ok(_) if rotated => {
                let _ = std::fs::remove_file(path);
                if shard.handle() == cache {
                    *shard.file.lock() = Some(FileState {
                        file_bytes: 0,
                        cache_bytes: cache_bytes.unwrap_or(0),
                        since: Instant::now(),
                    });
                }
                count_as_saved();
                return Outcome::Written;
            }
            _ => return Outcome::Failed,
        };
        if !write_file(path, &data) {
            return Outcome::Failed;
        }
        if shard.handle() == cache {
            if clear_confirmed > 0 {
                atomic_saturating_sub(&shard.confirmed_compiles, clear_confirmed);
            }
            if let Some(bytes) = cache_bytes {
                shard.resident_bytes.store(bytes, Ordering::Release);
            }
            *shard.file.lock() = cache_bytes.map(|cache_bytes| FileState {
                file_bytes: data.len() as u64,
                cache_bytes,
                since: Instant::now(),
            });
        }
        count_as_saved();
        Outcome::Written
    }

    /// Evict idle program `VkPipelineCache` shards (and optionally release the in-memory
    /// `LegacyCache`) to reclaim host RAM on long sessions or 16 GiB hosts.
    ///
    /// Never evicts [`Self::primary`]. Dirty shards are atomically persisted to disk
    /// before their `VkPipelineCache` handle is destroyed; if serialization or disk I/O
    /// fails, eviction for that shard is aborted with zero data loss. Releasing
    /// `LegacyCache` destroys only the in-memory driver handle and leaves `vulkan_pso.bin`
    /// intact on disk. Calls [`trim_process_heap`] whenever any memory was freed.
    ///
    /// Returns the estimated number of bytes reclaimed.
    #[allow(clippy::too_many_lines)]
    pub fn evict_idle_shards(
        &self,
        min_idle: Duration,
        target_resident_bytes: usize,
        release_legacy: bool,
    ) -> usize {
        let mut freed_bytes = 0usize;

        if release_legacy && !self.is_startup_lookup() {
            let legacy = self.legacy.write().take();
            if let Some(legacy) = legacy {
                for home in self.homes.write().values_mut() {
                    home.legacy = false;
                }
                let legacy_bytes = self.cache_bytes(legacy.cache).unwrap_or(0);
                // SAFETY: every lease holds `self.legacy.read()`, which was just excluded
                // by `self.legacy.write().take()`, and new leases no longer see it.
                unsafe { self.device.destroy_pipeline_cache(legacy.cache, None) };
                freed_bytes = freed_bytes.saturating_add(legacy_bytes);
            }
        }

        // Program-shard eviction requires a disk backing path so evicted shards can reload.
        if let Some(path_guard) = self.path.try_lock() {
            if let Some(base_path) = path_guard.as_deref() {
                let program_shards = self.program_shards();
                let mut total_resident = self.resident_bytes();
                if total_resident > target_resident_bytes {
                    let now_ms = self.now_ms();
                    let min_idle_ms = u64::try_from(min_idle.as_millis()).unwrap_or(u64::MAX);
                    let mut candidates: Vec<(u64, usize)> = self.shards[..program_shards]
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, shard)| {
                            if shard.evicted.load(Ordering::Acquire)
                                || shard.handle() == vk::PipelineCache::null()
                            {
                                return None;
                            }
                            let last_used = shard.last_used_ms.load(Ordering::Relaxed);
                            (now_ms.saturating_sub(last_used) >= min_idle_ms)
                                .then_some((last_used, idx))
                        })
                        .collect();
                    // Evict least-recently-used idle shards first.
                    candidates.sort_unstable_by_key(|&(last_used, idx)| (last_used, idx));

                    for (_, shard_idx) in candidates {
                        if total_resident <= target_resident_bytes {
                            break;
                        }
                        let shard = &self.shards[shard_idx];
                        let Some(idle) = shard.in_use.try_write() else {
                            continue;
                        };
                        if shard.evicted.load(Ordering::Acquire) {
                            drop(idle);
                            continue;
                        }
                        let last_used = shard.last_used_ms.load(Ordering::Relaxed);
                        if self.now_ms().saturating_sub(last_used) < min_idle_ms {
                            drop(idle);
                            continue;
                        }
                        self.merge_pending_for(shard_idx);
                        let cache = shard.handle();
                        if cache == vk::PipelineCache::null() {
                            drop(idle);
                            continue;
                        }
                        let cache_bytes = self.cache_bytes(cache);
                        let shard_path = self.shard_path(base_path, shard);
                        let on_disk = std::fs::metadata(&shard_path).map_or(0, |m| m.len());
                        let file = *shard.file.lock();
                        let is_clean = matches!(
                            (file, cache_bytes),
                            (Some(f), Some(b)) if b == f.cache_bytes && on_disk == f.file_bytes && on_disk > 0
                        );
                        if !is_clean {
                            let new_pipelines =
                                shard.new_pipelines_since_save.load(Ordering::Acquire);
                            // SAFETY: `cache` is live and `idle` holds exclusive access.
                            let Ok(data) = (unsafe { self.device.get_pipeline_cache_data(cache) })
                            else {
                                drop(idle);
                                continue;
                            };
                            if !data.is_empty() {
                                if !write_file(&shard_path, &data) {
                                    drop(idle);
                                    continue;
                                }
                                *shard.file.lock() = cache_bytes.map(|b| FileState {
                                    file_bytes: data.len() as u64,
                                    cache_bytes: b,
                                    since: Instant::now(),
                                });
                                shard
                                    .new_pipelines_since_save
                                    .fetch_sub(new_pipelines, Ordering::AcqRel);
                            } else if cache_bytes.unwrap_or(0) > self.empty_cache_bytes {
                                drop(idle);
                                continue;
                            }
                        }

                        let old =
                            std::mem::replace(&mut *shard.cache.write(), vk::PipelineCache::null());
                        shard.evicted.store(true, Ordering::Release);
                        let bytes = cache_bytes
                            .unwrap_or_else(|| shard.resident_bytes.load(Ordering::Relaxed));
                        shard.resident_bytes.store(0, Ordering::Release);
                        // SAFETY: `idle` holds `shard.in_use.write()` and `shard.cache` is
                        // now null, so no `CacheLease` can still reference `old` (`primary()`
                        // is excluded by `0..program_shards`).
                        unsafe { self.device.destroy_pipeline_cache(old, None) };
                        drop(idle);

                        total_resident = total_resident.saturating_sub(bytes);
                        freed_bytes = freed_bytes.saturating_add(bytes);
                    }
                }
            }
            drop(path_guard);
        }

        if freed_bytes > 0 {
            trim_process_heap();
        }
        freed_bytes
    }
}

/// Serialized size of `cache`, or `None` if the driver fails to tell.
fn query_cache_bytes(device: &ash::Device, cache: vk::PipelineCache) -> Option<usize> {
    let mut size = 0;
    // SAFETY: `cache` is live, and without a buffer only its size is written.
    let result = unsafe {
        (device.fp_v1_0().get_pipeline_cache_data)(
            device.handle(),
            cache,
            &raw mut size,
            std::ptr::null_mut(),
        )
    };
    (result == vk::Result::SUCCESS).then_some(size)
}

/// Whether the file of an earlier version is not worth keeping, given how many programs
/// were `looked_up` and `found` in it.
const fn is_legacy_useless(looked_up: usize, found: usize) -> bool {
    looked_up >= LEGACY_MIN_LOOKUPS && found < looked_up / LEGACY_MIN_SHARE
}

/// Replace the file at `path` with `data`, so that a crash or a full disk leaves either the
/// old or the new contents behind.
fn write_file(path: &Path, data: &[u8]) -> bool {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = std::fs::write(&temp, data).is_ok();
    if written && std::fs::rename(&temp, path).is_ok() {
        return true;
    }
    let _ = std::fs::remove_file(&temp);
    // Only what is in the way of the rename may be overwritten in place. If there was no room
    // for `data`, that would lose the old contents too.
    written && std::fs::write(path, data).is_ok()
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use ash::vk::{self, Handle as _};
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        CHECKPOINT_AGE, CHECKPOINT_INTERVAL, CHECKPOINT_PIPELINES, CHECKPOINT_RETRY,
        CHECKPOINT_SPARE_KIB, CheckpointTimer, DENSE_SHARD_SATURATED_PIPELINES,
        DriverPipelineCache, LEGACY_MIN_LOOKUPS, LegacyCache, MAX_CHECKPOINT_INTERVAL,
        MAX_SHARD_BYTES, MAX_VRAM_EXHAUSTED_COOLDOWN, PRUNE_POLICY_VERSION, PsoStats, PsoWork,
        SATURATED_SHARD_PIPELINES, SHARDS, Shard, VRAM_EXHAUSTED_COOLDOWN, VramPressure,
        has_memory_for_checkpoint, is_legacy_useless, is_ripe, is_vram_tight, load_threads,
        max_carried_legacy_bytes, max_carried_shard_bytes, max_shard_bytes,
        prune_stale_pipeline_caches_for_ram, saturation_threshold_for, save_interval, save_threads,
        shard_file, spirv_hash, write_file,
    };
    use crate::compute_prewarm::{ComputeJob, fake_device, test_shaders};
    use crate::device::VulkanDevice;
    use crate::pipeline_cache::create_compute_pipeline;

    /// A driver without a GPU, whose caches have nothing but the data they were made from.
    mod fake_driver {
        use std::collections::BTreeMap;
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicU64, Ordering};

        use ash::vk::{self, Handle as _};
        use parking_lot::Mutex;

        /// How `vkMergePipelineCaches` behaves for a `(device, destination)` pair.
        #[derive(Clone, Copy)]
        pub enum MergeMode {
            /// Return `VK_SUCCESS` without appending bytes (simulates a saturated cache).
            DropWrites,
            /// Return `VK_SUCCESS` while appending at most this many bytes (simulates a
            /// partially saturated cache accepting a tiny fraction of a merge).
            PartialBytes(usize),
            /// Return an error result from `vkMergePipelineCaches`.
            Fail(vk::Result),
        }

        /// Contents of the live caches, by device and handle.
        static CACHES: Mutex<BTreeMap<(u64, u64), Vec<u8>>> = Mutex::new(BTreeMap::new());

        /// Device and destination of each `vkMergePipelineCaches` call.
        static MERGES: Mutex<Vec<(u64, vk::PipelineCache)>> = Mutex::new(Vec::new());

        /// Optional failure / drop-writes overrides per `(device, destination)` cache.
        static MERGE_MODES: Mutex<BTreeMap<(u64, u64), MergeMode>> = Mutex::new(BTreeMap::new());

        unsafe extern "system" fn create(
            device: vk::Device,
            info: *const vk::PipelineCacheCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            cache: *mut vk::PipelineCache,
        ) -> vk::Result {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            // SAFETY: the caller passes a valid create info.
            let info = unsafe { &*info };
            let data = if info.initial_data_size == 0 {
                Vec::new()
            } else {
                let start = info.p_initial_data.cast::<u8>();
                // SAFETY: the create info is valid, so there is as much data as it says.
                unsafe { std::slice::from_raw_parts(start, info.initial_data_size) }.to_vec()
            };
            let handle = NEXT.fetch_add(1, Ordering::Relaxed);
            CACHES.lock().insert((device.as_raw(), handle), data);
            // SAFETY: the caller passes a writable handle.
            unsafe { cache.write(vk::PipelineCache::from_raw(handle)) };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn destroy(
            device: vk::Device,
            cache: vk::PipelineCache,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
            let key = (device.as_raw(), cache.as_raw());
            CACHES.lock().remove(&key);
            MERGE_MODES.lock().remove(&key);
        }

        unsafe extern "system" fn get_data(
            device: vk::Device,
            cache: vk::PipelineCache,
            size: *mut usize,
            buffer: *mut c_void,
        ) -> vk::Result {
            let Some(data) = contents(device.as_raw(), cache) else {
                return vk::Result::ERROR_UNKNOWN;
            };
            // SAFETY: `size` is valid, and the size of `buffer` unless that is null.
            unsafe {
                if !buffer.is_null() {
                    let bytes = data.len().min(*size);
                    buffer.cast::<u8>().copy_from(data.as_ptr(), bytes);
                }
                size.write(data.len());
            }
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn merge(
            device: vk::Device,
            destination: vk::PipelineCache,
            count: u32,
            sources: *const vk::PipelineCache,
        ) -> vk::Result {
            let device = device.as_raw();
            MERGES.lock().push((device, destination));
            let mode = MERGE_MODES
                .lock()
                .get(&(device, destination.as_raw()))
                .copied();
            match mode {
                Some(MergeMode::Fail(err)) => return err,
                Some(MergeMode::DropWrites) => return vk::Result::SUCCESS,
                Some(MergeMode::PartialBytes(cap)) => {
                    let mut remaining = cap;
                    for index in 0..count as usize {
                        if remaining == 0 {
                            break;
                        }
                        // SAFETY: there are `count` sources.
                        let source = unsafe { *sources.add(index) };
                        let added = contents(device, source).unwrap_or_default();
                        let take = added.len().min(remaining);
                        let destination = (device, destination.as_raw());
                        CACHES
                            .lock()
                            .entry(destination)
                            .or_default()
                            .extend_from_slice(&added[..take]);
                        remaining -= take;
                    }
                    return vk::Result::SUCCESS;
                }
                None => {}
            }
            for index in 0..count as usize {
                // SAFETY: there are `count` sources.
                let source = unsafe { *sources.add(index) };
                let added = contents(device, source).unwrap_or_default();
                let destination = (device, destination.as_raw());
                CACHES.lock().entry(destination).or_default().extend(added);
            }
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn destroy_pipeline(
            _device: vk::Device,
            _pipeline: vk::Pipeline,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
        }

        /// Create a device. Tests run in parallel, so each needs an `id` of its own.
        pub fn new(id: u64) -> ash::Device {
            let load = |name: &std::ffi::CStr| match name.to_bytes() {
                b"vkDestroyPipeline" => destroy_pipeline as *const c_void,
                b"vkCreatePipelineCache" => create as *const c_void,
                b"vkDestroyPipelineCache" => destroy as *const c_void,
                b"vkGetPipelineCacheData" => get_data as *const c_void,
                b"vkMergePipelineCaches" => merge as *const c_void,
                _ => std::ptr::null(),
            };
            // SAFETY: each function has the signature that belongs to its name, and no other
            // function of the device is ever called.
            unsafe { ash::Device::load_with(load, vk::Device::from_raw(id)) }
        }

        /// What a cache of the device `id` has, or `None` if it was destroyed.
        pub fn contents(id: u64, cache: vk::PipelineCache) -> Option<Vec<u8>> {
            CACHES.lock().get(&(id, cache.as_raw())).cloned()
        }

        /// Add as much to a cache of the device `id` as a compile might.
        pub fn grow(id: u64, cache: vk::PipelineCache, bytes: usize) {
            let mut caches = CACHES.lock();
            let data = caches.get_mut(&(id, cache.as_raw())).expect("live");
            data.resize(data.len() + bytes, 0);
            drop(caches);
        }

        /// Number of caches that the device `id` has.
        pub fn live_caches(id: u64) -> usize {
            let is_own = |(device, _): &&(u64, u64)| *device == id;
            CACHES.lock().keys().filter(is_own).count()
        }

        /// The caches of the device `id` that others were merged into.
        pub fn merged(id: u64) -> Vec<vk::PipelineCache> {
            let destination = |&(device, cache): &_| (device == id).then_some(cache);
            MERGES.lock().iter().filter_map(destination).collect()
        }

        /// Override how `vkMergePipelineCaches` behaves when merging into `cache`.
        pub fn set_merge_mode(id: u64, cache: vk::PipelineCache, mode: MergeMode) {
            MERGE_MODES.lock().insert((id, cache.as_raw()), mode);
        }

        /// Restore normal `vkMergePipelineCaches` behavior for `cache`.
        pub fn clear_merge_mode(id: u64, cache: vk::PipelineCache) {
            MERGE_MODES.lock().remove(&(id, cache.as_raw()));
        }
    }

    const MIB: u64 = 1024 * 1024;

    fn temp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ryujinx_vk_{name}_{}", std::process::id()))
    }

    #[test]
    fn write_file_creates_folders_and_replaces_the_old_file() {
        let dir = temp_dir("write_file");
        let path = dir.join("shader").join("vulkan_pso.bin");
        assert!(write_file(&path, b"first"));
        assert!(write_file(&path, b"second"));
        assert_eq!(std::fs::read(&path).expect("file written"), b"second");
        let files = std::fs::read_dir(path.parent().expect("parent")).expect("folder");
        assert_eq!(files.count(), 1, "no temporary file left behind");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_write_keeps_the_old_file() {
        let dir = temp_dir("failed_write");
        let path = dir.join("vulkan_pso.bin");
        assert!(write_file(&path, b"many pipelines"));
        // Stands for a full disk: the temporary file cannot be written.
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::create_dir(&temp).expect("folder in the way");
        assert!(!write_file(&path, b"few"));
        assert_eq!(
            std::fs::read(&path).expect("still there"),
            b"many pipelines"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn slow_saves_are_spread_out() {
        assert_eq!(save_interval(Duration::ZERO), CHECKPOINT_INTERVAL);
        assert_eq!(
            save_interval(Duration::from_millis(700)),
            CHECKPOINT_INTERVAL
        );
        assert_eq!(
            save_interval(Duration::from_secs(4)),
            Duration::from_secs(40)
        );
        assert_eq!(
            save_interval(Duration::from_secs(60)),
            MAX_CHECKPOINT_INTERVAL
        );
        assert_eq!(save_interval(Duration::MAX), MAX_CHECKPOINT_INTERVAL);
    }

    #[test]
    fn checkpoints_need_ram_for_a_copy_of_the_largest_file() {
        const GIB_KIB: u64 = 1024 * 1024;
        let needed = GIB_KIB + CHECKPOINT_SPARE_KIB;
        assert!(has_memory_for_checkpoint(GIB_KIB * 1024, Some(needed)));
        assert!(!has_memory_for_checkpoint(GIB_KIB * 1024, Some(needed - 1)));
        assert!(has_memory_for_checkpoint(0, Some(CHECKPOINT_SPARE_KIB)));
        assert!(has_memory_for_checkpoint(GIB_KIB * 1024, None), "unknown");
    }

    /// The pipeline of `job` from `cache`, or `None` if it would have to be compiled and
    /// `flags` do not allow that.
    fn create(
        dev: &ash::Device,
        cache: vk::PipelineCache,
        job: &ComputeJob,
        flags: vk::PipelineCreateFlags,
    ) -> Option<vk::Pipeline> {
        let stages = job.spirv.decompress_stages();
        let words: Vec<u32> = stages[0]
            .1
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid create info; destroyed below.
        let module = unsafe { dev.create_shader_module(&info, None) }.expect("module");
        let layout = job.key.pipeline_layout;
        let pipeline = create_compute_pipeline(dev, cache, module, layout, None, flags).ok();
        // SAFETY: pipelines do not refer to their module.
        unsafe { dev.destroy_shader_module(module, None) };
        pipeline
    }

    /// Compile `job` where its program belongs and throw it away.
    fn compile(file: &DriverPipelineCache, job: &ComputeJob) {
        let lease = file.lease(job.key.program_id);
        let flags = vk::PipelineCreateFlags::empty();
        let pipeline = create(&file.device, lease.cache(), job, flags).expect("pipeline");
        drop(lease);
        // SAFETY: never bound.
        unsafe { file.device.destroy_pipeline(pipeline, None) };
        file.record_program_compiled(job.key.program_id);
    }

    /// Whether the startup lookup finds `job`. NVIDIA's own shader cache may have it too, so
    /// this does not tell whether a file does, see [`shard_bytes`].
    fn is_found(file: &DriverPipelineCache, job: &ComputeJob) -> bool {
        let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let found = file.look_up(job.key.program_id, |cache| {
            create(&file.device, cache, job, flags)
        });
        if let Some(pipeline) = found {
            // SAFETY: never bound.
            unsafe { file.device.destroy_pipeline(pipeline, None) };
        }
        found.is_some()
    }

    /// Serialized size of the cache for the program of `job`.
    fn shard_bytes(file: &DriverPipelineCache, job: &ComputeJob) -> usize {
        let lease = file.lease_shard(job.key.program_id);
        file.cache_bytes(lease.cache()).expect("size")
    }

    /// A file with `shards` caches of its own that knows the programs of `jobs`. The caller
    /// has to destroy it.
    fn new_file(dev: &ash::Device, shards: usize, jobs: &[ComputeJob]) -> DriverPipelineCache {
        let file = DriverPipelineCache::new(dev.clone(), shards);
        for job in jobs {
            file.add_program(job.key.program_id, &job.spirv.decompress_stages());
        }
        file
    }

    /// Two programs that `file` keeps in different shards.
    fn two_shards(
        file: &DriverPipelineCache,
        layout: &test_shaders::Layout<'_>,
    ) -> [ComputeJob; 2] {
        let add = |id| {
            let job = layout.job(id, 10);
            file.add_program(id, &job.spirv.decompress_stages());
            job
        };
        let first = add(1);
        let mut second = add(2);
        while file.home(1).shard == file.home(second.key.program_id).shard {
            second = add(second.key.program_id + 1);
        }
        [first, second]
    }

    /// Names of the files next to `path`, sorted.
    fn files(path: &Path) -> Vec<String> {
        let dir = std::fs::read_dir(path.parent().expect("parent"));
        let mut names: Vec<_> = dir
            .into_iter()
            .flatten()
            .map(|entry| entry.expect("entry").file_name().to_string_lossy().into())
            .collect();
        names.sort_unstable();
        names
    }

    fn device_with_lookup() -> Option<VulkanDevice> {
        let device = VulkanDevice::new()
            .ok()
            .filter(VulkanDevice::pipeline_creation_cache_control_supported);
        if device.is_none() {
            eprintln!("skipping: Vulkan or pipelineCreationCacheControl unavailable");
        }
        device
    }

    #[test]
    fn programs_are_spread_evenly_and_the_same_way_in_every_session() {
        let program = |seed: u32| {
            let code = (0..40).flat_map(|i| (seed.wrapping_mul(i + 1)).to_le_bytes());
            vec![(ShaderStage::Compute, code.collect::<Vec<u8>>())]
        };
        // As many as Kirby Air Riders has. NVIDIA starts to drop pipelines between 1,000 and
        // 2,000 in a cache.
        let mut sizes = [0; SHARDS];
        for seed in 0..7000 {
            let shard = spirv_hash(&program(seed)) % SHARDS as u64;
            sizes[usize::try_from(shard).expect("small")] += 1;
        }
        assert!(
            sizes.iter().all(|&size| (120..350).contains(&size)),
            "{sizes:?}"
        );

        // Another result would lose track of what earlier sessions have compiled.
        assert_eq!(spirv_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(spirv_hash(&program(1)), 0x7315_f2c7_36f2_550a);
        let mut longer = program(1);
        longer[0].1.push(1);
        assert_ne!(spirv_hash(&longer), spirv_hash(&program(1)));
    }

    #[test]
    fn deleted_programs_are_forgotten() {
        let null = vk::PipelineCache::null();
        let caches = vec![null; SHARDS + 1];
        let file = DriverPipelineCache::with_caches(fake_device::new(0xdc01), caches);
        for id in 1..=9 {
            let code = vec![u8::try_from(id).expect("small"); 64];
            file.add_program(id, &[(ShaderStage::Compute, code)]);
        }
        assert!((1..=9).any(|id| file.home(id).shard != 0));
        for id in 1..=9 {
            file.remove_program(id);
        }
        assert!(file.homes.read().is_empty());
        assert_eq!(file.home(1).shard, 0);
    }

    #[test]
    fn new_pipelines_never_end_up_in_the_file_of_an_earlier_version() {
        const LOOK_UP: vk::PipelineCreateFlags =
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        const COMPILE: vk::PipelineCreateFlags = vk::PipelineCreateFlags::empty();
        let [shard, primary, legacy] = [1, 2, 3].map(vk::PipelineCache::from_raw);
        let caches = vec![shard, primary];
        let file = DriverPipelineCache::with_caches(fake_device::new(0xdc02), caches);
        *file.legacy.write() = Some(LegacyCache {
            cache: legacy,
            path: PathBuf::new(),
            looked_up: AtomicUsize::new(0),
            found: AtomicUsize::new(0),
        });
        file.add_program(1, &[]);
        file.add_program(2, &[]);
        let found = file.look_up(1, |cache| (cache == legacy).then_some(()));
        assert!(found.is_some() && file.home(1).legacy);
        assert_eq!(file.look_up(2, |_| None::<()>), None);

        let leased = |program_id| {
            let lease = file.try_lease_shard(program_id);
            lease.map(|lease| lease.cache())
        };
        assert_eq!(file.try_lease(1).cache(), legacy, "for lookups");
        assert_eq!(leased(1), Some(shard));
        assert_eq!(leased(2), Some(shard));

        // What a program had at startup is still found, and everything else is saved.
        let attempts = |program_id, is_in_legacy: bool| {
            let attempts = RefCell::new(Vec::new());
            let created = file.create_pipeline(program_id, |cache, flags| {
                attempts.borrow_mut().push((cache, flags));
                (flags == COMPILE || is_in_legacy)
                    .then_some(())
                    .ok_or("not in the cache")
            });
            assert_eq!(created, Ok(()));
            attempts.into_inner()
        };
        assert_eq!(attempts(1, true), [(legacy, LOOK_UP)]);
        assert_eq!(attempts(1, false), [(legacy, LOOK_UP), (shard, COMPILE)]);
        assert_eq!(attempts(2, false), [(shard, COMPILE)]);

        // The render thread does not wait for a save either, and stays away from the cache.
        let null = vk::PipelineCache::null();
        let saving = file.shards[0].in_use.write();
        assert_eq!(leased(1), None);
        assert_eq!(leased(2), None);
        assert_eq!(file.try_lease(2).cache(), null);
        assert_eq!(attempts(1, false), [(legacy, LOOK_UP), (null, COMPILE)]);
        assert_eq!(attempts(2, false), [(null, COMPILE)]);
        drop(saving);
        assert_eq!(leased(1), Some(shard));
    }

    #[test]
    fn files_are_loaded_without_a_merge() {
        const DEVICE: u64 = 0xdc03;
        let dir = temp_dir("direct_load");
        let path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), 3);
        let contents = || {
            let shards = file.shards.iter();
            let data = shards.map(|shard| fake_driver::contents(DEVICE, shard.handle()));
            data.map(|data| data.expect("live")).collect::<Vec<_>>()
        };
        let empty: Vec<_> = file.shards.iter().map(Shard::handle).collect();
        let stored = [vec![1; 40], Vec::new(), vec![3; 50], vec![4; 60]];
        for (shard, data) in file.shards.iter().zip(&stored) {
            // There is no file for the second one.
            assert!(data.is_empty() || write_file(&file.shard_path(&path, shard), data));
        }

        file.open(path);
        assert_eq!(contents(), stored);
        let loaded: Vec<_> = file.shards.iter().map(Shard::handle).collect();
        assert_eq!(fake_driver::live_caches(DEVICE), 4, "nothing left behind");
        for replaced in [0, 2] {
            assert_ne!(loaded[replaced], empty[replaced]);
            assert_eq!(fake_driver::contents(DEVICE, empty[replaced]), None);
        }
        assert_eq!(loaded[1], empty[1]);
        // The device has a copy of that handle.
        assert_eq!(file.primary(), empty[3]);
        assert_eq!(fake_driver::merged(DEVICE), [empty[3]], "no program");

        // Everything counts as saved.
        file.record_compiled();
        file.save();
        assert!(!file.has_unsaved());
        assert!(file.last_save.lock().is_none(), "nothing written");

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn caches_that_are_of_use_are_not_replaced() {
        const DEVICE: u64 = 0xdc04;
        let dir = temp_dir("busy_load");
        let path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), 1);
        let shard = &file.shards[0];
        assert!(write_file(&file.shard_path(&path, shard), &[1; 40]));

        // This has to run before anything is compiled, but must not pull a cache away.
        let lease = file.lease_shard(1);
        file.open(path.clone());
        assert_eq!(shard.handle(), lease.cache());
        assert_eq!(fake_driver::merged(DEVICE), [lease.cache()]);
        let cache = lease.cache();
        drop(lease);
        assert_eq!(fake_driver::contents(DEVICE, cache), Some(vec![1; 40]));

        // Neither must it lose what was compiled.
        file.record_compiled();
        file.open(path);
        assert_eq!(shard.handle(), cache);
        assert_eq!(fake_driver::merged(DEVICE), [cache; 2]);
        assert_eq!(fake_driver::live_caches(DEVICE), 2);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hosts_with_little_ram_load_smaller_shards_with_fewer_threads() {
        const DEVICE: u64 = 0xdc05;
        const GIB_KIB: u64 = 1024 * 1024;
        let limit = |total_gib: u64| max_shard_bytes(Some(total_gib * GIB_KIB));
        assert_eq!([8, 15, 16, 18].map(limit), [32 * MIB; 4]);
        assert_eq!([19, 32, 64].map(limit), [64 * MIB; 3]);
        assert_eq!(max_shard_bytes(None), 64 * MIB, "unknown");
        assert_eq!([1, 4, 6].map(load_threads), [2; 3]);
        assert_eq!([8, 12, 32].map(load_threads), [4; 3]);

        let dir = temp_dir("shard_limit");
        let path = dir.join("vulkan_pso.00.bin");
        assert!(write_file(&path, &[1; 100]));
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), 1);
        let shard = &file.shards[0];
        let bytes = || fake_driver::contents(DEVICE, shard.handle()).map(|data| data.len());
        file.load(shard, &path, 99);
        assert_eq!(bytes(), Some(0), "started over");
        assert!(
            shard.file.lock().is_none(),
            "the next save replaces the file"
        );
        file.load(shard, &path, 100);
        assert_eq!(bytes(), Some(100));
        assert!(shard.file.lock().is_some());

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RAM of hosts with nominally 16 and 32 GiB.
    const RAM_16_GIB: Option<u64> = Some(16 * 1024 * 1024);
    const RAM_32_GIB: Option<u64> = Some(32 * 1024 * 1024);

    /// The pipeline cache files of a title whose `vulkan_pso.ver` still has the old format,
    /// and version 7392 of the translator.
    struct Title {
        dir: PathBuf,
        path: PathBuf,
    }

    impl Title {
        fn new(name: &str) -> Self {
            let dir = temp_dir(name);
            let _ = std::fs::remove_dir_all(&dir);
            let path = dir.join("shader").join("vulkan_pso.bin");
            let version = 7392_u32.to_le_bytes();
            assert!(write_file(&path.with_extension("ver"), &version));
            Self { dir, path }
        }

        fn add_file(path: &Path, bytes: u64) {
            let file = std::fs::File::create(path).expect("create");
            file.set_len(bytes).expect("sparse file");
        }

        fn add_shard(&self, index: Option<usize>, bytes: u64) {
            Self::add_file(&shard_file(&self.path, index), bytes);
        }

        /// Prune the files, and return the names of those that are left besides the version.
        fn prune(&self, codegen_version: u32, total_ram_kib: Option<u64>) -> Vec<String> {
            prune_stale_pipeline_caches_for_ram(&self.path, codegen_version, total_ram_kib);
            let version = std::fs::read(self.path.with_extension("ver")).expect("version");
            assert_eq!(version.len(), 8);
            assert_eq!(version[..4], codegen_version.to_le_bytes());
            assert_eq!(version[4..], PRUNE_POLICY_VERSION.to_le_bytes());
            let mut left = files(&self.path);
            left.retain(|name| name != "vulkan_pso.ver");
            left
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn half_of_what_a_shard_may_have_is_carried_over() {
        assert_eq!(max_carried_shard_bytes(RAM_16_GIB), 16 * MIB);
        assert_eq!(max_carried_shard_bytes(RAM_32_GIB), 32 * MIB);
        assert_eq!(max_carried_shard_bytes(None), 32 * MIB, "unknown");
        assert_eq!(max_carried_legacy_bytes(RAM_16_GIB), 512 * MIB);
        assert_eq!(max_carried_legacy_bytes(RAM_32_GIB), 2048 * MIB);
    }

    #[test]
    fn small_shards_survive_a_change_of_the_translator() {
        let title = Title::new("prune_small");
        title.add_shard(Some(0), 1);
        title.add_shard(Some(31), 12 * MIB);
        title.add_shard(None, 12 * MIB);
        let all = [
            "vulkan_pso.00.bin",
            "vulkan_pso.31.bin",
            "vulkan_pso.base.bin",
        ];
        assert_eq!(title.prune(7393, RAM_16_GIB), all);
        assert_eq!(title.prune(7394, RAM_16_GIB), all);
    }

    #[test]
    fn bloated_shards_are_pruned_depending_on_the_ram_of_the_host() {
        let title = Title::new("prune_bloated");
        title.add_shard(Some(0), 17 * MIB);
        title.add_shard(Some(7), 21 * MIB);
        title.add_shard(Some(8), 16 * MIB);
        title.add_shard(Some(31), 32 * MIB);
        title.add_shard(None, 16 * MIB + 1);
        assert_eq!(title.prune(7393, RAM_32_GIB).len(), 5, "up to 32 MiB");
        assert_eq!(title.prune(7394, RAM_16_GIB), ["vulkan_pso.08.bin"]);

        title.add_shard(Some(9), 32 * MIB + 1);
        assert_eq!(title.prune(7395, RAM_32_GIB), ["vulkan_pso.08.bin"]);
    }

    #[test]
    fn a_version_without_a_policy_has_the_files_pruned_once() {
        let title = Title::new("prune_migration");
        title.add_shard(Some(1), 17 * MIB);
        title.add_shard(Some(2), 3 * MIB);
        // The translator is the same, but nobody has looked at the shards yet.
        assert_eq!(title.prune(7392, RAM_16_GIB), ["vulkan_pso.02.bin"]);

        // From then on, nothing happens until one of the versions changes.
        title.add_shard(Some(1), 17 * MIB);
        Title::add_file(&title.path, 10);
        let all = ["vulkan_pso.01.bin", "vulkan_pso.02.bin", "vulkan_pso.bin"];
        assert_eq!(title.prune(7392, RAM_16_GIB), all);
    }

    #[test]
    fn the_file_of_an_earlier_version_goes_if_it_is_large_or_there_are_shards() {
        let title = Title::new("prune_legacy");
        Title::add_file(&title.path, 512 * MIB);
        assert_eq!(title.prune(7393, RAM_16_GIB), ["vulkan_pso.bin"]);
        Title::add_file(&title.path, 512 * MIB + 1);
        assert_eq!(title.prune(7394, RAM_32_GIB), ["vulkan_pso.bin"]);
        assert_eq!(title.prune(7395, RAM_16_GIB), [] as [&str; 0]);

        Title::add_file(&title.path, 10);
        title.add_shard(Some(3), 10);
        assert_eq!(title.prune(7396, RAM_32_GIB), ["vulkan_pso.03.bin"]);
    }

    #[test]
    fn pruning_covers_every_file_that_is_loaded() {
        let caches = vec![vk::PipelineCache::null(); SHARDS + 1];
        let file = DriverPipelineCache::with_caches(fake_device::new(0xdc09), caches);
        let title = Title::new("prune_names");
        for shard in &file.shards {
            Title::add_file(&file.shard_path(&title.path, shard), 16 * MIB + 1);
        }
        assert_eq!(files(&title.path).len(), SHARDS + 2, "and the version");
        assert_eq!(title.prune(7393, RAM_16_GIB), [] as [&str; 0]);

        // A new title has no folder yet.
        std::fs::remove_dir_all(&title.dir).expect("remove");
        assert_eq!(title.prune(7393, RAM_16_GIB), [] as [&str; 0]);
    }

    #[test]
    fn the_next_session_finds_every_program_in_its_shard() {
        let Some(device) = device_with_lookup() else {
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let mut jobs: Vec<_> = (1..=12).map(|id| layout.job(id, 10)).collect();
        let dir = temp_dir("sharded");
        let path = dir.join("vulkan_pso.bin");

        let first = new_file(dev, SHARDS, &jobs);
        first.open(path.clone());
        first.save();
        assert_eq!(files(&path), [] as [String; 0], "nothing to save yet");
        for job in &jobs {
            compile(&first, job);
        }
        assert!(first.has_unsaved());
        first.save();
        assert!(!first.has_unsaved());
        for job in &jobs {
            let file = first.program_file(job.key.program_id).expect("path is set");
            assert!(file.exists());
        }
        assert!(!path.exists(), "only earlier versions had this one");

        // Programs get other IDs in the next session.
        for (job, id) in jobs.iter_mut().zip(101..) {
            job.key.program_id = id;
        }
        let new = layout.job(200, 10);
        jobs.push(new);
        let next = new_file(dev, SHARDS, &jobs);
        next.open(path);
        // Renumbered jobs of the first session, by their old IDs.
        for (job, id) in jobs[..12].iter().zip(1..) {
            let before = first.cache_bytes(first.lease(id).cache());
            assert_eq!(Some(shard_bytes(&next, job)), before, "loaded completely");
        }
        next.begin_startup_lookup();
        let found: Vec<_> = jobs.iter().map(|job| is_found(&next, job)).collect();
        assert_eq!(found[..12], [true; 12]);
        assert!(!found[12], "never compiled");

        // SAFETY: nothing uses the caches anymore.
        unsafe {
            first.destroy();
            next.destroy();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shards_that_have_grown_too_large_are_started_over() {
        let Some(device) = device_with_lookup() else {
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let jobs = [layout.job(1, 10)];
        let dir = temp_dir("too_large");
        let path = dir.join("vulkan_pso.bin");
        let first = new_file(dev, 1, &jobs);
        let empty = shard_bytes(&first, &jobs[0]);
        first.open(path.clone());
        compile(&first, &jobs[0]);
        first.save();

        // Drivers ignore what follows the pipelines, so only the size matters.
        let shard = first.program_file(1).expect("path is set");
        let file = std::fs::OpenOptions::new().write(true).open(&shard);
        file.expect("open")
            .set_len(MAX_SHARD_BYTES + 1)
            .expect("sparse file");
        let next = new_file(dev, 1, &jobs);
        next.open(path);
        assert_eq!(shard_bytes(&next, &jobs[0]), empty, "not loaded");
        compile(&next, &jobs[0]);
        next.save();
        assert!(!next.has_unsaved());
        let bytes = std::fs::metadata(&shard).expect("saved").len();
        assert!(bytes < MAX_SHARD_BYTES, "{bytes}");

        // SAFETY: nothing uses the caches anymore.
        unsafe {
            first.destroy();
            next.destroy();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_file_of_an_earlier_version_goes_once_it_is_of_no_use() {
        assert!(!is_legacy_useless(0, 0), "nothing looked up");
        assert!(!is_legacy_useless(LEGACY_MIN_LOOKUPS - 1, 0), "too early");
        assert!(is_legacy_useless(LEGACY_MIN_LOOKUPS, 0));
        assert!(
            is_legacy_useless(4781, 2),
            "after a change of the translator"
        );
        assert!(!is_legacy_useless(4781, 600));

        let Some(device) = device_with_lookup() else {
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let old: Vec<_> = (1..=3).map(|id| layout.job(id, 10)).collect();
        let dir = temp_dir("legacy");
        let path = dir.join("vulkan_pso.bin");
        // A single cache with everything, like earlier versions saved it.
        let earlier = new_file(dev, 1, &old);
        earlier.open(path.clone());
        for job in &old {
            compile(&earlier, job);
        }
        earlier.save();
        let single = earlier.program_file(1).expect("path is set");
        std::fs::rename(single, &path).expect("rename");

        // Its programs are found and keep using it, but only for what it has. The driver is
        // not asked, because NVIDIA's own shader cache would answer.
        let legacy_cache = |file: &DriverPipelineCache| {
            let legacy = file.legacy.read();
            legacy.as_ref().map(|legacy| legacy.cache)
        };
        let used = new_file(dev, SHARDS, &old);
        used.open(path.clone());
        used.begin_startup_lookup();
        let legacy = legacy_cache(&used).expect("loaded");
        assert_eq!(
            used.cache_bytes(legacy),
            Some(shard_bytes(&earlier, &old[0])),
            "completely"
        );
        for job in &old {
            let found = used.look_up(job.key.program_id, |cache| (cache == legacy).then_some(7));
            assert_eq!(found, Some(7));
        }
        let new = layout.job(4, 10);
        used.add_program(4, &new.spirv.decompress_stages());
        assert_eq!(used.look_up(4, |_| None::<()>), None);
        assert!(used.finish_startup_lookup());
        assert_eq!(legacy_cache(&used), Some(legacy), "still of use");
        assert_eq!(used.lease(1).cache(), legacy);
        assert_eq!(used.try_lease(1).cache(), legacy);
        assert_ne!(used.lease_shard(1).cache(), legacy);
        let shard = used.try_lease_shard(1).expect("not being saved");
        assert_eq!(shard.cache(), used.lease_shard(1).cache());
        drop(shard);
        assert_ne!(used.lease(4).cache(), legacy);
        compile(&used, &new);
        let before = std::fs::read(&path).expect("still there");
        used.save();
        assert!(!used.has_unsaved());
        assert_eq!(std::fs::read(&path).expect("still there"), before);

        // With hardly any hits, it is not loaded a second time.
        let useless = new_file(dev, SHARDS, &old);
        useless.open(path.clone());
        useless.begin_startup_lookup();
        let legacy = legacy_cache(&useless).expect("loaded");
        for _ in 0..LEGACY_MIN_LOOKUPS {
            assert_eq!(useless.look_up(5, |_| None::<()>), None);
        }
        let found = useless.look_up(1, |cache| (cache == legacy).then_some(()));
        assert!(found.is_some() && useless.home(1).legacy);
        assert!(useless.finish_startup_lookup());
        assert!(!useless.finish_startup_lookup(), "ended already");
        assert_eq!(legacy_cache(&useless), None);
        assert!(!useless.home(1).legacy);
        assert_ne!(useless.lease(1).cache(), vk::PipelineCache::null());
        assert!(!path.exists());

        // SAFETY: nothing uses the caches anymore.
        unsafe {
            for file in [earlier, used, useless] {
                file.destroy();
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_tell_kinds_of_work_apart_and_start_over_after_a_report() {
        let stats = PsoStats::default();
        assert_eq!(stats.take_report(), None);
        stats.record(PsoWork::GfxFastLink, Duration::from_millis(1));
        stats.record(PsoWork::GfxFastLink, Duration::from_millis(2));
        stats.record(PsoWork::Compute, Duration::from_millis(1030));
        stats.record(PsoWork::ComputeWait, Duration::from_millis(20));
        assert_eq!(
            stats.take_report().as_deref(),
            Some("gfx_fast_link=2/0/3ms compute=1/1/1030ms compute_wait=1/1/20ms")
        );
        assert_eq!(stats.take_report(), None);
        // The counters are found by the order of the names.
        for (index, (work, _)) in PsoWork::ALL.into_iter().enumerate() {
            assert_eq!(work as usize, index);
        }
    }

    #[test]
    fn checkpoints_that_were_put_off_are_tried_again_soon() {
        const MOMENT: Duration = Duration::from_millis(1);
        let start = Instant::now();
        let mut timer = CheckpointTimer::new(start);
        assert!(!timer.is_due(start));
        assert!(!timer.is_due(start + CHECKPOINT_INTERVAL.saturating_sub(MOMENT)));
        let due = start + CHECKPOINT_INTERVAL;
        assert!(timer.is_due(due));

        timer.restart(due, false, CHECKPOINT_INTERVAL);
        assert!(!timer.is_due(due), "not after each job");
        assert!(!timer.is_due(due + CHECKPOINT_RETRY.saturating_sub(MOMENT)));
        assert!(timer.is_due(due + CHECKPOINT_RETRY));

        timer.restart(due, true, CHECKPOINT_INTERVAL);
        assert!(!timer.is_due(due + CHECKPOINT_RETRY));
        assert!(timer.is_due(due + CHECKPOINT_INTERVAL));

        timer.restart(due, true, MAX_CHECKPOINT_INTERVAL);
        assert!(!timer.is_due(due + CHECKPOINT_INTERVAL));
        assert!(timer.is_due(due + MAX_CHECKPOINT_INTERVAL));
    }

    #[test]
    fn checkpoints_are_put_off_while_there_is_nothing_they_could_write() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = DriverPipelineCache::new(dev.clone(), 1);
        assert!(cache.checkpoint(), "nothing to save");
        compile(&cache, &layout.job(1, 10));
        assert!(cache.checkpoint(), "nowhere to save it");

        let dir = temp_dir("checkpoint");
        cache.open(dir.join("vulkan_pso.bin"));
        compile(&cache, &layout.job(2, 10));
        let path = cache.program_file(1).expect("path is set");
        let compiling = cache.lease(1);
        assert!(!cache.checkpoint(), "a pipeline is being compiled");
        assert!(cache.has_unsaved());
        assert!(!path.exists());
        drop(compiling);

        let saving = cache.path.lock();
        assert!(!cache.checkpoint(), "another thread is saving");
        drop(saving);

        // Neither file nor RAM have to hold more than one shard, so VRAM does not matter.
        cache.vram().report_usage(3111, 3299, 0);
        assert!(cache.checkpoint());
        assert!(!cache.has_unsaved());
        assert!(path.exists());
        std::fs::remove_file(&path).expect("remove");
        assert!(cache.checkpoint());
        assert!(!path.exists(), "nothing new to save");

        // SAFETY: nothing uses the caches anymore.
        unsafe { cache.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoints_only_rewrite_what_has_grown_a_lot() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = DriverPipelineCache::new(dev.clone(), 1);
        let dir = temp_dir("growth");
        cache.open(dir.join("vulkan_pso.bin"));
        compile(&cache, &layout.job(1, 1000));
        compile(&cache, &layout.job(2, 1000));
        assert!(cache.checkpoint());
        let path = cache.program_file(1).expect("path is set");
        let first = std::fs::metadata(&path).expect("saved").len();

        compile(&cache, &layout.job(3, 1));
        assert!(cache.checkpoint(), "no need to try again soon");
        assert!(cache.has_unsaved());
        assert_eq!(std::fs::metadata(&path).expect("saved").len(), first);

        compile(&cache, &layout.job(4, 1000));
        assert!(cache.checkpoint());
        assert!(!cache.has_unsaved());
        let second = std::fs::metadata(&path).expect("saved").len();
        assert!(second > first);

        // The last save writes everything.
        compile(&cache, &layout.job(5, 1));
        cache.save_at_exit();
        assert!(!cache.has_unsaved());
        assert!(std::fs::metadata(&path).expect("saved").len() > second);

        // SAFETY: nothing uses the caches anymore.
        unsafe { cache.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vram_is_tight_below_384_mib_free_or_while_spilling() {
        assert!(!is_vram_tight(2915, 3299, 0), "384 MiB free");
        assert!(is_vram_tight(2916, 3299, 0));
        assert!(is_vram_tight(3111, 3299, 0));
        assert!(is_vram_tight(3400, 3299, 0), "over budget");
        assert!(is_vram_tight(1000, 3299, 1), "spilling");
        assert!(!is_vram_tight(3111, 0, 0), "budget unknown");
        assert!(is_vram_tight(0, 0, 1));
    }

    #[test]
    fn vram_stays_tight_for_a_while_after_an_allocation_did_not_fit() {
        const MOMENT: Duration = Duration::from_millis(1);
        let vram = VramPressure::new();
        let start = Instant::now();
        assert!(!vram.is_tight(start));
        vram.report_exhausted(start);
        assert!(vram.is_tight(start));
        assert!(vram.is_tight(start + VRAM_EXHAUSTED_COOLDOWN.saturating_sub(MOMENT)));
        let passed = start + VRAM_EXHAUSTED_COOLDOWN;
        assert!(!vram.is_tight(passed));

        // Reported usage applies until the next report.
        vram.report_usage(3111, 3299, 0);
        assert!(vram.is_tight(passed));
        vram.report_usage(2000, 3299, 0);
        assert!(!vram.is_tight(passed));
    }

    #[test]
    fn the_vram_cooldown_gets_longer_when_allocations_keep_failing() {
        const MOMENT: Duration = Duration::from_millis(1);
        let vram = VramPressure::new();
        let mut now = Instant::now();
        // How long background work has to wait if one fails at `now`.
        let cooldown = |now: Instant| {
            vram.report_exhausted(now);
            let is_over = |&secs: &u64| !vram.is_exhausted(now + Duration::from_secs(secs));
            Duration::from_secs((0..60).find(is_over).expect("it ends"))
        };
        assert_eq!(cooldown(now), VRAM_EXHAUSTED_COOLDOWN);
        // Several threads run into it at once.
        now += MOMENT;
        assert_eq!(cooldown(now), VRAM_EXHAUSTED_COOLDOWN);
        assert_eq!(cooldown(now), VRAM_EXHAUSTED_COOLDOWN);

        now += VRAM_EXHAUSTED_COOLDOWN;
        assert_eq!(cooldown(now), VRAM_EXHAUSTED_COOLDOWN * 2);
        now += VRAM_EXHAUSTED_COOLDOWN * 2 + MOMENT;
        assert_eq!(cooldown(now), MAX_VRAM_EXHAUSTED_COOLDOWN);
        now += MAX_VRAM_EXHAUSTED_COOLDOWN + MOMENT;
        assert_eq!(cooldown(now), MAX_VRAM_EXHAUSTED_COOLDOWN, "no longer");

        // Whatever took the VRAM is gone.
        now += MAX_VRAM_EXHAUSTED_COOLDOWN * 2;
        assert_eq!(cooldown(now), VRAM_EXHAUSTED_COOLDOWN);
    }

    #[test]
    fn pipelines_that_are_not_kept_need_little_free_vram() {
        let vram = VramPressure::new();
        let now = Instant::now();
        let is_tight = |used_mib, budget_mib, spilled_bytes| {
            vram.report_usage(used_mib, budget_mib, spilled_bytes);
            [false, true].map(|storm| vram.is_tight_for_transient(now, storm))
        };
        assert_eq!(
            [false, true].map(|s| vram.is_tight_for_transient(now, s)),
            [false; 2]
        );
        assert_eq!(is_tight(3107, 3299, 0), [false; 2], "192 MiB free");
        assert_eq!(is_tight(3108, 3299, 0), [true, false]);
        assert_eq!(is_tight(3171, 3299, 0), [true, false], "128 MiB free");
        assert_eq!(is_tight(3172, 3299, 0), [true; 2]);
        assert_eq!(is_tight(3400, 3299, 0), [true; 2], "over budget");
        assert_eq!(is_tight(3400, 0, 0), [false; 2], "budget unknown");

        // What has spilled stays in system memory, even if VRAM is free again.
        assert_eq!(is_tight(1000, 3299, 1), [false; 2]);
        assert!(vram.is_tight(now), "for everyone else");

        vram.report_exhausted(now);
        assert_eq!(is_tight(1000, 3299, 0), [true; 2], "one did not fit");
    }

    #[test]
    fn checkpoints_rewrite_what_got_many_pipelines_or_waited_for_long() {
        const YOUNG: Duration = Duration::from_secs(1);
        const DEVICE: u64 = 0xdc06;

        assert!(!is_ripe(0, 8000, 0, YOUNG));
        assert!(!is_ripe(999, 8000, CHECKPOINT_PIPELINES - 1, YOUNG));
        assert!(is_ripe(1000, 8000, 0, YOUNG), "grown a lot");
        assert!(is_ripe(1, 8000, 48, YOUNG), "many pipelines");
        assert!(is_ripe(1, 8000, 1, CHECKPOINT_AGE), "waited for long");
        assert!(is_ripe(1, 8000, 0, CHECKPOINT_AGE), "nobody noted it");
        assert!(!is_ripe(0, 8000, 0, CHECKPOINT_AGE), "nothing new");

        let dir = temp_dir("ripe");
        let path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), 1);
        let shard = &file.shards[0];
        let shard_file = file.shard_path(&path, shard);
        assert!(write_file(&shard_file, &[1; 8000]));
        file.open(path);
        let compile = |count: u32| {
            for _ in 0..count {
                fake_driver::grow(DEVICE, shard.handle(), 1);
                file.record_program_compiled(1);
            }
        };
        let saved_bytes = || std::fs::metadata(&shard_file).expect("saved").len();
        let unsaved = || shard.new_pipelines_since_save.load(Ordering::Acquire);

        compile(47);
        assert!(file.checkpoint());
        assert_eq!((saved_bytes(), unsaved()), (8000, 47));
        compile(1);
        assert!(file.checkpoint());
        assert_eq!((saved_bytes(), unsaved()), (8048, 0));
        assert!(!file.has_unsaved());

        compile(1);
        assert!(file.checkpoint());
        assert_eq!((saved_bytes(), unsaved()), (8048, 1));
        if let Some(state) = shard.file.lock().as_mut() {
            let long_ago = Instant::now().checked_sub(CHECKPOINT_AGE);
            state.since = long_ago.expect("the host runs for longer");
        }
        assert!(file.checkpoint());
        assert_eq!((saved_bytes(), unsaved()), (8049, 0));

        // The driver had all of them already.
        for _ in 0..CHECKPOINT_PIPELINES {
            file.record_program_compiled(1);
        }
        *file.last_save.lock() = None;
        assert!(file.checkpoint());
        assert_eq!(unsaved(), 0);
        assert!(!file.has_unsaved());
        assert!(file.last_save.lock().is_none(), "nothing written");

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipelines_of_the_render_thread_count_for_their_shard() {
        let [shard, primary] = [1, 2].map(vk::PipelineCache::from_raw);
        let file = DriverPipelineCache::with_caches(fake_device::new(0xdc07), vec![shard, primary]);
        let new = || {
            let counters = file
                .shards
                .iter()
                .map(|shard| &shard.new_pipelines_since_save);
            counters
                .map(|new| new.load(Ordering::Acquire))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            file.create_pipeline(1, |_, _| Err::<(), _>("failed")),
            Err("failed")
        );
        assert_eq!(new(), [0, 0]);
        assert_eq!(file.create_pipeline(1, |_, _| Ok::<_, ()>(())), Ok(()));
        assert_eq!(new(), [1, 0]);
        // Not if the shard is being saved, because the pipeline does not end up there.
        let saving = file.shards[0].in_use.write();
        assert_eq!(file.create_pipeline(1, |_, _| Ok::<_, ()>(())), Ok(()));
        drop(saving);
        assert_eq!(new(), [1, 0]);
        assert_eq!(file.create_library(1, |_, _| Ok::<_, ()>(())), Ok(()));
        assert_eq!(new(), [2, 0]);
        file.record_program_compiled(1);
        assert_eq!(new(), [3, 0]);
        assert_eq!(
            file.compiled(),
            1,
            "the device counts what the render thread compiles"
        );
    }

    /// A cache without a GPU for a driver that needs `gpl_compile_lock`, with two shards for
    /// programs, and the IDs of two programs that are in different ones.
    fn serialized_file(device_id: u64) -> (DriverPipelineCache, [u64; 2]) {
        let caches = [1, 2, 3].map(vk::PipelineCache::from_raw).to_vec();
        let file = DriverPipelineCache::serialized(fake_device::new(device_id), caches);
        let mut other = 2;
        for id in 1..=20_u8 {
            file.add_program(u64::from(id), &[(ShaderStage::Compute, vec![id; 8])]);
            if file.home(u64::from(id)).shard != file.home(1).shard {
                other = u64::from(id);
            }
        }
        assert_ne!(file.home(1).shard, file.home(other).shard);
        (file, [1, other])
    }

    #[test]
    fn libraries_are_created_one_at_a_time_only_if_the_driver_needs_that() {
        const THREADS: usize = 4;
        const SPIN: Duration = Duration::from_millis(1);
        /// Most threads that had the lock of `file` at once. Without a need for turns, they
        /// all meet there.
        fn most_at_once(file: &DriverPipelineCache) -> usize {
            let (active, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let meeting = std::sync::Barrier::new(THREADS);
            std::thread::scope(|scope| {
                for _ in 0..THREADS {
                    scope.spawn(|| {
                        for _ in 0..20 {
                            let turn = file.lock_gpl_compile();
                            assert_eq!(turn.is_some(), file.serializes_gpl());
                            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                            most.fetch_max(now, Ordering::SeqCst);
                            if turn.is_none() {
                                meeting.wait();
                            } else {
                                std::thread::sleep(SPIN / 10);
                            }
                            active.fetch_sub(1, Ordering::SeqCst);
                            drop(turn);
                        }
                    });
                }
            });
            most.into_inner()
        }

        let (file, _) = serialized_file(0xdc0a);
        assert_eq!(most_at_once(&file), 1);
        let null = vk::PipelineCache::null();
        let file = DriverPipelineCache::with_single(fake_device::new(0xdc0b), null);
        assert!(most_at_once(&file) > 1);

        // Compute pipelines never wait for libraries.
        let (file, [first, _]) = serialized_file(0xdc0c);
        let turn = file.lock_gpl_compile();
        assert_eq!(file.create_pipeline(first, |_, _| Ok::<_, ()>(())), Ok(()));
        drop(turn);
        assert_eq!(file.create_library(first, |_, _| Ok::<_, ()>(())), Ok(()));
        let primary = file.primary();
        assert_eq!(file.create_shared_library(|cache| cache), primary);
    }

    #[test]
    fn a_cache_is_not_shared_if_the_driver_cannot_be_trusted_with_that() {
        const COMPILE: vk::PipelineCreateFlags = vk::PipelineCreateFlags::empty();
        let (file, [first, second]) = serialized_file(0xdc0d);
        let cache_of = |program_id| {
            file.create_pipeline(program_id, |cache, flags| {
                assert_eq!(flags, COMPILE);
                Ok::<_, ()>(cache)
            })
        };
        let new = |program_id| {
            let shard = &file.shards[file.home(program_id).shard];
            shard.new_pipelines_since_save.load(Ordering::Acquire)
        };
        let compiling = file.lease_shard(first);
        assert!(file.try_lease_shard(first).is_none());
        // The render thread does without the cache instead of waiting.
        assert_eq!(cache_of(first), Ok(vk::PipelineCache::null()));
        assert_eq!(new(first), 0);
        let other = file.lease_shard(second);
        assert_ne!(other.cache(), compiling.cache(), "both at once");
        drop(other);

        // A prewarmer does not keep others from creating libraries while it waits.
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| file.lock_gpl_compile_for(first).is_some());
            std::thread::sleep(Duration::from_millis(30));
            assert!(!waiting.is_finished());
            assert!(file.gpl_compile_lock.try_lock().is_some());
            let cache = compiling.cache();
            drop(compiling);
            assert!(waiting.join().expect("no panic"));
            assert_eq!(cache_of(first), Ok(cache));
        });
        assert_eq!(new(first), 1);
    }

    #[test]
    fn nothing_is_destroyed_while_anyone_on_the_device_creates_something() {
        const DEVICE: u64 = 0xdc0e;
        let (file, _) = serialized_file(DEVICE);
        let destroyed = || fake_device::destroyed(DEVICE);
        let pipelines = |raw: &[u64]| {
            let handles = raw.iter().copied().map(vk::Pipeline::from_raw);
            handles.collect::<Vec<_>>()
        };
        file.drain_pending_pipeline_destroys(true);
        file.queue_pipeline_destroy(pipelines(&[0, 1, 2]));
        assert_eq!(file.pending_pipeline_destroys(), 2, "null is nothing");

        // One for each prewarmer.
        let graphics = file.pipeline_create_guard();
        let compute = file.pipeline_create_guard();
        file.drain_pending_pipeline_destroys(false);
        drop(graphics);
        file.drain_pending_pipeline_destroys(false);
        assert_eq!(destroyed(), [] as [u64; 0]);
        std::thread::scope(|scope| {
            let draining = scope.spawn(|| file.drain_pending_pipeline_destroys(true));
            std::thread::sleep(Duration::from_millis(30));
            assert!(!draining.is_finished());
            assert_eq!(destroyed(), [] as [u64; 0]);
            // The render thread does not wait along with it.
            let render = scope.spawn(|| drop(file.pipeline_create_guard()));
            render.join().expect("no panic");
            // Others can still leave something behind.
            file.queue_pipeline_destroy(pipelines(&[3]));
            file.drain_pending_pipeline_destroys(false);
            assert!(!draining.is_finished());
            drop(compute);
        });
        assert_eq!(destroyed(), [1, 2, 3]);
        assert_eq!(file.pending_pipeline_destroys(), 0);
    }

    #[test]
    fn pipelines_that_were_left_behind_are_destroyed_with_the_caches() {
        const DEVICE: u64 = 0xdc0f;
        let file = DriverPipelineCache::with_caches(
            fake_driver::new(DEVICE),
            vec![vk::PipelineCache::null(); 2],
        );
        file.queue_pipeline_destroy([vk::Pipeline::from_raw(7)]);
        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(file.pending_pipeline_destroys(), 0);
    }

    #[test]
    fn the_last_save_waits_for_compiles_that_are_about_to_end() {
        const DEVICE: u64 = 0xdc08;
        let dir = temp_dir("last_save");
        let path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), 2);
        file.open(path.clone());
        let saved = |shard: &Shard| {
            std::fs::metadata(file.shard_path(&path, shard)).map_or(0, |file| file.len())
        };
        let grow = |shard: &Shard| {
            fake_driver::grow(DEVICE, shard.handle(), 10);
            file.record_compiled();
        };
        let [busy, idle, _] = &*file.shards else {
            panic!("two for programs and one for the rest");
        };
        let variants: [fn(&DriverPipelineCache); 2] = [
            DriverPipelineCache::save_all,
            DriverPipelineCache::save_at_exit,
        ];
        for (save, before) in variants.into_iter().zip([0, 20]) {
            let compiling = busy.in_use.read();
            grow(busy);
            grow(idle);
            std::thread::scope(|scope| {
                let last_save = scope.spawn(|| save(&file));
                // What is free is not kept waiting.
                while saved(idle) < before / 2 + 10 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert!(!last_save.is_finished());
                assert_eq!(saved(busy), before, "still compiling");
                grow(busy);
                drop(compiling);
            });
            assert_eq!(saved(busy), before + 20);
            // Compiled after the save had started, so it does not know better.
            file.save();
            assert!(!file.has_unsaved());
        }

        // A compile that takes forever is given up.
        let compiling = busy.in_use.read();
        grow(busy);
        grow(idle);
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| file.save_at_exit());
        });
        assert!(started.elapsed() < Duration::from_secs(20));
        assert_eq!((saved(busy), saved(idle)), (40, 30));
        assert!(file.has_unsaved());
        drop(compiling);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_is_written_without_new_pipelines() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let job = layout.job(1, 10);
        let dir = temp_dir("no_new_pipelines");
        let first = DriverPipelineCache::new(dev.clone(), 1);
        first.open(dir.join("vulkan_pso.bin"));
        compile(&first, &job);
        first.save();
        let path = first.program_file(1).expect("path is set");
        let written = std::fs::read(&path).expect("file written");

        // The next session loads the file and finds its pipeline there.
        let next = DriverPipelineCache::new(dev.clone(), 1);
        next.open(dir.join("vulkan_pso.bin"));
        compile(&next, &job);
        assert!(next.has_unsaved());
        // Same length, so only a write can be noticed by the contents.
        let marker = vec![0xaa; written.len()];
        std::fs::write(&path, &marker).expect("marker");
        next.save();
        assert!(!next.has_unsaved());
        assert!(next.last_save.lock().is_none());
        assert_eq!(std::fs::read(&path).expect("marker"), marker, "left alone");

        // Something new is written along with everything else.
        compile(&next, &layout.job(2, 10));
        next.save();
        let bytes = std::fs::metadata(&path).expect("file").len();
        assert!(bytes > written.len() as u64);
        assert!(next.last_save.lock().is_some());

        // SAFETY: nothing uses the caches anymore.
        unsafe {
            first.destroy();
            next.destroy();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn workers_do_not_save_again_right_after_a_save() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = DriverPipelineCache::new(dev.clone(), 1);
        let dir = temp_dir("save_if_due");
        cache.open(dir.join("vulkan_pso.bin"));
        let path = cache.program_file(1).expect("path is set");
        compile(&cache, &layout.job(1, 10));
        cache.save_if_due();
        assert!(path.exists(), "the first save does not wait");
        assert!(!cache.has_unsaved());

        std::fs::remove_file(&path).expect("remove");
        cache.record_compiled();
        cache.save_if_due();
        assert!(!path.exists());
        assert!(cache.has_unsaved(), "left for later");
        cache.save();
        assert!(path.exists(), "the save at exit does not wait");

        // SAFETY: nothing uses the caches anymore.
        unsafe { cache.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saves_only_leave_out_the_shards_that_are_in_use() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let layout = test_shaders::Layout::new(dev);
        let cache = DriverPipelineCache::new(dev.clone(), SHARDS);
        let dir = temp_dir("busy_shard");
        cache.open(dir.join("vulkan_pso.bin"));
        let [busy, free] = two_shards(&cache, &layout);
        let file = |job: &ComputeJob| cache.program_file(job.key.program_id).expect("path is set");
        compile(&cache, &busy);
        compile(&cache, &free);
        let compiling = cache.lease(busy.key.program_id);
        // Waiting for the compile would hang here, since this thread is the one doing it.
        cache.save();
        assert!(cache.has_unsaved(), "one is still to be saved");
        assert!(file(&free).exists());
        assert!(!file(&busy).exists());
        // The render thread does not wait for anything either way.
        let shared = cache.try_lease(busy.key.program_id);
        assert_eq!(shared.cache(), compiling.cache());
        assert_ne!(
            cache.try_lease(free.key.program_id).cache(),
            compiling.cache()
        );
        drop(shared);
        drop(compiling);

        // Teardown does not wait for a save on another thread for long.
        let saving = cache.path.lock();
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| cache.save_at_exit());
        });
        assert!(started.elapsed() < Duration::from_secs(20));
        drop(saving);
        assert!(cache.has_unsaved());

        cache.save_at_exit();
        assert!(!cache.has_unsaved());
        assert!(file(&busy).exists());

        // SAFETY: nothing uses the caches anymore.
        unsafe { cache.destroy() };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saturated_shard_rotates_after_stalled_merges_and_persists_new_pipelines() {
        const DEVICE: u64 = 0xdc10;
        let dir = temp_dir("saturated_merge");
        let path = dir.join("vulkan_pso.bin");
        let mut file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 2, true);
        // Set a small carried limit so the 100-byte test shard sits above the saturation floor.
        file.carried_shard_bytes = 128;
        file.add_program(1, &[(ShaderStage::Compute, vec![1; 16])]);
        let shard_idx = file.home(1).shard;
        let shard = &file.shards[shard_idx];
        let shard_path = file.shard_path(&path, shard);
        assert!(write_file(&shard_path, &[0x55; 100]));
        file.open(path);

        let old_handle = shard.handle();
        fake_driver::set_merge_mode(DEVICE, old_handle, fake_driver::MergeMode::DropWrites);
        for _ in 0..(SATURATED_SHARD_PIPELINES - 1) {
            let out = file.create_compute_background(1, |temp| {
                fake_driver::grow(DEVICE, temp, 32);
                Some(())
            });
            assert_eq!(out, Some(()));
        }
        assert_eq!(shard.handle(), old_handle, "below saturation threshold");
        assert_eq!(
            shard.stalled_merges.load(Ordering::Acquire),
            SATURATED_SHARD_PIPELINES - 1
        );

        // The 16th non-growing merge triggers clean rotation and seeds the fresh cache with
        // the latest compiled temp cache so newly compiled pipelines persist on disk.
        let out = file.create_compute_background(1, |temp| {
            fake_driver::grow(DEVICE, temp, 48);
            Some(())
        });
        assert_eq!(out, Some(()));
        let rotated_handle = shard.handle();
        assert_ne!(rotated_handle, old_handle, "saturated shard must rotate");
        assert_eq!(fake_driver::contents(DEVICE, old_handle), None);
        assert_eq!(
            fake_driver::contents(DEVICE, rotated_handle).map(|data| data.len()),
            Some(48)
        );
        assert!(shard.file.lock().is_none());
        assert_eq!(shard.stalled_merges.load(Ordering::Acquire), 0);

        file.record_program_compiled(1);
        assert!(file.checkpoint());
        assert_eq!(
            std::fs::metadata(&shard_path).expect("saved").len(),
            48,
            "fresh shard must replace the dead file on disk"
        );

        // An explicit `vkMergePipelineCaches` error rotates immediately and preserves `temp`.
        fake_driver::set_merge_mode(
            DEVICE,
            rotated_handle,
            fake_driver::MergeMode::Fail(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        );
        let out = file.create_compute_background(1, |temp| {
            fake_driver::grow(DEVICE, temp, 64);
            Some(())
        });
        assert_eq!(out, Some(()));
        let recovered_handle = shard.handle();
        assert_ne!(recovered_handle, rotated_handle);
        assert_eq!(
            fake_driver::contents(DEVICE, recovered_handle).map(|data| data.len()),
            Some(64)
        );

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_shard_rotates_saturated_shards_without_wiping_healthy_ones() {
        const DEVICE: u64 = 0xdc11;
        // Small healthy warm shards below carried_limit / 2 must never rotate for non-growth.
        assert_eq!(saturation_threshold_for(1024, 16 * MIB), None);
        assert_eq!(
            saturation_threshold_for(usize::try_from(4 * MIB).expect("fits"), 16 * MIB),
            None
        );
        assert_eq!(
            saturation_threshold_for(usize::try_from(8 * MIB).expect("fits"), 16 * MIB),
            Some(SATURATED_SHARD_PIPELINES)
        );
        assert_eq!(
            saturation_threshold_for(usize::try_from(16 * MIB).expect("fits"), 16 * MIB),
            Some(SATURATED_SHARD_PIPELINES)
        );
        assert_eq!(
            saturation_threshold_for(usize::try_from(16 * MIB + 1).expect("fits"), 16 * MIB),
            Some(DENSE_SHARD_SATURATED_PIPELINES)
        );

        let dir = temp_dir("saturated_write_shard");
        let path = dir.join("vulkan_pso.bin");
        let mut file = DriverPipelineCache::new(fake_driver::new(DEVICE), 1);
        file.add_program(1, &[(ShaderStage::Compute, vec![2; 16])]);
        let shard_path = file.shard_path(&path, &file.shards[0]);
        assert!(write_file(&shard_path, &[0x77; 1024]));
        file.open(path);
        file.begin_startup_lookup();
        assert!(file.finish_startup_lookup());

        // First verify a small warm shard (1 KiB << carried_shard_bytes/2) is NOT wiped even
        // after >= SATURATED_SHARD_PIPELINES cache-hit / non-growing compiles.
        let old_handle = file.shards[0].handle();
        for _ in 0..(SATURATED_SHARD_PIPELINES + 4) {
            file.record_program_compiled(1);
        }
        file.save();
        assert_eq!(
            file.shards[0].handle(),
            old_handle,
            "small warm shard below saturation floor must not be wiped"
        );
        assert_eq!(
            std::fs::metadata(&shard_path).expect("still there").len(),
            1024
        );

        // Now lower `carried_shard_bytes` so the 1 KiB shard sits above the saturation floor
        // and reset counters to test dense-shard rotation.
        file.carried_shard_bytes = 2048;
        file.shards[0]
            .confirmed_compiles
            .store(0, Ordering::Release);
        file.shards[0]
            .new_pipelines_since_save
            .store(0, Ordering::Release);
        let shard = &file.shards[0];
        for _ in 0..(SATURATED_SHARD_PIPELINES - 1) {
            file.record_program_compiled(1);
        }
        file.save();
        assert_eq!(shard.handle(), old_handle);
        assert_eq!(
            shard.new_pipelines_since_save.load(Ordering::Acquire),
            SATURATED_SHARD_PIPELINES - 1,
            "unabsorbed compiles must not be silently discarded"
        );
        assert_eq!(
            std::fs::metadata(&shard_path).expect("still there").len(),
            1024
        );

        // One more confirmed compile without byte growth triggers rotation and cleans up the
        // dead on-disk file.
        file.record_program_compiled(1);
        file.save();
        assert_ne!(shard.handle(), old_handle);
        assert_eq!(fake_driver::contents(DEVICE, old_handle), None);
        assert!(
            !shard_path.exists(),
            "empty rotated fake shard removes stale file"
        );
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 0);
        assert_eq!(shard.new_pipelines_since_save.load(Ordering::Acquire), 0);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_write_shards_persists_all_shards_and_respects_save_thread_bounds() {
        const DEVICE: u64 = 0xdc12;
        assert_eq!(CHECKPOINT_SPARE_KIB, 128 * 1024);
        assert_eq!(save_threads(4, RAM_32_GIB), 2);
        assert_eq!(save_threads(6, RAM_32_GIB), 2);
        assert_eq!(save_threads(16, RAM_16_GIB), 2);
        assert_eq!(save_threads(8, RAM_32_GIB), 4);
        assert_eq!(save_threads(16, None), 4);

        let dir = temp_dir("parallel_save");
        let path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new(fake_driver::new(DEVICE), SHARDS);
        file.open(path.clone());
        for (idx, shard) in file.shards.iter().enumerate() {
            fake_driver::grow(DEVICE, shard.handle(), (idx + 1) * 16);
        }
        file.record_compiled();
        file.save();
        assert!(!file.has_unsaved());
        for (idx, shard) in file.shards.iter().enumerate() {
            let shard_path = file.shard_path(&path, shard);
            let expected = ((idx + 1) * 16) as u64;
            assert_eq!(
                std::fs::metadata(&shard_path).expect("shard written").len(),
                expected,
                "shard {idx} mismatch"
            );
        }

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn policy_version_bump_prunes_bloated_shards_once_without_touching_warm_shards() {
        let title = Title::new("prune_policy_v2");
        // Simulate an existing v1 policy version file for the same codegen version.
        let old_ver = [7392_u32.to_le_bytes(), 1_u32.to_le_bytes()].concat();
        assert!(write_file(&title.path.with_extension("ver"), &old_ver));
        // Bloated Kirby-sized shards (> 16 MiB on 16 GiB host) vs warm small shards.
        title.add_shard(Some(0), 19 * MIB);
        title.add_shard(Some(1), 24 * MIB);
        title.add_shard(Some(2), 5 * MIB);
        title.add_shard(Some(3), 16 * MIB);

        assert_eq!(
            title.prune(7392, RAM_16_GIB),
            ["vulkan_pso.02.bin", "vulkan_pso.03.bin"]
        );

        // Once upgraded to `PRUNE_POLICY_VERSION`, subsequent boots leave shards alone.
        title.add_shard(Some(0), 19 * MIB);
        assert_eq!(
            title.prune(7392, RAM_16_GIB),
            [
                "vulkan_pso.00.bin",
                "vulkan_pso.02.bin",
                "vulkan_pso.03.bin"
            ]
        );
    }

    #[test]
    fn partial_saturation_still_rotates_dense_shard_across_small_growth_and_saves() {
        const DEVICE: u64 = 0xdc13;
        let dir = temp_dir("partial_saturation");
        let path = dir.join("vulkan_pso.bin");
        let mut file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 1, true);
        // Load a 200-byte dense shard above `carried_shard_bytes` (128) so its threshold is
        // `DENSE_SHARD_SATURATED_PIPELINES` (6).
        file.carried_shard_bytes = 128;
        file.add_program(1, &[(ShaderStage::Compute, vec![3; 16])]);
        let shard_idx = file.home(1).shard;
        let shard = &file.shards[shard_idx];
        let shard_path = file.shard_path(&path, shard);
        assert!(write_file(&shard_path, &[0x44; 200]));
        file.open(path);

        let old_handle = shard.handle();
        // 5 stalled merges bring `stalled_merges` right below the dense threshold (6).
        fake_driver::set_merge_mode(DEVICE, old_handle, fake_driver::MergeMode::DropWrites);
        for _ in 0..(DENSE_SHARD_SATURATED_PIPELINES - 1) {
            let out = file.create_compute_background(1, |temp| {
                fake_driver::grow(DEVICE, temp, 48);
                Some(())
            });
            assert_eq!(out, Some(()));
        }
        assert_eq!(shard.handle(), old_handle);
        assert_eq!(
            shard.stalled_merges.load(Ordering::Acquire),
            DENSE_SHARD_SATURATED_PIPELINES - 1
        );

        // One small accepted merge (4 bytes out of a 48-byte temp cache) must only step
        // `stalled_merges` down by 1 rather than wiping it back to 0, and must not wipe
        // `confirmed_compiles` on partial growth.
        shard.confirmed_compiles.store(3, Ordering::Release);
        fake_driver::set_merge_mode(DEVICE, old_handle, fake_driver::MergeMode::PartialBytes(4));
        let out = file.create_compute_background(1, |temp| {
            fake_driver::grow(DEVICE, temp, 48);
            Some(())
        });
        assert_eq!(out, Some(()));
        assert_eq!(shard.handle(), old_handle);
        assert_eq!(
            shard.stalled_merges.load(Ordering::Acquire),
            DENSE_SHARD_SATURATED_PIPELINES - 2
        );
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 3);

        // Saving the grown shard (`bytes > file.cache_bytes`) must NOT wipe `stalled_merges`
        // (or `confirmed_compiles` while merges are stalled).
        file.save();
        assert_eq!(std::fs::metadata(&shard_path).expect("saved").len(), 204);
        assert_eq!(
            shard.stalled_merges.load(Ordering::Acquire),
            DENSE_SHARD_SATURATED_PIPELINES - 2
        );
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 3);

        // Two more stalled merges push `stalled_merges` from 4 -> 5 -> 6 and rotate the shard,
        // seeding the fresh cache with the latest compiled temp cache.
        fake_driver::set_merge_mode(DEVICE, old_handle, fake_driver::MergeMode::DropWrites);
        let out = file.create_compute_background(1, |temp| {
            fake_driver::grow(DEVICE, temp, 48);
            Some(())
        });
        assert_eq!(out, Some(()));
        assert_eq!(shard.handle(), old_handle);
        assert_eq!(
            shard.stalled_merges.load(Ordering::Acquire),
            DENSE_SHARD_SATURATED_PIPELINES - 1
        );

        let out = file.create_compute_background(1, |temp| {
            fake_driver::grow(DEVICE, temp, 64);
            Some(())
        });
        assert_eq!(out, Some(()));
        let rotated_handle = shard.handle();
        assert_ne!(
            rotated_handle, old_handle,
            "partially saturated dense shard must still rotate"
        );
        assert_eq!(
            fake_driver::contents(DEVICE, rotated_handle).map(|data| data.len()),
            Some(64)
        );
        assert_eq!(shard.stalled_merges.load(Ordering::Acquire), 0);
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 0);

        // Verify a healthy shard recovers cleanly: clean full-size merges step `stalled_merges`
        // back down to 0 and do not falsely rotate.
        fake_driver::grow(DEVICE, rotated_handle, 136); // 200 bytes total
        fake_driver::set_merge_mode(DEVICE, rotated_handle, fake_driver::MergeMode::DropWrites);
        for _ in 0..2 {
            let _ = file.create_compute_background(1, |temp| {
                fake_driver::grow(DEVICE, temp, 32);
                Some(())
            });
        }
        assert_eq!(shard.stalled_merges.load(Ordering::Acquire), 2);
        fake_driver::clear_merge_mode(DEVICE, rotated_handle);
        for _ in 0..2 {
            let _ = file.create_compute_background(1, |temp| {
                fake_driver::grow(DEVICE, temp, 32);
                Some(())
            });
        }
        assert_eq!(shard.handle(), rotated_handle);
        assert_eq!(shard.stalled_merges.load(Ordering::Acquire), 0);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn busy_shard_temp_pipeline_tracks_slow_confirmed_compiles() {
        const DEVICE: u64 = 0xdc14;
        let file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 1, true);
        file.add_program(1, &[(ShaderStage::Compute, vec![4; 16])]);
        let shard_idx = file.home(1).shard;
        let shard = &file.shards[shard_idx];

        // Hold `in_use.write()` so `create_pipeline` falls through to the busy-shard temp cache
        // path and enqueues the temp cache instead of merging immediately.
        let busy = shard.in_use.write();
        let res = file.create_pipeline(1, |temp, _| {
            assert_ne!(temp, vk::PipelineCache::null());
            assert_ne!(temp, shard.handle());
            fake_driver::grow(DEVICE, temp, 32);
            std::thread::sleep(super::SLOW_PSO + Duration::from_millis(5));
            Ok::<_, ()>(())
        });
        assert_eq!(res, Ok(()));
        assert_eq!(shard.new_pipelines_since_save.load(Ordering::Acquire), 1);
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 1);
        assert!(file.has_pending_merges());
        drop(busy);

        // Merging cleanly absorbs the queued temp cache and decrements `confirmed_compiles`.
        file.try_merge_pending_for(shard_idx);
        assert!(!file.has_pending_merges());
        assert_eq!(shard.confirmed_compiles.load(Ordering::Acquire), 0);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
    }

    #[test]
    fn evict_idle_shards_saves_dirty_reloads_on_demand_and_preserves_primary_and_legacy_file() {
        const DEVICE: u64 = 0xdc15;
        let dir = temp_dir("evict_idle_shards");
        let path = dir.join("vulkan_pso.bin");
        let legacy_payload = vec![0xABu8; 256];
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(&path, &legacy_payload).expect("write legacy");

        let file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 2, false);
        file.add_program(1, &[(ShaderStage::Compute, vec![1; 16])]);
        let mut p2 = 2u64;
        while file.home(p2).shard == file.home(1).shard {
            p2 += 1;
            let byte = u8::try_from(p2 & 0xFF).unwrap_or(0);
            file.add_program(p2, &[(ShaderStage::Compute, vec![byte; 16])]);
        }
        let s1 = file.home(1).shard;
        let s2 = file.home(p2).shard;
        assert_ne!(s1, s2);

        file.open(path.clone());
        file.begin_startup_lookup();
        assert!(file.legacy.read().is_some());
        // Mark program 1 as served by legacy so we verify eviction resets `home.legacy`.
        assert!(file.look_up(1, |_| Some(())).is_some());
        assert!(file.finish_startup_lookup());

        // Populate both program shards and the primary shard.
        let primary_handle = file.primary();
        fake_driver::grow(DEVICE, primary_handle, 512);
        let h1 = file.lease_shard(1).cache();
        fake_driver::grow(DEVICE, h1, 1024);
        file.shards[s1]
            .resident_bytes
            .store(1024, Ordering::Release);
        let h2 = file.lease_shard(p2).cache();
        fake_driver::grow(DEVICE, h2, 2048);
        file.shards[s2]
            .resident_bytes
            .store(2048, Ordering::Release);
        // Age s1 so it looks idle while keeping s2 fresh.
        file.shards[s1].last_used_ms.store(0, Ordering::Release);
        file.shards[s2]
            .last_used_ms
            .store(file.now_ms().saturating_add(60_000), Ordering::Release);

        let freed = file.evict_idle_shards(Duration::from_millis(0), 2048, true);
        assert!(freed >= 1024 + 256, "freed={freed}");
        // Legacy handle destroyed in memory, but `vulkan_pso.bin` MUST remain on disk!
        assert!(file.legacy.read().is_none());
        assert!(!file.home(1).legacy);
        assert!(
            path.exists(),
            "evicting LegacyCache must NOT delete vulkan_pso.bin"
        );
        // Primary shard is NEVER evicted.
        assert_eq!(file.primary(), primary_handle);
        assert!(
            !file.shards[file.program_shards()]
                .evicted
                .load(Ordering::Acquire)
        );
        // s1 was dirty -> saved atomically before destruction; s2 stayed resident.
        assert!(file.shards[s1].evicted.load(Ordering::Acquire));
        assert_eq!(file.shards[s1].handle(), vk::PipelineCache::null());
        assert!(!file.shards[s2].evicted.load(Ordering::Acquire));
        let s1_path = file.program_file(1).expect("s1 path");
        assert_eq!(
            std::fs::read(&s1_path)
                .expect("s1 persisted before eviction")
                .len(),
            1024
        );

        // `write_shard` on an evicted shard with no pending merges returns `Outcome::Current`.
        assert_eq!(
            file.write_shard(s1, &file.shards[s1], &s1_path, super::SaveScope::Idle, None),
            super::Outcome::Current
        );
        assert!(file.shards[s1].evicted.load(Ordering::Acquire));

        // Enqueuing a temp cache while evicted stores it in `pending_merges` without reloading.
        let temp_info = vk::PipelineCacheCreateInfo::default();
        // SAFETY: fake driver test cache, consumed by `merge_or_enqueue_temp_cache`.
        let temp = unsafe { file.device.create_pipeline_cache(&temp_info, None) }.expect("temp");
        fake_driver::grow(DEVICE, temp, 128);
        file.merge_or_enqueue_temp_cache(s1, temp);
        assert!(file.shards[s1].evicted.load(Ordering::Acquire));
        assert!(file.has_pending_merges_for(s1));

        // Leasing reloads s1 from disk AND merges the pending temp cache transparently!
        let reloaded = file.lease_shard(1);
        assert!(!file.shards[s1].evicted.load(Ordering::Acquire));
        assert_ne!(reloaded.cache(), vk::PipelineCache::null());
        assert!(!file.has_pending_merges_for(s1));
        assert_eq!(
            fake_driver::contents(DEVICE, reloaded.cache()).map(|d| d.len()),
            Some(1024 + 128)
        );
        drop(reloaded);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evict_idle_shards_aborts_eviction_when_disk_write_fails() {
        const DEVICE: u64 = 0xdc16;
        let dir = temp_dir("evict_write_fail");
        let base_path = dir.join("vulkan_pso.bin");
        let file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 1, false);
        file.add_program(1, &[(ShaderStage::Compute, vec![7; 16])]);
        let s0 = file.home(1).shard;
        file.open(base_path);

        let h0 = file.lease_shard(1).cache();
        fake_driver::grow(DEVICE, h0, 512);
        file.shards[s0].resident_bytes.store(512, Ordering::Release);
        file.shards[s0].last_used_ms.store(0, Ordering::Release);

        // Replace target shard file path with a directory so `write_file` fails cleanly.
        let shard_path = file.program_file(1).expect("shard path");
        std::fs::create_dir_all(&shard_path).expect("dir blocking file write");

        let freed = file.evict_idle_shards(Duration::from_millis(0), 0, false);
        assert_eq!(freed, 0);
        assert!(
            !file.shards[s0].evicted.load(Ordering::Acquire),
            "eviction must abort when persisting a dirty shard fails"
        );
        assert_eq!(file.shards[s0].handle(), h0);

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_vk_pipeline_cache_header_parses_valid_and_rejects_short_or_bad_version() {
        assert!(super::parse_vk_pipeline_cache_header(&[]).is_none());
        assert!(super::parse_vk_pipeline_cache_header(&[0u8; 31]).is_none());

        let mut hdr = Vec::new();
        hdr.extend_from_slice(&32u32.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&0x10de_u32.to_le_bytes());
        hdr.extend_from_slice(&0x2684_u32.to_le_bytes());
        let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        hdr.extend_from_slice(&uuid);
        hdr.extend_from_slice(&[0xAA; 8]); // trailing payload

        let parsed = super::parse_vk_pipeline_cache_header(&hdr).expect("valid v1 header");
        assert_eq!(parsed.header_size, 32);
        assert_eq!(parsed.vendor_id, 0x10de);
        assert_eq!(parsed.device_id, 0x2684);
        assert_eq!(parsed.pipeline_cache_uuid, uuid);

        // Header size < 32 is invalid.
        let mut small = hdr.clone();
        small[0..4].copy_from_slice(&16u32.to_le_bytes());
        assert!(super::parse_vk_pipeline_cache_header(&small).is_none());

        // Version != 1 is invalid.
        let mut bad_ver = hdr;
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(super::parse_vk_pipeline_cache_header(&bad_ver).is_none());
    }

    #[test]
    fn reset_for_next_title_replaces_program_shards_and_preserves_primary_handle() {
        const DEVICE: u64 = 0xdc17;
        let dir = temp_dir("reset_next_title");
        let _ = std::fs::remove_dir_all(&dir);
        let file = DriverPipelineCache::new_with_options(fake_driver::new(DEVICE), 2, false);
        let primary_before = file.primary();
        let shard0_before = file.shards[0].handle();
        let shard1_before = file.shards[1].handle();

        file.open(dir.join("vulkan_pso.bin"));
        file.begin_startup_lookup();
        file.add_program(1, &[(ShaderStage::Compute, vec![7; 16])]);
        let shard_idx = file.home(1).shard;
        fake_driver::grow(DEVICE, file.shards[shard_idx].handle(), 128);
        file.record_program_compiled(1);
        assert_eq!(file.compiled(), 1);
        assert!(file.can_look_up());
        assert!(file.is_startup_lookup());

        file.reset_for_next_title();

        assert_eq!(
            file.primary(),
            primary_before,
            "primary handle must remain intact across title resets"
        );
        assert_ne!(file.shards[0].handle(), shard0_before);
        assert_ne!(file.shards[1].handle(), shard1_before);
        assert!(fake_driver::contents(DEVICE, shard0_before).is_none());
        assert!(fake_driver::contents(DEVICE, shard1_before).is_none());
        assert_eq!(
            fake_driver::contents(DEVICE, file.shards[0].handle()),
            Some(Vec::new())
        );
        assert_eq!(file.compiled(), 0);
        assert!(!file.can_look_up());
        assert!(!file.is_startup_lookup());
        assert!(file.homes.read().is_empty());
        assert!(file.path.lock().is_none());

        // SAFETY: nothing uses the caches anymore.
        unsafe { file.destroy() };
        assert_eq!(fake_driver::live_caches(DEVICE), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
