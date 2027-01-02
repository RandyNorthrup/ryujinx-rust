// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU cached texture.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.Texture`.
//!
//! A `Texture` wraps a host GPU texture and manages guest-to-host memory
//! synchronization, scaling, view management, and reference counting.
//!
//! # Ownership model
//!
//! In Rust, `Texture` is held behind `Arc` since multiple systems
//! reference it (TexturePool, TextureCache, views, TextureGroup).
//! Interior mutability is provided through `RwLock` on mutable state.
//!
//! # Incomplete
//!
//! Methods that depend on `TextureGroup`, `TextureCache`, and `TexturePool`
//! are documented but not yet implemented. Those types have a circular
//! dependency with `Texture` that must be resolved together.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};
use std::sync::{Arc, OnceLock, Weak};

/// Bit 0 of [`Texture::sync_flags`]: at least one CPU tracking handle in the
/// texture's [`TextureGroup`] is dirty and may need a guest -> host upload.
pub(crate) const SYNC_FLAG_DIRTY: u8 = 1 << 0;

/// Bit 1 of [`Texture::sync_flags`]: at least one deferred GPU-to-GPU alias
/// slice copy is queued in `copy_deps.deferred`.
pub(crate) const SYNC_FLAG_DEFERRED_COPIES: u8 = 1 << 1;

// -- `Texture::note_modifying` lock-free fast-path diagnostics (`RYUJINX_DIAG_STATS=1`) --
static RT_NOTE_MODIFYING_FAST: AtomicU64 = AtomicU64::new(0);
static RT_NOTE_MODIFYING_SLOW: AtomicU64 = AtomicU64::new(0);
static RT_NM_SLOW_COPY: AtomicU64 = AtomicU64::new(0);
static RT_NM_SLOW_LIN: AtomicU64 = AtomicU64::new(0);
static RT_NM_SLOW_SYNC: AtomicU64 = AtomicU64::new(0);
static RT_NM_SLOW_MOD: AtomicU64 = AtomicU64::new(0);
static RT_NM_SLOW_FMT: AtomicU64 = AtomicU64::new(0);

/// Take and reset `(fast, slow, copy, lin, sync, mod, fmt)` counters for
/// [`Texture::note_modifying`].
#[must_use]
pub(crate) fn take_note_modifying_diag() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        RT_NOTE_MODIFYING_FAST.swap(0, Ordering::Relaxed),
        RT_NOTE_MODIFYING_SLOW.swap(0, Ordering::Relaxed),
        RT_NM_SLOW_COPY.swap(0, Ordering::Relaxed),
        RT_NM_SLOW_LIN.swap(0, Ordering::Relaxed),
        RT_NM_SLOW_SYNC.swap(0, Ordering::Relaxed),
        RT_NM_SLOW_MOD.swap(0, Ordering::Relaxed),
        RT_NM_SLOW_FMT.swap(0, Ordering::Relaxed),
    )
}

/// Monotonic generation bumped whenever any texture's guest memory is written
/// or a deferred GPU-to-GPU alias copy is queued. Lets `TextureBindingsManager`
/// skip scanning hundreds of clean bindless textures on every draw in O(1).
static GLOBAL_TEXTURE_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Total bytes retained across all live `TextureState::current_data`
/// byte-comparison snapshots.
static CURRENT_DATA_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);

const CURRENT_DATA_TIGHT_HOST_RAM_BYTES: u64 = 18 * 1024 * 1024 * 1024;
const MAX_BYTE_CMP_BYTES_BL_TIGHT: usize = 16 * 1024 * 1024;
const MAX_BYTE_CMP_BYTES_LINEAR_TIGHT: usize = 32 * 1024 * 1024;
const MAX_BYTE_CMP_BYTES_BL_DEFAULT: usize = 64 * 1024 * 1024;
const MAX_BYTE_CMP_BYTES_LINEAR_DEFAULT: usize = 128 * 1024 * 1024;
const CURRENT_DATA_GLOBAL_CAP_TIGHT_BYTES: u64 = 128 * 1024 * 1024;
const CURRENT_DATA_GLOBAL_CAP_DEFAULT_BYTES: u64 = 512 * 1024 * 1024;

#[inline]
const fn current_data_limits_for_host_ram(host_ram_bytes: u64) -> (usize, usize, u64) {
    if host_ram_bytes > 0 && host_ram_bytes <= CURRENT_DATA_TIGHT_HOST_RAM_BYTES {
        (
            MAX_BYTE_CMP_BYTES_BL_TIGHT,
            MAX_BYTE_CMP_BYTES_LINEAR_TIGHT,
            CURRENT_DATA_GLOBAL_CAP_TIGHT_BYTES,
        )
    } else {
        (
            MAX_BYTE_CMP_BYTES_BL_DEFAULT,
            MAX_BYTE_CMP_BYTES_LINEAR_DEFAULT,
            CURRENT_DATA_GLOBAL_CAP_DEFAULT_BYTES,
        )
    }
}

#[inline]
fn host_current_data_limits() -> (usize, usize, u64) {
    static LIMITS: OnceLock<(usize, usize, u64)> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        current_data_limits_for_host_ram(
            ryujinx_common::system_interop::total_physical_memory_bytes(),
        )
    })
}

#[inline]
fn current_data_add_bytes(bytes: usize) {
    if bytes != 0 {
        CURRENT_DATA_TOTAL_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

#[inline]
fn current_data_sub_bytes(bytes: usize) {
    if bytes != 0 {
        let b = bytes as u64;
        let mut cur = CURRENT_DATA_TOTAL_BYTES.load(Ordering::Relaxed);
        while let Err(next) = CURRENT_DATA_TOTAL_BYTES.compare_exchange_weak(
            cur,
            cur.saturating_sub(b),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }
}

/// Total bytes currently held across all live `TextureState::current_data`
/// byte-comparison snapshots.
#[inline]
#[must_use]
pub(crate) fn current_data_total_bytes() -> u64 {
    CURRENT_DATA_TOTAL_BYTES.load(Ordering::Relaxed)
}

/// Global byte cap for `TextureState::current_data` snapshots on this host.
#[inline]
#[must_use]
pub(crate) fn current_data_global_cap_bytes() -> u64 {
    host_current_data_limits().2
}

/// Monotonic generation bumped ONLY when a texture exposed in a direct-from-pool
/// bindless array is dirtied or receives a deferred copy, so unrelated render
/// target / single-texture writes never trigger O(3,600) bindless array scans.
static GLOBAL_DIRECT_BINDLESS_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic generation bumped whenever a texture exposed in a direct-from-pool
/// bindless array needs [`Texture::signal_modified_bindless`] to do work again,
/// for a reason not covered by [`global_direct_bindless_dirty_gen`] or
/// [`sparse_pa_reg_gen`](super::sparse_virtual_texture::sparse_pa_reg_gen).
static GLOBAL_BINDLESS_STORE_GEN: AtomicU64 = AtomicU64::new(1);

/// Number of buckets in `TEXTURE_BUCKET_INV_GENS`.
pub(crate) const INV_BUCKETS: usize = 64;

/// Capacity of the lock-free texture dirty/invalidation bucket rings mirroring
/// `UBO_DIRTY_RING` so `L15TexCache` / `L15ImgCache` isolate per-bucket bumps
/// without wiping all 16,384 clean bits.
pub(crate) const TEX_BUCKET_RING_LEN: usize = 64;

const _: () = assert!(TEX_BUCKET_RING_LEN.is_power_of_two());

/// Sentinel bucket recorded in the lock-free rings when a global (non-bucketed)
/// bump requires callers to fall back to a full clean-bit clear.
const TEX_BUCKET_RING_ALL: u32 = u32::MAX;

/// Monotonic generation bumped whenever any texture is disposed, unmapped,
/// removed from pools, or swaps its host storage handle.
#[cfg(not(test))]
static GLOBAL_TEXTURE_INVALIDATE_GEN: AtomicU64 = AtomicU64::new(1);

/// Per-bucket split of [`GLOBAL_TEXTURE_INVALIDATE_GEN`] indexed by
/// `dirty_bucket & 63`, isolating L1.5 texture-descriptor cache invalidations
/// to `1 / 64`th of live textures.
#[cfg(not(test))]
static TEXTURE_BUCKET_INV_GENS: [AtomicU64; INV_BUCKETS] =
    [const { AtomicU64::new(1) }; INV_BUCKETS];

/// Monotonic sequence counter paired 1:1 with `GLOBAL_TEXTURE_INVALIDATE_GEN`.
#[cfg(not(test))]
static TEX_INV_RING_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);
/// Per-slot seqlock tags (`seq + 1` once published) for `TEX_INV_RING_BUCKET`.
#[cfg(not(test))]
static TEX_INV_RING_TAG: [AtomicU64; TEX_BUCKET_RING_LEN] =
    [const { AtomicU64::new(0) }; TEX_BUCKET_RING_LEN];
/// Per-slot invalidated `dirty_bucket & 63` (or [`TEX_BUCKET_RING_ALL`]).
#[cfg(not(test))]
static TEX_INV_RING_BUCKET: [AtomicU32; TEX_BUCKET_RING_LEN] =
    [const { AtomicU32::new(0) }; TEX_BUCKET_RING_LEN];

/// Monotonic generation bumped when a texture exposed in a direct-from-pool
/// bindless array is invalidated or disposed *outside* `TexturePool`'s own
/// descriptor-replacement path (e.g. VRAM eviction, `remove_from_pools`, unmap,
/// rescale, promotion, or format-view eviction). Lets `scan_populated_direct_ref`
/// and direct bindless arrays skip 25k-element `is_disposed()` scans on routine
/// pool-slot overwrites that are already tracked in `direct_dirty_slots`.
#[cfg(not(test))]
static DIRECT_BINDLESS_OOB_DISPOSE_GEN: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
thread_local! {
    /// Per-test-thread invalidation generation so parallel `cargo test`
    /// threads asserting exact L2 descriptor cache hit/miss counts never
    /// observe unrelated tests promoting or disposing textures.
    static TEST_TEXTURE_INVALIDATE_GEN: Cell<u64> = const { Cell::new(1) };
    /// Per-test-thread per-bucket invalidation generations mirroring
    /// `TEXTURE_BUCKET_INV_GENS`.
    static TEST_TEXTURE_BUCKET_INV_GENS: [Cell<u64>; INV_BUCKETS] =
        const { [const { Cell::new(1) }; INV_BUCKETS] };
    /// Per-test-thread invalidation bucket ring paired 1:1 with
    /// `TEST_TEXTURE_INVALIDATE_GEN`.
    static TEST_TEX_INV_RING_WRITE_SEQ: Cell<u64> = const { Cell::new(1) };
    static TEST_TEX_INV_RING_TAG: [Cell<u64>; TEX_BUCKET_RING_LEN] =
        const { [const { Cell::new(0) }; TEX_BUCKET_RING_LEN] };
    static TEST_TEX_INV_RING_BUCKET: [Cell<u32>; TEX_BUCKET_RING_LEN] =
        const { [const { Cell::new(0) }; TEX_BUCKET_RING_LEN] };
    /// Per-test-thread out-of-band direct-bindless invalidation generation.
    static TEST_DIRECT_BINDLESS_OOB_DISPOSE_GEN: Cell<u64> = const { Cell::new(1) };
}

/// Monotonic generation bumped whenever any texture becomes dirty from CPU
/// memory writes, DMA/I2M invalidations, or first-time alias copy-link
/// registration (NOT bumped by GPU RT/UAV `signal_modified()` deferred copies).
static GLOBAL_TEXTURE_CPU_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic sequence counter paired 1:1 with `GLOBAL_TEXTURE_CPU_DIRTY_GEN`.
static TEX_CPU_DIRTY_RING_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);
/// Per-slot seqlock tags (`seq + 1` once published) for `TEX_CPU_DIRTY_RING_BUCKET`.
static TEX_CPU_DIRTY_RING_TAG: [AtomicU64; TEX_BUCKET_RING_LEN] =
    [const { AtomicU64::new(0) }; TEX_BUCKET_RING_LEN];
/// Per-slot CPU-dirtied bucket index (or [`TEX_BUCKET_RING_ALL`]).
static TEX_CPU_DIRTY_RING_BUCKET: [AtomicU32; TEX_BUCKET_RING_LEN] =
    [const { AtomicU32::new(0) }; TEX_BUCKET_RING_LEN];

/// Records `bucket` in the lock-free CPU-dirty ring immediately before
/// advancing `GLOBAL_TEXTURE_CPU_DIRTY_GEN`.
#[inline]
fn record_tex_cpu_dirty_bucket(bucket: u32) {
    let seq = TEX_CPU_DIRTY_RING_WRITE_SEQ.fetch_add(1, Ordering::AcqRel);
    let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
    TEX_CPU_DIRTY_RING_TAG[slot].store(0, Ordering::Release);
    TEX_CPU_DIRTY_RING_BUCKET[slot].store(bucket, Ordering::Relaxed);
    TEX_CPU_DIRTY_RING_TAG[slot].store(seq.wrapping_add(1), Ordering::Release);
}

/// Computes the 64-bit bloom mask (`1u64 << (bucket & 63)`) of all texture
/// `dirty_bucket`s that bumped `GLOBAL_TEXTURE_CPU_DIRTY_GEN` in
/// `[since_gen, cur_gen)`.
///
/// Returns `Some(0)` when `cur_gen == since_gen`, `Some(mask)` when `<= 64`
/// bucketed entries exist in the ring with matching seqlock tags and no
/// in-flight concurrent writer, or `None` on overflow, wildcard global bump,
/// or concurrent write (callers fall back to a full clean-bit clear).
#[inline]
#[must_use]
pub(crate) fn tex_cpu_dirty_bucket_bloom_since(since_gen: u64, cur_gen: u64) -> Option<u64> {
    if cur_gen == since_gen {
        return Some(0);
    }
    let delta = cur_gen.checked_sub(since_gen)?;
    if delta > TEX_BUCKET_RING_LEN as u64 {
        return None;
    }
    if TEX_CPU_DIRTY_RING_WRITE_SEQ.load(Ordering::Acquire) != cur_gen {
        return None;
    }
    let mut bloom = 0u64;
    let mut seq = since_gen;
    while seq < cur_gen {
        let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
        let expected_tag = seq.wrapping_add(1);
        if TEX_CPU_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        let bucket = TEX_CPU_DIRTY_RING_BUCKET[slot].load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if TEX_CPU_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        if bucket == TEX_BUCKET_RING_ALL {
            return None;
        }
        bloom |= 1u64 << (bucket & 63);
        seq += 1;
    }
    Some(bloom)
}

/// Records `bucket` in the invalidation bucket ring immediately before
/// advancing `GLOBAL_TEXTURE_INVALIDATE_GEN`.
#[inline]
fn record_tex_inv_bucket(bucket: u32) {
    #[cfg(not(test))]
    {
        let seq = TEX_INV_RING_WRITE_SEQ.fetch_add(1, Ordering::AcqRel);
        let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
        TEX_INV_RING_TAG[slot].store(0, Ordering::Release);
        TEX_INV_RING_BUCKET[slot].store(bucket, Ordering::Relaxed);
        TEX_INV_RING_TAG[slot].store(seq.wrapping_add(1), Ordering::Release);
    }
    #[cfg(test)]
    {
        TEST_TEX_INV_RING_WRITE_SEQ.with(|wseq| {
            let seq = wseq.get();
            wseq.set(seq.wrapping_add(1));
            let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
            TEST_TEX_INV_RING_BUCKET.with(|b| b[slot].set(bucket));
            TEST_TEX_INV_RING_TAG.with(|t| t[slot].set(seq.wrapping_add(1)));
        });
    }
}

/// Computes the 64-bit bloom mask (`1u64 << (bucket & 63)`) of all texture
/// `dirty_bucket`s that bumped `GLOBAL_TEXTURE_INVALIDATE_GEN` in
/// `[since_gen, cur_gen)`.
///
/// Returns `Some(0)` when `cur_gen == since_gen`, `Some(mask)` when `<= 64`
/// bucketed entries exist in the ring with matching seqlock tags and no
/// in-flight concurrent writer, or `None` on overflow, global invalidation, or
/// concurrent write.
#[inline]
#[must_use]
pub(crate) fn tex_inv_bucket_bloom_since(since_gen: u64, cur_gen: u64) -> Option<u64> {
    if cur_gen == since_gen {
        return Some(0);
    }
    let delta = cur_gen.checked_sub(since_gen)?;
    if delta > TEX_BUCKET_RING_LEN as u64 {
        return None;
    }
    #[cfg(not(test))]
    {
        if TEX_INV_RING_WRITE_SEQ.load(Ordering::Acquire) != cur_gen {
            return None;
        }
        let mut bloom = 0u64;
        let mut seq = since_gen;
        while seq < cur_gen {
            let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
            let expected_tag = seq.wrapping_add(1);
            if TEX_INV_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
                return None;
            }
            let bucket = TEX_INV_RING_BUCKET[slot].load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            if TEX_INV_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
                return None;
            }
            if bucket == TEX_BUCKET_RING_ALL {
                return None;
            }
            bloom |= 1u64 << (bucket & 63);
            seq += 1;
        }
        Some(bloom)
    }
    #[cfg(test)]
    {
        if TEST_TEX_INV_RING_WRITE_SEQ.get() != cur_gen {
            return None;
        }
        TEST_TEX_INV_RING_TAG.with(|tags| {
            TEST_TEX_INV_RING_BUCKET.with(|buckets| {
                let mut bloom = 0u64;
                let mut seq = since_gen;
                while seq < cur_gen {
                    let slot = (seq as usize) & (TEX_BUCKET_RING_LEN - 1);
                    if tags[slot].get() != seq.wrapping_add(1) {
                        return None;
                    }
                    let bucket = buckets[slot].get();
                    if bucket == TEX_BUCKET_RING_ALL {
                        return None;
                    }
                    bloom |= 1u64 << (bucket & 63);
                    seq += 1;
                }
                Some(bloom)
            })
        })
    }
}

/// Read the current global texture dirty generation (CPU writes + GPU deferred copies).
#[inline]
#[must_use]
pub(crate) fn global_texture_dirty_gen() -> u64 {
    GLOBAL_TEXTURE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Read the current global CPU-side texture dirty generation.
///
/// Advances only when guest/CPU memory writes or host-memory invalidations
/// require CPU->GPU uploads (`SYNC_FLAG_DIRTY`), or on first-time copy-link
/// registration — NOT when GPU RT/UAV draws trigger deferred GPU-to-GPU alias
/// copies (`SYNC_FLAG_DEFERRED_COPIES`).
#[inline]
#[must_use]
pub(crate) fn global_texture_cpu_dirty_gen() -> u64 {
    GLOBAL_TEXTURE_CPU_DIRTY_GEN.load(Ordering::Acquire)
}

/// Advance the global CPU-side (and combined) texture dirty generations.
#[inline]
#[allow(dead_code)]
pub(crate) fn bump_global_texture_cpu_dirty_gen() {
    record_tex_cpu_dirty_bucket(TEX_BUCKET_RING_ALL);
    GLOBAL_TEXTURE_CPU_DIRTY_GEN.fetch_add(1, Ordering::Release);
    GLOBAL_TEXTURE_DIRTY_GEN.fetch_add(1, Ordering::Release);
}

/// Read the current direct-bindless texture dirty generation.
#[inline]
#[must_use]
pub(crate) fn global_direct_bindless_dirty_gen() -> u64 {
    GLOBAL_DIRECT_BINDLESS_DIRTY_GEN.load(Ordering::Acquire)
}

/// Number of buckets in [`TEXTURE_BUCKET_DIRTY_GENS`].
pub(crate) const DIRTY_BUCKETS: usize = 2048;

const _: () = assert!(DIRTY_BUCKETS.is_power_of_two() && DIRTY_BUCKETS <= 0xFFFF);

/// [`GLOBAL_TEXTURE_DIRTY_GEN`] split by [`dirty_bucket`], so that whoever holds
/// thousands of textures only has to look at the few that share a bucket with a
/// dirtied one.
static TEXTURE_BUCKET_DIRTY_GENS: [AtomicU64; DIRTY_BUCKETS] =
    [const { AtomicU64::new(1) }; DIRTY_BUCKETS];

/// CPU-only per-bucket dirty generation (bumped by [`bump_texture_dirty_gens`],
/// NEVER by [`bump_texture_gpu_dirty_gens`]) so static sampler-only `db=1`
/// textures in `DirtyTextureFilter` are isolated from RT / copy-linked /
/// storage-write GPU deferred-copy dirty bumps.
static TEXTURE_BUCKET_CPU_DIRTY_GENS: [AtomicU64; DIRTY_BUCKETS] =
    [const { AtomicU64::new(1) }; DIRTY_BUCKETS];

/// GPU-only per-bucket dirty generation (bumped solely by
/// [`bump_texture_gpu_dirty_gens`]).
static TEXTURE_BUCKET_GPU_DIRTY_GENS: [AtomicU64; DIRTY_BUCKETS] =
    [const { AtomicU64::new(1) }; DIRTY_BUCKETS];

/// Monotonic generation bumped the first time any texture transitions from
/// static sampler-only to receiving a GPU deferred copy so `DirtyTextureFilter`
/// promotes it into the mutable bucket partition without missing a sync.
static GLOBAL_GPU_DIRTY_PROMOTE_GEN: AtomicU64 = AtomicU64::new(1);

/// The bucket of all textures that share `sync_flags`: a storage texture, its group
/// and its views.
#[inline]
#[must_use]
pub(crate) fn dirty_bucket(sync_flags: &Arc<AtomicU8>) -> u16 {
    let address = Arc::as_ptr(sync_flags) as usize as u64;
    ((address >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - DIRTY_BUCKETS.trailing_zeros()))
        as u16
}

/// Read the dirty generation of one bucket. It is never zero.
///
/// Has to be read before looking at the `sync_flags` of its textures, so that
/// anything dirtying them later advances it again.
#[inline]
#[must_use]
pub(crate) fn bucket_dirty_gen(bucket: usize) -> u64 {
    TEXTURE_BUCKET_DIRTY_GENS[bucket & (DIRTY_BUCKETS - 1)].load(Ordering::Acquire)
}

/// Read the CPU-write-only dirty generation of one bucket. It is never zero.
#[inline]
#[must_use]
pub(crate) fn bucket_cpu_dirty_gen(bucket: usize) -> u64 {
    TEXTURE_BUCKET_CPU_DIRTY_GENS[bucket & (DIRTY_BUCKETS - 1)].load(Ordering::Acquire)
}

/// Read the GPU-deferred-copy-only dirty generation of one bucket. It is never zero.
#[inline]
#[must_use]
pub(crate) fn bucket_gpu_dirty_gen(bucket: usize) -> u64 {
    TEXTURE_BUCKET_GPU_DIRTY_GENS[bucket & (DIRTY_BUCKETS - 1)].load(Ordering::Acquire)
}

/// Read the global generation bumped whenever a texture first acquires a
/// GPU deferred copy (used by `DirtyTextureFilter` to promote static entries
/// into the mutable bucket partition).
#[inline]
#[must_use]
pub(crate) fn global_gpu_dirty_promote_gen() -> u64 {
    GLOBAL_GPU_DIRTY_PROMOTE_GEN.load(Ordering::Acquire)
}

/// Bump the global dirty generation in tests (maps to bucket 0).
#[cfg(test)]
pub(crate) fn bump_global_texture_dirty_gen() {
    bump_texture_dirty_gens(0, false);
}

/// Bump the dirty generations after setting `SYNC_FLAG_DIRTY` of the textures
/// in `bucket` because of a CPU page write or host-memory invalidation.
///
/// The bucket is bumped whether or not the textures are known to be in a
/// direct-from-pool array, and before the global generations: whoever sees one of
/// those change has to find it.
#[inline]
pub(crate) fn bump_texture_dirty_gens(bucket: u16, in_direct_bindless: bool) {
    let idx = usize::from(bucket) & (DIRTY_BUCKETS - 1);
    TEXTURE_BUCKET_CPU_DIRTY_GENS[idx].fetch_add(1, Ordering::Release);
    TEXTURE_BUCKET_DIRTY_GENS[idx].fetch_add(1, Ordering::Release);
    record_tex_cpu_dirty_bucket(idx as u32);
    GLOBAL_TEXTURE_CPU_DIRTY_GEN.fetch_add(1, Ordering::Release);
    GLOBAL_TEXTURE_DIRTY_GEN.fetch_add(1, Ordering::Release);
    if in_direct_bindless {
        GLOBAL_DIRECT_BINDLESS_DIRTY_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Bump the GPU-side dirty generations after queueing a deferred GPU-to-GPU
/// alias copy (`SYNC_FLAG_DEFERRED_COPIES`) without advancing
/// [`GLOBAL_TEXTURE_CPU_DIRTY_GEN`].
#[inline]
fn bump_texture_gpu_dirty_gens(bucket: u16, in_direct_bindless: bool) {
    let idx = usize::from(bucket) & (DIRTY_BUCKETS - 1);
    TEXTURE_BUCKET_GPU_DIRTY_GENS[idx].fetch_add(1, Ordering::Release);
    TEXTURE_BUCKET_DIRTY_GENS[idx].fetch_add(1, Ordering::Release);
    GLOBAL_TEXTURE_DIRTY_GEN.fetch_add(1, Ordering::Release);
    if in_direct_bindless {
        GLOBAL_DIRECT_BINDLESS_DIRTY_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Read the current direct-bindless store signaling generation.
#[inline]
#[must_use]
pub(crate) fn global_bindless_store_gen() -> u64 {
    GLOBAL_BINDLESS_STORE_GEN.load(Ordering::Acquire)
}

/// What [`Texture::synchronize_full`] spends its time on.
#[derive(Clone, Copy)]
enum UploadStage {
    /// Copying guest memory.
    Read,
    /// Comparing it with the last upload, and uploading only what changed.
    Compare,
    /// Converting all of it for the host.
    Convert,
    /// Passing that to the host.
    Submit,
}

/// Nanoseconds spent in each [`UploadStage`].
static UPLOAD_STAGE_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Measures the stages of an upload, with `RYUJINX_PERF_PROFILE=1`.
struct UploadStageTimer(Option<std::time::Instant>);

impl UploadStageTimer {
    fn start(is_enabled: bool) -> Self {
        Self(is_enabled.then(std::time::Instant::now))
    }

    fn finish_stage(&mut self, stage: UploadStage) {
        if let Some(start) = &mut self.0 {
            let now = std::time::Instant::now();
            let ns = u64::try_from((now - *start).as_nanos()).unwrap_or(0);
            UPLOAD_STAGE_NS[stage as usize].fetch_add(ns, Ordering::Relaxed);
            *start = now;
        }
    }
}

#[derive(Default)]
struct DiagTexUploadStats {
    total_calls: u64,
    total_bytes: u64,
    total_ns: u64,
    by_key: std::collections::HashMap<(u64, i32, i32, i32, i32, bool, Format), (u64, u64, u64)>,
}

#[allow(clippy::too_many_arguments)]
fn record_diag_texture_upload(
    addr: u64,
    width: i32,
    height: i32,
    layers: i32,
    levels: i32,
    linear: bool,
    format: Format,
    bytes: u64,
    ns: u64,
) {
    static STATS: std::sync::OnceLock<Mutex<DiagTexUploadStats>> = std::sync::OnceLock::new();
    let lock = STATS.get_or_init(|| Mutex::new(DiagTexUploadStats::default()));
    let mut s = lock.lock();
    s.total_calls += 1;
    s.total_bytes = s.total_bytes.saturating_add(bytes);
    s.total_ns = s.total_ns.saturating_add(ns);
    let entry = s
        .by_key
        .entry((addr, width, height, layers, levels, linear, format))
        .or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 = entry.1.saturating_add(bytes);
    entry.2 = entry.2.saturating_add(ns);
    if s.total_calls % 500 == 0 || ns > 50_000_000 {
        let mut top: Vec<_> = s.by_key.iter().map(|(&k, &v)| (k, v)).collect();
        top.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.2));
        let top_s: Vec<String> = top
            .into_iter()
            .take(5)
            .map(|((a, w, h, ly, lv, lin, f), (c, b, t))| {
                format!(
                    "{a:#x}({w}x{h}x{ly}m{lv} {} {f:?}):{c}x/{:.1}MiB/{:.1}ms",
                    if lin { "lin" } else { "bl" },
                    b as f64 / (1024.0 * 1024.0),
                    t as f64 / 1e6,
                )
            })
            .collect();
        let [read, compare, convert, submit] =
            [0, 1, 2, 3].map(|i| UPLOAD_STAGE_NS[i].load(Ordering::Relaxed) as f64 / 1e6);
        eprintln!(
            "[diag-tup] calls={} total={:.1}MiB {:.1}ms (read={read:.1} compare={compare:.1} \
             convert={convert:.1} submit={submit:.1} | {}) | top=[{}]",
            s.total_calls,
            s.total_bytes as f64 / (1024.0 * 1024.0),
            s.total_ns as f64 / 1e6,
            partial_upload::tracking_summary(),
            top_s.join(", "),
        );
    }
}

/// Read the current global texture invalidation generation.
#[inline]
#[must_use]
pub(crate) fn global_texture_invalidate_gen() -> u64 {
    #[cfg(not(test))]
    {
        GLOBAL_TEXTURE_INVALIDATE_GEN.load(Ordering::Acquire)
    }
    #[cfg(test)]
    {
        TEST_TEXTURE_INVALIDATE_GEN.get()
    }
}

/// Read the current invalidation generation for the 64-way bucket matching
/// `dirty_bucket`.
#[inline]
#[must_use]
pub(crate) fn bucket_inv_gen(dirty_bucket: u16) -> u64 {
    let idx = usize::from(dirty_bucket) & (INV_BUCKETS - 1);
    #[cfg(not(test))]
    {
        TEXTURE_BUCKET_INV_GENS[idx].load(Ordering::Acquire)
    }
    #[cfg(test)]
    {
        TEST_TEXTURE_BUCKET_INV_GENS.with(|b| b[idx].get())
    }
}

/// Bump both the per-bucket invalidation generation for `dirty_bucket` and the
/// global texture invalidation generation.
#[inline]
pub(crate) fn bump_texture_invalidate_gen_for_bucket(dirty_bucket: u16) {
    let idx = usize::from(dirty_bucket) & (INV_BUCKETS - 1);
    #[cfg(not(test))]
    {
        TEXTURE_BUCKET_INV_GENS[idx].fetch_add(1, Ordering::Release);
        record_tex_inv_bucket(idx as u32);
        GLOBAL_TEXTURE_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
    }
    #[cfg(test)]
    {
        TEST_TEXTURE_BUCKET_INV_GENS.with(|b| b[idx].set(b[idx].get().wrapping_add(1)));
        record_tex_inv_bucket(idx as u32);
        TEST_TEXTURE_INVALIDATE_GEN.set(TEST_TEXTURE_INVALIDATE_GEN.get().wrapping_add(1));
    }
}

/// Bump the global texture invalidation generation and all 64 invalidation
/// buckets (for global pool-cache clears and tests).
#[cfg(test)]
#[inline]
pub(crate) fn bump_global_texture_invalidate_gen() {
    #[cfg(not(test))]
    {
        for bucket in &TEXTURE_BUCKET_INV_GENS {
            bucket.fetch_add(1, Ordering::Release);
        }
        record_tex_inv_bucket(TEX_BUCKET_RING_ALL);
        GLOBAL_TEXTURE_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
    }
    #[cfg(test)]
    {
        TEST_TEXTURE_BUCKET_INV_GENS.with(|buckets| {
            for b in buckets {
                b.set(b.get().wrapping_add(1));
            }
        });
        record_tex_inv_bucket(TEX_BUCKET_RING_ALL);
        TEST_TEXTURE_INVALIDATE_GEN.set(TEST_TEXTURE_INVALIDATE_GEN.get().wrapping_add(1));
    }
}

/// Read the current out-of-band direct-bindless invalidation/disposal generation.
#[inline]
#[must_use]
pub(crate) fn direct_bindless_oob_dispose_gen() -> u64 {
    #[cfg(not(test))]
    {
        DIRECT_BINDLESS_OOB_DISPOSE_GEN.load(Ordering::Acquire)
    }
    #[cfg(test)]
    {
        TEST_DIRECT_BINDLESS_OOB_DISPOSE_GEN.get()
    }
}

/// Bump the out-of-band direct-bindless invalidation/disposal generation.
#[inline]
pub(crate) fn bump_direct_bindless_oob_dispose_gen() {
    #[cfg(not(test))]
    {
        DIRECT_BINDLESS_OOB_DISPOSE_GEN.fetch_add(1, Ordering::Release);
    }
    #[cfg(test)]
    {
        TEST_DIRECT_BINDLESS_OOB_DISPOSE_GEN
            .set(TEST_DIRECT_BINDLESS_OOB_DISPOSE_GEN.get().wrapping_add(1));
    }
}

use parking_lot::{MappedRwLockReadGuard, Mutex, RwLock, RwLockReadGuard};
use ryujinx_common::utilities::bit_utils::{align_up_i32, div_round_up_i32};
use ryujinx_graphics_gal::Texture as _;
use ryujinx_graphics_gal::{
    BufferAccess, BufferHandle, BufferRange, Capabilities, Extents2D, Format, Rectangle, Renderer,
    Target, TextureCreateInfo, TextureHostCaps,
};
use ryujinx_graphics_texture::decoders::{bc6, bc7, bcn, etc2};
use ryujinx_graphics_texture::layout_converter::{
    HOST_STRIDE_ALIGNMENT, convert_block_linear_to_linear_multilevel_from_level,
    convert_block_linear_to_linear_multilevel_with_order, convert_linear_strided_to_linear,
    convert_linear_to_block_linear_multilevel_with_order, convert_linear_to_linear_strided,
};
use ryujinx_graphics_texture::pixel_converter::{
    convert_a1b5g5r5_to_r8g8b8a8, convert_b5g5r5a1_to_r8g8b8a8, convert_b5g6r5_to_r8g8b8a8,
    convert_multilevel, convert_r4g4_to_r4g4b4a4, convert_r4g4b4a4_to_r8g8b8a8,
    convert_r5g5b5_to_r8g8b8a8, convert_r5g6b5_to_r8g8b8a8,
};
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_memory::range::{AddressRange, MemoryRange, MultiRange};
use ryujinx_memory::tracking::{
    RegionHandle, ReprotectBatch, TrackedAccess, current_tracked_access,
};

use crate::gpu_context::GpuContext;
use crate::image::host_data_cache::{self, HostDataKey};
use crate::image::lru_list::NodeId;
use crate::image::partial_upload::{
    self, BlockLayout, ChangedBlocks, DirtyParts, PartialUpdateTracker,
};
use crate::image::read_buffer;
use crate::image::sparse_virtual_texture::SparseChanges;
use crate::image::texture_compatibility;
use crate::image::texture_create_info_factory::get_create_info_with_recompression_and_mip_drop;
use crate::image::texture_group::{
    DirtyTextureHandle, TextureGroup, TextureSyncPlan, can_load_slices,
};
use crate::image::texture_group_handle::{
    FLUSH_BALANCE_INCREMENT, FLUSH_BALANCE_MAX, FLUSH_BALANCE_MIN, FLUSH_BALANCE_THRESHOLD,
    FLUSH_BALANCE_WRITE_COST,
};
use crate::image::{
    FormatInfo, TextureInfo, TextureMatchQuality, TextureScaleMode, TextureSearchFlags,
    TextureViewCompatibility,
};
use crate::memory::{PTE_UNMAPPED, PhysicalMemory, ResourceKind};
use crate::synchronization::HostSyncFlags;
use crate::synchronization::SyncActionHandler;

// -- Constants --

/// Number of memory updates before switching to byte-by-byte comparison.
#[allow(dead_code)]
const BYTE_COMPARISON_SWITCH_THRESHOLD: i32 = 4;

/// Weight added per scaled `SetData` call.
#[allow(dead_code)]
const SCALED_SET_WEIGHT: i32 = 10;

/// Threshold above which texture gets blacklisted from scaling.
#[allow(dead_code)]
const SCALED_SET_THRESHOLD: i32 = 30;

/// Minimum mip levels to enable forced anisotropy.
const MIN_LEVELS_FOR_FORCE_ANISOTROPY: i32 = 5;

/// Largest linear texture that is copied to guest memory ahead of the CPU reading it.
/// Matches the largest readback snapshot that the Vulkan backend accepts.
const MAX_LINEAR_SNAPSHOT_SIZE: u64 = 4 * 1024 * 1024;

/// Syncs that a linear texture may have snapshots in flight for.
const MAX_IN_FLIGHT_LINEAR_SNAPSHOTS: u32 = 8;

/// Number of frames until moving a texture back to VRAM is attempted again after there was
/// no memory for it. Each attempt is an allocation of its full size.
const PROMOTE_RETRY_FRAMES: u64 = 30;

/// Longest time a retired snapshot waits for the GPU thread to protect the memory it
/// goes to. That directly follows creating the sync, so it is about to happen.
const MAX_LINEAR_ARM_WAIT: std::time::Duration = std::time::Duration::from_micros(500);

// -- Linear readback diagnostics (`RYUJINX_DIAG_STATS=1`) --

/// CPU accesses that had to wait for the GPU, and for how long.
static TEX_FLUSH_WAIT_CNT: AtomicU64 = AtomicU64::new(0);
static TEX_FLUSH_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// CPU accesses that found the data in guest memory already.
static TEX_FLUSH_FAST_CNT: AtomicU64 = AtomicU64::new(0);
/// Snapshots queued by [`Texture::snapshot_linear_for_readback`], and what came of them.
static TEX_SNAPSHOT_QUEUED: AtomicU64 = AtomicU64::new(0);
static TEX_SNAPSHOT_RETIRED: AtomicU64 = AtomicU64::new(0);
static TEX_SNAPSHOT_WRITTEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn tex_flush_diag_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Print how CPU accesses to GPU-modified linear textures were served
/// (`RYUJINX_DIAG_STATS=1`).
#[allow(clippy::cast_precision_loss)]
pub fn dump_tex_flush_diag() {
    eprintln!(
        "[diag-tex-flush] wait_sync={}({:.1}ms) fast={} snapshots[queued={} retired={} written={}]",
        TEX_FLUSH_WAIT_CNT.load(Ordering::Relaxed),
        TEX_FLUSH_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6,
        TEX_FLUSH_FAST_CNT.load(Ordering::Relaxed),
        TEX_SNAPSHOT_QUEUED.load(Ordering::Relaxed),
        TEX_SNAPSHOT_RETIRED.load(Ordering::Relaxed),
        TEX_SNAPSHOT_WRITTEN.load(Ordering::Relaxed),
    );
}

/// Count a CPU access for [`dump_tex_flush_diag`], which is called for every 500th.
fn count_tex_flush(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
    let total =
        TEX_FLUSH_WAIT_CNT.load(Ordering::Relaxed) + TEX_FLUSH_FAST_CNT.load(Ordering::Relaxed);
    if total % 500 == 0 {
        dump_tex_flush_diag();
    }
}

/// Source attribution tag for synchronous GPU->CPU texture readbacks
/// (`[diag-tex-getdata]` when `RYUJINX_DIAG_STATS=1`).
#[repr(u8)]
#[derive(Clone, Copy)]
pub(crate) enum FlushSource {
    /// Unattributed flush.
    Other = 0,
    /// Native sparse virtual texture tile sync (`TextureCache::sync_sparse_textures`).
    Sparse = 1,
    /// Full DMA/buffer range overlap flush (`TextureCache::flush_overlapping_range`).
    DmaOverlap = 2,
    /// Partial DMA/buffer range overlap flush (`TextureCache::flush_partially_overlapping_range`).
    DmaPartial = 3,
    /// VRAM pressure eviction (`TextureCache::evict_selected` -> `evict_family`).
    VramEvict = 4,
    /// `AutoDeleteCache` LRU budget eviction (`TextureCache::lift` / `add_to_deletion_cache`).
    AutoDelete = 5,
    /// Incompatible overlap replacement (`TextureCache::find_or_create_texture`).
    Overlap = 6,
}

const FLUSH_SOURCE_COUNT: usize = 7;

thread_local! {
    static FLUSH_SOURCE: Cell<FlushSource> = const { Cell::new(FlushSource::Other) };
}

/// RAII scope tagging the active flush call site for `[diag-tex-getdata]`.
#[must_use]
pub(crate) struct FlushSourceScope {
    prev: FlushSource,
}

impl FlushSourceScope {
    /// Set the active flush source for the current thread until dropped.
    #[inline]
    pub(crate) fn enter(source: FlushSource) -> Self {
        Self {
            prev: FLUSH_SOURCE.replace(source),
        }
    }
}

impl Drop for FlushSourceScope {
    fn drop(&mut self) {
        FLUSH_SOURCE.set(self.prev);
    }
}

// -- Synchronous `get_texture_data_from_gpu` diagnostics (`RYUJINX_DIAG_STATS=1`) --
static TEX_GETDATA_CALLS: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_NS: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_BYTES: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_SCALED: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_LINEAR: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_LINEAR_SKIP: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_LINEAR_REUSE: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_MODSEQ_SKIP: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_NO_HOST: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_ASYNC_EVICT: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_ASYNC_EVICT_SYNC: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_SZ: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_DS: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_TGT: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_CONV: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_INF: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_Q: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_REJ_OTH: AtomicU64 = AtomicU64::new(0);
static TEX_GETDATA_BY_SRC: [AtomicU64; FLUSH_SOURCE_COUNT] =
    [const { AtomicU64::new(0) }; FLUSH_SOURCE_COUNT];
static TEX_GETDATA_NS_BY_SRC: [AtomicU64; FLUSH_SOURCE_COUNT] =
    [const { AtomicU64::new(0) }; FLUSH_SOURCE_COUNT];
static SIG_IMG_FAST_ROOT: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_FAST_VIEW: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_FAST_BUF: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_MOD: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_MOD_VIEW: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_MOD_LINKS: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_SYNC: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_FMT: AtomicU64 = AtomicU64::new(0);
static SIG_IMG_SLOW_OTH: AtomicU64 = AtomicU64::new(0);

/// Print synchronous GPU->CPU texture readback diagnostics (`RYUJINX_DIAG_STATS=1`).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn dump_tex_get_data_diag() {
    let sig_root = SIG_IMG_FAST_ROOT.swap(0, Ordering::Relaxed);
    let sig_view = SIG_IMG_FAST_VIEW.swap(0, Ordering::Relaxed);
    let sig_buf = SIG_IMG_FAST_BUF.swap(0, Ordering::Relaxed);
    let sig_smod = SIG_IMG_SLOW_MOD.swap(0, Ordering::Relaxed);
    let sig_smod_v = SIG_IMG_SLOW_MOD_VIEW.swap(0, Ordering::Relaxed);
    let sig_smod_l = SIG_IMG_SLOW_MOD_LINKS.swap(0, Ordering::Relaxed);
    let sig_ssync = SIG_IMG_SLOW_SYNC.swap(0, Ordering::Relaxed);
    let sig_sfmt = SIG_IMG_SLOW_FMT.swap(0, Ordering::Relaxed);
    let sig_soth = SIG_IMG_SLOW_OTH.swap(0, Ordering::Relaxed);
    if sig_root + sig_view + sig_buf + sig_smod + sig_ssync + sig_sfmt + sig_soth > 0 {
        eprintln!(
            "[diag-sig-img] fast[root={sig_root} view={sig_view} buf={sig_buf}] slow[mod={sig_smod}(v={sig_smod_v} lnk={sig_smod_l}) sync={sig_ssync} fmt={sig_sfmt} oth={sig_soth}]"
        );
    }
    let calls = TEX_GETDATA_CALLS.load(Ordering::Relaxed);
    let lin_skip = TEX_GETDATA_LINEAR_SKIP.load(Ordering::Relaxed);
    let lin_reuse = TEX_GETDATA_LINEAR_REUSE.load(Ordering::Relaxed);
    let modseq_skip = TEX_GETDATA_MODSEQ_SKIP.load(Ordering::Relaxed);
    let no_host = TEX_GETDATA_NO_HOST.load(Ordering::Relaxed);
    let async_ev = TEX_GETDATA_ASYNC_EVICT.load(Ordering::Relaxed);
    let async_ev_sync = TEX_GETDATA_ASYNC_EVICT_SYNC.load(Ordering::Relaxed);
    if calls + lin_skip + lin_reuse + modseq_skip + no_host + async_ev == 0 {
        return;
    }
    eprintln!(
        "[diag-tex-getdata] calls={calls}({:.1}ms, {:.1}MiB) scaled={} linear={} src[other={}({:.1}ms) sparse={}({:.1}ms) dma_ov={}({:.1}ms) dma_part={}({:.1}ms) vram_ev={}({:.1}ms) auto_del={}({:.1}ms) overlap={}({:.1}ms)] saved[lin_skip={lin_skip} lin_reuse={lin_reuse} modseq_skip={modseq_skip} no_host={no_host} async_ev={async_ev}(sync_ret={async_ev_sync})] rej[sz={} ds={} tgt={} conv={} inf={} q={} oth={}]",
        TEX_GETDATA_NS.load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BYTES.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        TEX_GETDATA_SCALED.load(Ordering::Relaxed),
        TEX_GETDATA_LINEAR.load(Ordering::Relaxed),
        TEX_GETDATA_BY_SRC[0].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[0].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[1].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[1].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[2].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[2].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[3].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[3].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[4].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[4].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[5].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[5].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_BY_SRC[6].load(Ordering::Relaxed),
        TEX_GETDATA_NS_BY_SRC[6].load(Ordering::Relaxed) as f64 / 1e6,
        TEX_GETDATA_REJ_SZ.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_DS.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_TGT.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_CONV.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_INF.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_Q.load(Ordering::Relaxed),
        TEX_GETDATA_REJ_OTH.load(Ordering::Relaxed),
    );
}

// -- Async eviction readback pipeline (`AutoDelete` / `VramEvict`) --
//
// Evicting a GPU-modified render target or storage image previously stalled
// `GPU.MainThread` synchronously on `host_texture.get_data()` (1-3 ms/evict).
// When eligible, we instead record GPU `copy_to_buffer` into a pooled host-RAM
// staging buffer (`HOST_MEMORY | STREAM`, zero VRAM) -> 1..=4 readback ring
// snapshots (`<= 4 MiB` each, up to `16 MiB` total) and keep `RegionHandle`
// read/write protection over the evicted guest range until the background
// snapshot callback(s) swizzle and write the pixels into `PhysicalMemory`.
// Any earlier CPU access or overlapping texture/DMA/sparse request forces
// synchronous retirement via `wait_sync` before proceeding.

/// Matches Vulkan's `READBACK_MAX_SNAPSHOT_BYTES` (4 MiB per readback chunk).
const READBACK_CHUNK_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Largest texture payload offloaded asynchronously (up to 4 x 4 MiB chunks).
const MAX_ASYNC_EVICTION_BYTES: usize = 16 * 1024 * 1024;
/// Bound total staging + readback ring memory held by in-flight async evictions.
/// Staging buffers live in host RAM (`HOST_MEMORY | STREAM`), while evicted
/// `VkImage`s stay in VRAM until their GPU copy retires — keeping this capped at
/// 32 MiB prevents small-VRAM (4 GiB) GPUs from tripping `Severe` pressure.
pub(crate) const MAX_ASYNC_EVICTION_IN_FLIGHT_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const MAX_ASYNC_EVICTION_IN_FLIGHT_COUNT: usize = 32;
/// Bound per-context reusable host staging buffer pool (prevents `host_buffer` churn).
const MAX_POOLED_EVICT_BUFFERS_PER_CTX: usize = 4;
const MAX_POOLED_EVICT_BYTES_PER_CTX: usize = 8 * 1024 * 1024;
const MAX_POOLED_EVICT_SINGLE_BYTES: usize = 4 * 1024 * 1024;

/// Total host-payload bytes across currently in-flight async eviction readbacks
/// whose evicted host `VkImage`s are still awaiting GPU copy retirement.
#[inline]
pub(crate) fn async_evict_in_flight_bytes() -> u64 {
    ASYNC_EVICT_IN_FLIGHT_BYTES.load(Ordering::Relaxed) as u64
}

/// Number of currently in-flight async eviction readbacks awaiting GPU copy
/// retirement.
#[inline]
pub(crate) fn async_evict_in_flight_count() -> usize {
    ASYNC_EVICT_IN_FLIGHT_COUNT.load(Ordering::Relaxed)
}

const EVICT_SYNC_PENDING: u8 = 0;
const EVICT_SYNC_SUBMITTED: u8 = 1;
const EVICT_SYNC_ABORTED: u8 = 2;
/// Like [`EVICT_SYNC_PENDING`], but the snapshot failed already. Whoever submits the sync
/// has to read the data synchronously.
const EVICT_SYNC_PENDING_FAILED: u8 = 3;

type SyncEvictionReader =
    Arc<dyn Fn(u64, BufferHandle, usize, &AtomicBool) -> Vec<u8> + Send + Sync>;

static LAST_EVICT_READER_CTX_ID: AtomicUsize = AtomicUsize::new(0);
static ASYNC_EVICT_IN_FLIGHT_COUNT: AtomicUsize = AtomicUsize::new(0);
static ASYNC_EVICT_IN_FLIGHT_BYTES: AtomicUsize = AtomicUsize::new(0);
static RETIRED_EVICTION_BUF_COUNT: AtomicUsize = AtomicUsize::new(0);

fn async_evict_readers() -> &'static RwLock<HashMap<usize, SyncEvictionReader>> {
    static MAP: OnceLock<RwLock<HashMap<usize, SyncEvictionReader>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::new()))
}

fn pending_async_evictions() -> &'static Mutex<Vec<Arc<PendingAsyncEviction>>> {
    static LIST: OnceLock<Mutex<Vec<Arc<PendingAsyncEviction>>>> = OnceLock::new();
    LIST.get_or_init(|| Mutex::new(Vec::new()))
}

fn retired_eviction_buffers() -> &'static Mutex<Vec<(usize, BufferHandle, usize)>> {
    static LIST: OnceLock<Mutex<Vec<(usize, BufferHandle, usize)>>> = OnceLock::new();
    LIST.get_or_init(|| Mutex::new(Vec::new()))
}

fn eviction_staging_pool() -> &'static Mutex<Vec<(usize, BufferHandle, usize)>> {
    static POOL: OnceLock<Mutex<Vec<(usize, BufferHandle, usize)>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn acquire_eviction_staging_buffer<R: Renderer>(
    context: &Arc<GpuContext<R>>,
    ctx_id: usize,
    needed: usize,
) -> (BufferHandle, usize) {
    let max_cap = needed.saturating_mul(2).max(256 * 1024);
    {
        let mut pool = eviction_staging_pool().lock();
        let mut best: Option<(usize, usize)> = None;
        for (idx, &(entry_ctx, _, cap)) in pool.iter().enumerate() {
            if entry_ctx == ctx_id
                && cap >= needed
                && cap <= max_cap
                && best.is_none_or(|(_, best_cap)| cap < best_cap)
            {
                best = Some((idx, cap));
            }
        }
        if let Some((idx, cap)) = best {
            let (_, buf, _) = pool.swap_remove(idx);
            return (buf, cap);
        }
    }
    let alloc_cap = needed
        .max(4096)
        .next_power_of_two()
        .min(MAX_ASYNC_EVICTION_BYTES);
    let buf = context.renderer().create_buffer(
        alloc_cap as i32,
        BufferAccess::HOST_MEMORY | BufferAccess::STREAM,
    );
    (buf, alloc_cap)
}

/// Register the type-erased `wait_sync + get_buffer_data_synced` reader for
/// `context` so eviction readbacks triggered from non-`'static` generic paths
/// (`AutoDeleteCache`) can still retire synchronously from any thread on fault.
#[inline]
pub(crate) fn ensure_async_eviction_sync_reader<R: Renderer + 'static>(
    context: &Arc<GpuContext<R>>,
) {
    let ctx_id = Arc::as_ptr(context) as usize;
    if LAST_EVICT_READER_CTX_ID.load(Ordering::Relaxed) == ctx_id {
        return;
    }
    ensure_async_eviction_sync_reader_slow(context, ctx_id);
}

#[cold]
#[inline(never)]
fn ensure_async_eviction_sync_reader_slow<R: Renderer + 'static>(
    context: &Arc<GpuContext<R>>,
    ctx_id: usize,
) {
    if async_evict_readers().read().contains_key(&ctx_id) {
        LAST_EVICT_READER_CTX_ID.store(ctx_id, Ordering::Relaxed);
        return;
    }
    let weak = Arc::downgrade(context);
    let reader: SyncEvictionReader = Arc::new(move |sync, buf, size, written| {
        let Some(ctx) = weak.upgrade() else {
            return Vec::new();
        };
        ctx.renderer().wait_sync(sync);
        if written.load(Ordering::Acquire) {
            return Vec::new();
        }
        ctx.renderer().get_buffer_data_synced(buf, 0, size as i32)
    });
    async_evict_readers().write().insert(ctx_id, reader);
    LAST_EVICT_READER_CTX_ID.store(ctx_id, Ordering::Relaxed);
}

fn lookup_async_eviction_sync_reader(ctx_id: usize) -> Option<SyncEvictionReader> {
    async_evict_readers().read().get(&ctx_id).map(Arc::clone)
}

/// Physical addresses, as sorted ranges that neither overlap nor touch each other.
#[derive(Clone, Default)]
pub(super) struct AddressRanges(Vec<(u64, u64)>);

impl AddressRanges {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn add(&mut self, mut start: u64, mut end: u64) {
        let first = self.0.partition_point(|&(_, other_end)| other_end < start);
        let last = self
            .0
            .partition_point(|&(other_start, _)| other_start <= end);
        if first < last {
            start = start.min(self.0[first].0);
            end = end.max(self.0[last - 1].1);
        }
        self.0.splice(first..last, [(start, end)]);
    }

    /// Adds what is in both `range` and `other`.
    pub(super) fn add_overlap(&mut self, range: &MultiRange, other: &MultiRange) {
        for sub in mapped_ranges(range) {
            for other_sub in mapped_ranges(other) {
                let start = sub.address().max(other_sub.address());
                let end = sub.end_address().min(other_sub.end_address());
                if start < end {
                    self.add(start, end);
                }
            }
        }
    }

    pub(super) fn total_size(&self) -> u64 {
        self.0.iter().map(|&(start, end)| end - start).sum()
    }

    /// Whether all of `range` that is mapped is in here.
    pub(super) fn cover(&self, range: &MultiRange) -> bool {
        mapped_ranges(range).all(|sub| {
            let next = self.0.partition_point(|&(_, end)| end <= sub.address());
            self.0
                .get(next)
                .is_some_and(|&(start, end)| start <= sub.address() && end >= sub.end_address())
        })
    }

    /// Calls `f` with each part of `start..end` that is not in here.
    fn for_each_outside(&self, mut start: u64, end: u64, mut f: impl FnMut(u64, u64)) {
        for &(other_start, other_end) in &self.0 {
            if other_start >= end {
                break;
            }
            if other_start > start {
                f(start, other_start);
            }
            start = start.max(other_end);
        }
        if start < end {
            f(start, end);
        }
    }
}

fn mapped_ranges(range: &MultiRange) -> impl Iterator<Item = &MemoryRange> {
    range
        .ranges()
        .iter()
        .filter(|sub| sub.address() != PTE_UNMAPPED && sub.size() > 0)
}

/// Whether the guest memory of a texture has bytes that belong to no texel, like the rest
/// of the GOBs that the edges of a mip level are in, or what layers are aligned with.
/// Converting host data leaves these alone, so they have to be there already before it is
/// written back.
fn has_guest_padding(info: &TextureInfo, size_info: &SizeInfo) -> bool {
    if info.target == Target::TextureBuffer {
        return false;
    }
    let fmt = info.format_info;
    let blocks = |size: i32, level: i32, block_size: u8| {
        let size = (size >> level).max(1);
        u64::from(div_round_up_i32(size, i32::from(block_size).max(1)).unsigned_abs())
    };
    let texel_bytes: u64 = (0..info.levels.max(1))
        .map(|level| {
            let slices = if info.target == Target::Texture3D {
                (info.get_depth() >> level).max(1)
            } else {
                info.get_layers().max(1)
            };
            blocks(info.width, level, fmt.block_width)
                * blocks(info.height, level, fmt.block_height)
                * u64::from(slices.unsigned_abs())
                * u64::from(fmt.bytes_per_pixel)
        })
        .sum();
    texel_bytes < size_info.total_size_u64
}

struct ChunkAssembly {
    buf: Vec<u8>,
    failed: bool,
}

struct PendingAsyncEviction {
    pm_id: usize,
    ctx_id: usize,
    range: MultiRange,
    info: TextureInfo,
    size_info: SizeInfo,
    physical_memory: Arc<PhysicalMemory>,
    /// What not to write to, because it has the data of newer textures.
    overwritten: AddressRanges,
    sync: u64,
    staging_buf: BufferHandle,
    staging_size: usize,
    staging_cap: usize,
    handles: Vec<RegionHandle>,
    written: AtomicBool,
    write_lock: Mutex<()>,
    accounting_released: AtomicBool,
    snapshot_queued: AtomicBool,
    sync_state: AtomicU8,
    chunk_assembly: Option<Mutex<ChunkAssembly>>,
    chunks_remaining: AtomicUsize,
    sync_reader: SyncEvictionReader,
}

impl Drop for PendingAsyncEviction {
    fn drop(&mut self) {
        // Only queue `staging_buf` for reclamation once ALL `Arc<PendingAsyncEviction>`
        // owners (Vulkan's snapshot callback(s) AND any concurrent `retire_sync`
        // caller) have dropped, guaranteeing `get_buffer_data_synced` never races
        // with buffer reuse or `delete_buffer`.
        if self.snapshot_queued.load(Ordering::Acquire) {
            retired_eviction_buffers().lock().push((
                self.ctx_id,
                self.staging_buf,
                self.staging_cap,
            ));
            RETIRED_EVICTION_BUF_COUNT.fetch_add(1, Ordering::Release);
        }
        // Backends may drop the callback without calling it.
        self.release_accounting_once();
    }
}

impl PendingAsyncEviction {
    fn swizzle_host_to_guest(&self, host_data: &[u8]) -> Vec<u8> {
        let info = &self.info;
        let mut output = if has_guest_padding(info, &self.size_info) {
            self.physical_memory.get_span_multi(&self.range, false)
        } else {
            vec![0u8; self.range.total_size() as usize]
        };
        if host_data.is_empty() || info.target == Target::TextureBuffer {
            return output;
        }
        let fmt = info.format_info;
        let block_width = i32::from(fmt.block_width);
        let block_height = i32::from(fmt.block_height);
        let bytes_per_pixel = i32::from(fmt.bytes_per_pixel);
        if info.is_linear {
            convert_linear_to_linear_strided(
                &mut output,
                info.width,
                info.height,
                block_width,
                block_height,
                info.stride,
                bytes_per_pixel,
                host_data,
            );
        } else {
            let width = info.width.max(1);
            let height = info.height.max(1);
            let depth = info.get_depth().max(1);
            let layers = info.get_layers();
            let levels = info.levels;
            convert_linear_to_block_linear_multilevel_with_order(
                &mut output,
                width,
                height,
                depth,
                depth,
                levels,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                host_data,
                info.ampere_gob,
            );
        }
        output
    }

    fn write_guest_span(&self, guest: &[u8], clip_start: u64, clip_end: u64) {
        if clip_start >= clip_end {
            return;
        }
        for region in self.size_info.all_regions() {
            let Ok(start) = usize::try_from(region.offset) else {
                continue;
            };
            let Ok(size) = usize::try_from(region.size) else {
                continue;
            };
            let end = start.saturating_add(size).min(guest.len());
            if start >= end {
                continue;
            }
            let sub_range = self.range.slice(start as u64, (end - start) as u64);
            let region_bytes = &guest[start..end];
            let mut offset = 0u64;
            for i in 0..sub_range.count() {
                let sub = sub_range.get_sub_range(i);
                if sub.address() != PTE_UNMAPPED {
                    let first = clip_start.max(sub.address());
                    let last = clip_end.min(sub.end_address());
                    self.overwritten
                        .for_each_outside(first, last, |first, last| {
                            let from = (offset + (first - sub.address())) as usize;
                            let len = (last - first) as usize;
                            self.physical_memory
                                .write_untracked(first, &region_bytes[from..from + len]);
                        });
                }
                offset += sub.size();
            }
        }
    }

    fn release_accounting_once(&self) {
        if !self.accounting_released.swap(true, Ordering::AcqRel) {
            ASYNC_EVICT_IN_FLIGHT_COUNT.fetch_sub(1, Ordering::AcqRel);
            ASYNC_EVICT_IN_FLIGHT_BYTES.fetch_sub(self.staging_size, Ordering::AcqRel);
        }
    }

    fn remove_from_pending_list(&self) {
        let mut list = pending_async_evictions().lock();
        list.retain(|item| !std::ptr::eq(Arc::as_ptr(item), std::ptr::from_ref(self)));
    }

    /// Synchronously waits for the GPU copy and reads staging bytes on the
    /// calling thread, returning `None` if already retired or aborted.
    fn read_host_data_for_retire_sync(
        &self,
        reader_override: Option<&dyn Fn(u64, BufferHandle, usize, &AtomicBool) -> Vec<u8>>,
    ) -> Option<Vec<u8>> {
        let mut sync_state = self.sync_state.load(Ordering::Acquire);
        while matches!(sync_state, EVICT_SYNC_PENDING | EVICT_SYNC_PENDING_FAILED) {
            std::thread::yield_now();
            sync_state = self.sync_state.load(Ordering::Acquire);
        }
        if sync_state == EVICT_SYNC_ABORTED {
            return None;
        }
        if self.written.load(Ordering::Acquire) {
            // Ensure any in-progress memcpy in `retire_from_snapshot` has finished.
            let _guard = self.write_lock.lock();
            return None;
        }
        let host_data = if let Some(reader) = reader_override {
            reader(
                self.sync,
                self.staging_buf,
                self.staging_size,
                &self.written,
            )
        } else {
            (self.sync_reader)(
                self.sync,
                self.staging_buf,
                self.staging_size,
                &self.written,
            )
        };
        if self.written.load(Ordering::Acquire) {
            let _guard = self.write_lock.lock();
            return None;
        }
        Some(host_data)
    }

    /// Commits pre-swizzled `guest` bytes and clears tracking pre-actions
    /// without touching `pending_async_evictions` (caller removes individually
    /// or in one batch lock).
    fn finish_retire_sync_with_guest(&self, guest: &[u8]) {
        {
            let _guard = self.write_lock.lock();
            if !self.written.load(Ordering::Acquire) {
                if !guest.is_empty() {
                    self.write_guest_span(guest, 0, u64::MAX);
                }
                self.written.store(true, Ordering::Release);
            }
        }
        {
            let mut batch = ReprotectBatch::new();
            for h in &self.handles {
                let _ = h.clear_pre_action_if_idle_batched(&|| true, &mut batch);
            }
        }
        if tex_flush_diag_enabled() {
            TEX_GETDATA_ASYNC_EVICT_SYNC.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Synchronously wait for the GPU copy and write guest memory (deadlock-free:
    /// never holds `write_lock` across `wait_sync`).
    fn retire_sync(
        &self,
        reader_override: Option<&dyn Fn(u64, BufferHandle, usize, &AtomicBool) -> Vec<u8>>,
    ) {
        let Some(host_data) = self.read_host_data_for_retire_sync(reader_override) else {
            return;
        };
        let guest = if host_data.is_empty() {
            Vec::new()
        } else {
            self.swizzle_host_to_guest(&host_data)
        };
        self.finish_retire_sync_with_guest(&guest);
        self.remove_from_pending_list();
    }

    /// Multi-chunk background callback for textures > 4 MiB: copies one chunk
    /// into `chunk_assembly` and retires the full payload once all chunks arrive.
    fn retire_chunk(&self, offset: usize, len: usize, data: &[u8]) {
        if let Some(asm_lock) = &self.chunk_assembly {
            if !self.written.load(Ordering::Acquire) {
                let mut asm = asm_lock.lock();
                if !asm.failed {
                    let end = offset.saturating_add(len);
                    if data.len() < len || end > asm.buf.len() {
                        asm.failed = true;
                    } else {
                        asm.buf[offset..end].copy_from_slice(&data[..len]);
                    }
                }
            }
            if self.chunks_remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let assembled = {
                    let mut asm = asm_lock.lock();
                    if asm.failed || self.written.load(Ordering::Acquire) {
                        asm.buf = Vec::new();
                        Vec::new()
                    } else {
                        std::mem::take(&mut asm.buf)
                    }
                };
                self.retire_from_snapshot(&assembled);
            }
        }
    }

    /// Reads the staging bytes synchronously because their snapshot failed.
    ///
    /// Returns `None` if the sync to wait for is not submitted yet. This may be the thread
    /// that is going to, which retires the eviction right after.
    fn read_after_failed_snapshot(&self) -> Option<Vec<u8>> {
        if self
            .sync_state
            .compare_exchange(
                EVICT_SYNC_PENDING,
                EVICT_SYNC_PENDING_FAILED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return None;
        }
        let address = self.range.get_sub_range(0).address();
        tracing::warn!(
            "Readback of the evicted texture at {address:#x} failed, reading it synchronously."
        );
        let host_data = self
            .read_host_data_for_retire_sync(None)
            .unwrap_or_default();
        if host_data.is_empty() && !self.written.load(Ordering::Acquire) {
            tracing::error!("The data of the evicted texture at {address:#x} is lost.");
        }
        Some(host_data)
    }

    /// Background callback fired once Vulkan's readback ring snapshot retires. `data` is
    /// empty if that failed.
    fn retire_from_snapshot(&self, data: &[u8]) {
        let fallback;
        let data = if data.is_empty() && !self.written.load(Ordering::Acquire) {
            let Some(host_data) = self.read_after_failed_snapshot() else {
                return;
            };
            fallback = host_data;
            &fallback[..]
        } else {
            data
        };
        if self.written.load(Ordering::Acquire) || data.is_empty() {
            {
                let _guard = self.write_lock.lock();
                self.written.store(true, Ordering::Release);
            }
            {
                let mut batch = ReprotectBatch::new();
                for h in &self.handles {
                    let _ = h.clear_pre_action_if_idle_batched(&|| true, &mut batch);
                }
            }
        } else {
            let guest = self.swizzle_host_to_guest(data);
            let _guard = self.write_lock.lock();
            if !self.written.load(Ordering::Acquire) {
                {
                    let mut batch = ReprotectBatch::new();
                    for h in &self.handles {
                        let wrote_in_cb = Cell::new(false);
                        let cleared = h.clear_pre_action_if_idle_batched(
                            &|| {
                                if !h.dirty() && !h.unmapped() {
                                    self.write_guest_span(
                                        &guest,
                                        h.real_address(),
                                        h.real_end_address(),
                                    );
                                }
                                wrote_in_cb.set(true);
                                true
                            },
                            &mut batch,
                        );
                        if !cleared && !wrote_in_cb.get() && !h.dirty() && !h.unmapped() {
                            self.write_guest_span(&guest, h.real_address(), h.real_end_address());
                        }
                    }
                }
                self.written.store(true, Ordering::Release);
            }
        }
        self.remove_from_pending_list();
        self.release_accounting_once();
    }
}

/// Reclaim any staging buffers whose async eviction snapshots have already
/// retired, pooling up to [`MAX_POOLED_EVICT_BUFFERS_PER_CTX`] buffers (<= 8 MiB)
/// for reuse and deleting any excess immediately (1-atomic-load fast path when
/// empty). Must be called on the GPU thread.
#[inline]
pub(crate) fn drain_retired_eviction_buffers<R: Renderer>(context: &Arc<GpuContext<R>>) {
    if RETIRED_EVICTION_BUF_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let ctx_id = Arc::as_ptr(context) as usize;
    let mut retired = Vec::new();
    {
        let mut list = retired_eviction_buffers().lock();
        let mut i = 0;
        while i < list.len() {
            if list[i].0 == ctx_id {
                let (_, buf, cap) = list.swap_remove(i);
                retired.push((buf, cap));
            } else {
                i += 1;
            }
        }
        if !retired.is_empty() {
            RETIRED_EVICTION_BUF_COUNT.fetch_sub(retired.len(), Ordering::AcqRel);
        }
    }
    if retired.is_empty() {
        return;
    }
    let mut to_delete = Vec::new();
    {
        let mut pool = eviction_staging_pool().lock();
        let mut pooled_cnt = 0usize;
        let mut pooled_bytes = 0usize;
        for &(entry_ctx, _, cap) in pool.iter() {
            if entry_ctx == ctx_id {
                pooled_cnt += 1;
                pooled_bytes = pooled_bytes.saturating_add(cap);
            }
        }
        for (buf, cap) in retired {
            if cap <= MAX_POOLED_EVICT_SINGLE_BYTES
                && pooled_cnt < MAX_POOLED_EVICT_BUFFERS_PER_CTX
                && pooled_bytes.saturating_add(cap) <= MAX_POOLED_EVICT_BYTES_PER_CTX
            {
                pool.push((ctx_id, buf, cap));
                pooled_cnt += 1;
                pooled_bytes = pooled_bytes.saturating_add(cap);
            } else {
                to_delete.push(buf);
            }
        }
    }
    let renderer = context.renderer();
    for buf in to_delete {
        renderer.delete_buffer(buf);
    }
}

/// Synchronously flush any in-flight async evictions overlapping `range`
/// before creating/uploading a new texture or reading guest RAM.
#[inline]
pub(crate) fn flush_pending_async_evictions_overlapping<R: Renderer>(
    physical_memory: &Arc<PhysicalMemory>,
    context: &Arc<GpuContext<R>>,
    range: &MultiRange,
) {
    if ASYNC_EVICT_IN_FLIGHT_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let pm_id = Arc::as_ptr(physical_memory) as usize;
    let matches: Vec<Arc<PendingAsyncEviction>> = {
        let list = pending_async_evictions().lock();
        list.iter()
            .filter(|ev| ev.pm_id == pm_id && ev.range.overlaps_with(range))
            .cloned()
            .collect()
    };
    if matches.is_empty() {
        return;
    }
    let reader = |sync: u64, buf: BufferHandle, size: usize, written: &AtomicBool| -> Vec<u8> {
        context.renderer().wait_sync(sync);
        if written.load(Ordering::Acquire) {
            return Vec::new();
        }
        context
            .renderer()
            .get_buffer_data_synced(buf, 0, size as i32)
    };
    if matches.len() == 1 {
        matches[0].retire_sync(Some(&reader));
        return;
    }
    // Read all staging payloads on the GPU thread first, then parallelize CPU
    // block-linear re-swizzling across `SparseTilePool` before committing guest
    // writes in deterministic original order (avoiding overlap write races).
    let mut work: Vec<(Arc<PendingAsyncEviction>, Vec<u8>)> = Vec::with_capacity(matches.len());
    for ev in matches {
        if let Some(host_data) = ev.read_host_data_for_retire_sync(Some(&reader)) {
            work.push((ev, host_data));
        }
    }
    if work.is_empty() {
        return;
    }
    if work.len() == 1 {
        let (ev, host_data) = work.pop().expect("work has 1 entry");
        let guest = if host_data.is_empty() {
            Vec::new()
        } else {
            ev.swizzle_host_to_guest(&host_data)
        };
        ev.finish_retire_sync_with_guest(&guest);
        ev.remove_from_pending_list();
        return;
    }
    let mut guests: Vec<Vec<u8>> = vec![Vec::new(); work.len()];
    #[derive(Clone, Copy)]
    struct SendGuestPtr(*mut Vec<u8>);
    // SAFETY: Each index `idx` in `0..work.len()` is claimed at most once by
    // `parallel_for_sparse_pool`, so workers write to strictly disjoint slots.
    unsafe impl Send for SendGuestPtr {}
    unsafe impl Sync for SendGuestPtr {}
    let out_ptr = SendGuestPtr(guests.as_mut_ptr());
    super::sparse_virtual_texture::parallel_for_sparse_pool(work.len(), &|idx| {
        let (ref ev, ref host_data) = work[idx];
        if !host_data.is_empty() && !ev.written.load(Ordering::Acquire) {
            let swizzled = ev.swizzle_host_to_guest(host_data);
            let ptr = out_ptr;
            // SAFETY: `idx < guests.len()` and is unique to this worker invocation.
            unsafe {
                *ptr.0.add(idx) = swizzled;
            }
        }
    });
    for ((ev, _), guest) in work.iter().zip(&guests) {
        ev.finish_retire_sync_with_guest(guest);
    }
    let mut list = pending_async_evictions().lock();
    list.retain(|item| {
        !work
            .iter()
            .any(|(ev, _)| std::ptr::eq(Arc::as_ptr(item), Arc::as_ptr(ev)))
    });
}

/// Synchronously flush any in-flight async evictions overlapping `[pa, pa + size)`.
#[inline]
pub(crate) fn flush_pending_async_evictions_for_range<R: Renderer>(
    physical_memory: &Arc<PhysicalMemory>,
    context: &Arc<GpuContext<R>>,
    pa: u64,
    size: u64,
) {
    if size == 0 || ASYNC_EVICT_IN_FLIGHT_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    flush_pending_async_evictions_overlapping(
        physical_memory,
        context,
        &MultiRange::single(pa, size),
    );
}

/// Cancel pending async evictions and clean up staging buffers / sync readers
/// for `(physical_memory, context)` on session teardown.
pub(crate) fn cancel_pending_async_evictions<R: Renderer>(
    physical_memory: &Arc<PhysicalMemory>,
    context: &Arc<GpuContext<R>>,
) {
    let pm_id = Arc::as_ptr(physical_memory) as usize;
    let ctx_id = Arc::as_ptr(context) as usize;
    async_evict_readers().write().remove(&ctx_id);
    if LAST_EVICT_READER_CTX_ID.load(Ordering::Relaxed) == ctx_id {
        LAST_EVICT_READER_CTX_ID.store(0, Ordering::Relaxed);
    }
    let canceled: Vec<Arc<PendingAsyncEviction>> = {
        let mut list = pending_async_evictions().lock();
        let mut out = Vec::new();
        let mut i = 0;
        while i < list.len() {
            if list[i].pm_id == pm_id || list[i].ctx_id == ctx_id {
                out.push(list.swap_remove(i));
            } else {
                i += 1;
            }
        }
        out
    };
    for ev in canceled {
        {
            let _guard = ev.write_lock.lock();
            ev.written.store(true, Ordering::Release);
        }
        {
            let mut batch = ReprotectBatch::new();
            for h in &ev.handles {
                let _ = h.clear_pre_action_if_idle_batched(&|| true, &mut batch);
            }
        }
        ev.release_accounting_once();
    }
    drain_retired_eviction_buffers(context);
    let mut pooled_delete = Vec::new();
    {
        let mut pool = eviction_staging_pool().lock();
        let mut i = 0;
        while i < pool.len() {
            if pool[i].0 == ctx_id {
                pooled_delete.push(pool.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
    }
    let renderer = context.renderer();
    for buf in pooled_delete {
        renderer.delete_buffer(buf);
    }
}

#[inline]
const fn encode_scale_mode(mode: TextureScaleMode) -> u8 {
    match mode {
        TextureScaleMode::Eligible => 0,
        TextureScaleMode::Scaled => 1,
        TextureScaleMode::Blacklisted => 2,
        TextureScaleMode::Undesired => 3,
    }
}

#[inline]
const fn decode_scale_mode(raw: u8) -> TextureScaleMode {
    match raw {
        1 => TextureScaleMode::Scaled,
        2 => TextureScaleMode::Blacklisted,
        3 => TextureScaleMode::Undesired,
        _ => TextureScaleMode::Eligible,
    }
}

/// Whether `info` describes a 2D color render target eligible as an HMMA
/// upscaler source candidate (`TextureManager::set_render_target_color`).
#[inline]
const fn is_hmma_color_candidate_info(info: &TextureInfo) -> bool {
    matches!(info.target, Target::Texture2D)
        && !info.format_info.is_compressed()
        && matches!(
            info.format_info.format,
            Format::R8G8B8A8Unorm
                | Format::R8G8B8A8Srgb
                | Format::B8G8R8A8Unorm
                | Format::B8G8R8A8Srgb
                | Format::R16G16B16A16Float
                | Format::R16G16B16A16Unorm
                | Format::R10G10B10A2Unorm
                | Format::R11G11B10Float
                | Format::R32G32B32A32Float
        )
        && info.width >= 480
        && info.height >= 270
}

// -- Host-incompatible format conversion --

/// Parameters describing a deswizzled mip level for host-format conversion.
///
/// All dimensions are for the single mip `level` already selected by
/// [`Texture::convert_to_host_compatible_format`]; `slice_depth` is the depth of
/// the region being converted (1 for a single slice).
struct HostFormatConversion {
    format: Format,
    target: Target,
    block_width: i32,
    block_height: i32,
    width: i32,
    height: i32,
    slice_depth: i32,
    levels: i32,
    layers: i32,
}

/// Decodes/converts deswizzled `linear` texel data whose `format` the host GPU
/// cannot sample natively, into the uncompressed format that
/// [`texture_compatibility::to_host_compatible_format`] selects for the host
/// texture. Formats the host supports pass through unchanged.
///
/// Faithful port of the format-conversion tail of C#
/// `Texture.ConvertToHostCompatibleFormat`: ASTC / ETC2 / `BCn` are CPU-decoded,
/// and the narrow packed formats (R4G4, R5G6B5, …) are expanded via the pixel
/// converters. Branch order and conditions mirror the C# `else if` chain (the
/// format sets are disjoint, so each branch's early return is equivalent).
/// Returns `true` if `convert_host_incompatible_format` must transform `format`
/// on the CPU before handing bytes to the host backend.
#[inline]
pub(crate) fn needs_host_tile_conversion(
    format: Format,
    target: Target,
    caps: &Capabilities,
) -> bool {
    needs_host_format_conversion(format, target, caps)
}

pub(crate) fn convert_host_tile_if_needed(
    linear: Vec<u8>,
    info: &TextureInfo,
    width: i32,
    height: i32,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> Vec<u8> {
    convert_host_incompatible_format(
        linear,
        &HostFormatConversion {
            format: info.format_info.format,
            target: info.target,
            block_width: i32::from(info.format_info.block_width),
            block_height: i32::from(info.format_info.block_height),
            width,
            height,
            slice_depth: 1,
            levels: 1,
            layers: 1,
        },
        caps,
        enable_texture_recompression,
    )
}

#[inline]
fn needs_host_format_conversion(format: Format, target: Target, caps: &Capabilities) -> bool {
    if !caps.supports_astc_compression && format.is_astc() {
        return true;
    }
    if !caps.supports_etc2_compression && format.is_etc2() {
        return true;
    }
    if !texture_compatibility::host_supports_bc_format(format, target, caps) {
        return true;
    }
    if !caps.supports_r4g4_format && format == Format::R4G4Unorm {
        return true;
    }
    if format == Format::R4G4B4A4Unorm && !caps.supports_r4g4b4a4_format {
        return true;
    }
    if format != Format::R4G4B4A4Unorm
        && !caps.supports_5bit_component_format
        && format.is_16_bit_packed()
    {
        return true;
    }
    false
}

fn convert_host_incompatible_format(
    linear: Vec<u8>,
    params: &HostFormatConversion,
    caps: &Capabilities,
    enable_texture_recompression: bool,
) -> Vec<u8> {
    let HostFormatConversion {
        format,
        target,
        block_width,
        block_height,
        width,
        height,
        slice_depth,
        levels,
        layers,
    } = *params;

    // Decoder dimensions (all positive, >= 1).
    let w = width as usize;
    let h = height as usize;
    let d = slice_depth as usize;
    let lv = levels as usize;
    let ly = layers as usize;

    // ASTC is unsupported on essentially all desktop GPUs. Decode on normal-priority
    // `SparseTilePool` workers so `GPU.MainThread` never stalls behind low-priority
    // background threads.
    if !caps.supports_astc_compression && format.is_astc() {
        let recompress = texture_compatibility::can_recompress_astc_to_bc7(
            target,
            caps,
            enable_texture_recompression,
        );
        return super::sparse_virtual_texture::decode_astc_parallel(
            &linear,
            block_width as usize,
            block_height as usize,
            w,
            h,
            d,
            lv,
            ly,
            recompress,
        );
    }

    // ETC2 is likewise unsupported on desktop GPUs.
    if !caps.supports_etc2_compression && format.is_etc2() {
        return match format {
            Format::Etc2RgbaSrgb | Format::Etc2RgbaUnorm => {
                etc2::decode_rgba(&linear, w, h, d, lv, ly)
            }
            Format::Etc2RgbPtaSrgb | Format::Etc2RgbPtaUnorm => {
                etc2::decode_pta(&linear, w, h, d, lv, ly)
            }
            // Etc2RgbSrgb | Etc2RgbUnorm
            _ => etc2::decode_rgb(&linear, w, h, d, lv, ly),
        };
    }

    // BC1..BC7 — e.g. BC4/BC5/BC6/BC7 are unsupported on 3D textures.
    if !texture_compatibility::host_supports_bc_format(format, target, caps) {
        match format {
            Format::Bc1RgbaSrgb | Format::Bc1RgbaUnorm => {
                return bcn::decode_bc1(&linear, w, h, d, lv, ly);
            }
            Format::Bc2Srgb | Format::Bc2Unorm => return bcn::decode_bc2(&linear, w, h, d, lv, ly),
            Format::Bc3Srgb | Format::Bc3Unorm => return bcn::decode_bc3(&linear, w, h, d, lv, ly),
            Format::Bc4Snorm | Format::Bc4Unorm => {
                return bcn::decode_bc4(&linear, w, h, d, lv, ly, format == Format::Bc4Snorm);
            }
            Format::Bc5Snorm | Format::Bc5Unorm => {
                return bcn::decode_bc5(&linear, w, h, d, lv, ly, format == Format::Bc5Snorm);
            }
            Format::Bc6HSfloat | Format::Bc6HUfloat => {
                return bc6::decode_bc6(&linear, w, h, d, lv, ly, format == Format::Bc6HSfloat);
            }
            Format::Bc7Srgb | Format::Bc7Unorm => return bc7::decode_bc7(&linear, w, h, d, lv, ly),
            _ => {}
        }
    }

    // R4G4 -> R4G4B4A4 (or R8G8B8A8 when even that is unsupported).
    let depth = slice_depth;
    if !caps.supports_r4g4_format && format == Format::R4G4Unorm {
        let converted = convert_multilevel(
            &linear,
            width,
            height,
            depth,
            levels,
            layers,
            1,
            convert_r4g4_to_r4g4b4a4,
        );
        return if caps.supports_r4g4b4a4_format {
            converted
        } else {
            convert_multilevel(
                &converted,
                width,
                height,
                depth,
                levels,
                layers,
                2,
                convert_r4g4b4a4_to_r8g8b8a8,
            )
        };
    }

    if format == Format::R4G4B4A4Unorm && !caps.supports_r4g4b4a4_format {
        return convert_multilevel(
            &linear,
            width,
            height,
            depth,
            levels,
            layers,
            2,
            convert_r4g4b4a4_to_r8g8b8a8,
        );
    }

    // Other 16-bit packed formats when the host lacks 5-bit component support.
    if format != Format::R4G4B4A4Unorm
        && !caps.supports_5bit_component_format
        && format.is_16_bit_packed()
    {
        match format {
            Format::R5G6B5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_r5g6b5_to_r8g8b8a8,
                );
            }
            Format::B5G6R5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_b5g6r5_to_r8g8b8a8,
                );
            }
            Format::R5G5B5X1Unorm | Format::R5G5B5A1Unorm => {
                let force_a = format == Format::R5G5B5X1Unorm;
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    |d, w| convert_r5g5b5_to_r8g8b8a8(d, w, force_a),
                );
            }
            Format::B5G5R5A1Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_b5g5r5a1_to_r8g8b8a8,
                );
            }
            Format::A1B5G5R5Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_a1b5g5r5_to_r8g8b8a8,
                );
            }
            Format::R4G4B4A4Unorm => {
                return convert_multilevel(
                    &linear,
                    width,
                    height,
                    depth,
                    levels,
                    layers,
                    2,
                    convert_r4g4b4a4_to_r8g8b8a8,
                );
            }
            _ => {}
        }
    }

    linear
}

// -- Texture struct --

/// A host texture view does not exist yet, but can be created.
struct NeedsView;

/// Format-override views that a texture keeps. The guest uses a texture with one or two
/// other formats, so evicting any of them is a rare event.
const MAX_FORMAT_VIEWS: usize = 8;

/// Validated host `VkBufferView` backing state cached on a
/// `Target::TextureBuffer` [`Texture`] so reusing a lifted TBO in a new TIC
/// slot skips Phase 2 (`get_buffer_range_for_tbo` + `set_storage`).
#[derive(Clone)]
pub(crate) struct TextureTboBacking {
    /// Monotonic `TextureBindingsManager` id that validated `bound_range`,
    /// preventing ABA aliasing if a channel closes and a new `BufferCache` is
    /// allocated at the same heap address.
    pub tbm_id: u64,
    /// Identity (`BufferCache` heap address) that validated `bound_range` so
    /// distinct `BufferCache`s cannot alias `buf_removal_gen`.
    pub buf_cache_id: usize,
    /// Host `(BufferHandle, offset, size)` currently attached via `set_storage`.
    pub bound_range: (ryujinx_graphics_gal::BufferHandle, i32, i32),
    /// `BufferCache::removal_generation()` at validation time.
    pub buf_removal_gen: u64,
    /// `BufferCache::virtual_modified_sequence()` at validation time.
    pub buf_vmod_seq: i32,
    /// `BufferCache::struct_gen_for_64m_bucket(pa)` at validation time
    /// (`u64::MAX` when the range crosses a 64 MiB bucket boundary).
    pub buf_bucket_gen: u64,
    /// `Buffer::unmapped_sequence()` at validation time so disposed or
    /// unmapped buffers are rejected even while an external `Arc<Buffer>`
    /// keeps the allocation alive.
    pub buf_unmapped_seq: i32,
    /// Non-owning handle to the physical `Buffer` backing this single-range
    /// TBO (`Weak::new()` if unknown/multi-range), so lifted/dormant TBOs
    /// never pin host buffers past eviction or unmap.
    pub buf_weak: std::sync::Weak<crate::memory::buffer::Buffer>,
}

/// Mutable state of a texture (behind `RwLock`).
///
/// Hot binding fields (`host_texture`, `target`, `array_view_target`,
/// `scale_mode`, `scale_factor`, `invalidated_sequence`, and cached views) are
/// placed first so `try_target_host_guard` only touches the leading cache line.
#[repr(C)]
#[allow(dead_code)]
struct TextureState<R: Renderer> {
    /// Host texture handle.
    host_texture: Option<R::Texture>,
    /// Texture target.
    target: Target,
    /// Target of the array-view texture.
    array_view_target: Target,
    /// Scale mode (Undesired, Scaled, Blacklisted).
    scale_mode: TextureScaleMode,
    /// Whether texture has been loaded with data.
    has_data: bool,
    /// Scale factor for resolution scaling.
    scale_factor: f32,
    /// Increments when the host texture is swapped or removed from pools.
    invalidated_sequence: i32,
    /// Host texture used for array-view target conversion.
    array_view_texture: Option<R::Texture>,
    /// Host textures used for format-override view conversion (e.g. non-sRGB sampler
    /// sampling an sRGB texture descriptor), oldest first. There can be several, so
    /// that creating one does not release another that is still bound.
    format_view_textures: Vec<(Target, Format, R::Texture)>,
    /// Texture information.
    info: TextureInfo,
    /// Texture width.
    width: i32,
    /// Texture height.
    height: i32,
    /// Real texture depth.
    depth: i32,
    /// Layer count.
    layers: i32,
    /// Count of synchronizations for ASTC byte comparison threshold.
    update_count: i32,
    /// Score for scaled set-data blacklisting.
    scaled_set_score: i32,
    /// Cached current data bytes (for ASTC byte comparison).
    current_data: Option<Vec<u8>>,
    /// What a copy engine last filled the whole texture with, see
    /// [`Texture::note_whole_upload`].
    whole_upload: Option<WholeUpload>,
    /// Host texture used for flushing at 1x scale.
    flush_host_texture: Option<R::Texture>,
    /// Host texture used for set-data at 1x scale.
    set_host_texture: Option<R::Texture>,
    /// If the most recent GPU write to this storage texture occurred through a
    /// format-reinterpreted child view (e.g. `R11G11B10Float` rendered over an
    /// `R16G16Float` backing image), records that view's guest format so scaled
    /// blits (`copy_slice_to`, `set_scale`, `flush`) reinterpret the raw bits in
    /// the written format instead of converting from the backing format.
    last_written_format: Option<Format>,
    /// Whether the texture can have anisotropic filtering forced.
    can_force_anisotropy: bool,
    /// Whether the texture data is potentially stale.
    dirty: bool,
    /// Whether the modified flag is stale.
    modified_stale: bool,
    /// Whether the range has been partly/fully unmapped.
    changed_mapping: bool,
    /// Whether data must be flushed on any overlap.
    always_flush_on_overlap: bool,
}

/// Content that a texture was filled with as a whole.
#[derive(Clone, Copy, PartialEq, Eq)]
struct WholeUpload {
    /// Hash of the linear data.
    content: (u64, u64),
    /// [`TextureGroup::modified_sequence`] right after the upload.
    modified_sequence: i64,
    /// `TextureState::invalidated_sequence` at that time.
    invalidated_sequence: i32,
}

/// Decides which uploads of a whole texture are worth a look at whether they repeat
/// the one before.
///
/// Videos are uploaded again for every frame, but may change with each of them or stay
/// the same for several. Hashing megabytes tells, but takes a good part of the time an
/// upload does. A sample of the content is nearly free, and most of the time enough to
/// see that it changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RepeatPredictor {
    /// Sample of the last upload.
    sample: Option<(u64, u64)>,
    /// Uploads since the last one that was repeated, as far as is known.
    changes: u32,
    /// Hashes in a row that did not match even though the samples did.
    mispredictions: u32,
    /// Uploads left for which the sample is not trusted.
    backoff: u32,
}

impl RepeatPredictor {
    /// Changed uploads in a row after which no content hash is kept anymore. That costs
    /// one more upload once the content does stay the same.
    const MAX_HASHED_CHANGES: u32 = 16;
    /// Mispredictions in a row from which on samples are ignored for a while.
    const MAX_MISPREDICTIONS: u32 = 3;
    /// Uploads for which samples are ignored at first, and at most.
    const BACKOFF: (u32, u32) = (8, 64);

    /// Notes the `sample` of the next upload. Returns whether it may be a repetition.
    fn predict(&mut self, sample: (u64, u64)) -> bool {
        let is_same = self.sample.replace(sample) == Some(sample);
        if self.backoff > 0 {
            self.backoff -= 1;
            return false;
        }
        if is_same {
            // Have this one hashed, so that the next can be compared to it.
            self.changes = self.changes.min(Self::MAX_HASHED_CHANGES - 1);
        }
        is_same
    }

    /// Notes whether the upload was a repetition, and whether its hash was `compared`
    /// to find out.
    fn record(&mut self, compared: bool, is_repeated: bool) {
        if is_repeated {
            self.changes = 0;
            self.mispredictions = 0;
        } else if compared {
            self.changes += 1;
            self.mispredictions += 1;
            if self.mispredictions >= Self::MAX_MISPREDICTIONS {
                let doublings = (self.mispredictions - Self::MAX_MISPREDICTIONS).min(8);
                self.backoff = (Self::BACKOFF.0 << doublings).min(Self::BACKOFF.1);
            }
        }
    }

    /// Notes that the last upload was different from the one before.
    fn record_change(&mut self) {
        self.changes = self.changes.saturating_add(1);
    }

    /// Whether it is worth to know the hash of the upload for the ones that follow.
    const fn wants_hash(&self) -> bool {
        self.backoff == 0 && self.changes < Self::MAX_HASHED_CHANGES
    }
}

/// A bidirectional copy-dependency link from one slice of this storage texture
/// to a slice of another overlapping storage texture.
struct SliceCopyLink<R: Renderer> {
    self_layer: i32,
    self_level: i32,
    peer: Weak<Texture<R>>,
    peer_layer: i32,
    peer_level: i32,
}

/// A deferred GPU-to-GPU slice copy that must execute before this storage
/// texture is next used.
struct DeferredSliceCopy<R: Renderer> {
    dst_layer: i32,
    dst_level: i32,
    src: Weak<Texture<R>>,
    src_uid: u64,
    src_layer: i32,
    src_level: i32,
    /// [`Texture::copy_write_seq`] of `src` as of the last time this was executed, which
    /// is repeated for as long as `src` is bound. `None` if it was not yet.
    write_seq: Option<CopyWriteSeq>,
}

/// See [`Texture::copy_write_seq`].
type CopyWriteSeq = (i64, u64);

/// A [`DeferredSliceCopy`] with its source kept alive.
struct PendingSliceCopy<R: Renderer> {
    dst_layer: i32,
    dst_level: i32,
    src: Arc<Texture<R>>,
    src_layer: i32,
    src_level: i32,
    /// Whether the host texture still has what an earlier execution copied, and `src` was
    /// not written since.
    is_current: bool,
}

/// What the deferred copies of a storage texture come down to, slice by slice.
struct DeferredCopyPlan<R: Renderer> {
    copies: Vec<PendingSliceCopy<R>>,
    /// Slices as `(layer, level)` that the guest CPU wrote to after their copy was
    /// deferred, which have to be loaded from guest memory instead.
    superseded: Vec<(i32, i32)>,
}

/// Flag of [`Texture::superseded`]: none of the content is needed anymore.
const SUPERSEDED_ALL: u8 = 1;
/// Flag of [`Texture::superseded`]: [`Texture::overwritten`] belongs to other textures.
const SUPERSEDED_PARTS: u8 = 2;

/// Where a single slice of a texture is in its guest memory.
struct GuestSlice {
    layer: i32,
    level: i32,
    offset: u64,
    size: u64,
}

/// Copy-dependency state owned by a storage texture.
struct CopyDependencyState<R: Renderer> {
    links: Vec<SliceCopyLink<R>>,
    deferred: Vec<DeferredSliceCopy<R>>,
}

impl<R: Renderer> Default for CopyDependencyState<R> {
    fn default() -> Self {
        Self {
            links: Vec::new(),
            deferred: Vec::new(),
        }
    }
}

/// GPU-to-CPU linear texture readback state.
struct TextureReadbackState {
    /// Cached host-visible staging buffer populated on the GPU thread at sync time.
    flush_buffer: BufferHandle,
    /// Byte size of `flush_buffer`.
    flush_buffer_size: u64,
    /// Whether a [`TextureLinearReadbackSyncAction`] is currently queued with `GpuContext`.
    sync_action_registered: bool,
    /// Whether that action is only queued because a CPU read missed the latest copy,
    /// and not for another GPU write.
    is_retry: bool,
    /// Host sync number at which `flush_buffer` contains the latest GPU write.
    flushed_sync: u64,
    /// Texture modification sequence captured when `flush_buffer` was copied
    /// (only `Some` when the texture was not actively bound during the copy).
    flushed_mod_seq: Option<i64>,
    /// Host sync number of the latest copy that is in guest memory, if any was
    /// written there. Data of that sync or an older one must not be written again,
    /// as the CPU may have changed it since.
    written_sync: Option<u64>,
    /// Texture modification sequence of the latest copy already written to
    /// guest memory.
    written_mod_seq: Option<i64>,
    /// Balance of CPU reads to copies into `flush_buffer`, following the flush
    /// balance of texture group handles.
    flush_balance: i32,
}

impl TextureReadbackState {
    fn modify_flush_balance(&mut self, modifier: i32) {
        self.flush_balance =
            (self.flush_balance + modifier).clamp(FLUSH_BALANCE_MIN, FLUSH_BALANCE_MAX);
    }

    /// Whether the CPU reads the texture often enough to make its content
    /// available as soon as possible.
    const fn is_read_often(&self) -> bool {
        self.flush_balance - FLUSH_BALANCE_WRITE_COST > FLUSH_BALANCE_THRESHOLD
    }

    /// Whether [`Self::is_read_often`] still holds after another copy that no CPU read
    /// was noticed for.
    const fn stays_read_often(&self) -> bool {
        self.flush_balance - 2 * FLUSH_BALANCE_WRITE_COST > FLUSH_BALANCE_THRESHOLD
    }

    /// Whether guest memory has the data of `sync`, or newer.
    fn is_written(&self, sync: u64) -> bool {
        self.written_sync >= Some(sync)
    }

    /// Whether `sync` is the latest copy, and guest memory does not have it yet.
    fn is_pending(&self, sync: u64) -> bool {
        self.flushed_sync == sync && !self.is_written(sync)
    }
}

impl Default for TextureReadbackState {
    fn default() -> Self {
        Self {
            flush_buffer: BufferHandle::NULL,
            flush_buffer_size: 0,
            sync_action_registered: false,
            is_retry: false,
            flushed_sync: 0,
            flushed_mod_seq: None,
            written_sync: None,
            written_mod_seq: None,
            // Linear textures are presumed to be used for readback initially.
            flush_balance: FLUSH_BALANCE_THRESHOLD + FLUSH_BALANCE_INCREMENT,
        }
    }
}

/// Paces the command buffer submissions that get linear textures the CPU reads back
/// going before it asks for them.
///
/// Works like `ReadbackSubmitPacer` for buffers, but allows for more submissions: a
/// frame reads back several render targets, and each is waited for on its own.
struct LinearReadbackPacer {
    bucket: Mutex<SubmitBucket>,
    /// Whether the GPU wrote to a texture that the CPU is known to read back since the
    /// last submission made for that. Stays set while there is no token for another
    /// one, so that the first sync after a refill makes up for it.
    readback_written_since_submit: AtomicBool,
}

/// Token bucket of [`LinearReadbackPacer`].
struct SubmitBucket {
    /// Submissions that may be made without waiting for a refill.
    tokens: u64,
    /// Time up to which `tokens` accounts for refills.
    last_refill_ns: u64,
}

impl LinearReadbackPacer {
    /// Submissions that may directly follow each other.
    const BURST_TOKENS: u64 = 8;
    /// Time it takes to get one token back.
    const REFILL_NS: u64 = 1_500_000;

    const fn new() -> Self {
        Self {
            bucket: Mutex::new(SubmitBucket {
                tokens: Self::BURST_TOKENS,
                last_refill_ns: 0,
            }),
            readback_written_since_submit: AtomicBool::new(false),
        }
    }

    /// Note a GPU write to a texture that the CPU is known to read back.
    fn note_readback_written(&self) {
        // Checked first, as this runs for every draw to such a texture.
        if !self.readback_written_since_submit.load(Ordering::Relaxed) {
            self.readback_written_since_submit
                .store(true, Ordering::Release);
        }
    }

    /// Whether to submit at the sync that is about to be created.
    fn should_submit(&self, now_ns: impl FnOnce() -> u64) -> bool {
        if !self.readback_written_since_submit.load(Ordering::Acquire) {
            return false;
        }
        let now_ns = now_ns();
        let mut bucket = self.bucket.lock();
        let refill = now_ns.saturating_sub(bucket.last_refill_ns) / Self::REFILL_NS;
        bucket.tokens = Self::BURST_TOKENS.min(bucket.tokens + refill);
        if bucket.tokens == Self::BURST_TOKENS {
            // Time spent with a full bucket does not count toward the next token.
            bucket.last_refill_ns = now_ns;
        } else {
            bucket.last_refill_ns += refill * Self::REFILL_NS;
        }
        if bucket.tokens == 0 {
            return false;
        }
        bucket.tokens -= 1;
        self.readback_written_since_submit
            .store(false, Ordering::Release);
        true
    }
}

impl LinearReadbackPacer {
    /// Clears `readback_written_since_submit` when a strict sync submits the
    /// active command buffer so an unrelated subsequent sync does not spend a token.
    fn note_submitted(&self) {
        if self.readback_written_since_submit.load(Ordering::Relaxed) {
            self.readback_written_since_submit
                .store(false, Ordering::Release);
        }
    }
}

/// Shared by all textures, as they also share the command buffer.
static LINEAR_READBACK_PACER: LinearReadbackPacer = LinearReadbackPacer::new();

/// Clears the linear-texture readback pacer's pending flag after a strict sync submits.
pub(crate) fn note_linear_readback_submitted() {
    LINEAR_READBACK_PACER.note_submitted();
}

/// Counts toward [`Texture::in_flight_snapshots`] for as long as it exists.
///
/// Owned by the callback of a snapshot, so that it does not matter whether the
/// renderer runs it or drops it.
struct InFlightSnapshot(Arc<AtomicU32>);

impl InFlightSnapshot {
    fn new(counter: &Arc<AtomicU32>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for InFlightSnapshot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

thread_local! {
    /// Whether this thread is in an [`ImageBindScope`].
    static IS_BINDING_IMAGES: Cell<bool> = const { Cell::new(false) };
    /// See [`host_promotion_count`].
    static HOST_PROMOTIONS: Cell<u32> = const { Cell::new(0) };
}

/// How often [`Texture::ensure_host_capabilities`] or [`Texture::restore_placeholder`]
/// replaced a host texture on this thread. Anything bound before the count changed might
/// be one that was released.
pub(crate) fn host_promotion_count() -> u32 {
    HOST_PROMOTIONS.get()
}

/// Exists while the images of a draw or dispatch are bound.
///
/// The writes that [`Texture::signal_modified`] is called for on this thread are yet to
/// be recorded then. A host sync created right away would only read back what they
/// replace.
#[must_use]
pub(crate) struct ImageBindScope {
    was_active: bool,
}

impl ImageBindScope {
    pub(crate) fn enter() -> Self {
        Self {
            was_active: IS_BINDING_IMAGES.replace(true),
        }
    }

    fn is_active() -> bool {
        IS_BINDING_IMAGES.get()
    }
}

impl Drop for ImageBindScope {
    fn drop(&mut self) {
        IS_BINDING_IMAGES.set(self.was_active);
    }
}

/// [`SyncActionHandler`] that copies a GPU-modified linear texture into its
/// host-visible staging buffer before a host sync and arms CPU read-fault
/// flushing on its memory tracking handles immediately after.
struct TextureLinearReadbackSyncAction<R: Renderer + 'static> {
    texture: Weak<Texture<R>>,
    /// Whether the copy was recorded ahead of the sync being created.
    is_copied: bool,
    /// Modification sequence captured when the copy was recorded.
    copied_mod_seq: Option<i64>,
}

impl<R: Renderer + 'static> TextureLinearReadbackSyncAction<R> {
    const fn new(texture: Weak<Texture<R>>) -> Self {
        Self {
            texture,
            is_copied: false,
            copied_mod_seq: None,
        }
    }

    /// [`SyncActionHandler::prefers_strict_sync`] with a given pacer and clock.
    fn should_submit(&self, pacer: &LinearReadbackPacer, now_ns: impl FnOnce() -> u64) -> bool {
        self.texture
            .upgrade()
            .is_some_and(|tex| tex.readback.lock().is_read_often())
            && pacer.should_submit(now_ns)
    }
}

impl<R: Renderer + 'static> SyncActionHandler for TextureLinearReadbackSyncAction<R> {
    fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
        let Some(tex) = self.texture.upgrade() else {
            return true;
        };
        let copy = if tex.is_linear_retry_outdated() {
            None
        } else {
            tex.copy_linear_to_flush_buffer()
        };
        let Some((buffer, size, mod_seq)) = copy else {
            tex.readback.lock().sync_action_registered = false;
            return true;
        };
        // Has to be recorded ahead of the sync as well, which may submit right away.
        tex.snapshot_linear_for_readback(buffer, size);
        self.is_copied = true;
        self.copied_mod_seq = mod_seq;
        // Retain for `sync_action` after `renderer.create_sync(...)`.
        false
    }

    fn prefers_strict_sync(&self) -> bool {
        // Without a submission, the copy would not even start before the CPU waits
        // for it.
        self.should_submit(
            &LINEAR_READBACK_PACER,
            ryujinx_common::performance_counter::PerformanceCounter::elapsed_nanoseconds,
        )
    }

    fn sync_action(&mut self, _syncpoint: bool) -> bool {
        if !self.is_copied {
            // Registered by another thread after the sync was created, which leaves the
            // copy to the next one.
            return false;
        }
        let Some(tex) = self.texture.upgrade() else {
            return true;
        };
        // The sync was counted already.
        let next_sync = tex.context.sync_number();
        let was_retry = {
            let mut rb = tex.readback.lock();
            rb.sync_action_registered = false;
            rb.flushed_sync = next_sync.wrapping_sub(1);
            rb.flushed_mod_seq = self.copied_mod_seq;
            rb.is_retry
        };
        if !tex.is_disposed() {
            // Small textures share pages with other data, so a handle may be dirty just
            // because the CPU wrote next to the texture. The snapshot could never be
            // written back then. A retry only makes up for a missed copy though, and the
            // CPU may have replaced what the GPU wrote since.
            if !was_retry {
                tex.with_group(TextureGroup::reprotect_all);
            }
            tex.arm_linear_readback_action();
        }
        tex.armed_sync.fetch_max(next_sync, Ordering::Release);
        true
    }
}

/// A cached GPU texture.
///
/// Shared ownership via `Arc<Texture<R>>`. Call [`Texture::new`] or
/// `Texture::new_with_scale` to create instances.
///
/// Uses `#[repr(C)]` so all hot per-draw fields (`sync_flags`, `last_used_frame`,
/// `scale_factor_bits`, `invalidated_sequence_mirror`, `last_used_seq`,
/// `disposed`, `is_buffer_hint`, and the `state` lock word + `host_texture`)
/// stay packed in the first 64-byte cache line (with offsets `0..48` sharing
/// `ArcInner`'s cache line 0 alongside the `Arc` refcounts).
#[repr(C)]
#[allow(dead_code)]
pub struct Texture<R: Renderer> {
    // -- Hot cache line 0 (per-draw sync / validation / binding fast paths) --
    /// Fused lock-free sync flags (`SYNC_FLAG_DIRTY | SYNC_FLAG_DEFERRED_COPIES`)
    /// shared with this texture's [`TextureGroup`] and all child views; `0` means
    /// all CPU tracking handles are clean and no deferred copies are pending so
    /// `synchronize_memory` exits after a single atomic load.
    sync_flags: Arc<AtomicU8>,
    /// Last `GpuContext::frame_number()` at which this texture was bound, lifted,
    /// presented, or sampled (immune to intra-frame `sequence_number` churn).
    last_used_frame: AtomicU64,
    /// Lock-free mirror of [`TextureState::scale_factor`] (`f32::to_bits`),
    /// written only while the `state` write lock is held.
    scale_factor_bits: AtomicU32,
    /// Lock-free mirror of [`TextureState::invalidated_sequence`], written only
    /// while the `state` write lock is held (see
    /// [`Self::advance_invalidated_sequence`]).
    invalidated_sequence_mirror: AtomicI32,
    /// Last `GpuContext::sequence_number()` at which this texture was bound/used.
    last_used_seq: AtomicI32,
    /// Reference counting (pools + views + render targets).
    reference_count: AtomicI32,
    /// Set once `decrement_reference_count` reaches zero and releases host
    /// resources so stale cache/pool lookups never hand back a dead texture.
    disposed: AtomicBool,
    /// Immutable flag caching `info.target == Target::TextureBuffer` at creation
    /// so binding commits classify slots without locking or copying `TextureInfo`.
    is_buffer_hint: bool,
    /// Immutable flag distinguishing a view texture from a root storage texture.
    is_view_texture: bool,
    /// Immutable flag caching `info.is_linear` at creation for lock-free fast-path checks.
    is_linear_hint: bool,
    /// Lock-free hint that `signal_modified()` has already marked this root
    /// storage texture's group GPU-modified since creation or last flush/clear.
    gpu_modified_fast: AtomicBool,
    /// Lock-free mirror of `!copy_deps.links.is_empty()` for root storage textures.
    has_copy_links: AtomicBool,
    /// Lock-free mirror of `state.last_written_format.is_some()` so root storage
    /// RT binds skip locking `self.state` when no aliased format was written.
    has_written_format: AtomicBool,
    /// Whether this texture uses a guest ASTC format (expensive CPU re-decode on
    /// hosts without native ASTC support).
    is_astc_format: bool,
    /// Lock-free GPU VA page-table generation stamp validity flag.
    va_stamp_valid: AtomicBool,
    /// Lock-free mirror of [`TextureState::scale_mode`].
    scale_mode_mirror: AtomicU8,
    /// Lock-free mirror of `state.host_texture.is_some()`.
    host_texture_present_fast: AtomicBool,
    /// Immutable flag caching whether this texture qualifies as an HMMA color RT.
    is_hmma_color_candidate: bool,
    /// Lock-free mirror of `state.current_data.is_some()`.
    has_current_data: AtomicBool,
    /// Immutable flag indicating a view's guest format equals its storage's format
    /// (always `true` for root storage textures).
    view_format_matches_storage: bool,

    // -- Mutable state (lock word + `host_texture` at head of `TextureState`) --
    state: RwLock<TextureState<R>>,

    // -- Warm / cold lock-free metadata --
    /// Presented frame in which a direct bindless array with this texture (or a view of
    /// it) was last bound. Kept apart from `last_used_frame`, because which textures of
    /// such an array are really sampled is unknown.
    last_direct_bind_frame: AtomicU64,
    /// Cached result of checking `range` against the resident sparse tiles, as
    /// `(sparse_pa_reg_gen << 1) | overlaps` (`0`: never checked). One word, so
    /// that a result is never paired with the generation of another. `range` is
    /// fixed at construction; anything replacing it has to reset this to `0`.
    sparse_overlap: AtomicU64,
    /// Lock-free GPU VA page-table generation stamp `(remap_gen, start_l0_gen, end_l0_gen)`
    /// captured right before `get_physical_regions`, enabling O(1) exact cache
    /// hits without re-walking thousands of 4 KiB PTEs on ring-buffer TIC binds.
    va_stamp_remap: AtomicU64,
    va_stamp_l0_start: AtomicU64,
    va_stamp_l0_end: AtomicU64,
    /// Seqlock-protected secondary GPU VA alias mapping stamp `(gpu_va, remap, l0_start, l0_end)`
    /// allowing `TextureCache::find_matching_texture_fast` to hit in O(1) when a live texture
    /// or sub-layer/sub-level view is accessed through a distinct virtual alias.
    alias_va_stamp_seq: AtomicU64,
    alias_va_gpu_addr: AtomicU64,
    alias_va_remap: AtomicU64,
    alias_va_l0_start: AtomicU64,
    alias_va_l0_end: AtomicU64,
    /// Actual host GPU allocation size in bytes (accounts for ASTC -> BC7/RGBA8
    /// format conversion, resolution scaling, and MSAA; `0` for views/buffers).
    host_memory_bytes: AtomicU64,
    /// Snapshot of the byte weight charged to `AutoDeleteCache::total_size` when
    /// added, preventing accounting drift if `set_scale` later reallocates.
    cached_accounting_bytes: AtomicU64,
    /// Presented frame at which a 1x staging texture was last needed.
    staging_used_frame: AtomicU64,
    /// Lock-free GPU modification sequence updated by repeated compute storage
    /// image writes and render-target binds that bypass locking [`TextureGroup`].
    storage_modified_seq: AtomicI64,
    /// Modification sequence number at which this storage last loaded data from guest
    /// memory, or `0`. What the GPU wrote to other textures before is older than that.
    loaded_seq: AtomicI64,
    /// Last `modified_sequence()` whose completed GPU contents were already
    /// written back to guest RAM (both block-linear and linear), or `0` if none
    /// or invalidated by a subsequent host upload.
    last_flushed_mod_seq: AtomicI64,
    /// Per-storage monotonic generation bumped in [`Self::clear_gpu_modified_fast`]
    /// so partial-slice views compare against *this* storage's clears instead of
    /// invalidating across unrelated textures.
    modified_clear_gen: AtomicU64,
    /// Per-subresource GPU-modified bitmask (`layer * view_levels + level < 64`)
    /// so partial-slice deferred copies clear only the affected slice(s) instead
    /// of invalidating unrelated mip/layer views on the same storage.
    subresource_modified_mask: AtomicU64,
    /// Per-storage monotonic generation bumped whenever any copy-linked peer
    /// consumes/drops a deferred copy or a new peer link is added, enabling
    /// partial-slice views to skip redundant `notify_copy_dependents`.
    copy_notify_clear_gen: AtomicU64,
    /// Bitmask of mip levels (`0..31`, bit 31 = `>= 31`) that currently have
    /// at least one entry in `copy_deps.links`, enabling O(1) lock-free skips
    /// for non-overlapping sub-views.
    linked_levels_mask: AtomicU32,
    /// Bitmask of layers (`0..63`, bit 63 = `>= 63`) that currently have at
    /// least one entry in `copy_deps.links`.
    linked_layers_mask: AtomicU64,
    /// Precomputed bitmask of this view's subresources inside its parent
    /// storage's `subresource_modified_mask` (`0` for root textures or views
    /// addressing subresource indices `>= 64`, which fall back to
    /// `view_modified_gen`).
    view_subresource_mask: u64,
    /// `storage.modified_clear_gen` stamped when this view texture last marked
    /// its slice range GPU-modified in its parent's [`TextureGroup`], enabling
    /// lock-free repeat render-target binds/unbinds on partial-slice views.
    view_modified_gen: AtomicU64,
    /// `storage.copy_notify_clear_gen` stamped when this view texture last
    /// notified copy-linked peers for its slice range.
    view_copy_notified_gen: AtomicU64,
    /// Lock-free mirror of `state.last_written_format` (`0` = `None`,
    /// `(fmt as u32) + 1` = `Some(fmt)`).
    written_format_raw: AtomicU32,
    /// `true` once a full-storage [`Self::notify_copy_dependents`] call has
    /// queued deferred copies on all live copy-linked peers; cleared whenever
    /// any peer consumes/drops a deferred copy, a new peer link is inserted, or
    /// `clear_gpu_modified_fast` runs. Lets `note_modifying` stay lock-free on
    /// repeat binds/unbinds of copy-linked render targets.
    copy_dependents_notified: AtomicBool,
    /// Seqlock sequence guarding lock-free `deferred_hint_*` mirrors of
    /// `copy_deps.deferred` (even = quiescent, odd = updating under `copy_deps`).
    deferred_hint_seq: AtomicU64,
    /// Source texture `uid` when every entry in `copy_deps.deferred` shares one
    /// source and uniform `(src_layer - dst_layer, src_level - dst_level)`
    /// deltas within the 64-subresource mask (`0` = empty or mixed).
    deferred_hint_src_uid: AtomicU64,
    /// Bitmask of `(dst_layer, dst_level)` subresources currently queued in
    /// `copy_deps.deferred` from `deferred_hint_src_uid`.
    deferred_hint_mask: AtomicU64,
    /// Uniform `src_layer - dst_layer` delta for `deferred_hint_mask`.
    deferred_hint_layer_delta: AtomicI32,
    /// Uniform `src_level - dst_level` delta for `deferred_hint_mask`.
    deferred_hint_level_delta: AtomicI32,
    /// Immutable `(info.format_info.format as u32) + 1` tag for lock-free
    /// written-format comparison in `note_modifying`.
    format_raw_tag: u32,
    /// Process-unique monotonic non-zero texture identifier for ABA-proof
    /// host-pipeline binding mirrors (outside cache line 0).
    uid: u64,
    /// Latched `true` once this texture has been recorded in a `SettledStage`
    /// or `SettledImageStage` weak cache, so `Drop` only bumps
    /// `GLOBAL_TEXTURE_INVALIDATE_GEN` for textures that a settled way could
    /// still reference without calling `dispose()` (outside cache line 0).
    ever_settled: AtomicBool,
    /// Latched `true` once this texture has been observed by any non-direct
    /// binding path (single-slot L1/L1.5/L2/ring/indirect array/settled stage),
    /// so routine `TexturePool` descriptor-replacement drops of direct-bindless-only
    /// textures avoid busting `GLOBAL_TEXTURE_INVALIDATE_GEN` (outside cache line 0).
    cached_in_bindings: AtomicBool,
    /// Whether this `Target::TextureBuffer` is currently parked in
    /// `TextureCache::tbo_reuse` (outside cache line 0).
    in_tbo_reuse_cache: AtomicBool,
    /// Whether this native sparse virtual texture is currently parked in
    /// `TextureCache::sparse_reuse` (outside cache line 0).
    in_sparse_reuse_cache: AtomicBool,
    /// Latched `true` once any deferred GPU copy has been queued onto this
    /// texture so `DirtyTextureFilter` permanently promotes it to its mutable
    /// bucket partition (outside cache line 0).
    ever_gpu_deferred: AtomicBool,
    /// Validated host `VkBufferView` backing state for a `Target::TextureBuffer`,
    /// preserved across TIC slot rotation and `TboReuseCache` reuse (outside cache line 0).
    tbo_backing: Mutex<Option<TextureTboBacking>>,
    /// Exact live reference count in direct-from-pool bindless `CachedArrayEntry`
    /// arrays (`0` when no bindless array currently references this texture,
    /// allowing VRAM eviction without sticky permanent pinning; outside cache line 0).
    direct_bindless_refs: AtomicU32,
    /// Immutable flag indicating whether writing through this view records
    /// `self.format_raw_tag` into `storage.written_format_raw` (matches
    /// [`Self::record_storage_written_format_on`] exactly; `false` for root
    /// textures and compressed/depth/different-bpp views, outside cache line 0).
    view_records_written_format: bool,

    // -- Immutable identity & cold state --
    /// GPU context.
    context: Arc<GpuContext<R>>,
    /// Physical memory manager.
    physical_memory: Arc<PhysicalMemory>,
    /// Size information (mip offsets, layer sizes).
    size_info: SizeInfo,
    /// Physical memory ranges.
    range: RwLock<MultiRange>,
    /// Whether this texture was exposed in a direct-from-pool bindless table
    /// (shared with its `TextureGroup` so dirty callbacks only bump the
    /// direct-bindless dirty generation when actually exposed).
    in_direct_bindless: Arc<AtomicBool>,
    /// Whether `state.whole_upload` is still of use. Always `false` for views.
    has_whole_upload: AtomicBool,
    /// Whether uploads are compared to `state.whole_upload` at all.
    repeat_predictor: Mutex<RepeatPredictor>,

    // -- View hierarchy --
    /// Self weak reference (set on construction so `&self` methods can hand out
    /// weak handles to peers without raw pointers).
    self_weak: RwLock<Weak<Self>>,
    /// The storage (root) texture for this view. Points to self if not a view.
    view_storage: RwLock<*const Self>,
    /// Strong reference to the root storage texture when this texture is a view,
    /// guaranteeing the storage outlives its views and allowing group delegation.
    parent_storage: RwLock<Option<Arc<Self>>>,
    /// Child views of this texture.
    views: RwLock<Vec<Arc<Self>>>,

    // -- Pool ownership --
    /// Pool owners referencing this texture.
    pool_owners: RwLock<Vec<TexturePoolOwner>>,
    /// Whether a pool has ever owned this texture.
    had_pool_owner: RwLock<bool>,

    // -- TextureGroup & dependencies --
    /// The texture group that tracks this storage's guest memory. Set by the
    /// texture cache after creation; remains `None` for view textures, which
    /// defer to their storage's group.
    group: RwLock<Option<Box<TextureGroup<R>>>>,
    /// Bidirectional copy links and pending deferred copies with overlapping
    /// storage textures.
    copy_deps: Mutex<CopyDependencyState<R>>,
    /// GPU-to-CPU linear texture readback staging state.
    ///
    /// May be locked while holding locks of the group and its tracking handles, so
    /// those must not be taken while holding this. Neither must the renderer be called.
    readback: Mutex<TextureReadbackState>,
    /// All syncs below this one had the guest memory of their linear readback
    /// protected, if they had one.
    armed_sync: AtomicU64,
    /// Snapshots queued for linear readback that did not retire yet.
    in_flight_snapshots: Arc<AtomicU32>,
    /// Which parts of guest memory to compare when only few of them are modified.
    partial_updates: Mutex<PartialUpdateTracker>,
    /// This texture's node in the `AutoDeleteCache` LRU list, if currently
    /// cached there (used for O(1) lift/removal).
    cache_node: RwLock<Option<NodeId>>,
    /// Sparse virtual texture tile tracking state (`Some` only for native
    /// `SPARSE_BINDING | SPARSE_RESIDENCY` multi-GiB virtual textures).
    sparse_vt: Option<Mutex<super::sparse_virtual_texture::SparseVirtualTextureState>>,

    // -- Cold 4-byte & 1-byte fields --
    /// First layer (for views).
    first_layer: i32,
    /// First mip level (for views).
    first_level: i32,
    /// Immutable slice count (`info.get_slices()`).
    view_slices: i32,
    /// Immutable mip level count (`info.levels`).
    view_levels: i32,
    /// Active modifying bind count on this storage texture (render targets).
    active_bind_count: AtomicI32,
    /// Whether ASTC data is re-encoded to BC7 for this texture. Fixed before the
    /// host texture is created and shared by its views, so that a decision made
    /// under VRAM pressure never applies to textures that already exist.
    recompress_astc: AtomicBool,
    /// See [`Self::dropped_mips`]. Fixed before the host texture is created as well.
    dropped_mips: AtomicU8,
    /// Whether `TextureCache` already tracks this texture for VRAM pressure
    /// eviction independently of the `AutoDeleteCache`.
    pressure_tracked: AtomicBool,
    /// See [`Self::eviction_reloads`].
    eviction_reloads: AtomicU8,
    /// Whether this texture was created to be sampled, with content from guest
    /// memory, rather than as a render target or copy destination.
    sampler_owned: AtomicBool,
    /// Whether the host texture can be bound as a storage image, see
    /// [`Self::ensure_host_capabilities`]. Views have the same value as their storage.
    has_host_storage: AtomicBool,
    /// Whether views of the host texture can have any format with texels of the same
    /// size, see [`Self::ensure_host_capabilities`]. Also the same for views.
    has_unrestricted_mutable: AtomicBool,
    /// Whether the current host texture backing resides in GPU-accessible
    /// non-`DEVICE_LOCAL` system memory (mirrored from `Texture::is_system_memory`).
    in_system_memory: AtomicBool,
    /// Set when [`Self::demote_to_system_memory`] demoted this texture with
    /// `discard_contents == true`, so a later [`Self::promote_to_vram_slow`]
    /// skips the unnecessary `PCIe` copy from system RAM back into VRAM.
    sysram_contents_discarded: AtomicBool,
    /// Frame before which moving this texture from system memory back to VRAM is not
    /// attempted again, as there was no room for it.
    promote_retry_frame: AtomicU64,
    /// Set when [`Self::evict_to_placeholder`] replaced this texture's backing
    /// host image in-place with a tiny `1x1x1` placeholder (`0` VRAM + `0` RAM)
    /// while keeping pool ownership and direct-bindless descriptors live.
    evicted_placeholder: AtomicBool,
    /// Set when [`Self::evict_to_placeholder`] ran with `discard_contents == true`
    /// (provably dead/superseded contents), so a later [`Self::ensure_vram_resident`]
    /// skips restoring dead bytes from guest RAM.
    placeholder_contents_discarded: AtomicBool,
    /// [`SUPERSEDED_ALL`] is set when an incompatible newer texture overwrote this
    /// non-active texture's physical memory range, marking it eligible for Tier-0
    /// placeholder eviction once idle. Cleared on reuse/modification.
    superseded: AtomicU8,
    /// What newer textures overwrote since the GPU last wrote to this one. Outdated
    /// unless [`SUPERSEDED_PARTS`] is set.
    overwritten: Mutex<AddressRanges>,
}

impl<R: Renderer> Drop for Texture<R> {
    fn drop(&mut self) {
        if let Some(buf) = self.state.get_mut().current_data.take() {
            current_data_sub_bytes(buf.len());
        }
        self.set_evicted_placeholder(false);
        if !*self.disposed.get_mut() {
            if *self.ever_settled.get_mut() {
                bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
            }
            for owner in self.pool_owners.get_mut().drain(..) {
                if let Some(inv) = owner.invalidator.upgrade() {
                    inv.push_disposed(owner.id);
                }
            }
            if self.in_direct_bindless.load(Ordering::Relaxed) {
                bump_direct_bindless_oob_dispose_gen();
            }
        }
        let fb = self.readback.get_mut().flush_buffer;
        if fb != BufferHandle::NULL {
            self.context.renderer().delete_buffer(fb);
        }
    }
}

/// How many storage textures are only placeholders.
static EVICTED_PLACEHOLDERS: AtomicUsize = AtomicUsize::new(0);

/// Whether any texture is only a placeholder, so that arrays may have some to restore.
pub(crate) fn has_evicted_placeholders() -> bool {
    EVICTED_PLACEHOLDERS.load(Ordering::Acquire) != 0
}

/// Process-unique monotonic identifier generator for [`Texture::uid`].
/// `0` and `u64::MAX` are reserved as sentinels (`UNKNOWN` / `UNBOUND`).
fn next_texture_uid() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

// SAFETY: The raw pointer in view_storage always points to a live Arc<Texture>
// and is only dereferenced while the view hierarchy is intact.
unsafe impl<R: Renderer> Send for Texture<R> {}
unsafe impl<R: Renderer> Sync for Texture<R> {}

/// Shared cross-thread invalidation queue owned by a [`TexturePool`](crate::image::texture_pool::TexturePool).
///
/// Mirrors the thread-safe side of C# `TexturePool.ForceRemove` (`pending_ids`)
/// and `TexturePool.QueueUpdateMapping` (`pending_remaps`):
/// `TextureCache::memory_unmapped_handler` and overlap eviction push pool slot
/// IDs here without needing exclusive access to the channel's
/// `TexturePoolCache`.
const INVALIDATOR_FLAG_PENDING: u8 = 1 << 0;
const INVALIDATOR_FLAG_REMAPS: u8 = 1 << 1;
const INVALIDATOR_FLAG_DISPOSED: u8 = 1 << 2;
const INVALIDATOR_FLAG_HOST_SWAPS: u8 = 1 << 3;
const INVALIDATOR_FLAGS_NON_REMAP: u8 =
    INVALIDATOR_FLAG_PENDING | INVALIDATOR_FLAG_DISPOSED | INVALIDATOR_FLAG_HOST_SWAPS;

#[derive(Default)]
pub(crate) struct TexturePoolInvalidator {
    /// Packed pending flags (`INVALIDATOR_FLAG_*`) allowing clean-path
    /// `pool_sync` checks to test all four queues in a single atomic load.
    flags: AtomicU8,
    /// Slots whose texture must be dropped unconditionally.
    pending_ids: Mutex<Vec<i32>>,
    /// Slots whose GPU VA mapping may have changed and must be compared against
    /// the texture's physical range before deciding whether to drop it.
    pending_remaps: Mutex<Vec<i32>>,
    /// Slots whose previously installed texture was disposed out-of-band, so
    /// `TexturePool::scan_populated_direct_ref` can patch them in O(disposed)
    /// without scanning every entry in `direct_populated`.
    pending_disposed: Mutex<Vec<i32>>,
    /// Slots whose live texture replaced its host backing image in-place (e.g.
    /// system-RAM demotion/promotion), so `TexturePool` can emit O(swapped)
    /// `direct_deltas` without dropping the pool slot or bumping
    /// `DIRECT_BINDLESS_OOB_DISPOSE_GEN`.
    pending_host_swaps: Mutex<Vec<i32>>,
}

impl TexturePoolInvalidator {
    /// Single-load lock-free summary check for any queued invalidation,
    /// disposal, host swap, or remap.
    #[inline]
    pub(crate) fn has_any(&self) -> bool {
        self.flags.load(Ordering::Acquire) != 0
    }

    /// Single-load lock-free summary check for any queued non-remap work
    /// (invalidations, out-of-band disposals, or in-place host swaps).
    #[inline]
    pub(crate) fn has_pending_non_remap(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAGS_NON_REMAP) != 0
    }

    /// Queue pool entry `id` for invalidation/re-resolution on next pool use.
    pub(crate) fn push(&self, id: i32) {
        let mut guard = self.pending_ids.lock();
        guard.push(id);
        self.flags
            .fetch_or(INVALIDATOR_FLAG_PENDING, Ordering::Release);
    }

    /// Fast-path lock-free check for pending invalidations.
    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_PENDING) != 0
    }

    /// Drain all queued slot IDs.
    pub(crate) fn take_pending(&self) -> Vec<i32> {
        if (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_PENDING) == 0 {
            return Vec::new();
        }
        let mut guard = self.pending_ids.lock();
        self.flags
            .fetch_and(!INVALIDATOR_FLAG_PENDING, Ordering::Release);
        std::mem::take(&mut *guard)
    }

    /// Queue pool entry `id` for a mapping check on next pool use.
    pub(crate) fn push_remap(&self, id: i32) {
        let mut guard = self.pending_remaps.lock();
        guard.push(id);
        self.flags
            .fetch_or(INVALIDATOR_FLAG_REMAPS, Ordering::Release);
    }

    /// Fast-path lock-free check for pending mapping checks.
    #[inline]
    pub(crate) fn has_pending_remaps(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_REMAPS) != 0
    }

    /// Drain all slot IDs queued for a mapping check.
    pub(crate) fn take_pending_remaps(&self) -> Vec<i32> {
        if (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_REMAPS) == 0 {
            return Vec::new();
        }
        let mut guard = self.pending_remaps.lock();
        self.flags
            .fetch_and(!INVALIDATOR_FLAG_REMAPS, Ordering::Release);
        std::mem::take(&mut *guard)
    }

    /// Queue pool entry `id` whose texture was disposed out-of-band.
    pub(crate) fn push_disposed(&self, id: i32) {
        let mut guard = self.pending_disposed.lock();
        guard.push(id);
        self.flags
            .fetch_or(INVALIDATOR_FLAG_DISPOSED, Ordering::Release);
    }

    /// Fast-path lock-free check for pending out-of-band slot disposals.
    #[inline]
    pub(crate) fn has_pending_disposed(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_DISPOSED) != 0
    }

    /// Drain all slot IDs queued by out-of-band texture disposals.
    pub(crate) fn take_pending_disposed(&self) -> Vec<i32> {
        if (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_DISPOSED) == 0 {
            return Vec::new();
        }
        let mut guard = self.pending_disposed.lock();
        self.flags
            .fetch_and(!INVALIDATOR_FLAG_DISPOSED, Ordering::Release);
        std::mem::take(&mut *guard)
    }

    /// Queue pool entry `id` whose live texture replaced its host backing image
    /// in-place without changing the pool slot's `Arc<Texture>`.
    pub(crate) fn push_host_swap(&self, id: i32) {
        let mut guard = self.pending_host_swaps.lock();
        guard.push(id);
        self.flags
            .fetch_or(INVALIDATOR_FLAG_HOST_SWAPS, Ordering::Release);
    }

    /// Fast-path lock-free check for pending in-place host texture swaps.
    #[inline]
    pub(crate) fn has_pending_host_swaps(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_HOST_SWAPS) != 0
    }

    /// Drain all slot IDs queued by in-place host texture swaps into `out`.
    /// Fast-path returns immediately without locking when none are pending.
    pub(crate) fn drain_host_swaps(&self, out: &mut Vec<i32>) {
        out.clear();
        if (self.flags.load(Ordering::Acquire) & INVALIDATOR_FLAG_HOST_SWAPS) == 0 {
            return;
        }
        let mut guard = self.pending_host_swaps.lock();
        self.flags
            .fetch_and(!INVALIDATOR_FLAG_HOST_SWAPS, Ordering::Release);
        out.append(&mut *guard);
    }
}

/// Tracks which pool references this texture.
#[allow(dead_code)]
struct TexturePoolOwner {
    /// Pool address.
    pool_address: u64,
    /// Pool entry ID.
    id: i32,
    /// GPU virtual address of the pool reference.
    gpu_address: u64,
    /// Weak handle to the owning pool's invalidation queue.
    invalidator: Weak<TexturePoolInvalidator>,
}

impl<R: Renderer> Texture<R> {
    /// Creates a new texture (public constructor, scale = 1.0).
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        scale_mode: TextureScaleMode,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);
        let scale_factor = if scale_mode == TextureScaleMode::Scaled {
            context.effective_res_scale()
        } else {
            1.0
        };

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(range),
            first_layer: 0,
            first_level: 0,
            view_slices: info.get_slices(),
            view_levels: info.levels,
            is_view_texture: false,
            is_linear_hint: info.is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            scale_mode_mirror: AtomicU8::new(encode_scale_mode(scale_mode)),
            host_texture_present_fast: AtomicBool::new(false),
            is_hmma_color_candidate: is_hmma_color_candidate_info(&info),
            has_current_data: AtomicBool::new(false),
            view_format_matches_storage: true,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor,
                scale_mode,
                has_data: false,
                dirty: true,
                update_count: 0,
                current_data: None,
                whole_upload: None,
                modified_stale: true,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_textures: Vec::new(),
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            scale_factor_bits: AtomicU32::new(scale_factor.to_bits()),
            invalidated_sequence_mirror: AtomicI32::new(0),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            sync_flags: Arc::new(AtomicU8::new(SYNC_FLAG_DIRTY)),
            has_copy_links: AtomicBool::new(false),
            has_written_format: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            last_direct_bind_frame: AtomicU64::new(0),
            sparse_overlap: AtomicU64::new(0),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            armed_sync: AtomicU64::new(0),
            in_flight_snapshots: Arc::new(AtomicU32::new(0)),
            partial_updates: Mutex::default(),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            has_whole_upload: AtomicBool::new(false),
            repeat_predictor: Mutex::default(),
            sparse_vt: None,
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            alias_va_stamp_seq: AtomicU64::new(0),
            alias_va_gpu_addr: AtomicU64::new(0),
            alias_va_remap: AtomicU64::new(0),
            alias_va_l0_start: AtomicU64::new(0),
            alias_va_l0_end: AtomicU64::new(0),
            recompress_astc,
            dropped_mips: AtomicU8::new(0),
            staging_used_frame: AtomicU64::new(0),
            storage_modified_seq: AtomicI64::new(0),
            loaded_seq: AtomicI64::new(0),
            last_flushed_mod_seq: AtomicI64::new(0),
            modified_clear_gen: AtomicU64::new(1),
            subresource_modified_mask: AtomicU64::new(0),
            copy_notify_clear_gen: AtomicU64::new(1),
            linked_levels_mask: AtomicU32::new(0),
            linked_layers_mask: AtomicU64::new(0),
            view_subresource_mask: 0,
            view_modified_gen: AtomicU64::new(0),
            view_copy_notified_gen: AtomicU64::new(0),
            written_format_raw: AtomicU32::new(0),
            copy_dependents_notified: AtomicBool::new(false),
            deferred_hint_seq: AtomicU64::new(0),
            deferred_hint_src_uid: AtomicU64::new(0),
            deferred_hint_mask: AtomicU64::new(0),
            deferred_hint_layer_delta: AtomicI32::new(i32::MIN),
            deferred_hint_level_delta: AtomicI32::new(i32::MIN),
            format_raw_tag: (info.format_info.format as u32) + 1,
            uid: next_texture_uid(),
            ever_settled: AtomicBool::new(false),
            cached_in_bindings: AtomicBool::new(false),
            in_tbo_reuse_cache: AtomicBool::new(false),
            in_sparse_reuse_cache: AtomicBool::new(false),
            ever_gpu_deferred: AtomicBool::new(false),
            tbo_backing: Mutex::new(None),
            direct_bindless_refs: AtomicU32::new(0),
            view_records_written_format: false,
            pressure_tracked: AtomicBool::new(false),
            eviction_reloads: AtomicU8::new(0),
            sampler_owned: AtomicBool::new(false),
            has_host_storage: AtomicBool::new(true),
            has_unrestricted_mutable: AtomicBool::new(true),
            in_system_memory: AtomicBool::new(false),
            sysram_contents_discarded: AtomicBool::new(false),
            promote_retry_frame: AtomicU64::new(0),
            evicted_placeholder: AtomicBool::new(false),
            placeholder_contents_discarded: AtomicBool::new(false),
            superseded: AtomicU8::new(0),
            overwritten: Mutex::default(),
        });

        // Self-referential: storage points to self.
        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    /// Creates a native sparse virtual texture backed by on-demand 64 KiB
    /// Vulkan sparse pages (`SPARSE_BINDING | SPARSE_RESIDENCY`), avoiding
    /// multi-GiB upfront host RAM/VRAM allocation.
    pub fn new_sparse(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);
        let sparse_state = super::sparse_virtual_texture::SparseVirtualTextureState::new(
            info,
            &size_info,
            Arc::clone(&physical_memory),
        );

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(MultiRange::new(Vec::new())),
            first_layer: 0,
            first_level: 0,
            view_slices: info.get_slices(),
            view_levels: info.levels,
            is_view_texture: false,
            is_linear_hint: info.is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            scale_mode_mirror: AtomicU8::new(encode_scale_mode(TextureScaleMode::Blacklisted)),
            host_texture_present_fast: AtomicBool::new(false),
            is_hmma_color_candidate: is_hmma_color_candidate_info(&info),
            has_current_data: AtomicBool::new(false),
            view_format_matches_storage: true,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor: 1.0,
                scale_mode: TextureScaleMode::Blacklisted,
                has_data: true,
                dirty: false,
                update_count: 0,
                current_data: None,
                whole_upload: None,
                modified_stale: false,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_textures: Vec::new(),
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            scale_factor_bits: AtomicU32::new(1.0f32.to_bits()),
            invalidated_sequence_mirror: AtomicI32::new(0),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            sync_flags: Arc::new(AtomicU8::new(0)),
            has_copy_links: AtomicBool::new(false),
            has_written_format: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            last_direct_bind_frame: AtomicU64::new(0),
            sparse_overlap: AtomicU64::new(0),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            armed_sync: AtomicU64::new(0),
            in_flight_snapshots: Arc::new(AtomicU32::new(0)),
            partial_updates: Mutex::default(),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            has_whole_upload: AtomicBool::new(false),
            repeat_predictor: Mutex::default(),
            sparse_vt: Some(Mutex::new(sparse_state)),
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            alias_va_stamp_seq: AtomicU64::new(0),
            alias_va_gpu_addr: AtomicU64::new(0),
            alias_va_remap: AtomicU64::new(0),
            alias_va_l0_start: AtomicU64::new(0),
            alias_va_l0_end: AtomicU64::new(0),
            recompress_astc,
            dropped_mips: AtomicU8::new(0),
            staging_used_frame: AtomicU64::new(0),
            storage_modified_seq: AtomicI64::new(0),
            loaded_seq: AtomicI64::new(0),
            last_flushed_mod_seq: AtomicI64::new(0),
            modified_clear_gen: AtomicU64::new(1),
            subresource_modified_mask: AtomicU64::new(0),
            copy_notify_clear_gen: AtomicU64::new(1),
            linked_levels_mask: AtomicU32::new(0),
            linked_layers_mask: AtomicU64::new(0),
            view_subresource_mask: 0,
            view_modified_gen: AtomicU64::new(0),
            view_copy_notified_gen: AtomicU64::new(0),
            written_format_raw: AtomicU32::new(0),
            copy_dependents_notified: AtomicBool::new(false),
            deferred_hint_seq: AtomicU64::new(0),
            deferred_hint_src_uid: AtomicU64::new(0),
            deferred_hint_mask: AtomicU64::new(0),
            deferred_hint_layer_delta: AtomicI32::new(i32::MIN),
            deferred_hint_level_delta: AtomicI32::new(i32::MIN),
            format_raw_tag: (info.format_info.format as u32) + 1,
            uid: next_texture_uid(),
            ever_settled: AtomicBool::new(false),
            cached_in_bindings: AtomicBool::new(false),
            in_tbo_reuse_cache: AtomicBool::new(false),
            in_sparse_reuse_cache: AtomicBool::new(false),
            ever_gpu_deferred: AtomicBool::new(false),
            tbo_backing: Mutex::new(None),
            direct_bindless_refs: AtomicU32::new(0),
            view_records_written_format: false,
            pressure_tracked: AtomicBool::new(false),
            eviction_reloads: AtomicU8::new(0),
            sampler_owned: AtomicBool::new(false),
            has_host_storage: AtomicBool::new(true),
            has_unrestricted_mutable: AtomicBool::new(true),
            in_system_memory: AtomicBool::new(false),
            sysram_contents_discarded: AtomicBool::new(false),
            promote_retry_frame: AtomicU64::new(0),
            evicted_placeholder: AtomicBool::new(false),
            placeholder_contents_discarded: AtomicBool::new(false),
            superseded: AtomicU8::new(0),
            overwritten: Mutex::default(),
        });

        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    /// Creates a view texture (private, used by `CreateView`).
    #[allow(dead_code)]
    fn new_view(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        first_layer: i32,
        first_level: i32,
        scale_factor: f32,
        scale_mode: TextureScaleMode,
        sync_flags: Arc<AtomicU8>,
        view_format_matches_storage: bool,
        view_records_written_format: bool,
        storage_is_linear: bool,
        view_subresource_mask: u64,
    ) -> Arc<Self> {
        let depth = info.get_depth();
        let layers = info.get_layers();
        let can_force_aniso = can_texture_force_anisotropy(&info);

        let recompress_astc = AtomicBool::new(context.config().enable_texture_recompression);
        let tex = Arc::new(Self {
            context,
            physical_memory,
            size_info,
            range: RwLock::new(range),
            first_layer,
            first_level,
            view_slices: info.get_slices(),
            view_levels: info.levels,
            is_view_texture: true,
            is_linear_hint: info.is_linear || storage_is_linear,
            is_buffer_hint: info.target == Target::TextureBuffer,
            scale_mode_mirror: AtomicU8::new(encode_scale_mode(scale_mode)),
            host_texture_present_fast: AtomicBool::new(false),
            is_hmma_color_candidate: is_hmma_color_candidate_info(&info),
            has_current_data: AtomicBool::new(false),
            view_format_matches_storage,
            state: RwLock::new(TextureState {
                info,
                host_texture: None,
                target: info.target,
                width: info.width,
                height: info.height,
                depth,
                layers,
                can_force_anisotropy: can_force_aniso,
                scale_factor,
                scale_mode,
                has_data: false,
                dirty: true,
                update_count: 0,
                current_data: None,
                whole_upload: None,
                modified_stale: true,
                scaled_set_score: 0,
                array_view_texture: None,
                array_view_target: Target::Texture2D,
                format_view_textures: Vec::new(),
                flush_host_texture: None,
                set_host_texture: None,
                changed_mapping: false,
                always_flush_on_overlap: false,
                invalidated_sequence: 0,
                last_written_format: None,
            }),
            scale_factor_bits: AtomicU32::new(scale_factor.to_bits()),
            invalidated_sequence_mirror: AtomicI32::new(0),
            reference_count: AtomicI32::new(0),
            disposed: AtomicBool::new(false),
            sync_flags,
            has_copy_links: AtomicBool::new(false),
            has_written_format: AtomicBool::new(false),
            gpu_modified_fast: AtomicBool::new(false),
            last_direct_bind_frame: AtomicU64::new(0),
            sparse_overlap: AtomicU64::new(0),
            self_weak: RwLock::new(Weak::new()),
            view_storage: RwLock::new(std::ptr::null()),
            parent_storage: RwLock::new(None),
            views: RwLock::new(Vec::new()),
            pool_owners: RwLock::new(Vec::new()),
            had_pool_owner: RwLock::new(false),
            group: RwLock::new(None),
            active_bind_count: AtomicI32::new(0),
            copy_deps: Mutex::new(CopyDependencyState::default()),
            readback: Mutex::new(TextureReadbackState::default()),
            armed_sync: AtomicU64::new(0),
            in_flight_snapshots: Arc::new(AtomicU32::new(0)),
            partial_updates: Mutex::default(),
            cache_node: RwLock::new(None),
            host_memory_bytes: AtomicU64::new(0),
            cached_accounting_bytes: AtomicU64::new(0),
            last_used_seq: AtomicI32::new(0),
            last_used_frame: AtomicU64::new(0),
            is_astc_format: info.format_info.format.is_astc(),
            in_direct_bindless: Arc::new(AtomicBool::new(false)),
            has_whole_upload: AtomicBool::new(false),
            repeat_predictor: Mutex::default(),
            sparse_vt: None,
            va_stamp_valid: AtomicBool::new(false),
            va_stamp_remap: AtomicU64::new(0),
            va_stamp_l0_start: AtomicU64::new(0),
            va_stamp_l0_end: AtomicU64::new(0),
            alias_va_stamp_seq: AtomicU64::new(0),
            alias_va_gpu_addr: AtomicU64::new(0),
            alias_va_remap: AtomicU64::new(0),
            alias_va_l0_start: AtomicU64::new(0),
            alias_va_l0_end: AtomicU64::new(0),
            recompress_astc,
            dropped_mips: AtomicU8::new(0),
            staging_used_frame: AtomicU64::new(0),
            storage_modified_seq: AtomicI64::new(0),
            loaded_seq: AtomicI64::new(0),
            last_flushed_mod_seq: AtomicI64::new(0),
            modified_clear_gen: AtomicU64::new(1),
            subresource_modified_mask: AtomicU64::new(0),
            copy_notify_clear_gen: AtomicU64::new(1),
            linked_levels_mask: AtomicU32::new(0),
            linked_layers_mask: AtomicU64::new(0),
            view_subresource_mask,
            view_modified_gen: AtomicU64::new(0),
            view_copy_notified_gen: AtomicU64::new(0),
            written_format_raw: AtomicU32::new(0),
            copy_dependents_notified: AtomicBool::new(false),
            deferred_hint_seq: AtomicU64::new(0),
            deferred_hint_src_uid: AtomicU64::new(0),
            deferred_hint_mask: AtomicU64::new(0),
            deferred_hint_layer_delta: AtomicI32::new(i32::MIN),
            deferred_hint_level_delta: AtomicI32::new(i32::MIN),
            format_raw_tag: (info.format_info.format as u32) + 1,
            uid: next_texture_uid(),
            ever_settled: AtomicBool::new(false),
            cached_in_bindings: AtomicBool::new(false),
            in_tbo_reuse_cache: AtomicBool::new(false),
            in_sparse_reuse_cache: AtomicBool::new(false),
            ever_gpu_deferred: AtomicBool::new(false),
            tbo_backing: Mutex::new(None),
            direct_bindless_refs: AtomicU32::new(0),
            view_records_written_format,
            pressure_tracked: AtomicBool::new(false),
            eviction_reloads: AtomicU8::new(0),
            sampler_owned: AtomicBool::new(false),
            has_host_storage: AtomicBool::new(true),
            has_unrestricted_mutable: AtomicBool::new(true),
            in_system_memory: AtomicBool::new(false),
            sysram_contents_discarded: AtomicBool::new(false),
            promote_retry_frame: AtomicU64::new(0),
            evicted_placeholder: AtomicBool::new(false),
            placeholder_contents_discarded: AtomicBool::new(false),
            superseded: AtomicU8::new(0),
            overwritten: Mutex::default(),
        });

        *tex.self_weak.write() = Arc::downgrade(&tex);
        *tex.view_storage.write() = Arc::as_ptr(&tex);

        tex
    }

    // -- Accessors --

    /// Returns the texture format.
    pub fn format(&self) -> Format {
        self.state.read().info.format_info.format
    }

    /// Returns the texture target.
    pub fn target(&self) -> Target {
        self.state.read().target
    }

    /// Returns the texture width.
    pub fn width(&self) -> i32 {
        self.state.read().width
    }

    /// Returns the texture height.
    pub fn height(&self) -> i32 {
        self.state.read().height
    }

    /// Returns the texture info.
    pub fn info(&self) -> TextureInfo {
        self.state.read().info
    }

    /// Whether anisotropic filtering can be forced.
    pub fn can_force_anisotropy(&self) -> bool {
        self.state.read().can_force_anisotropy
    }

    /// Host scale factor (lock-free).
    #[inline]
    pub fn scale_factor(&self) -> f32 {
        f32::from_bits(self.scale_factor_bits.load(Ordering::Acquire))
    }

    /// Scale mode (lock-free).
    #[inline]
    pub fn scale_mode(&self) -> TextureScaleMode {
        decode_scale_mode(self.scale_mode_mirror.load(Ordering::Acquire))
    }

    /// Whether this texture qualifies as an HMMA color RT candidate (lock-free).
    #[inline]
    #[must_use]
    pub(crate) const fn is_hmma_color_candidate(&self) -> bool {
        self.is_hmma_color_candidate
    }

    /// Most recent GPU modification sequence observed on this texture's storage.
    #[inline]
    #[must_use]
    pub(crate) fn modified_sequence(&self) -> i64 {
        if self.is_view_texture {
            return self
                .parent_storage
                .read()
                .as_deref()
                .map_or(0, Self::modified_sequence);
        }
        let group_seq = self
            .group
            .read()
            .as_deref()
            .map_or(0, TextureGroup::modified_sequence);
        group_seq.max(self.storage_modified_seq.load(Ordering::Acquire))
    }

    /// Modification sequence number at which this texture's storage last loaded data from
    /// guest memory, or `0`.
    pub(crate) fn loaded_sequence(&self) -> i64 {
        if self.is_view_texture {
            return self
                .parent_storage
                .read()
                .as_deref()
                .map_or(0, Self::loaded_sequence);
        }
        self.loaded_seq.load(Ordering::Acquire)
    }

    /// Take note that this texture's storage loads data from guest memory.
    fn note_loaded(&self) {
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                storage.note_loaded();
            }
            return;
        }
        let sequence = self.context.get_modified_sequence();
        self.loaded_seq.store(sequence, Ordering::Release);
    }

    /// Set `state.scale_mode` and publish it to lock-free readers.
    #[inline]
    fn store_scale_mode(&self, state: &mut TextureState<R>, mode: TextureScaleMode) {
        state.scale_mode = mode;
        self.scale_mode_mirror
            .store(encode_scale_mode(mode), Ordering::Release);
    }

    /// Set `state.current_data` alongside its lock-free mirror and global
    /// byte counter.
    #[inline]
    fn set_current_data(&self, state: &mut TextureState<R>, data: Option<Vec<u8>>) {
        let old_len = state.current_data.as_ref().map_or(0, Vec::len);
        let new_len = data.as_ref().map_or(0, Vec::len);
        let is_some = data.is_some();
        state.current_data = data;
        self.has_current_data.store(is_some, Ordering::Release);
        if new_len > old_len {
            current_data_add_bytes(new_len - old_len);
        } else if old_len > new_len {
            current_data_sub_bytes(old_len - new_len);
        }
    }

    /// Take `state.current_data` alongside clearing its lock-free mirror and
    /// global byte counter.
    #[inline]
    fn take_current_data(&self, state: &mut TextureState<R>) -> Option<Vec<u8>> {
        let prev = state.current_data.take();
        self.has_current_data.store(false, Ordering::Release);
        if let Some(ref buf) = prev {
            current_data_sub_bytes(buf.len());
        }
        prev
    }

    /// Releases `state.current_data` if this texture has been idle for at least
    /// `min_idle_frames` presented frames, returning the number of bytes freed.
    ///
    /// Fast-exits on the lock-free `has_current_data` atomic so textures without
    /// a comparison snapshot pay zero lock overhead.
    #[must_use]
    pub fn release_current_data_if_idle(&self, cur_frame: u64, min_idle_frames: u64) -> usize {
        if !self.has_current_data.load(Ordering::Acquire) {
            return 0;
        }
        if cur_frame.saturating_sub(self.last_used_frame()) < min_idle_frames {
            return 0;
        }
        let dropped = {
            let mut state = self.state.write();
            if cur_frame.saturating_sub(self.last_used_frame()) < min_idle_frames {
                None
            } else {
                self.take_current_data(&mut state)
            }
        };
        let len = dropped.as_ref().map_or(0, Vec::len);
        drop(dropped);
        len
    }

    /// Invalidate cached readback modification-sequence stamps after a host
    /// upload mutates the texture without advancing `modified_sequence`.
    #[inline]
    fn invalidate_linear_readback_seq(&self) {
        self.last_flushed_mod_seq.store(0, Ordering::Release);
        if self.is_linear_hint {
            let mut rb = self.readback.lock();
            rb.flushed_mod_seq = None;
            rb.written_mod_seq = None;
        }
    }

    /// Whether the texture range has been modified by unmapping.
    pub fn changed_mapping(&self) -> bool {
        self.state.read().changed_mapping
    }

    /// Whether data must always be flushed on overlap.
    pub fn always_flush_on_overlap(&self) -> bool {
        self.state.read().always_flush_on_overlap
    }

    /// Invalidated sequence number (lock-free).
    #[inline]
    pub fn invalidated_sequence(&self) -> i32 {
        self.invalidated_sequence_mirror.load(Ordering::Acquire)
    }

    /// Advance `state.invalidated_sequence` and publish it to lock-free readers.
    ///
    /// `state` has to be this texture's own state. Call this *before* bumping
    /// [`global_texture_invalidate_gen`]: a reader that sees the new generation
    /// trusts the sequence it reads next, and would otherwise keep a stale
    /// binding for good.
    #[inline]
    fn advance_invalidated_sequence(&self, state: &mut TextureState<R>) {
        state.invalidated_sequence = state.invalidated_sequence.wrapping_add(1);
        self.invalidated_sequence_mirror
            .store(state.invalidated_sequence, Ordering::Release);
    }

    /// Set `state.scale_factor` and publish it to lock-free readers.
    ///
    /// `state` has to be this texture's own state. When the host texture is
    /// replaced along with it, call this before
    /// [`Self::advance_invalidated_sequence`] (see [`Self::binding_state`]).
    #[inline]
    fn store_scale_factor(&self, state: &mut TextureState<R>, scale: f32) {
        state.scale_factor = scale;
        self.scale_factor_bits
            .store(scale.to_bits(), Ordering::Release);
    }

    /// Physical memory ranges.
    pub fn range(&self) -> MultiRange {
        self.range.read().clone()
    }

    /// Whether this texture's physical `MultiRange` equals `range`, without
    /// cloning (heap-allocating) the stored range.
    #[inline]
    #[must_use]
    pub fn range_equals(&self, range: &MultiRange) -> bool {
        *self.range.read() == *range
    }

    /// Returns `true` if any sub-range in this texture's physical `MultiRange`
    /// is unmapped (`PTE_UNMAPPED`), without cloning the range.
    #[inline]
    #[must_use]
    pub fn is_partially_mapped(&self) -> bool {
        use ryujinx_memory::range::AddressRange as _;
        let guard = self.range.read();
        (0..guard.count()).any(|i| guard.get_sub_range(i).address() == crate::memory::PTE_UNMAPPED)
    }

    /// Records the GPU page-table mapping generation stamp captured before
    /// computing this texture's physical `MultiRange`.
    #[inline]
    pub fn set_va_mapping_stamp(&self, stamp: (u64, u64, u64)) {
        self.va_stamp_remap.store(stamp.0, Ordering::Relaxed);
        self.va_stamp_l0_start.store(stamp.1, Ordering::Relaxed);
        self.va_stamp_l0_end.store(stamp.2, Ordering::Relaxed);
        self.va_stamp_valid.store(true, Ordering::Release);
    }

    /// Returns the recorded GPU page-table mapping generation stamp, if valid.
    #[inline]
    #[must_use]
    pub(crate) fn va_mapping_stamp(&self) -> Option<(u64, u64, u64)> {
        if !self.va_stamp_valid.load(Ordering::Acquire) {
            return None;
        }
        Some((
            self.va_stamp_remap.load(Ordering::Relaxed),
            self.va_stamp_l0_start.load(Ordering::Relaxed),
            self.va_stamp_l0_end.load(Ordering::Relaxed),
        ))
    }

    /// Clears `changed_mapping` after a caller compared the live GPU page table
    /// at this texture's `gpu_address` with its physical range and found them
    /// equal, making the texture eligible for the O(1) lookup path again.
    ///
    /// Safe against a concurrent unmap: that thread bumps the page-table
    /// generations after this point (so any stamp recorded here stops matching)
    /// and then sets `changed_mapping` again from [`Self::update_pool_mappings`].
    pub(crate) fn note_mapping_verified(&self) {
        if self.changed_mapping() {
            self.state.write().changed_mapping = false;
        }
    }

    /// Returns `true` if `memory_manager`'s GPU VA page-table mapping over this
    /// texture's `[gpu_address, gpu_address + size)` is guaranteed unchanged
    /// since [`set_va_mapping_stamp`](Self::set_va_mapping_stamp) was recorded.
    #[inline]
    #[must_use]
    pub fn is_va_mapping_unchanged(&self, memory_manager: &crate::memory::MemoryManager) -> bool {
        if !self.va_stamp_valid.load(Ordering::Acquire) {
            return false;
        }
        let stamp = (
            self.va_stamp_remap.load(Ordering::Relaxed),
            self.va_stamp_l0_start.load(Ordering::Relaxed),
            self.va_stamp_l0_end.load(Ordering::Relaxed),
        );
        memory_manager.is_va_mapping_unchanged(self.info().gpu_address, self.size(), stamp)
    }

    /// First layer index within the parent storage texture (`0` for root textures).
    #[inline]
    #[must_use]
    pub(crate) const fn first_layer(&self) -> i32 {
        self.first_layer
    }

    /// First mipmap level index within the parent storage texture (`0` for root textures).
    #[inline]
    #[must_use]
    pub(crate) const fn first_level(&self) -> i32 {
        self.first_level
    }

    /// Records a verified secondary GPU VA alias mapping stamp so future fast lookups
    /// at `gpu_va` bypass `get_physical_regions` in O(1).
    #[inline]
    pub(crate) fn set_alias_va_mapping_stamp(&self, gpu_va: u64, stamp: (u64, u64, u64)) {
        if gpu_va == 0 {
            return;
        }
        let s = self.alias_va_stamp_seq.load(Ordering::Relaxed);
        self.alias_va_stamp_seq
            .store(s.wrapping_add(1), Ordering::Release);
        self.alias_va_gpu_addr.store(gpu_va, Ordering::Relaxed);
        self.alias_va_remap.store(stamp.0, Ordering::Relaxed);
        self.alias_va_l0_start.store(stamp.1, Ordering::Relaxed);
        self.alias_va_l0_end.store(stamp.2, Ordering::Relaxed);
        self.alias_va_stamp_seq
            .store(s.wrapping_add(2), Ordering::Release);
    }

    /// Clears the secondary alias VA mapping stamp on unmap/remap.
    #[inline]
    fn clear_alias_va_mapping_stamp(&self) {
        if self.alias_va_gpu_addr.load(Ordering::Relaxed) == 0 {
            return;
        }
        let s = self.alias_va_stamp_seq.load(Ordering::Relaxed);
        self.alias_va_stamp_seq
            .store(s.wrapping_add(1), Ordering::Release);
        self.alias_va_gpu_addr.store(0, Ordering::Relaxed);
        self.alias_va_stamp_seq
            .store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free check for whether `gpu_va` matches this texture's cached secondary
    /// alias VA stamp and remains un-remapped in `memory_manager`.
    #[inline]
    #[must_use]
    fn is_alias_va_mapping_unchanged(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
    ) -> bool {
        if gpu_va == 0 {
            return false;
        }
        let s0 = self.alias_va_stamp_seq.load(Ordering::Acquire);
        if (s0 & 1) != 0 {
            return false;
        }
        let alias_va = self.alias_va_gpu_addr.load(Ordering::Relaxed);
        if alias_va != gpu_va {
            return false;
        }
        let stamp = (
            self.alias_va_remap.load(Ordering::Relaxed),
            self.alias_va_l0_start.load(Ordering::Relaxed),
            self.alias_va_l0_end.load(Ordering::Relaxed),
        );
        fence(Ordering::Acquire);
        if self.alias_va_stamp_seq.load(Ordering::Relaxed) != s0 {
            return false;
        }
        memory_manager.is_va_mapping_unchanged(gpu_va, self.size(), stamp)
    }

    /// Lock-free O(1) proof that `[gpu_va, gpu_va + self.size())` still maps to
    /// this texture's physical range (given `memory_manager.translate(gpu_va) == first_pa`).
    ///
    /// Covers:
    /// 1. Primary `gpu_address` with its own valid VA stamp or unchanged parent storage span,
    /// 2. Cached secondary alias VA stamp (`alias_va_gpu_addr == gpu_va`),
    /// 3. Single-4 KiB-page textures where `first_pa == range.base_address()`, and
    /// 4. Sub-layer/sub-level views whose `[gpu_va, gpu_va + size)` is a contiguous
    ///    sub-slice of an unchanged single-range parent storage texture.
    #[inline]
    #[must_use]
    pub(crate) fn is_va_mapping_unchanged_for_address(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
        first_pa: u64,
    ) -> bool {
        if self.changed_mapping() {
            return false;
        }
        let own_va = self.info().gpu_address;
        if own_va == gpu_va {
            if self.is_va_mapping_unchanged(memory_manager) {
                return true;
            }
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_deref() {
                    if !storage.changed_mapping() && storage.is_va_mapping_unchanged(memory_manager)
                    {
                        let s_va = storage.info().gpu_address;
                        if gpu_va >= s_va
                            && gpu_va.saturating_sub(s_va).saturating_add(self.size())
                                <= storage.size()
                        {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        if self.is_alias_va_mapping_unchanged(memory_manager, gpu_va) {
            return true;
        }
        let self_range = self.range.read();
        if self_range.base_address() != first_pa {
            return false;
        }
        let sz = self.size();
        if self_range.count() == 1 && (first_pa & 0xFFF).saturating_add(sz) <= 0x1000 {
            return true;
        }
        if self.is_view_texture && self_range.count() == 1 {
            drop(self_range);
            if let Some(storage) = self.parent_storage.read().as_deref() {
                if !storage.changed_mapping() && storage.is_va_mapping_unchanged(memory_manager) {
                    let storage_range = storage.range.read();
                    if storage_range.count() == 1 {
                        let s_va = storage.info().gpu_address;
                        if gpu_va >= s_va {
                            let delta = gpu_va - s_va;
                            if delta.saturating_add(sz) <= storage.size()
                                && storage_range.base_address().saturating_add(delta) == first_pa
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Layer size in bytes.
    pub const fn layer_size(&self) -> i32 {
        self.size_info.layer_size
    }

    /// Total texture size in bytes (exact 64-bit size for multi-GiB sparse textures).
    pub const fn size(&self) -> u64 {
        self.size_info.total_size_u64
    }

    /// Actual host GPU backing allocation size in bytes (`0` for views,
    /// buffer textures, or before host allocation).
    #[inline]
    #[must_use]
    pub fn host_memory_size(&self) -> u64 {
        self.host_memory_bytes.load(Ordering::Acquire)
    }

    /// Byte size used for VRAM cache accounting: prefers the real host GPU
    /// allocation size (capturing ASTC expansion/BC7 compression and scaling)
    /// and falls back to guest [`Self::size`] when no host image exists yet.
    #[inline]
    #[must_use]
    pub fn cache_accounting_size(&self) -> u64 {
        // Buffer textures are views over `BufferCache` storage and own no memory.
        if self.is_view_texture || self.is_buffer_hint || self.is_sparse_virtual() {
            return 0;
        }
        let host = self.host_memory_bytes.load(Ordering::Acquire);
        if host > 0 { host } else { self.size() }
    }

    /// Whether the current host texture backing resides in GPU-accessible
    /// non-`DEVICE_LOCAL` system memory rather than dedicated GPU VRAM.
    #[inline]
    #[must_use]
    pub fn is_in_system_memory(&self) -> bool {
        self.in_system_memory.load(Ordering::Acquire)
    }

    /// Whether this texture's host backing image has been replaced in-place
    /// with a tiny `1x1x1` placeholder (`0` VRAM + `0` extra host RAM) by
    /// [`Self::evict_to_placeholder`].
    #[inline]
    #[must_use]
    pub fn is_evicted_placeholder(&self) -> bool {
        self.evicted_placeholder.load(Ordering::Acquire)
    }

    /// Change what [`Self::is_evicted_placeholder`] returns, and count it unless this is a
    /// view, which only follows its storage.
    fn set_evicted_placeholder(&self, is_placeholder: bool) {
        let was_placeholder = self
            .evicted_placeholder
            .swap(is_placeholder, Ordering::AcqRel);
        if self.is_view_texture || was_placeholder == is_placeholder {
            return;
        }
        if is_placeholder {
            EVICTED_PLACEHOLDERS.fetch_add(1, Ordering::AcqRel);
        } else {
            EVICTED_PLACEHOLDERS.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Whether this texture's root storage was explicitly marked superseded by
    /// an incompatible overlapping texture.
    #[inline]
    #[must_use]
    pub(crate) fn is_marked_superseded(&self) -> bool {
        if !self.is_view_texture {
            return self.superseded.load(Ordering::Acquire) & SUPERSEDED_ALL != 0;
        }
        self.parent_storage
            .read()
            .as_deref()
            .is_some_and(Self::is_marked_superseded)
    }

    /// Mark this texture's root storage as superseded so Tier-0 placeholder
    /// eviction can reclaim its VRAM without flushing stale bytes.
    #[inline]
    pub(crate) fn mark_superseded(&self) {
        if !self.is_view_texture {
            if self.superseded.load(Ordering::Relaxed) & SUPERSEDED_ALL == 0 {
                self.superseded.fetch_or(SUPERSEDED_ALL, Ordering::Release);
            }
            return;
        }
        if let Some(storage) = self.parent_storage.read().as_deref() {
            storage.mark_superseded();
        }
    }

    /// Clear the superseded flag on this texture's root storage once it is modified, and
    /// what [`Self::note_overwritten`] noted.
    #[inline]
    pub(crate) fn clear_superseded(&self) {
        if !self.is_view_texture {
            if self.superseded.load(Ordering::Relaxed) != 0 {
                self.superseded.store(0, Ordering::Release);
            }
            return;
        }
        if let Some(storage) = self.parent_storage.read().as_deref() {
            storage.clear_superseded();
        }
    }

    /// Clear the superseded flag on this storage texture once it is reused or promoted
    /// back to full-res VRAM. That does not make its content newer than that of others.
    fn unmark_superseded(&self) {
        if self.superseded.load(Ordering::Relaxed) & SUPERSEDED_ALL != 0 {
            self.superseded
                .fetch_and(!SUPERSEDED_ALL, Ordering::Release);
        }
    }

    /// Take note that a newer texture at `other` owns the guest memory it shares with the
    /// storage of this one. Flushing no longer writes to that until the GPU modifies the
    /// storage again.
    ///
    /// Returns whether all of its memory has newer data by now, so that there is nothing to
    /// flush.
    pub(crate) fn note_overwritten(&self, other: &MultiRange) -> bool {
        if self.is_view_texture {
            let storage = self.parent_storage.read().clone();
            return storage.is_some_and(|storage| storage.note_overwritten(other));
        }
        let mut overwritten = self.overwritten.lock();
        if self.superseded.load(Ordering::Acquire) & SUPERSEDED_PARTS == 0 {
            overwritten.clear();
        }
        let range = self.range.read();
        overwritten.add_overlap(&range, other);
        if overwritten.is_empty() {
            return false;
        }
        self.superseded
            .fetch_or(SUPERSEDED_PARTS, Ordering::Release);
        overwritten.cover(&range)
    }

    /// The guest memory of the storage that [`Self::note_overwritten`] noted since the GPU
    /// last modified it.
    pub(super) fn overwritten_ranges(&self) -> AddressRanges {
        if self.is_view_texture {
            let storage = self.parent_storage.read();
            return storage
                .as_ref()
                .map(|storage| storage.overwritten_ranges())
                .unwrap_or_default();
        }
        if self.superseded.load(Ordering::Acquire) & SUPERSEDED_PARTS == 0 {
            return AddressRanges::default();
        }
        self.overwritten.lock().clone()
    }

    /// Byte size currently occupying `DEVICE_LOCAL` VRAM (`0` once the texture
    /// has been demoted in-place to GPU-accessible system memory or evicted to
    /// a `1x1x1` placeholder).
    #[inline]
    #[must_use]
    pub fn vram_accounting_size(&self) -> u64 {
        if self.is_in_system_memory() || self.is_evicted_placeholder() {
            0
        } else {
            self.cache_accounting_size()
        }
    }

    #[inline]
    pub(crate) fn set_cached_accounting_size(&self, bytes: u64) {
        self.cached_accounting_bytes.store(bytes, Ordering::Release);
    }

    #[inline]
    pub(crate) fn take_cached_accounting_size(&self) -> u64 {
        self.cached_accounting_bytes.swap(0, Ordering::AcqRel)
    }

    /// Stamp the GPU sequence number at which this texture was last used.
    #[inline]
    pub fn touch_used_seq(&self, seq: i32) {
        if self.last_used_seq.load(Ordering::Relaxed) != seq {
            self.last_used_seq.store(seq, Ordering::Relaxed);
        }
    }

    /// Last GPU sequence number at which this texture was bound/used.
    #[inline]
    #[must_use]
    pub fn last_used_seq(&self) -> i32 {
        self.last_used_seq.load(Ordering::Relaxed)
    }

    /// Stamp the presented frame number at which this texture was last used.
    ///
    /// Using a view also stamps its root storage: only storage textures are
    /// tracked by the VRAM budgets, and they must not look idle while sampled
    /// exclusively through views.
    #[inline]
    pub fn touch_used_frame(&self, frame: u64) {
        if self.last_used_frame.load(Ordering::Relaxed) != frame {
            self.last_used_frame.store(frame, Ordering::Relaxed);
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_ref() {
                    if storage.last_used_frame.load(Ordering::Relaxed) != frame {
                        storage.last_used_frame.store(frame, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// Last presented frame number at which this texture was bound/lifted/sampled.
    #[inline]
    #[must_use]
    pub fn last_used_frame(&self) -> u64 {
        self.last_used_frame.load(Ordering::Relaxed)
    }

    /// Stamp the presented frame number at which a direct bindless array with this
    /// texture was last bound, including its root storage like [`Self::touch_used_frame`].
    #[inline]
    pub(crate) fn touch_direct_bind_frame(&self, frame: u64) {
        if self.last_direct_bind_frame.load(Ordering::Relaxed) != frame {
            self.last_direct_bind_frame.store(frame, Ordering::Relaxed);
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_ref() {
                    storage.touch_direct_bind_frame(frame);
                }
            }
        }
    }

    /// Last presented frame number at which this texture was used, or could have been
    /// through a direct bindless array.
    #[inline]
    #[must_use]
    pub(crate) fn last_reachable_frame(&self) -> u64 {
        self.last_used_frame()
            .max(self.last_direct_bind_frame.load(Ordering::Relaxed))
    }

    /// Returns `true` if this texture uses a guest ASTC compressed format.
    #[inline]
    #[must_use]
    pub const fn is_astc(&self) -> bool {
        self.is_astc_format
    }

    /// Whether ASTC data of this texture is re-encoded to BC7 for the host.
    #[inline]
    #[must_use]
    pub fn recompresses_astc(&self) -> bool {
        self.recompress_astc.load(Ordering::Relaxed)
    }

    /// Choose whether ASTC data of this texture is re-encoded to BC7. Has to be
    /// called before the host texture is created, whose format depends on it.
    pub(crate) fn set_recompress_astc(&self, recompress: bool) {
        debug_assert!(!self.host_texture_present());
        self.recompress_astc.store(recompress, Ordering::Relaxed);
    }

    /// How many levels at the start of the guest texture the host texture does not have,
    /// to save VRAM. Level 0 of the host texture is the guest level with this number.
    ///
    /// For a view, these are the ones missing of its own levels. If that is all of them,
    /// its host texture has the first level that the storage does have instead.
    #[inline]
    #[must_use]
    pub fn dropped_mips(&self) -> u8 {
        self.dropped_mips.load(Ordering::Relaxed)
    }

    /// Choose how many levels to leave out of the host texture. Has to be called before
    /// that is created. A storage texture has to keep at least one.
    pub(crate) fn set_dropped_mips(&self, mips: u8) {
        debug_assert!(!self.host_texture_present());
        self.dropped_mips.store(mips, Ordering::Relaxed);
    }

    /// For a view of this storage from the guest level `first_level` on, returns the level
    /// of the host texture it starts at, and its own [`Self::dropped_mips`].
    fn host_view_start(&self, first_level: i32) -> (i32, u8) {
        let dropped = self.dropped_mips();
        let host_first_level = first_level.saturating_sub(i32::from(dropped)).max(0);
        let first_level = u8::try_from(first_level.max(0)).unwrap_or(u8::MAX);
        (host_first_level, dropped.saturating_sub(first_level))
    }

    /// The create info of a host texture for `info`, the guest info of this texture, at
    /// `scale`.
    fn host_create_info(&self, info: &TextureInfo, scale: f32) -> TextureCreateInfo {
        get_create_info_with_recompression_and_mip_drop(
            info,
            self.context.capabilities(),
            scale,
            self.recompresses_astc(),
            self.dropped_mips(),
        )
    }

    /// How often this texture was evicted under VRAM pressure and loaded again soon
    /// after, by which it has proven to be needed more often than it seems.
    #[inline]
    pub(crate) fn eviction_reloads(&self) -> u8 {
        self.eviction_reloads.load(Ordering::Relaxed)
    }

    pub(crate) fn set_eviction_reloads(&self, reloads: u8) {
        self.eviction_reloads.store(reloads, Ordering::Relaxed);
    }

    /// Mark this texture as tracked for VRAM pressure eviction, or not. Returns
    /// the previous state.
    pub(crate) fn set_pressure_tracked(&self, tracked: bool) -> bool {
        self.pressure_tracked.swap(tracked, Ordering::Relaxed)
    }

    /// Mark this texture as created for sampling.
    pub(crate) fn mark_sampler_owned(&self) {
        self.sampler_owned.store(true, Ordering::Relaxed);
    }

    /// Whether this texture was created for sampling.
    #[must_use]
    pub(crate) fn is_sampler_owned(&self) -> bool {
        self.sampler_owned.load(Ordering::Relaxed)
    }

    /// What the current host texture supports.
    fn host_caps(&self) -> TextureHostCaps {
        TextureHostCaps {
            force_storage_usage: self.has_host_storage.load(Ordering::Relaxed),
            force_unrestricted_mutable: self.has_unrestricted_mutable.load(Ordering::Relaxed),
            prefer_system_memory: false,
        }
    }

    /// Remember what `host`, the new host texture, supports.
    fn store_host_caps(&self, host: &R::Texture) {
        self.has_host_storage
            .store(host.has_storage_usage(), Ordering::Relaxed);
        self.has_unrestricted_mutable
            .store(host.has_unrestricted_views(), Ordering::Relaxed);
        self.in_system_memory
            .store(host.is_system_memory(), Ordering::Release);
    }

    /// Demotes this root texture's backing host image in-place from `DEVICE_LOCAL`
    /// VRAM to GPU-accessible system memory while keeping the texture live in all
    /// pools and bindless descriptor tables (updating views and notifying owning
    /// pools via O(swapped) host-swap deltas so descriptors point at the
    /// system-RAM `VkImageView`).
    ///
    /// - When `discard_contents` is `true`, skips the GPU-to-GPU copy (contents
    ///   are provably dead), records `sysram_contents_discarded` so a later
    ///   promotion back to VRAM skips the `PCIe` copy as well, and — only if
    ///   `downscale_to_1x` is `true` and currently scaled (`scale_factor > 1.0 &&
    ///   scale_mode == Scaled`) — allocates the replacement at `1.0x`.
    /// - When `discard_contents` is `false`, preserves all mip levels and layers
    ///   via async GPU-to-GPU `old_host.copy_to(&new_host, 0, 0)` with zero CPU
    ///   stall, and never changes `scale_factor` or `scale_mode`.
    ///
    /// Returns the number of `DEVICE_LOCAL` VRAM bytes freed, or `0` if skipped
    /// or unsupported by the backend.
    pub fn demote_to_system_memory(&self, discard_contents: bool, downscale_to_1x: bool) -> u64 {
        if self.is_view_texture
            || self.is_disposed()
            || self.is_buffer_texture()
            || self.is_sparse_virtual()
            || self.is_actively_bound()
            || self.is_in_system_memory()
            || self.is_evicted_placeholder()
        {
            return 0;
        }
        let vram_bytes = self.vram_accounting_size();
        if vram_bytes == 0 {
            return 0;
        }

        let (old_textures, scale_mode, scale) = {
            let mut state = self.state.write();
            if self.is_disposed()
                || self.is_actively_bound()
                || self.is_in_system_memory()
                || self.is_evicted_placeholder()
            {
                return 0;
            }
            let Some(old_host) = state.host_texture.as_ref() else {
                return 0;
            };
            let downscale = discard_contents
                && downscale_to_1x
                && state.scale_factor > 1.0
                && state.scale_mode == TextureScaleMode::Scaled;
            let target_scale = if downscale { 1.0 } else { state.scale_factor };
            let create_info = self.host_create_info(&state.info, target_scale);
            let caps = TextureHostCaps {
                prefer_system_memory: true,
                ..self.host_caps()
            };
            let new_host = self.context.renderer().create_texture_with_caps(
                create_info,
                self.is_sampler_owned(),
                caps,
            );
            if !new_host.is_system_memory() {
                drop(state);
                ryujinx_graphics_gal::Texture::release(&new_host);
                return 0;
            }
            if discard_contents {
                self.set_last_written_format(&mut state, None);
            } else {
                old_host.copy_to(&new_host, 0, 0);
            }
            self.set_current_data(&mut state, None);
            self.sysram_contents_discarded
                .store(discard_contents, Ordering::Release);
            if downscale {
                self.store_scale_factor(&mut state, 1.0);
                self.store_scale_mode(&mut state, TextureScaleMode::Eligible);
                self.host_memory_bytes
                    .store(compute_host_memory_bytes(&create_info), Ordering::Release);
            }
            let old_textures = self.replace_host_texture(&mut state, new_host);
            (old_textures, state.scale_mode, state.scale_factor)
        };
        if discard_contents {
            self.forget_whole_upload();
            self.discard_superseded_gpu_modified();
        }
        for old in old_textures {
            ryujinx_graphics_gal::Texture::release(&old);
        }
        self.update_views(scale_mode, scale, true);
        vram_bytes
    }

    /// Clears `sysram_contents_discarded` on this texture's backing storage
    /// (propagating to `parent_storage` for views) once fresh pixel contents
    /// are written while in system memory, ensuring a later promotion back to
    /// VRAM copies those newly written contents.
    #[inline]
    pub(crate) fn clear_sysram_contents_discarded(&self) {
        if !self.is_view_texture {
            if self.sysram_contents_discarded.load(Ordering::Relaxed) {
                self.sysram_contents_discarded
                    .store(false, Ordering::Release);
            }
            return;
        }
        if let Some(storage) = self.parent_storage.read().as_deref() {
            if storage.sysram_contents_discarded.load(Ordering::Relaxed) {
                storage
                    .sysram_contents_discarded
                    .store(false, Ordering::Release);
            }
        }
    }

    /// Whether any child view of this storage requires a 6-layer cubemap
    /// placeholder backing image. Must be called without holding `self.state`.
    fn has_cubemap_child_view(&self) -> bool {
        self.views
            .read()
            .iter()
            .any(|v| matches!(v.target(), Target::Cubemap | Target::CubemapArray))
    }

    /// Build a `1x1x1` (or `1x1x6` for cubemaps) placeholder create info
    /// matching `(format, target/view_type, aspect, samples, swizzle)` of `info`.
    fn placeholder_create_info(
        &self,
        info: &TextureInfo,
        need_cube_layers: bool,
    ) -> TextureCreateInfo {
        let mut ci = self.host_create_info(info, 1.0);
        ci.width = 1;
        ci.height = 1;
        ci.levels = 1;
        ci.depth =
            if need_cube_layers || matches!(ci.target, Target::Cubemap | Target::CubemapArray) {
                6
            } else {
                1
            };
        ci
    }

    /// Replaces this root texture's backing host image in-place with a tiny
    /// `1x1x1` placeholder (~4 KiB VRAM, **0 bytes** of extra host system RAM)
    /// while keeping `!is_disposed()`, pool ownership, `last_used_frame`, and
    /// bindless descriptors intact via `update_views()` -> `push_host_swap()` ->
    /// `process_host_swaps()` -> `direct_deltas`.
    ///
    /// - When `discard_contents` is `true` (provably superseded/dead contents),
    ///   discards GPU-modified tracking without readback and records
    ///   `placeholder_contents_discarded` so a later [`Self::ensure_vram_resident`]
    ///   skips restoring dead bytes from guest DRAM.
    /// - When `discard_contents` is `false`, ensures any live GPU-modified pixels
    ///   are safely flushed back to guest DRAM (using async eviction readback when
    ///   eligible) before stubbing; returns `0` without mutating the texture if
    ///   the texture cannot be safely restored (e.g. MSAA or non-restorable).
    ///
    /// Returns the number of `DEVICE_LOCAL` VRAM bytes freed, or `0` if skipped.
    pub fn evict_to_placeholder(&self, discard_contents: bool) -> u64 {
        self.evict_to_placeholder_with_policy(discard_contents, true)
    }

    /// Variant of [`Self::evict_to_placeholder`] where `allow_sync_gpu_flush`
    /// controls whether a live GPU-modified texture (`!discard_contents`) that
    /// would require a GPU readback (`flush_if_modified`) may flush immediately
    /// or must return `0` (deferring the flush to frame-boundary proactive
    /// demotion at `present()`).
    pub fn evict_to_placeholder_with_policy(
        &self,
        discard_contents: bool,
        allow_sync_gpu_flush: bool,
    ) -> u64 {
        if self.is_view_texture
            || self.is_disposed()
            || self.is_buffer_texture()
            || self.is_sparse_virtual()
            || self.is_actively_bound()
            || self.is_evicted_placeholder()
            || self.is_in_system_memory()
        {
            return 0;
        }
        let vram_bytes = self.vram_accounting_size();
        if vram_bytes == 0 {
            return 0;
        }
        if !discard_contents {
            if self.info().samples() > 1 {
                return 0;
            }
            if self.is_gpu_modified() {
                if !self.is_restorable() {
                    return 0;
                }
                if !self.check_modified(false) || !self.clean_slices().is_empty() {
                    if !allow_sync_gpu_flush {
                        return 0;
                    }
                    let _flush_src = FlushSourceScope::enter(FlushSource::VramEvict);
                    self.synchronize_dependents();
                    self.flush_if_modified();
                }
            } else if self.has_deferred_copies() {
                return 0;
            }
        }

        // Read `self.views` before acquiring `self.state.write()` to preserve
        // lock ordering.
        let need_cube_layers = self.has_cubemap_child_view();

        let (old_textures, scale_mode, scale) = {
            let mut state = self.state.write();
            if self.is_disposed()
                || self.is_actively_bound()
                || self.is_evicted_placeholder()
                || self.is_in_system_memory()
                || state.host_texture.is_none()
            {
                return 0;
            }
            let placeholder_ci = self.placeholder_create_info(&state.info, need_cube_layers);
            let caps = self.host_caps();
            let new_host = self.context.renderer().create_texture_with_caps(
                placeholder_ci,
                self.is_sampler_owned(),
                caps,
            );
            self.set_current_data(&mut state, None);
            if discard_contents {
                self.set_last_written_format(&mut state, None);
            }
            self.placeholder_contents_discarded
                .store(discard_contents, Ordering::Release);
            self.set_evicted_placeholder(true);
            let mut old_textures = self.replace_host_texture(&mut state, new_host);
            // Release any 1x staging textures even when scaled so no secondary
            // full-res image remains pinned in VRAM.
            old_textures.extend(state.flush_host_texture.take());
            old_textures.extend(state.set_host_texture.take());
            (old_textures, state.scale_mode, state.scale_factor)
        };
        if discard_contents {
            self.forget_whole_upload();
            self.discard_superseded_gpu_modified();
        }
        for old in old_textures {
            ryujinx_graphics_gal::Texture::release(&old);
        }
        self.update_views(scale_mode, scale, true);
        vram_bytes
    }

    /// Promotes a texture currently backed by GPU-accessible system memory or a
    /// `1x1x1` evicted placeholder back into full-resolution `DEVICE_LOCAL` VRAM
    /// (e.g. before binding as an active color/depth render target, copy target,
    /// storage image, explicit sampler, or CPU upload). Fast lock-free exit when
    /// already VRAM-resident.
    ///
    /// When `discard` is `true`, skips copying contents from the old image (for
    /// sysram) or restoring guest DRAM contents (for placeholders).
    /// Returns `true` if the host backing image was restored to full-res VRAM.
    #[inline]
    pub fn ensure_vram_resident(&self, discard: bool) -> bool {
        if !self.is_in_system_memory() && !self.is_evicted_placeholder() {
            return false;
        }
        self.promote_to_vram_slow(discard)
    }

    /// Load this texture again if only a placeholder is left of it, for the direct
    /// bindless arrays that use it. Returns whether it was.
    ///
    /// Arrays that were bound before still hold the placeholder, so this counts for
    /// [`host_promotion_count`].
    pub(crate) fn restore_placeholder(&self) -> bool {
        if !self.is_evicted_placeholder() {
            return false;
        }
        self.synchronize_memory();
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        if self.is_evicted_placeholder() {
            return false;
        }
        HOST_PROMOTIONS.set(HOST_PROMOTIONS.get().wrapping_add(1));
        true
    }

    /// Whether it is worth allocating VRAM for this texture, which is in system memory.
    /// Without headroom for it, that would only fail or evict others.
    fn can_attempt_promotion(&self) -> bool {
        let frame = self.context.frame_number();
        if frame < self.promote_retry_frame.load(Ordering::Relaxed) {
            return false;
        }
        let renderer = self.context.renderer();
        let (used_mib, budget_mib) = renderer.vram_usage_mib();
        if budget_mib == 0 {
            return true;
        }
        let headroom = (budget_mib.saturating_sub(used_mib) * 1024 * 1024)
            .saturating_add(renderer.vram_suballocator_free_bytes());
        if headroom >= self.cache_accounting_size() {
            return true;
        }
        // Asking is cheap, but there are many binds per frame.
        self.promote_retry_frame.store(frame + 1, Ordering::Relaxed);
        false
    }

    #[cold]
    fn promote_to_vram_slow(&self, discard: bool) -> bool {
        if self.is_view_texture {
            if let Some(parent) = self.parent_storage.read().clone() {
                let promoted = parent.ensure_vram_resident(discard);
                if promoted {
                    self.touch_used_frame(self.context.frame_number());
                    self.touch_used_seq(self.context.sequence_number());
                }
                return promoted;
            }
            return false;
        }
        if self.is_disposed()
            || self.is_buffer_texture()
            || self.is_sparse_virtual()
            || (!self.is_in_system_memory() && !self.is_evicted_placeholder())
        {
            return false;
        }
        // Placeholders have to be replaced in any case.
        if !self.is_evicted_placeholder() && !self.can_attempt_promotion() {
            return false;
        }

        let (old_textures, scale_mode, scale, was_placeholder, needs_guest_restore) = {
            let mut state = self.state.write();
            let was_placeholder = self.is_evicted_placeholder();
            let was_sysram = self.is_in_system_memory();
            if self.is_disposed() || (!was_placeholder && !was_sysram) {
                return false;
            }
            let Some(old_host) = state.host_texture.as_ref() else {
                return false;
            };
            let caps = self.host_caps();
            let create_info = self.host_create_info(&state.info, state.scale_factor);
            let new_host =
                self.context
                    .renderer()
                    .create_texture_with_caps(create_info, false, caps);
            if !was_placeholder && new_host.is_system_memory() {
                drop(state);
                ryujinx_graphics_gal::Texture::release(&new_host);
                self.promote_retry_frame.store(
                    self.context.frame_number() + PROMOTE_RETRY_FRAMES,
                    Ordering::Relaxed,
                );
                return false;
            }
            let needs_guest_restore = if was_placeholder {
                self.set_evicted_placeholder(false);
                let was_discarded = self
                    .placeholder_contents_discarded
                    .swap(false, Ordering::AcqRel);
                !discard && !was_discarded
            } else {
                let skip_copy =
                    discard || self.sysram_contents_discarded.swap(false, Ordering::AcqRel);
                if !skip_copy {
                    old_host.copy_to(&new_host, 0, 0);
                }
                false
            };
            let old_textures = self.replace_host_texture(&mut state, new_host);
            (
                old_textures,
                state.scale_mode,
                state.scale_factor,
                was_placeholder,
                needs_guest_restore,
            )
        };
        for old in old_textures {
            ryujinx_graphics_gal::Texture::release(&old);
        }
        self.update_views(scale_mode, scale, true);
        self.unmark_superseded();
        self.touch_used_frame(self.context.frame_number());
        self.touch_used_seq(self.context.sequence_number());
        if was_placeholder {
            self.bump_bindless_store_gen_if_exposed();
            if needs_guest_restore {
                let range = self.range();
                flush_pending_async_evictions_overlapping(
                    &self.physical_memory,
                    &self.context,
                    &range,
                );
                self.synchronize_full();
            }
        }
        true
    }

    /// Make sure that the host texture can be bound as a storage image if
    /// `need_storage`, and that its views can have any format with texels of the same
    /// size if `need_unrestricted_mutable`.
    ///
    /// Host textures start without either where that lets the hardware compress them.
    /// One that turns out to need more is replaced with a copy, together with all of its
    /// views. As it keeps what it had, this happens at most twice per texture.
    ///
    /// Only call this on the GPU thread, before anything is recorded that uses the host
    /// texture, and without holding guards of this texture, its storage or their views.
    #[inline]
    pub fn ensure_host_capabilities(&self, need_storage: bool, need_unrestricted_mutable: bool) {
        if (!need_storage || self.has_host_storage.load(Ordering::Relaxed))
            && (!need_unrestricted_mutable || self.has_unrestricted_mutable.load(Ordering::Relaxed))
        {
            return;
        }
        self.promote_host_texture(need_storage, need_unrestricted_mutable);
    }

    #[cold]
    fn promote_host_texture(&self, need_storage: bool, need_unrestricted_mutable: bool) {
        let parent = self.parent_storage.read().clone();
        if let Some(parent) = parent {
            parent.ensure_host_capabilities(need_storage, need_unrestricted_mutable);
            return;
        }

        let need_cube_layers = self.is_evicted_placeholder() && self.has_cubemap_child_view();
        let (old_textures, scale_mode, scale) = {
            let mut state = self.state.write();
            let old_caps = self.host_caps();
            let caps = TextureHostCaps {
                force_storage_usage: old_caps.force_storage_usage || need_storage,
                force_unrestricted_mutable: old_caps.force_unrestricted_mutable
                    || need_unrestricted_mutable,
                prefer_system_memory: false,
            };
            let Some(old_host) = state.host_texture.as_ref().filter(|_| caps != old_caps) else {
                return;
            };
            let is_placeholder = self.is_evicted_placeholder();
            let create_info = if is_placeholder {
                self.placeholder_create_info(&state.info, need_cube_layers)
            } else {
                self.host_create_info(&state.info, state.scale_factor)
            };
            let new_host = self.context.renderer().create_texture_with_caps(
                create_info,
                self.is_sampler_owned(),
                caps,
            );
            if !is_placeholder
                && (!self.is_in_system_memory()
                    || !self.sysram_contents_discarded.swap(false, Ordering::AcqRel))
            {
                old_host.copy_to(&new_host, 0, 0);
            }
            let old_textures = self.replace_host_texture(&mut state, new_host);
            (old_textures, state.scale_mode, state.scale_factor)
        };
        HOST_PROMOTIONS.set(HOST_PROMOTIONS.get().wrapping_add(1));
        for old in old_textures {
            old.release();
        }
        self.update_views(scale_mode, scale, true);
    }

    /// Replace the host texture with `new_host`, which has the scale that is set in
    /// `state`, this texture's own state. Returns the textures to release.
    fn replace_host_texture(
        &self,
        state: &mut TextureState<R>,
        new_host: R::Texture,
    ) -> Vec<R::Texture> {
        let is_sysram = new_host.is_system_memory();
        self.store_host_caps(&new_host);
        if !is_sysram {
            self.sysram_contents_discarded
                .store(false, Ordering::Release);
        }
        let mut old_textures: Vec<R::Texture> = Vec::new();
        old_textures.extend(state.host_texture.replace(new_host));
        self.host_texture_present_fast
            .store(true, Ordering::Release);
        old_textures.extend(state.array_view_texture.take());
        old_textures.extend(
            state
                .format_view_textures
                .drain(..)
                .map(|(_, _, view)| view),
        );
        if (state.scale_factor - 1.0).abs() <= f32::EPSILON {
            old_textures.extend(state.flush_host_texture.take());
            old_textures.extend(state.set_host_texture.take());
        }
        self.advance_invalidated_sequence(state);
        bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
        let (has_owners, any_dead_owner) = {
            let owners = self.pool_owners.read();
            let mut any_dead = false;
            for owner in owners.iter() {
                if let Some(inv) = owner.invalidator.upgrade() {
                    inv.push_host_swap(owner.id);
                } else {
                    any_dead = true;
                }
            }
            (!owners.is_empty(), any_dead)
        };
        let needs_oob_gen = if has_owners {
            any_dead_owner
        } else {
            // Root textures never directly installed in a pool only carry
            // `in_direct_bindless` because a child view is pooled; `update_views`
            // notifies every child view's live pool owners via `push_host_swap`.
            self.is_view_texture
                || *self.had_pool_owner.read()
                || !self.has_live_pool_owner_in_family()
        };
        if self.is_direct_bindless() && needs_oob_gen {
            bump_direct_bindless_oob_dispose_gen();
        }
        old_textures
    }

    /// Make the views of this storage follow its scale mode and scale, and its host
    /// texture if that was replaced.
    fn update_views(&self, scale_mode: TextureScaleMode, scale: f32, is_host_replaced: bool) {
        let views: Vec<Arc<Self>> = self.views.read().clone();
        let is_placeholder = self.is_evicted_placeholder();
        for view in views {
            let new_host = if is_host_replaced {
                let mut create_info = view.host_create_info(&view.info(), scale);
                let (host_first_level, _) = self.host_view_start(view.first_level);
                let (v_first_layer, v_first_level) = if is_placeholder {
                    create_info.width = 1;
                    create_info.height = 1;
                    create_info.levels = 1;
                    create_info.depth = match create_info.target {
                        Target::Cubemap | Target::CubemapArray => 6,
                        _ => 1,
                    };
                    (0, 0)
                } else {
                    (view.first_layer, host_first_level)
                };
                self.with_host_texture(|host| {
                    host.map(|h| h.create_view(create_info, v_first_layer, v_first_level))
                })
            } else {
                None
            };
            let old_textures = {
                let mut state = view.state.write();
                view.store_scale_factor(&mut state, scale);
                view.store_scale_mode(&mut state, scale_mode);
                if is_host_replaced {
                    view.set_evicted_placeholder(is_placeholder);
                }
                new_host.map_or_else(Vec::new, |host| view.replace_host_texture(&mut state, host))
            };
            for old in old_textures {
                old.release();
            }
        }
    }

    /// The host format of a view of this texture that has the guest format `format`.
    ///
    /// A raw one (e.g. `Astc4x4Unorm`) is translated through `to_host_compatible_format`,
    /// so that desktop GPUs without native ASTC get a compatible `Bc7Unorm` or
    /// `R8G8B8A8Unorm` view.
    fn host_view_format(&self, format: Format) -> Format {
        let mut info = self.info();
        info.format_info.format = format;
        texture_compatibility::to_host_compatible_format(
            &info,
            self.context.capabilities(),
            self.recompresses_astc(),
        )
        .format
    }

    /// Whether a view with the host format `format` needs a host texture with
    /// unrestricted views.
    fn is_cross_class_view(&self, format: Format) -> bool {
        !format.is_same_or_srgb_twin(self.make_create_info().format)
    }

    /// Make sure that the host texture can have views with the host format `format`. See
    /// [`Self::ensure_host_capabilities`] for when to call this.
    fn ensure_views_of(&self, format: Format) {
        if !self.has_unrestricted_mutable.load(Ordering::Relaxed)
            && self.is_cross_class_view(format)
        {
            self.ensure_host_capabilities(false, true);
        }
    }

    /// The guest format that a storage image binding which declares `format_info` views
    /// this texture with, or `None` to keep that of the texture.
    pub(crate) fn storage_format_override(&self, format_info: &FormatInfo) -> Option<Format> {
        let tex_fmt = self.info().format_info;
        // sRGB twins count as different: storing to the UNORM one does not encode.
        (format_info.bytes_per_pixel != 0
            && format_info.bytes_per_pixel == tex_fmt.bytes_per_pixel
            && format_info.format != tex_fmt.format)
            .then_some(format_info.format)
    }

    /// Process-unique non-zero texture identity (never reused, ABA-proof).
    #[inline]
    #[must_use]
    pub(crate) const fn uid(&self) -> u64 {
        self.uid
    }

    /// Marks this texture as having been recorded into a settled stage weak
    /// cache so [`Drop`] invalidates settled ways if dropped without
    /// [`Self::dispose`].
    #[inline]
    pub(crate) fn mark_ever_settled(&self) {
        if !self.ever_settled.load(Ordering::Relaxed) {
            self.ever_settled.store(true, Ordering::Release);
        }
        self.mark_cached_in_bindings();
    }

    /// Record that this texture has been observed by a non-direct binding path
    /// (L1/L1.5/L2/ring/indirect array/settled cache), so its disposal must
    /// advance [`global_texture_invalidate_gen`].
    #[inline]
    pub(crate) fn mark_cached_in_bindings(&self) {
        if !self.cached_in_bindings.load(Ordering::Relaxed) {
            self.cached_in_bindings.store(true, Ordering::Release);
        }
    }

    /// [`Self::ensure_host_capabilities`] for a storage image binding which declares
    /// `format_info`.
    pub(crate) fn prepare_storage_binding(&self, format_info: &FormatInfo) {
        let caps = self.host_caps();
        if caps.force_storage_usage && caps.force_unrestricted_mutable {
            return;
        }
        let is_cross_class = self
            .storage_format_override(format_info)
            .is_some_and(|format| self.is_cross_class_view(self.host_view_format(format)));
        self.ensure_host_capabilities(true, is_cross_class);
    }

    /// Like [`Self::prepare_storage_binding`] when `fmt_override` was already
    /// computed (e.g. cached in `L2ImageCache`), avoiding locking `self.state`
    /// to recompute `storage_format_override` when no override is needed.
    #[inline]
    pub(crate) fn prepare_storage_binding_with_override(&self, fmt_override: Option<Format>) {
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        let caps = self.host_caps();
        if caps.force_storage_usage && (caps.force_unrestricted_mutable || fmt_override.is_none()) {
            return;
        }
        let is_cross_class = fmt_override
            .is_some_and(|format| self.is_cross_class_view(self.host_view_format(format)));
        self.ensure_host_capabilities(true, is_cross_class);
    }

    /// [`Self::ensure_host_capabilities`] of both textures for a host copy to `dst`.
    /// Between multisample and other color textures, that is a draw or dispatch that
    /// accesses the texels as integers.
    pub(crate) fn prepare_host_copy_to(&self, dst: &Self) {
        let src_info = self.info();
        let dst_samples = dst.info().samples();
        if src_info.samples() != dst_samples && !src_info.format_info.format.is_depth_or_stencil() {
            self.ensure_host_capabilities(false, true);
            dst.ensure_host_capabilities(dst_samples == 1, true);
        }
    }

    /// Whether the current content could be loaded again from guest memory after
    /// [`Self::flush_if_modified`], so that dropping the host texture loses nothing.
    #[must_use]
    pub fn is_restorable(&self) -> bool {
        let info = self.info();
        if !texture_compatibility::can_texture_flush(
            &info,
            self.context.capabilities(),
            self.recompresses_astc(),
        ) {
            return false;
        }
        // What a pending copy is going to write is not in guest memory.
        if self.has_deferred_copies() && info.get_slices() * info.levels > 1 {
            return false;
        }
        // GPU data is not flushed over newer CPU writes, nor next to them if both are
        // tracked together.
        !(self.is_gpu_modified()
            && self.check_modified(false)
            && !self.with_group(Self::tracks_single_slices).unwrap_or(false))
    }

    /// Returns `true` if this is a `Target::TextureBuffer` texture (lock-free).
    #[inline]
    #[must_use]
    pub const fn is_buffer_texture(&self) -> bool {
        self.is_buffer_hint
    }

    /// Returns `true` while this `Target::TextureBuffer` is parked in
    /// `TextureCache::tbo_reuse`.
    #[inline]
    #[must_use]
    pub(crate) fn is_in_tbo_reuse_cache(&self) -> bool {
        self.in_tbo_reuse_cache.load(Ordering::Acquire)
    }

    /// Updates whether this `Target::TextureBuffer` is parked in
    /// `TextureCache::tbo_reuse`.
    #[inline]
    pub(crate) fn set_in_tbo_reuse_cache(&self, in_cache: bool) {
        self.in_tbo_reuse_cache.store(in_cache, Ordering::Release);
    }

    /// Whether this native sparse virtual texture is currently parked in
    /// `TextureCache::sparse_reuse`.
    #[inline]
    #[must_use]
    pub(crate) fn is_in_sparse_reuse_cache(&self) -> bool {
        self.in_sparse_reuse_cache.load(Ordering::Acquire)
    }

    /// Marks or clears whether this native sparse virtual texture is parked in
    /// `TextureCache::sparse_reuse`.
    #[inline]
    pub(crate) fn set_in_sparse_reuse_cache(&self, in_cache: bool) {
        self.in_sparse_reuse_cache
            .store(in_cache, Ordering::Release);
    }

    /// Returns the last validated host `VkBufferView` backing state for this
    /// `Target::TextureBuffer`, or `None` if no host buffer view is live.
    #[inline]
    #[must_use]
    pub(crate) fn tbo_backing(&self) -> Option<TextureTboBacking> {
        if !self.is_buffer_hint || !self.host_texture_present() {
            return None;
        }
        self.tbo_backing.lock().clone()
    }

    /// Records or clears the validated host `VkBufferView` backing state for
    /// this `Target::TextureBuffer`.
    #[inline]
    pub(crate) fn set_tbo_backing(&self, backing: Option<TextureTboBacking>) {
        if self.is_buffer_hint {
            *self.tbo_backing.lock() = backing;
        }
    }

    /// Reads `(scale_factor, invalidated_sequence)` without locking.
    ///
    /// The two are not read as one unit, but a change in between is never
    /// missed: writers publish the scale first and the sequence last, while this
    /// reads them the other way around. The pair is therefore either consistent
    /// or carries an outdated sequence, which the next comparison rejects.
    #[inline]
    #[must_use]
    pub(crate) fn binding_state(&self) -> (f32, i32) {
        let invalidated_sequence = self.invalidated_sequence();
        (self.scale_factor(), invalidated_sequence)
    }

    /// Mark this texture (and its root storage, if a view) as referenced by a
    /// direct-from-pool bindless table.
    #[inline]
    pub fn mark_direct_bindless(&self) {
        if !self.in_direct_bindless.load(Ordering::Relaxed) {
            self.in_direct_bindless.store(true, Ordering::Release);
            if self.is_view_texture {
                if let Some(storage) = self.parent_storage.read().as_ref() {
                    storage.in_direct_bindless.store(true, Ordering::Release);
                }
            }
        }
    }

    /// The [`dirty_bucket`] of this texture. Constant for its whole life.
    #[inline]
    #[must_use]
    pub(crate) fn dirty_bucket(&self) -> u16 {
        dirty_bucket(&self.sync_flags)
    }

    /// Whether [`Self::synchronize_memory`] has something to do. That can be the case
    /// even right after calling it, while the source of a deferred copy is bound.
    #[inline]
    #[must_use]
    pub(crate) fn needs_synchronize(&self) -> bool {
        self.sync_flags.load(Ordering::Acquire) != 0
    }

    /// Whether this texture (or its parent storage, for a view) participates in
    /// any GPU-to-GPU alias copy link that can queue deferred copies without
    /// advancing [`global_texture_cpu_dirty_gen`].
    #[inline]
    #[must_use]
    pub(crate) fn has_copy_links_fast(&self) -> bool {
        if self.is_view_texture {
            self.parent_storage
                .read()
                .as_ref()
                .is_some_and(|s| s.has_copy_links.load(Ordering::Acquire))
        } else {
            self.has_copy_links.load(Ordering::Acquire)
        }
    }

    /// Whether this texture (or its parent storage, for a view) has ever had a
    /// deferred GPU copy queued onto it.
    #[inline]
    #[must_use]
    pub(crate) fn ever_gpu_deferred_fast(&self) -> bool {
        if self.is_view_texture {
            self.parent_storage
                .read()
                .as_ref()
                .is_some_and(|s| s.ever_gpu_deferred.load(Ordering::Acquire))
        } else {
            self.ever_gpu_deferred.load(Ordering::Acquire)
        }
    }

    /// Whether this texture belongs to the static sampler-only partition in
    /// `DirtyTextureFilter` (isolated from GPU deferred-copy / RT / storage-write
    /// dirty-bucket bumps).
    #[inline]
    #[must_use]
    pub(crate) fn is_sampler_only_dirty_candidate(&self) -> bool {
        let root_sampler_owned = if self.is_view_texture {
            self.parent_storage
                .read()
                .as_ref()
                .is_some_and(|s| s.is_sampler_owned())
        } else {
            self.is_sampler_owned()
        };
        root_sampler_owned
            && !self.ever_gpu_deferred_fast()
            && !self.has_copy_links_fast()
            && !self.is_gpu_modified()
            && !self.has_deferred_copies()
    }

    /// Increments the live direct-from-pool bindless array reference count on
    /// this texture (and its root storage, if a view), ensuring dirty/OOB
    /// notification flags stay armed while pinned.
    #[inline]
    pub(crate) fn inc_direct_bindless_ref(&self) {
        self.direct_bindless_refs.fetch_add(1, Ordering::AcqRel);
        if !self.in_direct_bindless.load(Ordering::Relaxed) {
            self.in_direct_bindless.store(true, Ordering::Release);
        }
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_ref() {
                storage.direct_bindless_refs.fetch_add(1, Ordering::AcqRel);
                if !storage.in_direct_bindless.load(Ordering::Relaxed) {
                    storage.in_direct_bindless.store(true, Ordering::Release);
                }
            }
        }
    }

    /// Decrements the live direct-from-pool bindless array reference count on
    /// this texture (and its root storage, if a view) with saturating guard.
    #[inline]
    pub(crate) fn dec_direct_bindless_ref(&self) {
        Self::dec_atomic_u32_saturating(&self.direct_bindless_refs);
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_ref() {
                Self::dec_atomic_u32_saturating(&storage.direct_bindless_refs);
            }
        }
    }

    #[inline]
    fn dec_atomic_u32_saturating(counter: &AtomicU32) {
        let mut cur = counter.load(Ordering::Acquire);
        while cur > 0 {
            match counter.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Current live reference count across direct-from-pool bindless arrays.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn direct_bindless_ref_count(&self) -> u32 {
        self.direct_bindless_refs.load(Ordering::Acquire)
    }

    /// Whether any live direct-from-pool bindless array currently references
    /// this texture (or one of its child views).
    #[inline]
    #[must_use]
    pub(crate) fn is_direct_bindless_pinned(&self) -> bool {
        self.direct_bindless_refs.load(Ordering::Acquire) > 0
    }

    /// Whether this texture is referenced by a direct-from-pool bindless table.
    #[inline]
    #[must_use]
    pub fn is_direct_bindless(&self) -> bool {
        self.in_direct_bindless.load(Ordering::Acquire)
            || self.direct_bindless_refs.load(Ordering::Acquire) > 0
    }

    /// Whether this texture is managed as a native sparse virtual texture.
    #[inline]
    #[must_use]
    pub const fn is_sparse_virtual(&self) -> bool {
        self.sparse_vt.is_some()
    }

    /// Synchronize any newly mapped, remapped, DMA-written, GPU-alias-modified,
    /// or CPU-written sparse tiles into the backing Vulkan sparse image in place.
    pub fn sync_sparse(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_mod_pas: &[(u64, u64)],
        flush_pa_range: &mut impl FnMut(u64, u64),
    ) {
        let Some(ref sparse_mtx) = self.sparse_vt else {
            return;
        };
        let enable_recompression = self.recompresses_astc();
        let failed = self
            .state
            .read()
            .host_texture
            .as_ref()
            .map(ryujinx_graphics_gal::Texture::take_failed_sparse_regions)
            .unwrap_or_default();
        let SparseChanges { unmapped, uploads } = {
            let mut sparse = sparse_mtx.lock();
            sparse.retry_failed_uploads(&failed);
            sparse.sync(
                memory_manager,
                self.context.capabilities(),
                enable_recompression,
                gpu_mod_pas,
                flush_pa_range,
            )
        };
        if !unmapped.is_empty() {
            let state = self.state.read();
            if let Some(ref host) = state.host_texture {
                host.unbind_sparse_regions(unmapped);
            }
        }
        if !uploads.is_empty() {
            let regions: Vec<(i32, i32, Rectangle<i32>, Vec<u8>)> = uploads
                .into_iter()
                .map(|(layer, level, rect, data)| (layer, level, rect, data.into_vec()))
                .collect();
            let state = self.state.read();
            if let Some(ref host) = state.host_texture {
                host.upload_sparse_regions(regions);
            }
        }
    }

    /// Record a DMA write over `[gpu_va, gpu_va + size)` if it overlaps this
    /// sparse virtual texture's GPU VA span.
    pub fn mark_sparse_va_dirty(&self, gpu_va: u64, size: u64) {
        if let Some(ref sparse_mtx) = self.sparse_vt {
            sparse_mtx.lock().mark_dma_va_dirty(gpu_va, size);
        }
    }

    /// Return `(gpu_va, pa)` pairs for mapped contiguous 64 KiB pages of a sparse texture.
    pub fn sparse_mapped_pas(&self) -> Vec<(u64, u64)> {
        self.sparse_vt
            .as_ref()
            .map_or_else(Vec::new, |m| m.lock().mapped_page_pas())
    }

    /// Whether this is a view (has a different storage texture).
    pub fn is_view(&self) -> bool {
        let storage = *self.view_storage.read();
        !std::ptr::eq(storage, std::ptr::from_ref(self))
    }

    /// Whether this texture has child views.
    pub fn has_views(&self) -> bool {
        !self.views.read().is_empty()
    }

    /// Whether a pool has ever owned this texture.
    pub fn had_pool_owner(&self) -> bool {
        *self.had_pool_owner.read()
    }

    /// Reference to the GPU context.
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Reference to the host texture.
    pub fn host_texture(&self) -> Option<R::Texture>
    where
        R::Texture: Clone,
    {
        self.state.read().host_texture.clone()
    }

    /// Whether a host (backend) texture has been allocated. Does not require
    /// `R::Texture: Clone` (unlike [`host_texture`](Self::host_texture)).
    #[inline]
    pub fn host_texture_present(&self) -> bool {
        self.host_texture_present_fast.load(Ordering::Acquire)
    }

    /// [`Self::invalidated_sequence`] of the current host texture, or `None` if
    /// there is no host texture.
    #[inline]
    #[must_use]
    pub fn host_texture_sequence(&self) -> Option<i32> {
        let seq = self.invalidated_sequence();
        self.host_texture_present().then_some(seq)
    }

    /// Run `f` with a reference to the host texture (or `None` if not yet
    /// allocated), holding the state read-lock for the call. This is how the
    /// binding layer passes the host texture to the backend pipeline without
    /// requiring `R::Texture: Clone` (the host texture is owned by the cache).
    pub fn with_host_texture<T>(&self, f: impl FnOnce(Option<&R::Texture>) -> T) -> T {
        let state = self.state.read();
        f(state.host_texture.as_ref())
    }

    /// Run `f` with a host texture view matching `target`, creating and caching
    /// an array/non-array view when `target` differs from this texture's target
    /// but has compatible dimensionality (e.g. `Texture2D` <-> `Texture2DArray`,
    /// `Cubemap` <-> `CubemapArray`). Mirrors C# `Texture.GetTargetTexture`.
    pub fn with_target_host_texture<T>(
        &self,
        target: Target,
        f: impl FnOnce(Option<&R::Texture>) -> T,
    ) -> T {
        {
            let state = self.state.read();
            if let Ok(host) = Self::ready_host_texture(&state, target, None) {
                return f(host);
            }
        }

        let mut state = self.state.write();
        if state.target == target {
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            return f(state.host_texture.as_ref());
        }
        if state.array_view_texture.is_some() && state.array_view_target == target {
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            return f(state.array_view_texture.as_ref());
        }
        if state.array_view_texture.is_none()
            && Self::is_same_dimensions_target(state.info.target, target)
        {
            if let Some(host) = state.host_texture.as_ref() {
                let mut create_info = self.host_create_info(&state.info, state.scale_factor);
                if self.is_evicted_placeholder() {
                    create_info.width = 1;
                    create_info.height = 1;
                    create_info.levels = 1;
                }
                create_info.target = target;
                create_info.depth = match target {
                    Target::Cubemap | Target::CubemapArray => 6,
                    _ => 1,
                };
                let view = ryujinx_graphics_gal::Texture::create_view(host, create_info, 0, 0);
                state.array_view_texture = Some(view);
                state.array_view_target = target;
                // Downgrade before invoking `f` so closures that read `texture.info()`
                // or `texture.range()` can never self-deadlock on `self.state`.
                let state = parking_lot::RwLockWriteGuard::downgrade(state);
                return f(state.array_view_texture.as_ref());
            }
        }
        drop(state);
        f(None)
    }

    /// The host texture (view) `state` has for `target` and `format_override`, if
    /// there can be one. Fails if a view has to be created for it first.
    fn ready_host_texture(
        state: &TextureState<R>,
        target: Target,
        format_override: Option<Format>,
    ) -> Result<Option<&R::Texture>, NeedsView> {
        let format_override = format_override.filter(|&fmt| fmt != state.info.format_info.format);
        if let Some(override_fmt) = format_override {
            if let Some(view) = Self::format_view(state, target, override_fmt) {
                return Ok(Some(view));
            }
        } else {
            if state.target == target {
                return Ok(state.host_texture.as_ref());
            }
            if state.array_view_texture.is_some() && state.array_view_target == target {
                return Ok(state.array_view_texture.as_ref());
            }
        }
        let can_create = state.host_texture.is_some()
            && ((format_override.is_some() && state.target == target)
                || Self::is_same_dimensions_target(state.info.target, target));
        if can_create { Err(NeedsView) } else { Ok(None) }
    }

    /// The format-override view of `state` for `target` and `format`, if it exists.
    fn format_view(state: &TextureState<R>, target: Target, format: Format) -> Option<&R::Texture> {
        state
            .format_view_textures
            .iter()
            .find(|&&(view_target, view_fmt, _)| view_target == target && view_fmt == format)
            .map(|(_, _, view)| view)
    }

    /// Read guard for the host texture that
    /// [`Self::with_target_and_format_host_texture`] passes for the same
    /// arguments, letting a caller hand several textures to the backend at once.
    ///
    /// Never waits, so that it is safe to call while holding guards of other
    /// textures (or of this one). Returns `None` if the state is locked for
    /// writing, a view has to be created first, or there is no host texture.
    pub(crate) fn try_target_host_guard(
        &self,
        target: Target,
        format_override: Option<Format>,
    ) -> Option<MappedRwLockReadGuard<'_, R::Texture>> {
        let state = self.state.try_read_recursive()?;
        RwLockReadGuard::try_map(state, |state| {
            Self::ready_host_texture(state, target, format_override)
                .ok()
                .flatten()
        })
        .ok()
    }

    /// Like [`with_target_host_texture`](Self::with_target_host_texture), but
    /// also honors an optional host [`Format`] override (for example, when a
    /// Maxwell sampler clears its sRGB bit while sampling an sRGB texture
    /// descriptor, matching C# `TexturePool.GetForBinding`).
    pub fn with_target_and_format_host_texture<T>(
        &self,
        target: Target,
        format_override: Option<Format>,
        f: impl FnOnce(Option<&R::Texture>) -> T,
    ) -> T {
        let Some(override_fmt) = format_override else {
            return self.with_target_host_texture(target, f);
        };
        {
            let state = self.state.read();
            if let Ok(host) = Self::ready_host_texture(&state, target, format_override) {
                return f(host);
            }
        }

        let host_override_fmt = self.host_view_format(override_fmt);
        self.ensure_views_of(host_override_fmt);

        let mut old_view: Option<R::Texture> = None;
        let result = {
            let mut state = self.state.write();
            if state.info.format_info.format == override_fmt {
                drop(state);
                return self.with_target_host_texture(target, f);
            }
            if Self::format_view(&state, target, override_fmt).is_none() {
                if let Some(host) = state.host_texture.as_ref() {
                    let mut create_info = self.host_create_info(&state.info, state.scale_factor);
                    if self.is_evicted_placeholder() {
                        create_info.width = 1;
                        create_info.height = 1;
                        create_info.levels = 1;
                        create_info.depth = match target {
                            Target::Cubemap | Target::CubemapArray => 6,
                            _ => 1,
                        };
                    }
                    create_info.format = host_override_fmt;
                    if state.target != target {
                        create_info.target = target;
                        create_info.depth = match target {
                            Target::Cubemap | Target::CubemapArray => 6,
                            _ => 1,
                        };
                    }
                    let view = ryujinx_graphics_gal::Texture::create_view(host, create_info, 0, 0);
                    if state.format_view_textures.len() >= MAX_FORMAT_VIEWS {
                        old_view = Some(state.format_view_textures.remove(0).2);
                        // Whoever has it bound has to bind it again.
                        self.advance_invalidated_sequence(&mut state);
                        bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
                        if self.in_direct_bindless.load(Ordering::Acquire) {
                            bump_direct_bindless_oob_dispose_gen();
                        }
                    }
                    state
                        .format_view_textures
                        .push((target, override_fmt, view));
                }
            }
            let state = parking_lot::RwLockWriteGuard::downgrade(state);
            f(Self::format_view(&state, target, override_fmt))
        };
        if let Some(old) = old_view {
            ryujinx_graphics_gal::Texture::release(&old);
        }
        result
    }

    /// A read guard mapped to the host texture, or `None` if no host texture
    /// has been allocated. Unlike [`with_host_texture`](Self::with_host_texture)
    /// this lets a caller collect host-texture references from *several*
    /// textures at once (e.g. all bound render targets) and pass them to the
    /// backend pipeline in a single call, without requiring `R::Texture: Clone`.
    pub fn host_texture_guard(&self) -> Option<MappedRwLockReadGuard<'_, R::Texture>> {
        RwLockReadGuard::try_map(self.state.read(), |s| s.host_texture.as_ref()).ok()
    }

    // -- Reference counting --

    /// Increments the reference count.
    pub fn increment_reference_count(&self) {
        self.reference_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a [`TexturePool`] slot owning a reference to this texture and
    /// increments its reference count (mirrors C#
    /// `Texture.IncrementReferenceCount(TexturePool, int, ulong)`).
    pub(crate) fn increment_pool_reference(
        &self,
        pool_address: u64,
        id: i32,
        gpu_address: u64,
        invalidator: Weak<TexturePoolInvalidator>,
    ) {
        *self.had_pool_owner.write() = true;
        self.pool_owners.write().push(TexturePoolOwner {
            pool_address,
            id,
            gpu_address,
            invalidator,
        });
        self.reference_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Removes a specific `(pool_address, id)` owner record (if still present)
    /// and decrements the reference count (mirrors C#
    /// `Texture.DecrementReferenceCount(TexturePool, int)`).
    pub(crate) fn decrement_pool_reference(&self, pool_address: u64, id: i32) -> bool {
        self.decrement_pool_reference_inner(pool_address, id, false)
    }

    /// Variant of [`Self::decrement_pool_reference`] called exclusively by
    /// `TexturePool`'s own descriptor-replacement sync path (which has already
    /// recorded the slot in `direct_dirty_slots` and bumped the pool sequence).
    ///
    /// When the texture was exposed *only* in direct-from-pool bindless arrays
    /// and never observed by single-slot/L1/L1.5/L2/ring/indirect/settled caches,
    /// disposing it avoids busting `global_texture_invalidate_gen` and
    /// `DIRECT_BINDLESS_OOB_DISPOSE_GEN`.
    pub(crate) fn decrement_pool_reference_from_pool_sync(
        &self,
        pool_address: u64,
        id: i32,
    ) -> bool {
        self.decrement_pool_reference_inner(pool_address, id, true)
    }

    fn decrement_pool_reference_inner(
        &self,
        pool_address: u64,
        id: i32,
        from_pool_sync: bool,
    ) -> bool {
        let was_direct = {
            let mut owners = self.pool_owners.write();
            if let Some(pos) = owners
                .iter()
                .position(|o| o.pool_address == pool_address && o.id == id)
            {
                owners.swap_remove(pos);
            }
            if owners.is_empty() {
                self.in_direct_bindless.swap(false, Ordering::AcqRel)
            } else {
                self.in_direct_bindless.load(Ordering::Acquire)
            }
        };
        self.decrement_reference_count_inner(from_pool_sync, was_direct)
    }

    /// Removes all pool-owner entries belonging to `pool_address` (used when an
    /// evicted `TexturePool` is disposed), clearing `in_direct_bindless` once no
    /// live pool owns this texture so VRAM pressure eviction can reclaim it.
    pub(crate) fn clear_pool_owners_for(&self, pool_address: u64) {
        let mut owners = self.pool_owners.write();
        owners.retain(|o| o.pool_address != pool_address);
        if owners.is_empty() {
            self.in_direct_bindless.store(false, Ordering::Release);
        }
    }

    /// Forcibly queues removal of this texture from every pool slot that
    /// references it and bumps `invalidated_sequence` so cached bindless arrays
    /// refresh (mirrors C# `Texture.RemoveFromPools`).
    pub fn remove_from_pools(&self) {
        let owners = std::mem::take(&mut *self.pool_owners.write());
        let was_direct = self.in_direct_bindless.swap(false, Ordering::AcqRel);
        let owners_empty = owners.is_empty();
        let mut any_dead_owner = false;
        for owner in owners {
            if let Some(inv) = owner.invalidator.upgrade() {
                inv.push(owner.id);
            } else {
                any_dead_owner = true;
            }
        }
        let mut state = self.state.write();
        self.advance_invalidated_sequence(&mut state);
        bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
        let needs_oob_gen = any_dead_owner
            || (owners_empty
                && (self.is_view_texture
                    || *self.had_pool_owner.read()
                    || self.views.read().is_empty()));
        if was_direct && needs_oob_gen {
            bump_direct_bindless_oob_dispose_gen();
        }
    }

    /// [`Self::remove_from_pools`] for this storage texture and all of its views,
    /// each of which keeps the host image alive.
    pub(crate) fn remove_family_from_pools(&self) {
        for view in self.child_views() {
            view.remove_from_pools();
        }
        self.remove_from_pools();
    }

    /// The views created over this storage texture.
    pub(crate) fn child_views(&self) -> Vec<Arc<Self>> {
        self.views.read().clone()
    }

    /// Returns `true` if this texture or any live child view currently has at
    /// least one live `TexturePool` owner.
    #[must_use]
    pub fn has_live_pool_owner_in_family(&self) -> bool {
        if self.is_view_texture {
            if let Some(parent) = self.parent_storage.read().clone() {
                return parent.has_live_pool_owner_in_family();
            }
        }
        if !self.pool_owners.read().is_empty() {
            return true;
        }
        self.views
            .read()
            .iter()
            .any(|v| !v.is_disposed() && !v.pool_owners.read().is_empty())
    }

    /// Release the 1x staging textures of a resolution-scaled texture if they were
    /// not needed for `min_idle_frames` frames, and return their size in bytes.
    ///
    /// They only hold data during an upload or a flush and are created again on
    /// demand, so this never loses content.
    pub(crate) fn release_idle_staging(&self, cur_frame: u64, min_idle_frames: u64) -> u64 {
        if cur_frame.saturating_sub(self.staging_used_frame.load(Ordering::Relaxed))
            < min_idle_frames
        {
            return 0;
        }
        {
            let state = self.state.read();
            if state.flush_host_texture.is_none() && state.set_host_texture.is_none() {
                return 0;
            }
        }
        let (staging, info) = {
            let mut state = self.state.write();
            (
                [
                    state.flush_host_texture.take(),
                    state.set_host_texture.take(),
                ],
                state.info,
            )
        };
        let create_info = self.host_create_info(&info, 1.0);
        let mut released = 0u64;
        for texture in staging.into_iter().flatten() {
            ryujinx_graphics_gal::Texture::release(&texture);
            released = released.saturating_add(compute_host_memory_bytes(&create_info));
        }
        released
    }

    /// Note that a 1x staging texture is about to be used.
    fn touch_staging(&self) {
        self.staging_used_frame
            .store(self.context.frame_number(), Ordering::Relaxed);
    }

    /// Called from non-GPU threads when any physical pages backing this texture
    /// are being unmapped/remapped (mirrors C# `Texture.Unmapped`).
    pub fn unmapped(&self, unmap_range: &MultiRange) {
        self.va_stamp_valid.store(false, Ordering::Release);
        self.clear_alias_va_mapping_stamp();
        if self.is_buffer_hint {
            *self.tbo_backing.lock() = None;
        }
        {
            let mut state = self.state.write();
            state.changed_mapping = true;
            self.advance_invalidated_sequence(&mut state);
        }
        bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
        if self.in_direct_bindless.load(Ordering::Acquire) {
            bump_direct_bindless_oob_dispose_gen();
        }
        if !self.is_view() {
            self.clear_gpu_modified_fast();
            let _ = self.with_group(|g| {
                g.unmapped();
                g.clear_modified_range(unmap_range);
            });
        }
    }

    /// Queue a mapping check for every pool slot that references this texture
    /// after a GPU VA unmap/remap completes (mirrors C#
    /// `Texture.UpdatePoolMappings`).
    ///
    /// The pools keep the texture when its pages turn out not to have moved.
    /// Unmapped ranges are matched by *physical* address, so remapping one
    /// sparse tile also reports every dense texture aliasing the same memory;
    /// dropping those outright would destroy, reload and (for ASTC) re-decode
    /// them on every remap.
    pub fn update_pool_mappings(&self) {
        self.state.write().changed_mapping = true;
        for owner in self.pool_owners.read().iter() {
            if let Some(inv) = owner.invalidator.upgrade() {
                inv.push_remap(owner.id);
            }
        }
    }

    /// Returns true if exactly one reference remains.
    pub fn has_one_reference(&self) -> bool {
        self.reference_count.load(Ordering::Relaxed) == 1
    }

    /// Returns the current reference count.
    pub fn reference_count(&self) -> i32 {
        self.reference_count.load(Ordering::Relaxed)
    }

    /// Returns `true` if this texture has been disposed (its reference count
    /// reached zero and host resources were released).
    pub fn is_disposed(&self) -> bool {
        self.disposed.load(Ordering::Acquire)
    }

    /// Releases all owned host texture handles (main, array-view, format-views, flush, set).
    fn release_host_textures_inner(&self, bump_global_inv: bool, bump_direct_oob: bool) {
        if self.is_buffer_hint {
            *self.tbo_backing.lock() = None;
        }
        let (host, array_view, format_views, flush_tex, set_tex) = {
            let mut state = self.state.write();
            self.host_texture_present_fast
                .store(false, Ordering::Release);
            self.in_system_memory.store(false, Ordering::Release);
            self.sysram_contents_discarded
                .store(false, Ordering::Release);
            self.set_evicted_placeholder(false);
            self.placeholder_contents_discarded
                .store(false, Ordering::Release);
            self.advance_invalidated_sequence(&mut state);
            self.set_current_data(&mut state, None);
            state.update_count = 0;
            if bump_global_inv {
                bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
            }
            if bump_direct_oob {
                bump_direct_bindless_oob_dispose_gen();
            }
            (
                state.host_texture.take(),
                state.array_view_texture.take(),
                std::mem::take(&mut state.format_view_textures),
                state.flush_host_texture.take(),
                state.set_host_texture.take(),
            )
        };
        if let Some(tex) = host {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = array_view {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        for (_, _, tex) in format_views {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = flush_tex {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
        if let Some(tex) = set_tex {
            ryujinx_graphics_gal::Texture::release(&tex);
        }
    }

    /// Unconditionally releases owned host textures and breaks all strong
    /// `Arc<Texture<R>>` ownership cycles (`views`, `parent_storage`,
    /// `copy_deps`, `group`, `pool_owners`, `sparse_vt`) during session
    /// teardown so `GpuContext` and `VulkanDevice` always drop before `exit()`.
    pub fn dispose_for_shutdown(&self) {
        let was_direct = self.in_direct_bindless.swap(false, Ordering::AcqRel);
        if self.disposed.swap(true, Ordering::AcqRel) {
            // Still break any remaining cyclic links in case a view or parent
            // was left attached when disposed via normal refcount teardown.
            self.pool_owners.write().clear();
            self.clear_gpu_modified_fast();
            *self.group.write() = None;
            self.partial_updates.lock().clear();
            {
                let mut deps = self.copy_deps.lock();
                deps.links.clear();
                deps.deferred.clear();
                self.clear_deferred_hint_locked();
                self.has_copy_links.store(false, Ordering::Release);
                self.linked_levels_mask.store(0, Ordering::Release);
                self.linked_layers_mask.store(0, Ordering::Release);
            }
            let views = std::mem::take(&mut *self.views.write());
            *self.parent_storage.write() = None;
            for view in views {
                view.dispose_for_shutdown();
            }
            return;
        }
        self.set_cache_node(None);
        let remaining_owners = std::mem::take(&mut *self.pool_owners.write());
        for owner in remaining_owners {
            if let Some(inv) = owner.invalidator.upgrade() {
                inv.push_disposed(owner.id);
            }
        }
        if let Some(ref sparse_mtx) = self.sparse_vt {
            sparse_mtx.lock().clear_all_handles();
        }
        self.release_host_textures_inner(true, was_direct);
        self.clear_gpu_modified_fast();
        *self.group.write() = None;
        self.partial_updates.lock().clear();
        {
            let mut deps = self.copy_deps.lock();
            deps.links.clear();
            deps.deferred.clear();
            self.clear_deferred_hint_locked();
            self.has_copy_links.store(false, Ordering::Release);
            self.linked_levels_mask.store(0, Ordering::Release);
            self.linked_layers_mask.store(0, Ordering::Release);
        }
        let views = std::mem::take(&mut *self.views.write());
        *self.parent_storage.write() = None;
        for view in views {
            view.dispose_for_shutdown();
        }
    }

    /// Decrements the reference count, disposing host textures and detaching
    /// from any parent view storage when it reaches zero. Returns `true` if
    /// disposed (so the cache can also drop the texture from its range index).
    /// Mirrors C# `Texture.DecrementReferenceCount`.
    pub fn decrement_reference_count(&self) -> bool {
        let was_direct = self.in_direct_bindless.load(Ordering::Acquire);
        self.decrement_reference_count_inner(false, was_direct)
    }

    /// Decrements the reference count held by `TextureCache::tbo_reuse` when
    /// promoting or LRU-evicting a standalone `Target::TextureBuffer`.
    ///
    /// All pool owners were already removed via pool sync (bumping
    /// `slot_version` and `modified_sequence_number`), so disposing an evicted
    /// dormant TBO does not need to bust `GLOBAL_TEXTURE_INVALIDATE_GEN`.
    pub(crate) fn decrement_reference_count_for_tbo_evict(&self) -> bool {
        self.decrement_reference_count_inner(true, false)
    }

    /// Decrements the reference count held by `TextureCache::sparse_reuse` when
    /// promoting, TTL-evicting, or pressure-evicting a native sparse virtual
    /// texture.
    pub(crate) fn decrement_reference_count_for_sparse_evict(&self) -> bool {
        self.decrement_reference_count_inner(true, false)
    }

    fn decrement_reference_count_inner(&self, from_pool_sync: bool, was_direct: bool) -> bool {
        let new_count = self.reference_count.fetch_sub(1, Ordering::AcqRel) - 1;
        debug_assert!(new_count >= 0, "texture reference count underflow");
        if new_count <= 0 {
            if !self.is_view() && (!self.has_tracking_dirty_fast() || !self.check_modified(false)) {
                self.synchronize_dependents();
            }
            self.disposed.store(true, Ordering::Release);
            let direct_exposed =
                was_direct || self.in_direct_bindless.swap(false, Ordering::AcqRel);
            let remaining_owners = std::mem::take(&mut *self.pool_owners.write());
            for owner in remaining_owners {
                if let Some(inv) = owner.invalidator.upgrade() {
                    inv.push_disposed(owner.id);
                }
            }
            let standalone_tbo = from_pool_sync && self.is_buffer_hint && !self.is_view_texture;
            let bump_global = !standalone_tbo
                && (!from_pool_sync
                    || !direct_exposed
                    || self.cached_in_bindings.load(Ordering::Acquire));
            let bump_direct_oob = !from_pool_sync && direct_exposed;
            if bump_global {
                bump_texture_invalidate_gen_for_bucket(self.dirty_bucket());
            }
            if bump_direct_oob {
                bump_direct_bindless_oob_dispose_gen();
            }
            if let Some(ref sparse_mtx) = self.sparse_vt {
                sparse_mtx.lock().clear_all_handles();
            }
            self.release_host_textures_inner(false, false);
            self.clear_gpu_modified_fast();
            *self.group.write() = None;
            self.partial_updates.lock().clear();
            {
                let mut deps = self.copy_deps.lock();
                deps.links.clear();
                deps.deferred.clear();
                self.clear_deferred_hint_locked();
                self.has_copy_links.store(false, Ordering::Release);
                self.linked_levels_mask.store(0, Ordering::Release);
                self.linked_layers_mask.store(0, Ordering::Release);
            }
            if let Some(parent) = self.parent_storage.write().take() {
                parent
                    .views
                    .write()
                    .retain(|v| !std::ptr::eq(Arc::as_ptr(v), std::ptr::from_ref(self)));
                let parent_direct = parent.in_direct_bindless.load(Ordering::Acquire);
                let _ = parent.decrement_reference_count_inner(from_pool_sync, parent_direct);
            }
            true
        } else {
            false
        }
    }

    /// Creates a view texture sharing this storage texture's host backing and
    /// tracking group. Mirrors C# `Texture.CreateView`.
    #[must_use]
    pub fn create_view(
        self: &Arc<Self>,
        info: TextureInfo,
        size_info: SizeInfo,
        range: MultiRange,
        first_layer: i32,
        first_level: i32,
    ) -> Option<Arc<Self>> {
        let storage = self
            .parent_storage
            .read()
            .clone()
            .unwrap_or_else(|| Arc::clone(self));
        if storage.is_evicted_placeholder() {
            storage.ensure_vram_resident(false);
        }
        let scale_factor = storage.scale_factor();
        let scale_mode = storage.scale_mode();
        let view_format_matches_storage = info.format_info.format == storage.format();
        let storage_fmt = storage.info().format_info;
        let view_fmt = info.format_info;
        let view_records_written_format = view_fmt.format != storage_fmt.format
            && view_fmt.bytes_per_pixel == storage_fmt.bytes_per_pixel
            && !view_fmt.is_compressed()
            && !storage_fmt.is_compressed()
            && !view_fmt.format.is_depth_or_stencil()
            && !storage_fmt.format.is_depth_or_stencil();
        let storage_is_linear = storage.is_linear_hint;
        let view_subresource_mask = Self::subresource_range_mask(
            storage.view_levels,
            first_layer,
            first_level,
            info.get_slices(),
            info.levels,
        )
        .unwrap_or(0);
        let view = Self::new_view(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
            range,
            first_layer,
            first_level,
            scale_factor,
            scale_mode,
            Arc::clone(&storage.sync_flags),
            view_format_matches_storage,
            view_records_written_format,
            storage_is_linear,
            view_subresource_mask,
        );
        view.set_recompress_astc(storage.recompresses_astc());
        // The create info has as many levels less as the view starts before those of the
        // host texture, so it does not go past the last one of them either.
        let (host_first_level, view_dropped_mips) = storage.host_view_start(first_level);
        view.set_dropped_mips(view_dropped_mips);
        let create_info = view.make_create_info();
        storage.ensure_views_of(create_info.format);
        let host_view = storage.with_host_texture(|host| {
            host.map(|h| {
                ryujinx_graphics_gal::Texture::create_view(
                    h,
                    create_info,
                    first_layer,
                    host_first_level,
                )
            })
        })?;
        view.store_host_caps(&host_view);
        {
            let mut state = view.state.write();
            state.host_texture = Some(host_view);
            view.host_texture_present_fast
                .store(true, Ordering::Release);
        }
        *view.view_storage.write() = Arc::as_ptr(&storage);
        *view.parent_storage.write() = Some(Arc::clone(&storage));
        storage.increment_reference_count();
        storage.views.write().push(Arc::clone(&view));
        Some(view)
    }

    // -- TextureGroup connection --

    /// Attach the texture group that tracks this storage's guest memory. Called
    /// by the texture cache once the storage texture and its group are created.
    pub fn set_group(&self, group: Box<TextureGroup<R>>) {
        *self.group.write() = Some(group);
    }

    /// Whether a texture group has been attached (directly or via view storage).
    pub fn has_group(&self) -> bool {
        if self.group.read().is_some() {
            return true;
        }
        self.parent_storage
            .read()
            .as_ref()
            .is_some_and(|p| p.group.read().is_some())
    }

    /// Run `f` with this texture's group (or its parent storage's group for
    /// view textures). Returns `None` when no group is attached.
    pub fn with_group<T>(&self, f: impl FnOnce(&TextureGroup<R>) -> T) -> Option<T> {
        if !self.is_view_texture {
            return self.group.read().as_deref().map(f);
        }
        let parent = self.parent_storage.read().clone()?;
        let guard = parent.group.read();
        guard.as_deref().map(f)
    }

    /// Discards pending guest-memory dirty state on this texture's slices (used
    /// when a render target is about to be completely overwritten/cleared,
    /// avoiding a pointless guest -> host upload). Mirrors C# `Texture.DiscardData`.
    pub fn discard_data(&self) {
        let info = self.info();
        let slices = info.get_slices();
        let levels = info.levels;
        if let Some(storage) = self.storage_texture_from_ref() {
            let mut deps = storage.copy_deps.lock();
            deps.deferred.retain(|d| {
                !(d.dst_layer >= self.first_layer
                    && d.dst_layer < self.first_layer + slices
                    && d.dst_level >= self.first_level
                    && d.dst_level < self.first_level + levels)
            });
            storage.publish_deferred_hint_locked(&deps);
            if deps.deferred.is_empty() {
                storage
                    .sync_flags
                    .fetch_and(!SYNC_FLAG_DEFERRED_COPIES, Ordering::Release);
            }
        }
        let _ = self.with_group(|g| {
            g.check_dirty_range(self.first_layer, self.first_level, slices, levels, true)
        });
    }

    /// Returns the root storage texture backing this texture (either `self` or
    /// its parent storage for views).
    #[must_use]
    pub fn storage_texture(self: &Arc<Self>) -> Arc<Self> {
        self.parent_storage
            .read()
            .clone()
            .unwrap_or_else(|| Arc::clone(self))
    }

    /// Returns the root storage texture from `&self` via the weak self-reference.
    fn storage_texture_from_ref(&self) -> Option<Arc<Self>> {
        self.parent_storage
            .read()
            .clone()
            .or_else(|| self.self_weak.read().upgrade())
    }

    /// Whether any tracking handle in this texture's group is currently marked
    /// GPU-modified.
    #[inline]
    #[must_use]
    pub fn is_gpu_modified(&self) -> bool {
        if !self.is_view_texture && self.gpu_modified_fast.load(Ordering::Acquire) {
            return true;
        }
        self.with_group(TextureGroup::any_modified).unwrap_or(false)
    }

    /// Whether this texture's storage is currently bound as a GPU write target.
    #[inline]
    #[must_use]
    pub fn is_actively_bound(&self) -> bool {
        if !self.is_view_texture {
            return self.active_bind_count.load(Ordering::Acquire) > 0;
        }
        self.parent_storage
            .read()
            .as_deref()
            .is_some_and(|s| s.active_bind_count.load(Ordering::Acquire) > 0)
    }

    /// Copies a single layer/level slice from `self`'s host texture to `dest`'s
    /// host texture on the GPU. Returns `true` if both host textures existed.
    pub fn copy_slice_to(
        &self,
        dest: &Self,
        src_layer: i32,
        dst_layer: i32,
        src_level: i32,
        dst_level: i32,
    ) -> bool {
        if std::ptr::eq(self, dest) {
            return false;
        }
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        if dest.is_evicted_placeholder() {
            dest.ensure_vram_resident(false);
        }
        dest.clear_superseded();
        // Not every caller has this reported as a modification.
        dest.forget_whole_upload();
        let host_src_level = src_level - i32::from(self.dropped_mips());
        let host_dst_level = dst_level - i32::from(dest.dropped_mips());
        if self.is_astc_format
            && dest.is_astc_format
            && (self.recompresses_astc() != dest.recompresses_astc()
                || self.dropped_mips() != dest.dropped_mips()
                || (host_src_level < 0 && host_dst_level >= 0))
        {
            // One is BC7 and the other RGBA8, which cannot be copied into each
            // other, or they do not have the same levels. The GPU never writes ASTC
            // data, so guest memory has it too.
            dest.synchronize_full();
            return true;
        }
        if host_src_level < 0 || host_dst_level < 0 {
            // `dest` does not have this level either.
            return true;
        }
        let (src_level, dst_level) = (host_src_level, host_dst_level);
        let src_scale = self.scale_factor();
        let dst_scale = dest.scale_factor();
        let src_info = self.info();
        let dst_info = dest.info();
        let src_written_fmt = self.state.read().last_written_format;
        let needs_scale_blit = (src_scale - dst_scale).abs() > f32::EPSILON
            && can_scale_blit_info(&src_info)
            && can_scale_blit_info(&dst_info)
            && src_info.format_info.format.is_depth_or_stencil()
                == dst_info.format_info.format.is_depth_or_stencil();
        if needs_scale_blit {
            let src_ci = self.host_create_info(&src_info, src_scale);
            let dst_ci = dest.host_create_info(&dst_info, dst_scale);
            let override_format = resolve_blit_format(&src_ci, &dst_ci, src_written_fmt);
            if let Some(format) = override_format {
                self.ensure_views_of(format);
                dest.ensure_views_of(format);
            }
            let eff_fmt = override_format.unwrap_or(src_ci.format);
            let linear_filter = !eff_fmt.is_depth_or_stencil() && !eff_fmt.is_int();
            let copied = self.with_host_texture(|src_host| {
                let Some(src_host) = src_host else {
                    return false;
                };
                dest.with_host_texture(|dst_host| {
                    let Some(dst_host) = dst_host else {
                        return false;
                    };
                    blit_single_slice(
                        src_host,
                        &src_ci,
                        src_layer,
                        src_level,
                        dst_host,
                        &dst_ci,
                        dst_layer,
                        dst_level,
                        linear_filter,
                        override_format,
                    );
                    true
                })
            });
            if copied {
                dest.note_host_copy_target();
                let dst_written = override_format.filter(|&f| f != dst_ci.format);
                let mut ds = dest.state.write();
                if ds.last_written_format != dst_written {
                    dest.set_last_written_format(&mut ds, dst_written);
                }
            }
            return copied;
        }
        let eff = src_written_fmt.unwrap_or(src_info.format_info.format);
        let dst_written = (eff != dst_info.format_info.format
            && src_info.format_info.bytes_per_pixel == dst_info.format_info.bytes_per_pixel
            && !eff.is_depth_or_stencil()
            && !dst_info.format_info.is_compressed())
        .then_some(eff);
        self.prepare_host_copy_to(dest);
        if (dst_scale - 1.0).abs() > f32::EPSILON {
            // A flush blits from a view with this format, but cannot promote.
            if let Some(format) = dst_written {
                dest.ensure_views_of(format);
            }
        }
        let copied = self.with_host_texture(|src_host| {
            let Some(src_host) = src_host else {
                return false;
            };
            dest.with_host_texture(|dst_host| {
                let Some(dst_host) = dst_host else {
                    return false;
                };
                ryujinx_graphics_gal::Texture::copy_to_layer(
                    src_host, dst_host, src_layer, dst_layer, src_level, dst_level,
                );
                true
            })
        });
        if copied {
            dest.note_host_copy_target();
            let mut ds = dest.state.write();
            if ds.last_written_format != dst_written {
                dest.set_last_written_format(&mut ds, dst_written);
            }
        }
        copied
    }

    /// Forgets what is known of the content of this texture and its storage after a copy
    /// to its host texture: the guest data it was loaded from, that it holds nothing of
    /// value while in system memory, and which modifications were read back.
    fn note_host_copy_target(&self) {
        self.clear_sysram_contents_discarded();
        self.forget_current_data();
        self.invalidate_linear_readback_seq();
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                storage.forget_current_data();
                storage.invalidate_linear_readback_seq();
            }
        }
    }

    /// Drops the guest data that loading this texture is compared to.
    fn forget_current_data(&self) {
        if self.has_current_data.load(Ordering::Acquire) {
            let mut state = self.state.write();
            self.set_current_data(&mut state, None);
        }
    }

    /// Copies a 1:1 rectangular subregion from `(src_layer, src_level)` of
    /// `self`'s host texture to `(dst_layer, dst_level)` of `dest`'s host
    /// texture on the GPU.
    ///
    /// Returns `false` without mutating `dest` if either texture is disposed,
    /// scaled, compressed, depth/stencil, multisampled, has dropped mips, has
    /// incompatible overlaps on `dest`, has mismatched host formats, or has
    /// out-of-bounds coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_slice_region_to(
        &self,
        dest: &Self,
        src_layer: i32,
        src_level: i32,
        src_region: Rectangle<i32>,
        dst_layer: i32,
        dst_level: i32,
        dst_region: Rectangle<i32>,
    ) -> bool {
        if std::ptr::eq(self, dest)
            || self.is_disposed()
            || dest.is_disposed()
            || self.dropped_mips() > 0
            || dest.dropped_mips() > 0
            || dest.has_deferred_copies()
            || dest
                .with_group(TextureGroup::has_incompatible_overlaps)
                .unwrap_or(true)
        {
            return false;
        }
        if src_region.width <= 0
            || src_region.height <= 0
            || src_region.width != dst_region.width
            || src_region.height != dst_region.height
        {
            return false;
        }
        let src_scale = self.scale_factor();
        let dst_scale = dest.scale_factor();
        if (src_scale - 1.0).abs() > f32::EPSILON || (dst_scale - 1.0).abs() > f32::EPSILON {
            return false;
        }
        let src_info = self.info();
        let dst_info = dest.info();
        let src_fmt = src_info.format_info;
        let dst_fmt = dst_info.format_info;
        if src_fmt.format != dst_fmt.format
            || src_fmt.is_compressed()
            || dst_fmt.is_compressed()
            || src_fmt.format.is_depth_or_stencil()
            || dst_fmt.format.is_depth_or_stencil()
            || src_info.samples_in_x != 1
            || src_info.samples_in_y != 1
            || dst_info.samples_in_x != 1
            || dst_info.samples_in_y != 1
            || !matches!(
                src_info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            || !matches!(
                dst_info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            || !(0..src_info.get_slices()).contains(&src_layer)
            || !(0..src_info.levels).contains(&src_level)
            || !(0..dst_info.get_slices()).contains(&dst_layer)
            || !(0..dst_info.levels).contains(&dst_level)
        {
            return false;
        }
        let caps = self.context.capabilities();
        if needs_host_format_conversion(src_fmt.format, src_info.target, caps)
            || needs_host_format_conversion(dst_fmt.format, dst_info.target, caps)
        {
            return false;
        }
        let src_w = (src_info.width >> src_level).max(1);
        let src_h = (src_info.height >> src_level).max(1);
        let dst_w = (dst_info.width >> dst_level).max(1);
        let dst_h = (dst_info.height >> dst_level).max(1);
        if !is_region_of(&src_region, src_w, src_h) || !is_region_of(&dst_region, dst_w, dst_h) {
            return false;
        }
        let src_ci = self.host_create_info(&src_info, 1.0);
        let dst_ci = dest.host_create_info(&dst_info, 1.0);
        if src_ci.format != dst_ci.format {
            return false;
        }
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        if dest.is_evicted_placeholder() {
            dest.ensure_vram_resident(false);
        }
        dest.clear_superseded();
        let src_ext = Extents2D::new(
            src_region.x,
            src_region.y,
            src_region.x + src_region.width,
            src_region.y + src_region.height,
        );
        let dst_ext = Extents2D::new(
            dst_region.x,
            dst_region.y,
            dst_region.x + dst_region.width,
            dst_region.y + dst_region.height,
        );
        let need_src_view = src_layer != 0 || src_level != 0;
        let need_dst_view = dst_layer != 0 || dst_level != 0;
        let copied = self.with_host_texture(|src_host| {
            let Some(src_host) = src_host else {
                return false;
            };
            dest.with_host_texture(|dst_host| {
                let Some(dst_host) = dst_host else {
                    return false;
                };
                if !need_src_view && !need_dst_view {
                    src_host.copy_to_region(dst_host, src_ext, dst_ext, false);
                    return true;
                }
                let s_view = need_src_view.then(|| {
                    let mut s_info = src_ci;
                    s_info.target = Target::Texture2D;
                    s_info.width = src_w;
                    s_info.height = src_h;
                    s_info.depth = 1;
                    s_info.levels = 1;
                    src_host.create_view(s_info, src_layer, src_level)
                });
                let d_view = need_dst_view.then(|| {
                    let mut d_info = dst_ci;
                    d_info.target = Target::Texture2D;
                    d_info.width = dst_w;
                    d_info.height = dst_h;
                    d_info.depth = 1;
                    d_info.levels = 1;
                    dst_host.create_view(d_info, dst_layer, dst_level)
                });
                let s_ref = s_view.as_ref().unwrap_or(src_host);
                let d_ref = d_view.as_ref().unwrap_or(dst_host);
                s_ref.copy_to_region(d_ref, src_ext, dst_ext, false);
                if let Some(v) = s_view {
                    v.release();
                }
                if let Some(v) = d_view {
                    v.release();
                }
                true
            })
        });
        if copied {
            dest.note_host_copy_target();
            dest.forget_whole_upload();
            let mut ds = dest.state.write();
            ds.has_data = true;
            dest.set_last_written_format(&mut ds, None);
        }
        copied
    }

    /// Bitmask of mip levels in `[first_level..first_level+levels)` with bit 31
    /// acting as the overflow bucket for any level `>= 31`.
    #[inline]
    const fn range_levels_mask(first_level: i32, levels: i32) -> u32 {
        if first_level < 0 || levels <= 0 {
            return u32::MAX;
        }
        if first_level >= 31 {
            return 1u32 << 31;
        }
        let end = first_level.saturating_add(levels);
        if end >= 31 {
            u32::MAX << (first_level as u32)
        } else {
            ((1u32 << (levels as u32)) - 1) << (first_level as u32)
        }
    }

    /// Bitmask of layers in `[first_layer..first_layer+slices)` with bit 63
    /// acting as the overflow bucket for any layer `>= 63`.
    #[inline]
    const fn range_layers_mask(first_layer: i32, slices: i32) -> u64 {
        if first_layer < 0 || slices <= 0 {
            return u64::MAX;
        }
        if first_layer >= 63 {
            return 1u64 << 63;
        }
        let end = first_layer.saturating_add(slices);
        if end >= 63 {
            u64::MAX << (first_layer as u32)
        } else {
            ((1u64 << (slices as u32)) - 1) << (first_layer as u32)
        }
    }

    /// Recomputes `(linked_levels_mask, linked_layers_mask)` from `links`.
    fn compute_copy_link_masks(links: &[SliceCopyLink<R>]) -> (u32, u64) {
        let mut lvl_mask = 0u32;
        let mut lyr_mask = 0u64;
        for l in links {
            if l.self_level < 0 {
                lvl_mask = u32::MAX;
            } else {
                let bit = if l.self_level >= 31 {
                    31
                } else {
                    l.self_level as u32
                };
                lvl_mask |= 1u32 << bit;
            }
            if l.self_layer < 0 {
                lyr_mask = u64::MAX;
            } else {
                let bit = if l.self_layer >= 63 {
                    63
                } else {
                    l.self_layer as u32
                };
                lyr_mask |= 1u64 << bit;
            }
        }
        (lvl_mask, lyr_mask)
    }

    /// Bitmask of subresource indices `layer * total_levels + level` for
    /// `[first_layer..first_layer+slices) x [first_level..first_level+levels)`.
    /// Returns `None` if any subresource index exceeds `63`.
    #[inline]
    const fn subresource_range_mask(
        total_levels: i32,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
    ) -> Option<u64> {
        if total_levels <= 0 || first_layer < 0 || first_level < 0 || slices <= 0 || levels <= 0 {
            return None;
        }
        let last_layer = (first_layer as u64) + (slices as u64) - 1;
        let last_level = (first_level as u64) + (levels as u64) - 1;
        let total_lvls = total_levels as u64;
        if last_level >= total_lvls {
            return None;
        }
        // `last_layer * total_lvls + last_level` may still be < 64 only when
        // `last_layer == 0` and `last_level < 64`.
        if (last_layer >= 64 || total_lvls >= 64) && (last_layer != 0 || last_level >= 64) {
            return None;
        }
        let max_idx = last_layer
            .saturating_mul(total_lvls)
            .saturating_add(last_level);
        if max_idx >= 64 {
            return None;
        }
        let mut mask = 0u64;
        let mut layer = first_layer as u64;
        let end_layer = layer + (slices as u64);
        let end_level = (first_level as u64) + (levels as u64);
        while layer < end_layer {
            let base = layer * total_lvls;
            let mut level = first_level as u64;
            while level < end_level {
                mask |= 1u64 << (base + level);
                level += 1;
            }
            layer += 1;
        }
        Some(mask)
    }

    /// Clears GPU-modified state for the slice(s) overwritten by a deferred copy, and what
    /// the guest CPU wrote to them so far. Other slices keep both. The `slices` are
    /// `(dst_layer, dst_level, src_layer, src_level)`.
    ///
    /// When they are a proper subset of a `< 64`-subresource storage
    /// and other subresources remain GPU-modified, clears only the affected
    /// bit(s) in `subresource_modified_mask` without bumping `modified_clear_gen`
    /// or wiping unrelated mip/layer modified flags in [`TextureGroup`].
    fn clear_modified_for_deferred_slices(&self, slices: &[(i32, i32, i32, i32)]) {
        let affected_mask = slices
            .iter()
            .try_fold(0u64, |mask, &(dst_layer, dst_level, _, _)| {
                Self::subresource_range_mask(self.view_levels, dst_layer, dst_level, 1, 1)
                    .map(|bit| mask | bit)
            });
        let full_mask = Self::subresource_range_mask(
            self.view_levels,
            0,
            0,
            self.view_slices,
            self.view_levels,
        );
        if let (Some(aff), Some(full)) = (affected_mask, full_mask) {
            let prev = if aff == full {
                self.subresource_modified_mask.swap(0, Ordering::AcqRel)
            } else {
                self.subresource_modified_mask
                    .fetch_and(!aff, Ordering::AcqRel)
            };
            let was_mod = self.gpu_modified_fast.swap(false, Ordering::AcqRel);
            let had_aff = (prev & aff) != 0;
            if was_mod && !self.has_copy_links.load(Ordering::Acquire) {
                self.bump_bindless_store_gen_if_exposed();
            }
            let is_dirty = (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) != 0;
            if !was_mod && !had_aff && !is_dirty {
                return;
            }
            if was_mod || had_aff {
                self.copy_dependents_notified
                    .store(false, Ordering::Release);
                self.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
            }
            if aff == full || (prev & !aff) == 0 {
                if was_mod || had_aff {
                    self.modified_clear_gen.fetch_add(1, Ordering::Release);
                }
                self.with_group(TextureGroup::clear_modified_all);
            }
            self.discard_dirty_slices(slices);
            return;
        }
        if slices.len() >= self.size_info.all_offsets.len() {
            self.clear_gpu_modified_fast();
            self.with_group(TextureGroup::clear_modified_all);
        } else {
            // There is no telling which slices are modified. Those that are not copied to
            // may hold data that guest memory does not have.
            self.copy_dependents_notified
                .store(false, Ordering::Release);
            self.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
        }
        self.discard_dirty_slices(slices);
    }

    /// Whether a tracking handle of `group` never covers more than a single slice.
    fn tracks_single_slices(group: &TextureGroup<R>) -> bool {
        let (_, _, levels, layers, _) = group.get_handle_information(0);
        levels == 1 && layers == 1
    }

    /// Discards what the guest CPU wrote to `slices` so far, as a deferred copy replaces
    /// it.
    ///
    /// Leaves it pending if they are tracked together with other slices, which then have
    /// to be loaded before the copy.
    fn discard_dirty_slices(&self, slices: &[(i32, i32, i32, i32)]) {
        if !self.has_tracking_dirty_fast() {
            return;
        }
        self.with_group(|g| {
            if slices.len() >= self.size_info.all_offsets.len() {
                g.reprotect_all();
                return;
            }
            if !Self::tracks_single_slices(g) {
                return;
            }
            // Writes from here on set it again.
            self.sync_flags
                .fetch_and(!SYNC_FLAG_DIRTY, Ordering::Release);
            for &(dst_layer, dst_level, _, _) in slices {
                g.check_dirty_range(dst_layer, dst_level, 1, 1, true);
            }
            if g.check_dirty_range(0, 0, self.view_slices, self.view_levels, false) {
                self.sync_flags.fetch_or(SYNC_FLAG_DIRTY, Ordering::Release);
            }
        });
    }

    /// Differs from an earlier value if this storage texture may have been written since.
    ///
    /// Binding, unbinding and storing to it advance [`Self::modified_sequence`], but draws
    /// to a render target that stays bound do not. The guest has to follow these up with
    /// a barrier before it can sample what they wrote.
    fn copy_write_seq(&self) -> CopyWriteSeq {
        (
            self.modified_sequence(),
            self.context.guest_barrier_generation(),
        )
    }

    /// Clears the lock-free `deferred_hint_*` seqlock mirror (caller holds `self.copy_deps`).
    #[inline]
    fn clear_deferred_hint_locked(&self) {
        if self.deferred_hint_src_uid.load(Ordering::Relaxed) == 0 {
            return;
        }
        let s = self.deferred_hint_seq.load(Ordering::Relaxed);
        self.deferred_hint_seq.store(s + 1, Ordering::Release);
        self.deferred_hint_src_uid.store(0, Ordering::Relaxed);
        self.deferred_hint_mask.store(0, Ordering::Relaxed);
        self.deferred_hint_layer_delta
            .store(i32::MIN, Ordering::Relaxed);
        self.deferred_hint_level_delta
            .store(i32::MIN, Ordering::Relaxed);
        self.deferred_hint_seq.store(s + 2, Ordering::Release);
    }

    /// Publishes the lock-free `deferred_hint_*` seqlock mirror from `deps.deferred`
    /// (caller holds `self.copy_deps`).
    #[inline]
    fn publish_deferred_hint_locked(&self, deps: &CopyDependencyState<R>) {
        if deps.deferred.is_empty() {
            self.clear_deferred_hint_locked();
            return;
        }
        let mut src_uid = 0u64;
        let mut mask = 0u64;
        let mut layer_delta = i32::MIN;
        let mut level_delta = i32::MIN;
        let mut valid = true;
        for d in &deps.deferred {
            let Some(bit) =
                Self::subresource_range_mask(self.view_levels, d.dst_layer, d.dst_level, 1, 1)
            else {
                valid = false;
                break;
            };
            let Some(dl) = d.src_layer.checked_sub(d.dst_layer) else {
                valid = false;
                break;
            };
            let Some(dlvl) = d.src_level.checked_sub(d.dst_level) else {
                valid = false;
                break;
            };
            if d.src_uid == 0 || dl == i32::MIN || dlvl == i32::MIN {
                valid = false;
                break;
            }
            if src_uid == 0 {
                src_uid = d.src_uid;
                layer_delta = dl;
                level_delta = dlvl;
            } else if src_uid != d.src_uid || layer_delta != dl || level_delta != dlvl {
                valid = false;
                break;
            }
            mask |= bit;
        }
        if !valid {
            self.clear_deferred_hint_locked();
            return;
        }
        let s = self.deferred_hint_seq.load(Ordering::Relaxed);
        self.deferred_hint_seq.store(s + 1, Ordering::Release);
        self.deferred_hint_src_uid.store(src_uid, Ordering::Relaxed);
        self.deferred_hint_mask.store(mask, Ordering::Relaxed);
        self.deferred_hint_layer_delta
            .store(layer_delta, Ordering::Relaxed);
        self.deferred_hint_level_delta
            .store(level_delta, Ordering::Relaxed);
        self.deferred_hint_seq.store(s + 2, Ordering::Release);
    }

    /// Lock-free check for whether `self` already holds an active, clean
    /// deferred copy for `(dst_layer, dst_level) <- (src_uid, src_layer, src_level)`,
    /// allowing [`Self::notify_copy_dependents`] to skip locking `peer.copy_deps`.
    #[inline]
    fn has_deferred_copy_from_fast(
        &self,
        src_uid: u64,
        dst_layer: i32,
        dst_level: i32,
        src_layer: i32,
        src_level: i32,
    ) -> bool {
        let Some(bit) = Self::subresource_range_mask(self.view_levels, dst_layer, dst_level, 1, 1)
        else {
            return false;
        };
        let flags = self.sync_flags.load(Ordering::Acquire);
        if (flags & (SYNC_FLAG_DEFERRED_COPIES | SYNC_FLAG_DIRTY)) != SYNC_FLAG_DEFERRED_COPIES {
            return false;
        }
        let s0 = self.deferred_hint_seq.load(Ordering::Acquire);
        if (s0 & 1) != 0 {
            return false;
        }
        let uid = self.deferred_hint_src_uid.load(Ordering::Relaxed);
        let mask = self.deferred_hint_mask.load(Ordering::Relaxed);
        let dl = self.deferred_hint_layer_delta.load(Ordering::Relaxed);
        let dlvl = self.deferred_hint_level_delta.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if self.deferred_hint_seq.load(Ordering::Relaxed) != s0 {
            return false;
        }
        uid == src_uid
            && (mask & bit) == bit
            && src_layer.checked_sub(dst_layer) == Some(dl)
            && src_level.checked_sub(dst_level) == Some(dlvl)
    }

    /// Record a deferred copy from `src` onto `(dst_layer, dst_level)` of this
    /// storage texture. Mirrors C# `TextureGroupHandle.DeferCopy`.
    fn defer_slice_copy(
        &self,
        dst_layer: i32,
        dst_level: i32,
        src: Weak<Self>,
        src_uid: u64,
        src_layer: i32,
        src_level: i32,
    ) {
        let flags = self.sync_flags.load(Ordering::Acquire);
        {
            let mut deps = self.copy_deps.lock();
            if (flags & SYNC_FLAG_DEFERRED_COPIES) != 0
                && (flags & SYNC_FLAG_DIRTY) == 0
                && deps.deferred.iter().any(|d| {
                    d.dst_layer == dst_layer
                        && d.dst_level == dst_level
                        && d.src_layer == src_layer
                        && d.src_level == src_level
                        && d.src.ptr_eq(&src)
                })
            {
                return;
            }
            deps.deferred.retain(|d| {
                d.src.strong_count() > 0 && !(d.dst_layer == dst_layer && d.dst_level == dst_level)
            });
            deps.deferred.push(DeferredSliceCopy {
                dst_layer,
                dst_level,
                src,
                src_uid,
                src_layer,
                src_level,
                write_seq: None,
            });
            self.publish_deferred_hint_locked(&deps);
            self.sync_flags
                .fetch_or(SYNC_FLAG_DEFERRED_COPIES, Ordering::Release);
            if !self.ever_gpu_deferred.swap(true, Ordering::AcqRel) {
                GLOBAL_GPU_DIRTY_PROMOTE_GEN.fetch_add(1, Ordering::Release);
            }
        }
        self.clear_modified_for_deferred_slices(&[(dst_layer, dst_level, src_layer, src_level)]);
        bump_texture_gpu_dirty_gens(self.dirty_bucket(), self.is_direct_bindless());
        self.signal_group_dirty();
    }

    /// Record a batch of deferred copies from `src` onto slices of this storage
    /// texture, clearing the group's modified flags and reprotecting dirty pages
    /// once per peer instead of once per mip/slice.
    fn defer_slice_copies(&self, src: &Weak<Self>, src_uid: u64, slices: &[(i32, i32, i32, i32)]) {
        if slices.is_empty() {
            return;
        }
        let flags = self.sync_flags.load(Ordering::Acquire);
        {
            let mut deps = self.copy_deps.lock();
            if (flags & SYNC_FLAG_DEFERRED_COPIES) != 0
                && (flags & SYNC_FLAG_DIRTY) == 0
                && slices.iter().all(|&(dl, dlvl, sl, slvl)| {
                    deps.deferred.iter().any(|d| {
                        d.dst_layer == dl
                            && d.dst_level == dlvl
                            && d.src_layer == sl
                            && d.src_level == slvl
                            && d.src.ptr_eq(src)
                    })
                })
            {
                return;
            }
            deps.deferred.retain(|d| {
                d.src.strong_count() > 0
                    && !slices
                        .iter()
                        .any(|&(dl, dlvl, _, _)| d.dst_layer == dl && d.dst_level == dlvl)
            });
            for &(dst_layer, dst_level, src_layer, src_level) in slices {
                deps.deferred.push(DeferredSliceCopy {
                    dst_layer,
                    dst_level,
                    src: Weak::clone(src),
                    src_uid,
                    src_layer,
                    src_level,
                    write_seq: None,
                });
            }
            self.publish_deferred_hint_locked(&deps);
            self.sync_flags
                .fetch_or(SYNC_FLAG_DEFERRED_COPIES, Ordering::Release);
            if !self.ever_gpu_deferred.swap(true, Ordering::AcqRel) {
                GLOBAL_GPU_DIRTY_PROMOTE_GEN.fetch_add(1, Ordering::Release);
            }
        }
        self.clear_modified_for_deferred_slices(slices);
        bump_texture_gpu_dirty_gens(self.dirty_bucket(), self.is_direct_bindless());
        self.signal_group_dirty();
    }

    /// Notify all copy-dependent peer textures whose linked slices overlap the
    /// modified range of this texture.
    fn notify_copy_dependents(&self, first_layer: i32, first_level: i32, slices: i32, levels: i32) {
        if !self.is_view_texture
            && !self.has_copy_links.load(Ordering::Acquire)
            && (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DEFERRED_COPIES) == 0
        {
            return;
        }
        let Some(storage) = self.storage_texture_from_ref() else {
            return;
        };
        let has_deferred =
            (storage.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DEFERRED_COPIES) != 0;
        let has_links = storage.has_copy_links.load(Ordering::Acquire);
        if !has_links && !has_deferred {
            return;
        }
        if !has_deferred
            && ((storage.linked_levels_mask.load(Ordering::Acquire)
                & Self::range_levels_mask(first_level, levels))
                == 0
                || (storage.linked_layers_mask.load(Ordering::Acquire)
                    & Self::range_layers_mask(first_layer, slices))
                    == 0)
        {
            return;
        }
        let end_layer = first_layer + slices;
        let end_level = first_level + levels;
        let mut single_target: Option<(Arc<Self>, i32, i32, i32, i32)> = None;
        let mut extra_targets: Vec<(Arc<Self>, i32, i32, i32, i32)> = Vec::new();
        {
            let mut deps = storage.copy_deps.lock();
            // Clear any obsolete deferred copy targeting the range we are now writing.
            let before_deferred = deps.deferred.len();
            deps.deferred.retain(|d| {
                let drop_it = d.dst_layer >= first_layer
                    && d.dst_layer < end_layer
                    && d.dst_level >= first_level
                    && d.dst_level < end_level;
                if drop_it {
                    if let Some(src) = d.src.upgrade() {
                        src.copy_dependents_notified.store(false, Ordering::Release);
                        src.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
                    }
                }
                !drop_it
            });
            if deps.deferred.len() != before_deferred {
                storage.publish_deferred_hint_locked(&deps);
            }
            let before_links = deps.links.len();
            deps.links.retain(|l| l.peer.strong_count() > 0);
            if deps.links.is_empty() {
                storage.has_copy_links.store(false, Ordering::Release);
                storage.linked_levels_mask.store(0, Ordering::Release);
                storage.linked_layers_mask.store(0, Ordering::Release);
            } else if deps.links.len() != before_links {
                let (lvl_mask, lyr_mask) = Self::compute_copy_link_masks(&deps.links);
                storage
                    .linked_levels_mask
                    .store(lvl_mask, Ordering::Release);
                storage
                    .linked_layers_mask
                    .store(lyr_mask, Ordering::Release);
            }
            for l in &deps.links {
                if l.self_layer >= first_layer
                    && l.self_layer < end_layer
                    && l.self_level >= first_level
                    && l.self_level < end_level
                {
                    if let Some(p) = l.peer.upgrade() {
                        // Lock-free fast-exit without touching `p.copy_deps`
                        // when `p` already holds this exact pending deferred copy.
                        if p.has_deferred_copy_from_fast(
                            storage.uid,
                            l.peer_layer,
                            l.peer_level,
                            l.self_layer,
                            l.self_level,
                        ) {
                            continue;
                        }
                        let item = (p, l.peer_layer, l.peer_level, l.self_layer, l.self_level);
                        if extra_targets.is_empty() && single_target.is_none() {
                            single_target = Some(item);
                        } else {
                            if let Some(first) = single_target.take() {
                                extra_targets.push(first);
                            }
                            extra_targets.push(item);
                        }
                    }
                }
            }
        }
        if let Some((peer, peer_layer, peer_level, self_layer, self_level)) = single_target {
            peer.defer_slice_copy(
                peer_layer,
                peer_level,
                Arc::downgrade(&storage),
                storage.uid,
                self_layer,
                self_level,
            );
        } else if !extra_targets.is_empty() {
            let src_weak = Arc::downgrade(&storage);
            // Group multi-mip/multi-slice links by peer pointer so each peer
            // runs `clear_modified_for_deferred_slices` + `copy_deps.lock`
            // once instead of once per mip/slice.
            extra_targets.sort_unstable_by_key(|(p, _, _, _, _)| Arc::as_ptr(p) as usize);
            let mut batch: Vec<(i32, i32, i32, i32)> = Vec::new();
            let mut i = 0;
            while i < extra_targets.len() {
                let peer_ptr = Arc::as_ptr(&extra_targets[i].0);
                let mut j = i + 1;
                while j < extra_targets.len()
                    && std::ptr::eq(Arc::as_ptr(&extra_targets[j].0), peer_ptr)
                {
                    j += 1;
                }
                if j == i + 1 {
                    let (ref peer, peer_layer, peer_level, self_layer, self_level) =
                        extra_targets[i];
                    peer.defer_slice_copy(
                        peer_layer,
                        peer_level,
                        Weak::clone(&src_weak),
                        storage.uid,
                        self_layer,
                        self_level,
                    );
                } else {
                    batch.clear();
                    for &(_, peer_layer, peer_level, self_layer, self_level) in &extra_targets[i..j]
                    {
                        batch.push((peer_layer, peer_level, self_layer, self_level));
                    }
                    extra_targets[i]
                        .0
                        .defer_slice_copies(&src_weak, storage.uid, &batch);
                }
                i = j;
            }
        }
        let covers_all_slices = first_layer == 0
            && first_level == 0
            && slices == storage.view_slices
            && levels == storage.view_levels;
        let covers_all_links = covers_all_slices
            || (first_layer >= 0 && slices > 0 && first_level >= 0 && levels > 0 && {
                let lyr_mask = storage.linked_layers_mask.load(Ordering::Acquire);
                let lvl_mask = storage.linked_levels_mask.load(Ordering::Acquire);
                let range_lyr = Self::range_layers_mask(first_layer, slices);
                let range_lvl = Self::range_levels_mask(first_level, levels);
                (lyr_mask & (1u64 << 63)) == 0
                    && (lvl_mask & (1u32 << 31)) == 0
                    && (lyr_mask & !range_lyr) == 0
                    && (lvl_mask & !range_lvl) == 0
            });
        if covers_all_links {
            storage
                .copy_dependents_notified
                .store(true, Ordering::Release);
        }
    }

    /// Add one side of a slice copy link if not already present. Returns `true`
    /// if a new link was inserted.
    fn insert_slice_link(
        &self,
        self_layer: i32,
        self_level: i32,
        peer: &Arc<Self>,
        peer_layer: i32,
        peer_level: i32,
    ) -> bool {
        let mut deps = self.copy_deps.lock();
        let before_links = deps.links.len();
        deps.links.retain(|l| l.peer.strong_count() > 0);
        let already = deps.links.iter().any(|l| {
            l.self_layer == self_layer
                && l.self_level == self_level
                && l.peer_layer == peer_layer
                && l.peer_level == peer_level
                && l.peer.upgrade().is_some_and(|p| Arc::ptr_eq(&p, peer))
        });
        if already {
            if deps.links.len() != before_links {
                let (lvl_mask, lyr_mask) = Self::compute_copy_link_masks(&deps.links);
                self.linked_levels_mask.store(lvl_mask, Ordering::Release);
                self.linked_layers_mask.store(lyr_mask, Ordering::Release);
            }
            return false;
        }
        deps.links.push(SliceCopyLink {
            self_layer,
            self_level,
            peer: Arc::downgrade(peer),
            peer_layer,
            peer_level,
        });
        let (lvl_mask, lyr_mask) = Self::compute_copy_link_masks(&deps.links);
        self.linked_levels_mask.store(lvl_mask, Ordering::Release);
        self.linked_layers_mask.store(lyr_mask, Ordering::Release);
        self.copy_dependents_notified
            .store(false, Ordering::Release);
        self.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
        if !self.has_copy_links.swap(true, Ordering::AcqRel) {
            // One-time bump when a texture first joins an alias copy-link graph so
            // caches tracking `global_texture_cpu_dirty_gen()` observe the link.
            bump_global_texture_cpu_dirty_gen();
            self.bump_bindless_store_gen_if_exposed();
        }
        true
    }

    /// Link a bidirectional slice copy dependency between `(a, a_layer, a_level)`
    /// and `(b, b_layer, b_level)`, and execute the initial GPU-to-GPU copy in
    /// the direction selected by `copy_a_to_b`. Returns `true` if an initial GPU
    /// copy was performed. Mirrors C# `TextureGroupHandle.CreateCopyDependency` +
    /// `Copy`.
    #[allow(clippy::too_many_arguments)]
    pub fn link_slice_copy_dependency(
        a: &Arc<Self>,
        a_layer: i32,
        a_level: i32,
        b: &Arc<Self>,
        b_layer: i32,
        b_level: i32,
        copy_a_to_b: bool,
    ) -> bool {
        Self::link_slice_copy_dependency_opt(
            a,
            a_layer,
            a_level,
            b,
            b_layer,
            b_level,
            copy_a_to_b,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn link_slice_copy_dependency_opt(
        a: &Arc<Self>,
        a_layer: i32,
        a_level: i32,
        b: &Arc<Self>,
        b_layer: i32,
        b_level: i32,
        copy_a_to_b: bool,
        copy_initial: bool,
    ) -> bool {
        let sa = a.storage_texture();
        let sb = b.storage_texture();
        if Arc::ptr_eq(&sa, &sb) {
            return false;
        }
        let la = a.first_layer + a_layer;
        let lvla = a.first_level + a_level;
        let lb = b.first_layer + b_layer;
        let lvlb = b.first_level + b_level;

        let inserted = sa.insert_slice_link(la, lvla, &sb, lb, lvlb);
        sb.insert_slice_link(lb, lvlb, &sa, la, lvla);

        if inserted {
            // Propagate transitive dependencies so 3-way overlapping aliases stay coherent.
            let a_peers: Vec<(Arc<Self>, i32, i32)> = sa
                .copy_deps
                .lock()
                .links
                .iter()
                .filter(|l| l.self_layer == la && l.self_level == lvla)
                .filter_map(|l| l.peer.upgrade().map(|p| (p, l.peer_layer, l.peer_level)))
                .filter(|(p, _, _)| !Arc::ptr_eq(p, &sb))
                .collect();
            for (peer, pl, plvl) in a_peers {
                peer.insert_slice_link(pl, plvl, &sb, lb, lvlb);
                sb.insert_slice_link(lb, lvlb, &peer, pl, plvl);
            }
            let b_peers: Vec<(Arc<Self>, i32, i32)> = sb
                .copy_deps
                .lock()
                .links
                .iter()
                .filter(|l| l.self_layer == lb && l.self_level == lvlb)
                .filter_map(|l| l.peer.upgrade().map(|p| (p, l.peer_layer, l.peer_level)))
                .filter(|(p, _, _)| !Arc::ptr_eq(p, &sa))
                .collect();
            for (peer, pl, plvl) in b_peers {
                peer.insert_slice_link(pl, plvl, &sa, la, lvla);
                sa.insert_slice_link(la, lvla, &peer, pl, plvl);
                if copy_a_to_b && sa.is_gpu_modified() {
                    peer.defer_slice_copy(pl, plvl, Arc::downgrade(&sa), sa.uid, la, lvla);
                }
            }
        }

        let (src, sl, slvl, dst, dl, dlvl) = if copy_a_to_b {
            (&sa, la, lvla, &sb, lb, lvlb)
        } else {
            (&sb, lb, lvlb, &sa, la, lvla)
        };

        // Upgrade an `Eligible` peer texture (such as a multi-mip post-process
        // sampler created without `WITH_UPSCALE`) to match its scaled render-target
        // source at mip 0 so slice copies execute 1:1 at full 4K detail.
        if slvl == 0
            && dlvl == 0
            && src.scale_mode() == TextureScaleMode::Scaled
            && dst.scale_mode() == TextureScaleMode::Eligible
            && (dst.scale_factor() - src.scale_factor()).abs() > f32::EPSILON
        {
            dst.set_scale(src.scale_factor());
        }

        if !copy_initial {
            return false;
        }

        src.synchronize_memory();
        let src_modified = src.is_gpu_modified();
        let should_copy = !src.check_modified(false) && (src_modified || !dst.is_gpu_modified());
        let write_seq = src.copy_write_seq();
        if should_copy && src.copy_slice_to(dst, sl, dl, slvl, dlvl) {
            if src_modified {
                dst.with_group(|g| g.signal_modified_range(dl, dlvl, 1, 1));
                if let Some(bit) = Self::subresource_range_mask(dst.view_levels, dl, dlvl, 1, 1) {
                    dst.subresource_modified_mask
                        .fetch_or(bit, Ordering::Release);
                }
            }
            dst.state.write().has_data = true;
            if src.is_actively_bound() {
                let mut deps = dst.copy_deps.lock();
                deps.deferred
                    .retain(|d| !(d.dst_layer == dl && d.dst_level == dlvl));
                deps.deferred.push(DeferredSliceCopy {
                    dst_layer: dl,
                    dst_level: dlvl,
                    src: Arc::downgrade(src),
                    src_uid: src.uid,
                    src_layer: sl,
                    src_level: slvl,
                    write_seq: Some(write_seq),
                });
                dst.publish_deferred_hint_locked(&deps);
                dst.sync_flags
                    .fetch_or(SYNC_FLAG_DEFERRED_COPIES, Ordering::Release);
                if !dst.ever_gpu_deferred.swap(true, Ordering::AcqRel) {
                    GLOBAL_GPU_DIRTY_PROMOTE_GEN.fetch_add(1, Ordering::Release);
                }
                drop(deps);
                bump_texture_gpu_dirty_gens(dst.dirty_bucket(), dst.is_direct_bindless());
            }
            return true;
        }
        false
    }

    /// Link all slices of `child` against `(first_layer, first_level)` inside
    /// `parent`. Mirrors C# `TextureGroup.CreateCopyDependency(Texture, int, int, bool)`.
    pub fn link_view_copy_dependency(
        parent: &Arc<Self>,
        child: &Arc<Self>,
        first_layer: i32,
        first_level: i32,
        copy_parent_to_child: bool,
    ) -> bool {
        Self::link_view_copy_dependency_opt(
            parent,
            child,
            first_layer,
            first_level,
            copy_parent_to_child,
            true,
        )
    }

    /// Like [`Self::link_view_copy_dependency`], optionally skipping the
    /// initial pixel copy when the newly created target is about to be fully
    /// overwritten (`TextureSearchFlags::DISCARD_DATA`).
    pub fn link_view_copy_dependency_opt(
        parent: &Arc<Self>,
        child: &Arc<Self>,
        first_layer: i32,
        first_level: i32,
        copy_parent_to_child: bool,
        copy_initial: bool,
    ) -> bool {
        let child_info = child.info();
        let slices = child_info.get_slices().max(1);
        let levels = child_info.levels.max(1);
        let mut any_copied = false;
        for layer in 0..slices {
            for level in 0..levels {
                any_copied |= Self::link_slice_copy_dependency_opt(
                    parent,
                    first_layer + layer,
                    first_level + level,
                    child,
                    layer,
                    level,
                    copy_parent_to_child,
                    copy_initial,
                );
            }
        }
        any_copied
    }

    /// Map a flat slice index (`0..size_info.all_offsets.len()`) to `(layer, level)`.
    fn layer_level_for_slice(&self, index: i32) -> (i32, i32) {
        let info = self.info();
        if info.target == Target::Texture3D {
            let mut base_level = 0;
            let mut level_layers = info.get_slices().max(1);
            let mut remaining = index;
            while remaining >= level_layers {
                remaining -= level_layers;
                base_level += 1;
                level_layers = 1.max(level_layers >> 1);
            }
            (remaining, base_level)
        } else {
            let levels = info.levels.max(1);
            (index / levels, index % levels)
        }
    }

    /// Scan all slices of `a` and `b` for matching physical base addresses with
    /// copy-compatible layout and aligned dimensions (e.g. a `1280x768` GOB-aligned
    /// render target overlapped by a `1280x720` swapchain presentation buffer) and
    /// create bidirectional copy dependencies for every matching slice pair.
    ///
    /// Returns `(any_linked, any_copied)`. Mirrors C#
    /// `TextureGroup.CreateCopyDependency(TextureGroup, bool)`.
    pub fn link_layout_incompatible_copy_dependencies(
        a: &Arc<Self>,
        b: &Arc<Self>,
        copy_a_to_b: bool,
    ) -> (bool, bool) {
        Self::link_layout_incompatible_copy_dependencies_opt(a, b, copy_a_to_b, true)
    }

    /// Like [`Self::link_layout_incompatible_copy_dependencies`], optionally
    /// skipping the initial pixel copy when the newly created target is about
    /// to be fully overwritten (`TextureSearchFlags::DISCARD_DATA`).
    pub fn link_layout_incompatible_copy_dependencies_opt(
        a: &Arc<Self>,
        b: &Arc<Self>,
        copy_a_to_b: bool,
        copy_initial: bool,
    ) -> (bool, bool) {
        let sa = a.storage_texture();
        let sb = b.storage_texture();
        if Arc::ptr_eq(&sa, &sb) {
            return (false, false);
        }
        let info_a = sa.info();
        let info_b = sb.info();
        let range_a = sa.range();
        let range_b = sb.range();
        let mut any_linked = false;
        let mut any_copied = false;

        for (i, &off_a) in sa.size_info.all_offsets.iter().enumerate() {
            let (layer_a, level_a) = sa.layer_level_for_slice(i as i32);
            let base_a = range_a.slice(off_a as u64, 1).base_address();
            if base_a == PTE_UNMAPPED {
                continue;
            }
            for (j, &off_b) in sb.size_info.all_offsets.iter().enumerate() {
                let (layer_b, level_b) = sb.layer_level_for_slice(j as i32);
                let base_b = range_b.slice(off_b as u64, 1).base_address();
                if base_a != base_b {
                    continue;
                }
                if texture_compatibility::view_layout_compatible_two_levels(
                    &info_a, &info_b, level_a, level_b,
                ) && texture_compatibility::copy_size_matches(&info_a, &info_b, level_a, level_b)
                {
                    any_linked = true;
                    any_copied |= Self::link_slice_copy_dependency_opt(
                        &sa,
                        layer_a,
                        level_a,
                        &sb,
                        layer_b,
                        level_b,
                        copy_a_to_b,
                        copy_initial,
                    );
                }
            }
        }
        (any_linked, any_copied)
    }

    /// Synchronize any peer textures that have pending deferred GPU-to-GPU
    /// slice copies sourced from this texture before this texture is evicted or
    /// disposed. Mirrors C# `TextureGroup.SynchronizeDependents` /
    /// `TextureGroupHandle.SynchronizeDependents`.
    pub fn synchronize_dependents(&self) {
        let Some(storage) = self.storage_texture_from_ref() else {
            return;
        };
        let peers: Vec<Arc<Self>> = {
            let mut deps = storage.copy_deps.lock();
            let before_links = deps.links.len();
            deps.links.retain(|l| l.peer.strong_count() > 0);
            if deps.links.is_empty() {
                storage.has_copy_links.store(false, Ordering::Release);
                storage.linked_levels_mask.store(0, Ordering::Release);
                storage.linked_layers_mask.store(0, Ordering::Release);
            } else if deps.links.len() != before_links {
                let (lvl_mask, lyr_mask) = Self::compute_copy_link_masks(&deps.links);
                storage
                    .linked_levels_mask
                    .store(lvl_mask, Ordering::Release);
                storage
                    .linked_layers_mask
                    .store(lyr_mask, Ordering::Release);
            }
            let mut unique: Vec<Arc<Self>> = Vec::new();
            for l in &deps.links {
                if let Some(p) = l.peer.upgrade() {
                    if !Arc::ptr_eq(&p, &storage)
                        && !p.is_disposed()
                        && !unique.iter().any(|u| Arc::ptr_eq(u, &p))
                    {
                        unique.push(p);
                    }
                }
            }
            unique
        };
        for peer in peers {
            let has_pending_from_self = {
                let deps = peer.copy_deps.lock();
                deps.deferred
                    .iter()
                    .any(|d| d.src.upgrade().is_some_and(|s| Arc::ptr_eq(&s, &storage)))
            };
            if has_pending_from_self {
                peer.synchronize_memory();
            }
        }
    }

    /// Flushes this texture back to guest memory if its tracking group records
    /// GPU modifications (mirrors C# `Texture.FlushModified(false)` before
    /// eviction, overlap replacement, or DMA readback).
    ///
    /// Uses untracked guest-memory writes so flushing a sub-page texture does
    /// not falsely mark unrelated sibling textures sharing the same 4 KiB OS
    /// page as CPU-dirty.
    pub fn flush_if_modified(&self) {
        self.flush_if_modified_tracked(false);
    }

    /// Flushes this texture back to guest memory if its tracking group records
    /// GPU modifications, optionally firing write-tracking notifications
    /// (`tracked = true` mirrors C# `Texture.FlushModified(true)`).
    ///
    /// Where guest memory was already overwritten by the CPU after the GPU
    /// modification, flushing stale GPU pixels would clobber the newer CPU data;
    /// slices sharing a dirty tracking handle are not written back, so that
    /// subsequent uses reload them from guest memory. All others still are, except for
    /// what newer textures overwrote.
    pub fn flush_if_modified_tracked(&self, tracked: bool) {
        let is_modified = self.with_group(TextureGroup::any_modified).unwrap_or(false);
        if is_modified {
            let overwritten = self.overwritten_ranges();
            if self.has_deferred_copies() {
                self.synchronize_memory();
            }
            self.clear_gpu_modified_fast();
            if self.check_modified(false) {
                self.flush_clean_slices(tracked, &overwritten);
                self.with_group(TextureGroup::clear_modified_all);
                return;
            }
            if !tracked
                && (!self.host_texture_present()
                    || self.dropped_mips() > 0
                    || self.is_evicted_placeholder())
            {
                if tex_flush_diag_enabled() {
                    TEX_GETDATA_NO_HOST.fetch_add(1, Ordering::Relaxed);
                }
                self.with_group(|g| {
                    g.clear_modified_all();
                    g.reprotect_all();
                });
                return;
            }
            let can_dedup_mod_seq = !self.is_view_texture && !self.is_actively_bound();
            let cur_mod_seq = if can_dedup_mod_seq {
                self.modified_sequence()
            } else {
                0
            };
            if !tracked
                && can_dedup_mod_seq
                && cur_mod_seq > 0
                && self.last_flushed_mod_seq.load(Ordering::Acquire) == cur_mod_seq
            {
                if tex_flush_diag_enabled() {
                    TEX_GETDATA_MODSEQ_SKIP.fetch_add(1, Ordering::Relaxed);
                }
                self.with_group(|g| {
                    g.clear_modified_all();
                    g.reprotect_all();
                });
                return;
            }
            // Linear storage textures that already retired (or copied) an
            // async staging snapshot for this exact modification sequence can
            // skip or reuse that staging buffer instead of issuing a second
            // synchronous `get_texture_data_from_gpu` stall.
            if !tracked
                && can_dedup_mod_seq
                && overwritten.is_empty()
                && self.is_linear_hint
                && self.size_info.all_regions().len() == 1
                && cur_mod_seq > 0
            {
                let reuse = {
                    let rb = self.readback.lock();
                    if rb.written_mod_seq == Some(cur_mod_seq) {
                        Some(None)
                    } else if !rb.sync_action_registered
                        && rb.flushed_mod_seq == Some(cur_mod_seq)
                        && rb.flush_buffer != BufferHandle::NULL
                        && rb.flush_buffer_size > 0
                    {
                        Some(Some((
                            rb.flush_buffer,
                            rb.flush_buffer_size,
                            rb.flushed_sync,
                        )))
                    } else {
                        None
                    }
                };
                match reuse {
                    Some(None) => {
                        self.last_flushed_mod_seq
                            .store(cur_mod_seq, Ordering::Release);
                        if tex_flush_diag_enabled() {
                            TEX_GETDATA_LINEAR_SKIP.fetch_add(1, Ordering::Relaxed);
                        }
                        self.with_group(|g| {
                            g.clear_modified_all();
                            g.reprotect_all();
                        });
                        return;
                    }
                    Some(Some((fb, fb_size, flushed_sync))) => {
                        let info = self.info();
                        if crate::image::texture_compatibility::can_texture_flush(
                            &info,
                            self.context.capabilities(),
                            self.recompresses_astc(),
                        ) && self.flush_linear_on_demand(fb, fb_size, flushed_sync)
                        {
                            self.lift_linear_protection(flushed_sync);
                            self.last_flushed_mod_seq
                                .store(cur_mod_seq, Ordering::Release);
                            if tex_flush_diag_enabled() {
                                TEX_GETDATA_LINEAR_REUSE.fetch_add(1, Ordering::Relaxed);
                            }
                            self.with_group(|g| {
                                g.clear_modified_all();
                                g.reprotect_all();
                            });
                            return;
                        }
                    }
                    None => {}
                }
            }
            if !tracked
                && matches!(
                    FLUSH_SOURCE.get(),
                    FlushSource::AutoDelete | FlushSource::VramEvict
                )
                && self.try_async_eviction_flush(&overwritten)
            {
                if can_dedup_mod_seq && cur_mod_seq > 0 {
                    self.last_flushed_mod_seq
                        .store(cur_mod_seq, Ordering::Release);
                }
                self.with_group(|g| {
                    g.clear_modified_all();
                    g.reprotect_all();
                });
                return;
            }
            if overwritten.is_empty() {
                self.flush_tracked(tracked);
            } else {
                self.flush_clean_slices(tracked, &overwritten);
            }
            if can_dedup_mod_seq && cur_mod_seq > 0 {
                self.last_flushed_mod_seq
                    .store(cur_mod_seq, Ordering::Release);
            }
            self.with_group(|g| {
                g.clear_modified_all();
                g.reprotect_all();
            });
        }
    }

    /// The slices that the guest CPU did not write to, as far as they are tracked apart
    /// from others that it did.
    fn clean_slices(&self) -> Vec<GuestSlice> {
        let info = self.info();
        let total_size = self.range().total_size();
        self.with_group(|g| {
            let mut slices = Vec::new();
            for level in 0..info.levels {
                let level_slices = if info.target == Target::Texture3D {
                    (info.get_slices() >> level).max(1)
                } else {
                    info.get_slices()
                };
                for layer in 0..level_slices {
                    let is_dirty = g.check_dirty_range(
                        self.first_layer + layer,
                        self.first_level + level,
                        1,
                        1,
                        false,
                    );
                    if !is_dirty {
                        slices.extend(self.guest_slice(&info, total_size, layer, level));
                    }
                }
            }
            slices
        })
        .unwrap_or_default()
    }

    /// Writes only [`Self::clean_slices`] back to guest memory, without what is in
    /// `overwritten`.
    fn flush_clean_slices(&self, tracked: bool, overwritten: &AddressRanges) {
        if !self.host_texture_present()
            || self.dropped_mips() > 0
            || self.is_evicted_placeholder()
            || !texture_compatibility::can_texture_flush(
                &self.info(),
                self.context.capabilities(),
                self.recompresses_astc(),
            )
        {
            return;
        }
        let range = self.range();
        let mut parts = Vec::new();
        for slice in self.clean_slices() {
            let mut offset = slice.offset;
            for sub in range.slice(slice.offset, slice.size).ranges() {
                if sub.address() != PTE_UNMAPPED {
                    overwritten.for_each_outside(sub.address(), sub.end_address(), |start, end| {
                        parts.push((offset + (start - sub.address()), start, end - start));
                    });
                }
                offset += sub.size();
            }
        }
        if parts.is_empty() {
            return;
        }
        let output = self.get_texture_data_from_gpu();
        for (offset, address, size) in parts {
            let Some(bytes) = output.get(offset as usize..(offset + size) as usize) else {
                continue;
            };
            if tracked {
                self.physical_memory.write(address, bytes);
            } else {
                self.physical_memory.write_untracked(address, bytes);
            }
        }
    }

    /// Lock-free check of whether guest-memory write tracking has flagged this
    /// texture's storage as potentially dirty (`SYNC_FLAG_DIRTY != 0`).
    ///
    /// When `false`, [`Self::check_modified`] is guaranteed to return `false`
    /// without acquiring `self.group` or `tracking_lock`.
    #[inline]
    #[must_use]
    pub fn has_tracking_dirty_fast(&self) -> bool {
        (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) != 0
    }

    /// Whether the storage has been modified (the group's dirty state). When
    /// `consume` is set, observed dirty handles are reprotected. Returns `false`
    /// if no group is attached (e.g. a view, which defers to its storage).
    /// Mirrors C# `Texture.CheckModified`.
    #[inline]
    pub fn check_modified(&self, consume: bool) -> bool {
        if !self.has_tracking_dirty_fast() {
            return false;
        }
        self.with_group(|g| g.check_dirty_all(consume))
            .unwrap_or(false)
    }

    /// Whether this texture currently has pending deferred alias copies.
    #[inline]
    #[must_use]
    pub fn has_deferred_copies(&self) -> bool {
        (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DEFERRED_COPIES) != 0
    }

    /// Reload any dirty regions of this texture from guest memory or fulfill
    /// pending deferred GPU-to-GPU slice copies from overlapping alias textures.
    /// Mirrors C# `Texture.SynchronizeMemory`. No-op if no group is attached.
    #[inline]
    pub fn synchronize_memory(&self) {
        // Single-atomic-load fast path for BOTH root storage textures and view
        // textures (views share their parent storage's fused `sync_flags`).
        if self.sync_flags.load(Ordering::Acquire) == 0 {
            return;
        }
        self.synchronize_memory_slow();
    }

    #[cold]
    #[inline(never)]
    fn synchronize_memory_slow(&self) {
        if self.is_view_texture {
            let storage_opt = self.parent_storage.read().clone();
            if let Some(storage) = storage_opt {
                storage.synchronize_memory();
                return;
            }
        }
        let mut was_placeholder = false;
        let mut placeholder_was_discarded = false;
        if self.is_evicted_placeholder() {
            was_placeholder = true;
            placeholder_was_discarded = self.placeholder_contents_discarded.load(Ordering::Acquire);
            self.ensure_vram_resident(true);
        }
        self.unmark_superseded();
        self.forget_whole_upload();
        let info = self.info();
        let slices = info.get_slices();
        let levels = info.levels;

        // Only inspect deferred copy queue when a copy is actually pending.
        let deferred = if self.has_deferred_copies() {
            self.take_deferred_copies(was_placeholder)
        } else {
            DeferredCopyPlan {
                copies: Vec::new(),
                superseded: Vec::new(),
            }
        };
        // Links may have depth slices that smaller levels do not.
        let copies_all = was_placeholder
            && deferred
                .copies
                .iter()
                .filter(|copy| {
                    info.target != Target::Texture3D
                        || copy.dst_layer < (slices >> copy.dst_level).max(1)
                })
                .count()
                >= self.size_info.all_offsets.len();

        let plan = self
            .with_group(|g| {
                if !deferred.superseded.is_empty() && g.any_modified() {
                    // GPU data takes precedence over guest memory, but the copy was going
                    // to replace that of these slices.
                    let range = self.range();
                    for &(layer, level) in &deferred.superseded {
                        if let Some(slice) =
                            self.guest_slice(&info, range.total_size(), layer, level)
                        {
                            g.clear_modified_range(&range.slice(slice.offset, slice.size));
                        }
                    }
                }
                g.synchronize_memory_range_plan(self.first_layer, self.first_level, slices, levels)
            })
            .unwrap_or(TextureSyncPlan::None);
        let loads_any = if was_placeholder {
            // The other slices have to be restored unless the copies fill all of it.
            let loads_all = !copies_all
                && (!placeholder_was_discarded || !matches!(plan, TextureSyncPlan::None));
            if loads_all {
                let range = self.range();
                flush_pending_async_evictions_overlapping(
                    &self.physical_memory,
                    &self.context,
                    &range,
                );
                self.synchronize_full();
            }
            loads_all
        } else {
            match plan {
                TextureSyncPlan::None => false,
                TextureSyncPlan::Full => {
                    self.synchronize_full();
                    true
                }
                TextureSyncPlan::Partial {
                    handles,
                    any_gpu_modified,
                } => {
                    if self.synchronize_partial(&handles, any_gpu_modified) {
                        self.note_loaded();
                    } else {
                        self.synchronize_full();
                    }
                    true
                }
            }
        };
        self.execute_deferred_copies(deferred.copies, loads_any);
    }

    /// Resolves the deferred copies of this storage texture, each against its own slice
    /// only. Those from sources that are still bound stay deferred, as these may be
    /// written again.
    ///
    /// `is_host_lost` is whether the host texture lacks the data of earlier executions.
    fn take_deferred_copies(&self, is_host_lost: bool) -> DeferredCopyPlan<R> {
        let mut copies = Vec::new();
        let mut superseded = Vec::new();
        let mut deps = self.copy_deps.lock();
        let deferred = std::mem::take(&mut deps.deferred);
        for item in deferred {
            let Some(src) = item.src.upgrade() else {
                continue;
            };
            // Writes before the copy was deferred are not pending anymore.
            let is_superseded = self.is_deferred_slice_written(&item, &src);
            let is_bound = !is_superseded && src.is_actively_bound();
            if !is_bound {
                src.copy_dependents_notified.store(false, Ordering::Release);
                src.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
            }
            if is_superseded {
                // A fresh CPU write supersedes any earlier deferred GPU copy.
                superseded.push((item.dst_layer, item.dst_level));
                continue;
            }
            copies.push(PendingSliceCopy {
                dst_layer: item.dst_layer,
                dst_level: item.dst_level,
                src_layer: item.src_layer,
                src_level: item.src_level,
                is_current: !is_host_lost
                    && is_bound
                    && item.write_seq == Some(src.copy_write_seq()),
                src,
            });
            if is_bound {
                deps.deferred.push(item);
            }
        }
        self.publish_deferred_hint_locked(&deps);
        if deps.deferred.is_empty() {
            self.sync_flags
                .fetch_and(!SYNC_FLAG_DEFERRED_COPIES, Ordering::Release);
        }
        drop(deps);
        DeferredCopyPlan { copies, superseded }
    }

    /// Whether the guest CPU wrote to the slice that `item` copies to since it was
    /// deferred or last executed.
    ///
    /// Where that is tracked together with other slices, the memory of `src`, which is the
    /// same, has to be written too.
    fn is_deferred_slice_written(&self, item: &DeferredSliceCopy<R>, src: &Self) -> bool {
        if !self.has_tracking_dirty_fast() {
            return false;
        }
        let is_marked_modified =
            Self::subresource_range_mask(self.view_levels, item.dst_layer, item.dst_level, 1, 1)
                .is_none_or(|bit| {
                    self.subresource_modified_mask.load(Ordering::Acquire) & bit != 0
                });
        let (is_written, is_exact) = self
            .with_group(|g| {
                let is_exact = Self::tracks_single_slices(g);
                // GPU data takes precedence over guest memory. If the slice itself has any,
                // it is from an earlier execution, as deferring a copy clears it.
                let is_gpu_modified = if is_exact {
                    item.write_seq.is_some() && is_marked_modified && g.any_modified()
                } else {
                    g.any_modified()
                };
                let is_written = !is_gpu_modified
                    && g.check_dirty_range(item.dst_layer, item.dst_level, 1, 1, false);
                (is_written, is_exact)
            })
            .unwrap_or((false, true));
        is_written
            && (is_exact
                || (src.has_tracking_dirty_fast()
                    && src
                        .with_group(|g| {
                            g.check_dirty_range(item.src_layer, item.src_level, 1, 1, false)
                        })
                        .unwrap_or(false)))
    }

    /// Executes `copies`, except for those that are current, unless guest memory was
    /// loaded over what they copied (`is_overwritten`).
    fn execute_deferred_copies(&self, copies: Vec<PendingSliceCopy<R>>, is_overwritten: bool) {
        let mut any_copied = false;
        for copy in copies {
            if copy.is_current && !is_overwritten {
                continue;
            }
            let PendingSliceCopy {
                dst_layer,
                dst_level,
                src,
                src_layer,
                src_level,
                ..
            } = copy;
            // Sampled first: what is written from here on may not be copied.
            let write_seq = src.copy_write_seq();
            if !src.copy_slice_to(self, src_layer, dst_layer, src_level, dst_level) {
                continue;
            }
            any_copied = true;
            if src.is_gpu_modified() {
                self.with_group(|g| {
                    g.signal_modified_range(dst_layer, dst_level, 1, 1);
                });
                if let Some(bit) =
                    Self::subresource_range_mask(self.view_levels, dst_layer, dst_level, 1, 1)
                {
                    self.subresource_modified_mask
                        .fetch_or(bit, Ordering::Release);
                }
            }
            if self.has_deferred_copies() {
                let mut deps = self.copy_deps.lock();
                if let Some(item) = deps.deferred.iter_mut().find(|d| {
                    d.dst_layer == dst_layer
                        && d.dst_level == dst_level
                        && d.src_layer == src_layer
                        && d.src_level == src_level
                        && std::ptr::eq(d.src.as_ptr(), Arc::as_ptr(&src))
                }) {
                    item.write_seq = Some(write_seq);
                }
            }
        }
        if any_copied {
            self.clear_sysram_contents_discarded();
            self.state.write().has_data = true;
        }
    }

    /// Finds a single slice in the `total_size` bytes of guest memory. `None` if it is not
    /// known exactly where it is.
    fn guest_slice(
        &self,
        info: &TextureInfo,
        total_size: u64,
        layer: i32,
        level: i32,
    ) -> Option<GuestSlice> {
        let offset = self.guest_slice_offset(info, layer, level)?;
        let size = *self
            .size_info
            .slice_sizes
            .get(usize::try_from(level).ok()?)?;
        let size = u64::try_from(size)
            .ok()?
            .min(total_size.checked_sub(offset)?);
        (size > 0).then_some(GuestSlice {
            layer,
            level,
            offset,
            size,
        })
    }

    /// Loads only the slices of `dirty_handles` from guest memory, each converted and
    /// uploaded on its own. The others keep what they have, which may be GPU data that is
    /// newer than guest memory (`any_gpu_modified`). Mirrors C# `SynchronizePartial`.
    ///
    /// Returns `false` if [`Self::synchronize_full`] has to be used instead.
    fn synchronize_partial(
        &self,
        dirty_handles: &[DirtyTextureHandle],
        any_gpu_modified: bool,
    ) -> bool {
        let diag_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let info = {
            let state = self.state.read();
            // The first load has to initialize all slices, including those that are not
            // mapped, unless the GPU already did.
            let is_first_load = !state.has_data && !any_gpu_modified;
            let is_scaled = (state.scale_factor - 1.0).abs() > f32::EPSILON;
            if state.host_texture.is_none()
                || is_first_load
                || (is_scaled && !can_scale_blit_info(&state.info))
            {
                return false;
            }
            state.info
        };
        // The slices are those of the storage, which a view does not know the layout of.
        if self.is_view_texture
            || self.is_sparse_virtual()
            || !can_load_slices(&info, self.context.capabilities())
        {
            return false;
        }
        let range = self.range();
        let Some(slices) = self.guest_slices_of(&info, dirty_handles, range.total_size()) else {
            return false;
        };

        let mut uploaded_bytes = 0;
        let dropped_mips = i32::from(self.dropped_mips());
        for slice in slices.iter().filter(|slice| slice.level >= dropped_mips) {
            let data = self.read_guest_data(&range.slice(slice.offset, slice.size));
            let host_data = self.convert_to_host_compatible_format(&data, slice.level, true);
            read_buffer::recycle(data);
            if !self.upload_1x_host_slice(host_data, slice.layer, slice.level) {
                return false;
            }
            uploaded_bytes += slice.size;
        }

        let stale_data = {
            let mut state = self.state.write();
            state.has_data = true;
            if !any_gpu_modified {
                self.set_last_written_format(&mut state, None);
            }
            self.take_current_data(&mut state)
        };
        self.invalidate_linear_readback_seq();
        if let Some(stale_data) = stale_data {
            read_buffer::recycle(stale_data);
        }

        if let Some(t0) = diag_t0 {
            record_diag_texture_upload(
                ryujinx_memory::range::AddressRange::address(&range.get_sub_range(0)),
                info.width,
                info.height,
                info.get_layers(),
                info.levels,
                info.is_linear,
                info.format_info.format,
                uploaded_bytes,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0),
            );
        }
        true
    }

    /// Lists every slice that `handles` cover once, ordered by layer and level.
    ///
    /// Returns `None` if there are none, or if one of them is not completely within the
    /// `total_size` bytes of guest memory.
    fn guest_slices_of(
        &self,
        info: &TextureInfo,
        handles: &[DirtyTextureHandle],
        total_size: u64,
    ) -> Option<Vec<GuestSlice>> {
        let is_3d = info.target == Target::Texture3D;
        let mut slices = Vec::new();
        for handle in handles {
            let end_level = (handle.base_level + handle.levels).min(info.levels);
            for level in handle.base_level..end_level {
                let level_slices = if is_3d {
                    (info.get_slices() >> level).max(1)
                } else {
                    info.get_slices()
                };
                let end_layer = (handle.base_layer + handle.layers).min(level_slices);
                for layer in handle.base_layer..end_layer {
                    let offset = self.guest_slice_offset(info, layer, level)?;
                    let size = *self
                        .size_info
                        .slice_sizes
                        .get(usize::try_from(level).ok()?)?;
                    let size = u64::try_from(size).ok()?;
                    let end = offset.checked_add(size)?;
                    debug_assert!(offset >= handle.offset && end <= handle.offset + handle.size);
                    if end > total_size {
                        return None;
                    }
                    slices.push(GuestSlice {
                        layer,
                        level,
                        offset,
                        size,
                    });
                }
            }
        }
        slices.sort_unstable_by_key(|slice| (slice.layer, slice.level));
        slices.dedup_by_key(|slice| (slice.layer, slice.level));
        (!slices.is_empty()).then_some(slices)
    }

    /// Byte offset of a slice from the start of the texture in guest memory. `None` if it
    /// is not known exactly.
    fn guest_slice_offset(&self, info: &TextureInfo, layer: i32, level: i32) -> Option<u64> {
        if info.target != Target::Texture3D {
            return Some(self.size_info.layer_level_offset_u64(layer, level));
        }
        let level_start: i32 = (0..level)
            .map(|level| (info.get_slices() >> level).max(1))
            .sum();
        let index = usize::try_from(level_start + layer).ok()?;
        let offset = *self.size_info.all_offsets.get(index)?;
        if offset == i32::MAX {
            // Saturated, unlike the offsets of layers.
            return None;
        }
        u64::try_from(offset).ok()
    }

    /// Like [`Self::upload_1x_host_data`], but only for a single slice. The others are
    /// not scaled again either. Does nothing if the host texture lacks the guest `level`.
    fn upload_1x_host_slice(&self, host_data: Vec<u8>, layer: i32, level: i32) -> bool {
        let level = level - i32::from(self.dropped_mips());
        if level < 0 {
            return true;
        }
        let mut state = self.state.write();
        let info = state.info;
        let scale = state.scale_factor;
        if (scale - 1.0).abs() <= f32::EPSILON {
            let Some(host_texture) = state.host_texture.as_ref() else {
                return false;
            };
            host_texture.set_data_layer_level(host_data, layer, level);
            drop(state);
            self.clear_sysram_contents_discarded();
            return true;
        }
        if state.host_texture.is_none() || !can_scale_blit_info(&info) {
            return false;
        }
        let src_ci = self.host_create_info(&info, 1.0);
        let dst_ci = self.host_create_info(&info, scale);
        if level >= dst_ci.levels {
            // Scaled down textures may not have the last levels.
            return true;
        }
        self.touch_staging();
        if state.set_host_texture.is_none() {
            state.set_host_texture = Some(self.context.renderer().create_texture(src_ci));
        }
        let TextureState {
            host_texture,
            set_host_texture,
            ..
        } = &*state;
        let (Some(host_texture), Some(staging)) =
            (host_texture.as_ref(), set_host_texture.as_ref())
        else {
            return false;
        };
        staging.set_data_layer_level(host_data, layer, level);
        let format = info.format_info.format;
        let linear_filter = !format.is_depth_or_stencil() && !format.is_int();
        blit_single_slice(
            staging,
            &src_ci,
            layer,
            level,
            host_texture,
            &dst_ci,
            layer,
            level,
            linear_filter,
            None,
        );
        drop(state);
        self.clear_sysram_contents_discarded();
        true
    }

    /// Uploads 1x host-compatible texel bytes to the host texture, routing
    /// through a 1x staging texture and GPU scale blit whenever this texture
    /// is resolution-scaled (`scale_factor != 1.0`).
    fn upload_1x_host_data(&self, host_data: Vec<u8>) -> bool {
        let mut state = self.state.write();
        if state.host_texture.is_none() {
            return false;
        }
        let scale = state.scale_factor;
        self.set_last_written_format(&mut state, None);
        if (scale - 1.0).abs() <= f32::EPSILON {
            if let Some(host_texture) = state.host_texture.as_ref() {
                host_texture.set_data(host_data);
                drop(state);
                self.clear_sysram_contents_discarded();
                return true;
            }
            return false;
        }
        let info = state.info;
        let src_ci = self.host_create_info(&info, 1.0);
        let dst_ci = self.host_create_info(&info, scale);
        self.touch_staging();
        if state.set_host_texture.is_none() {
            state.set_host_texture = Some(self.context.renderer().create_texture(src_ci));
        }
        let TextureState {
            host_texture,
            set_host_texture,
            ..
        } = &*state;
        if let (Some(host_tex), Some(staging)) = (host_texture.as_ref(), set_host_texture.as_ref())
        {
            staging.set_data(host_data);
            if can_scale_blit_info(&info) {
                blit_host_texture_scaled(staging, &src_ci, host_tex, &dst_ci, &info, None);
            }
            drop(state);
            self.clear_sysram_contents_discarded();
            true
        } else {
            false
        }
    }

    /// Uploads already-deswizzled linear texel bytes from a borrowed slice,
    /// avoiding temporary `Vec<u8>` allocations when the format is natively
    /// host-compatible (e.g. NV12 `R8Unorm`/`R8G8Unorm` video streams).
    pub fn set_data_linear_slice(&self, linear_data: &[u8]) -> bool {
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(true);
        }
        self.clear_superseded();
        let info = self.info();
        let caps = self.context.capabilities();
        if needs_host_format_conversion(info.format_info.format, info.target, caps) {
            return self.set_data_linear(linear_data.to_vec());
        }
        let uploaded = self.upload_1x_host_data_slice(linear_data);
        if uploaded {
            let mut state = self.state.write();
            state.has_data = true;
            self.set_current_data(&mut state, None);
            drop(state);
            self.invalidate_linear_readback_seq();
        }
        uploaded
    }

    /// Borrowed-slice counterpart of [`Self::upload_1x_host_data`].
    fn upload_1x_host_data_slice(&self, host_data: &[u8]) -> bool {
        let mut state = self.state.write();
        if state.host_texture.is_none() {
            return false;
        }
        let scale = state.scale_factor;
        self.set_last_written_format(&mut state, None);
        if (scale - 1.0).abs() <= f32::EPSILON {
            if let Some(host_texture) = state.host_texture.as_ref() {
                host_texture.set_data_slice(host_data);
                drop(state);
                self.clear_sysram_contents_discarded();
                return true;
            }
            return false;
        }
        let info = state.info;
        let src_ci = self.host_create_info(&info, 1.0);
        let dst_ci = self.host_create_info(&info, scale);
        self.touch_staging();
        if state.set_host_texture.is_none() {
            state.set_host_texture = Some(self.context.renderer().create_texture(src_ci));
        }
        let TextureState {
            host_texture,
            set_host_texture,
            ..
        } = &*state;
        if let (Some(host_tex), Some(staging)) = (host_texture.as_ref(), set_host_texture.as_ref())
        {
            staging.set_data_slice(host_data);
            if can_scale_blit_info(&info) {
                blit_host_texture_scaled(staging, &src_ci, host_tex, &dst_ci, &info, None);
            }
            drop(state);
            self.clear_sysram_contents_discarded();
            true
        } else {
            false
        }
    }

    /// Uploads already-deswizzled linear texel bytes for this texture,
    /// converting host-incompatible formats (e.g. R5G6B5/R4G4B4A4/BCn/ASTC)
    /// before handing the bytes to the host texture (mirrors C#
    /// `Texture.SetData` called by `DmaClass`).
    ///
    /// Returns `false` if there is no host texture, or if it lacks some of the levels.
    pub fn set_data_linear(&self, linear_data: Vec<u8>) -> bool {
        if self.dropped_mips() > 0 {
            return false;
        }
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(true);
        }
        self.clear_superseded();
        let info = self.info();
        let fmt = info.format_info;
        let host_data = convert_host_incompatible_format(
            linear_data,
            &HostFormatConversion {
                format: fmt.format,
                target: info.target,
                block_width: i32::from(fmt.block_width),
                block_height: i32::from(fmt.block_height),
                width: info.width,
                height: info.height,
                slice_depth: info.get_depth(),
                levels: info.levels,
                layers: info.get_layers(),
            },
            self.context.capabilities(),
            self.recompresses_astc(),
        );
        let uploaded = self.upload_1x_host_data(host_data);
        if uploaded {
            let mut state = self.state.write();
            state.has_data = true;
            self.set_current_data(&mut state, None);
            drop(state);
            self.invalidate_linear_readback_seq();
        }
        uploaded
    }

    /// Like [`Self::set_data_linear`], but uploads only `level` of the first layer.
    ///
    /// Returns `false` if there is no host texture, or if it cannot hold the data as it
    /// is, because it is scaled or has another format than the guest texture.
    pub fn set_data_linear_level(&self, linear_data: Vec<u8>, level: i32) -> bool {
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        self.clear_superseded();
        let mut state = self.state.write();
        let info = state.info;
        if (state.scale_factor - 1.0).abs() > f32::EPSILON
            || needs_host_format_conversion(
                info.format_info.format,
                info.target,
                self.context.capabilities(),
            )
        {
            return false;
        }
        let Some(host_texture) = state.host_texture.as_ref() else {
            return false;
        };
        host_texture.set_data_layer_level(linear_data, 0, level);
        self.set_last_written_format(&mut state, None);
        state.has_data = true;
        self.set_current_data(&mut state, None);
        drop(state);
        self.clear_sysram_contents_discarded();
        self.invalidate_linear_readback_seq();
        true
    }

    /// Like [`Self::set_data_linear_level`], but uploads only the `region` of a layer and
    /// level, which `linear_rect` has the tightly packed rows of. The rest keeps what it
    /// has, so the texture has to be synchronized before.
    ///
    /// Has to be followed by [`Self::signal_modified`]. Returns `false` without changing
    /// anything if the host texture cannot take the data as it is, or if textures that
    /// this one shares memory with would have to be updated along with it.
    pub fn set_data_linear_region(
        &self,
        linear_rect: Vec<u8>,
        layer: i32,
        level: i32,
        region: Rectangle<i32>,
    ) -> bool {
        if self.is_disposed()
            || self.has_deferred_copies()
            || self
                .with_group(TextureGroup::has_incompatible_overlaps)
                .unwrap_or(true)
        {
            return false;
        }
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }
        self.clear_superseded();
        {
            let mut state = self.state.write();
            let info = state.info;
            if (state.scale_factor - 1.0).abs() > f32::EPSILON
                || !matches!(info.target, Target::Texture2D | Target::Texture2DArray)
                || info.samples_in_x != 1
                || info.samples_in_y != 1
                || info.format_info.is_compressed()
                || info.format_info.format.is_depth_or_stencil()
                || needs_host_format_conversion(
                    info.format_info.format,
                    info.target,
                    self.context.capabilities(),
                )
                || !(0..info.get_slices()).contains(&layer)
                || !(0..info.levels).contains(&level)
                || !is_region_of(
                    &region,
                    (info.width >> level).max(1),
                    (info.height >> level).max(1),
                )
            {
                return false;
            }
            let size = i64::from(region.width)
                * i64::from(region.height)
                * i64::from(info.format_info.bytes_per_pixel);
            if i64::try_from(linear_rect.len()) != Ok(size) {
                return false;
            }
            let Some(host_texture) = state.host_texture.as_ref() else {
                return false;
            };
            host_texture.set_data_region(linear_rect, layer, level, region);
            self.set_last_written_format(&mut state, None);
            state.has_data = true;
            self.set_current_data(&mut state, None);
        }
        self.clear_sysram_contents_discarded();
        self.invalidate_linear_readback_seq();
        // Guest writes are compared with what the storage was last loaded from, which the
        // host texture no longer holds.
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                let mut ss = storage.state.write();
                storage.set_current_data(&mut ss, None);
                drop(ss);
                storage.invalidate_linear_readback_seq();
            }
        }
        true
    }

    /// Notes that all of the texture was just filled with linear data that has the hash
    /// `content`. Has to be called after [`Self::signal_modified`].
    ///
    /// Only for textures with a single level and layer.
    pub fn note_whole_upload(&self, content: (u64, u64)) {
        if self.is_view_texture {
            return;
        }
        let Some(group_seq) = self.with_group(TextureGroup::modified_sequence) else {
            return;
        };
        let modified_sequence = group_seq.max(self.storage_modified_seq.load(Ordering::Acquire));
        {
            let mut state = self.state.write();
            state.whole_upload = Some(WholeUpload {
                content,
                modified_sequence,
                invalidated_sequence: state.invalidated_sequence,
            });
        }
        // Image stores have to be signalled again even though the texture is modified.
        if !self.has_whole_upload.swap(true, Ordering::AcqRel) {
            self.bump_bindless_store_gen_if_exposed();
        }
    }

    /// Whether nothing would change if the texture was filled with linear data, because
    /// it was filled with the same before and nobody wrote to it since.
    ///
    /// Videos are often played at a fraction of the frame rate, but copied to a texture
    /// for every frame regardless.
    ///
    /// `sample` is made of a small part of the data (see `sample_bytes_128`), and
    /// `content` returns the hash of all of it, which is only needed if a repetition is
    /// likely. Has to be called once per upload.
    #[must_use]
    pub fn is_repeated_upload(
        &self,
        sample: (u64, u64),
        content: impl FnOnce() -> (u64, u64),
    ) -> bool {
        let is_likely = self.repeat_predictor.lock().predict(sample);
        let held = is_likely.then(|| self.held_whole_upload()).flatten();
        let is_repeated = held.is_some_and(|held| held == content());
        let mut predictor = self.repeat_predictor.lock();
        if is_likely {
            predictor.record(held.is_some(), is_repeated);
        } else {
            predictor.record_change();
        }
        is_repeated
    }

    /// Whether to call [`Self::note_whole_upload`] for the data that was last passed to
    /// [`Self::is_repeated_upload`]. Hashing it is a waste of time if it keeps changing.
    #[must_use]
    pub fn wants_whole_upload_hash(&self) -> bool {
        !self.is_view_texture && self.repeat_predictor.lock().wants_hash()
    }

    /// Returns the hash of the linear data that the texture is filled with, if it is
    /// known and nobody wrote to the texture since.
    fn held_whole_upload(&self) -> Option<(u64, u64)> {
        // Neither written by the CPU nor waiting for a copy from another texture, and
        // not a render target, which draws write to without any further notice.
        if self.is_view_texture
            || !self.has_whole_upload.load(Ordering::Acquire)
            || self.sync_flags.load(Ordering::Acquire) != 0
            || self.is_actively_bound()
        {
            return None;
        }
        let upload = {
            let state = self.state.read();
            state.whole_upload.filter(|upload| {
                state.host_texture.is_some()
                    && upload.invalidated_sequence == state.invalidated_sequence
            })?
        };
        // With textures that this one shares memory with but no data, it matters
        // who was written last.
        let is_current = self.with_group(|group| {
            !group.has_incompatible_overlaps()
                && group
                    .modified_sequence()
                    .max(self.storage_modified_seq.load(Ordering::Acquire))
                    == upload.modified_sequence
        });
        is_current.unwrap_or(false).then_some(upload.content)
    }

    /// Has the next [`Self::is_repeated_upload`] fail, for changes to the host texture
    /// that are not reported by [`Self::signal_modified`].
    fn forget_whole_upload(&self) {
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                storage.has_whole_upload.store(false, Ordering::Release);
            }
        } else {
            self.has_whole_upload.store(false, Ordering::Release);
        }
    }

    /// Reprotects guest pages and clears any pending CPU-dirty / deferred-copy
    /// flags without performing a guest->host upload. Used by `DmaClass` when a
    /// full single-mip, single-layer overwrite is about to upload fresh bytes
    /// directly via `set_data_linear*`.
    pub fn reprotect_without_upload(&self) {
        let prev = self.sync_flags.fetch_and(
            !(SYNC_FLAG_DIRTY | SYNC_FLAG_DEFERRED_COPIES),
            Ordering::AcqRel,
        );
        if (prev & SYNC_FLAG_DEFERRED_COPIES) != 0 {
            let mut deps = self.copy_deps.lock();
            deps.deferred.clear();
            self.clear_deferred_hint_locked();
        }
        if (prev & SYNC_FLAG_DIRTY) != 0 {
            self.with_group(TextureGroup::reprotect_all);
        }
        if !self.state.read().has_data {
            self.state.write().has_data = true;
        }
    }

    /// Fully synchronizes guest -> host memory: reads the texture's guest data,
    /// deswizzles it into the host layout, and uploads it to the host texture.
    /// Mirrors C# `Texture.SynchronizeFull`, routing through a 1x staging
    /// texture + GPU scale blit when `scale_factor != 1.0`.
    ///
    /// Once a texture has been updated from CPU memory at least
    /// `BYTE_COMPARISON_SWITCH_THRESHOLD` times (up to 64 MiB), switches to
    /// byte-by-byte comparison against `current_data`:
    /// - Skips deswizzle + host upload completely when guest bytes are unchanged.
    /// - For single-level, single-layer uncompressed 2D linear textures, uploads
    ///   only the modified `[min_y..max_y)` row band via `set_data_region`
    ///   (cutting multi-megabyte per-frame UI/atlas uploads by 10-50x).
    pub fn synchronize_full(&self) {
        let (max_byte_cmp_bl, max_byte_cmp_linear, current_data_cap) = host_current_data_limits();
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(true);
        }
        self.unmark_superseded();
        const GPU_CLEAR_ZERO_MIN_BYTES: usize = 256 * 1024;
        let diag_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let range = self.range();
        let total_bytes = range.total_size() as usize;
        self.forget_whole_upload();
        self.note_loaded();

        if let Some(uploaded_bytes) = self.synchronize_modified_pieces(&range) {
            if let Some(t0) = diag_t0.filter(|_| uploaded_bytes > 0) {
                let info = self.info();
                record_diag_texture_upload(
                    ryujinx_memory::range::AddressRange::address(&range.get_sub_range(0)),
                    info.width,
                    info.height,
                    info.get_layers(),
                    info.levels,
                    info.is_linear,
                    info.format_info.format,
                    uploaded_bytes,
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0),
                );
            }
            return;
        }

        // Zero-allocation GPU clear fast path for freshly zero-initialized
        // multi-MiB uncompressed render targets, depth buffers, and shadow
        // atlases: verifies guest bytes via a 64 KiB stack scan and clears the
        // host image on GPU via `vkCmdClearColorImage`/`vkCmdClearDepthStencilImage`
        // (eliminating 2x multi-MiB CPU Vec allocations, deswizzle, and Vulkan
        // staging buffer transfers).
        if total_bytes >= GPU_CLEAR_ZERO_MIN_BYTES {
            let can_try_gpu_zero = {
                let state = self.state.read();
                let next_count = state.update_count.saturating_add(1);
                let max_cmp_bytes = if state.info.is_linear {
                    max_byte_cmp_linear
                } else {
                    max_byte_cmp_bl
                };
                let within_cap = state.current_data.is_some()
                    || current_data_total_bytes().saturating_add(total_bytes as u64)
                        <= current_data_cap;
                let needs_cmp_history = next_count >= BYTE_COMPARISON_SWITCH_THRESHOLD
                    && total_bytes <= max_cmp_bytes
                    && within_cap;
                !needs_cmp_history
                    && !state.info.format_info.is_compressed()
                    && !needs_host_format_conversion(
                        state.info.format_info.format,
                        state.info.target,
                        self.context.capabilities(),
                    )
                    && state
                        .host_texture
                        .as_ref()
                        .is_some_and(ryujinx_graphics_gal::Texture::supports_clear_zero)
            };
            if can_try_gpu_zero && self.physical_memory.is_range_all_zero_multi(&range) {
                let cleared_info = {
                    let mut state = self.state.write();
                    let cleared = state
                        .host_texture
                        .as_ref()
                        .is_some_and(ryujinx_graphics_gal::Texture::clear_zero);
                    if cleared {
                        state.update_count = state.update_count.saturating_add(1);
                        self.set_last_written_format(&mut state, None);
                        self.set_current_data(&mut state, None);
                        state.has_data = true;
                        Some(state.info)
                    } else {
                        None
                    }
                };
                if let Some(info) = cleared_info {
                    self.clear_sysram_contents_discarded();
                    self.invalidate_linear_readback_seq();
                    if let Some(t0) = diag_t0 {
                        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                        let addr =
                            ryujinx_memory::range::AddressRange::address(&range.get_sub_range(0));
                        record_diag_texture_upload(
                            addr,
                            info.width,
                            info.height,
                            info.get_layers(),
                            info.levels,
                            info.is_linear,
                            info.format_info.format,
                            total_bytes as u64,
                            ns,
                        );
                    }
                    return;
                }
            }
        }

        let mut timer = UploadStageTimer::start(diag_t0.is_some());
        let data = self.read_guest_data(&range);
        timer.finish_stage(UploadStage::Read);

        let (info, scale, prev_data_opt, should_store_cmp) = {
            let mut state = self.state.write();
            state.update_count = state.update_count.saturating_add(1);
            let max_cmp_bytes = if state.info.is_linear {
                max_byte_cmp_linear
            } else {
                max_byte_cmp_bl
            };
            let within_size = state.update_count >= BYTE_COMPARISON_SWITCH_THRESHOLD
                && data.len() <= max_cmp_bytes
                && !data.is_empty();
            let had_current = state.current_data.is_some();
            let can_store_cmp = within_size
                && (had_current
                    || current_data_total_bytes().saturating_add(data.len() as u64)
                        <= current_data_cap);
            let prev = if within_size {
                self.take_current_data(&mut state)
            } else {
                self.set_current_data(&mut state, None);
                None
            };
            (state.info, state.scale_factor, prev, can_store_cmp)
        };

        let mut uploaded_bytes = data.len() as u64;
        let mut did_partial_or_skip = false;
        // The buffer that is not needed anymore, whichever it is.
        let mut unused = None;
        if let Some(mut prev) = prev_data_opt {
            if prev.len() == data.len() {
                if prev == data {
                    // Guest memory bytes are identical to last upload: skip
                    // deswizzle and Vulkan staging transfer completely.
                    read_buffer::recycle(data);
                    let mut state = self.state.write();
                    self.set_current_data(&mut state, Some(prev));
                    state.has_data = true;
                    return;
                }
                if !info.is_linear && data.len() >= 1024 * 1024 {
                    static BL_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *BL_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                        static BL_CNT: AtomicU64 = AtomicU64::new(0);
                        let n = BL_CNT.fetch_add(1, Ordering::Relaxed);
                        if n < 12 {
                            let mut diff_pages = 0usize;
                            let mut first_pg = usize::MAX;
                            let mut last_pg = 0usize;
                            let total_pages = data.len().div_ceil(4096);
                            for (pg, (a, b)) in prev.chunks(4096).zip(data.chunks(4096)).enumerate()
                            {
                                if a != b {
                                    diff_pages += 1;
                                    if first_pg == usize::MAX {
                                        first_pg = pg;
                                    }
                                    last_pg = pg;
                                }
                            }
                            let addr = ryujinx_memory::range::AddressRange::address(
                                &self.range().get_sub_range(0),
                            );
                            let first_diff = prev.iter().zip(&data).position(|(a, b)| a != b);
                            let last_diff = prev.iter().zip(&data).rposition(|(a, b)| a != b);
                            let bytes = |d: &[u8]| {
                                let at = first_diff.unwrap_or(0) & !15;
                                d[at..(at + 32).min(d.len())].to_vec()
                            };
                            eprintln!(
                                "[diag-tup-bl] #{n} addr={addr:#x} {}x{} {:?} diff_pages={diff_pages}/{total_pages} span=[{first_pg}..={last_pg}] {:?} layers={} levels={} samples={} gob_z={} tile_x={} scale={scale} view={} group_modified={} ranges={} bytes=[{first_diff:?}..={last_diff:?}] {:02x?} -> {:02x?}",
                                info.width,
                                info.height,
                                info.format_info.format,
                                info.target,
                                info.get_layers(),
                                info.levels,
                                info.samples(),
                                info.gob_blocks_in_z,
                                info.gob_blocks_in_tile_x,
                                self.is_view(),
                                self.is_gpu_modified(),
                                range.count(),
                                bytes(&prev),
                                bytes(&data),
                            );
                        }
                    }
                }
                // Linear 2D single-mip, single-layer host-compatible unscaled
                // fast path: upload only the changed row band `[min_y, max_y)`.
                let caps = self.context.capabilities();
                let fmt = info.format_info;
                let bpp = usize::from(fmt.bytes_per_pixel.max(1));
                let row_bytes = (info.width.max(0) as usize).saturating_mul(bpp);
                let stride = usize::try_from(info.stride).unwrap_or(0);
                let can_upload_parts = (scale - 1.0).abs() <= f32::EPSILON
                    && !needs_host_format_conversion(fmt.format, info.target, caps);
                if info.is_linear
                    && partial_upload::is_single_2d_image(&info)
                    && can_upload_parts
                    && info.height > 1
                    && row_bytes > 0
                    && stride >= row_bytes
                    && stride.saturating_mul(info.height as usize) <= data.len()
                {
                    let h = info.height as usize;
                    let mut min_y = h;
                    let mut max_y = 0usize;
                    for y in 0..h {
                        let off = y * stride;
                        if prev[off..off + row_bytes] != data[off..off + row_bytes] {
                            if min_y == h {
                                min_y = y;
                            }
                            max_y = y + 1;
                        }
                    }
                    if min_y < max_y {
                        let band_h = max_y - min_y;
                        // Only take partial band path when it actually saves upload work.
                        if band_h * 4 <= h * 3 {
                            let band_bytes = band_h * row_bytes;
                            let mut band = Vec::with_capacity(band_bytes);
                            for y in min_y..max_y {
                                let off = y * stride;
                                band.extend_from_slice(&data[off..off + row_bytes]);
                                prev[off..off + row_bytes]
                                    .copy_from_slice(&data[off..off + row_bytes]);
                            }
                            let region = Rectangle::new(0, min_y as i32, info.width, band_h as i32);
                            let mut state = self.state.write();
                            if let Some(host_texture) = state.host_texture.as_ref() {
                                host_texture.set_data_region(band, 0, 0, region);
                                state.has_data = true;
                                self.set_current_data(&mut state, Some(std::mem::take(&mut prev)));
                                drop(state);
                                self.clear_sysram_contents_discarded();
                                uploaded_bytes = band_bytes as u64;
                                did_partial_or_skip = true;
                            }
                        }
                    } else {
                        // Only stride padding differed; all live pixels unchanged.
                        let mut state = self.state.write();
                        self.set_current_data(&mut state, Some(data));
                        state.has_data = true;
                        return;
                    }
                } else if let Some(layout) = BlockLayout::new(&info).filter(|layout| {
                    can_upload_parts
                        && layout.total_bytes() <= data.len()
                        && !self.partial_updates.lock().expects_large_update()
                }) {
                    // Block-linear textures: upload only the changed blocks.
                    let mut changed = ChangedBlocks::default();
                    if layout.update(&mut prev, 0, &data, &mut changed) {
                        if changed.is_empty() {
                            // Only padding past the last block differed.
                            let mut state = self.state.write();
                            self.set_current_data(&mut state, Some(data));
                            state.has_data = true;
                            return;
                        }
                        self.partial_updates.lock().note_full_compare(
                            &self.physical_memory,
                            &range,
                            &layout,
                            &changed,
                        );
                        let current = std::mem::take(&mut prev);
                        if let Some(bytes) = self.upload_changed_blocks(&layout, &changed, current)
                        {
                            uploaded_bytes = bytes;
                            did_partial_or_skip = true;
                        }
                    } else {
                        self.partial_updates.lock().note_large_update();
                    }
                }
            }
            unused = Some(prev);
        }

        timer.finish_stage(UploadStage::Compare);
        if did_partial_or_skip {
            read_buffer::recycle(data);
        } else {
            let host_data = self.convert_full_to_host_data(&data);
            timer.finish_stage(UploadStage::Convert);
            // Only a result that the ASTC cache keeps as well is still shared.
            let _ = match Arc::try_unwrap(host_data) {
                Ok(owned) => self.upload_1x_host_data(owned),
                Err(shared) => self.upload_1x_host_data_slice(&shared),
            };
            timer.finish_stage(UploadStage::Submit);
            let mut state = self.state.write();
            state.has_data = true;
            if should_store_cmp {
                self.set_current_data(&mut state, Some(data));
            } else {
                read_buffer::recycle(data);
            }
        }
        self.invalidate_linear_readback_seq();
        if let Some(unused) = unused {
            read_buffer::recycle(unused);
        }
        if let Some(t0) = diag_t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
            let addr = ryujinx_memory::range::AddressRange::address(&self.range().get_sub_range(0));
            record_diag_texture_upload(
                addr,
                info.width,
                info.height,
                info.get_layers(),
                info.levels,
                info.is_linear,
                info.format_info.format,
                uploaded_bytes,
                ns,
            );
        }
    }

    /// Clears initial write-tracking dirtiness and arms page write protection
    /// ahead of parallel guest-memory reading + ASTC conversion so any
    /// concurrent guest CPU write during Pass 2 re-dirties `SYNC_FLAG_DIRTY`.
    pub(crate) fn reprotect_before_initial_preconvert(&self) {
        let info = self.info();
        let _ = self.with_group(|g| {
            g.synchronize_memory_range_plan(
                self.first_layer,
                self.first_level,
                info.get_slices(),
                info.levels,
            )
        });
    }

    /// Reads guest bytes and converts them to host-compatible format without
    /// touching host Vulkan objects or mutating texture state (`Send + Sync`,
    /// safe to execute across `parallel_for_sparse_pool` workers).
    pub(crate) fn preconvert_guest_data(&self) -> Vec<u8> {
        let range = self.range();
        let data = self.read_guest_data(&range);
        let host_data = self.convert_to_host_compatible_format(&data, 0, false);
        read_buffer::recycle(data);
        host_data
    }

    /// Uploads pre-converted initial host texel bytes for a brand-new texture
    /// created through the two-phase parallel direct-scan ASTC batch path.
    pub(crate) fn upload_preconverted_initial_data(&self, host_data: Vec<u8>) {
        let _ = self.upload_1x_host_data(host_data);
        {
            let mut state = self.state.write();
            state.update_count = state.update_count.saturating_add(1);
            state.has_data = true;
        }
        self.invalidate_linear_readback_seq();
    }

    /// Copies the guest memory at `range`. Memory that is not mapped reads as zero.
    fn read_guest_data(&self, range: &MultiRange) -> Vec<u8> {
        let mut data = read_buffer::take(range.total_size() as usize);
        let mut rest = data.as_mut_slice();
        for index in 0..range.count() {
            let part = range.get_sub_range(index);
            let (bytes, after) = rest.split_at_mut(part.size() as usize);
            if part.address() == crate::memory::PTE_UNMAPPED {
                bytes.fill(0);
            } else {
                self.physical_memory.read_bytes(part.address(), bytes);
            }
            rest = after;
        }
        data
    }

    /// Compares and uploads only the parts of guest memory that were written to since
    /// the last synchronization, if they are tracked for this texture.
    ///
    /// Returns the number of bytes uploaded, or `None` if all of the texture has to be
    /// synchronized. Which parts are modified is reset either way, so guest memory has
    /// to be read after calling this.
    fn synchronize_modified_pieces(&self, range: &MultiRange) -> Option<u64> {
        let reload = self
            .with_group(TextureGroup::take_reload_request)
            .unwrap_or(true);
        let DirtyParts::Pieces(pieces) = self.partial_updates.lock().take_dirty(range, reload)
        else {
            return None;
        };
        let (info, mut current) = {
            let mut state = self.state.write();
            if (state.scale_factor - 1.0).abs() > f32::EPSILON {
                return None;
            }
            (state.info, self.take_current_data(&mut state)?)
        };
        let layout = BlockLayout::new(&info).filter(|layout| layout.total_bytes() <= current.len());
        let mut changed = ChangedBlocks::default();
        let is_small = layout.is_some_and(|layout| {
            pieces.iter().all(|&(offset, size)| {
                let new = self.read_guest_data(&range.slice(offset as u64, size as u64));
                let is_small = layout.update(&mut current, offset, &new, &mut changed);
                read_buffer::recycle(new);
                is_small
            })
        });
        self.upload_changed_blocks(&layout.filter(|_| is_small)?, &changed, current)
    }

    /// Uploads the `changed` blocks of `current`, which becomes the data to compare with
    /// the next time. Returns the number of bytes, or `None` without a host texture.
    fn upload_changed_blocks(
        &self,
        layout: &BlockLayout,
        changed: &ChangedBlocks,
        current: Vec<u8>,
    ) -> Option<u64> {
        let uploads = layout.uploads(changed, &current);
        let bytes = uploads
            .iter()
            .map(|(_, _, _, pixels)| pixels.len() as u64)
            .sum();
        let mut state = self.state.write();
        let host_texture = state.host_texture.as_ref()?;
        if !uploads.is_empty() {
            host_texture.upload_sparse_regions(uploads);
        }
        state.has_data = true;
        self.set_current_data(&mut state, Some(current));
        drop(state);
        self.clear_sysram_contents_discarded();
        self.invalidate_linear_readback_seq();
        Some(bytes)
    }

    /// Converts the complete guest contents to host format, reusing a previous
    /// CPU ASTC decode of identical guest bytes when one is still cached.
    ///
    /// Textures in a direct-from-pool bindless table are never evicted, so remembering
    /// their data would only take up memory.
    fn convert_full_to_host_data(&self, data: &[u8]) -> Arc<Vec<u8>> {
        let info = self.info();
        let caps = self.context.capabilities();
        if caps.supports_astc_compression
            || !self.is_astc_format
            || self.is_direct_bindless()
            || data.len() < host_data_cache::MIN_GUEST_BYTES
            || !super::texture_cache::has_any_texture_eviction()
        {
            return Arc::new(self.convert_to_host_compatible_format(data, 0, false));
        }
        let recompress = texture_compatibility::can_recompress_astc_to_bc7(
            info.target,
            caps,
            self.recompresses_astc(),
        );
        let key = HostDataKey::for_texture(
            &info,
            &self.size_info,
            data,
            recompress,
            self.dropped_mips(),
        );
        host_data_cache::get_or_convert(key, || {
            self.convert_to_host_compatible_format(data, 0, false)
        })
    }

    /// The guest memory that the next update is compared with.
    #[cfg(test)]
    pub(crate) fn compared_data(&self) -> Option<Vec<u8>> {
        self.state.read().current_data.clone()
    }

    /// Whether the texture has had its data loaded from guest memory.
    #[must_use]
    pub fn has_data(&self) -> bool {
        self.state.read().has_data
    }

    /// Deswizzles guest texel `data` into the host-compatible linear layout for
    /// mip `level` (`single` = only that one level/layer), then CPU-decodes or
    /// -converts any format the host GPU cannot sample natively. Mirrors C#
    /// `Texture.ConvertToHostCompatibleFormat` in full.
    ///
    /// Linear textures are de-strided; block-linear textures are converted
    /// through the multi-level GOB layout converter. The deswizzled data is then
    /// passed through `convert_host_incompatible_format`, which decodes ASTC /
    /// ETC2 / `BCn` and converts the narrow packed formats (R4G4, R5G6B5, …) to the
    /// uncompressed format that [`texture_compatibility::to_host_compatible_format`]
    /// selects for the host texture, keeping the data and host format consistent.
    ///
    /// Unless `single`, `data` has all levels of the guest texture, and those before
    /// `level` are left out along with the [`Self::dropped_mips`] that follow.
    #[must_use]
    pub fn convert_to_host_compatible_format(
        &self,
        data: &[u8],
        level: i32,
        single: bool,
    ) -> Vec<u8> {
        let info = self.info();
        let level = if single {
            level
        } else {
            let last_level = (info.levels - 1).max(0);
            (level + i32::from(self.dropped_mips())).min(last_level)
        };

        let width = (info.width >> level).max(1);
        let height = (info.height >> level).max(1);
        let depth = (info.get_depth() >> level).max(1);
        let layers = if single { 1 } else { info.get_layers() };
        let levels = if single { 1 } else { info.levels - level };
        let slice_depth = if single { 1 } else { depth };

        let fmt = info.format_info;
        let block_width = i32::from(fmt.block_width);
        let block_height = i32::from(fmt.block_height);
        let bytes_per_pixel = i32::from(fmt.bytes_per_pixel);

        let linear = if info.is_linear {
            convert_linear_strided_to_linear(
                width,
                height,
                block_width,
                block_height,
                info.stride,
                info.stride,
                bytes_per_pixel,
                data,
            )
        } else if !single && level > 0 {
            convert_block_linear_to_linear_multilevel_from_level(
                info.width,
                info.height,
                info.get_depth(),
                info.get_depth(),
                info.levels,
                level,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                data,
                info.ampere_gob,
            )
        } else {
            convert_block_linear_to_linear_multilevel_with_order(
                width,
                height,
                depth,
                slice_depth,
                levels,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                data,
                info.ampere_gob,
            )
        };

        convert_host_incompatible_format(
            linear,
            &HostFormatConversion {
                format: fmt.format,
                target: info.target,
                block_width,
                block_height,
                width,
                height,
                slice_depth,
                levels,
                layers,
            },
            self.context.capabilities(),
            self.recompresses_astc(),
        )
    }

    /// Re-swizzles host-linear `data` back into the texture's guest memory
    /// layout, writing the result into `output`, for mip `level` (`single` =
    /// only that one level/layer). Mirrors C#
    /// `Texture.ConvertFromHostCompatibleFormat` — the inverse of
    /// [`Self::convert_to_host_compatible_format`].
    ///
    /// Linear textures are re-strided; block-linear textures are re-tiled
    /// through the multi-level GOB layout converter. Texture-buffer targets are
    /// not swizzled (their host and guest layouts are identical), so `output` is
    /// left untouched for them, matching C#.
    ///
    /// `output` must be pre-sized to the texture's guest range; the converter
    /// writes into it at the computed swizzled offsets. Padding regions not
    /// covered by pixel data keep their prior `output` contents.
    pub fn convert_from_host_compatible_format(
        &self,
        output: &mut Vec<u8>,
        data: &[u8],
        level: i32,
        single: bool,
    ) {
        let info = self.info();

        if info.target == Target::TextureBuffer {
            return;
        }

        let fmt = info.format_info;
        let block_width = i32::from(fmt.block_width);
        let block_height = i32::from(fmt.block_height);
        let bytes_per_pixel = i32::from(fmt.bytes_per_pixel);

        if info.is_linear {
            // The linear branch re-strides against the full (unshifted)
            // dimensions, matching C# (linear textures carry no mip chain here).
            convert_linear_to_linear_strided(
                output,
                info.width,
                info.height,
                block_width,
                block_height,
                info.stride,
                bytes_per_pixel,
                data,
            );
        } else {
            let width = (info.width >> level).max(1);
            let height = (info.height >> level).max(1);
            let depth = (info.get_depth() >> level).max(1);
            let layers = if single { 1 } else { info.get_layers() };
            let levels = if single { 1 } else { info.levels - level };
            let slice_depth = if single { 1 } else { depth };

            convert_linear_to_block_linear_multilevel_with_order(
                output,
                width,
                height,
                depth,
                slice_depth,
                levels,
                layers,
                block_width,
                block_height,
                bytes_per_pixel,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                info.gob_blocks_in_tile_x,
                &self.size_info,
                data,
                info.ampere_gob,
            );
        }
    }

    /// Reads the host texture's pixels and re-swizzles them into the texture's
    /// guest memory layout, returning the guest-layout bytes. Mirrors C#
    /// `Texture.GetTextureDataFromGpu`, down/up-blitting through a cached 1x
    /// flush texture whenever `scale_factor != 1.0`. If no host texture is
    /// allocated, the zero-filled guest buffer is returned unchanged.
    #[must_use]
    pub fn get_texture_data_from_gpu(&self) -> Vec<u8> {
        let info = self.info();
        let range = self.range();
        if self.dropped_mips() > 0 || self.is_evicted_placeholder() {
            // The host texture does not have all of the data (either dropped
            // mips or already flushed/stubbed to a 1x1x1 placeholder); guest
            // memory holds the authoritative bytes.
            if self.is_evicted_placeholder() {
                flush_pending_async_evictions_overlapping(
                    &self.physical_memory,
                    &self.context,
                    &range,
                );
            }
            return self.physical_memory.get_span_multi(&range, false);
        }
        let mut output = if has_guest_padding(&info, &self.size_info) {
            self.physical_memory.get_span_multi(&range, false)
        } else {
            vec![0u8; range.total_size() as usize]
        };
        let diag = tex_flush_diag_enabled();
        let diag_t0 = diag.then(std::time::Instant::now);
        let mut is_scaled_read = false;
        let data = {
            let mut state = self.state.write();
            if state.host_texture.is_none() {
                Vec::new()
            } else if (state.scale_factor - 1.0).abs() <= f32::EPSILON {
                state
                    .host_texture
                    .as_ref()
                    .map_or_else(Vec::new, ryujinx_graphics_gal::Texture::get_data)
            } else {
                is_scaled_read = true;
                let info = state.info;
                let scale = state.scale_factor;
                let src_ci = self.host_create_info(&info, scale);
                let dst_ci = self.host_create_info(&info, 1.0);
                self.touch_staging();
                if state.flush_host_texture.is_none() {
                    state.flush_host_texture = Some(self.create_flush_texture(dst_ci));
                }
                let TextureState {
                    host_texture,
                    flush_host_texture,
                    last_written_format,
                    ..
                } = &*state;
                if let (Some(host_tex), Some(flush_tex)) =
                    (host_texture.as_ref(), flush_host_texture.as_ref())
                {
                    if can_scale_blit_info(&info) {
                        let override_fmt =
                            resolve_blit_format(&src_ci, &dst_ci, *last_written_format);
                        blit_host_texture_scaled(
                            host_tex,
                            &src_ci,
                            flush_tex,
                            &dst_ci,
                            &info,
                            override_fmt,
                        );
                    }
                    flush_tex.get_data()
                } else {
                    Vec::new()
                }
            }
        };
        if let Some(t0) = diag_t0 {
            if !data.is_empty() {
                let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                TEX_GETDATA_CALLS.fetch_add(1, Ordering::Relaxed);
                TEX_GETDATA_NS.fetch_add(ns, Ordering::Relaxed);
                TEX_GETDATA_BYTES.fetch_add(data.len() as u64, Ordering::Relaxed);
                if is_scaled_read {
                    TEX_GETDATA_SCALED.fetch_add(1, Ordering::Relaxed);
                }
                if info.is_linear {
                    TEX_GETDATA_LINEAR.fetch_add(1, Ordering::Relaxed);
                }
                let src_idx = usize::from(FLUSH_SOURCE.get() as u8);
                TEX_GETDATA_BY_SRC[src_idx].fetch_add(1, Ordering::Relaxed);
                TEX_GETDATA_NS_BY_SRC[src_idx].fetch_add(ns, Ordering::Relaxed);
            }
        }
        if !data.is_empty() {
            if self.info().target == Target::TextureBuffer {
                let copy_len = output.len().min(data.len());
                output[..copy_len].copy_from_slice(&data[..copy_len]);
            } else {
                self.convert_from_host_compatible_format(&mut output, &data, 0, false);
            }
        }
        output
    }

    /// Attempt to offload an eviction GPU->CPU flush (`AutoDelete` / `VramEvict`)
    /// onto Vulkan's asynchronous readback snapshot ring, keeping guest pages
    /// protected until the snapshot retires so `GPU.MainThread` never stalls.
    ///
    /// Guest memory in `overwritten` is not written to.
    ///
    /// Returns `true` if the async snapshot was queued; returns `false` (with no
    /// side effects) if the texture or renderer is ineligible so the caller falls
    /// back to synchronous `flush_tracked(false)`.
    fn try_async_eviction_flush(&self, overwritten: &AddressRanges) -> bool {
        let diag = tex_flush_diag_enabled();
        let reject = |counter: &AtomicU64| -> bool {
            if diag {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            false
        };
        if !self.context.is_gpu_thread() || self.dropped_mips() > 0 {
            return reject(&TEX_GETDATA_REJ_OTH);
        }
        let ctx_id = Arc::as_ptr(&self.context) as usize;
        let Some(sync_reader) = lookup_async_eviction_sync_reader(ctx_id) else {
            return reject(&TEX_GETDATA_REJ_OTH);
        };
        let info = self.info();
        let caps = self.context.capabilities();
        if !crate::image::texture_compatibility::can_texture_flush(
            &info,
            caps,
            self.recompresses_astc(),
        ) {
            return reject(&TEX_GETDATA_REJ_OTH);
        }
        let fmt = info.format_info.format;
        // Single-aspect depth textures copy cleanly via `copy_to_buffer`; combined
        // depth-stencil formats require split aspect copies and stay on sync fallback.
        if fmt.is_depth_or_stencil() && !matches!(fmt, Format::D16Unorm | Format::D32Float) {
            return reject(&TEX_GETDATA_REJ_DS);
        }
        if info.samples_in_x != 1 || info.samples_in_y != 1 {
            return reject(&TEX_GETDATA_REJ_OTH);
        }
        if !matches!(
            info.target,
            Target::Texture1D
                | Target::Texture1DArray
                | Target::Texture2D
                | Target::Texture2DArray
                | Target::Texture3D
                | Target::Cubemap
                | Target::CubemapArray
        ) {
            return reject(&TEX_GETDATA_REJ_TGT);
        }
        if needs_host_format_conversion(fmt, info.target, caps) {
            return reject(&TEX_GETDATA_REJ_CONV);
        }

        let bw = i32::from(info.format_info.block_width).max(1);
        let bh = i32::from(info.format_info.block_height).max(1);
        let bpp = i32::from(info.format_info.bytes_per_pixel).max(1);
        let is_3d = info.target == Target::Texture3D;
        let base_depth = info.get_depth().max(1);
        let layers = info.get_layers().max(1);
        let levels = info.levels.max(1);
        if levels > 16 {
            return reject(&TEX_GETDATA_REJ_OTH);
        }
        let mut level_specs = [(0i32, 0usize, 0i32); 16];
        let mut total_host_bytes = 0usize;
        for lvl in 0..levels {
            let w = (info.width >> lvl).max(1);
            let h = (info.height >> lvl).max(1);
            let slices_at_lvl = if is_3d {
                (base_depth >> lvl).max(1)
            } else {
                layers
            };
            let wb = div_round_up_i32(w, bw);
            let hb = div_round_up_i32(h, bh);
            let tight_row = wb.saturating_mul(bpp);
            let aligned_row = align_up_i32(tight_row, HOST_STRIDE_ALIGNMENT);
            if aligned_row <= 0 || aligned_row % bpp != 0 {
                return reject(&TEX_GETDATA_REJ_OTH);
            }
            let stride_arg = if aligned_row == tight_row {
                0
            } else {
                aligned_row
            };
            let Some(slice_bytes) = (aligned_row as usize).checked_mul(hb as usize) else {
                return reject(&TEX_GETDATA_REJ_SZ);
            };
            let Some(level_bytes) = slice_bytes.checked_mul(slices_at_lvl as usize) else {
                return reject(&TEX_GETDATA_REJ_SZ);
            };
            let Some(next_total) = total_host_bytes.checked_add(level_bytes) else {
                return reject(&TEX_GETDATA_REJ_SZ);
            };
            total_host_bytes = next_total;
            level_specs[lvl as usize] = (stride_arg, slice_bytes, slices_at_lvl);
        }
        if total_host_bytes == 0 || total_host_bytes > MAX_ASYNC_EVICTION_BYTES {
            return reject(&TEX_GETDATA_REJ_SZ);
        }

        drain_retired_eviction_buffers(&self.context);
        if ASYNC_EVICT_IN_FLIGHT_COUNT.load(Ordering::Acquire) >= MAX_ASYNC_EVICTION_IN_FLIGHT_COUNT
            || ASYNC_EVICT_IN_FLIGHT_BYTES
                .load(Ordering::Acquire)
                .saturating_add(total_host_bytes)
                > MAX_ASYNC_EVICTION_IN_FLIGHT_BYTES
        {
            return reject(&TEX_GETDATA_REJ_INF);
        }

        let (staging_buf, staging_cap) =
            acquire_eviction_staging_buffer(&self.context, ctx_id, total_host_bytes);
        if staging_buf == BufferHandle::NULL {
            return reject(&TEX_GETDATA_REJ_OTH);
        }

        // Record GPU copy(s) from the host texture (or a transient 1x down-blitted
        // texture when resolution-scaled) into `staging_buf`. Releasing any newly
        // created 1x down-blit texture immediately avoids pinning extra VRAM on
        // orphan textures that remain referenced in a texture pool.
        let mut temp_flush_to_release: Option<R::Texture> = None;
        let copied = {
            let state = self.state.read();
            if state.host_texture.is_none() {
                false
            } else if (state.scale_factor - 1.0).abs() <= f32::EPSILON {
                if let Some(host_tex) = state.host_texture.as_ref() {
                    let mut off = 0i32;
                    for lvl in 0..levels {
                        let (stride_arg, slice_bytes, slices_at_lvl) = level_specs[lvl as usize];
                        for lyr in 0..slices_at_lvl {
                            host_tex.copy_to_buffer(
                                BufferRange::new(staging_buf, off, slice_bytes as i32),
                                lyr,
                                lvl,
                                stride_arg,
                            );
                            off += slice_bytes as i32;
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                let s_info = state.info;
                let scale = state.scale_factor;
                let src_ci = self.host_create_info(&s_info, scale);
                let dst_ci = self.host_create_info(&s_info, 1.0);
                if let Some(host_tex) = state.host_texture.as_ref() {
                    let existing_flush = state.flush_host_texture.as_ref();
                    let temp_flush = if existing_flush.is_some() {
                        None
                    } else {
                        Some(self.create_flush_texture(dst_ci))
                    };
                    let flush_tex = existing_flush
                        .or(temp_flush.as_ref())
                        .expect("flush texture present");
                    if can_scale_blit_info(&s_info) {
                        let override_fmt =
                            resolve_blit_format(&src_ci, &dst_ci, state.last_written_format);
                        blit_host_texture_scaled(
                            host_tex,
                            &src_ci,
                            flush_tex,
                            &dst_ci,
                            &s_info,
                            override_fmt,
                        );
                    }
                    let mut off = 0i32;
                    for lvl in 0..levels {
                        let (stride_arg, slice_bytes, slices_at_lvl) = level_specs[lvl as usize];
                        for lyr in 0..slices_at_lvl {
                            flush_tex.copy_to_buffer(
                                BufferRange::new(staging_buf, off, slice_bytes as i32),
                                lyr,
                                lvl,
                                stride_arg,
                            );
                            off += slice_bytes as i32;
                        }
                    }
                    temp_flush_to_release = temp_flush;
                    true
                } else {
                    false
                }
            }
        };
        if let Some(temp) = temp_flush_to_release {
            temp.release();
        }
        if !copied {
            self.context.renderer().delete_buffer(staging_buf);
            return reject(&TEX_GETDATA_REJ_OTH);
        }

        let range = self.range();
        let handles = self
            .physical_memory
            .begin_tracking_multi(&range, ResourceKind::Texture);
        let num_chunks = total_host_bytes.div_ceil(READBACK_CHUNK_MAX_BYTES);
        let chunk_assembly = (num_chunks > 1).then(|| {
            Mutex::new(ChunkAssembly {
                buf: vec![0u8; total_host_bytes],
                failed: false,
            })
        });
        let sync = self.context.sync_number();
        let eviction = Arc::new(PendingAsyncEviction {
            pm_id: Arc::as_ptr(&self.physical_memory) as usize,
            ctx_id,
            range,
            info,
            size_info: self.size_info.clone(),
            physical_memory: Arc::clone(&self.physical_memory),
            overwritten: overwritten.clone(),
            sync,
            staging_buf,
            staging_size: total_host_bytes,
            staging_cap,
            handles,
            written: AtomicBool::new(false),
            write_lock: Mutex::new(()),
            accounting_released: AtomicBool::new(false),
            snapshot_queued: AtomicBool::new(false),
            sync_state: AtomicU8::new(EVICT_SYNC_PENDING),
            chunk_assembly,
            chunks_remaining: AtomicUsize::new(if num_chunks > 1 { num_chunks } else { 0 }),
            sync_reader,
        });

        let ev_weak = Arc::downgrade(&eviction);
        let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_addr, _sz| {
            if let Some(ev) = ev_weak.upgrade() {
                ev.retire_sync(None);
            }
        });
        {
            let mut batch = ReprotectBatch::new();
            for h in &eviction.handles {
                h.arm_action_batched(&action, &mut batch);
            }
            let read_start = batch.pending_len();
            for h in &eviction.handles {
                h.reprotect_batched(false, &mut batch);
            }
            batch.strip_redundant_reads_from(read_start);
        }

        ASYNC_EVICT_IN_FLIGHT_COUNT.fetch_add(1, Ordering::AcqRel);
        ASYNC_EVICT_IN_FLIGHT_BYTES.fetch_add(total_host_bytes, Ordering::AcqRel);

        let mut all_queued = true;
        let mut any_queued = false;
        if num_chunks == 1 {
            let ev_for_cb = Arc::clone(&eviction);
            all_queued = self.context.renderer().snapshot_buffer_for_readback(
                staging_buf,
                0,
                total_host_bytes,
                sync,
                Box::new(move |data| {
                    ev_for_cb.retire_from_snapshot(data);
                }),
            );
            any_queued = all_queued;
        } else {
            let mut chunk_off = 0usize;
            while chunk_off < total_host_bytes {
                let chunk_len = (total_host_bytes - chunk_off).min(READBACK_CHUNK_MAX_BYTES);
                let ev_for_cb = Arc::clone(&eviction);
                let off = chunk_off;
                let ok = self.context.renderer().snapshot_buffer_for_readback(
                    staging_buf,
                    off,
                    chunk_len,
                    sync,
                    Box::new(move |data| {
                        ev_for_cb.retire_chunk(off, chunk_len, data);
                    }),
                );
                if !ok {
                    all_queued = false;
                    break;
                }
                any_queued = true;
                chunk_off += chunk_len;
            }
        }
        if !all_queued {
            eviction
                .sync_state
                .store(EVICT_SYNC_ABORTED, Ordering::Release);
            {
                let _guard = eviction.write_lock.lock();
                eviction.written.store(true, Ordering::Release);
            }
            {
                let mut batch = ReprotectBatch::new();
                for h in &eviction.handles {
                    let _ = h.clear_pre_action_if_idle_batched(&|| true, &mut batch);
                }
            }
            eviction.release_accounting_once();
            if any_queued {
                eviction.snapshot_queued.store(true, Ordering::Release);
            } else {
                self.context.renderer().delete_buffer(staging_buf);
            }
            return reject(&TEX_GETDATA_REJ_Q);
        }

        eviction.snapshot_queued.store(true, Ordering::Release);
        self.context
            .create_host_sync_if_needed(HostSyncFlags::FORCE);
        let has_failed = eviction
            .sync_state
            .swap(EVICT_SYNC_SUBMITTED, Ordering::AcqRel)
            == EVICT_SYNC_PENDING_FAILED;
        if has_failed {
            eviction.retire_from_snapshot(&[]);
        }
        if !eviction.written.load(Ordering::Acquire) {
            let mut list = pending_async_evictions().lock();
            if !eviction.written.load(Ordering::Acquire) {
                list.push(Arc::clone(&eviction));
            }
        }
        if diag {
            TEX_GETDATA_ASYNC_EVICT.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// Writes the texture's GPU-side data back to guest memory without
    /// triggering write-tracking notifications (mirrors C#
    /// `Texture.FlushTextureDataToGuest(tracked: false)`).
    pub fn flush_texture_data_to_guest(&self) {
        self.flush_texture_data_to_guest_tracked(false);
    }

    /// Writes the texture's GPU-side data back to guest memory. Mirrors C#
    /// `Texture.FlushTextureDataToGuest(tracked)` — the host pixels are read,
    /// re-swizzled into the guest layout, and written ONLY across the texture's
    /// active subresource regions so inter-layer mip gaps in guest memory are
    /// never clobbered.
    ///
    /// When `tracked` is `false` (eviction, DMA readback), writes use
    /// `write_untracked_multi` so sub-page sibling textures sharing the same
    /// 4 KiB page are not falsely marked CPU-dirty.
    pub fn flush_texture_data_to_guest_tracked(&self, tracked: bool) {
        let output = self.get_texture_data_from_gpu();
        let range = self.range();
        let regions = self.size_info.all_regions();
        let write_slice = |sub_range: &MultiRange, bytes: &[u8]| {
            if tracked {
                self.physical_memory.write_multi(sub_range, bytes);
            } else {
                self.physical_memory.write_untracked_multi(sub_range, bytes);
            }
        };

        if let [only] = regions.as_slice() {
            if only.offset == 0 && usize::try_from(only.size).ok() == Some(output.len()) {
                write_slice(&range, &output);
                return;
            }
        }

        for region in regions {
            let Ok(start) = usize::try_from(region.offset) else {
                continue;
            };
            let Ok(size) = usize::try_from(region.size) else {
                continue;
            };
            let end = start.saturating_add(size).min(output.len());
            if start < end {
                let sub_range = range.slice(start as u64, (end - start) as u64);
                write_slice(&sub_range, &output[start..end]);
            }
        }
    }

    /// Flushes the texture's data back to guest memory without write tracking
    /// if the format permits it. Mirrors C# `Texture.Flush(false)`.
    pub fn flush(&self) {
        self.flush_tracked(false);
    }

    /// Flushes the texture's data back to guest memory if the format permits it.
    /// Mirrors C# `Texture.Flush(tracked)`: gated on
    /// [`can_texture_flush`](crate::image::texture_compatibility::can_texture_flush)
    /// (host-incompatible and multisample textures cannot be flushed).
    pub fn flush_tracked(&self, tracked: bool) {
        let info = self.info();
        let enable_recompression = self.recompresses_astc();
        if crate::image::texture_compatibility::can_texture_flush(
            &info,
            self.context.capabilities(),
            enable_recompression,
        ) {
            self.flush_texture_data_to_guest_tracked(tracked);
        }
    }

    /// Creates the unscaled texture that scaled content is blitted to for a flush. The
    /// views for that have the format of the last GPU write.
    fn create_flush_texture(&self, create_info: TextureCreateInfo) -> R::Texture {
        let caps = TextureHostCaps {
            force_storage_usage: false,
            force_unrestricted_mutable: true,
            prefer_system_memory: false,
        };
        self.context
            .renderer()
            .create_texture_with_caps(create_info, false, caps)
    }

    /// Updates `state.last_written_format` alongside its lock-free mirrors.
    #[inline]
    fn set_last_written_format(&self, state: &mut TextureState<R>, fmt: Option<Format>) {
        state.last_written_format = fmt;
        self.has_written_format
            .store(fmt.is_some(), Ordering::Release);
        self.written_format_raw
            .store(fmt.map_or(0, |f| (f as u32) + 1), Ordering::Release);
    }

    /// Updates `active_bind_count` on a storage texture without taking any locks.
    #[inline]
    fn update_active_bind_count(counter: &AtomicI32, bound: bool) {
        if bound {
            counter.fetch_add(1, Ordering::AcqRel);
        } else {
            let mut cur = counter.load(Ordering::Acquire);
            while cur > 0 {
                match counter.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(next) => cur = next,
                }
            }
        }
    }

    /// Records the guest format of the most recent GPU write on `storage` when
    /// written through a child view whose info is `info`.
    fn record_storage_written_format_on(storage: &Self, info: &TextureInfo) {
        let v_fmt = info.format_info;
        let (next, already_matches) = {
            let ss = storage.state.read();
            let s_fmt = ss.info.format_info;
            let next = (v_fmt.format != s_fmt.format
                && v_fmt.bytes_per_pixel == s_fmt.bytes_per_pixel
                && !v_fmt.is_compressed()
                && !s_fmt.is_compressed()
                && !v_fmt.format.is_depth_or_stencil()
                && !s_fmt.format.is_depth_or_stencil())
            .then_some(v_fmt.format);
            (next, ss.last_written_format == next)
        };
        if !already_matches {
            let mut ss = storage.state.write();
            if ss.last_written_format != next {
                storage.set_last_written_format(&mut ss, next);
            }
        }
    }

    /// Records the guest format of the most recent GPU write on this texture's
    /// root storage so scaled blits preserve raw bits across format-aliased views
    /// (e.g. `R11G11B10Float` rendered over an `R16G16Float` backing image).
    fn record_storage_written_format(&self, info: &TextureInfo) {
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                if self.view_format_matches_storage {
                    if storage.has_written_format.load(Ordering::Acquire) {
                        let mut ss = storage.state.write();
                        if ss.last_written_format.is_some() {
                            storage.set_last_written_format(&mut ss, None);
                        }
                    }
                } else {
                    Self::record_storage_written_format_on(storage, info);
                }
            }
        } else if self.has_written_format.load(Ordering::Acquire) {
            let mut state = self.state.write();
            if state.last_written_format.is_some() {
                self.set_last_written_format(&mut state, None);
            }
        }
    }

    /// Signal that the GPU modified this texture's region. Mirrors C#
    /// `Texture.SignalModified`. No-op if no group is attached.
    pub fn signal_modified(&self)
    where
        R: 'static,
    {
        self.signal_modified_impl(false);
    }

    /// Lock-free fast-path [`Self::signal_modified`] for non-bindless storage
    /// image writes (`imageStore` / atomic image ops) across root storage
    /// textures, child views (e.g. compute mip-chain views), and already-notified
    /// copy-linked textures.
    #[inline]
    pub(crate) fn signal_modified_storage_image(&self)
    where
        R: 'static,
    {
        self.clear_superseded();
        self.clear_sysram_contents_discarded();
        if !self.is_view_texture {
            // Buffer textures have no `TextureGroup` (`with_group == None`), so
            // once clean and free of cached data/links they need no lock.
            if self.is_buffer_hint
                && !self.is_linear_hint
                && !self.has_whole_upload.load(Ordering::Acquire)
                && !self.has_written_format.load(Ordering::Acquire)
                && !self.has_current_data.load(Ordering::Acquire)
                && !self.has_copy_links.load(Ordering::Acquire)
                && !self.overlaps_sparse_fast()
            {
                if tex_flush_diag_enabled() {
                    SIG_IMG_FAST_BUF.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
            let already_mod = self.gpu_modified_fast.load(Ordering::Acquire);
            let sync_ok = self.sync_flags.load(Ordering::Acquire) == 0;
            let fmt_ok = !self.has_written_format.load(Ordering::Acquire);
            if already_mod
                && sync_ok
                && !self.has_whole_upload.load(Ordering::Acquire)
                && !self.has_current_data.load(Ordering::Acquire)
            {
                if !fmt_ok {
                    let mut state = self.state.write();
                    if state.last_written_format.is_some() {
                        self.set_last_written_format(&mut state, None);
                    }
                }
                self.storage_modified_seq
                    .store(self.context.get_modified_sequence(), Ordering::Release);
                if self.has_copy_links.load(Ordering::Acquire)
                    && !self.copy_dependents_notified.load(Ordering::Acquire)
                {
                    self.notify_copy_dependents(0, 0, self.view_slices, self.view_levels);
                }
                if self.is_linear_hint {
                    let is_complete = !ImageBindScope::is_active()
                        && self.active_bind_count.load(Ordering::Acquire) == 0
                        && self.range.read().total_size() <= MAX_LINEAR_SNAPSHOT_SIZE;
                    self.schedule_linear_readback(is_complete, false);
                }
                if self.overlaps_sparse_fast() {
                    super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
                }
                if tex_flush_diag_enabled() {
                    SIG_IMG_FAST_ROOT.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
            if tex_flush_diag_enabled() {
                if !already_mod {
                    SIG_IMG_SLOW_MOD.fetch_add(1, Ordering::Relaxed);
                    if self.has_copy_links.load(Ordering::Acquire) {
                        SIG_IMG_SLOW_MOD_LINKS.fetch_add(1, Ordering::Relaxed);
                    }
                } else if !sync_ok {
                    SIG_IMG_SLOW_SYNC.fetch_add(1, Ordering::Relaxed);
                } else if !fmt_ok {
                    SIG_IMG_SLOW_FMT.fetch_add(1, Ordering::Relaxed);
                } else {
                    SIG_IMG_SLOW_OTH.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.signal_modified_impl(false);
            return;
        }

        let storage_guard = self.parent_storage.read();
        let Some(storage) = storage_guard.as_deref() else {
            return;
        };
        let cur_clear_gen = storage.modified_clear_gen.load(Ordering::Acquire);
        let cur_copy_gen = storage.copy_notify_clear_gen.load(Ordering::Acquire);
        let already_mod = storage.gpu_modified_fast.load(Ordering::Acquire)
            || if self.view_subresource_mask != 0 {
                (storage.subresource_modified_mask.load(Ordering::Acquire)
                    & self.view_subresource_mask)
                    == self.view_subresource_mask
            } else {
                self.view_modified_gen.load(Ordering::Acquire) == cur_clear_gen
            };
        let fmt_ok = if self.view_records_written_format {
            storage.written_format_raw.load(Ordering::Acquire) == self.format_raw_tag
        } else {
            storage.written_format_raw.load(Ordering::Acquire) == 0
        };
        let sync_ok = storage.sync_flags.load(Ordering::Acquire) == 0;
        if already_mod
            && sync_ok
            && !storage.has_whole_upload.load(Ordering::Acquire)
            && !self.has_current_data.load(Ordering::Acquire)
        {
            if !fmt_ok {
                if self.view_format_matches_storage {
                    if storage.has_written_format.load(Ordering::Acquire) {
                        let mut ss = storage.state.write();
                        if ss.last_written_format.is_some() {
                            storage.set_last_written_format(&mut ss, None);
                        }
                    }
                } else {
                    let view_info = self.info();
                    Self::record_storage_written_format_on(storage, &view_info);
                }
            }
            storage
                .storage_modified_seq
                .store(storage.context.get_modified_sequence(), Ordering::Release);
            let copy_ok = !storage.has_copy_links.load(Ordering::Acquire)
                || storage.copy_dependents_notified.load(Ordering::Acquire)
                || self.view_copy_notified_gen.load(Ordering::Acquire) == cur_copy_gen
                || (storage.linked_levels_mask.load(Ordering::Acquire)
                    & Self::range_levels_mask(self.first_level, self.view_levels))
                    == 0
                || (storage.linked_layers_mask.load(Ordering::Acquire)
                    & Self::range_layers_mask(self.first_layer, self.view_slices))
                    == 0;
            let linear_needed = self.is_linear_hint;
            let sparse_needed = self.overlaps_sparse_fast();
            if copy_ok && !linear_needed && !sparse_needed {
                if tex_flush_diag_enabled() {
                    SIG_IMG_FAST_VIEW.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
            if linear_needed {
                let is_complete = !ImageBindScope::is_active()
                    && storage.active_bind_count.load(Ordering::Acquire) == 0
                    && storage.range.read().total_size() <= MAX_LINEAR_SNAPSHOT_SIZE;
                storage.schedule_linear_readback(is_complete, false);
            }
            drop(storage_guard);
            if !copy_ok {
                self.notify_copy_dependents(
                    self.first_layer,
                    self.first_level,
                    self.view_slices,
                    self.view_levels,
                );
                self.view_copy_notified_gen
                    .store(cur_copy_gen, Ordering::Release);
            }
            if sparse_needed {
                super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
            }
            if tex_flush_diag_enabled() {
                SIG_IMG_FAST_VIEW.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if tex_flush_diag_enabled() {
            if !already_mod {
                SIG_IMG_SLOW_MOD.fetch_add(1, Ordering::Relaxed);
                SIG_IMG_SLOW_MOD_VIEW.fetch_add(1, Ordering::Relaxed);
                if storage.has_copy_links.load(Ordering::Acquire) {
                    SIG_IMG_SLOW_MOD_LINKS.fetch_add(1, Ordering::Relaxed);
                }
            } else if !sync_ok {
                SIG_IMG_SLOW_SYNC.fetch_add(1, Ordering::Relaxed);
            } else if !fmt_ok {
                SIG_IMG_SLOW_FMT.fetch_add(1, Ordering::Relaxed);
            } else {
                SIG_IMG_SLOW_OTH.fetch_add(1, Ordering::Relaxed);
            }
        }
        drop(storage_guard);
        self.signal_modified_impl(false);
    }

    /// Record a sub-rect upload where guest memory and the host image received the
    /// exact same bytes, so copy dependents and cached metadata stay coherent without
    /// falsely marking a clean texture as GPU-modified (which would pin `FOR_SAMPLER`
    /// textures in VRAM forever).
    pub fn note_coherent_subrect_upload(&self)
    where
        R: 'static,
    {
        self.clear_sysram_contents_discarded();
        self.forget_whole_upload();
        let info = {
            let mut state = self.state.write();
            self.set_current_data(&mut state, None);
            if !self.is_view_texture {
                self.set_last_written_format(&mut state, None);
            }
            state.info
        };
        if self.has_copy_links.load(Ordering::Acquire) || self.is_view_texture {
            let slices = info.get_slices();
            let levels = info.levels;
            self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
        }
    }

    /// [`Self::signal_modified`], where `speculative` means that the texture was
    /// only exposed to a possible `imageStore`.
    fn signal_modified_impl(&self, speculative: bool)
    where
        R: 'static,
    {
        if !speculative {
            self.clear_superseded();
        }
        self.clear_sysram_contents_discarded();
        self.forget_whole_upload();
        if self.has_current_data.load(Ordering::Acquire)
            || (!self.is_view_texture && self.has_written_format.load(Ordering::Acquire))
        {
            let mut state = self.state.write();
            self.set_current_data(&mut state, None);
            if !self.is_view_texture {
                self.set_last_written_format(&mut state, None);
            }
        }
        if self.is_view_texture {
            if self.view_format_matches_storage {
                if let Some(storage) = self.parent_storage.read().as_deref() {
                    if storage.has_written_format.load(Ordering::Acquire) {
                        let mut ss = storage.state.write();
                        if ss.last_written_format.is_some() {
                            storage.set_last_written_format(&mut ss, None);
                        }
                    }
                }
            } else {
                let info = self.info();
                self.record_storage_written_format(&info);
            }
        }
        let view_gens = if self.is_view_texture {
            self.parent_storage.read().as_deref().map(|storage| {
                (
                    storage.modified_clear_gen.load(Ordering::Acquire),
                    storage.copy_notify_clear_gen.load(Ordering::Acquire),
                )
            })
        } else {
            None
        };
        let slices = self.view_slices;
        let levels = self.view_levels;
        let marked_modified = self
            .with_group(|g| {
                g.signal_modified_range(self.first_layer, self.first_level, slices, levels);
                g.any_modified()
            })
            .unwrap_or(false);
        if marked_modified && !self.is_buffer_hint {
            if self.is_view_texture {
                if let Some((cur_clear_gen, _)) = view_gens {
                    self.view_modified_gen
                        .store(cur_clear_gen, Ordering::Release);
                    if let Some(storage) = self.parent_storage.read().as_deref() {
                        if self.view_subresource_mask != 0 {
                            storage
                                .subresource_modified_mask
                                .fetch_or(self.view_subresource_mask, Ordering::Release);
                        }
                        let covers_full = self.first_layer == 0
                            && self.first_level == 0
                            && slices == storage.view_slices
                            && levels == storage.view_levels;
                        if covers_full && !storage.is_buffer_hint {
                            storage.gpu_modified_fast.store(true, Ordering::Release);
                        }
                    }
                }
            } else {
                self.gpu_modified_fast.store(true, Ordering::Release);
                if let Some(full_mask) = Self::subresource_range_mask(
                    self.view_levels,
                    0,
                    0,
                    self.view_slices,
                    self.view_levels,
                ) {
                    self.subresource_modified_mask
                        .fetch_or(full_mask, Ordering::Release);
                }
            }
        }
        if self.has_copy_links.load(Ordering::Acquire) || self.is_view_texture {
            self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
            if let Some((_, cur_copy_gen)) = view_gens {
                self.view_copy_notified_gen
                    .store(cur_copy_gen, Ordering::Release);
            }
        }
        if self.is_linear_hint {
            if let Some(storage) = self.storage_texture_from_ref() {
                // Render targets get their sync when they are unbound, but nothing else
                // comes after a copy.
                let is_complete = !speculative
                    && !ImageBindScope::is_active()
                    && storage.active_bind_count.load(Ordering::Acquire) == 0
                    && storage.range.read().total_size() <= MAX_LINEAR_SNAPSHOT_SIZE;
                storage.schedule_linear_readback(is_complete, false);
            }
        }
        // Block-compressed textures cannot be storage images, so an exposed one
        // still holds what the sparse tiles were loaded from.
        if self.overlaps_sparse_fast() && !(speculative && self.info().format_info.is_compressed())
        {
            super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
        }
    }

    /// Whether this dense texture shares physical pages with resident tiles of a
    /// sparse virtual texture. Lock-free unless sparse pages were registered or
    /// unregistered since the last call.
    #[inline]
    #[must_use]
    pub fn overlaps_sparse_fast(&self) -> bool {
        let reg_gen = super::sparse_virtual_texture::sparse_pa_reg_gen();
        let cached = self.sparse_overlap.load(Ordering::Acquire);
        if cached >> 1 == reg_gen {
            return cached & 1 != 0;
        }
        self.update_sparse_overlap(reg_gen)
    }

    /// Recompute [`Self::overlaps_sparse_fast`]. `reg_gen` was sampled before, so
    /// pages registered meanwhile make the next call check again.
    #[cold]
    fn update_sparse_overlap(&self, reg_gen: u64) -> bool {
        let overlaps = !self.is_sparse_virtual()
            && super::sparse_virtual_texture::range_overlaps_sparse_pages(&self.range.read());
        self.sparse_overlap
            .store((reg_gen << 1) | u64::from(overlaps), Ordering::Release);
        overlaps
    }

    /// Forget all GPU modifications of the storage without writing them back.
    pub(crate) fn discard_gpu_modified(&self) {
        self.clear_gpu_modified_fast();
        self.with_group(TextureGroup::clear_modified_all);
    }

    /// Take note of a write to `size` bytes of guest memory at `address`, so that only
    /// those have to be loaded. Returns `false` if all of the texture has to be.
    pub(crate) fn note_guest_write(&self, address: u64, size: u64) -> bool {
        if self.is_view_texture {
            // Synchronizing a view loads its storage.
            let storage = self.parent_storage.read();
            return storage
                .as_ref()
                .is_some_and(|storage| storage.note_guest_write(address, size));
        }
        self.partial_updates.lock().note_write(address, size)
    }

    /// Clears GPU-modified tracking on a superseded texture being evicted
    /// without reading back to guest RAM (because a newer live texture already
    /// covers its physical memory range).
    pub(crate) fn discard_superseded_gpu_modified(&self) {
        self.clear_gpu_modified_fast();
        if !self.is_view() {
            let range = self.range();
            let _ = self.with_group(|g| {
                g.clear_modified_range(&range);
            });
        }
    }

    /// Forget that this texture was marked GPU-modified, so that the next
    /// [`Self::signal_modified_bindless`] marks it again. Has to accompany every
    /// change that clears the modified flags of the group.
    pub(crate) fn clear_gpu_modified_fast(&self) {
        if self.is_view_texture {
            // The group belongs to the storage, and so does its flag.
            if let Some(storage) = self.parent_storage.read().as_ref() {
                storage.clear_gpu_modified_fast();
            }
            return;
        }
        // Invalidate this storage's partial-slice view stamps alongside
        // the root storage flag (never invalidating unrelated textures).
        self.subresource_modified_mask.store(0, Ordering::Release);
        self.modified_clear_gen.fetch_add(1, Ordering::Release);
        self.copy_dependents_notified
            .store(false, Ordering::Release);
        self.copy_notify_clear_gen.fetch_add(1, Ordering::Release);
        // Textures with copy links never take the lock-free path to begin with.
        if self.gpu_modified_fast.swap(false, Ordering::AcqRel)
            && !self.has_copy_links.load(Ordering::Acquire)
        {
            self.bump_bindless_store_gen_if_exposed();
        }
    }

    /// Make direct bindless arrays signal all of their textures on the next store
    /// if this is one of them. Call after changing what
    /// [`Self::is_store_signal_noop`] looks at.
    fn bump_bindless_store_gen_if_exposed(&self) {
        // Pairs with the fence of `TextureBindingsManager` before it goes over the
        // textures: either this sees the texture exposed, or that sees the change.
        fence(Ordering::SeqCst);
        if self.in_direct_bindless.load(Ordering::Acquire) {
            GLOBAL_BINDLESS_STORE_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// Whether [`Self::signal_modified_bindless`] has nothing to do: the texture
    /// is already marked GPU-modified, has no dirty CPU pages, no alias copy
    /// links, is not a linear readback target, was not last written by
    /// [`Self::note_whole_upload`], and shares no physical pages with resident
    /// sparse virtual texture tiles.
    #[inline]
    #[must_use]
    pub(crate) fn is_store_signal_noop(&self) -> bool {
        !self.is_view_texture
            && self.gpu_modified_fast.load(Ordering::Acquire)
            && !self.sysram_contents_discarded.load(Ordering::Acquire)
            && !self.evicted_placeholder.load(Ordering::Acquire)
            && (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) == 0
            && !self.has_copy_links.load(Ordering::Acquire)
            && !self.is_linear_hint
            && !self.has_whole_upload.load(Ordering::Acquire)
            && !self.overlaps_sparse_fast()
    }

    /// Lock-free fast-path [`Self::signal_modified`] for direct-from-pool
    /// bindless `IMAGE_STORE` arrays (which expose all compatible pool textures
    /// on every dispatch). Avoids repeated multi-lock sweeps across thousands of
    /// static textures while `Self::is_store_signal_noop` holds.
    #[inline]
    pub fn signal_modified_bindless(&self)
    where
        R: 'static,
    {
        if self.is_evicted_placeholder() {
            return;
        }
        if !self.is_store_signal_noop() {
            self.signal_modified_impl(true);
        }
    }

    /// Issue a forced host sync on this texture's GPU context after one or more
    /// coalesced [`Self::signal_modifying_deferred`] unbind calls requested it.
    pub fn force_linear_readback_host_sync(&self) {
        self.context
            .create_host_sync_if_needed(HostSyncFlags::FORCE);
    }

    /// Signal that this texture is being bound (or unbound) as a GPU write
    /// target. Mirrors C# `Texture.SignalModifying`. No-op if no group.
    pub fn signal_modifying(&self, bound: bool)
    where
        R: 'static,
    {
        if self.signal_modifying_deferred(bound) {
            self.context
                .create_host_sync_if_needed(HostSyncFlags::FORCE);
        }
    }

    /// Like [`Self::signal_modifying`], but instead of immediately issuing a
    /// forced host sync on linear render-target unbind, returns whether one is
    /// requested so multi-RT callers can coalesce several unbinds into a single
    /// host sync and command-buffer submission.
    #[must_use]
    pub fn signal_modifying_deferred(&self, bound: bool) -> bool
    where
        R: 'static,
    {
        ensure_async_eviction_sync_reader(&self.context);
        self.note_modifying(bound);
        let needs_host_sync = if self.is_linear_hint {
            if self.is_view_texture {
                self.parent_storage
                    .read()
                    .as_deref()
                    .is_some_and(|storage| {
                        storage.is_linear_hint && storage.schedule_linear_readback(!bound, true)
                    })
            } else {
                self.schedule_linear_readback(!bound, true)
            }
        } else {
            false
        };
        if !bound && self.overlaps_sparse_fast() {
            super::sparse_virtual_texture::notify_gpu_modified_range(&self.range.read());
        }
        needs_host_sync
    }

    /// Like [`Self::signal_modifying`] for a texture being bound, except that its linear
    /// readback is not queued yet. Returns whether there is one, which the caller has to
    /// queue with [`Self::schedule_bound_linear_readback`].
    ///
    /// A host sync created before that does not copy the texture, which nothing was
    /// drawn to yet.
    #[must_use]
    pub(crate) fn bind_modifying_deferred(&self) -> bool
    where
        R: 'static,
    {
        ensure_async_eviction_sync_reader(&self.context);
        self.note_modifying(true);
        if !self.is_linear_hint {
            return false;
        }
        if self.is_view_texture {
            self.parent_storage
                .read()
                .as_deref()
                .is_some_and(|storage| storage.is_linear_hint && storage.supports_linear_readback())
        } else {
            self.supports_linear_readback()
        }
    }

    /// Queue the readback that [`Self::bind_modifying_deferred`] left out.
    pub(crate) fn schedule_bound_linear_readback(&self)
    where
        R: 'static,
    {
        if let Some(storage) = self.storage_texture_from_ref() {
            // Unbinding it has queued the readback already.
            if storage.active_bind_count.load(Ordering::Acquire) > 0 {
                storage.schedule_linear_readback(false, false);
            }
        }
    }

    /// Whether the next host sync reads back this linear storage texture.
    #[cfg(test)]
    pub(crate) fn is_linear_readback_queued(&self) -> bool {
        self.readback.lock().sync_action_registered
    }

    /// The part of [`Self::signal_modifying_deferred`] that has nothing to do with
    /// reading the texture back.
    fn note_modifying(&self, bound: bool)
    where
        R: 'static,
    {
        if bound {
            self.clear_superseded();
        }
        if !self.is_view_texture {
            Self::update_active_bind_count(&self.active_bind_count, bound);
            let mod_ok = self.gpu_modified_fast.load(Ordering::Acquire);
            let sync_ok = self.sync_flags.load(Ordering::Acquire) == 0;
            let copy_ok = !self.has_copy_links.load(Ordering::Acquire)
                || self.copy_dependents_notified.load(Ordering::Acquire)
                || (self.linked_levels_mask.load(Ordering::Acquire)
                    & Self::range_levels_mask(0, self.view_levels))
                    == 0
                || (self.linked_layers_mask.load(Ordering::Acquire)
                    & Self::range_layers_mask(0, self.view_slices))
                    == 0;
            let lin_ok = !self.is_linear_hint;
            let whole_ok = !self.has_whole_upload.load(Ordering::Acquire);
            let fmt_ok = !bound || self.written_format_raw.load(Ordering::Acquire) == 0;
            if mod_ok && sync_ok && lin_ok && whole_ok {
                if !fmt_ok {
                    let mut state = self.state.write();
                    if state.last_written_format.is_some() {
                        self.set_last_written_format(&mut state, None);
                    }
                }
                self.storage_modified_seq
                    .store(self.context.get_modified_sequence(), Ordering::Release);
                if copy_ok {
                    if tex_flush_diag_enabled() {
                        RT_NOTE_MODIFYING_FAST.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
                // Group is already modified and clean; skip locking `TextureGroup`
                // and only notify copy-linked peers.
                if tex_flush_diag_enabled() {
                    RT_NOTE_MODIFYING_SLOW.fetch_add(1, Ordering::Relaxed);
                    RT_NM_SLOW_COPY.fetch_add(1, Ordering::Relaxed);
                }
                self.notify_copy_dependents(0, 0, self.view_slices, self.view_levels);
                return;
            }
            if tex_flush_diag_enabled() {
                RT_NOTE_MODIFYING_SLOW.fetch_add(1, Ordering::Relaxed);
                if !copy_ok {
                    RT_NM_SLOW_COPY.fetch_add(1, Ordering::Relaxed);
                } else if !lin_ok {
                    RT_NM_SLOW_LIN.fetch_add(1, Ordering::Relaxed);
                } else if !sync_ok {
                    RT_NM_SLOW_SYNC.fetch_add(1, Ordering::Relaxed);
                } else if !mod_ok {
                    RT_NM_SLOW_MOD.fetch_add(1, Ordering::Relaxed);
                } else if !fmt_ok {
                    RT_NM_SLOW_FMT.fetch_add(1, Ordering::Relaxed);
                }
            }
            if bound && self.has_written_format.load(Ordering::Acquire) {
                let mut state = self.state.write();
                if state.last_written_format.is_some() {
                    self.set_last_written_format(&mut state, None);
                }
            }
            let marked_modified = self
                .with_group(|g| {
                    g.signal_modifying_full(bound);
                    g.any_modified()
                })
                .unwrap_or(false);
            if marked_modified && !self.is_buffer_hint {
                self.gpu_modified_fast.store(true, Ordering::Release);
                if let Some(full_mask) = Self::subresource_range_mask(
                    self.view_levels,
                    0,
                    0,
                    self.view_slices,
                    self.view_levels,
                ) {
                    self.subresource_modified_mask
                        .fetch_or(full_mask, Ordering::Release);
                }
            }
            if self.has_copy_links.load(Ordering::Acquire)
                || (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DEFERRED_COPIES) != 0
            {
                self.notify_copy_dependents(0, 0, self.view_slices, self.view_levels);
            }
            return;
        }

        let slices = self.view_slices;
        let levels = self.view_levels;
        let storage_guard = self.parent_storage.read();
        let Some(storage) = storage_guard.as_deref() else {
            return;
        };
        let cur_clear_gen = storage.modified_clear_gen.load(Ordering::Acquire);
        let cur_copy_gen = storage.copy_notify_clear_gen.load(Ordering::Acquire);
        let already_mod = storage.gpu_modified_fast.load(Ordering::Acquire)
            || if self.view_subresource_mask != 0 {
                (storage.subresource_modified_mask.load(Ordering::Acquire)
                    & self.view_subresource_mask)
                    == self.view_subresource_mask
            } else {
                self.view_modified_gen.load(Ordering::Acquire) == cur_clear_gen
            };
        let fmt_ok = !bound
            || if self.view_records_written_format {
                storage.written_format_raw.load(Ordering::Acquire) == self.format_raw_tag
            } else {
                storage.written_format_raw.load(Ordering::Acquire) == 0
            };
        let sync_ok = storage.sync_flags.load(Ordering::Acquire) == 0;
        let copy_ok = !storage.has_copy_links.load(Ordering::Acquire)
            || storage.copy_dependents_notified.load(Ordering::Acquire)
            || self.view_copy_notified_gen.load(Ordering::Acquire) == cur_copy_gen
            || (storage.linked_levels_mask.load(Ordering::Acquire)
                & Self::range_levels_mask(self.first_level, levels))
                == 0
            || (storage.linked_layers_mask.load(Ordering::Acquire)
                & Self::range_layers_mask(self.first_layer, slices))
                == 0;
        let lin_ok = !storage.is_linear_hint;
        let whole_ok = !storage.has_whole_upload.load(Ordering::Acquire);
        if already_mod && sync_ok && lin_ok && whole_ok {
            if !fmt_ok {
                if self.view_format_matches_storage {
                    if storage.has_written_format.load(Ordering::Acquire) {
                        let mut ss = storage.state.write();
                        if ss.last_written_format.is_some() {
                            storage.set_last_written_format(&mut ss, None);
                        }
                    }
                } else {
                    let view_info = self.info();
                    Self::record_storage_written_format_on(storage, &view_info);
                }
            }
            Self::update_active_bind_count(&storage.active_bind_count, bound);
            storage
                .storage_modified_seq
                .store(storage.context.get_modified_sequence(), Ordering::Release);
            if copy_ok {
                if tex_flush_diag_enabled() {
                    RT_NOTE_MODIFYING_FAST.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
            // Storage group is already modified and clean for this view range;
            // skip locking `TextureGroup` and only notify copy-linked peers.
            if tex_flush_diag_enabled() {
                RT_NOTE_MODIFYING_SLOW.fetch_add(1, Ordering::Relaxed);
                RT_NM_SLOW_COPY.fetch_add(1, Ordering::Relaxed);
            }
            drop(storage_guard);
            self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
            self.view_copy_notified_gen
                .store(cur_copy_gen, Ordering::Release);
            return;
        }
        if tex_flush_diag_enabled() {
            RT_NOTE_MODIFYING_SLOW.fetch_add(1, Ordering::Relaxed);
            if !copy_ok {
                RT_NM_SLOW_COPY.fetch_add(1, Ordering::Relaxed);
            } else if !lin_ok {
                RT_NM_SLOW_LIN.fetch_add(1, Ordering::Relaxed);
            } else if !sync_ok {
                RT_NM_SLOW_SYNC.fetch_add(1, Ordering::Relaxed);
            } else if !already_mod {
                RT_NM_SLOW_MOD.fetch_add(1, Ordering::Relaxed);
            } else if !fmt_ok {
                RT_NM_SLOW_FMT.fetch_add(1, Ordering::Relaxed);
            }
        }
        if bound {
            if self.view_format_matches_storage {
                if storage.has_written_format.load(Ordering::Acquire) {
                    let mut ss = storage.state.write();
                    if ss.last_written_format.is_some() {
                        storage.set_last_written_format(&mut ss, None);
                    }
                }
            } else {
                let view_info = self.info();
                Self::record_storage_written_format_on(storage, &view_info);
            }
        }
        Self::update_active_bind_count(&storage.active_bind_count, bound);
        let covers_full = self.first_layer == 0
            && self.first_level == 0
            && slices == storage.view_slices
            && levels == storage.view_levels;
        if let Some(group) = storage.group.read().as_deref() {
            group.signal_modifying_range(self.first_layer, self.first_level, slices, levels, bound);
            if !storage.is_buffer_hint && group.any_modified() {
                self.view_modified_gen
                    .store(cur_clear_gen, Ordering::Release);
                if self.view_subresource_mask != 0 {
                    storage
                        .subresource_modified_mask
                        .fetch_or(self.view_subresource_mask, Ordering::Release);
                }
                if covers_full {
                    storage.gpu_modified_fast.store(true, Ordering::Release);
                }
            }
        }
        if storage.has_copy_links.load(Ordering::Acquire)
            || (storage.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DEFERRED_COPIES) != 0
        {
            drop(storage_guard);
            self.notify_copy_dependents(self.first_layer, self.first_level, slices, levels);
            self.view_copy_notified_gen
                .store(cur_copy_gen, Ordering::Release);
        }
    }

    /// Whether this texture can be copied directly into a host linear buffer
    /// via `GalTexture::copy_to_buffer` without CPU format conversion or
    /// resolution down-blitting (1x-scaled, uncompressed, single-sample,
    /// non-depth/stencil 2D, 2D array or cubemap texture with native host layout).
    /// Every copy is of one layer and level.
    #[must_use]
    pub fn supports_direct_buffer_copy(&self) -> bool {
        if self.is_disposed() {
            return false;
        }
        let state = self.state.read();
        if state.host_texture.is_none() || (state.scale_factor - 1.0).abs() > f32::EPSILON {
            return false;
        }
        let info = state.info;
        matches!(
            info.target,
            Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
        ) && info.levels >= 1
            && info.get_slices() >= 1
            && info.samples_in_x == 1
            && info.samples_in_y == 1
            && !info.format_info.is_compressed()
            && !info.format_info.format.is_depth_or_stencil()
            && !needs_host_format_conversion(
                info.format_info.format,
                info.target,
                self.context.capabilities(),
            )
    }

    /// Whether [`Self::copy_from_buffer`] can copy a host linear buffer directly into
    /// a layer/level slice of this texture (1x-scaled, non-depth/stencil 2D/array/cubemap
    /// texture whose host format has the same layout as the one of the guest).
    #[must_use]
    pub fn supports_copy_from_buffer(&self) -> bool {
        if self.is_disposed() || self.dropped_mips() > 0 {
            return false;
        }
        let state = self.state.read();
        let info = state.info;
        (state.scale_factor - 1.0).abs() <= f32::EPSILON
            && matches!(
                info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            && info.samples_in_x == 1
            && info.samples_in_y == 1
            && !info.format_info.format.is_depth_or_stencil()
            && !needs_host_format_conversion(
                info.format_info.format,
                info.target,
                self.context.capabilities(),
            )
            && state
                .host_texture
                .as_ref()
                .is_some_and(ryujinx_graphics_gal::Texture::supports_copy_from_buffer)
    }

    /// Overwrites a layer and level of the host texture with linear data from a host
    /// buffer, whose rows are `row_stride` bytes apart. The GPU does that along with its
    /// other work, so the data never has to be read back.
    ///
    /// Has to be followed by [`Self::signal_modified`]. Does nothing if there is no host
    /// texture (see [`Self::supports_copy_from_buffer`]).
    pub fn copy_from_buffer(&self, src: BufferRange, layer: i32, level: i32, row_stride: i32) {
        self.forget_whole_upload();
        let mut state = self.state.write();
        let Some(host_texture) = state.host_texture.as_ref() else {
            return;
        };
        host_texture.copy_from_buffer(src, layer, level, row_stride);
        self.set_last_written_format(&mut state, None);
        state.has_data = true;
        self.set_current_data(&mut state, None);
        drop(state);
        self.clear_sysram_contents_discarded();
        self.invalidate_linear_readback_seq();
        if self.is_view_texture {
            if let Some(storage) = self.parent_storage.read().as_deref() {
                let mut ss = storage.state.write();
                storage.set_current_data(&mut ss, None);
                drop(ss);
                storage.invalidate_linear_readback_seq();
            }
        }
    }

    /// The level of the first layer that starts at the physical `address`, if any.
    pub(crate) fn level_at(&self, address: u64) -> Option<i32> {
        let (layer, level) = self.layer_level_at(address)?;
        (layer == 0).then_some(level)
    }

    /// The layer and level that start at the physical `address`, if any.
    pub(crate) fn layer_level_at(&self, address: u64) -> Option<(i32, i32)> {
        let (start, is_contiguous) = {
            let range = self.range.read();
            (range.get_sub_range(0).address(), range.count() == 1)
        };
        let offset = address.checked_sub(start)?;
        if offset == 0 {
            return Some((0, 0));
        }
        // Otherwise, offsets into guest memory are not those into the texture.
        if !is_contiguous {
            return None;
        }
        self.size_info.find_view(i32::try_from(offset).ok()?)
    }

    /// Returns true if this root storage texture is a linear color render target
    /// eligible for asynchronous host-visible staging readback on CPU reads.
    fn supports_linear_readback(&self) -> bool {
        if self.is_view_texture || !self.is_linear_hint || self.is_disposed() {
            return false;
        }
        let state = self.state.read();
        let info = state.info;
        state.host_texture.is_some()
            && info.is_linear
            && info.target != Target::TextureBuffer
            && !info.format_info.is_compressed()
            && !info.format_info.format.is_depth_or_stencil()
            && info.samples_in_x == 1
            && info.samples_in_y == 1
            && info.width > 0
            && info.height > 0
    }

    /// Queue a GPU-to-CPU linear readback sync action.
    ///
    /// Once the GPU `is_done` writing to it, which is on unbind for a render target, a
    /// texture that the CPU reads often gets its host sync right away (C#
    /// `TextureGroupHandle.SignalModifying`).
    /// Any other is copied along with the next host sync, which the guest has to
    /// wait for before reading anyway: forcing one for each unbind would split up
    /// the frame for nothing.
    fn schedule_linear_readback(&self, is_done: bool, defer_host_sync: bool) -> bool
    where
        R: 'static,
    {
        if !self.supports_linear_readback() {
            return false;
        }
        let (need_register, is_read_often) = {
            let mut rb = self.readback.lock();
            let need_register = !rb.sync_action_registered;
            rb.sync_action_registered = true;
            rb.is_retry = false;
            (need_register, rb.is_read_often())
        };
        if is_read_often {
            LINEAR_READBACK_PACER.note_readback_written();
        }
        if need_register {
            self.register_linear_readback_action();
        }
        if is_done && is_read_often {
            if defer_host_sync {
                return true;
            }
            self.context
                .create_host_sync_if_needed(HostSyncFlags::FORCE);
        }
        false
    }

    /// Queue a [`TextureLinearReadbackSyncAction`]. The caller has to set
    /// [`TextureReadbackState::sync_action_registered`] first, and must not hold the
    /// lock of that anymore.
    fn register_linear_readback_action(&self)
    where
        R: 'static,
    {
        let weak = self.self_weak.read().clone();
        self.context
            .register_sync_action(Box::new(TextureLinearReadbackSyncAction::new(weak)), false);
    }

    /// Whether the queued readback was only meant to make up for a missed copy, and
    /// the CPU wrote to the texture since. Flushing would undo that.
    fn is_linear_retry_outdated(&self) -> bool {
        self.readback.lock().is_retry
            && self
                .with_group(|g| g.check_dirty_all(false))
                .unwrap_or(false)
    }

    /// GPU-thread step: copy linear texture pixels into our host-visible staging
    /// buffer so CPU read faults can read them lock-free after `wait_sync`.
    ///
    /// Returns the buffer, the size of the data in it, and the modification
    /// sequence captured if the texture is no longer actively bound, or `None`
    /// if nothing was copied.
    fn copy_linear_to_flush_buffer(&self) -> Option<(BufferHandle, u64, Option<i64>)> {
        if !self.supports_linear_readback() {
            return None;
        }
        let mod_seq = (!self.is_actively_bound())
            .then(|| self.modified_sequence())
            .filter(|&seq| seq > 0);
        let (info, scale) = {
            let state = self.state.read();
            (state.info, state.scale_factor)
        };
        let row_bytes =
            (info.width as u64).saturating_mul(u64::from(info.format_info.bytes_per_pixel.max(1)));
        let stride_u = u64::try_from(info.stride).unwrap_or(0).max(row_bytes);
        let needed = stride_u
            .saturating_mul(info.height as u64)
            .max(self.range().total_size())
            .max(4);
        if needed > 64 * 1024 * 1024 || needed > i32::MAX as u64 {
            return None;
        }
        // Only replaced here, so it stays the same without the lock.
        let (old, old_size) = {
            let rb = self.readback.lock();
            (rb.flush_buffer, rb.flush_buffer_size)
        };
        let fb = if old == BufferHandle::NULL || old_size < needed {
            let new_fb = self
                .context
                .renderer()
                .create_buffer(needed as i32, BufferAccess::STREAM);
            if new_fb == BufferHandle::NULL {
                return None;
            }
            {
                let mut rb = self.readback.lock();
                rb.flush_buffer = new_fb;
                rb.flush_buffer_size = needed;
            }
            if old != BufferHandle::NULL {
                self.context.renderer().delete_buffer(old);
            }
            new_fb
        } else {
            old
        };
        self.readback
            .lock()
            .modify_flush_balance(-FLUSH_BALANCE_WRITE_COST);
        let buf_range = BufferRange::new(fb, 0, needed as i32);
        if (scale - 1.0).abs() <= f32::EPSILON {
            let state = self.state.read();
            let host = state.host_texture.as_ref()?;
            host.copy_to_buffer(buf_range, 0, 0, info.stride);
        } else {
            let mut state = self.state.write();
            let src_ci = self.host_create_info(&info, scale);
            let dst_ci = self.host_create_info(&info, 1.0);
            self.touch_staging();
            if state.flush_host_texture.is_none() {
                state.flush_host_texture = Some(self.create_flush_texture(dst_ci));
            }
            let TextureState {
                host_texture,
                flush_host_texture,
                last_written_format,
                ..
            } = &*state;
            let host = host_texture.as_ref()?;
            let flush_tex = flush_host_texture.as_ref()?;
            if can_scale_blit_info(&info) {
                let override_fmt = resolve_blit_format(&src_ci, &dst_ci, *last_written_format);
                blit_host_texture_scaled(host, &src_ci, flush_tex, &dst_ci, &info, override_fmt);
            }
            flush_tex.copy_to_buffer(buf_range, 0, 0, info.stride);
        }
        Some((fb, needed, mod_seq))
    }

    /// Have the renderer copy the `size` bytes just recorded to go to `buffer`, and
    /// pass them on to guest memory as soon as the GPU is done with them.
    ///
    /// The CPU then finds them there, rather than waiting for the GPU upon accessing
    /// the texture, which still happens if it is faster than that.
    fn snapshot_linear_for_readback(&self, buffer: BufferHandle, size: u64)
    where
        R: 'static,
    {
        if !self.readback.lock().is_read_often() {
            return;
        }
        let sync = self.context.sync_number();
        if size > MAX_LINEAR_SNAPSHOT_SIZE {
            // Mirror `Buffer::request_direct_readback_tier`: oversized linear
            // readbacks (>4 MiB, e.g. 1080p/4K targets) cannot fit in the
            // snapshot ring, but the renderer still needs `note_direct_readback`
            // so strict syncs submit immediately instead of deferring up to 4ms.
            self.context.renderer().snapshot_buffer_for_readback(
                buffer,
                0,
                0,
                sync,
                Box::new(|_| {}),
            );
            return;
        }
        // The number of snapshots cannot grow meanwhile, as only the GPU thread gets
        // here.
        if self.in_flight_snapshots.load(Ordering::Acquire) >= MAX_IN_FLIGHT_LINEAR_SNAPSHOTS {
            return;
        }
        let diag = tex_flush_diag_enabled();
        let weak = self.self_weak.read().clone();
        let in_flight = InFlightSnapshot::new(&self.in_flight_snapshots);
        let is_queued = self.context.renderer().snapshot_buffer_for_readback(
            buffer,
            0,
            size as usize,
            sync,
            Box::new(move |data| {
                let _in_flight = in_flight;
                let Some(tex) = weak.upgrade() else {
                    return;
                };
                let is_written = tex.write_back_linear_snapshot(data, sync);
                if diag {
                    TEX_SNAPSHOT_RETIRED.fetch_add(1, Ordering::Relaxed);
                    TEX_SNAPSHOT_WRITTEN.fetch_add(u64::from(is_written), Ordering::Relaxed);
                }
                Self::release_from_renderer(tex);
            }),
        );
        if diag && is_queued {
            TEX_SNAPSHOT_QUEUED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Drop a reference held by a callback of the renderer.
    ///
    /// If it happens to be the last one, the host textures and the staging buffer have
    /// to be deleted, which the renderer may not expect while it is running callbacks.
    fn release_from_renderer(texture: Arc<Self>)
    where
        R: 'static,
    {
        if let Some(texture) = Arc::into_inner(texture) {
            // Without a thread, the texture is dropped here after all.
            let _ = std::thread::Builder::new()
                .name("GPU.TextureDrop".into())
                .spawn(move || drop(texture));
        }
    }

    /// Wait for a moment until the guest memory of the linear readback for `sync` is
    /// protected. Returns whether it is.
    ///
    /// The GPU may be done with a sync before that, as it only happens once the sync
    /// was created.
    fn wait_until_linear_armed(&self, sync: u64) -> bool {
        let is_armed = || self.armed_sync.load(Ordering::Acquire) > sync;
        if is_armed() {
            return true;
        }
        if self.context.is_gpu_thread() {
            // It would be waiting for itself.
            return false;
        }
        let start = std::time::Instant::now();
        while start.elapsed() < MAX_LINEAR_ARM_WAIT {
            std::thread::yield_now();
            if is_armed() {
                return true;
            }
        }
        false
    }

    /// Write `data`, the content of the staging buffer as of `sync`, to guest memory if
    /// it is still current. Returns whether all of it was written.
    ///
    /// The CPU may then read the memory right away, along with anything else in the same
    /// pages. Writes are still tracked, and a newer copy keeps its protection.
    ///
    /// Reads are not noticed that way, so the memory stays protected if the texture would
    /// otherwise no longer count as read often after the next copy. The first access then
    /// has [`Self::external_flush_linear`] lift that without waiting, and shows whether
    /// the CPU still reads the texture.
    ///
    /// Only touches memory that the CPU could not access since it was protected. Any
    /// other may hold newer data, and is left to [`Self::external_flush_linear`].
    fn write_back_linear_snapshot(&self, data: &[u8], sync: u64) -> bool {
        if !self.wait_until_linear_armed(sync) || self.is_disposed() {
            return false;
        }
        let range = self.range();
        if (data.len() as u64) < range.total_size() {
            return false;
        }
        let is_complete = self.with_group(|g| {
            g.write_protected(&|start, end| {
                // Held while writing, so that a flush on demand cannot finish, and let
                // the CPU write to other parts of the texture, before this has.
                let rb = self.readback.lock();
                let is_pending = rb.is_pending(sync);
                if is_pending {
                    self.write_untracked_overlap(&range, data, start, end);
                }
                is_pending
            })
        });
        if is_complete != Some(true) {
            return false;
        }
        let (is_written, is_lifted) = {
            let mut rb = self.readback.lock();
            let is_pending = rb.is_pending(sync);
            if is_pending {
                rb.written_sync = Some(sync);
                rb.written_mod_seq = rb.flushed_mod_seq;
            }
            (is_pending, is_pending && rb.stays_read_often())
        };
        if is_lifted {
            self.lift_linear_protection(sync);
        }
        is_written
    }

    /// Let the CPU access the guest memory of the linear texture without a flush, unless
    /// there is a newer copy than that of `sync`, which has to be in guest memory.
    ///
    /// Must not be called with [`Self::readback`] locked.
    fn lift_linear_protection(&self, sync: u64) {
        let _ = self
            .with_group(|g| g.clear_read_actions(&|| self.readback.lock().flushed_sync == sync));
    }

    /// Write the part of `data`, the content of all of `range`, that belongs to the
    /// guest memory in `start..end`.
    fn write_untracked_overlap(&self, range: &MultiRange, data: &[u8], start: u64, end: u64) {
        let mut offset = 0;
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                let first = start.max(sub.address());
                let last = end.min(sub.end_address());
                if first < last {
                    let from = (offset + (first - sub.address())) as usize;
                    let len = (last - first) as usize;
                    self.physical_memory
                        .write_untracked(first, &data[from..from + len]);
                }
            }
            offset += sub.size();
        }
    }

    /// Arm CPU read-fault callbacks on every memory tracking handle of this
    /// texture's group so guest CPU reads flush the staging buffer into RAM.
    fn arm_linear_readback_action(&self)
    where
        R: 'static,
    {
        let weak = self.self_weak.read().clone();
        let cb: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |_addr, _sz| {
            if let Some(tex) = weak.upgrade() {
                tex.external_flush_linear();
            }
        });
        let _ = self.with_group(|g| g.register_read_action_all(&cb));
    }

    /// CPU-thread fault handler: make sure that guest memory has the latest copy of the
    /// linear texture, waiting for the GPU if it was not written there yet.
    fn external_flush_linear(&self)
    where
        R: 'static,
    {
        self.flush_linear_for_access(current_tracked_access());
    }

    /// [`Self::external_flush_linear`] for `access`, or for a flush that was requested
    /// directly if there is none.
    fn flush_linear_for_access(&self, access: Option<TrackedAccess>)
    where
        R: 'static,
    {
        if self.is_disposed() {
            return;
        }
        let is_write = access.is_some_and(|access| access.write);
        // Having the data early gains nothing if the CPU replaces it, or only accesses
        // something else in the same page.
        let is_read = access.is_none_or(|access| {
            !access.write
                && self
                    .range()
                    .overlaps_with(&MultiRange::single(access.address, access.size))
        });
        let (fb, fb_size, sync, is_written) = {
            let mut rb = self.readback.lock();
            if is_read {
                rb.modify_flush_balance(FLUSH_BALANCE_INCREMENT);
            }
            let sync = rb.flushed_sync;
            (
                rb.flush_buffer,
                rb.flush_buffer_size,
                sync,
                rb.is_written(sync),
            )
        };
        if fb == BufferHandle::NULL || fb_size == 0 {
            return;
        }
        if is_written {
            if tex_flush_diag_enabled() {
                count_tex_flush(&TEX_FLUSH_FAST_CNT);
            }
        } else if !self.flush_linear_on_demand(fb, fb_size, sync) {
            return;
        }
        // The other handles would only find out that there is nothing left to do.
        self.lift_linear_protection(sync);

        // The GPU thread may have made another copy since. Arming the accessed handle
        // for that one is undone when the fault being handled lifts the protection, so
        // it has to happen again. Not for a write, which it would overwrite later.
        let need_register = {
            let mut rb = self.readback.lock();
            let need_register = !is_write && rb.flushed_sync != sync && !rb.sync_action_registered;
            if need_register {
                rb.sync_action_registered = true;
                rb.is_retry = true;
            }
            need_register
        };
        if need_register {
            self.register_linear_readback_action();
        }
    }

    /// Wait for the GPU to finish `sync`, and write the content of the staging buffer to
    /// guest memory, unless that happened meanwhile. Returns `false` if the renderer did
    /// not provide any.
    fn flush_linear_on_demand(&self, buffer: BufferHandle, size: u64, sync: u64) -> bool {
        let start = tex_flush_diag_enabled().then(std::time::Instant::now);
        self.context.renderer().wait_sync(sync);
        if let Some(start) = start {
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            TEX_FLUSH_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
            let n = TEX_FLUSH_WAIT_CNT.load(Ordering::Relaxed);
            if n < 15 {
                eprintln!(
                    "[diag-tex-flush] wait_sync #{n} addr={:#x} size={size} sync={sync} access={:?} dt={:.2}ms",
                    self.info().gpu_address,
                    current_tracked_access(),
                    ns as f64 / 1e6,
                );
            }
            count_tex_flush(&TEX_FLUSH_WAIT_CNT);
        }
        let data = self
            .context
            .renderer()
            .get_buffer_data_synced(buffer, 0, size as i32);
        if data.is_empty() {
            return false;
        }
        let range = self.range();
        let write_len = data.len().min(range.total_size() as usize);

        // Locked until the data is written, so that another thread that gets to see
        // `written_sync` can rely on it, and write to the texture.
        let mut rb = self.readback.lock();
        if !rb.is_written(sync) {
            if write_len > 0 {
                let sub = range.slice(0, write_len as u64);
                self.physical_memory
                    .write_untracked_multi(&sub, &data[..write_len]);
            }
            rb.written_sync = Some(sync);
            if rb.flushed_sync == sync {
                rb.written_mod_seq = rb.flushed_mod_seq;
            }
        }
        true
    }

    /// This texture's node in the `AutoDeleteCache` LRU list, if cached.
    pub fn cache_node(&self) -> Option<NodeId> {
        *self.cache_node.read()
    }

    /// Set (or clear) this texture's `AutoDeleteCache` LRU node.
    pub fn set_cache_node(&self, node: Option<NodeId>) {
        *self.cache_node.write() = node;
    }

    // -- Texture matching --

    /// Strict comparison: checks if this texture matches the given info.
    pub fn is_exact_match(
        &self,
        info: &TextureInfo,
        flags: TextureSearchFlags,
    ) -> TextureMatchQuality {
        let state = self.state.read();
        let for_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);

        let match_quality = texture_compatibility::format_matches(
            &state.info,
            info,
            for_sampler,
            flags.contains(TextureSearchFlags::DEPTH_ALIAS),
        );

        if match_quality == TextureMatchQuality::NoMatch {
            return match_quality;
        }

        if !texture_compatibility::layout_matches(&state.info, info) {
            return TextureMatchQuality::NoMatch;
        }

        if !texture_compatibility::size_matches(&state.info, info, for_sampler) {
            return TextureMatchQuality::NoMatch;
        }

        if flags.contains(TextureSearchFlags::FOR_SAMPLER)
            && !texture_compatibility::sampler_params_matches(&state.info, info)
        {
            return TextureMatchQuality::NoMatch;
        }

        if flags.contains(TextureSearchFlags::FOR_COPY) {
            let ms_target_compatible = state.info.target == Target::Texture2DMultisample
                && info.target == Target::Texture2D;

            if !ms_target_compatible
                && !texture_compatibility::target_and_samples_compatible(&state.info, info)
            {
                return TextureMatchQuality::NoMatch;
            }
        } else if !texture_compatibility::target_and_samples_compatible(&state.info, info) {
            return TextureMatchQuality::NoMatch;
        }

        if state.info.levels == info.levels {
            match_quality
        } else {
            TextureMatchQuality::NoMatch
        }
    }

    /// Checks if a view can be created from this texture with the given parameters.
    pub fn is_view_compatible(
        &self,
        info: &TextureInfo,
        range: &MultiRange,
        exact_size: bool,
        layer_size: i32,
        caps: &Capabilities,
        flags: TextureSearchFlags,
    ) -> (TextureViewCompatibility, i32, i32) {
        let state = self.state.read();
        let mut result = TextureViewCompatibility::Full;

        let enable_recompression = self.recompresses_astc();
        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_format_compatible(
                &state.info,
                info,
                caps,
                flags,
                enable_recompression,
            ),
        );

        if result != TextureViewCompatibility::Incompatible {
            result = texture_compatibility::propagate_view_compatibility(
                result,
                texture_compatibility::view_target_compatible(&state.info, info, caps),
            );

            let both_ms = state.info.target.is_multisample() && info.target.is_multisample();
            if both_ms
                && (state.info.samples_in_x != info.samples_in_x
                    || state.info.samples_in_y != info.samples_in_y)
            {
                result = TextureViewCompatibility::Incompatible;
            }

            if result == TextureViewCompatibility::Full
                && state.info.format_info.format != info.format_info.format
                && !self.context.capabilities().supports_mismatching_view_format
            {
                result = TextureViewCompatibility::CopyOnly;
            }
        }

        if result == TextureViewCompatibility::Incompatible {
            return (TextureViewCompatibility::Incompatible, 0, 0);
        }

        let self_range = self.range.read();
        let offset = self_range.find_offset(range);

        if offset < 0 {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        let (first_layer, first_level) = match self.size_info.find_view(offset) {
            Some((layer, level)) => (layer, level),
            None => return (TextureViewCompatibility::LayoutIncompatible, 0, 0),
        };

        if !texture_compatibility::view_layout_compatible(&state.info, info, first_level) {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        if info.get_slices() > 1 && self.size_info.layer_size != layer_size {
            return (TextureViewCompatibility::LayoutIncompatible, 0, 0);
        }

        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_size_matches(&state.info, info, exact_size, first_level),
        );
        result = texture_compatibility::propagate_view_compatibility(
            result,
            texture_compatibility::view_sub_images_in_bounds(
                &state.info,
                info,
                first_layer,
                first_level,
            ),
        );

        (result, first_layer, first_level)
    }

    /// Checks if two targets have the same dimensionality.
    fn is_same_dimensions_target(info_target: Target, target: Target) -> bool {
        match info_target {
            Target::Texture1D | Target::Texture1DArray => {
                matches!(target, Target::Texture1D | Target::Texture1DArray)
            }
            Target::Texture2D | Target::Texture2DArray => {
                matches!(target, Target::Texture2D | Target::Texture2DArray)
            }
            Target::Cubemap | Target::CubemapArray => {
                matches!(target, Target::Cubemap | Target::CubemapArray)
            }
            Target::Texture2DMultisample | Target::Texture2DMultisampleArray => {
                matches!(
                    target,
                    Target::Texture2DMultisample | Target::Texture2DMultisampleArray
                )
            }
            Target::Texture3D => target == Target::Texture3D,
            _ => false,
        }
    }

    /// Checks if any data from this texture overlaps with another texture.
    pub fn data_overlaps(&self, other: &Self, compatibility: TextureViewCompatibility) -> bool {
        let state = self.state.read();
        let other_state = other.state.read();

        if compatibility == TextureViewCompatibility::LayoutIncompatible
            && state.info.gob_blocks_in_z > 1
            && state.info.gob_blocks_in_z == other_state.info.gob_blocks_in_z
        {
            return false;
        }

        let self_range = self.range.read();
        let other_range = other.range.read();

        if self.size_info.all_offsets.len() == 1 && other.size_info.all_offsets.len() == 1 {
            return self_range.overlaps_with(&other_range);
        }

        let self_regions = self.size_info.all_regions();
        let other_regions = other.size_info.all_regions();

        for region in &self_regions {
            let r = self_range.slice(region.offset as u64, region.size as u64);
            for other_region in &other_regions {
                let or = other_range.slice(other_region.offset as u64, other_region.size as u64);
                if r.overlaps_with(&or) {
                    return true;
                }
            }
        }

        false
    }

    /// Sets internal texture information.
    #[allow(dead_code)]
    fn set_info(state: &mut TextureState<R>, info: TextureInfo) {
        state.target = info.target;
        state.width = info.width;
        state.height = info.height;
        state.can_force_anisotropy = can_texture_force_anisotropy(&info);
        state.depth = info.get_depth();
        state.layers = info.get_layers();
        state.info = info;
    }

    /// Blacklists this texture from scaling and resets scale to 1. Mirrors C#
    /// `Texture.BlacklistScale`.
    pub fn blacklist_scale(&self) {
        // Blacklisting is permanent and `set_scale` mirrors it onto every view,
        // so repeat calls (one per storage-image bind) have nothing to do.
        if self.scale_mode() == TextureScaleMode::Blacklisted
            && (self.scale_factor() - 1.0).abs() <= f32::EPSILON
        {
            return;
        }
        if let Some(parent) = self.parent_storage.read().clone() {
            parent.blacklist_scale();
            return;
        }
        {
            let mut state = self.state.write();
            self.store_scale_mode(&mut state, TextureScaleMode::Blacklisted);
        }
        self.set_scale(1.0);
    }

    /// Propagates resolution scaling state between two textures (e.g. MSAA
    /// copies or DMA texture-to-texture copies). Mirrors C#
    /// `Texture.PropagateScale`.
    pub fn propagate_scale(&self, other: &Self) {
        let self_mode = self.scale_mode();
        let other_mode = other.scale_mode();
        if self_mode == TextureScaleMode::Blacklisted {
            other.blacklist_scale();
        } else if other_mode == TextureScaleMode::Blacklisted {
            self.blacklist_scale();
        } else if self_mode == TextureScaleMode::Scaled {
            other.set_scale(self.scale_factor());
        } else if other_mode == TextureScaleMode::Scaled {
            self.set_scale(other.scale_factor());
        }
    }

    /// Sets the resolution scale of this texture and its views, reallocating
    /// the backing host texture at the new scaled dimensions and copying any
    /// existing pixel contents via GPU blit. Mirrors C# `Texture.SetScale`
    /// (`GetScaledHostTexture` + `ReplaceStorage`).
    pub fn set_scale(&self, scale: f32) {
        if let Some(parent) = self.parent_storage.read().clone() {
            parent.set_scale(scale);
            return;
        }
        if self.is_evicted_placeholder() {
            self.ensure_vram_resident(false);
        }

        self.ensure_scalable(scale);
        let gpu_modified = self.is_gpu_modified();
        let mut old_textures: Vec<R::Texture> = Vec::new();
        let (effective_scale, new_scale_mode, recreated_host) = {
            let mut state = self.state.write();
            let effective_scale = if state.scale_mode == TextureScaleMode::Blacklisted {
                1.0
            } else {
                scale
            };
            let unscaled = state.scale_mode == TextureScaleMode::Blacklisted
                || (state.scale_mode == TextureScaleMode::Undesired
                    && (effective_scale - 1.0).abs() <= f32::EPSILON);
            let new_scale_mode = if unscaled {
                state.scale_mode
            } else {
                TextureScaleMode::Scaled
            };
            let old_scale = state.scale_factor;
            let scale_changed = (old_scale - effective_scale).abs() > f32::EPSILON;
            self.store_scale_mode(&mut state, new_scale_mode);
            self.store_scale_factor(&mut state, effective_scale);

            let mut recreated = false;
            if scale_changed && state.host_texture.is_some() {
                let info = state.info;
                let old_ci = self.host_create_info(&info, old_scale);
                let new_ci = self.host_create_info(&info, effective_scale);
                self.host_memory_bytes
                    .store(compute_host_memory_bytes(&new_ci), Ordering::Release);
                let new_host = self.context.renderer().create_texture_with_caps(
                    new_ci,
                    false,
                    self.host_caps(),
                );
                if (state.has_data || gpu_modified) && can_scale_blit_info(&info) {
                    if let Some(old_host) = state.host_texture.as_ref() {
                        let override_fmt =
                            resolve_blit_format(&old_ci, &new_ci, state.last_written_format);
                        blit_host_texture_scaled(
                            old_host,
                            &old_ci,
                            &new_host,
                            &new_ci,
                            &info,
                            override_fmt,
                        );
                    }
                }
                old_textures = self.replace_host_texture(&mut state, new_host);
                recreated = true;
            }
            (effective_scale, new_scale_mode, recreated)
        };

        for old in old_textures {
            ryujinx_graphics_gal::Texture::release(&old);
        }

        // C#: views follow the storage's new scale factor, scale mode, and host backing.
        self.update_views(new_scale_mode, effective_scale, recreated_host);
    }

    /// Make sure that the content of this storage can be blitted between scales, if
    /// `scale` is not the current one. Such blits use views with the format of the last
    /// GPU write, including later ones for a flush, which cannot promote.
    fn ensure_scalable(&self, scale: f32) {
        if self.has_unrestricted_mutable.load(Ordering::Relaxed) {
            return;
        }
        let (scale_mode, old_scale, written_format) = {
            let state = self.state.read();
            (
                state.scale_mode,
                state.scale_factor,
                state.last_written_format,
            )
        };
        let new_scale = if scale_mode == TextureScaleMode::Blacklisted {
            1.0
        } else {
            scale
        };
        if (old_scale - new_scale).abs() <= f32::EPSILON {
            return;
        }
        if let Some(format) = written_format {
            self.ensure_views_of(format);
        }
        let views: Vec<Arc<Self>> = self.views.read().clone();
        for view in views {
            let written_format = view.state.read().last_written_format;
            if let Some(format) = written_format {
                self.ensure_views_of(format);
            }
        }
    }

    /// Marks the texture data as potentially stale.
    pub fn signal_group_dirty(&self) {
        self.state.write().dirty = true;
    }

    /// Marks the modified state as stale.
    pub fn signal_modified_dirty(&self) {
        self.state.write().modified_stale = true;
    }

    /// Creates a `TextureCreateInfo` for the host GPU from this texture's info.
    pub fn make_create_info(&self) -> TextureCreateInfo {
        let state = self.state.read();
        self.host_create_info(&state.info, state.scale_factor)
    }

    /// Create the backing host texture from this texture's create info, storing
    /// it for use by binding/flush paths. The analogue of C# `Texture` host
    /// allocation (`CreateDefaultTexture`); call once after construction, and after
    /// `mark_sampler_owned` if the texture is created for sampling.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (see [`Self::make_create_info`]).
    pub fn create_default_host_texture(&self) {
        self.create_default_host_texture_with_caps(TextureHostCaps::default());
    }

    /// Like [`Self::create_default_host_texture`], requesting explicit initial
    /// [`TextureHostCaps`] (e.g. `force_storage_usage: true` for storage-image
    /// bindings) so newly created host images carry the required usage flags on
    /// first allocation instead of promoting via a second host image and GPU copy.
    ///
    /// Preserves `Self::is_sampler_owned` so sampler-owned textures keep their
    /// ownership semantics.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (see [`Self::make_create_info`]).
    pub fn create_default_host_texture_with_caps(&self, caps: TextureHostCaps) {
        let create_info = self.make_create_info();
        if !self.is_view_texture {
            self.host_memory_bytes
                .store(compute_host_memory_bytes(&create_info), Ordering::Release);
        }
        let renderer = self.context.renderer();
        let host = if caps == TextureHostCaps::default() {
            if self.is_sampler_owned() {
                renderer.create_sampled_texture(create_info)
            } else {
                renderer.create_texture(create_info)
            }
        } else {
            renderer.create_texture_with_caps(create_info, self.is_sampler_owned(), caps)
        };
        self.store_host_caps(&host);
        {
            let mut state = self.state.write();
            state.host_texture = Some(host);
            self.host_texture_present_fast
                .store(true, Ordering::Release);
        }
    }

    /// Create the backing sparse virtual host texture (`SPARSE_BINDING | SPARSE_RESIDENCY`).
    pub fn create_sparse_host_texture(&self) {
        let create_info = self.make_create_info();
        let host = self.context.renderer().create_texture_sparse(create_info);
        {
            let mut state = self.state.write();
            state.host_texture = Some(host);
            self.host_texture_present_fast
                .store(true, Ordering::Release);
        }
    }

    /// Create and attach this texture's [`TextureGroup`], generating its memory
    /// tracking handles from the size info. Mirrors C# `Texture.InitializeGroup`.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (see [`Self::make_create_info`]).
    pub fn initialize_group(&self, has_layer_views: bool, has_mip_views: bool) {
        let mut group = TextureGroup::new_with_dirty_flag(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            self.info(),
            self.target(),
            self.range(),
            self.size(),
            self.context.capabilities(),
            Vec::new(),
            Arc::clone(&self.sync_flags),
            Arc::clone(&self.in_direct_bindless),
        );
        group.initialize(
            self.size_info.all_offsets.clone(),
            self.size_info.slice_sizes.clone(),
            has_layer_views,
            has_mip_views,
        );
        self.set_group(Box::new(group));
    }
}

/// Compute the host GPU allocation size in bytes for `ci` across all mip
/// levels, array layers/depth slices, and MSAA samples.
#[must_use]
fn compute_host_memory_bytes(ci: &TextureCreateInfo) -> u64 {
    if ci.target == Target::TextureBuffer {
        return 0;
    }
    let bw = u64::try_from(ci.block_width.max(1)).unwrap_or(1);
    let bh = u64::try_from(ci.block_height.max(1)).unwrap_or(1);
    let bpb = u64::try_from(ci.bytes_per_pixel.max(1)).unwrap_or(1);
    let samples = u64::try_from(ci.samples.max(1)).unwrap_or(1);
    let levels = u32::try_from(ci.levels.max(1)).unwrap_or(1);
    let base_w = u64::try_from(ci.width.max(1)).unwrap_or(1);
    let base_h = u64::try_from(ci.height.max(1)).unwrap_or(1);
    let is_3d = ci.target == Target::Texture3D;
    let base_d = u64::try_from(ci.depth.max(1)).unwrap_or(1);
    let mut total = 0u64;
    for lvl in 0..levels {
        let w = (base_w >> lvl).max(1);
        let h = (base_h >> lvl).max(1);
        let d = if is_3d {
            (base_d >> lvl).max(1)
        } else {
            base_d
        };
        let bx = w.div_ceil(bw);
        let by = h.div_ceil(bh);
        total = total.saturating_add(
            bx.saturating_mul(by)
                .saturating_mul(d)
                .saturating_mul(bpb)
                .saturating_mul(samples),
        );
    }
    total
}

/// Whether `region` is a non-empty part of a `width` x `height` surface.
fn is_region_of(region: &Rectangle<i32>, width: i32, height: i32) -> bool {
    region.x >= 0
        && region.y >= 0
        && region.width > 0
        && region.height > 0
        && region.x <= width - region.width
        && region.y <= height - region.height
}

/// Returns whether a texture's target/format/sample count supports GPU
/// region-blitting when rescaling between 1x and scaled host storage.
fn can_scale_blit_info(info: &TextureInfo) -> bool {
    info.samples() == 1
        && !info.format_info.is_compressed()
        && matches!(
            info.target,
            Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
        )
}

/// Chooses a common uncompressed color format for scaled blits when `src_ci`
/// and `dst_ci` alias different same-bpp formats or when `src` was most recently
/// written through a format-reinterpreted view (`preferred`).
///
/// Prevents `vkCmdBlitImage` from converting raw aliased bits across unrelated
/// formats (for example decoding `R11G11B10Float` pixels as `R16G16Float`, which
/// zeroes Blue and injects `NaN`/huge Green values on 2x->1x rescaling).
fn resolve_blit_format(
    src_ci: &TextureCreateInfo,
    dst_ci: &TextureCreateInfo,
    preferred: Option<Format>,
) -> Option<Format> {
    let compatible_color = src_ci.block_width == 1
        && src_ci.block_height == 1
        && dst_ci.block_width == 1
        && dst_ci.block_height == 1
        && src_ci.bytes_per_pixel == dst_ci.bytes_per_pixel
        && !src_ci.format.is_depth_or_stencil()
        && !dst_ci.format.is_depth_or_stencil();
    if !compatible_color {
        return None;
    }
    if let Some(pref) = preferred {
        if !pref.is_depth_or_stencil() && (pref != src_ci.format || pref != dst_ci.format) {
            return Some(pref);
        }
    }
    (src_ci.format != dst_ci.format).then_some(dst_ci.format)
}

/// Blits a single `(layer, level)` slice from `src` to `dst`, using direct
/// `copy_to_region` for `(0, 0)` without format reinterpretation and lightweight
/// single-slice (optionally format-reinterpreted) views otherwise.
#[allow(clippy::too_many_arguments)]
fn blit_single_slice<T: ryujinx_graphics_gal::Texture>(
    src: &T,
    src_ci: &TextureCreateInfo,
    src_layer: i32,
    src_level: i32,
    dst: &T,
    dst_ci: &TextureCreateInfo,
    dst_layer: i32,
    dst_level: i32,
    linear_filter: bool,
    override_format: Option<Format>,
) {
    let sw = (src_ci.width >> src_level.max(0)).max(1);
    let sh = (src_ci.height >> src_level.max(0)).max(1);
    let dw = (dst_ci.width >> dst_level.max(0)).max(1);
    let dh = (dst_ci.height >> dst_level.max(0)).max(1);
    let src_ext = Extents2D::new(0, 0, sw, sh);
    let dst_ext = Extents2D::new(0, 0, dw, dh);
    let src_fmt = override_format.unwrap_or(src_ci.format);
    let dst_fmt = override_format.unwrap_or(dst_ci.format);
    let linear_filter = linear_filter
        && !src_fmt.is_depth_or_stencil()
        && !dst_fmt.is_depth_or_stencil()
        && !src_fmt.is_int()
        && !dst_fmt.is_int();
    let need_src_view = src_layer != 0 || src_level != 0 || src_fmt != src_ci.format;
    let need_dst_view = dst_layer != 0 || dst_level != 0 || dst_fmt != dst_ci.format;
    if !need_src_view && !need_dst_view {
        src.copy_to_region(dst, src_ext, dst_ext, linear_filter);
        return;
    }
    let s_view = need_src_view.then(|| {
        let mut s_info = *src_ci;
        s_info.target = Target::Texture2D;
        s_info.width = sw;
        s_info.height = sh;
        s_info.depth = 1;
        s_info.levels = 1;
        s_info.format = src_fmt;
        src.create_view(s_info, src_layer, src_level)
    });
    let d_view = need_dst_view.then(|| {
        let mut d_info = *dst_ci;
        d_info.target = Target::Texture2D;
        d_info.width = dw;
        d_info.height = dh;
        d_info.depth = 1;
        d_info.levels = 1;
        d_info.format = dst_fmt;
        dst.create_view(d_info, dst_layer, dst_level)
    });
    let s_ref = s_view.as_ref().unwrap_or(src);
    let d_ref = d_view.as_ref().unwrap_or(dst);
    s_ref.copy_to_region(d_ref, src_ext, dst_ext, linear_filter);
    if let Some(v) = s_view {
        v.release();
    }
    if let Some(v) = d_view {
        v.release();
    }
}

/// Blits all common layers and mip levels from `src` to `dst` when rescaling a
/// host texture (1x <-> scaled).
fn blit_host_texture_scaled<T: ryujinx_graphics_gal::Texture>(
    src: &T,
    src_ci: &TextureCreateInfo,
    dst: &T,
    dst_ci: &TextureCreateInfo,
    info: &TextureInfo,
    override_format: Option<Format>,
) {
    let eff_fmt = override_format.unwrap_or(info.format_info.format);
    let linear_filter = !eff_fmt.is_depth_or_stencil() && !eff_fmt.is_int();
    let levels = src_ci.levels.min(dst_ci.levels).max(1);
    let layers = info.get_layers().max(1);
    for level in 0..levels {
        for layer in 0..layers {
            blit_single_slice(
                src,
                src_ci,
                layer,
                level,
                dst,
                dst_ci,
                layer,
                level,
                linear_filter,
                override_format,
            );
        }
    }
}

/// Returns whether forced anisotropic filtering is appropriate for the given info.
fn can_texture_force_anisotropy(info: &TextureInfo) -> bool {
    if !matches!(info.target, Target::Texture2D | Target::Texture2DArray) {
        return false;
    }

    let max_size = info.width.max(info.height);
    let max_levels = (max_size as u32).checked_ilog2().unwrap_or(0) as i32 + 1;

    info.levels >= MIN_LEVELS_FOR_FORCE_ANISOTROPY.min(max_levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;
    use crate::gpu_context::tests as gpu_tests;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_common::configuration::DirtyHacks;
    use ryujinx_graphics_gal::types::ScreenCaptureImageInfo;
    use ryujinx_graphics_gal::{
        BackendRenderer, CounterType, DepthStencilMode, GraphicsDebugLevel, HardwareInfo,
        SamplerCreateInfo, ShaderInfo, ShaderSource, SwizzleComponent,
    };
    use ryujinx_graphics_texture::size_calculator::get_block_linear_texture_size;
    use ryujinx_memory::range::MemoryRange;
    use std::collections::VecDeque;

    fn make_info(width: i32, height: i32, target: Target) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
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
            target,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    /// A linear texture's deswizzle removes the per-line stride padding,
    /// packing each row's pixel bytes contiguously (mirrors the linear branch of
    /// C# `Texture.ConvertToHostCompatibleFormat`).
    /// Uploads `sample` with some `content`, given what is known about the last one, as
    /// [`Texture::is_repeated_upload`] does. Returns whether it is skipped, and what is
    /// known afterwards.
    fn upload(
        predictor: &mut RepeatPredictor,
        held: Option<u64>,
        sample: u64,
        content: u64,
    ) -> (bool, Option<u64>) {
        let is_likely = predictor.predict((sample, 0));
        let is_repeated = is_likely && held == Some(content);
        if is_likely {
            predictor.record(held.is_some(), is_repeated);
        } else {
            predictor.record_change();
        }
        let held = if is_repeated {
            held
        } else {
            predictor.wants_hash().then_some(content)
        };
        (is_repeated, held)
    }

    #[test]
    fn repetitions_are_recognized_right_away_unless_the_content_kept_changing() {
        let mut predictor = RepeatPredictor::default();
        let mut held = None;
        // Each picture is shown for three frames.
        for frame in 0..30 {
            let is_repeated;
            (is_repeated, held) = upload(&mut predictor, held, frame / 3, frame / 3);
            assert_eq!(is_repeated, frame % 3 != 0, "frame {frame}");
        }

        // No more hashes after a while, as nothing is ever repeated.
        for frame in 100..200 {
            let is_repeated;
            (is_repeated, held) = upload(&mut predictor, held, frame, frame);
            assert!(!is_repeated);
            let changes = frame - 100 + 1;
            let is_hashed = changes < u64::from(RepeatPredictor::MAX_HASHED_CHANGES);
            assert_eq!(held.is_some(), is_hashed, "{changes} changes");
        }
        // Until the sample is, which leaves nothing to compare it to at first.
        let outcomes: Vec<_> = (0..4)
            .map(|_| {
                let is_repeated;
                (is_repeated, held) = upload(&mut predictor, held, 199, 199);
                is_repeated
            })
            .collect();
        assert_eq!(outcomes, [false, true, true, true]);
    }

    #[test]
    fn samples_that_miss_changes_are_ignored_for_longer_each_time() {
        let mut predictor = RepeatPredictor::default();
        let mut held = None;
        // Changes every time, but in a place that is not sampled.
        let mut compared = Vec::new();
        for frame in 0..300u64 {
            if held.is_some() && predictor.backoff == 0 && predictor.sample.is_some() {
                compared.push(frame);
            }
            let is_repeated;
            (is_repeated, held) = upload(&mut predictor, held, 7, frame);
            assert!(!is_repeated, "never skipped, whatever the sample says");
        }
        // Three times in a row at first, and then once after each pause.
        assert_eq!(compared[..3], [1, 2, 3]);
        let pauses: Vec<_> = compared[2..].windows(2).map(|at| at[1] - at[0]).collect();
        let (first, last) = (
            u64::from(RepeatPredictor::BACKOFF.0),
            u64::from(RepeatPredictor::BACKOFF.1),
        );
        assert!(pauses[0] > first && pauses[0] <= first + 2, "{pauses:?}");
        assert!(pauses.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(pauses.last().is_some_and(|&pause| pause > last));

        // It is trusted again once it was right.
        let repeated = (300..300 + 2 * last).find(|_| {
            let is_repeated;
            (is_repeated, held) = upload(&mut predictor, held, 7, 1000);
            is_repeated
        });
        assert!(repeated.is_some());
        assert_eq!((predictor.mispredictions, predictor.backoff), (0, 0));
        assert!(upload(&mut predictor, held, 7, 1000).0);
    }

    #[test]
    fn convert_to_host_compatible_format_destrides_a_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // populate host capabilities (queried during conversion)
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2x2 RGBA8 (8 bytes of pixels per row) with a 16-byte stride: 8 bytes
        // of padding per row.
        let mut info = make_info(2, 2, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16;
        let size_info = SizeInfo::new_linear(16 * 2);
        let range = MultiRange::single(0x1000, 16 * 2);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Two 16-byte rows: 8 data bytes + 8 padding bytes each.
        let mut data = vec![0u8; 32];
        for (i, b) in data.iter_mut().enumerate().take(8) {
            *b = i as u8 + 1; // row 0 pixels
        }
        for (i, b) in data.iter_mut().enumerate().skip(16).take(8) {
            *b = (i - 16) as u8 + 100; // row 1 pixels
        }

        let linear = tex.convert_to_host_compatible_format(&data, 0, false);

        // The padding is dropped: 2 rows x 8 pixel-bytes = 16 bytes, contiguous.
        assert_eq!(linear.len(), 16);
        assert_eq!(&linear[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&linear[8..16], &[100, 101, 102, 103, 104, 105, 106, 107]);
    }

    /// A host-incompatible compressed format is CPU-decoded during the
    /// conversion (mirrors the decoder tail of C#
    /// `Texture.ConvertToHostCompatibleFormat`). The mock host reports no BC
    /// support, so a `BC1` texture is decoded to `RGBA8`.
    #[test]
    fn convert_to_host_compatible_format_decodes_bc1() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // default caps report no BC support -> CPU decode
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 4x4 BC1 = one 8-byte block, laid out linear and tightly strided so the
        // deswizzle passes the block through unchanged and the BC1 decode runs.
        let mut info = make_info(4, 4, Target::Texture2D);
        info.is_linear = true;
        info.stride = 8;
        info.format_info = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let size_info = SizeInfo::new_linear(8);
        let range = MultiRange::single(0x1000, 8);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Solid-red BC1 block: color0 = color1 = RGB565 0xF800 (R = 31), and all
        // 16 texel indices are 0, so every texel decodes to opaque red.
        let data = [0x00, 0xF8, 0x00, 0xF8, 0x00, 0x00, 0x00, 0x00];
        let decoded = tex.convert_to_host_compatible_format(&data, 0, false);

        // The 8-byte block expanded to 4x4 RGBA8 (64 bytes) of opaque red.
        assert_eq!(decoded.len(), 4 * 4 * 4);
        for texel in decoded.chunks_exact(4) {
            assert_eq!(texel, [255, 0, 0, 255]);
        }
    }

    #[test]
    fn texture_basic_properties() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(256, 128, Target::Texture2D);
        let size_info = SizeInfo::new_linear(256 * 128 * 4);
        let range = MultiRange::single(0x1000, 256 * 128 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        assert_eq!(tex.width(), 256);
        assert_eq!(tex.height(), 128);
        assert_eq!(tex.target(), Target::Texture2D);
        assert_eq!(tex.format(), Format::R8G8B8A8Unorm);
        assert!(!tex.is_view());
        assert!(!tex.has_views());
        assert_eq!(tex.reference_count(), 0);
    }

    #[test]
    fn texture_reference_counting() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        tex.increment_reference_count();
        assert_eq!(tex.reference_count(), 1);
        assert!(tex.has_one_reference());

        tex.increment_reference_count();
        assert_eq!(tex.reference_count(), 2);
        assert!(!tex.has_one_reference());

        // Decrement reports `true` only when the count reaches zero.
        assert!(
            !tex.decrement_reference_count(),
            "still referenced (count 1)"
        );
        assert_eq!(tex.reference_count(), 1);
        assert!(tex.decrement_reference_count(), "last reference released");
        assert_eq!(tex.reference_count(), 0);
    }

    #[test]
    fn texture_group_connection_and_cache_node() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(
            ctx.clone(),
            pm.clone(),
            info,
            size_info,
            range.clone(),
            TextureScaleMode::Undesired,
        );

        // A fresh texture has no group and no LRU cache node.
        assert!(!tex.has_group());
        assert_eq!(tex.cache_node(), None);

        // Attaching a group makes it observable through `with_group`.
        let group = crate::image::texture_group::TextureGroup::new(
            ctx,
            pm,
            info,
            Target::Texture2D,
            range,
            64 * 64 * 4,
            &Capabilities::default(),
            Vec::new(),
        );
        tex.set_group(Box::new(group));
        assert!(tex.has_group());
        assert_eq!(
            tex.with_group(super::TextureGroup::has_incompatible_overlaps),
            Some(false)
        );

        // The AutoDeleteCache LRU node round-trips.
        let mut lru = crate::image::lru_list::LruList::<u32>::default();
        let node = lru.push_back(7);
        tex.set_cache_node(Some(node));
        assert_eq!(tex.cache_node(), Some(node));
        tex.set_cache_node(None);
        assert_eq!(tex.cache_node(), None);
    }

    #[test]
    fn create_default_host_texture_allocates_backing() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // populate capabilities for make_create_info
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        assert!(tex.host_texture().is_none(), "no backing before allocation");
        tex.create_default_host_texture();
        assert!(tex.host_texture().is_some(), "host texture allocated");
    }

    /// `synchronize_full` reads the texture's guest memory, deswizzles it, and
    /// uploads it to the host texture, marking the texture loaded.
    #[test]
    fn synchronize_full_uploads_guest_data_and_marks_loaded() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities for the host-texture allocation
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // A 16x16 linear RGBA8 texture (stride = width*bpp, no padding).
        let size = 16 * 16 * 4;
        let mut info = make_info(16, 16, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16 * 4;
        let size_info = SizeInfo::new_linear(size);
        let range = MultiRange::single(0x1000, size as u64);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);
        tex.create_default_host_texture();

        assert!(!tex.has_data(), "not loaded before synchronize");
        tex.synchronize_full();
        assert!(tex.has_data(), "synchronize_full marks the texture loaded");
    }

    /// Shaders that sample an array make the guest describe even a single image as one.
    /// A few modified bytes must not upload all of it either.
    #[test]
    fn small_changes_of_single_layer_arrays_are_not_uploaded_as_a_whole() {
        for target in [Target::Texture2D, Target::Texture2DArray] {
            let ctx = Arc::new(gpu_tests::make_test_gpu_context());
            ctx.set_gpu_thread();
            let pm = Arc::new(make_test_physical_memory(0x20000));
            let mut info = make_info(256, 64, target);
            info.gob_blocks_in_y = 8;
            let size_info = get_block_linear_texture_size(256, 64, 1, 1, 1, 1, 1, 4, 8, 1, 1, 0);
            let size = size_info.total_size as usize;
            let texture = Texture::new(
                ctx,
                Arc::clone(&pm),
                info,
                size_info,
                MultiRange::single(0x1000, size as u64),
                TextureScaleMode::Undesired,
            );
            texture.create_default_host_texture();
            texture.initialize_group(false, false);

            // The mock texture ignores partial uploads, so `host_data` is that of the
            // last one of the whole texture.
            let host_data = || texture.with_host_texture(|host| host.expect("host").get_data());
            for value in 1..=BYTE_COMPARISON_SWITCH_THRESHOLD as u8 {
                pm.write(0x1000, &vec![value; size]);
                texture.synchronize_full();
                assert!(host_data().iter().all(|&byte| byte == value));
            }
            let uploaded = host_data();
            pm.write(0x1000 + 40, &[0xAA; 130]);
            texture.synchronize_full();
            assert_eq!(host_data(), uploaded, "{target:?}");
            let expected = pm.get_span(0x1000, size, false);
            assert_eq!(texture.compared_data(), Some(expected));

            pm.write(0x1000, &vec![0xBB; size]);
            texture.synchronize_full();
            assert!(host_data().iter().all(|&byte| byte == 0xBB));
        }
    }

    /// `convert_from_host_compatible_format` is the exact inverse of
    /// `convert_to_host_compatible_format` for a block-linear texture: a
    /// host-linear buffer re-swizzled to the guest layout and deswizzled back
    /// reproduces the original bytes.
    #[test]
    fn convert_from_host_compatible_format_round_trips_a_block_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities queried during the deswizzle-back conversion
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 64x8 block-linear RGBA8, single level/layer, gobBlocksInY = 1.
        let (width, height, bpp) = (64, 8, 4);
        let mut info = make_info(width, height, Target::Texture2D);
        info.gob_blocks_in_y = 1;
        let size_info =
            get_block_linear_texture_size(width, height, 1, 1, 1, 1, 1, bpp, 1, 1, 1, 0);
        let total = size_info.total_size as usize;
        let range = MultiRange::single(0x1000, total as u64);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Host-linear input: stride = align_up(64*4, 16) = 256, height 8 -> 2048.
        let host_linear: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();

        let mut guest = vec![0u8; total];
        tex.convert_from_host_compatible_format(&mut guest, &host_linear, 0, false);
        let host_out = tex.convert_to_host_compatible_format(&guest, 0, false);

        assert_eq!(
            host_linear, host_out,
            "block-linear re-swizzle is not the exact inverse of deswizzle"
        );
    }

    /// The linear branch of `convert_from_host_compatible_format` re-strides a
    /// packed host-linear texture back into the guest stride, placing each row
    /// at its stride offset and leaving the padding gaps untouched.
    #[test]
    fn convert_from_host_compatible_format_restrides_a_linear_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2x2 RGBA8: 8 packed pixel-bytes/row -> guest with a 16-byte stride.
        let mut info = make_info(2, 2, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16;
        let size_info = SizeInfo::new_linear(16 * 2);
        let range = MultiRange::single(0x1000, 16 * 2);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        let host_linear = vec![
            1u8, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103, 104, 105, 106, 107,
        ];
        let mut guest = vec![0u8; 32];
        tex.convert_from_host_compatible_format(&mut guest, &host_linear, 0, false);

        // Each 8-byte row sits at the start of its 16-byte stride; padding is 0.
        assert_eq!(&guest[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&guest[8..16], &[0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&guest[16..24], &[100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(&guest[24..32], &[0, 0, 0, 0, 0, 0, 0, 0]);
    }

    /// End-to-end texture data round-trip: guest memory is uploaded to the host
    /// texture (`synchronize_full`), then flushed back to guest memory
    /// (`flush`). For a host-native format with an identity layout the bytes
    /// must survive the full guest -> host -> guest journey unchanged. This
    /// exercises both directions of the upload/flush pipeline together.
    #[test]
    fn flush_round_trips_guest_data_through_the_host_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread(); // capabilities for allocation + flush gating
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 8x8 linear RGBA8 with no stride padding: deswizzle/reswizzle are
        // identity, so the round-trip is byte-exact.
        let size = 8 * 8 * 4;
        let mut info = make_info(8, 8, Target::Texture2D);
        info.is_linear = true;
        info.stride = 8 * 4;
        let size_info = SizeInfo::new_linear(size);
        let range = MultiRange::single(0x1000, size as u64);
        let tex = Texture::new(
            ctx,
            pm.clone(),
            info,
            size_info,
            range.clone(),
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();

        // Seed guest memory and upload it to the host texture.
        let original: Vec<u8> = (0..size).map(|i| (i & 0xFF) as u8).collect();
        pm.write(0x1000, &original);
        tex.synchronize_full();

        // Wipe guest memory, then flush the host data back over it.
        pm.write(0x1000, &vec![0u8; size as usize]);
        tex.flush();

        let read_back = pm.get_span_multi(&range, false);
        assert_eq!(
            read_back, original,
            "flush did not restore the guest data round-trip"
        );
    }

    /// Regression test for MK8D 8x8x8 3D color-grading LUT slices:
    /// flushing a sub-page texture (`512B` at `0x1000`) via `flush_if_modified`
    /// MUST use untracked writes so sibling textures packed on the same 4 KiB
    /// page (`512B` at `0x1200`) are not falsely marked CPU-dirty and skipped
    /// during eviction.
    #[test]
    fn sub_page_untracked_flush_does_not_dirty_sibling_texture() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));

        let size = 8 * 8 * 4; // 256 bytes, both fit on the same 4 KiB page 0x1000..0x2000
        let make_rt = |addr: u64, fill: u8| {
            let mut info = make_info(8, 8, Target::Texture2D);
            info.is_linear = true;
            info.stride = 8 * 4;
            let tex = Texture::new(
                ctx.clone(),
                pm.clone(),
                info,
                SizeInfo::new_linear(size),
                MultiRange::single(addr, size as u64),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            // Upload GPU-rendered data directly to host texture and mark GPU-modified.
            tex.with_host_texture(|h| h.expect("host texture").set_data(vec![fill; size as usize]));
            tex.with_group(super::super::texture_group::TextureGroup::reprotect_all);
            tex.signal_modified();
            tex
        };

        let rt0 = make_rt(0x1000, 0xAA);
        let rt1 = make_rt(0x1200, 0xBB);

        // Evicting rt0 must flush rt0 without dirtying rt1 on the same 4 KiB page.
        rt0.flush_if_modified();
        assert!(
            !rt1.check_modified(false),
            "flushing rt0 falsely dirtied sibling rt1 on the same 4 KiB page"
        );
        rt1.flush_if_modified();

        assert_eq!(
            pm.get_span(0x1000, size as usize, false),
            vec![0xAA; size as usize]
        );
        assert_eq!(
            pm.get_span(0x1200, size as usize, false),
            vec![0xBB; size as usize]
        );
    }

    /// Regression test for interleaved-mip layered textures (such as cubemap
    /// face arrays rendered one mip level at a time): flushing must write only
    /// active subresource regions and preserve guest RAM in inter-layer gaps.
    #[test]
    fn region_flush_preserves_inter_layer_gaps() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));

        // 2-layer 8x8 RGBA8 Texture2DArray (512B per layer) with explicit
        // 4096B layer stride, leaving a 3584B inter-layer gap at [0x1200..0x2000).
        let mut info = make_info(8, 8, Target::Texture2DArray);
        info.depth_or_layers = 2;
        info.gob_blocks_in_y = 1;
        info.gob_blocks_in_z = 1;
        let size_info = get_block_linear_texture_size(8, 8, 1, 1, 2, 1, 1, 4, 1, 1, 1, 4096);
        let total = size_info.total_size as u64;
        let range = MultiRange::single(0x1000, total);
        let tex = Texture::new(
            ctx,
            pm.clone(),
            info,
            size_info,
            range,
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();

        // Fill the inter-layer gap [0x1200..0x2000) with a sentinel pattern.
        let sentinel = vec![0x5Au8; 3584];
        pm.write_untracked(0x1200, &sentinel);

        tex.flush();

        assert_eq!(
            pm.get_span(0x1200, 3584, false),
            sentinel,
            "flushing a padded layered texture clobbered inter-layer guest RAM"
        );
    }

    #[test]
    fn texture_sync_and_signal_wrappers() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Undesired);

        // Without a group, the wrappers are no-ops (no panic).
        tex.synchronize_memory();
        tex.signal_modified();
        tex.signal_modifying(true);

        // With a group attached, they delegate to it without panicking.
        tex.initialize_group(false, false);
        tex.signal_modifying(true);
        tex.signal_modified();
        tex.synchronize_memory();
        assert!(tex.has_group());
    }

    #[test]
    fn texture_force_anisotropy() {
        // 256x256 with 9 levels (log2(256) + 1) should allow forced anisotropy.
        let mut info = make_info(256, 256, Target::Texture2D);
        info.levels = 9;
        assert!(can_texture_force_anisotropy(&info));

        // 1 level should not.
        info.levels = 1;
        assert!(!can_texture_force_anisotropy(&info));

        // 3D textures never force anisotropy.
        let mut info_3d = make_info(256, 256, Target::Texture3D);
        info_3d.levels = 9;
        assert!(!can_texture_force_anisotropy(&info_3d));
    }

    #[test]
    fn texture_same_dimensions_target() {
        assert!(
            Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Texture2D,
                Target::Texture2DArray,
            )
        );
        assert!(
            !Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Texture2D,
                Target::Texture3D,
            )
        );
        assert!(
            Texture::<gpu_tests::MockRenderer>::is_same_dimensions_target(
                Target::Cubemap,
                Target::CubemapArray,
            )
        );
    }

    #[test]
    fn texture_blacklist_scale() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = make_info(64, 64, Target::Texture2D);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        let tex = Texture::new(ctx, pm, info, size_info, range, TextureScaleMode::Scaled);
        assert_eq!(tex.scale_mode(), TextureScaleMode::Scaled);

        tex.blacklist_scale();
        assert_eq!(tex.scale_mode(), TextureScaleMode::Blacklisted);
    }

    #[test]
    fn set_scale_reallocates_host_texture_and_views_and_bumps_sequence() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let info = make_info(160, 90, Target::Texture2D);
        let size_info = SizeInfo::new_linear(160 * 90 * 4);
        let range = MultiRange::single(0x1000, 160 * 90 * 4);

        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info.clone(),
            range.clone(),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        let view = tex
            .create_view(info, size_info, range, 0, 0)
            .expect("child view created");

        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
        let seq0 = tex.invalidated_sequence();
        let view_seq0 = view.invalidated_sequence();

        // Upscaling via the child view delegates to storage and reallocates both at 2x.
        view.set_scale(2.0);
        assert_eq!(tex.scale_factor(), 2.0);
        assert_eq!(view.scale_factor(), 2.0);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((320, 180))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((320, 180))
        );
        assert_ne!(tex.invalidated_sequence(), seq0);
        assert_ne!(view.invalidated_sequence(), view_seq0);

        // Fractional downscale to 0.75x reallocates host texture to 120x68 (ceil).
        tex.set_scale(0.75);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((120, 68))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((120, 68))
        );

        // Blacklisting reverts storage + view back to 1.0x.
        view.blacklist_scale();
        assert_eq!(tex.scale_mode(), TextureScaleMode::Blacklisted);
        assert_eq!(tex.scale_factor(), 1.0);
        assert_eq!(
            tex.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
        assert_eq!(
            view.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((160, 90))
        );
    }

    /// Textures created before and after recompression turned on have different
    /// host formats, so their data has to come from guest memory.
    #[test]
    fn astc_copies_between_different_host_formats_reload_from_guest() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut info = make_info(32, 32, Target::Texture2D);
        info.format_info = FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4);
        let make = |recompress: bool| {
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                info,
                info.calculate_size_info(0),
                MultiRange::single(0x1000, 32 * 32),
                TextureScaleMode::Blacklisted,
            );
            tex.set_recompress_astc(recompress);
            tex.create_default_host_texture();
            tex
        };
        let (bc7, rgba8) = (make(true), make(false));
        assert!(bc7.recompresses_astc() && !rgba8.recompresses_astc());

        assert!(!rgba8.has_data());
        assert!(bc7.copy_slice_to(&rgba8, 0, 0, 0, 0));
        assert!(rgba8.has_data());
        let decoded = rgba8.with_host_texture(|h| h.map(ryujinx_graphics_gal::Texture::get_data));
        assert_eq!(decoded.map(|d| d.len()), Some(32 * 32 * 4));
    }

    #[test]
    fn propagate_scale_and_scaled_upload_readback_paths() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let info = make_info(32, 16, Target::Texture2D);
        let size_info = SizeInfo::new_linear(32 * 16 * 4);
        let range_a = MultiRange::single(0x1000, 32 * 16 * 4);
        let range_b = MultiRange::single(0x8000, 32 * 16 * 4);

        let a = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info.clone(),
            range_a,
            TextureScaleMode::Eligible,
        );
        let b = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info,
            range_b,
            TextureScaleMode::Eligible,
        );
        a.create_default_host_texture();
        b.create_default_host_texture();

        a.set_scale(2.0);
        a.propagate_scale(&b);
        assert_eq!(b.scale_factor(), 2.0);
        assert_eq!(
            b.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((64, 32))
        );

        // Scaled upload & readback allocate 1x staging/flush textures without panicking.
        a.synchronize_full();
        let readback = a.get_texture_data_from_gpu();
        assert_eq!(readback.len(), 32 * 16 * 4);

        // Both can be released once idle, and come back when needed.
        assert_eq!(a.release_idle_staging(3, 4), 0, "used too recently");
        assert_eq!(a.release_idle_staging(4, 4), 2 * 32 * 16 * 4);
        assert_eq!(a.release_idle_staging(4, 4), 0, "nothing left");
        assert_eq!(a.get_texture_data_from_gpu(), readback);
        assert_eq!(a.release_idle_staging(4, 4), 32 * 16 * 4);

        // Blacklist propagation reverts peer back to 1.0x.
        b.blacklist_scale();
        a.propagate_scale(&b);
        assert_eq!(a.scale_mode(), TextureScaleMode::Blacklisted);
        assert_eq!(a.scale_factor(), 1.0);
        assert_eq!(
            a.with_host_texture(|h| h.map(|t| (t.width(), t.height()))),
            Some((32, 16))
        );
    }

    /// The lock-free mirrors follow every change of the state they mirror, for a
    /// storage texture and its views alike.
    #[test]
    fn binding_state_mirrors_match_the_locked_state() {
        type Tex = Texture<gpu_tests::MockRenderer>;
        fn check(tex: &Tex) -> (f32, i32) {
            let locked = {
                let state = tex.state.read();
                (state.scale_factor, state.invalidated_sequence)
            };
            assert_eq!(tex.binding_state(), locked);
            assert_eq!((tex.scale_factor(), tex.invalidated_sequence()), locked);
            locked
        }

        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let info = make_info(64, 64, Target::Texture2D);
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let size_info = SizeInfo::new_linear(64 * 64 * 4);
        let tex = Texture::new(
            Arc::clone(&ctx),
            pm,
            info,
            size_info.clone(),
            range.clone(),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        let view = tex
            .create_view(info, size_info, range.clone(), 0, 0)
            .expect("view created");
        assert_eq!(check(&tex), (1.0, 0));
        assert_eq!(check(&view), (1.0, 0));

        // Rescaling replaces the host texture of the storage and its view.
        tex.set_scale(2.0);
        assert_eq!(check(&tex), (2.0, 1));
        assert_eq!(check(&view), (2.0, 1));
        // The same scale again replaces nothing.
        tex.set_scale(2.0);
        assert_eq!(check(&tex), (2.0, 1));
        view.blacklist_scale();
        assert_eq!(check(&tex), (1.0, 2));
        assert_eq!(check(&view), (1.0, 2));

        // A new sequence is visible to everyone who sees the new generation.
        let generation = global_texture_invalidate_gen();
        view.remove_from_pools();
        assert!(global_texture_invalidate_gen() > generation);
        assert_eq!(check(&view), (1.0, 3));
        assert_eq!(check(&tex), (1.0, 2));

        tex.unmapped(&range);
        assert_eq!(check(&tex), (1.0, 3));
        tex.dispose_for_shutdown();
        assert_eq!(check(&tex), (1.0, 4));

        // Reading them needs no lock at all.
        let _writer = tex.state.write();
        assert_eq!(tex.binding_state(), (1.0, 4));
    }

    /// The guard hands out what the closure-based accessor would, but leaves
    /// waiting and creating views to that one.
    #[test]
    fn try_target_host_guard_never_waits_or_creates_views() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let mut info = make_info(16, 16, Target::Texture2D);
        info.format_info = FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4);
        let tex = Texture::new(
            ctx,
            pm,
            info,
            SizeInfo::new_linear(16 * 16 * 4),
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Eligible,
        );
        let guard_fmt = |target: Target, fmt: Option<Format>| {
            tex.try_target_host_guard(target, fmt).map(|h| h.format())
        };
        assert_eq!(guard_fmt(Target::Texture2D, None), None, "no host texture");
        tex.create_default_host_texture();

        let srgb = Some(Format::R8G8B8A8Srgb);
        let unorm = Some(Format::R8G8B8A8Unorm);
        assert_eq!(guard_fmt(Target::Texture2D, None), srgb);
        assert_eq!(guard_fmt(Target::Texture2D, srgb), srgb, "not an override");
        assert_eq!(guard_fmt(Target::Texture3D, None), None, "incompatible");

        for (target, fmt) in [(Target::Texture2D, unorm), (Target::Texture2DArray, None)] {
            assert_eq!(guard_fmt(target, fmt), None, "no view yet");
            assert!(tex.with_target_and_format_host_texture(target, fmt, |h| h.is_some()));
            assert_eq!(guard_fmt(target, fmt), fmt.or(srgb));
        }

        // Several guards of one texture can be held together.
        let held = tex.try_target_host_guard(Target::Texture2D, None);
        assert!(held.is_some());
        assert_eq!(guard_fmt(Target::Texture2D, unorm), unorm);
        drop(held);
        let writer = tex.state.write();
        assert_eq!(guard_fmt(Target::Texture2D, None), None, "locked");
        drop(writer);
    }

    #[test]
    fn with_target_and_format_host_texture_creates_and_caches_linear_view() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let mut info = make_info(16, 16, Target::Texture2D);
        info.format_info = FormatInfo::new(Format::R8G8B8A8Srgb, 1, 1, 4, 4);
        let size_info = SizeInfo::new_linear(16 * 16 * 4);
        let tex = Texture::new(
            ctx,
            pm,
            info,
            size_info,
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();

        // No override keeps the original sRGB format.
        let orig_fmt = tex.with_target_and_format_host_texture(Target::Texture2D, None, |h| {
            h.map(gpu_tests::MockTexture::format)
        });
        assert_eq!(orig_fmt, Some(Format::R8G8B8A8Srgb));

        // Linear override (non-sRGB Maxwell sampler) creates & caches an Unorm view.
        let linear_fmt = tex.with_target_and_format_host_texture(
            Target::Texture2D,
            Some(Format::R8G8B8A8Unorm),
            |h| h.map(gpu_tests::MockTexture::format),
        );
        assert_eq!(linear_fmt, Some(Format::R8G8B8A8Unorm));

        // Repeated call hits the cached view cleanly.
        let cached_fmt = tex.with_target_and_format_host_texture(
            Target::Texture2D,
            Some(Format::R8G8B8A8Unorm),
            |h| h.map(gpu_tests::MockTexture::format),
        );
        assert_eq!(cached_fmt, Some(Format::R8G8B8A8Unorm));
    }

    fn make_rgba8_texture(format: Format) -> Arc<Texture<gpu_tests::MockRenderer>> {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x40000));
        let mut info = make_info(16, 16, Target::Texture2D);
        info.format_info = FormatInfo::new(format, 1, 1, 4, 4);
        let tex = Texture::new(
            ctx,
            pm,
            info,
            SizeInfo::new_linear(16 * 16 * 4),
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        tex
    }

    #[test]
    fn storage_format_override_is_only_set_for_other_formats() {
        let tex = make_rgba8_texture(Format::R8G8B8A8Unorm);
        let format_override = |format: Format, bytes_per_pixel: u8| {
            tex.storage_format_override(&FormatInfo::new(format, 1, 1, bytes_per_pixel, 4))
        };
        assert_eq!(format_override(Format::R8G8B8A8Unorm, 4), None);
        for format in [Format::R32Uint, Format::R8G8B8A8Srgb] {
            assert_eq!(format_override(format, 4), Some(format));
        }
        assert_eq!(format_override(Format::R16G16B16A16Float, 8), None);
        assert_eq!(tex.storage_format_override(&FormatInfo::INVALID), None);

        let tex = make_rgba8_texture(Format::R8G8B8A8Srgb);
        let unorm = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        assert_eq!(
            tex.storage_format_override(&unorm),
            Some(Format::R8G8B8A8Unorm)
        );
        assert_eq!(tex.storage_format_override(&tex.info().format_info), None);
    }

    /// Bindings that use one of the views stay valid until it is evicted.
    #[test]
    fn format_views_of_a_texture_coexist() {
        let formats = [
            Format::R32Uint,
            Format::R32Sint,
            Format::R32Float,
            Format::R16G16Uint,
            Format::R16G16Sint,
            Format::R16G16Float,
            Format::R8G8B8A8Uint,
            Format::R8G8B8A8Sint,
        ];
        assert_eq!(formats.len(), MAX_FORMAT_VIEWS);
        let tex = make_rgba8_texture(Format::R8G8B8A8Unorm);
        let bind = |format: Format| {
            tex.with_target_and_format_host_texture(Target::Texture2D, Some(format), |host| {
                assert_eq!(host.map(gpu_tests::MockTexture::format), Some(format));
            });
        };
        let has_view = |format: Format| {
            tex.try_target_host_guard(Target::Texture2D, Some(format))
                .is_some()
        };

        let sequence = tex.invalidated_sequence();
        formats.into_iter().for_each(bind);
        assert!(formats.into_iter().all(has_view));
        assert_eq!(tex.invalidated_sequence(), sequence);

        let generation = global_texture_invalidate_gen();
        bind(Format::R8G8B8A8Srgb);
        assert_ne!(tex.invalidated_sequence(), sequence);
        assert_ne!(global_texture_invalidate_gen(), generation);
        assert!(!has_view(formats[0]));
        assert!(formats[1..].iter().all(|&format| has_view(format)));
    }

    #[test]
    fn resolve_blit_format_preserves_view_and_cross_format_aliases() {
        let mut src_ci = TextureCreateInfo {
            width: 1920,
            height: 1080,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R16G16Float,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let dst_ci = TextureCreateInfo {
            width: 960,
            height: 540,
            format: Format::R11G11B10Float,
            ..src_ci
        };

        // Cross-format same-bpp alias (R16G16Float -> R11G11B10Float) picks R11G11B10Float.
        assert_eq!(
            resolve_blit_format(&src_ci, &dst_ci, None),
            Some(Format::R11G11B10Float)
        );
        // View-written R11G11B10Float on R16G16Float storage -> R16G16Float peer preserves R11G11B10Float.
        let same_backing_dst = TextureCreateInfo {
            width: 960,
            height: 540,
            format: Format::R16G16Float,
            ..src_ci
        };
        assert_eq!(
            resolve_blit_format(&src_ci, &same_backing_dst, Some(Format::R11G11B10Float)),
            Some(Format::R11G11B10Float)
        );
        // Same format with no view override takes the zero-view fast path.
        src_ci.format = Format::R11G11B10Float;
        assert_eq!(resolve_blit_format(&src_ci, &dst_ci, None), None);
    }

    #[test]
    fn view_write_records_storage_written_format_and_upgrades_eligible_copy_peer() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mut storage_info = make_info(64, 32, Target::Texture2D);
        storage_info.format_info = FormatInfo::new(Format::R16G16Float, 1, 1, 4, 2);
        let size_info = SizeInfo::new_linear(64 * 32 * 4);

        let storage = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            storage_info,
            size_info.clone(),
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Eligible,
        );
        storage.create_default_host_texture();
        storage.initialize_group(false, false);
        storage.set_scale(2.0);

        let mut view_info = storage_info;
        view_info.format_info = FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3);
        let view = storage
            .create_view(
                view_info,
                size_info.clone(),
                MultiRange::single(0x1000, 64 * 32 * 4),
                0,
                0,
            )
            .expect("create R11G11B10Float view over R16G16Float storage");
        view.signal_modified();
        assert_eq!(
            storage.state.read().last_written_format,
            Some(Format::R11G11B10Float)
        );

        let peer_eligible = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            view_info,
            size_info.clone(),
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Eligible,
        );
        peer_eligible.create_default_host_texture();
        peer_eligible.initialize_group(false, false);

        let _ = Texture::link_slice_copy_dependency(&storage, 0, 0, &peer_eligible, 0, 0, true);
        assert_eq!(peer_eligible.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(peer_eligible.scale_factor(), 2.0);
        // Peer has R11G11B10Float backing matching the view-written format -> no extra override needed.
        assert_eq!(peer_eligible.state.read().last_written_format, None);

        // An `Undesired` peer stays 1.0x and still receives a format-safe scaled blit.
        let peer_undesired = Texture::new(
            ctx,
            pm,
            view_info,
            size_info,
            MultiRange::single(0x1000, 64 * 32 * 4),
            TextureScaleMode::Undesired,
        );
        peer_undesired.create_default_host_texture();
        peer_undesired.initialize_group(false, false);
        let _ = Texture::link_slice_copy_dependency(&storage, 0, 0, &peer_undesired, 0, 0, true);
        assert_eq!(peer_undesired.scale_mode(), TextureScaleMode::Undesired);
        assert_eq!(peer_undesired.scale_factor(), 1.0);
        assert_eq!(peer_undesired.state.read().last_written_format, None);
    }

    const NO_CAPS: TextureHostCaps = TextureHostCaps {
        force_storage_usage: false,
        force_unrestricted_mutable: false,
        prefer_system_memory: false,
    };

    /// Textures of a renderer that only makes them support what is asked for.
    struct CompressedFixture {
        ctx: Arc<GpuContext<gpu_tests::MockRenderer>>,
        pm: Arc<PhysicalMemory>,
    }

    impl CompressedFixture {
        const SIZE: u64 = 64 * 32 * 4;

        fn new() -> Self {
            let ctx = Arc::new(gpu_tests::make_test_gpu_context());
            ctx.set_gpu_thread();
            ctx.renderer().set_compressing();
            Self {
                ctx,
                pm: Arc::new(make_test_physical_memory(0x80000)),
            }
        }

        fn info(format: Format, components: u8) -> TextureInfo {
            let mut info = make_info(64, 32, Target::Texture2D);
            info.format_info = FormatInfo::new(format, 1, 1, 4, components);
            info
        }

        fn create(&self, info: TextureInfo) -> Arc<Texture<gpu_tests::MockRenderer>> {
            let texture = Texture::new(
                Arc::clone(&self.ctx),
                Arc::clone(&self.pm),
                info,
                SizeInfo::new_linear(Self::SIZE as i32),
                MultiRange::single(0x1000, Self::SIZE),
                TextureScaleMode::Eligible,
            );
            texture.create_default_host_texture();
            texture.initialize_group(false, false);
            texture
        }

        /// An RGBA8 texture whose host texture has some content.
        fn create_filled(&self) -> Arc<Texture<gpu_tests::MockRenderer>> {
            let texture = self.create(Self::info(Format::R8G8B8A8Unorm, 4));
            texture.with_host_texture(|host| host.unwrap().set_data(Self::content()));
            assert_eq!(texture.host_caps(), NO_CAPS);
            texture
        }

        fn content() -> Vec<u8> {
            (0..Self::SIZE).map(|i| (i * 7 % 251) as u8).collect()
        }

        fn create_view(
            storage: &Arc<Texture<gpu_tests::MockRenderer>>,
            info: TextureInfo,
        ) -> Arc<Texture<gpu_tests::MockRenderer>> {
            let size_info = SizeInfo::new_linear(Self::SIZE as i32);
            let range = MultiRange::single(0x1000, Self::SIZE);
            storage.create_view(info, size_info, range, 0, 0).unwrap()
        }

        fn created(&self) -> u32 {
            self.ctx.renderer().textures_created()
        }
    }

    fn assert_host(
        texture: &Texture<gpu_tests::MockRenderer>,
        has_storage: bool,
        is_unrestricted: bool,
    ) {
        let caps = TextureHostCaps {
            force_storage_usage: has_storage,
            force_unrestricted_mutable: is_unrestricted,
            prefer_system_memory: false,
        };
        assert_eq!(texture.host_caps(), caps);
        texture.with_host_texture(|host| {
            let host = host.unwrap();
            assert_eq!(host.has_storage_usage(), has_storage);
            assert_eq!(host.has_unrestricted_views(), is_unrestricted);
            assert!(host.get_data() == CompressedFixture::content());
        });
    }

    #[test]
    fn storage_binding_promotes_a_texture_and_its_views_once() {
        let fx = CompressedFixture::new();
        for is_through_view in [false, true] {
            let texture = fx.create_filled();
            let view = CompressedFixture::create_view(&texture, texture.info());
            assert_host(&view, false, false);

            // Views for other uses of the texture are created again when needed.
            for tex in [&texture, &view] {
                tex.with_target_host_texture(Target::Texture2DArray, |host| {
                    assert!(host.is_some());
                });
                assert!(tex.state.read().array_view_texture.is_some());
            }

            let created = fx.created();
            let promotions = host_promotion_count();
            let invalidate_gen = global_texture_invalidate_gen();
            let sequences = [&texture, &view].map(|tex| tex.invalidated_sequence());
            let bound = if is_through_view { &view } else { &texture };
            for _ in 0..2 {
                bound.prepare_storage_binding(&FormatInfo::INVALID);
                bound.ensure_host_capabilities(true, false);
                assert_eq!(fx.created(), created + 1);
                assert_eq!(host_promotion_count(), promotions + 1);
            }
            assert!(global_texture_invalidate_gen() > invalidate_gen);
            for (tex, sequence) in [&texture, &view].into_iter().zip(sequences) {
                assert_host(tex, true, false);
                assert_eq!(tex.invalidated_sequence(), sequence + 1);
                assert!(tex.state.read().array_view_texture.is_none());
            }

            // The view shows the new texture, not a copy of the old one.
            texture.with_host_texture(|host| host.unwrap().set_data(vec![1, 2, 3]));
            view.with_host_texture(|host| assert_eq!(host.unwrap().get_data(), [1, 2, 3]));
        }
    }

    #[test]
    fn srgb_twin_views_do_not_promote() {
        let fx = CompressedFixture::new();
        let texture = fx.create_filled();
        let created = fx.created();

        let view = CompressedFixture::create_view(
            &texture,
            CompressedFixture::info(Format::R8G8B8A8Srgb, 4),
        );
        for (tex, format) in [
            (&texture, Format::R8G8B8A8Unorm),
            (&texture, Format::R8G8B8A8Srgb),
            (&view, Format::R8G8B8A8Unorm),
            (&view, Format::R8G8B8A8Srgb),
        ] {
            tex.with_target_and_format_host_texture(Target::Texture2D, Some(format), |host| {
                assert_eq!(host.unwrap().format(), format);
            });
        }
        assert_eq!(fx.created(), created);
        for tex in [&texture, &view] {
            assert_host(tex, false, false);
        }

        // Only a storage image is needed, with the same formats.
        view.prepare_storage_binding(&FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4));
        assert_eq!(fx.created(), created + 1);
        for tex in [&texture, &view] {
            assert_host(tex, true, false);
        }
    }

    #[test]
    fn cross_class_views_promote_once() {
        let fx = CompressedFixture::new();
        let aliased = CompressedFixture::info(Format::R32Uint, 1);

        let texture = fx.create_filled();
        let created = fx.created();
        for _ in 0..2 {
            let view = CompressedFixture::create_view(&texture, aliased);
            for tex in [&texture, &view] {
                assert_host(tex, false, true);
            }
            assert_eq!(fx.created(), created + 1);
        }

        let texture = fx.create_filled();
        let view = CompressedFixture::create_view(&texture, texture.info());
        let created = fx.created();
        for tex in [&view, &texture] {
            for format in [Format::R32Uint, Format::R16G16Float] {
                tex.with_target_and_format_host_texture(Target::Texture2D, Some(format), |host| {
                    assert_eq!(host.unwrap().format(), format);
                });
                assert_host(tex, false, true);
                assert_eq!(fx.created(), created + 1);
            }
        }

        // It can still become a storage image, and stays unrestricted then.
        view.prepare_storage_binding(&aliased.format_info);
        assert_eq!(fx.created(), created + 2);
        for tex in [&texture, &view] {
            assert_host(tex, true, true);
        }

        // Binding a storage image with such a format needs both right away.
        let texture = fx.create_filled();
        let created = fx.created();
        texture.prepare_storage_binding(&aliased.format_info);
        assert_eq!(fx.created(), created + 1);
        assert_host(&texture, true, true);
    }

    #[test]
    fn multisample_copies_promote_both_textures() {
        let fx = CompressedFixture::new();
        let multisample = |format, components| {
            let mut info = CompressedFixture::info(format, components);
            info.target = Target::Texture2DMultisample;
            info.samples_in_x = 2;
            info.samples_in_y = 2;
            info
        };

        for is_resolve in [false, true] {
            let single = fx.create_filled();
            let multi = fx.create(multisample(Format::R8G8B8A8Unorm, 4));
            multi.with_host_texture(|host| {
                host.unwrap().set_data(CompressedFixture::content());
            });
            let created = fx.created();
            // The mock checks what the host copy needs.
            for _ in 0..2 {
                assert!(if is_resolve {
                    multi.copy_slice_to(&single, 0, 0, 0, 0)
                } else {
                    single.copy_slice_to(&multi, 0, 0, 0, 0)
                });
                assert_eq!(fx.created(), created + 2);
            }
            assert_host(&single, is_resolve, true);
            assert_host(&multi, false, true);
        }

        // With equal sample counts, it is a plain copy.
        let (src, dst) = (fx.create_filled(), fx.create_filled());
        let created = fx.created();
        assert!(src.copy_slice_to(&dst, 0, 0, 0, 0));
        assert_eq!(fx.created(), created);
        assert_host(&dst, false, false);
    }

    #[test]
    fn scaling_keeps_what_the_host_texture_supports() {
        let fx = CompressedFixture::new();
        let texture = fx.create_filled();
        texture.set_scale(2.0);
        assert_eq!(texture.host_caps(), NO_CAPS);
        texture.ensure_host_capabilities(true, false);
        texture.set_scale(1.0);
        assert!(texture.host_caps().force_storage_usage);
        assert!(!texture.host_caps().force_unrestricted_mutable);

        // A promotion does not change the scale.
        texture.set_scale(2.0);
        let view = CompressedFixture::create_view(
            &texture,
            CompressedFixture::info(Format::R11G11B10Float, 3),
        );
        for tex in [&texture, &view] {
            assert!(tex.host_caps().force_storage_usage);
            assert!(tex.host_caps().force_unrestricted_mutable);
            assert_eq!(tex.scale_factor(), 2.0);
            assert_eq!(tex.scale_mode(), TextureScaleMode::Scaled);
            tex.with_host_texture(|host| assert_eq!(host.unwrap().width(), 128));
        }
    }

    #[test]
    fn content_with_an_aliased_format_can_be_scaled_and_flushed() {
        let fx = CompressedFixture::new();
        let source = fx.create(CompressedFixture::info(Format::R32Uint, 1));

        // Scaled after the copy that brought it.
        let texture = fx.create_filled();
        assert!(source.copy_slice_to(&texture, 0, 0, 0, 0));
        assert_eq!(
            texture.state.read().last_written_format,
            Some(Format::R32Uint)
        );
        assert_host(&texture, false, false);
        texture.set_scale(2.0);
        assert!(texture.host_caps().force_unrestricted_mutable);

        // Scaled before it.
        let texture = fx.create_filled();
        source.set_scale(2.0);
        texture.set_scale(2.0);
        assert_eq!(texture.host_caps(), NO_CAPS);
        assert!(source.copy_slice_to(&texture, 0, 0, 0, 0));
        assert!(texture.host_caps().force_unrestricted_mutable);
        let promotions = host_promotion_count();
        texture.flush_texture_data_to_guest_tracked(false);
        assert!(texture.state.read().flush_host_texture.is_some());
        assert_eq!(host_promotion_count(), promotions);
    }

    #[test]
    fn unrestricted_textures_are_never_replaced() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let mut fx = CompressedFixture::new();
        fx.ctx = ctx;
        let depth_fx = CompressedFixture::new();
        for (fx, format) in [(&fx, Format::R8G8B8A8Unorm), (&depth_fx, Format::D32Float)] {
            let texture = fx.create(CompressedFixture::info(format, 1));
            texture.ensure_host_capabilities(true, true);
            texture.prepare_storage_binding(&FormatInfo::new(Format::R32Uint, 1, 1, 4, 1));
            assert_eq!(fx.created(), 1);
        }
    }

    /// A 1x block-linear texture with everything that belongs to it, at 0x1000.
    fn make_block_linear(info: TextureInfo) -> Arc<Texture<gpu_tests::MockRenderer>> {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let size_info = info.calculate_size_info(0);
        let size = u64::try_from(size_info.total_size).unwrap();
        let texture = Texture::new(
            ctx,
            pm,
            info,
            size_info,
            MultiRange::single(0x1000, size),
            TextureScaleMode::Eligible,
        );
        texture.create_default_host_texture();
        texture.initialize_group(false, false);
        texture
    }

    #[test]
    fn supports_direct_buffer_copy_accepts_multi_mip_and_2d_array() {
        let with = |target, levels, depth_or_layers| TextureInfo {
            depth_or_layers,
            levels,
            ..make_info(64, 64, target)
        };
        for info in [
            with(Target::Texture2D, 1, 1),
            with(Target::Texture2D, 4, 1),
            with(Target::Texture2DArray, 1, 3),
            with(Target::Texture2DArray, 4, 3),
            with(Target::Cubemap, 2, 1),
            with(Target::CubemapArray, 2, 2),
        ] {
            let texture = make_block_linear(info);
            let shape = (info.target, info.levels, info.depth_or_layers);
            assert!(texture.supports_direct_buffer_copy(), "{shape:?}");

            // The other requirements are the same for all of them.
            texture.set_scale(2.0);
            assert!(!texture.supports_direct_buffer_copy(), "scaled {shape:?}");
        }

        let mut depth = with(Target::Texture2DArray, 2, 2);
        depth.format_info = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let mut compressed = with(Target::Texture2DArray, 2, 2);
        compressed.format_info = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let mut multisample = with(Target::Texture2DMultisample, 1, 1);
        (multisample.samples_in_x, multisample.samples_in_y) = (2, 2);
        for info in [
            depth,
            compressed,
            multisample,
            with(Target::Texture3D, 1, 4),
        ] {
            let texture = make_block_linear(info);
            let shape = (info.target, info.format_info.format);
            assert!(!texture.supports_direct_buffer_copy(), "{shape:?}");
        }
    }

    #[test]
    fn layers_and_levels_are_found_by_their_address() {
        let info = TextureInfo {
            levels: 3,
            depth_or_layers: 2,
            ..make_info(64, 64, Target::Texture2DArray)
        };
        let texture = make_block_linear(info);
        let layer_size = u64::try_from(texture.size_info.layer_size).unwrap();
        for level in 0..3 {
            let offset = u64::try_from(texture.size_info.get_mip_offset(level)).unwrap();
            for layer in 0..2 {
                let address = 0x1000 + layer_size * layer + offset;
                let found = texture.layer_level_at(address);
                assert_eq!(found, Some((layer as i32, level)));
                assert_eq!(texture.level_at(address), (layer == 0).then_some(level));
                assert_eq!(texture.layer_level_at(address + 4), None);
            }
        }
        assert_eq!(texture.layer_level_at(0xf00), None, "in front of it");
    }

    #[test]
    fn regions_are_only_uploaded_to_host_textures_that_can_take_them() {
        let info = TextureInfo {
            levels: 2,
            depth_or_layers: 2,
            ..make_info(64, 32, Target::Texture2DArray)
        };
        let texture = make_block_linear(info);
        let upload = |(layer, level), (x, y, width, height), size| {
            texture.state.write().current_data = Some(vec![0; 4]);
            let region = Rectangle::new(x, y, width, height);
            let is_uploaded = texture.set_data_linear_region(vec![1; size], layer, level, region);
            // Nothing is compared with what was there before.
            assert_eq!(texture.state.read().current_data.is_none(), is_uploaded);
            is_uploaded
        };
        assert!(upload((0, 0), (8, 4, 16, 2), 16 * 2 * 4));
        assert!(upload((1, 1), (16, 8, 16, 8), 16 * 8 * 4));

        assert!(!upload((0, 0), (8, 4, 16, 2), 16 * 4), "too little data");
        assert!(!upload((2, 0), (0, 0, 1, 1), 4), "no such layer");
        assert!(!upload((0, 2), (0, 0, 1, 1), 4), "no such level");
        assert!(!upload((1, 1), (17, 8, 16, 8), 16 * 8 * 4), "too wide");
        assert!(!upload((0, 0), (0, 31, 1, 2), 8), "too high");
        assert!(!upload((0, 0), (-1, 0, 1, 1), 4), "out of bounds");

        texture.set_scale(2.0);
        assert!(!upload((0, 0), (8, 4, 16, 2), 16 * 2 * 4), "scaled");
    }

    #[test]
    fn region_uploads_to_views_make_the_storage_forget_what_it_was_loaded_from() {
        let info = make_info(64, 32, Target::Texture2D);
        let storage = make_block_linear(info);
        let range = storage.range.read().clone();
        let view = storage
            .create_view(info, storage.size_info.clone(), range, 0, 0)
            .unwrap();
        storage.state.write().current_data = Some(vec![0; 4]);
        assert!(view.set_data_linear_region(vec![1; 4], 0, 0, Rectangle::new(3, 5, 1, 1)));
        assert!(storage.state.read().current_data.is_none());
    }

    #[test]
    fn linear_readback_is_only_rushed_while_the_cpu_reads() {
        let mut readback = TextureReadbackState::default();
        assert!(readback.is_read_often(), "presumed for linear textures");

        for _ in 0..FLUSH_BALANCE_INCREMENT {
            readback.modify_flush_balance(-FLUSH_BALANCE_WRITE_COST);
        }
        assert!(!readback.is_read_often(), "copied in vain a few times");

        readback.modify_flush_balance(FLUSH_BALANCE_INCREMENT);
        assert!(readback.is_read_often(), "read again");
    }

    #[test]
    fn linear_readback_pacer_allows_bursts_and_refills_over_time() {
        const REFILL_NS: u64 = LinearReadbackPacer::REFILL_NS;
        let start = 10 * REFILL_NS;
        let pacer = LinearReadbackPacer::new();
        assert!(
            !pacer.should_submit(|| unreachable!("nothing to submit, whatever the time")),
            "nothing was written"
        );

        for _ in 0..LinearReadbackPacer::BURST_TOKENS {
            pacer.note_readback_written();
            assert!(pacer.should_submit(|| start));
            assert!(!pacer.should_submit(|| start), "submitted already");
        }
        pacer.note_readback_written();
        assert!(!pacer.should_submit(|| start + REFILL_NS - 1));
        assert!(
            pacer.should_submit(|| start + REFILL_NS),
            "the write is made up for after the refill"
        );
        pacer.note_readback_written();
        assert!(!pacer.should_submit(|| start + REFILL_NS));
    }

    type OnRetire = Box<dyn FnOnce(&[u8]) + Send>;

    /// Renderer that keeps track of what is done for linear readback, and leaves it to
    /// the test when snapshots retire.
    #[derive(Default)]
    struct ReadbackRenderer {
        /// Content of every buffer.
        buffer_data: Mutex<Vec<u8>>,
        created_syncs: Mutex<Vec<(u64, bool)>>,
        waited_syncs: Mutex<Vec<u64>>,
        /// Runs during the next `wait_sync`.
        on_wait: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        snapshots: Mutex<VecDeque<(u64, OnRetire)>>,
        /// Whether snapshots fail while they are queued.
        fails_snapshots: AtomicBool,
        unified_memory: bool,
    }

    impl BackendRenderer for ReadbackRenderer {
        type Pipeline = gpu_tests::MockPipeline;
        type Window = gpu_tests::MockWindow;
        type Texture = gpu_tests::MockTexture;
        type Program = gpu_tests::MockProgram;
        type Sampler = gpu_tests::MockSampler;
        type CounterEvent = gpu_tests::MockCounterEvent;
        type ImageArray = gpu_tests::MockImageArray;
        type TextureArray = gpu_tests::MockTextureArray;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn prefer_threading(&self) -> bool {
            false
        }
        fn pipeline(&self) -> &Self::Pipeline {
            &gpu_tests::MockPipeline
        }
        fn window(&self) -> &Self::Window {
            &gpu_tests::MockWindow
        }
        fn program_count(&self) -> u32 {
            0
        }
        fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
        fn background_context_action(
            &self,
            _action: Box<dyn FnOnce() + Send>,
            _always_background: bool,
        ) {
        }
        fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
            BufferHandle::from_raw(1)
        }
        fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
            BufferHandle::from_raw(1)
        }
        fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
            BufferHandle::from_raw(1)
        }
        fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
            gpu_tests::MockImageArray
        }
        fn create_program(&self, _shaders: &[ShaderSource], _info: ShaderInfo) -> Self::Program {
            gpu_tests::MockProgram
        }
        fn create_sampler(&self, _info: SamplerCreateInfo) -> Self::Sampler {
            gpu_tests::MockSampler
        }
        fn create_texture(&self, _info: TextureCreateInfo) -> Self::Texture {
            gpu_tests::MockTexture::default()
        }
        fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
            gpu_tests::MockTextureArray
        }
        fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
            true
        }
        fn create_sync(&self, id: u64, strict: bool) {
            self.created_syncs.lock().push((id, strict));
        }
        fn delete_buffer(&self, _buffer: BufferHandle) {}
        fn get_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _size: i32) -> Vec<u8> {
            self.buffer_data.lock().clone()
        }
        fn get_capabilities(&self) -> Capabilities {
            let mut caps = Capabilities::default();
            if self.unified_memory {
                caps.memory_type = ryujinx_graphics_gal::SystemMemoryType::UnifiedMemory;
            }
            caps
        }
        fn get_current_sync(&self) -> u64 {
            0
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            HardwareInfo {
                gpu_vendor: String::new(),
                gpu_model: String::new(),
                gpu_driver: String::new(),
            }
        }
        fn load_program_binary(
            &self,
            _program_binary: &[u8],
            _has_fragment_shader: bool,
            _info: ShaderInfo,
        ) -> Self::Program {
            gpu_tests::MockProgram
        }
        fn set_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {}
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn report_counter(
            &self,
            _counter_type: CounterType,
            _divisor: f32,
            _host_reserved: bool,
        ) -> Self::CounterEvent {
            gpu_tests::MockCounterEvent
        }
        fn reset_counter(&self, _counter_type: CounterType) {}
        fn wait_sync(&self, id: u64) {
            self.waited_syncs.lock().push(id);
            let on_wait = self.on_wait.lock().take();
            if let Some(on_wait) = on_wait {
                on_wait();
            }
        }
        fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            None
        }
        fn snapshot_buffer_for_readback(
            &self,
            _handle: BufferHandle,
            _offset: usize,
            size: usize,
            sync_id: u64,
            on_retire: OnRetire,
        ) -> bool {
            if size == 0 {
                // Direct-readback tier notification (`note_direct_readback` sentinel),
                // not a ring-buffered data snapshot.
                return false;
            }
            if self.fails_snapshots.load(Ordering::Relaxed) {
                on_retire(&[]);
            } else {
                self.snapshots.lock().push_back((sync_id, on_retire));
            }
            true
        }
    }

    /// Bytes per row of the textures made by [`make_linear`].
    const LINEAR_STRIDE: u64 = 0x100;

    /// A linear texture in two separate ranges of guest memory, which thus has two
    /// tracking handles.
    struct LinearFixture {
        ctx: Arc<GpuContext<ReadbackRenderer>>,
        pm: Arc<PhysicalMemory>,
        tex: Arc<Texture<ReadbackRenderer>>,
    }

    /// Guest memory of a [`LinearFixture`], in the order it appears in the texture.
    const LINEAR_RANGES: [(u64, usize); 2] = [(0x8000, 0x1000), (0x4000, 0x2000)];
    const LINEAR_SIZE: usize = 0x3000;

    impl LinearFixture {
        fn new() -> Self {
            Self::with_range(Self::split_range())
        }

        fn split_range() -> MultiRange {
            MultiRange::new(
                LINEAR_RANGES
                    .iter()
                    .map(|&(addr, size)| MemoryRange::new(addr, size as u64))
                    .collect(),
            )
        }

        fn with_range(range: MultiRange) -> Self {
            Self::with_renderer(ReadbackRenderer::default(), range)
        }

        /// On a GPU that shares its memory with the CPU.
        fn with_unified_memory(range: MultiRange) -> Self {
            let renderer = ReadbackRenderer {
                unified_memory: true,
                ..ReadbackRenderer::default()
            };
            Self::with_renderer(renderer, range)
        }

        fn with_renderer(renderer: ReadbackRenderer, range: MultiRange) -> Self {
            let ctx = Arc::new(GpuContext::new(
                renderer,
                GraphicsConfig::default(),
                DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let pm = Arc::new(make_test_physical_memory(0x40_0000));
            let size = range.total_size();
            let mut info = make_info(
                (LINEAR_STRIDE / 4) as i32,
                (size / LINEAR_STRIDE) as i32,
                Target::Texture2D,
            );
            info.is_linear = true;
            info.stride = LINEAR_STRIDE as i32;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                info,
                SizeInfo::new_linear(size as i32),
                range,
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            Self { ctx, pm, tex }
        }

        /// Have the GPU render `data` to the texture, and create a sync after that.
        /// Returns the number of that.
        fn render(&self, data: &[u8]) -> u64 {
            *self.ctx.renderer().buffer_data.lock() = data.to_vec();
            let sync = self.ctx.sync_number();
            self.tex.signal_modified();
            // Already created if the CPU reads the texture often.
            if self.ctx.sync_number() == sync {
                self.sync();
            }
            sync
        }

        fn sync(&self) -> u64 {
            let sync = self.ctx.sync_number();
            self.ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);
            sync
        }

        /// Have the GPU finish the oldest snapshot, which contained `data`.
        fn retire(&self, data: &[u8]) {
            let (_, on_retire) = self
                .ctx
                .renderer()
                .snapshots
                .lock()
                .pop_front()
                .expect("snapshot was queued");
            on_retire(data);
        }

        /// Content of the texture according to guest memory.
        fn guest_data(&self) -> Vec<u8> {
            LINEAR_RANGES
                .iter()
                .flat_map(|&(addr, size)| self.pm.get_span(addr, size, false))
                .collect()
        }

        fn waited_syncs(&self) -> Vec<u64> {
            self.ctx.renderer().waited_syncs.lock().clone()
        }

        fn queued_snapshots(&self) -> Vec<u64> {
            let snapshots = self.ctx.renderer().snapshots.lock();
            snapshots.iter().map(|&(sync, _)| sync).collect()
        }

        fn flush_balance(&self) -> i32 {
            self.tex.readback.lock().flush_balance
        }

        fn written_sync(&self) -> Option<u64> {
            self.tex.readback.lock().written_sync
        }

        /// Whether the CPU cannot access any part of the texture without a flush.
        fn is_protected(&self) -> bool {
            self.tex
                .with_group(|g| g.write_protected(&|_, _| true))
                .expect("group was initialized")
        }
    }

    /// Texture content that differs in every page, and for each `seed`.
    fn make_pixels(seed: u8) -> Vec<u8> {
        (0..LINEAR_SIZE)
            .map(|i| seed.wrapping_add((i / 0x1000 * 50 + i % 7) as u8))
            .collect()
    }

    #[test]
    fn failed_readback_of_an_evicted_texture_is_repeated_synchronously() {
        for fails_at_once in [false, true] {
            let f = LinearFixture::new();
            let renderer = f.ctx.renderer();
            ensure_async_eviction_sync_reader(&f.ctx);
            f.tex.synchronize_memory();
            let pixels = make_pixels(3);
            *renderer.buffer_data.lock() = pixels.clone();
            renderer
                .fails_snapshots
                .store(fails_at_once, Ordering::Relaxed);

            // Textures of tests running at the same time may be in the way.
            let is_queued = (0..1000).any(|_| {
                let is_queued = f.tex.try_async_eviction_flush(&AddressRanges::default());
                if !is_queued {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                is_queued
            });
            assert!(is_queued);
            if !fails_at_once {
                assert_ne!(f.guest_data(), pixels);
                f.retire(&[]);
            }
            assert!(f.guest_data() == pixels);

            // Nothing is left to be done, so what the guest writes next is kept.
            let newer = make_pixels(9);
            f.pm.write_untracked_multi(&LinearFixture::split_range(), &newer);
            flush_pending_async_evictions_overlapping(&f.pm, &f.ctx, &LinearFixture::split_range());
            assert!(f.guest_data() == newer);
        }
    }

    #[test]
    fn linear_readback_sync_is_strict_while_the_cpu_reads_and_paced() {
        let f = LinearFixture::new();
        let action = TextureLinearReadbackSyncAction::new(Arc::downgrade(&f.tex));
        let start = 10 * LinearReadbackPacer::REFILL_NS;

        let pacer = LinearReadbackPacer::new();
        for _ in 0..LinearReadbackPacer::BURST_TOKENS {
            pacer.note_readback_written();
            assert!(action.should_submit(&pacer, || start));
        }
        pacer.note_readback_written();
        assert!(!action.should_submit(&pacer, || start), "out of tokens");

        let pacer = LinearReadbackPacer::new();
        pacer.note_readback_written();
        f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MIN;
        assert!(!action.should_submit(&pacer, || start), "not read often");
        f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MAX;
        assert!(action.should_submit(&pacer, || start));
    }

    #[test]
    fn linear_readback_creates_strict_syncs() {
        let f = LinearFixture::new();
        // The pacer is shared with tests running at the same time, so it may take a
        // few attempts to get a token.
        let is_strict = (0..1000).any(|_| {
            f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MAX;
            let sync = f.render(&make_pixels(0));
            if f.ctx.renderer().created_syncs.lock().last() == Some(&(sync, true)) {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            false
        });
        assert!(is_strict);

        f.ctx.renderer().created_syncs.lock().clear();
        for _ in 0..10 {
            f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MIN;
            f.render(&make_pixels(0));
        }
        let created = f.ctx.renderer().created_syncs.lock().clone();
        assert_eq!(created.len(), 10);
        assert!(created.iter().all(|&(_, strict)| !strict), "{created:?}");
    }

    #[test]
    fn retired_linear_snapshot_saves_the_cpu_from_waiting() {
        let f = LinearFixture::new();
        let pixels = make_pixels(1);
        let sync = f.render(&pixels);
        assert_eq!(f.queued_snapshots(), [sync]);
        assert!(f.tex.armed_sync.load(Ordering::Acquire) > sync);
        assert_eq!(f.written_sync(), None);
        assert!(f.is_protected());

        f.retire(&pixels);
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.written_sync(), Some(sync));
        assert_eq!(f.tex.in_flight_snapshots.load(Ordering::Acquire), 0);
        assert!(!f.is_protected(), "nothing is left to flush");

        // Has to come from guest memory, not from the buffer.
        f.ctx.renderer().buffer_data.lock().clear();
        f.tex.external_flush_linear();
        assert_eq!(f.waited_syncs(), []);
        assert_eq!(f.guest_data(), pixels);

        // Only reads became possible without the texture noticing.
        let is_dirty = || f.tex.with_group(|g| g.check_dirty_all(false));
        assert_eq!(is_dirty(), Some(false));
        f.pm.write_tracked_resource(LINEAR_RANGES[0].0, &[0xEE; 4]);
        assert_eq!(is_dirty(), Some(true));
        assert_eq!(f.waited_syncs(), []);
    }

    #[test]
    fn retired_linear_snapshot_stays_protected_to_notice_the_next_read() {
        let f = LinearFixture::new();
        let pixels = make_pixels(15);
        // Another copy that is not known to be read would be the last with a snapshot.
        f.tex.readback.lock().flush_balance =
            FLUSH_BALANCE_THRESHOLD + 3 * FLUSH_BALANCE_WRITE_COST;
        let sync = f.render(&pixels);
        let balance = f.flush_balance();
        f.retire(&pixels);
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.written_sync(), Some(sync));
        assert!(f.is_protected());

        f.tex.external_flush_linear();
        assert_eq!(f.waited_syncs(), []);
        assert_eq!(f.flush_balance(), balance + FLUSH_BALANCE_INCREMENT);
        assert!(!f.is_protected());

        let sync = f.render(&pixels);
        f.retire(&pixels);
        assert_eq!(f.written_sync(), Some(sync));
        assert!(!f.is_protected(), "known to be read");
    }

    #[test]
    fn access_next_to_a_linear_texture_does_not_count_as_readback() {
        const ADDRESS: u64 = 0x8000;
        const SIZE: usize = 0x200;
        let f = LinearFixture::with_range(MultiRange::single(ADDRESS, SIZE as u64));
        let pixels = &make_pixels(16)[..SIZE];
        let read = |address| {
            f.tex.flush_linear_for_access(Some(TrackedAccess {
                address,
                size: 1,
                write: false,
                guest: true,
            }));
        };

        let sync = f.render(pixels);
        let balance = f.flush_balance();
        // In the same page, which thus needs all of its data.
        read(ADDRESS + SIZE as u64);
        assert_eq!(f.waited_syncs(), [sync]);
        assert_eq!(f.pm.get_span(ADDRESS, SIZE, false), pixels);
        assert!(!f.is_protected());
        assert_eq!(f.flush_balance(), balance);
        read(ADDRESS - 1);
        assert_eq!(f.flush_balance(), balance);

        read(ADDRESS + SIZE as u64 - 1);
        assert_eq!(f.flush_balance(), balance + FLUSH_BALANCE_INCREMENT);
    }

    #[test]
    fn small_linear_textures_are_snapshotted_on_unified_memory() {
        let f = LinearFixture::with_unified_memory(LinearFixture::split_range());
        let pixels = make_pixels(12);
        let sync = f.render(&pixels);
        assert_eq!(f.queued_snapshots(), [sync]);
        assert_eq!(f.written_sync(), None);
        assert!(f.is_protected(), "the GPU may not be done with the copy");
        assert_eq!(f.guest_data(), vec![0; LINEAR_SIZE]);

        f.retire(&pixels);
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.written_sync(), Some(sync));
        assert!(!f.is_protected());
        assert_eq!(f.waited_syncs(), []);

        f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MIN;
        f.render(&pixels);
        assert_eq!(f.queued_snapshots(), [], "not read often");

        for size in [LINEAR_STRIDE, 0x400, 0x1_0000, MAX_LINEAR_SNAPSHOT_SIZE] {
            let f = LinearFixture::with_unified_memory(MultiRange::single(0x1000, size));
            let sync = f.render(&pixels);
            assert_eq!(f.queued_snapshots(), [sync], "{size:#x} bytes");
        }
    }

    #[test]
    fn linear_flush_waits_once_and_outdates_the_snapshot() {
        let f = LinearFixture::new();
        let mut pixels = make_pixels(2);
        let sync = f.render(&pixels);

        f.tex.external_flush_linear();
        assert_eq!(f.waited_syncs(), [sync]);
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.written_sync(), Some(sync));
        // For the other handle.
        f.tex.external_flush_linear();
        assert_eq!(f.waited_syncs(), [sync]);

        // Neither side of the texture is protected anymore, so this does not flush.
        for (addr, offset) in [(LINEAR_RANGES[0].0, 0), (LINEAR_RANGES[1].0, 0x1000)] {
            f.pm.write_tracked_resource(addr, &[0xEE; 4]);
            pixels[offset..offset + 4].fill(0xEE);
        }
        assert_eq!(f.waited_syncs(), [sync]);

        f.retire(&make_pixels(2));
        assert_eq!(f.guest_data(), pixels, "the CPU's data is newer");
    }

    #[test]
    fn linear_snapshot_of_an_older_sync_is_dropped() {
        let f = LinearFixture::new();
        let old_sync = f.render(&make_pixels(3));
        let sync = f.render(&make_pixels(4));
        assert_eq!(f.queued_snapshots(), [old_sync, sync]);

        f.retire(&make_pixels(3));
        assert_eq!(f.guest_data(), vec![0; LINEAR_SIZE]);
        assert_eq!(f.written_sync(), None);
        f.tex.lift_linear_protection(old_sync);
        assert!(
            f.is_protected(),
            "the latest copy is not in guest memory yet"
        );
        f.retire(&make_pixels(4));
        assert_eq!(f.guest_data(), make_pixels(4));
        assert_eq!(f.written_sync(), Some(sync));
        assert!(!f.is_protected());
    }

    #[test]
    fn linear_snapshot_is_only_written_to_protected_memory() {
        let f = LinearFixture::new();
        let sync = f.render(&make_pixels(5));
        assert!(
            !f.tex.write_back_linear_snapshot(&make_pixels(5), sync + 1),
            "memory was not protected for that sync yet"
        );
        assert!(
            !f.tex
                .write_back_linear_snapshot(&make_pixels(5)[..LINEAR_SIZE - 1], sync),
            "incomplete"
        );
        assert_eq!(f.guest_data(), vec![0; LINEAR_SIZE]);

        // As if the CPU got access to the texture without flushing this sync.
        f.tex.with_group(|g| g.clear_read_actions(&|| true));
        f.retire(&make_pixels(5));
        assert_eq!(f.guest_data(), vec![0; LINEAR_SIZE]);
        assert_eq!(f.written_sync(), None);
    }

    #[test]
    fn cpu_write_does_not_count_as_linear_readback() {
        let f = LinearFixture::new();
        let mut pixels = make_pixels(6);
        let sync = f.render(&pixels);
        let balance = f.flush_balance();

        f.pm.write_tracked_resource(LINEAR_RANGES[0].0, &[0xEE; 4]);
        pixels[..4].fill(0xEE);
        assert_eq!(f.waited_syncs(), [sync], "the rest of the page is needed");
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.flush_balance(), balance);

        // Nor does it if the snapshot was faster.
        let pixels = make_pixels(7);
        f.render(&pixels);
        // The snapshot of the first one is outdated.
        f.retire(&make_pixels(6));
        f.retire(&pixels);
        let balance = f.flush_balance();
        f.pm.write_tracked_resource(LINEAR_RANGES[1].0, &[0xEE; 4]);
        assert_eq!(f.waited_syncs(), [sync]);
        assert_eq!(f.flush_balance(), balance);

        f.tex.external_flush_linear();
        assert_eq!(
            f.flush_balance(),
            (balance + FLUSH_BALANCE_INCREMENT).min(FLUSH_BALANCE_MAX)
        );
    }

    #[test]
    fn linear_snapshots_are_limited() {
        let f = LinearFixture::new();
        let pixels = make_pixels(8);
        for _ in 0..MAX_IN_FLIGHT_LINEAR_SNAPSHOTS + 2 {
            f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MAX;
            f.render(&pixels);
        }
        let in_flight = || f.tex.in_flight_snapshots.load(Ordering::Acquire);
        assert_eq!(in_flight(), MAX_IN_FLIGHT_LINEAR_SNAPSHOTS);
        assert_eq!(f.queued_snapshots().len(), in_flight() as usize);

        f.retire(&pixels);
        assert_eq!(in_flight(), MAX_IN_FLIGHT_LINEAR_SNAPSHOTS - 1);
        // A renderer may also drop them, for example when it shuts down.
        f.ctx.renderer().snapshots.lock().clear();
        assert_eq!(in_flight(), 0);

        f.tex.readback.lock().flush_balance = FLUSH_BALANCE_MIN;
        f.render(&pixels);
        assert_eq!(f.queued_snapshots(), [], "not read often");

        for (size, count) in [
            (MAX_LINEAR_SNAPSHOT_SIZE, 1),
            (MAX_LINEAR_SNAPSHOT_SIZE + LINEAR_STRIDE, 0),
        ] {
            let f = LinearFixture::with_range(MultiRange::single(0x1000, size));
            f.render(&pixels);
            assert_eq!(f.queued_snapshots().len(), count, "{size:#x} bytes");
        }
    }

    #[test]
    fn linear_copy_made_during_a_flush_is_retried_unless_the_cpu_writes() {
        for cpu_writes in [false, true] {
            let f = LinearFixture::new();
            let sync = f.render(&make_pixels(9));
            let (ctx, tex) = (Arc::clone(&f.ctx), Arc::downgrade(&f.tex));
            *f.ctx.renderer().on_wait.lock() = Some(Box::new(move || {
                tex.upgrade().expect("fixture owns it").signal_modified();
                ctx.create_host_sync_if_needed(HostSyncFlags::FORCE);
            }));
            f.tex.external_flush_linear();
            let is_retry = || {
                let rb = f.tex.readback.lock();
                rb.sync_action_registered && rb.is_retry
            };
            assert_eq!(f.tex.readback.lock().flushed_sync, sync + 1);
            assert!(is_retry());

            if cpu_writes {
                f.pm.write_tracked_resource(LINEAR_RANGES[0].0, &[0xEE; 4]);
            }
            let retry_sync = f.sync();
            assert!(!f.tex.readback.lock().sync_action_registered);
            if cpu_writes {
                assert_eq!(f.tex.readback.lock().flushed_sync, sync + 1);
                assert_eq!(f.guest_data()[..4], [0xEE; 4]);
            } else {
                assert_eq!(f.tex.readback.lock().flushed_sync, retry_sync);
                assert!(f.is_protected());
            }

            // Another GPU write is always read back.
            let sync = f.render(&make_pixels(10));
            assert_eq!(f.tex.readback.lock().flushed_sync, sync);
        }
    }

    #[test]
    fn completed_linear_write_is_synced_if_the_cpu_reads_often() {
        // Returns whether the write got a sync right away. If not, the next one has to
        // include it.
        fn is_synced(f: &LinearFixture) -> bool {
            let sync = f.ctx.sync_number();
            f.tex.signal_modified();
            let is_synced = f.ctx.sync_number() != sync;
            assert_ne!(f.tex.is_linear_readback_queued(), is_synced);
            if !is_synced {
                f.sync();
            }
            assert_eq!(f.ctx.sync_number(), sync + 1);
            assert_eq!(f.tex.readback.lock().flushed_sync, sync);
            is_synced
        }

        let f = LinearFixture::new();
        let set_balance = |balance| f.tex.readback.lock().flush_balance = balance;
        let sync = f.ctx.sync_number();
        assert!(is_synced(&f));
        assert_eq!(f.queued_snapshots(), [sync]);

        set_balance(FLUSH_BALANCE_MIN);
        assert!(!is_synced(&f), "not read often");
        set_balance(FLUSH_BALANCE_MAX);
        {
            let _scope = ImageBindScope::enter();
            drop(ImageBindScope::enter());
            assert!(!is_synced(&f), "the draw is yet to be recorded");
        }
        set_balance(FLUSH_BALANCE_MAX);
        assert!(is_synced(&f));

        set_balance(FLUSH_BALANCE_MAX);
        f.tex.signal_modifying(true);
        assert!(!is_synced(&f), "still bound");
        set_balance(FLUSH_BALANCE_MAX);
        let sync = f.ctx.sync_number();
        f.tex.signal_modifying(false);
        assert_eq!(f.ctx.sync_number(), sync + 1);
        assert!(is_synced(&f));

        let size = MAX_LINEAR_SNAPSHOT_SIZE + LINEAR_STRIDE;
        let f = LinearFixture::with_range(MultiRange::single(0x1000, size));
        assert!(!is_synced(&f), "too large for a snapshot");
    }

    #[test]
    fn cpu_write_before_the_sync_does_not_discard_the_linear_snapshot() {
        let f = LinearFixture::new();
        {
            let _scope = ImageBindScope::enter();
            f.tex.signal_modified();
        }
        // Next to the texture as far as the GPU is concerned.
        f.pm.write_tracked_resource(LINEAR_RANGES[0].0, &[0xEE; 4]);
        assert!(!f.is_protected());
        let sync = f.sync();
        assert!(f.is_protected());

        let pixels = make_pixels(13);
        f.retire(&pixels);
        assert_eq!(f.guest_data(), pixels);
        assert_eq!(f.written_sync(), Some(sync));
    }

    #[test]
    fn linear_retry_leaves_cpu_writes_dirty() {
        let f = LinearFixture::new();
        f.render(&make_pixels(14));
        f.tex.external_flush_linear();
        f.ctx.renderer().snapshots.lock().clear();
        {
            let mut rb = f.tex.readback.lock();
            rb.sync_action_registered = true;
            rb.is_retry = true;
        }
        let mut action = TextureLinearReadbackSyncAction::new(Arc::downgrade(&f.tex));
        assert!(!action.sync_pre_action(false));
        // By another thread, while the sync is created.
        f.pm.write_tracked_resource(LINEAR_RANGES[0].0, &[0xEE; 4]);
        assert!(action.sync_action(false));

        assert_eq!(f.tex.with_group(|g| g.check_dirty_all(false)), Some(true));
        f.retire(&make_pixels(14));
        assert_eq!(f.guest_data()[..4], [0xEE; 4]);
    }

    #[test]
    fn disposed_linear_texture_is_left_alone() {
        let f = LinearFixture::new();
        f.render(&make_pixels(11));
        f.tex.disposed.store(true, Ordering::Release);
        f.retire(&make_pixels(11));
        f.tex.external_flush_linear();
        assert_eq!(f.waited_syncs(), []);
        assert_eq!(f.guest_data(), vec![0; LINEAR_SIZE]);

        // A snapshot does not keep the texture alive either.
        let f = LinearFixture::new();
        f.render(&make_pixels(12));
        let LinearFixture { ctx, pm: _pm, tex } = f;
        let weak = Arc::downgrade(&tex);
        drop(tex);
        assert!(weak.upgrade().is_none());
        let (_, on_retire) = ctx.renderer().snapshots.lock().pop_front().expect("queued");
        on_retire(&make_pixels(12));
    }

    #[test]
    fn texture_hot_fields_pack_into_cache_line_zero() {
        type TestRenderer = gpu_tests::MockRenderer;
        let off_sync = std::mem::offset_of!(Texture<TestRenderer>, sync_flags);
        let off_frame = std::mem::offset_of!(Texture<TestRenderer>, last_used_frame);
        let off_scale = std::mem::offset_of!(Texture<TestRenderer>, scale_factor_bits);
        let off_inv = std::mem::offset_of!(Texture<TestRenderer>, invalidated_sequence_mirror);
        let off_seq = std::mem::offset_of!(Texture<TestRenderer>, last_used_seq);
        let off_disposed = std::mem::offset_of!(Texture<TestRenderer>, disposed);
        let off_buf = std::mem::offset_of!(Texture<TestRenderer>, is_buffer_hint);
        let off_state = std::mem::offset_of!(Texture<TestRenderer>, state);
        let off_host = std::mem::offset_of!(TextureState<TestRenderer>, host_texture);
        println!(
            "Texture<MockRenderer>={} B offsets: sync_flags={off_sync}, last_used_frame={off_frame}, scale_factor_bits={off_scale}, inv_seq={off_inv}, last_used_seq={off_seq}, disposed={off_disposed}, is_buffer_hint={off_buf}, state={off_state}, state.host_texture={off_host}",
            std::mem::size_of::<Texture<TestRenderer>>(),
        );
        assert!(
            off_sync < 48,
            "sync_flags must sit in ArcInner cache line 0"
        );
        assert!(
            off_frame < 48,
            "last_used_frame must sit in ArcInner cache line 0"
        );
        assert!(
            off_scale < 48,
            "scale_factor_bits must sit in ArcInner cache line 0"
        );
        assert!(
            off_inv < 48,
            "invalidated_sequence_mirror must sit in ArcInner cache line 0"
        );
        assert!(
            off_seq < 48,
            "last_used_seq must sit in ArcInner cache line 0"
        );
        assert!(
            off_disposed < 48,
            "disposed must sit in ArcInner cache line 0"
        );
        assert!(
            off_buf < 48,
            "is_buffer_hint must sit in ArcInner cache line 0"
        );
        assert!(off_state < 64, "state lock word must sit in cache line 0");
        assert_eq!(
            off_host, 0,
            "host_texture must sit at offset 0 of TextureState"
        );
    }

    #[test]
    fn fused_sync_flags_share_dirty_and_deferred_bits_across_group_and_views() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80000));
        let mut info = make_info(16, 16, Target::Texture2D);
        info.is_linear = true;
        info.stride = 16 * 4;
        let size_info = SizeInfo::new_linear(16 * 16 * 4);
        let storage = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info.clone(),
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Undesired,
        );
        storage.create_default_host_texture();
        storage.initialize_group(false, false);

        let view = storage
            .create_view(
                info,
                size_info.clone(),
                MultiRange::single(0x1000, 16 * 16 * 4),
                0,
                0,
            )
            .expect("create view");
        assert!(
            Arc::ptr_eq(&storage.sync_flags, &view.sync_flags),
            "storage and view must share a single fused sync_flags allocation"
        );

        // Initial state: dirty bit set, deferred-copy bit clear.
        assert_eq!(storage.sync_flags.load(Ordering::Acquire), SYNC_FLAG_DIRTY);
        assert!(!view.has_deferred_copies());

        // Synchronizing via the view clears SYNC_FLAG_DIRTY on the shared atomic.
        view.synchronize_memory();
        assert_eq!(storage.sync_flags.load(Ordering::Acquire), 0);
        assert_eq!(view.sync_flags.load(Ordering::Acquire), 0);

        // Setting SYNC_FLAG_DEFERRED_COPIES via an active peer copy propagates
        // to the view and is NOT clobbered when TextureGroup::reprotect_all
        // clears SYNC_FLAG_DIRTY.
        let peer = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            info,
            size_info,
            MultiRange::single(0x1000, 16 * 16 * 4),
            TextureScaleMode::Undesired,
        );
        peer.create_default_host_texture();
        peer.initialize_group(false, false);
        peer.signal_modifying(true);
        let _ = Texture::link_slice_copy_dependency(&peer, 0, 0, &storage, 0, 0, true);
        assert!(storage.has_deferred_copies());
        assert!(view.has_deferred_copies());

        storage.with_group(TextureGroup::signal_all_dirty);
        assert_eq!(
            view.sync_flags.load(Ordering::Acquire),
            SYNC_FLAG_DIRTY | SYNC_FLAG_DEFERRED_COPIES
        );
        storage.with_group(TextureGroup::reprotect_all);
        assert_eq!(
            view.sync_flags.load(Ordering::Acquire),
            SYNC_FLAG_DEFERRED_COPIES,
            "reprotect_all must clear SYNC_FLAG_DIRTY without clobbering SYNC_FLAG_DEFERRED_COPIES"
        );

        // Peer stops modifying; view.synchronize_memory executes the deferred copy
        // and clears SYNC_FLAG_DEFERRED_COPIES back to 0.
        peer.signal_modifying(false);
        view.synchronize_memory();
        assert_eq!(storage.sync_flags.load(Ordering::Acquire), 0);
        assert!(!view.has_deferred_copies());

        // reprotect_without_upload clears both bits atomically.
        storage.sync_flags.fetch_or(
            SYNC_FLAG_DIRTY | SYNC_FLAG_DEFERRED_COPIES,
            Ordering::Release,
        );
        storage.reprotect_without_upload();
        assert_eq!(storage.sync_flags.load(Ordering::Acquire), 0);
    }

    // -- Loading single slices --

    /// Host textures that record how they are written to, and keep what is.
    mod recording {
        use crate::gpu_context::tests::{MockCounterEvent, MockProgram, MockSampler};
        use parking_lot::Mutex;
        use ryujinx_graphics_gal::enums::*;
        use ryujinx_graphics_gal::traits::*;
        use ryujinx_graphics_gal::types::*;
        use std::fmt;
        use std::ops::Range;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        /// A single layer or depth slice at a level of a host texture.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct HostSlice {
            /// Number of the texture, in order of creation.
            pub texture: usize,
            pub layer: i32,
            pub level: i32,
        }

        #[derive(Clone, PartialEq, Eq)]
        pub enum HostCall {
            SetData {
                texture: usize,
                data: Vec<u8>,
            },
            SetSlice {
                slice: HostSlice,
                data: Vec<u8>,
            },
            CopySlice {
                src: HostSlice,
                dst: HostSlice,
            },
            /// Sizes are those of the regions.
            Blit {
                src: HostSlice,
                src_size: (i32, i32),
                dst: HostSlice,
                dst_size: (i32, i32),
            },
        }

        impl fmt::Debug for HostCall {
            /// Only has the size of the data, which is too long to be read.
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    Self::SetData { texture, data } => {
                        write!(f, "SetData({texture}, {} bytes)", data.len())
                    }
                    Self::SetSlice { slice, data } => {
                        write!(f, "SetSlice({slice:?}, {} bytes)", data.len())
                    }
                    Self::CopySlice { src, dst } => write!(f, "CopySlice({src:?} to {dst:?})"),
                    Self::Blit {
                        src,
                        src_size,
                        dst,
                        dst_size,
                    } => write!(f, "Blit({src:?} {src_size:?} to {dst:?} {dst_size:?})"),
                }
            }
        }

        pub struct RecordingTexture {
            pub id: usize,
            info: TextureCreateInfo,
            first_layer: i32,
            first_level: i32,
            is_system_memory: bool,
            calls: Arc<Mutex<Vec<HostCall>>>,
            content: Arc<HostContent>,
        }

        /// What a texture that is not a view has in it, ordered by level first. Empty until
        /// all of it was written to.
        struct HostContent {
            info: TextureCreateInfo,
            bytes: Mutex<Vec<u8>>,
        }

        impl HostContent {
            fn slice_range(&self, layer: i32, level: i32) -> Range<usize> {
                let info = &self.info;
                let mut start = 0;
                for at in 0..=level {
                    let blocks = |size: i32, block_size: i32| {
                        ((size >> at).max(1) as usize).div_ceil(block_size as usize)
                    };
                    let row_size =
                        blocks(info.width, info.block_width) * info.bytes_per_pixel as usize;
                    let size =
                        row_size.next_multiple_of(4) * blocks(info.height, info.block_height);
                    if at == level {
                        start += layer as usize * size;
                        return start..start + size;
                    }
                    let slices = if info.target == Target::Texture3D {
                        (info.depth >> at).max(1)
                    } else {
                        info.depth
                    };
                    start += slices as usize * size;
                }
                unreachable!()
            }

            fn slice(&self, layer: i32, level: i32) -> Vec<u8> {
                let bytes = self.bytes.lock();
                let range = self.slice_range(layer, level);
                bytes.get(range).map(<[u8]>::to_vec).unwrap_or_default()
            }

            fn set_slice(&self, layer: i32, level: i32, data: &[u8]) {
                let range = self.slice_range(layer, level);
                if let Some(slice) = self.bytes.lock().get_mut(range) {
                    if slice.len() == data.len() {
                        slice.copy_from_slice(data);
                    }
                }
            }
        }

        impl RecordingTexture {
            /// What the GPU would read from a slice.
            pub fn content(&self, layer: i32, level: i32) -> Vec<u8> {
                self.content
                    .slice(self.first_layer + layer, self.first_level + level)
            }

            /// Has the GPU write to a slice, which is not recorded.
            pub fn render(&self, layer: i32, level: i32, data: &[u8]) {
                let (layer, level) = (self.first_layer + layer, self.first_level + level);
                self.content.set_slice(layer, level, data);
                assert_eq!(self.content.slice(layer, level), data);
            }

            const fn slice(&self, layer: i32, level: i32) -> HostSlice {
                HostSlice {
                    texture: self.id,
                    layer: self.first_layer + layer,
                    level: self.first_level + level,
                }
            }
        }

        impl Texture for RecordingTexture {
            fn width(&self) -> i32 {
                self.info.width
            }
            fn height(&self) -> i32 {
                self.info.height
            }
            fn is_system_memory(&self) -> bool {
                self.is_system_memory
            }
            fn copy_to(&self, dest: &Self, _first_layer: i32, _first_level: i32) {
                let bytes = self.content.bytes.lock().clone();
                *dest.content.bytes.lock() = bytes;
            }
            fn copy_to_layer(
                &self,
                dest: &Self,
                src_layer: i32,
                dst_layer: i32,
                src_level: i32,
                dst_level: i32,
            ) {
                let src = self.slice(src_layer, src_level);
                let dst = dest.slice(dst_layer, dst_level);
                let data = self.content.slice(src.layer, src.level);
                dest.content.set_slice(dst.layer, dst.level, &data);
                self.calls.lock().push(HostCall::CopySlice { src, dst });
            }
            fn copy_to_region(
                &self,
                dest: &Self,
                src_region: Extents2D,
                dst_region: Extents2D,
                _linear_filter: bool,
            ) {
                let size = |region: Extents2D| (region.x2 - region.x1, region.y2 - region.y1);
                self.calls.lock().push(HostCall::Blit {
                    src: self.slice(0, 0),
                    src_size: size(src_region),
                    dst: dest.slice(0, 0),
                    dst_size: size(dst_region),
                });
            }
            fn copy_to_buffer(&self, _range: BufferRange, _layer: i32, _level: i32, _stride: i32) {}
            fn create_view(
                &self,
                info: TextureCreateInfo,
                first_layer: i32,
                first_level: i32,
            ) -> Self {
                Self {
                    id: self.id,
                    info,
                    first_layer: self.first_layer + first_layer,
                    first_level: self.first_level + first_level,
                    is_system_memory: self.is_system_memory,
                    calls: Arc::clone(&self.calls),
                    content: Arc::clone(&self.content),
                }
            }
            fn get_data(&self) -> Vec<u8> {
                self.content.bytes.lock().clone()
            }
            fn get_data_layer_level(&self, layer: i32, level: i32) -> Vec<u8> {
                self.content(layer, level)
            }
            fn set_data(&self, data: Vec<u8>) {
                let texture = self.id;
                self.content.bytes.lock().clone_from(&data);
                self.calls.lock().push(HostCall::SetData { texture, data });
            }
            fn set_data_layer_level(&self, data: Vec<u8>, layer: i32, level: i32) {
                let slice = self.slice(layer, level);
                self.content.set_slice(slice.layer, slice.level, &data);
                self.calls.lock().push(HostCall::SetSlice { slice, data });
            }
            fn set_data_region(
                &self,
                _data: Vec<u8>,
                _layer: i32,
                _level: i32,
                _region: Rectangle<i32>,
            ) {
                unreachable!("nothing is written to in parts");
            }
            fn set_storage(&self, _buffer: BufferRange) {}
            fn release(&self) {}
        }

        pub struct RecordingRenderer {
            pub calls: Arc<Mutex<Vec<HostCall>>>,
            capabilities: Capabilities,
            pub textures_created: AtomicUsize,
            /// Used VRAM and the budget for it.
            pub vram_mib: Mutex<(u64, u64)>,
            /// Whether new textures end up in system memory.
            pub is_vram_exhausted: AtomicBool,
        }

        impl RecordingRenderer {
            pub fn new(capabilities: Capabilities) -> Self {
                Self {
                    calls: Arc::default(),
                    capabilities,
                    textures_created: AtomicUsize::new(0),
                    vram_mib: Mutex::default(),
                    is_vram_exhausted: AtomicBool::new(false),
                }
            }
        }

        pub struct RecordingPipeline;
        pub struct RecordingWindow;
        pub struct RecordingImageArray;
        pub struct RecordingTextureArray;

        impl Pipeline for RecordingPipeline {
            type Texture = RecordingTexture;
            type Sampler = MockSampler;
            type Program = MockProgram;
            type CounterEvent = MockCounterEvent;
            type ImageArray = RecordingImageArray;
            type TextureArray = RecordingTextureArray;

            fn barrier(&self) {}
            fn begin_transform_feedback(&self, _topology: PrimitiveTopology) {}
            fn clear_buffer(&self, _dest: BufferHandle, _offset: i32, _size: i32, _value: u32) {}
            fn clear_render_target_color(
                &self,
                _index: i32,
                _layer: i32,
                _layer_count: i32,
                _component_mask: u32,
                _color: ColorF,
            ) {
            }
            fn clear_render_target_depth_stencil(
                &self,
                _layer: i32,
                _layer_count: i32,
                _depth_value: f32,
                _depth_mask: bool,
                _stencil_value: i32,
                _stencil_mask: i32,
            ) {
            }
            fn command_buffer_barrier(&self) {}
            fn copy_buffer(
                &self,
                _src: BufferHandle,
                _dst: BufferHandle,
                _src_offset: i32,
                _dst_offset: i32,
                _size: i32,
            ) {
            }
            fn dispatch_compute(&self, _groups_x: i32, _groups_y: i32, _groups_z: i32) {}
            fn draw(
                &self,
                _vertex_count: i32,
                _instance_count: i32,
                _first_vertex: i32,
                _first_instance: i32,
            ) {
            }
            fn draw_indexed(
                &self,
                _index_count: i32,
                _instance_count: i32,
                _first_index: i32,
                _first_vertex: i32,
                _first_instance: i32,
            ) {
            }
            fn draw_indexed_indirect(&self, _indirect_buffer: BufferRange) {}
            fn draw_indexed_indirect_count(
                &self,
                _indirect_buffer: BufferRange,
                _parameter_buffer: BufferRange,
                _max_draw_count: i32,
                _stride: i32,
            ) {
            }
            fn draw_indirect(&self, _indirect_buffer: BufferRange) {}
            fn draw_indirect_count(
                &self,
                _indirect_buffer: BufferRange,
                _parameter_buffer: BufferRange,
                _max_draw_count: i32,
                _stride: i32,
            ) {
            }
            fn draw_texture(
                &self,
                _texture: &Self::Texture,
                _sampler: &Self::Sampler,
                _src_region: Extents2DF,
                _dst_region: Extents2DF,
            ) {
            }
            fn end_transform_feedback(&self) {}
            fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}
            fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}
            fn set_blend_state(&self, _index: i32, _blend: BlendDescriptor) {}
            fn set_depth_bias(
                &self,
                _enables: PolygonModeMask,
                _factor: f32,
                _units: f32,
                _clamp: f32,
            ) {
            }
            fn set_depth_clamp(&self, _clamp: bool) {}
            fn set_depth_mode(&self, _mode: DepthMode) {}
            fn set_depth_test(&self, _depth_test: DepthTestDescriptor) {}
            fn set_face_culling(&self, _enable: bool, _face: Face) {}
            fn set_front_face(&self, _front_face: FrontFace) {}
            fn set_index_buffer(&self, _buffer: BufferRange, _index_type: IndexType) {}
            fn set_image(&self, _stage: ShaderStage, _binding: i32, _texture: &Self::Texture) {}
            fn set_image_array(
                &self,
                _stage: ShaderStage,
                _binding: i32,
                _array: &Self::ImageArray,
            ) {
            }
            fn set_image_array_separate(
                &self,
                _stage: ShaderStage,
                _set_index: i32,
                _array: &Self::ImageArray,
            ) {
            }
            fn set_line_parameters(&self, _width: f32, _smooth: bool) {}
            fn set_logic_op_state(&self, _enable: bool, _op: LogicalOp) {}
            fn set_multisample_state(&self, _multisample: MultisampleDescriptor) {}
            fn set_patch_parameters(
                &self,
                _vertices: i32,
                _outer_level: &[f32],
                _inner_level: &[f32],
            ) {
            }
            fn set_point_parameters(
                &self,
                _size: f32,
                _is_program_point_size: bool,
                _enable_point_sprite: bool,
                _origin: Origin,
            ) {
            }
            fn set_polygon_mode(&self, _front_mode: PolygonMode, _back_mode: PolygonMode) {}
            fn set_primitive_restart(&self, _enable: bool, _index: i32) {}
            fn set_primitive_topology(&self, _topology: PrimitiveTopology) {}
            fn set_program(&self, _program: &Self::Program) {}
            fn set_rasterizer_discard(&self, _discard: bool) {}
            fn set_render_target_color_masks(&self, _component_mask: &[u32]) {}
            fn set_render_targets(
                &self,
                _colors: &[Option<&Self::Texture>],
                _depth_stencil: Option<&Self::Texture>,
            ) {
            }
            fn set_scissors(&self, _regions: &[Rectangle<i32>]) {}
            fn set_stencil_test(&self, _stencil_test: StencilTestDescriptor) {}
            fn set_storage_buffers(&self, _buffers: &[BufferAssignment]) {}
            fn set_texture_and_sampler(
                &self,
                _stage: ShaderStage,
                _binding: i32,
                _texture: &Self::Texture,
                _sampler: Option<&Self::Sampler>,
            ) {
            }
            fn set_texture_array(
                &self,
                _stage: ShaderStage,
                _binding: i32,
                _array: &Self::TextureArray,
            ) {
            }
            fn set_texture_array_separate(
                &self,
                _stage: ShaderStage,
                _set_index: i32,
                _array: &Self::TextureArray,
            ) {
            }
            fn set_transform_feedback_buffers(&self, _buffers: &[BufferRange]) {}
            fn set_uniform_buffers(&self, _buffers: &[BufferAssignment]) {}
            fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
            fn set_vertex_attribs(&self, _vertex_attribs: &[VertexAttribDescriptor]) {}
            fn set_vertex_buffers(&self, _vertex_buffers: &[VertexBufferDescriptor]) {}
            fn set_viewports(&self, _viewports: &[Viewport]) {}
            fn texture_barrier(&self) {}
            fn texture_barrier_tiled(&self) {}
            fn try_host_conditional_rendering_value(
                &self,
                _value: &Self::CounterEvent,
                _compare: u64,
                _is_equal: bool,
            ) -> bool {
                false
            }
            fn try_host_conditional_rendering_event(
                &self,
                _value: &Self::CounterEvent,
                _compare: &Self::CounterEvent,
                _is_equal: bool,
            ) -> bool {
                false
            }
            fn end_host_conditional_rendering(&self) {}
        }

        impl Window for RecordingWindow {
            type Texture = RecordingTexture;

            fn present(
                &self,
                _texture: &Self::Texture,
                _crop: ImageCrop,
                _swap_buffers: Box<dyn FnOnce() + Send>,
            ) {
            }
            fn set_size(&self, _width: i32, _height: i32) {}
            fn change_vsync_mode(&self, _mode: VSyncMode) {}
            fn set_anti_aliasing(&self, _anti_aliasing: AntiAliasing) {}
            fn set_scaling_filter(&self, _filter_type: ScalingFilter) {}
            fn set_scaling_filter_level(&self, _level: f32) {}
            fn set_color_space_passthrough(&self, _enabled: bool) {}
        }

        impl ImageArray for RecordingImageArray {
            type Texture = RecordingTexture;
            fn set_images(&self, _index: i32, _images: &[&Self::Texture]) {}
        }

        impl TextureArray for RecordingTextureArray {
            type Texture = RecordingTexture;
            type Sampler = MockSampler;
            fn set_samplers(&self, _index: i32, _samplers: &[&Self::Sampler]) {}
            fn set_textures(&self, _index: i32, _textures: &[&Self::Texture]) {}
        }

        impl BackendRenderer for RecordingRenderer {
            type Pipeline = RecordingPipeline;
            type Window = RecordingWindow;
            type Texture = RecordingTexture;
            type Program = MockProgram;
            type Sampler = MockSampler;
            type CounterEvent = MockCounterEvent;
            type ImageArray = RecordingImageArray;
            type TextureArray = RecordingTextureArray;
            type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

            fn prefer_threading(&self) -> bool {
                false
            }
            fn pipeline(&self) -> &Self::Pipeline {
                &RecordingPipeline
            }
            fn window(&self) -> &Self::Window {
                &RecordingWindow
            }
            fn program_count(&self) -> u32 {
                0
            }
            fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
            fn background_context_action(
                &self,
                _action: Box<dyn FnOnce() + Send>,
                _always_background: bool,
            ) {
            }
            fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
                BufferHandle::from_raw(1)
            }
            fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
                BufferHandle::from_raw(1)
            }
            fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
                BufferHandle::from_raw(1)
            }
            fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
                RecordingImageArray
            }
            fn create_program(
                &self,
                _shaders: &[ShaderSource],
                _info: ShaderInfo,
            ) -> Self::Program {
                MockProgram
            }
            fn create_sampler(&self, _info: SamplerCreateInfo) -> Self::Sampler {
                MockSampler
            }
            fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
                self.create_texture_with_caps(info, false, TextureHostCaps::default())
            }
            fn create_texture_with_caps(
                &self,
                info: TextureCreateInfo,
                _is_sampled: bool,
                caps: TextureHostCaps,
            ) -> Self::Texture {
                let is_exhausted = self.is_vram_exhausted.load(Ordering::Relaxed);
                RecordingTexture {
                    id: self.textures_created.fetch_add(1, Ordering::Relaxed),
                    info,
                    first_layer: 0,
                    first_level: 0,
                    is_system_memory: caps.prefer_system_memory || is_exhausted,
                    calls: Arc::clone(&self.calls),
                    content: Arc::new(HostContent {
                        info,
                        bytes: Mutex::default(),
                    }),
                }
            }
            fn vram_usage_mib(&self) -> (u64, u64) {
                *self.vram_mib.lock()
            }
            fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
                RecordingTextureArray
            }
            fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
                true
            }
            fn create_sync(&self, _id: u64, _strict: bool) {}
            fn delete_buffer(&self, _buffer: BufferHandle) {}
            fn get_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _size: i32) -> Vec<u8> {
                Vec::new()
            }
            fn get_capabilities(&self) -> Capabilities {
                self.capabilities.clone()
            }
            fn get_current_sync(&self) -> u64 {
                0
            }
            fn get_hardware_info(&self) -> HardwareInfo {
                HardwareInfo {
                    gpu_vendor: String::new(),
                    gpu_model: String::new(),
                    gpu_driver: String::new(),
                }
            }
            fn load_program_binary(
                &self,
                _program_binary: &[u8],
                _has_fragment_shader: bool,
                _info: ShaderInfo,
            ) -> Self::Program {
                MockProgram
            }
            fn set_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {}
            fn update_counters(&self) {}
            fn pre_frame(&self) {}
            fn report_counter(
                &self,
                _counter_type: CounterType,
                _divisor: f32,
                _host_reserved: bool,
            ) -> Self::CounterEvent {
                MockCounterEvent
            }
            fn reset_counter(&self, _counter_type: CounterType) {}
            fn wait_sync(&self, _id: u64) {}
            fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
            fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
                None
            }
        }
    }

    use recording::{HostCall, HostSlice, RecordingRenderer};

    const PAGE_SIZE: u64 = 0x1000;
    const RGBA8: FormatInfo = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);

    /// A texture at 0x1000 whose host textures record how they are written to.
    struct SliceFixture {
        pm: Arc<PhysicalMemory>,
        texture: Arc<Texture<RecordingRenderer>>,
        calls: Arc<Mutex<Vec<HostCall>>>,
        /// Width, height and size in bytes of the blocks of the host format.
        host_block: (usize, usize, usize),
    }

    impl SliceFixture {
        /// For formats that the host supports.
        fn new(info: TextureInfo) -> Self {
            let format = info.format_info;
            let host_block = (
                usize::from(format.block_width),
                usize::from(format.block_height),
                usize::from(format.bytes_per_pixel),
            );
            Self::with_host_format(info, &Self::capabilities(true), false, host_block)
        }

        fn capabilities(supports_bc: bool) -> Capabilities {
            Capabilities {
                api: ryujinx_graphics_gal::TargetApi::Vulkan,
                supports_bc123_compression: supports_bc,
                supports_bc45_compression: supports_bc,
                supports_bc67_compression: supports_bc,
                ..Capabilities::default()
            }
        }

        fn with_host_format(
            info: TextureInfo,
            capabilities: &Capabilities,
            recompress_astc: bool,
            host_block: (usize, usize, usize),
        ) -> Self {
            let size = info.calculate_size_info(0).total_size_u64;
            let range = MultiRange::single(0x1000, size);
            Self::with_range(info, range, capabilities, recompress_astc, host_block)
        }

        fn with_range(
            info: TextureInfo,
            range: MultiRange,
            capabilities: &Capabilities,
            recompress_astc: bool,
            host_block: (usize, usize, usize),
        ) -> Self {
            let renderer = RecordingRenderer::new(capabilities.clone());
            let calls = Arc::clone(&renderer.calls);
            let config = GraphicsConfig::default();
            let ctx = Arc::new(GpuContext::new(renderer, config, DirtyHacks::default()));
            ctx.set_gpu_thread();

            let size = range.total_size();
            let pm = Arc::new(make_test_physical_memory(0x2000 + size as usize));
            pm.write_untracked(0x1000, &make_texels(size, 1));
            let texture = Texture::new(
                ctx,
                Arc::clone(&pm),
                info,
                info.calculate_size_info(0),
                range,
                TextureScaleMode::Eligible,
            );
            texture.set_recompress_astc(recompress_astc);
            texture.create_default_host_texture();
            texture.initialize_group(false, false);
            Self {
                pm,
                texture,
                calls,
                host_block,
            }
        }

        /// The texture after its first load, which is not recorded.
        fn loaded(self) -> Self {
            self.texture.synchronize_memory();
            assert!(self.texture.has_data());
            self.calls.lock().clear();
            self
        }

        fn synchronize(&self) -> Vec<HostCall> {
            self.texture.synchronize_memory();
            std::mem::take(&mut *self.calls.lock())
        }

        fn host_id(&self) -> usize {
            self.texture.with_host_texture(|host| host.unwrap().id)
        }

        /// Another texture with the same guest memory, whose GPU data is copied to `layers`
        /// of this one.
        fn linked_alias(&self, layers: std::ops::Range<i32>) -> Arc<Texture<RecordingRenderer>> {
            let alias = Texture::new(
                Arc::clone(&self.texture.context),
                Arc::clone(&self.pm),
                self.texture.info(),
                self.texture.size_info.clone(),
                self.texture.range(),
                TextureScaleMode::Undesired,
            );
            alias.create_default_host_texture();
            alias.initialize_group(false, false);
            alias.synchronize_memory();
            for layer in layers {
                Texture::link_slice_copy_dependency_opt(
                    &alias,
                    layer,
                    0,
                    &self.texture,
                    layer,
                    0,
                    true,
                    false,
                );
            }
            self.calls.lock().clear();
            alias
        }

        fn host_content(&self, layer: i32, level: i32) -> Vec<u8> {
            self.texture
                .with_host_texture(|host| host.unwrap().content(layer, level))
        }

        /// What guest memory has for a slice, as the host would.
        fn guest_content(&self, layer: i32, level: i32) -> Vec<u8> {
            self.convert_all()[self.converted_slice(layer, level)].to_vec()
        }

        fn guest_bytes(&self) -> Vec<u8> {
            self.pm.get_span_multi(&self.texture.range(), false)
        }

        fn textures_created(&self) -> usize {
            let renderer = self.texture.context.renderer();
            renderer.textures_created.load(Ordering::Relaxed)
        }

        /// Guest memory of a slice. Depth slices that share GOB blocks are counted as one.
        fn guest_slice(&self, layer: i32, level: i32) -> std::ops::Range<u64> {
            let size_info = self.texture.info().calculate_size_info(0);
            let slice_size = u64::try_from(size_info.slice_sizes[level as usize]).unwrap();
            let start = if self.texture.target() == Target::Texture3D {
                size_info.layer_level_offset_u64(0, level) + layer as u64 * slice_size
            } else {
                size_info.layer_level_offset_u64(layer, level)
            };
            0x1000 + start..0x1000 + start + slice_size
        }

        /// Writes a page that no other slice is in.
        fn write_slice(&self, layer: i32, level: i32, seed: u8) {
            let slice = self.guest_slice(layer, level);
            let page = slice.start.next_multiple_of(PAGE_SIZE);
            assert!(page + PAGE_SIZE <= slice.end, "{slice:x?} has no own page");
            let texels = make_texels(PAGE_SIZE, seed);
            self.pm.write_tracked_resource(page, &texels);
        }

        /// All of guest memory as the host has it, converted at once.
        fn convert_all(&self) -> Vec<u8> {
            let data = self.pm.get_span_multi(&self.texture.range(), false);
            self.texture
                .convert_to_host_compatible_format(&data, 0, false)
        }

        /// Where a slice is in the result of [`Self::convert_all`], which is ordered by
        /// level first.
        fn converted_slice(&self, layer: i32, level: i32) -> std::ops::Range<usize> {
            let info = self.texture.info();
            let (block_width, block_height, block_size) = self.host_block;
            let mut level_start = 0;
            for at in 0..=level {
                let columns = ((info.width >> at).max(1) as usize).div_ceil(block_width);
                let rows = ((info.height >> at).max(1) as usize).div_ceil(block_height);
                let slice_size = (columns * block_size).next_multiple_of(4) * rows;
                if at == level {
                    let start = level_start + layer as usize * slice_size;
                    return start..start + slice_size;
                }
                let slices = match info.target {
                    Target::Texture3D => (info.depth_or_layers >> at).max(1),
                    _ => info.get_slices(),
                };
                level_start += slices as usize * slice_size;
            }
            unreachable!()
        }

        /// Synchronizes the texture, and checks that this loads nothing but single slices,
        /// with what they have after converting all of the texture. Returns which.
        fn synchronize_slices(&self) -> Vec<(i32, i32)> {
            let converted = self.convert_all();
            let host = self.host_id();
            self.synchronize()
                .into_iter()
                .map(|call| {
                    let HostCall::SetSlice { slice, data } = call else {
                        panic!("not a slice of a texture that is not scaled");
                    };
                    let (layer, level) = (slice.layer, slice.level);
                    assert_eq!(slice.texture, host);
                    assert!(
                        data == converted[self.converted_slice(layer, level)],
                        "layer {layer}, level {level}"
                    );
                    (layer, level)
                })
                .collect()
        }

        /// Checks that all of the texture is loaded at once.
        fn assert_synchronizes_full(&self) {
            let data = self.convert_all();
            let texture = self.host_id();
            assert_eq!(self.synchronize(), [HostCall::SetData { texture, data }]);
        }

        /// What the group wants to be loaded. Takes the place of loading it.
        fn plan(&self) -> TextureSyncPlan {
            let info = self.texture.info();
            self.texture
                .with_group(|g| {
                    g.synchronize_memory_range_plan(0, 0, info.get_slices(), info.levels)
                })
                .unwrap()
        }
    }

    /// Guest memory that differs everywhere. Every other 16 bytes are a valid ASTC block of
    /// a single color, as most others are decoded to the error color.
    fn make_texels(size: u64, seed: u8) -> Vec<u8> {
        let mut state = u64::from(seed) << 32 | 0x9E37_79B9;
        let mut next = move || {
            state = state
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            (state >> 32).to_le_bytes()
        };
        let mut texels: Vec<u8> = (0..size.div_ceil(8)).flat_map(|_| next()).collect();
        for block in texels.chunks_exact_mut(32) {
            block[..8].copy_from_slice(&[0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        }
        texels.truncate(size as usize);
        texels
    }

    /// Dimensions for which not even the first levels have rows of a multiple of 4 texels.
    fn make_mip_info(target: Target, depth_or_layers: i32, levels: i32) -> TextureInfo {
        TextureInfo {
            depth_or_layers,
            levels,
            gob_blocks_in_y: 4,
            ..make_info(250, 250, target)
        }
    }

    /// Layers of this are tracked separately.
    fn make_layers_info() -> TextureInfo {
        TextureInfo {
            depth_or_layers: 4,
            ..make_info(64, 64, Target::Texture2DArray)
        }
    }

    /// Has the GPU write something to a layer. Returns what.
    fn render_layer(texture: &Texture<RecordingRenderer>, layer: i32, seed: u8) -> Vec<u8> {
        let texels = make_texels(64 * 64 * 4, seed);
        texture.with_host_texture(|host| host.unwrap().render(layer, 0, &texels));
        texels
    }

    /// The layers loaded from guest memory and those copied to, in this order.
    fn loads_and_copies(calls: &[HostCall]) -> (Vec<i32>, Vec<i32>) {
        let mut layers = (Vec::new(), Vec::new());
        for call in calls {
            match call {
                HostCall::SetSlice { slice, .. } => {
                    assert!(layers.1.is_empty(), "copies have to be last");
                    layers.0.push(slice.layer);
                }
                HostCall::CopySlice { dst, .. } => layers.1.push(dst.layer),
                _ => panic!("unexpected {call:?}"),
            }
        }
        layers
    }

    #[test]
    fn deferred_copies_and_guest_writes_to_other_slices_both_land() {
        for writes_first in [false, true] {
            let fx = SliceFixture::new(make_layers_info()).loaded();
            let alias = fx.linked_alias(0..1);
            if writes_first {
                fx.write_slice(2, 0, 2);
            }
            let rendered = render_layer(&alias, 0, 3);
            alias.signal_modified();
            assert!(fx.texture.has_deferred_copies());
            if !writes_first {
                fx.write_slice(2, 0, 2);
            }

            let calls = fx.synchronize();
            assert_eq!(loads_and_copies(&calls), (vec![2], vec![0]));
            assert_eq!(fx.host_content(0, 0), rendered);
            assert_eq!(fx.host_content(2, 0), fx.guest_content(2, 0));
            assert_eq!(fx.synchronize(), []);

            // Later writes are noticed too, as all of it is still tracked.
            for layer in 0..4 {
                fx.texture.with_group(TextureGroup::clear_modified_all);
                fx.write_slice(layer, 0, 4 + layer as u8);
                assert_eq!(fx.synchronize_slices(), [(layer, 0)]);
            }
        }
    }

    #[test]
    fn guest_writes_supersede_only_the_deferred_copy_to_the_same_slice() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let alias = fx.linked_alias(0..2);
        // The copy replaces what was written before it.
        fx.write_slice(0, 0, 2);
        let rendered = render_layer(&alias, 0, 3);
        render_layer(&alias, 1, 4);
        alias.signal_modified();
        fx.write_slice(1, 0, 5);

        let calls = fx.synchronize();
        assert_eq!(loads_and_copies(&calls), (vec![1], vec![0]));
        assert_eq!(fx.host_content(0, 0), rendered);
        assert_eq!(fx.host_content(1, 0), fx.guest_content(1, 0));
        assert!(!fx.texture.has_deferred_copies());
    }

    #[test]
    fn deferring_a_copy_keeps_other_slices_modified() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let alias = fx.linked_alias(0..1);
        let rendered = render_layer(&fx.texture, 3, 2);
        fx.texture.signal_modified();
        alias.signal_modified();
        assert!(fx.texture.is_gpu_modified());

        fx.synchronize();
        fx.texture.flush_if_modified();
        assert_eq!(fx.guest_content(3, 0), rendered);
    }

    #[test]
    fn placeholders_are_restored_before_copies_to_some_slices() {
        for (layers, is_restored) in [(0..1, true), (0..4, false)] {
            let fx = SliceFixture::new(make_layers_info()).loaded();
            let alias = fx.linked_alias(layers.clone());
            assert!(fx.texture.evict_to_placeholder(false) > 0);
            let rendered = render_layer(&alias, 0, 2);
            alias.signal_modified();

            let calls = fx.synchronize();
            let has_restored = matches!(calls[0], HostCall::SetData { .. });
            assert_eq!(has_restored, is_restored, "{calls:?}");
            let copies = &calls[usize::from(is_restored)..];
            assert_eq!(
                loads_and_copies(copies),
                (vec![], layers.collect::<Vec<_>>())
            );
            assert!(!fx.texture.is_evicted_placeholder());
            if is_restored {
                assert_eq!(fx.host_content(0, 0), rendered);
                for layer in 1..4 {
                    assert_eq!(fx.host_content(layer, 0), fx.guest_content(layer, 0));
                }
            }
        }
    }

    #[test]
    fn copies_from_a_bound_texture_repeat_only_after_it_may_have_been_written() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let alias = fx.linked_alias(0..1);
        render_layer(&alias, 0, 2);
        alias.signal_modifying(true);
        for expected in [1, 0, 0, 0] {
            assert_eq!(fx.synchronize().len(), expected);
            assert!(fx.texture.has_deferred_copies());
        }

        // The guest has to wait for its draws before it samples what they wrote.
        let rendered = render_layer(&alias, 0, 3);
        alias
            .context
            .note_guest_barrier(crate::gpu_context::GuestBarrier::WaitForIdle);
        for expected in [1, 0, 0] {
            assert_eq!(fx.synchronize().len(), expected);
            assert_eq!(fx.host_content(0, 0), rendered);
        }

        let rendered = render_layer(&alias, 0, 4);
        alias.signal_modified();
        for expected in [1, 0, 0] {
            assert_eq!(fx.synchronize().len(), expected);
            assert_eq!(fx.host_content(0, 0), rendered);
        }

        // Loading the other layers does not undo it.
        fx.write_slice(3, 0, 5);
        fx.synchronize();
        assert_eq!(fx.host_content(0, 0), rendered);
        assert_eq!(fx.host_content(3, 0), fx.guest_content(3, 0));

        let rendered = render_layer(&alias, 0, 6);
        alias.signal_modifying(false);
        assert_eq!(fx.synchronize().len(), 1);
        assert_eq!(fx.host_content(0, 0), rendered);
        assert!(!fx.texture.has_deferred_copies());
        assert_eq!(fx.synchronize(), []);
    }

    #[test]
    fn flushing_skips_only_slices_that_the_guest_wrote_to() {
        for evicts in [false, true] {
            let fx = SliceFixture::new(make_layers_info()).loaded();
            let rendered = render_layer(&fx.texture, 0, 2);
            render_layer(&fx.texture, 1, 3);
            fx.texture.signal_modified();
            fx.write_slice(1, 0, 4);
            let written = fx.guest_content(1, 0);

            if evicts {
                assert!(fx.texture.evict_to_placeholder(false) > 0);
            } else {
                fx.texture.flush_if_modified();
            }
            assert!(!fx.texture.is_gpu_modified());
            assert_eq!(fx.guest_content(0, 0), rendered);
            assert_eq!(fx.guest_content(1, 0), written);

            // Either way, what the guest wrote is loaded afterwards.
            fx.synchronize();
            assert_eq!(fx.host_content(0, 0), rendered);
            assert_eq!(fx.host_content(1, 0), written);
        }
    }

    #[test]
    fn cache_removal_keeps_layers_next_to_the_ones_that_the_guest_wrote_to() {
        type Cache = crate::image::auto_delete_cache::AutoDeleteCache<RecordingRenderer>;
        let removals: [fn(&mut Cache, &Arc<Texture<RecordingRenderer>>); 3] = [
            |cache, texture| {
                cache.remove(texture, true);
            },
            |cache, texture| {
                cache.evict_family(texture);
            },
            |cache, _| {
                cache.remove_least_used_texture();
            },
        ];
        for remove in removals {
            let fx = SliceFixture::new(make_layers_info()).loaded();
            let mut cache = Cache::new();
            cache.add(&fx.texture);
            let rendered = render_layer(&fx.texture, 0, 2);
            render_layer(&fx.texture, 1, 3);
            fx.texture.signal_modified();
            fx.write_slice(1, 0, 4);
            let written = fx.guest_content(1, 0);

            remove(&mut cache, &fx.texture);
            assert!(cache.is_empty());
            assert_eq!(fx.guest_content(0, 0), rendered);
            assert_eq!(fx.guest_content(1, 0), written);
        }
    }

    #[test]
    fn flushing_skips_memory_that_newer_textures_own() {
        for evicts in [false, true] {
            let fx = SliceFixture::new(make_layers_info()).loaded();
            let range = fx.texture.range();
            let size = range.total_size();
            let rendered: Vec<_> = (0..4)
                .map(|layer| render_layer(&fx.texture, layer, 2 + layer as u8))
                .collect();
            fx.texture.signal_modified();

            // The second half of it, and then half a layer before that.
            let before = fx.guest_bytes();
            let half = MultiRange::single(range.base_address() + size / 2, size / 2);
            assert!(!fx.texture.note_overwritten(&half));
            let eighth = MultiRange::single(range.base_address() + size / 8 * 3, size / 8);
            assert!(!fx.texture.note_overwritten(&eighth));
            assert!(fx.texture.is_gpu_modified());

            if evicts {
                assert!(fx.texture.evict_to_placeholder(false) > 0);
            } else {
                fx.texture.flush_if_modified();
            }
            let after = fx.guest_bytes();
            let kept = (size / 8 * 3) as usize;
            assert!(after[..kept] != before[..kept]);
            assert!(after[kept..] == before[kept..]);
            assert_eq!(fx.guest_content(0, 0), rendered[0]);
        }
    }

    #[test]
    fn rendering_again_takes_back_memory_from_other_textures() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let range = fx.texture.range();
        fx.texture.signal_modified();
        assert!(fx.texture.note_overwritten(&range));
        assert!(!fx.texture.overwritten_ranges().is_empty());

        let rendered = render_layer(&fx.texture, 0, 2);
        fx.texture.signal_modified();
        assert!(fx.texture.overwritten_ranges().is_empty());
        fx.texture.flush_if_modified();
        assert_eq!(fx.guest_content(0, 0), rendered);
    }

    #[test]
    fn address_ranges_merge_and_cover() {
        let mut ranges = AddressRanges::default();
        for (start, end) in [(10, 20), (40, 50), (20, 25), (60, 70), (22, 23)] {
            ranges.add(start, end);
        }
        assert_eq!(ranges.0, [(10, 25), (40, 50), (60, 70)]);
        assert_eq!(ranges.total_size(), 35);
        let mut gaps = Vec::new();
        ranges.for_each_outside(5, 65, |start, end| gaps.push((start, end)));
        assert_eq!(gaps, [(5, 10), (25, 40), (50, 60)]);

        assert!(ranges.cover(&MultiRange::single(12, 13)));
        assert!(!ranges.cover(&MultiRange::single(12, 14)));
        assert!(!ranges.cover(&MultiRange::single(25, 5)));
        assert!(!ranges.cover(&MultiRange::single(70, 1)));

        ranges.add_overlap(&MultiRange::single(20, 30), &MultiRange::single(0, 100));
        assert_eq!(ranges.0, [(10, 50), (60, 70)]);
        ranges.add(0, 100);
        assert_eq!(ranges.0, [(0, 100)]);
    }

    #[test]
    fn flushing_keeps_guest_memory_that_is_not_part_of_the_texture() {
        // Aligned to GOBs, except for the last level.
        let with_small_level = TextureInfo {
            levels: 6,
            gob_blocks_in_y: 4,
            ..make_info(256, 256, Target::Texture2D)
        };
        for info in [
            make_info(64, 60, Target::Texture2D),
            make_info(60, 64, Target::Texture2D),
            with_small_level,
            make_mip_info(Target::Texture2DArray, 2, 4),
        ] {
            let fx = SliceFixture::new(info).loaded();
            assert!(has_guest_padding(&info, &fx.texture.size_info));
            let before = fx.guest_bytes();
            fx.texture.signal_modified();
            fx.texture.flush_if_modified();
            assert!(fx.guest_bytes() == before, "{info:?}");
        }

        let info = make_info(64, 64, Target::Texture2D);
        assert!(!has_guest_padding(&info, &info.calculate_size_info(0)));
        let info = make_layers_info();
        assert!(!has_guest_padding(&info, &info.calculate_size_info(0)));
    }

    #[test]
    fn direct_binds_of_views_keep_their_storage_reachable() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let info = fx.texture.info();
        let view = fx
            .texture
            .create_view(info, info.calculate_size_info(0), fx.texture.range(), 0, 0)
            .expect("create view");
        fx.texture.touch_used_frame(3);
        view.touch_used_frame(3);

        view.touch_direct_bind_frame(7);
        for tex in [&fx.texture, &view] {
            assert_eq!(tex.last_reachable_frame(), 7);
            // Whether it was used otherwise matters as well.
            assert_eq!(tex.last_used_frame(), 3);
        }
        fx.texture.touch_used_frame(9);
        assert_eq!(fx.texture.last_reachable_frame(), 9);
    }

    #[test]
    fn copies_invalidate_what_is_known_of_the_destination() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        let alias = fx.linked_alias(0..1);
        let info = fx.texture.info();
        let view = fx
            .texture
            .create_view(info, info.calculate_size_info(0), fx.texture.range(), 0, 0)
            .expect("create view");

        for dst in [&fx.texture, &view] {
            let guest_data = fx.guest_bytes();
            fx.texture
                .set_current_data(&mut fx.texture.state.write(), Some(guest_data));
            fx.texture
                .sysram_contents_discarded
                .store(true, Ordering::Release);
            assert!(alias.copy_slice_to(dst, 0, 0, 0, 0));
            assert!(!fx.texture.has_current_data.load(Ordering::Acquire));
            assert!(fx.texture.state.read().current_data.is_none());
            assert!(!fx.texture.sysram_contents_discarded.load(Ordering::Acquire));
        }
    }

    #[test]
    fn storing_to_an_image_clears_superseded_each_time() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        for _ in 0..3 {
            fx.texture.mark_superseded();
            fx.texture.signal_modified_storage_image();
            assert!(!fx.texture.is_marked_superseded());
        }
    }

    #[test]
    fn moving_back_to_vram_is_not_attempted_without_headroom_or_right_after_failing() {
        let capabilities = Capabilities {
            supports_system_memory_textures: true,
            ..SliceFixture::capabilities(true)
        };
        let info = make_info(1024, 1024, Target::Texture2D);
        let fx = SliceFixture::with_host_format(info, &capabilities, false, (1, 1, 4)).loaded();
        let ctx = &fx.texture.context;
        let renderer = ctx.renderer();
        assert!(fx.texture.demote_to_system_memory(false, false) > 0);
        assert!(fx.texture.is_in_system_memory());
        let bind_often = || (0..5).any(|_| fx.texture.ensure_vram_resident(false));

        // It is 4 MiB.
        *renderer.vram_mib.lock() = (997, 1000);
        let created = fx.textures_created();
        for _ in 0..3 {
            assert!(!bind_often());
            ctx.advance_frame();
        }
        assert_eq!(fx.textures_created(), created, "no allocation");

        // There seems to be room, but too fragmented.
        *renderer.vram_mib.lock() = (900, 1000);
        renderer.is_vram_exhausted.store(true, Ordering::Relaxed);
        for _ in 0..PROMOTE_RETRY_FRAMES {
            assert!(!bind_often());
            ctx.advance_frame();
        }
        assert_eq!(fx.textures_created(), created + 1);
        assert!(!bind_often());
        assert_eq!(fx.textures_created(), created + 2, "tried again");

        renderer.is_vram_exhausted.store(false, Ordering::Relaxed);
        for _ in 0..PROMOTE_RETRY_FRAMES {
            assert!(!bind_often());
            ctx.advance_frame();
        }
        assert!(bind_often());
        assert!(!fx.texture.is_in_system_memory());
        assert_eq!(fx.host_content(0, 0), fx.guest_content(0, 0));
    }

    #[test]
    fn placeholders_are_replaced_without_headroom() {
        let fx = SliceFixture::new(make_layers_info()).loaded();
        *fx.texture.context.renderer().vram_mib.lock() = (1000, 1000);
        assert!(fx.texture.evict_to_placeholder(false) > 0);
        assert!(fx.texture.ensure_vram_resident(false));
        assert_eq!(fx.host_content(2, 0), fx.guest_content(2, 0));
    }

    /// Loads the texture, then changes single slices of it.
    fn assert_slices_match_full_conversion(fx: &SliceFixture, layer: i32) {
        let last_level = fx.texture.info().levels - 1;
        fx.assert_synchronizes_full();
        assert_eq!(fx.synchronize(), []);

        for (level, seed) in [(1, 2), (0, 3)] {
            fx.write_slice(layer, level, seed);
            assert_eq!(fx.synchronize_slices(), [(layer, level)]);
            assert_eq!(fx.synchronize(), []);
        }

        // The last levels share a page, but not with the first ones.
        let tail = fx.guest_slice(layer, last_level);
        let texels = make_texels(tail.end - tail.start, 4);
        fx.pm.write_tracked_resource(tail.start, &texels);
        let slices = fx.synchronize_slices();
        assert!(slices.contains(&(layer, last_level)), "{slices:?}");
        assert!(!slices.contains(&(layer, 0)), "{slices:?}");
        assert!(slices.is_sorted(), "{slices:?}");
    }

    #[test]
    fn single_slices_are_loaded_like_by_a_full_conversion() {
        let bc = SliceFixture::capabilities(true);
        let no_bc = SliceFixture::capabilities(false);
        let r8 = FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1);
        let bc1 = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let bc7 = FormatInfo::new(Format::Bc7Unorm, 4, 4, 16, 4);
        let astc = FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4);
        let formats = [
            (RGBA8, &bc, false, (1, 1, 4)),
            (r8, &bc, false, (1, 1, 1)),
            (bc1, &bc, false, (4, 4, 8)),
            (bc1, &no_bc, false, (1, 1, 4)),
            (bc7, &bc, false, (4, 4, 16)),
            (bc7, &no_bc, false, (1, 1, 4)),
            (astc, &bc, false, (1, 1, 4)),
            (astc, &bc, true, (4, 4, 16)),
        ];
        for (format_info, capabilities, recompress_astc, host_block) in formats {
            for (target, depth_or_layers, layer) in [
                (Target::Texture2D, 1, 0),
                (Target::Texture2DArray, 3, 2),
                (Target::Cubemap, 1, 2),
            ] {
                eprintln!("{:?} as {host_block:?}, {target:?}", format_info.format);
                // Slices of smaller textures are not tracked on their own.
                let size = if format_info == bc1 { 506 } else { 250 };
                let info = TextureInfo {
                    width: size,
                    height: size,
                    format_info,
                    ..make_mip_info(target, depth_or_layers, 8)
                };
                let fx =
                    SliceFixture::with_host_format(info, capabilities, recompress_astc, host_block);
                assert_slices_match_full_conversion(&fx, layer);
            }
        }
    }

    #[test]
    fn single_slices_are_loaded_from_all_block_layouts() {
        let base = make_mip_info(Target::Texture2DArray, 3, 8);
        for gob_blocks_in_y in [1, 2, 16] {
            for gob_blocks_in_tile_x in [1, 4] {
                for ampere_gob in [false, true] {
                    let fx = SliceFixture::new(TextureInfo {
                        gob_blocks_in_y,
                        gob_blocks_in_tile_x,
                        ampere_gob,
                        ..base
                    });
                    assert_slices_match_full_conversion(&fx, 2);
                }
            }
        }
    }

    #[test]
    fn gpu_modified_slices_are_kept_when_loading_others() {
        for is_loaded in [true, false] {
            let mut fx = SliceFixture::new(make_mip_info(Target::Texture2DArray, 3, 2));
            if is_loaded {
                fx = fx.loaded();
            }
            fx.texture
                .with_group(|g| g.signal_modified_range(0, 0, 1, 2))
                .unwrap();
            fx.write_slice(2, 0, 2);

            let expected: &[_] = if is_loaded {
                &[(2, 0)]
            } else {
                // The others were never loaded either.
                &[(1, 0), (1, 1), (2, 0), (2, 1)]
            };
            assert_eq!(fx.synchronize_slices(), expected);
            assert!(fx.texture.has_data());
            assert!(fx.texture.is_gpu_modified());
            assert_eq!(fx.synchronize(), []);
        }
    }

    #[test]
    fn single_slices_of_scaled_textures_are_blitted_on_their_own() {
        let fx = SliceFixture::new(make_mip_info(Target::Texture2DArray, 3, 2)).loaded();
        fx.texture.set_scale(2.0);
        assert_eq!(fx.texture.scale_factor(), 2.0);
        let host = fx.host_id();
        // The next texture to be created.
        let staging = host + 1;
        fx.calls.lock().clear();

        for (layer, level, size) in [(1, 0, 250), (2, 1, 125)] {
            fx.write_slice(layer, level, 2);
            let data = fx.convert_all()[fx.converted_slice(layer, level)].to_vec();
            let slice = |texture| HostSlice {
                texture,
                layer,
                level,
            };
            let expected = [
                HostCall::SetSlice {
                    slice: slice(staging),
                    data,
                },
                HostCall::Blit {
                    src: slice(staging),
                    src_size: (size, size),
                    dst: slice(host),
                    dst_size: (size * 2, size * 2),
                },
            ];
            assert_eq!(fx.synchronize(), expected, "layer {layer}, level {level}");
        }
    }

    #[test]
    fn scaled_textures_that_cannot_be_blitted_are_loaded_at_once() {
        let mut info = make_mip_info(Target::Texture2DArray, 3, 2);
        info.format_info = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
        let fx = SliceFixture::new(info).loaded();
        fx.texture.set_scale(2.0);
        let staging = fx.host_id() + 1;
        fx.calls.lock().clear();

        fx.write_slice(1, 0, 2);
        let data = fx.convert_all();
        let texture = staging;
        assert_eq!(fx.synchronize(), [HostCall::SetData { texture, data }]);
    }

    #[test]
    fn depth_slices_are_only_loaded_on_their_own_without_shared_gob_blocks() {
        let with = |depth_or_layers, levels, gob_blocks_in_z| TextureInfo {
            depth_or_layers,
            levels,
            gob_blocks_in_y: 4,
            gob_blocks_in_z,
            ..make_info(126, 126, Target::Texture3D)
        };

        // Enough slices for each to be tracked.
        let fx = SliceFixture::new(with(16, 2, 1));
        fx.assert_synchronizes_full();
        for (z, level) in [(5, 1), (11, 0)] {
            fx.write_slice(z, level, 2);
            assert_eq!(fx.synchronize_slices(), [(z, level)]);
        }

        // Only levels are, down to one with half as many slices.
        let fx = SliceFixture::new(with(4, 2, 1)).loaded();
        fx.write_slice(1, 1, 2);
        assert_eq!(fx.synchronize_slices(), [(0, 1), (1, 1)]);
        fx.write_slice(1, 0, 3);
        assert_eq!(fx.synchronize_slices(), [(0, 0), (1, 0), (2, 0), (3, 0)]);

        for is_planning in [true, false] {
            let fx = SliceFixture::new(with(16, 2, 4)).loaded();
            // Slices 4 to 7.
            fx.write_slice(1, 0, 2);
            if is_planning {
                assert!(matches!(fx.plan(), TextureSyncPlan::Partial { .. }));
            } else {
                fx.assert_synchronizes_full();
            }
        }
    }

    #[test]
    fn slices_of_handles_are_listed_once_and_within_the_texture() {
        let info = TextureInfo {
            depth_or_layers: 4,
            levels: 2,
            gob_blocks_in_y: 4,
            ..make_info(126, 126, Target::Texture3D)
        };
        let texture = SliceFixture::new(info).texture;
        let size = texture.range().total_size();
        let all = DirtyTextureHandle {
            base_layer: 0,
            base_level: 0,
            levels: 2,
            layers: 4,
            offset: 0,
            size,
        };
        let slices_within = |handles: &[_], total_size| {
            let slices = texture.guest_slices_of(&info, handles, total_size)?;
            Some(slices.iter().map(|s| (s.layer, s.level)).collect())
        };
        // The second level only has half as many.
        let expected = vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0)];
        assert_eq!(slices_within(&[all, all], size), Some(expected));
        assert_eq!(slices_within(&[all], size - 1), None);
        assert_eq!(slices_within(&[], size), None);
    }

    #[test]
    fn first_load_initializes_layers_that_are_not_mapped() {
        let info = make_mip_info(Target::Texture2DArray, 3, 1);
        let size = info.calculate_size_info(0).total_size_u64;
        let layer_size = info.calculate_size_info(0).layer_level_offset_u64(1, 0);
        let range = || {
            MultiRange::new(vec![
                MemoryRange::new(0x1000, 2 * layer_size),
                MemoryRange::new(PTE_UNMAPPED, size - 2 * layer_size),
            ])
        };
        let capabilities = SliceFixture::capabilities(true);
        let create = || SliceFixture::with_range(info, range(), &capabilities, false, (1, 1, 4));
        let TextureSyncPlan::Partial {
            handles,
            any_gpu_modified,
        } = create().plan()
        else {
            panic!("the last layer cannot be dirty");
        };
        assert_eq!((handles.len(), any_gpu_modified), (2, false));

        let fx = create();
        let [HostCall::SetData { data, .. }] = &fx.synchronize()[..] else {
            panic!("not all layers were loaded");
        };
        let slice_size = 250 * 250 * 4;
        assert_eq!(data.len(), 3 * slice_size);
        assert!(data[2 * slice_size..].iter().all(|&byte| byte == 0));
        assert!(
            data[slice_size..2 * slice_size]
                .iter()
                .any(|&byte| byte != 0)
        );

        // Not again after that.
        fx.write_slice(1, 0, 2);
        let calls = fx.synchronize();
        let [HostCall::SetSlice { slice, .. }] = &calls[..] else {
            panic!("not a single slice");
        };
        assert_eq!((slice.layer, slice.level), (1, 0));
    }

    #[test]
    fn loading_single_slices_forgets_the_data_to_compare_to() {
        let fx = SliceFixture::new(make_mip_info(Target::Texture2DArray, 3, 1));
        let size = fx.texture.range().total_size();
        let write_all = |seed| {
            let texels = make_texels(size, seed);
            fx.pm.write_tracked_resource(0x1000, &texels);
        };
        for seed in 0..BYTE_COMPARISON_SWITCH_THRESHOLD {
            write_all(seed as u8);
            fx.assert_synchronizes_full();
        }
        let last_seed = BYTE_COMPARISON_SWITCH_THRESHOLD as u8 - 1;
        let is_compared = fx.texture.compared_data() == Some(make_texels(size, last_seed));
        assert!(is_compared);

        fx.write_slice(1, 0, 100);
        assert_eq!(fx.synchronize_slices(), [(1, 0)]);
        assert!(fx.texture.compared_data().is_none());

        // The host texture does not have this anymore.
        write_all(last_seed);
        fx.assert_synchronizes_full();
    }

    #[test]
    fn bucket_inv_gen_isolates_invalidations_across_buckets() {
        use super::{
            INV_BUCKETS, bucket_inv_gen, bump_global_texture_invalidate_gen,
            bump_texture_invalidate_gen_for_bucket, global_texture_invalidate_gen,
        };

        let g0 = global_texture_invalidate_gen();
        let b3_before = bucket_inv_gen(3);
        let b4_before = bucket_inv_gen(4);
        let b67_before = bucket_inv_gen(3 + INV_BUCKETS as u16);
        assert_eq!(b3_before, b67_before, "buckets fold modulo INV_BUCKETS");

        bump_texture_invalidate_gen_for_bucket(3);
        assert_eq!(global_texture_invalidate_gen(), g0 + 1);
        assert_eq!(bucket_inv_gen(3), b3_before + 1);
        assert_eq!(bucket_inv_gen(4), b4_before, "unrelated bucket stays clean");

        // Global invalidation bumps every bucket.
        bump_global_texture_invalidate_gen();
        assert_eq!(global_texture_invalidate_gen(), g0 + 2);
        assert_eq!(bucket_inv_gen(3), b3_before + 2);
        assert_eq!(bucket_inv_gen(4), b4_before + 1);
    }

    #[test]
    fn dirty_bucket_isolates_across_2048_buckets() {
        use super::{DIRTY_BUCKETS, bucket_dirty_gen, bump_texture_dirty_gens, dirty_bucket};

        assert_eq!(DIRTY_BUCKETS, 2048);
        let flags = Arc::new(AtomicU8::new(0));
        assert!(usize::from(dirty_bucket(&flags)) < DIRTY_BUCKETS);

        let b19_before = bucket_dirty_gen(19);
        let b531_before = bucket_dirty_gen(19 + 512);
        let b1043_before = bucket_dirty_gen(19 + 1024);
        let b_last_before = bucket_dirty_gen(DIRTY_BUCKETS - 1);

        bump_texture_dirty_gens(19, false);
        assert!(bucket_dirty_gen(19) > b19_before);
        assert_eq!(
            bucket_dirty_gen(19 + 512),
            b531_before,
            "bucket 531 must stay isolated from bucket 19 in 2048-bucket table"
        );
        assert_eq!(
            bucket_dirty_gen(19 + 1024),
            b1043_before,
            "bucket 1043 must stay isolated from bucket 19 in 2048-bucket table"
        );
        assert_eq!(
            bucket_dirty_gen(DIRTY_BUCKETS - 1),
            b_last_before,
            "high bucket 2047 must stay isolated from bucket 19"
        );

        bump_texture_dirty_gens((DIRTY_BUCKETS - 1) as u16, false);
        assert!(bucket_dirty_gen(DIRTY_BUCKETS - 1) > b_last_before);
    }

    #[test]
    fn tex_bucket_rings_isolate_buckets_and_fall_back_on_overflow_or_global_bump() {
        use super::{
            TEX_BUCKET_RING_LEN, bump_global_texture_cpu_dirty_gen,
            bump_global_texture_invalidate_gen, bump_texture_dirty_gens,
            bump_texture_invalidate_gen_for_bucket, global_texture_cpu_dirty_gen,
            global_texture_invalidate_gen, tex_cpu_dirty_bucket_bloom_since,
            tex_inv_bucket_bloom_since,
        };

        // 1) Invalidation ring (thread-local in `#[cfg(test)]`): exact bucket
        //    bloom within 64 entries, `None` on global bump and >64 overflow.
        let inv0 = global_texture_invalidate_gen();
        assert_eq!(tex_inv_bucket_bloom_since(inv0, inv0), Some(0));
        bump_texture_invalidate_gen_for_bucket(5);
        bump_texture_invalidate_gen_for_bucket(64 + 19);
        let inv2 = global_texture_invalidate_gen();
        assert_eq!(inv2, inv0 + 2);
        assert_eq!(
            tex_inv_bucket_bloom_since(inv0, inv2),
            Some((1u64 << 5) | (1u64 << 19))
        );

        // Global invalidation forces `None` fallback.
        bump_global_texture_invalidate_gen();
        let inv_glob = global_texture_invalidate_gen();
        assert_eq!(tex_inv_bucket_bloom_since(inv2, inv_glob), None);

        // Ring overflow (> 64 bumps) forces `None` fallback.
        for i in 0..=TEX_BUCKET_RING_LEN {
            bump_texture_invalidate_gen_for_bucket((i as u16) & 63);
        }
        let inv_ovf = global_texture_invalidate_gen();
        assert_eq!(tex_inv_bucket_bloom_since(inv_glob, inv_ovf), None);

        // 2) CPU-dirty ring (process-wide static, retry loop tolerates parallel tests).
        let mut verified_cpu_ring = false;
        for _ in 0..256 {
            let d0 = global_texture_cpu_dirty_gen();
            bump_texture_dirty_gens(7, false);
            bump_texture_dirty_gens(128 + 31, false);
            let d2 = global_texture_cpu_dirty_gen();
            if d2 != d0 + 2 {
                continue;
            }
            if let Some(bloom) = tex_cpu_dirty_bucket_bloom_since(d0, d2) {
                assert_eq!(bloom, (1u64 << 7) | (1u64 << 31));
                verified_cpu_ring = true;
                break;
            }
        }
        assert!(
            verified_cpu_ring,
            "CPU dirty ring must return exact bucket bloom"
        );

        // Global CPU-dirty bump (`bump_global_texture_cpu_dirty_gen`) forces `None`.
        let d_pre_glob = global_texture_cpu_dirty_gen();
        bump_global_texture_cpu_dirty_gen();
        let d_post_glob = global_texture_cpu_dirty_gen();
        assert_eq!(
            tex_cpu_dirty_bucket_bloom_since(d_pre_glob, d_post_glob),
            None
        );

        // Ring overflow (> 64 bumps) forces `None`.
        let d_pre_ovf = global_texture_cpu_dirty_gen();
        for i in 0..=TEX_BUCKET_RING_LEN {
            bump_texture_dirty_gens((i as u16) & 63, false);
        }
        let d_post_ovf = global_texture_cpu_dirty_gen();
        assert_eq!(
            tex_cpu_dirty_bucket_bloom_since(d_pre_ovf, d_post_ovf),
            None
        );
    }

    #[test]
    fn sysram_contents_discarded_skips_pcie_copy_on_promote_to_vram() {
        use crate::gpu_context::tests::MockRenderer;
        use ryujinx_graphics_gal::Texture as GalTexture;

        struct SysramTestRenderer {
            inner: MockRenderer,
        }

        impl ryujinx_graphics_gal::BackendRenderer for SysramTestRenderer {
            type Pipeline = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Pipeline;
            type Window = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Window;
            type Texture = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Texture;
            type Program = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Program;
            type Sampler = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Sampler;
            type CounterEvent =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::CounterEvent;
            type ImageArray = <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::ImageArray;
            type TextureArray =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::TextureArray;
            type InterruptAction =
                <MockRenderer as ryujinx_graphics_gal::BackendRenderer>::InterruptAction;

            fn prefer_threading(&self) -> bool {
                self.inner.prefer_threading()
            }
            fn pipeline(&self) -> &Self::Pipeline {
                self.inner.pipeline()
            }
            fn window(&self) -> &Self::Window {
                self.inner.window()
            }
            fn program_count(&self) -> u32 {
                self.inner.program_count()
            }
            fn initialize(&mut self, log_level: ryujinx_graphics_gal::GraphicsDebugLevel) {
                self.inner.initialize(log_level);
            }
            fn background_context_action(
                &self,
                action: Box<dyn FnOnce() + Send>,
                always_background: bool,
            ) {
                self.inner
                    .background_context_action(action, always_background);
            }
            fn create_buffer(
                &self,
                size: i32,
                access: ryujinx_graphics_gal::BufferAccess,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer(size, access)
            }
            fn create_buffer_from_host(
                &self,
                pointer: *const u8,
                size: i32,
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_from_host(pointer, size)
            }
            fn create_buffer_sparse(
                &self,
                storage_buffers: &[ryujinx_graphics_gal::BufferRange],
            ) -> ryujinx_graphics_gal::BufferHandle {
                self.inner.create_buffer_sparse(storage_buffers)
            }
            fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
                self.inner.create_image_array(size, is_buffer)
            }
            fn create_program(
                &self,
                shaders: &[ryujinx_graphics_gal::ShaderSource],
                info: ryujinx_graphics_gal::ShaderInfo,
            ) -> Self::Program {
                self.inner.create_program(shaders, info)
            }
            fn create_sampler(
                &self,
                info: ryujinx_graphics_gal::SamplerCreateInfo,
            ) -> Self::Sampler {
                self.inner.create_sampler(info)
            }
            fn create_texture(
                &self,
                info: ryujinx_graphics_gal::TextureCreateInfo,
            ) -> Self::Texture {
                self.inner.create_texture(info)
            }
            fn create_texture_with_caps(
                &self,
                info: ryujinx_graphics_gal::TextureCreateInfo,
                is_sampled: bool,
                caps: ryujinx_graphics_gal::TextureHostCaps,
            ) -> Self::Texture {
                self.inner.create_texture_with_caps(info, is_sampled, caps)
            }
            fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
                self.inner.create_texture_array(size, is_buffer)
            }
            fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
                self.inner.prepare_host_mapping(address, size)
            }
            fn create_sync(&self, id: u64, strict: bool) {
                self.inner.create_sync(id, strict);
            }
            fn delete_buffer(&self, buffer: ryujinx_graphics_gal::BufferHandle) {
                self.inner.delete_buffer(buffer);
            }
            fn get_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                size: i32,
            ) -> Vec<u8> {
                self.inner.get_buffer_data(buffer, offset, size)
            }
            fn get_capabilities(&self) -> ryujinx_graphics_gal::Capabilities {
                ryujinx_graphics_gal::Capabilities {
                    supports_system_memory_textures: true,
                    ..self.inner.get_capabilities()
                }
            }
            fn get_current_sync(&self) -> u64 {
                self.inner.get_current_sync()
            }
            fn get_hardware_info(&self) -> ryujinx_graphics_gal::HardwareInfo {
                self.inner.get_hardware_info()
            }
            fn load_program_binary(
                &self,
                program_binary: &[u8],
                has_fragment_shader: bool,
                info: ryujinx_graphics_gal::ShaderInfo,
            ) -> Self::Program {
                self.inner
                    .load_program_binary(program_binary, has_fragment_shader, info)
            }
            fn set_buffer_data(
                &self,
                buffer: ryujinx_graphics_gal::BufferHandle,
                offset: i32,
                data: &[u8],
            ) {
                self.inner.set_buffer_data(buffer, offset, data);
            }
            fn update_counters(&self) {
                self.inner.update_counters();
            }
            fn pre_frame(&self) {
                self.inner.pre_frame();
            }
            fn report_counter(
                &self,
                counter_type: ryujinx_graphics_gal::CounterType,
                divisor: f32,
                host_reserved: bool,
            ) -> Self::CounterEvent {
                self.inner
                    .report_counter(counter_type, divisor, host_reserved)
            }
            fn reset_counter(&self, counter_type: ryujinx_graphics_gal::CounterType) {
                self.inner.reset_counter(counter_type);
            }
            fn wait_sync(&self, id: u64) {
                self.inner.wait_sync(id);
            }
            fn set_interrupt_action(&self, action: Box<Self::InterruptAction>) {
                self.inner.set_interrupt_action(action);
            }
            fn screenshot(&self) -> Option<ryujinx_graphics_gal::ScreenCaptureImageInfo> {
                self.inner.screenshot()
            }
        }

        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            SysramTestRenderer {
                inner: MockRenderer::new(),
            },
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut tex_info = make_info(256, 256, Target::Texture2D);
        tex_info.gpu_address = 0x1000;
        tex_info.format_info = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            tex_info,
            SizeInfo::new_linear(256 * 256 * 8),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        tex.set_scale(2.0);
        tex.with_host_texture(|h| h.unwrap().set_data(vec![0xAA; 64]));

        // 1. Demote with `discard_contents = true, downscale_to_1x = false`:
        //    - Skips GPU copy on demotion (sysram payload stays empty).
        //    - Sets `sysram_contents_discarded = true`.
        //    - Preserves `scale_factor == 2.0` and `scale_mode == Scaled`.
        let freed = tex.demote_to_system_memory(true, false);
        assert!(freed > 0);
        assert!(tex.is_in_system_memory());
        assert!(tex.sysram_contents_discarded.load(Ordering::Acquire));
        assert_eq!(tex.scale_factor(), 2.0);
        assert_eq!(tex.scale_mode(), TextureScaleMode::Scaled);
        tex.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), Vec::<u8>::new()));

        // Even if the sysram backing had bytes, promoting with `discard = false`
        // skips the PCIe `old_host.copy_to(&new_host)` because
        // `sysram_contents_discarded` is set, and clears the flag upon returning
        // to VRAM.
        tex.with_host_texture(|h| h.unwrap().set_data(vec![0xBB; 32]));
        assert!(tex.ensure_vram_resident(false));
        assert!(!tex.is_in_system_memory());
        assert!(!tex.sysram_contents_discarded.load(Ordering::Acquire));
        tex.with_host_texture(|h| {
            assert_eq!(
                h.unwrap().get_data(),
                Vec::<u8>::new(),
                "promote_to_vram_slow must skip PCIe copy when sysram_contents_discarded was set"
            );
        });

        // 2. Demote with `discard_contents = false`: copies to sysram AND copies
        //    back to VRAM on `ensure_vram_resident(false)`.
        let payload = vec![0x5A_u8; 48];
        tex.with_host_texture(|h| h.unwrap().set_data(payload.clone()));
        assert!(tex.demote_to_system_memory(false, false) > 0);
        assert!(!tex.sysram_contents_discarded.load(Ordering::Acquire));
        tex.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), payload));
        assert!(tex.ensure_vram_resident(false));
        tex.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), payload));

        // 3. Discard demotion clears GPU-modified tracking so a later removal
        //    cannot read back uninitialized sysram pixels into guest RAM, and
        //    uploading fresh data (`set_data_linear`) while demoted invalidates
        //    `sysram_contents_discarded` so VRAM promotion preserves it.
        tex.gpu_modified_fast.store(true, Ordering::Release);
        assert!(tex.demote_to_system_memory(true, true) > 0);
        assert!(tex.is_in_system_memory());
        assert!(tex.sysram_contents_discarded.load(Ordering::Acquire));
        assert!(
            !tex.gpu_modified_fast.load(Ordering::Acquire),
            "discard demotion must retire GPU-modified tracking"
        );
        let fresh = vec![0x3C_u8; 64];
        assert!(tex.set_data_linear(fresh.clone()));
        assert!(
            !tex.sysram_contents_discarded.load(Ordering::Acquire),
            "fresh upload to demoted texture must clear sysram_contents_discarded"
        );
        assert!(tex.ensure_vram_resident(false));
        assert!(!tex.is_in_system_memory());
        tex.with_host_texture(|h| {
            assert_eq!(
                h.unwrap().get_data(),
                fresh,
                "promote_to_vram_slow must preserve data uploaded after discard demotion"
            );
        });
    }

    #[test]
    fn placeholders_are_counted_until_they_are_restored_or_dropped() {
        let count = || super::EVICTED_PLACEHOLDERS.load(Ordering::Acquire);
        let before = count();
        let fx = SliceFixture::new(make_layers_info()).loaded();
        assert_eq!(count(), before);

        assert!(fx.texture.evict_to_placeholder(false) > 0);
        assert_eq!(count(), before + 1);
        assert_eq!(fx.texture.evict_to_placeholder(false), 0);
        assert_eq!(count(), before + 1);
        assert!(fx.texture.restore_placeholder());
        assert_eq!(count(), before);

        assert!(fx.texture.evict_to_placeholder(false) > 0);
        assert!(super::has_evicted_placeholders());
        drop(fx);
        assert_eq!(count(), before);
    }

    #[test]
    fn evict_to_placeholder_frees_vram_with_zero_ram_and_restores_cleanly() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));

        // 1. Discard placeholder eviction (`discard_contents = true`) on a 2.0x scaled RT
        //    with a live child view: drops `vram_accounting_size()` to 0, keeps 0 host RAM,
        //    propagates `1x1` placeholder to storage + child view, ignores speculative
        //    `signal_modified_bindless()`, and restores full-res via `ensure_vram_resident`.
        let mut rt_info = make_info(64, 64, Target::Texture2D);
        rt_info.gpu_address = 0x1000;
        rt_info.is_linear = true;
        rt_info.stride = 64 * 4;
        rt_info.format_info = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let rt_bytes = 64 * 64 * 4;
        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x1000, rt_bytes as u64),
            TextureScaleMode::Eligible,
        );
        tex.create_default_host_texture();
        tex.initialize_group(false, false);
        tex.set_scale(2.0);
        tex.signal_modified();
        let view = tex
            .create_view(
                rt_info,
                SizeInfo::new_linear(rt_bytes),
                MultiRange::single(0x1000, rt_bytes as u64),
                0,
                0,
            )
            .expect("create child view");
        let full_vram = tex.vram_accounting_size();
        assert_eq!(full_vram, (rt_bytes as u64) * 4);

        let freed = tex.evict_to_placeholder(true);
        assert_eq!(freed, full_vram);
        assert!(tex.is_evicted_placeholder());
        assert!(view.is_evicted_placeholder());
        assert!(!tex.is_in_system_memory());
        assert!(!tex.is_disposed());
        assert_eq!(tex.vram_accounting_size(), 0);
        assert!(!tex.is_gpu_modified());
        assert_eq!(tex.scale_factor(), 2.0);
        assert_eq!(tex.scale_mode(), TextureScaleMode::Scaled);
        tex.with_host_texture(|h| {
            let h = h.unwrap();
            assert_eq!((h.width(), h.height()), (1, 1));
        });
        view.with_host_texture(|h| {
            let h = h.unwrap();
            assert_eq!((h.width(), h.height()), (1, 1));
        });

        // Speculative direct-bindless store sweep must NOT re-arm gpu_modified on placeholder.
        tex.signal_modified_bindless();
        assert!(!tex.is_gpu_modified());

        // Restoring via child view promotes parent storage & updates child view to full res.
        assert!(view.ensure_vram_resident(false));
        assert!(!tex.is_evicted_placeholder());
        assert!(!view.is_evicted_placeholder());
        assert_eq!(tex.vram_accounting_size(), full_vram);
        tex.with_host_texture(|h| {
            let h = h.unwrap();
            assert_eq!((h.width(), h.height()), (128, 128));
        });

        // 2. Non-discard placeholder eviction (`discard_contents = false`) on a 1x GPU-modified
        //    RT flushes pixels back to guest DRAM before stubbing and restores them on promote.
        let mut rt2_info = rt_info;
        rt2_info.gpu_address = 0x2_0000;
        let rt2 = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt2_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x2_0000, rt_bytes as u64),
            TextureScaleMode::Undesired,
        );
        rt2.create_default_host_texture();
        rt2.initialize_group(false, false);
        let sentinel = vec![0x7B_u8; rt_bytes as usize];
        rt2.with_host_texture(|h| h.unwrap().set_data(sentinel.clone()));
        rt2.signal_modified();

        let freed2 = rt2.evict_to_placeholder(false);
        assert_eq!(freed2, rt_bytes as u64);
        assert!(rt2.is_evicted_placeholder());
        assert_eq!(rt2.vram_accounting_size(), 0);
        // Guest DRAM now holds the flushed sentinel payload.
        assert_eq!(pm.get_span(0x2_0000, rt_bytes as usize, false), sentinel);

        // Promoting back restores full-res host texture and uploads the guest payload.
        assert!(rt2.ensure_vram_resident(false));
        assert!(!rt2.is_evicted_placeholder());
        assert_eq!(rt2.vram_accounting_size(), rt_bytes as u64);
        rt2.with_host_texture(|h| {
            let h = h.unwrap();
            assert_eq!((h.width(), h.height()), (64, 64));
            assert_eq!(h.get_data(), sentinel);
        });

        // 3. MSAA textures reject lossless `evict_to_placeholder(false)` (not restorable from
        //    guest RAM) while superseded `evict_to_placeholder(true)` succeeds cleanly.
        let mut msaa_info = rt_info;
        msaa_info.gpu_address = 0x4_0000;
        msaa_info.target = Target::Texture2DMultisample;
        msaa_info.samples_in_x = 2;
        msaa_info.samples_in_y = 2;
        let msaa = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            msaa_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x4_0000, rt_bytes as u64),
            TextureScaleMode::Undesired,
        );
        msaa.create_default_host_texture();
        msaa.initialize_group(false, false);
        assert_eq!(msaa.evict_to_placeholder(false), 0);
        assert!(!msaa.is_evicted_placeholder());
        assert!(msaa.evict_to_placeholder(true) > 0);
        assert!(msaa.is_evicted_placeholder());
    }

    #[test]
    fn promote_to_vram_stamps_current_frame_seq_and_clears_superseded() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));

        let mut rt_info = make_info(64, 64, Target::Texture2D);
        rt_info.gpu_address = 0x1000;
        rt_info.is_linear = true;
        rt_info.stride = 64 * 4;
        rt_info.format_info = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let rt_bytes = 64 * 64 * 4;
        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x1000, rt_bytes as u64),
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();
        tex.initialize_group(false, false);
        let view = tex
            .create_view(
                rt_info,
                SizeInfo::new_linear(rt_bytes),
                MultiRange::single(0x1000, rt_bytes as u64),
                0,
                0,
            )
            .expect("create child view");
        tex.touch_used_frame(1);
        view.touch_used_frame(1);

        tex.mark_superseded();
        assert!(tex.is_marked_superseded());
        assert!(tex.evict_to_placeholder(true) > 0);
        assert!(tex.is_evicted_placeholder());

        for _ in 0..25 {
            ctx.advance_frame();
        }
        ctx.advance_sequence();
        let cur_frame = ctx.frame_number();
        let cur_seq = ctx.sequence_number();
        assert!(cur_frame > 20);

        assert!(view.ensure_vram_resident(false));
        assert!(!tex.is_evicted_placeholder());
        assert!(!tex.is_marked_superseded());
        assert_eq!(tex.last_used_frame(), cur_frame);
        assert_eq!(tex.last_used_seq(), cur_seq);
        assert_eq!(view.last_used_frame(), cur_frame);
        assert_eq!(view.last_used_seq(), cur_seq);
    }

    #[test]
    fn wave_21_79a_deferred_copy_hint_tracks_enqueue_and_drain() {
        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));

        let mut rt_info = make_info(64, 64, Target::Texture2D);
        rt_info.gpu_address = 0x1000;
        rt_info.is_linear = true;
        rt_info.stride = 64 * 4;
        rt_info.format_info = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let rt_bytes = 64 * 64 * 4;

        let src = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x1000, rt_bytes as u64),
            TextureScaleMode::Undesired,
        );
        let dst = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt_info,
            SizeInfo::new_linear(rt_bytes),
            MultiRange::single(0x1000, rt_bytes as u64),
            TextureScaleMode::Undesired,
        );
        src.create_default_host_texture();
        src.initialize_group(false, false);
        dst.create_default_host_texture();
        dst.initialize_group(false, false);

        let _ = Texture::link_slice_copy_dependency(&src, 0, 0, &dst, 0, 0, false);
        assert!(!dst.has_deferred_copy_from_fast(src.uid(), 0, 0, 0, 0));

        // First notification populates `dst`'s deferred queue and lock-free hint.
        src.notify_copy_dependents(0, 0, 1, 1);
        assert!(dst.has_deferred_copy_from_fast(src.uid(), 0, 0, 0, 0));
        assert!(!dst.has_deferred_copy_from_fast(src.uid(), 1, 0, 1, 0));

        // Repeat notification takes the lock-free fast-exit and leaves the pending copy intact.
        src.notify_copy_dependents(0, 0, 1, 1);
        assert!(dst.has_deferred_copy_from_fast(src.uid(), 0, 0, 0, 0));
        assert!(dst.has_deferred_copies());

        // Consuming deferred copies via `synchronize_memory` clears the hint cleanly.
        dst.synchronize_memory();
        assert!(!dst.has_deferred_copies());
        assert!(!dst.has_deferred_copy_from_fast(src.uid(), 0, 0, 0, 0));
    }

    #[test]
    fn current_data_limits_accounting_demote_evict_and_idle_prune() {
        const MIB: usize = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;

        // <= 18 GiB hosts use compact 16/32 MiB per-texture and 128 MiB global caps.
        assert_eq!(
            super::current_data_limits_for_host_ram(12 * GIB),
            (16 * MIB, 32 * MIB, 128 * MIB as u64)
        );
        assert_eq!(
            super::current_data_limits_for_host_ram(16 * GIB),
            (16 * MIB, 32 * MIB, 128 * MIB as u64)
        );
        assert_eq!(
            super::current_data_limits_for_host_ram(18 * GIB),
            (16 * MIB, 32 * MIB, 128 * MIB as u64)
        );
        assert_eq!(
            super::current_data_limits_for_host_ram(24 * GIB),
            (64 * MIB, 128 * MIB, 512 * MIB as u64)
        );
        assert_eq!(
            super::current_data_limits_for_host_ram(0),
            (64 * MIB, 128 * MIB, 512 * MIB as u64)
        );

        let ctx = Arc::new(gpu_tests::make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));
        let mut tinfo = make_info(64, 64, Target::Texture2D);
        tinfo.gpu_address = 0x1000;
        tinfo.is_linear = true;
        tinfo.stride = 64 * 4;
        tinfo.format_info = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let bytes: usize = 64 * 64 * 4;

        let make_tex = |pa: u64| {
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tinfo,
                SizeInfo::new_linear(bytes as i32),
                MultiRange::single(pa, bytes as u64),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex
        };

        // 1) Idle prune fast-exits when clean, skips active textures, and frees idle ones.
        let tex_idle = make_tex(0x1000);
        assert_eq!(tex_idle.release_current_data_if_idle(500, 180), 0);
        tex_idle.touch_used_frame(10);
        {
            let mut st = tex_idle.state.write();
            tex_idle.set_current_data(&mut st, Some(vec![0xAA; bytes]));
        }
        assert!(tex_idle.has_current_data.load(Ordering::Acquire));
        assert!(super::current_data_total_bytes() >= bytes as u64);
        assert_eq!(tex_idle.release_current_data_if_idle(100, 180), 0);
        assert!(tex_idle.has_current_data.load(Ordering::Acquire));
        assert_eq!(tex_idle.release_current_data_if_idle(190, 180), bytes);
        assert!(!tex_idle.has_current_data.load(Ordering::Acquire));

        // 2) `evict_to_placeholder_with_policy(false, true)` drops `current_data`
        //    even when `discard_contents == false`.
        let tex_evict = make_tex(0x6000);
        {
            let mut st = tex_evict.state.write();
            tex_evict.set_current_data(&mut st, Some(vec![0xBB; bytes]));
        }
        assert!(tex_evict.evict_to_placeholder_with_policy(false, true) > 0);
        assert!(
            !tex_evict.has_current_data.load(Ordering::Acquire),
            "evict_to_placeholder must clear current_data even when discard_contents == false"
        );
        assert!(tex_evict.compared_data().is_none());

        // 3) Dropping a texture with live `current_data` decrements the global byte counter.
        //    Tests that run at the same time change it as well, but by far less.
        let tex_drop = make_tex(0xC000);
        let big = 64 * MIB;
        let before_set = super::current_data_total_bytes();
        {
            let mut st = tex_drop.state.write();
            tex_drop.set_current_data(&mut st, Some(vec![0xCC; big]));
        }
        assert!(super::current_data_total_bytes() >= before_set + big as u64 / 2);
        drop(tex_drop);
        assert!(super::current_data_total_bytes() <= before_set + big as u64 / 2);
    }
}
